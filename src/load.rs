//! The built-in load generator, in place of GuideLLM. (BENCH-001, D-013)
//!
//! It sends synthetic chat requests to an OpenAI-compatible endpoint and
//! times them: one stream at a time (synchronous) or several at once
//! (concurrent), for a fixed window. Requests still running when the
//! window closes are cut and counted incomplete, so a window's throughput
//! counts only what finished inside it.
//!
//! Prompts are random words from a fixed list, drawn from a seed, so a run
//! can be repeated. Each one begins with a header unique to the run and the
//! request: a server's prefix cache must not answer from an earlier prompt.
//! Prompt length is calibrated against the endpoint's own token count.

use std::{
    io::{BufRead, BufReader},
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

use crate::{endpoint::Endpoint, http};

/// Longest one request may take before it is called an error.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(300);

/// Common words; most are a single token in current tokenizers.
const WORDS: &[&str] = &[
    "the", "of", "and", "to", "in", "is", "for", "on", "that", "with", "as", "by", "at", "from", "this", "be", "are",
    "was", "it", "an", "or", "which", "have", "has", "can", "will", "not", "but", "all", "their", "more", "other",
    "new", "time", "about", "first", "into", "only", "some", "after", "most", "also", "over", "when", "between",
    "under", "such", "each", "where", "system", "data", "model", "river", "market", "city", "water", "light", "number",
    "power", "group", "public", "state", "world", "school", "result", "process", "change", "energy", "history",
    "garden", "north", "south", "early", "local", "small", "large", "simple", "common", "general", "single", "strong",
    "open", "short", "long", "high", "low", "great", "little", "young", "old", "right", "left", "green", "blue", "red",
    "white", "black", "stone", "paper", "table", "window", "letter", "music", "story", "voice", "field", "forest",
    "island", "valley", "bridge", "road", "train", "ship", "engine", "signal", "network", "record", "report", "study",
    "method", "theory", "value", "price", "level", "range", "point", "line", "form", "part", "area", "order", "family",
    "village", "season", "summer", "winter", "morning", "evening", "people", "teacher", "doctor", "worker", "farmer",
    "artist", "author", "reader", "language", "question", "answer", "problem", "reason", "idea", "plan", "design",
    "building", "kitchen", "harbor", "coast", "mountain", "weather", "cloud", "rain", "wind", "fire", "metal", "glass",
    "wood", "cotton", "bread", "salt", "sugar", "coffee", "orange", "apple", "horse", "bird", "fish", "animal",
    "plant", "tree", "flower", "season", "travel", "follow", "create", "build", "carry", "measure", "count", "write",
    "read", "speak", "listen", "watch", "learn", "teach", "move", "turn", "hold", "bring", "keep", "begin", "finish",
    "remain",
];

const CLOSING: &str = "\n\nContinue the text above at length.";

/// What every request in a run asks for.
pub struct Workload {
    pub model: String,
    /// Words per prompt, set by calibration.
    pub words: usize,
    pub output_tokens: u32,
    /// Sampling fields merged into each request (temperature, reasoning).
    pub sampling: Value,
    pub seed: u64,
    /// Different for every run, so no run reuses another's prompts.
    pub run_tag: String,
}

impl Workload {
    /// The prompt for request `index`: the same words for the same seed and
    /// index, under a header no other request shares.
    pub fn prompt(&self, index: u64) -> String {
        let mut state = self.seed ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        // A fixed-width number: tokenizers often split digits one by one,
        // and calibration probes must cost what real requests cost.
        let mut text = format!("Run {} request {:08}.", self.run_tag, index % 100_000_000);
        for _ in 0..self.words {
            let n = splitmix(&mut state) as usize % WORDS.len();
            text.push(' ');
            text.push_str(WORDS[n]);
        }
        text.push_str(CLOSING);
        text
    }

    fn body(&self, index: u64, stream: bool, max_tokens: u32) -> Value {
        let mut body = self.sampling.clone();
        body["model"] = json!(self.model);
        body["messages"] = json!([{"role": "user", "content": self.prompt(index)}]);
        body["max_tokens"] = json!(max_tokens);
        body["stream"] = json!(stream);
        if stream {
            body["stream_options"] = json!({"include_usage": true});
        }
        body
    }
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Find the number of words whose prompt the endpoint counts as `target`
/// tokens. Prompt tokens grow linearly with words, so two probes give the
/// line and a third checks it. These requests also warm the endpoint.
pub fn calibrate(endpoint: &Endpoint, workload: &mut Workload, target: u32) -> Result<Value> {
    let agent = http::loopback(REQUEST_TIMEOUT);
    let mut probes = Vec::new();
    let mut probe = |words: usize| -> Result<f64> {
        workload.words = words;
        // The same streamed request as a measured one, with one output
        // token: servers may count a streamed prompt differently. Probe
        // indexes sit above any run's, so a probe never warms the cache
        // for a request timed later.
        let far = Instant::now() + REQUEST_TIMEOUT;
        let r = stream_once(
            endpoint,
            &agent,
            workload,
            90_000_000 + words as u64,
            1,
            Instant::now(),
            far,
        );
        if let Outcome::Errored(why) = &r.outcome {
            bail!("a calibration request failed: {why}");
        }
        probes.push(json!({"words": words, "prompt_tokens": r.prompt_tokens, "cached_tokens": r.cached_tokens}));
        r.prompt_tokens
            .map(|n| n as f64)
            .context("the endpoint does not report usage.prompt_tokens, so prompts cannot be measured")
    };
    let small = 32;
    let large = (target as usize).max(64);
    let (a, b) = (probe(small)?, probe(large)?);
    let per_word = (b - a) / (large - small) as f64;
    if per_word <= 0.0 {
        bail!("prompt token counts did not grow with the prompt");
    }
    let overhead = a - per_word * small as f64;
    let mut words = ((f64::from(target) - overhead) / per_word).round().max(1.0) as usize;
    let mut measured = probe(words)?;
    // One correction for rounding in the tokenizer.
    let off = ((f64::from(target) - measured) / per_word).round() as i64;
    if off != 0 {
        words = (words as i64 + off).max(1) as usize;
        measured = probe(words)?;
    }
    workload.words = words;
    Ok(
        json!({"words": words, "tokens_per_word": per_word, "template_tokens": overhead,
              "measured_prompt_tokens": measured, "target_prompt_tokens": target, "probes": probes}),
    )
}

/// How one request ended.
#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    Successful,
    /// A short, safe reason: an HTTP status or a kind of failure. Never a
    /// response body, which could echo the prompt or a server's internals.
    Errored(String),
    /// Still running when the window closed.
    Incomplete,
}

#[derive(Clone, Debug)]
pub struct Request {
    pub index: u64,
    /// Seconds from the start of the window.
    pub start_s: f64,
    pub ttft_s: Option<f64>,
    pub latency_s: Option<f64>,
    pub prompt_tokens: Option<u64>,
    /// Prompt tokens the server says it served from its prefix cache.
    pub cached_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub outcome: Outcome,
}

impl Request {
    /// Mean time between output tokens after the first.
    pub fn itl_ms(&self) -> Option<f64> {
        let (ttft, latency, tokens) = (self.ttft_s?, self.latency_s?, self.output_tokens?);
        (tokens > 1).then(|| (latency - ttft) * 1000.0 / (tokens - 1) as f64)
    }

    pub fn to_json(&self) -> Value {
        let (outcome, reason) = match &self.outcome {
            Outcome::Successful => ("successful", None),
            Outcome::Errored(why) => ("errored", Some(why.as_str())),
            Outcome::Incomplete => ("incomplete", None),
        };
        json!({"index": self.index, "start_s": self.start_s, "ttft_s": self.ttft_s, "latency_s": self.latency_s,
               "itl_ms": self.itl_ms(), "prompt_tokens": self.prompt_tokens, "cached_tokens": self.cached_tokens,
               "output_tokens": self.output_tokens,
               "outcome": outcome, "reason": reason})
    }
}

/// Run `streams` workers for `window`, each sending one request after
/// another. Returns every request, in the order they started.
pub fn run_strategy(endpoint: &Endpoint, workload: &Workload, streams: usize, window: Duration) -> Vec<Request> {
    let start = Instant::now();
    let deadline = start + window;
    let next = AtomicU64::new(0);
    let done = Mutex::new(Vec::new());
    let interrupt = crate::interrupt::watch();
    thread::scope(|scope| {
        for _ in 0..streams {
            scope.spawn(|| {
                let agent = http::loopback(REQUEST_TIMEOUT);
                // An interrupt ends the window early, after the requests
                // already sent. (OPS-004)
                while Instant::now() < deadline && !interrupt.requested() {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let request = stream_once(
                        endpoint,
                        &agent,
                        workload,
                        index,
                        workload.output_tokens,
                        start,
                        deadline,
                    );
                    done.lock().unwrap_or_else(|e| e.into_inner()).push(request);
                }
            });
        }
    });
    let mut requests = done.into_inner().unwrap_or_else(|e| e.into_inner());
    requests.sort_by_key(|r| r.index);
    requests
}

fn stream_once(
    endpoint: &Endpoint,
    agent: &ureq::Agent,
    workload: &Workload,
    index: u64,
    max_tokens: u32,
    start: Instant,
    deadline: Instant,
) -> Request {
    let sent = Instant::now();
    let mut request = Request {
        index,
        start_s: (sent - start).as_secs_f64(),
        ttft_s: None,
        latency_s: None,
        prompt_tokens: None,
        cached_tokens: None,
        output_tokens: None,
        outcome: Outcome::Incomplete,
    };
    let body = workload.body(index, true, max_tokens);
    let reply = match endpoint.post_with(agent, "/v1/chat/completions", &body) {
        Ok(reply) => reply,
        Err(_) if Instant::now() >= deadline => return request,
        Err(_) => {
            request.outcome = Outcome::Errored("connection".into());
            return request;
        }
    };
    if reply.status != 200 {
        request.outcome = Outcome::Errored(format!("HTTP {}", reply.status));
        return request;
    }
    for line in BufReader::new(reply.body).lines() {
        if Instant::now() >= deadline {
            // Dropping the reader closes the connection, which cancels the
            // request on servers that watch for it.
            return request;
        }
        let Ok(line) = line else {
            request.outcome = Outcome::Errored("stream read".into());
            return request;
        };
        let Some(payload) = line.strip_prefix("data:").map(str::trim) else {
            continue;
        };
        if payload == "[DONE]" {
            request.latency_s = Some(sent.elapsed().as_secs_f64());
            // Transport events can contain multiple tokens. Only server usage
            // establishes a completion count for throughput and inter-token latency.
            request.outcome = match (request.ttft_s, request.output_tokens) {
                (None, _) => Outcome::Errored("no output".into()),
                (_, None | Some(0)) => Outcome::Errored("missing or zero usage.completion_tokens".into()),
                _ if request.prompt_tokens.is_none() => Outcome::Errored("missing usage.prompt_tokens".into()),
                _ => Outcome::Successful,
            };
            return request;
        }
        let Ok(chunk) = serde_json::from_str::<Value>(payload) else {
            request.outcome = Outcome::Errored("stream event not JSON".into());
            return request;
        };
        if chunk.get("error").is_some() {
            request.outcome = Outcome::Errored("stream error event".into());
            return request;
        }
        if produced_output(&chunk) {
            request.ttft_s.get_or_insert_with(|| sent.elapsed().as_secs_f64());
        }
        if let Some(usage) = chunk.get("usage").filter(|u| u.is_object()) {
            request.prompt_tokens = usage["prompt_tokens"].as_u64();
            request.output_tokens = usage["completion_tokens"].as_u64();
            request.cached_tokens = usage["prompt_tokens_details"]["cached_tokens"].as_u64();
        }
    }
    request.outcome = Outcome::Errored("stream ended early".into());
    request
}

/// Whether a stream event carries generated text: answer, reasoning, or a
/// tool call. Reasoning counts, since the model spent the same time on it.
fn produced_output(chunk: &Value) -> bool {
    chunk["choices"].as_array().is_some_and(|choices| {
        choices.iter().any(|c| {
            let delta = &c["delta"];
            ["content", "reasoning_content", "reasoning"]
                .iter()
                .any(|k| delta[k].as_str().is_some_and(|s| !s.is_empty()))
                || delta["tool_calls"].as_array().is_some_and(|t| !t.is_empty())
        })
    })
}

#[path = "percentiles.rs"]
mod percentiles;
pub use percentiles::*;

/// Summary of one strategy's requests over its window.
pub fn summarize(requests: &[Request], window: Duration) -> Value {
    let ok: Vec<&Request> = requests.iter().filter(|r| r.outcome == Outcome::Successful).collect();
    let values = |f: &dyn Fn(&Request) -> Option<f64>| ok.iter().filter_map(|r| f(r)).collect::<Vec<f64>>();
    let ttft_ms = values(&|r| r.ttft_s.map(|s| s * 1000.0));
    let latency_s = values(&|r| r.latency_s);
    let itl_ms = values(&|r| r.itl_ms());
    let prompt = values(&|r| r.prompt_tokens.map(|n| n as f64));
    let output: u64 = ok.iter().filter_map(|r| r.output_tokens).sum();
    let count = |o: fn(&Outcome) -> bool| requests.iter().filter(|r| o(&r.outcome)).count();
    let mean = |v: &[f64]| (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64);
    let window_s = window.as_secs_f64();
    json!({
        "successful": ok.len(),
        "errored": count(|o| matches!(o, Outcome::Errored(_))),
        "incomplete": count(|o| *o == Outcome::Incomplete),
        "ttft_ms": {"p50": percentile(&ttft_ms, 50.0), "p95": percentile(&ttft_ms, 95.0), "mean": mean(&ttft_ms)},
        "itl_ms": {"p50": percentile(&itl_ms, 50.0), "p95": percentile(&itl_ms, 95.0), "mean": mean(&itl_ms)},
        "latency_s": {"p50": percentile(&latency_s, 50.0), "p95": percentile(&latency_s, 95.0), "mean": mean(&latency_s)},
        "prompt_tokens_mean": mean(&prompt),
        "output_tokens": output,
        "output_tps": output as f64 / window_s,
        "requests_per_s": ok.len() as f64 / window_s,
    })
}

#[cfg(test)]
mod tests {
    use std::{
        io::{Read, Write},
        net::TcpListener,
    };

    use super::*;

    fn workload(words: usize) -> Workload {
        Workload {
            model: "test-model".into(),
            words,
            output_tokens: 4,
            sampling: json!({"temperature": 0}),
            seed: 42,
            run_tag: "t".into(),
        }
    }

    #[test]
    fn prompts_repeat_by_seed_and_never_share_a_header() {
        let w = workload(50);
        assert_eq!(w.prompt(3), w.prompt(3));
        assert_ne!(w.prompt(3), w.prompt(4));
        assert!(w.prompt(3).starts_with("Run t request 00000003. "));
        assert_eq!(w.prompt(3).split_whitespace().count(), 4 + 50 + 6);
    }

    #[test]
    fn percentiles_interpolate_between_ranks() {
        let v = [4.0, 1.0, 3.0, 2.0, 5.0];
        assert_eq!(percentile(&v, 50.0), Some(3.0));
        assert_eq!(percentile(&v, 95.0), Some(4.8));
        assert_eq!(percentile(&[], 50.0), None);
    }

    #[test]
    fn the_summary_counts_only_successful_work() {
        let ok = |index, out| Request {
            index,
            start_s: 0.0,
            ttft_s: Some(0.1),
            latency_s: Some(1.1),
            prompt_tokens: Some(256),
            cached_tokens: None,
            output_tokens: Some(out),
            outcome: Outcome::Successful,
        };
        let mut cut = ok(2, 999);
        cut.outcome = Outcome::Incomplete;
        let s = summarize(&[ok(0, 101), ok(1, 101), cut], Duration::from_secs(10));
        assert_eq!(s["successful"], 2);
        assert_eq!(s["incomplete"], 1);
        assert_eq!(s["output_tps"], 20.2);
        assert_eq!(s["itl_ms"]["p50"], 10.0);
        assert_eq!(s["ttft_ms"]["p95"], 100.0);
    }

    /// A stand-in chat server: counts each prompt word and each digit as a
    /// token (as real tokenizers split numbers), plus a template of 7, and
    /// streams four tokens for every request.
    fn stand_in() -> (
        Endpoint,
        thread::JoinHandle<()>,
        std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        listener.set_nonblocking(true).unwrap();
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stopped = stop.clone();
        let server = thread::spawn(move || {
            while !stopped.load(Ordering::Relaxed) {
                let Ok((mut stream, _)) = listener.accept() else {
                    thread::sleep(Duration::from_millis(5));
                    continue;
                };
                thread::spawn(move || serve(&mut stream));
            }
        });
        (Endpoint::for_test(port, "test-model"), server, stop)
    }

    fn serve(stream: &mut std::net::TcpStream) {
        stream.set_nonblocking(false).unwrap();
        loop {
            let mut head = Vec::new();
            let mut byte = [0u8; 1];
            while !head.ends_with(b"\r\n\r\n") {
                if stream.read(&mut byte).unwrap_or(0) == 0 {
                    return;
                }
                head.push(byte[0]);
            }
            let head = String::from_utf8_lossy(&head).to_lowercase();
            let length: usize = head
                .lines()
                .find_map(|l| l.strip_prefix("content-length:"))
                .and_then(|n| n.trim().parse().ok())
                .unwrap_or(0);
            let mut body = vec![0u8; length];
            stream.read_exact(&mut body).unwrap();
            let request: Value = serde_json::from_slice(&body).unwrap();
            let prompt = request["messages"][0]["content"].as_str().unwrap();
            let tokens = prompt.split_whitespace().count() + prompt.chars().filter(char::is_ascii_digit).count() + 7;
            let reply = if request["stream"] == true {
                let mut events = String::new();
                for word in ["a b", "c d"] {
                    events += &format!("data: {}\n\n", json!({"choices": [{"delta": {"content": word}}]}));
                }
                events += &format!(
                    "data: {}\n\ndata: [DONE]\n\n",
                    json!({"choices": [], "usage": {"prompt_tokens": tokens, "completion_tokens": if request["model"] == "omit-count" { None } else { Some(4) }}})
                );
                events
            } else {
                unreachable!("every request streams")
            };
            let ok = stream
                .write_all(format!("HTTP/1.1 200 OK\r\ncontent-length: {}\r\n\r\n{reply}", reply.len()).as_bytes());
            if ok.is_err() {
                return;
            }
        }
    }

    #[test]
    fn chunks_without_usage_do_not_count_as_tokens() {
        let (endpoint, server, stop) = stand_in();
        let mut w = workload(10);
        w.model = "omit-count".into();
        let now = Instant::now();
        let r = stream_once(
            &endpoint,
            &http::loopback(REQUEST_TIMEOUT),
            &w,
            1,
            16,
            now,
            now + Duration::from_secs(10),
        );
        stop.store(true, Ordering::Relaxed);
        server.join().unwrap();
        assert_eq!(r.output_tokens, None);
        assert!(matches!(r.outcome, Outcome::Errored(ref why) if why.contains("completion_tokens")));
        let summary = summarize(&[r], Duration::from_secs(1));
        assert_eq!(summary["errored"], 1);
        assert_eq!(summary["output_tokens"], 0);
    }

    #[test]
    fn calibration_and_a_concurrent_window_against_a_stand_in() {
        let (endpoint, server, stop) = stand_in();
        let mut w = workload(0);
        let found = calibrate(&endpoint, &mut w, 300).unwrap();
        assert_eq!(found["measured_prompt_tokens"], 300.0);
        // This checks the summary, not the machine's speed: a freshly built
        // test binary's first connections can stall on Windows while it is
        // scanned, so a starved window is run again, up to three times.
        let window = Duration::from_millis(1500);
        let mut requests = run_strategy(&endpoint, &w, 2, window);
        for _ in 0..2 {
            if summarize(&requests, window)["successful"].as_u64().unwrap_or(0) > 2 {
                break;
            }
            requests = run_strategy(&endpoint, &w, 2, window);
        }
        stop.store(true, Ordering::Relaxed);
        server.join().unwrap();
        let s = summarize(&requests, window);
        assert!(s["successful"].as_u64().unwrap() > 2, "{s}");
        assert_eq!(s["errored"], 0);
        assert_eq!(s["prompt_tokens_mean"], 300.0);
        assert!(
            requests
                .iter()
                .all(|r| r.outcome != Outcome::Successful || r.output_tokens == Some(4))
        );
    }

    #[test]
    fn an_interrupt_ends_the_window_early() {
        let (endpoint, server, stop) = stand_in();
        let w = workload(0);
        // Raised from another thread a moment in, as Ctrl-C would be.
        let interrupt = crate::interrupt::watch();
        let raiser = thread::spawn(move || {
            thread::sleep(Duration::from_millis(300));
            interrupt.raise();
        });
        let began = Instant::now();
        run_strategy(&endpoint, &w, 2, Duration::from_secs(60));
        let took = began.elapsed();
        raiser.join().unwrap();
        stop.store(true, Ordering::Relaxed);
        server.join().unwrap();
        assert!(took < Duration::from_secs(20), "a 60 s window ran {took:?}");
    }
}

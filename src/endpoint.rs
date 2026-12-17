//! The endpoint through the tunnel: readiness and smoke tests. (END-001)
//!
//! Every input is synthetic. The checks prove that the endpoint refuses
//! requests without its key (SAFE-002), lists the model, streams, makes a
//! structured tool call, and, for a vision runtime, reads images and keeps
//! to its image limit.

use std::{
    io::{BufRead, BufReader, Read},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow, bail};
use base64::Engine;
use serde_json::{Value, json};

use crate::{http, ops::Ops, recipe::Recipe};

pub struct Endpoint {
    base: String,
    key: String,
    pub model: String,
}

pub struct Reply {
    pub status: u16,
    pub body: Box<dyn Read + Send + Sync>,
}

impl Endpoint {
    /// The local address the tunnel forwards, as host:port.
    pub fn address(&self) -> &str {
        self.base.trim_start_matches("http://")
    }

    /// Whether anything accepts connections on the local address.
    pub fn listening(&self) -> bool {
        self.address()
            .parse::<std::net::SocketAddr>()
            .is_ok_and(|at| std::net::TcpStream::connect_timeout(&at, Duration::from_millis(500)).is_ok())
    }

    pub fn new(ops: &Ops, recipe: &Recipe) -> Result<Endpoint> {
        Ok(Endpoint {
            base: format!("http://127.0.0.1:{}", ops.settings.local_port()?),
            key: ops.settings.endpoint_key()?.to_string(),
            model: recipe.model_id.clone(),
        })
    }

    pub fn base(&self) -> &str {
        &self.base
    }

    /// An endpoint on a local test server, with a throwaway key.
    #[cfg(test)]
    pub fn for_test(port: u16, model: &str) -> Endpoint {
        Endpoint {
            base: format!("http://127.0.0.1:{port}"),
            key: "test-key".into(),
            model: model.into(),
        }
    }

    /// POST with the caller's agent, so a load worker keeps one connection
    /// through the tunnel instead of opening one per request.
    pub fn post_with(&self, agent: &ureq::Agent, path: &str, body: &Value) -> Result<Reply> {
        let url = format!("{}{}", self.base, path);
        let response = agent
            .post(&url)
            .header("Authorization", &format!("Bearer {}", self.key))
            .send_json(body)
            .with_context(|| format!("cannot reach {url}: is the tunnel open?"))?;
        Ok(Reply {
            status: response.status().as_u16(),
            body: Box::new(response.into_body().into_reader()),
        })
    }

    pub fn send(&self, path: &str, body: Option<&Value>, authenticated: bool, timeout: Duration) -> Result<Reply> {
        let agent = http::loopback(timeout);
        let url = format!("{}{}", self.base, path);
        let auth = format!("Bearer {}", self.key);
        let result = match (body, authenticated) {
            (None, true) => agent.get(&url).header("Authorization", &auth).call(),
            (None, false) => agent.get(&url).call(),
            (Some(body), true) => agent.post(&url).header("Authorization", &auth).send_json(body),
            (Some(body), false) => agent.post(&url).send_json(body),
        };
        let response = result.with_context(|| format!("cannot reach {url}: is the tunnel open?"))?;
        let status = response.status().as_u16();
        Ok(Reply {
            status,
            body: Box::new(response.into_body().into_reader()),
        })
    }

    pub fn json(&self, path: &str, body: Option<&Value>, timeout: Duration) -> Result<Value> {
        let mut reply = self.send(path, body, true, timeout)?;
        let mut text = String::new();
        reply.body.read_to_string(&mut text)?;
        if reply.status != 200 {
            bail!("{path} answered HTTP {}", reply.status);
        }
        serde_json::from_str(&text).with_context(|| format!("{path} did not answer JSON"))
    }

    /// The model's entry in `/v1/models`.
    pub fn model_entry(&self) -> Result<Value> {
        let models = self.json("/v1/models", None, Duration::from_secs(30))?;
        models["data"]
            .as_array()
            .and_then(|list| list.iter().find(|m| m["id"] == self.model.as_str()))
            .cloned()
            .ok_or_else(|| anyhow!("the endpoint does not serve {}", self.model))
    }

    fn refuses_without_key(&self, body: &Value) -> Result<()> {
        let reply = self.send("/v1/chat/completions", Some(body), false, Duration::from_secs(60))?;
        if !matches!(reply.status, 401 | 403) {
            bail!(
                "the inference endpoint accepted a request without its key (HTTP {})",
                reply.status
            );
        }
        Ok(())
    }
}

fn deployment_endpoint(ops: &Ops, name: &str) -> Result<(Endpoint, Recipe, bool)> {
    let deployment = ops.ledger.require(name)?;
    let recipe = ops.recipe_for(&deployment)?;
    let vision = recipe.runtime(&deployment.runtime)?.vision;
    Ok((Endpoint::new(ops, &recipe)?, recipe, vision))
}

/// Poll `/v1/models` until the model is listed.
pub fn wait(ops: &Ops, name: &str, timeout: Duration) -> Result<Value> {
    let (endpoint, _, _) = deployment_endpoint(ops, name)?;
    let requested = ops.ledger.require(name)?.requested_at;
    let ready = ops.logged(Some(name), "wait", json!({"timeout_s": timeout.as_secs()}), || {
        let (start, end) = (Instant::now(), Instant::now() + timeout);
        let (mut ever_listened, mut told) = (false, false);
        while Instant::now() < end {
            // Nothing listening locally means no tunnel: say so rather than
            // wait out the timeout in silence.
            if endpoint.listening() {
                ever_listened = true;
            } else if !told && start.elapsed() >= Duration::from_secs(10) {
                eprintln!(
                    "Nothing is listening on {}: open the tunnel with `modelpnt tunnel open {name}` in another terminal.",
                    endpoint.address()
                );
                told = true;
            }
            if let Ok(reply) = endpoint.send("/v1/models", None, true, Duration::from_secs(3)) {
                match reply.status {
                    200 => {
                        endpoint.model_entry()?;
                        let since = requested.map(|at| crate::ledger::now() - at);
                        return Ok(json!({"ready": true, "seconds_since_last_lifecycle_request": since,
                                         "note": "includes tunnel setup"}));
                    }
                    502..=504 => {}
                    status => bail!("/v1/models answered HTTP {status}"),
                }
            }
            crate::interrupt::sleep(Duration::from_secs(1))?;
        }
        if !ever_listened {
            bail!(
                "timed out: nothing ever listened on {}, so no tunnel was open; run `modelpnt tunnel open {name}` and wait again",
                endpoint.address()
            );
        }
        bail!("timed out waiting for the endpoint: check the tunnel and the Pod logs")
    })?;
    // The startup time is kept, so each deployment's cold start can be
    // compared later. (COLD-002)
    if let Some(seconds) = ready["seconds_since_last_lifecycle_request"].as_f64() {
        ops.ledger
            .record(&ops.actor, Some(name), "ready", "ok", json!({"startup_s": seconds}))?;
    }
    Ok(ready)
}

/// Run the checks that fit the deployment's runtime.
pub fn smoke(ops: &Ops, name: &str) -> Result<Value> {
    let (endpoint, recipe, vision) = deployment_endpoint(ops, name)?;
    let max_images = recipe.runtime(&ops.ledger.require(name)?.runtime)?.max_images;
    ops.logged(Some(name), "smoke", json!({"vision": vision}), || {
        if vision {
            vision_smoke(&endpoint, max_images)
        } else {
            text_smoke(&endpoint)
        }
    })
}

fn smoke_body(model: &str, vllm: bool) -> Value {
    let mut body = json!({
        "model": model, "stream": true, "stream_options": {"include_usage": true},
        "messages": [{"role": "user", "content": "Reply with the word READY."}],
        "temperature": 0, "max_tokens": 32,
    });
    // vLLM expects "off" as a chat template option, not a top-level enum.
    if vllm {
        body["chat_template_kwargs"] = json!({"enable_thinking": false, "reasoning_effort": "off"});
    } else {
        body["reasoning_effort"] = json!("off");
    }
    body
}

#[test]
fn vllm_smoke_disables_thinking_via_the_template() {
    let body = smoke_body("gemma4-26b-a4b", true);
    assert!(body.get("reasoning_effort").is_none());
    assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);
    assert_eq!(smoke_body("qwen4", false)["reasoning_effort"], "off");
}

fn text_smoke(endpoint: &Endpoint) -> Result<Value> {
    let entry = endpoint.model_entry()?;
    let mut body = smoke_body(&endpoint.model, entry["owned_by"] == "vllm");
    endpoint.refuses_without_key(&body)?;

    let started = Instant::now();
    let reply = endpoint.send("/v1/chat/completions", Some(&body), true, Duration::from_secs(120))?;
    if reply.status != 200 {
        bail!("streaming request answered HTTP {}", reply.status);
    }
    let (mut first, mut done) = (None, false);
    for line in BufReader::new(reply.body).lines() {
        let line = line?;
        let Some(payload) = line.strip_prefix("data:").map(str::trim) else {
            continue;
        };
        if payload == "[DONE]" {
            done = true;
            break;
        }
        let chunk: Value = serde_json::from_str(payload).context("a stream event was not JSON")?;
        let has_text = chunk["choices"].as_array().is_some_and(|choices| {
            choices
                .iter()
                .any(|c| c["delta"]["content"].as_str().is_some_and(|s| !s.is_empty()))
        });
        if has_text && first.is_none() {
            first = Some(started.elapsed().as_secs_f64());
        }
    }
    let Some(ttft) = first.filter(|_| done) else {
        bail!("expected a complete stream with visible content");
    };

    body["stream"] = json!(false);
    body["max_tokens"] = json!(256);
    body.as_object_mut().map(|b| b.remove("stream_options"));
    body["messages"] = json!([{"role": "user", "content": "Call record_status with the status ready."}]);
    body["tool_choice"] = json!("auto");
    body["tools"] = json!([{"type": "function", "function": {
        "name": "record_status", "description": "Record a synthetic test status",
        "parameters": {"type": "object", "properties": {"status": {"type": "string"}}, "required": ["status"]},
    }}]);
    let answer = endpoint.json("/v1/chat/completions", Some(&body), Duration::from_secs(120))?;
    let called = answer["choices"][0]["message"]["tool_calls"]
        .as_array()
        .is_some_and(|calls| {
            calls.iter().any(|call| {
                call["function"]["name"] == "record_status"
                    && call["function"]["arguments"]
                        .as_str()
                        .and_then(|a| serde_json::from_str::<Value>(a).ok())
                        .is_some_and(|a| a["status"].as_str().is_some_and(|s| s.eq_ignore_ascii_case("ready")))
            })
        });
    if !called {
        bail!("expected a structured tool call with status=ready");
    }
    Ok(json!({"passed": ["auth", "model discovery", "streaming", "tool calling"], "ttft_s": ttft}))
}

fn vision_request(model: &str, prompt: &str, images: &[Value]) -> Value {
    let mut content = vec![json!({"type": "text", "text": prompt})];
    content.extend(images.iter().cloned());
    json!({
        "model": model, "temperature": 0, "max_tokens": 24,
        "chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "off"},
        "messages": [{"role": "user", "content": content}],
    })
}

fn vision_smoke(endpoint: &Endpoint, max_images: u32) -> Result<Value> {
    let (red, blue, green) = (
        image_part([255, 0, 0], 64),
        image_part([0, 0, 255], 64),
        image_part([0, 255, 0], 64),
    );
    let ask = "Name the dominant color. Reply with one color word.";
    let tests = [
        (
            "text",
            vision_request(&endpoint.model, "Reply with just READY.", &[]),
            "READY",
        ),
        (
            "small PNG",
            vision_request(&endpoint.model, ask, std::slice::from_ref(&blue)),
            "BLUE",
        ),
        (
            "larger PNG",
            vision_request(&endpoint.model, ask, &[image_part([255, 0, 0], 1024)]),
            "RED",
        ),
        (
            "two PNGs",
            vision_request(
                &endpoint.model,
                "Name the colors in order. Reply with two words.",
                &[green.clone(), red.clone()],
            ),
            "GREEN RED",
        ),
    ];
    endpoint.refuses_without_key(&tests[0].1)?;
    let mut results = Vec::new();
    for (name, body, expected) in &tests {
        let started = Instant::now();
        let answer = endpoint.json("/v1/chat/completions", Some(body), Duration::from_secs(120))?;
        let text = answer["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or_default()
            .to_string();
        if upper_words(&text) != *expected {
            bail!("{name}: expected {expected:?}, got {text:?}");
        }
        results.push(json!({"check": name, "answer": text.trim(), "seconds": started.elapsed().as_secs_f64()}));
    }
    if max_images > 0 {
        let too_many: Vec<Value> = (0..=max_images)
            .map(|i| [&red, &blue, &green][i as usize % 3].clone())
            .collect();
        let reply = endpoint.send(
            "/v1/chat/completions",
            Some(&vision_request(&endpoint.model, "Name the colors.", &too_many)),
            true,
            Duration::from_secs(120),
        )?;
        let mut text = String::new();
        let mut body = reply.body;
        body.read_to_string(&mut text)?;
        if reply.status != 400 || !text.to_ascii_lowercase().contains("image") {
            bail!(
                "expected the endpoint to refuse {} images with HTTP 400 (got {})",
                max_images + 1,
                reply.status
            );
        }
        results.push(
            json!({"check": format!("{} PNGs", max_images + 1), "answer": "refused by the image limit (HTTP 400)"}),
        );
    }
    Ok(json!({"passed": results}))
}

/// The upper-case words of an answer, so `Green, red.` reads `GREEN RED`.
fn upper_words(text: &str) -> String {
    text.to_ascii_uppercase()
        .split(|c: char| !c.is_ascii_uppercase())
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// An inline image part for a chat message.
pub fn image_part(rgb: [u8; 3], size: u32) -> Value {
    let data = base64::engine::general_purpose::STANDARD.encode(solid_png(rgb, size));
    json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{data}")}})
}

/// A square PNG of one colour.
pub fn solid_png(rgb: [u8; 3], size: u32) -> Vec<u8> {
    use std::io::Write;
    fn chunk(out: &mut Vec<u8>, kind: &[u8], body: &[u8]) {
        out.extend((body.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend(kind);
        out.extend(body);
        out.extend(crc32(&out[start..]).to_be_bytes());
    }
    // Each row: filter type 0, then the pixels.
    let mut row = vec![0u8];
    for _ in 0..size {
        row.extend(rgb);
    }
    let raw = row.repeat(size as usize);
    let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    encoder.write_all(&raw).expect("writing to memory");
    let compressed = encoder.finish().expect("writing to memory");
    let mut header = Vec::new();
    header.extend(size.to_be_bytes());
    header.extend(size.to_be_bytes());
    header.extend([8, 2, 0, 0, 0]);
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    chunk(&mut png, b"IHDR", &header);
    chunk(&mut png, b"IDAT", &compressed);
    chunk(&mut png, b"IEND", &[]);
    png
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pngs_are_well_formed() {
        let png = solid_png([255, 0, 0], 4);
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&png[12..16], b"IHDR");
        assert_eq!(&png[png.len() - 8..png.len() - 4], b"IEND");
        // The IEND CRC is fixed.
        assert_eq!(&png[png.len() - 4..], &[0xAE, 0x42, 0x60, 0x82]);
        assert!(
            image_part([0, 0, 255], 8)["image_url"]["url"]
                .as_str()
                .unwrap()
                .starts_with("data:image/png;base64,")
        );
    }

    #[test]
    fn answers_are_read_as_upper_case_words() {
        assert_eq!(upper_words("Green, red."), "GREEN RED");
        assert_eq!(upper_words(" ready\n"), "READY");
    }

    #[test]
    fn a_ready_endpoint_records_its_startup_time() {
        use std::{
            io::{BufRead, BufReader, Write},
            net::TcpListener,
        };
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let recipe = crate::recipe::load("qwen4-35b-a3b").unwrap();
        let model = recipe.model_id.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap() > 2 {
                    line.clear();
                }
                let body = json!({"data": [{"id": model}]}).to_string();
                let reply = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                stream.write_all(reply.as_bytes()).unwrap();
            }
        });
        let port = port.to_string();
        let ops = crate::ops::Ops {
            settings: crate::settings::Settings::from_pairs(&[("QW_API_KEY", &"x".repeat(32)), ("LOCAL_PORT", &port)]),
            ledger: crate::ledger::Ledger::in_memory().unwrap(),
            actor: "cli".into(),
            recipe: None,
            db_path: std::env::temp_dir().join("modelpnt-ready-test.sqlite3"),
        };
        ops.ledger
            .save_deployment(&crate::ledger::Deployment {
                name: "qwen4".into(),
                provider: "runpod".into(),
                recipe: recipe.name.clone(),
                runtime: recipe.default_runtime.clone(),
                resource_id: "pod1".into(),
                data_center: None,
                volume_id: None,
                status: Some("RUNNING".into()),
                image: None,
                cost_per_hr: None,
                requested_at: Some(crate::ledger::now() - 90.0),
                config_id: None,
            })
            .unwrap();
        let ready = wait(&ops, "qwen4", Duration::from_secs(10)).unwrap();
        assert_eq!(ready["ready"], true);
        let events = ops.ledger.events(Some("qwen4"), 10).unwrap();
        let recorded = events.iter().find(|e| e["kind"] == "ready").expect("a ready event");
        let startup = recorded["detail"]["startup_s"].as_f64().unwrap();
        assert!((90.0..120.0).contains(&startup), "{startup}");
    }

    /// How a stand-in endpoint answers.
    #[derive(Clone, Copy)]
    enum Serving {
        /// Checks the key, and answers like a working engine.
        Guarded,
        /// Answers everything, key or not.
        Open,
        /// Still starting: the gateway answers 503.
        Starting,
    }

    /// Each request's path, whether it carried the key, and its status.
    type Asked = std::sync::Arc<std::sync::Mutex<Vec<(String, bool, u16)>>>;

    /// A chat endpoint on a loopback port, keeping for each request its
    /// path, whether it carried the key, and the status it got.
    fn endpoint_stand_in(serving: Serving, model: String) -> (u16, Asked) {
        use std::io::Write;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let log = seen.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let (mut first, mut length, mut keyed) = (String::new(), 0, false);
                reader.read_line(&mut first).unwrap_or(0);
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line.trim().is_empty() {
                        break;
                    }
                    let lower = line.to_ascii_lowercase();
                    if let Some(n) = lower.strip_prefix("content-length:") {
                        length = n.trim().parse().unwrap_or(0);
                    }
                    keyed |= lower.starts_with("authorization: bearer ");
                }
                let mut body = vec![0; length];
                reader.read_exact(&mut body).ok();
                let body: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                let path = first.split_whitespace().nth(1).unwrap_or_default().to_string();
                let (status, kind, text) = match serving {
                    Serving::Starting => (503, "application/json", "{}".to_string()),
                    Serving::Guarded if !keyed => (401, "application/json", "{}".to_string()),
                    _ if path == "/v1/models" => {
                        (200, "application/json", json!({"data": [{"id": model}]}).to_string())
                    }
                    _ if body["stream"] == true => {
                        let chunk = json!({"choices": [{"delta": {"content": "READY"}}]});
                        (200, "text/event-stream", format!("data: {chunk}\n\ndata: [DONE]\n\n"))
                    }
                    _ => {
                        let call =
                            json!({"function": {"name": "record_status", "arguments": "{\"status\": \"ready\"}"}});
                        let answer = json!({"choices": [{"message": {"content": "", "tool_calls": [call]}}]});
                        (200, "application/json", answer.to_string())
                    }
                };
                log.lock().unwrap().push((path, keyed, status));
                write!(
                    stream,
                    "HTTP/1.1 {status} X\r\ncontent-type: {kind}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{text}",
                    text.len()
                )
                .ok();
            }
        });
        (port, seen)
    }

    /// Operations whose tunnel's local end is `port`, with the deployment
    /// `qwen4` on the text runtime.
    fn ops_at(port: u16) -> Ops {
        let recipe = crate::recipe::load("qwen4-35b-a3b").unwrap();
        let ops = Ops {
            settings: crate::settings::Settings::from_pairs(&[
                ("QW_API_KEY", &"x".repeat(32)),
                ("LOCAL_PORT", &port.to_string()),
            ]),
            ledger: crate::ledger::Ledger::in_memory().unwrap(),
            actor: "cli".into(),
            recipe: None,
            db_path: std::env::temp_dir().join("modelpnt-endpoint-test.sqlite3"),
        };
        ops.ledger
            .save_deployment(&crate::ledger::Deployment {
                name: "qwen4".into(),
                provider: "runpod".into(),
                recipe: recipe.name.clone(),
                runtime: "qwengine".into(),
                resource_id: "pod1".into(),
                ..Default::default()
            })
            .unwrap();
        ops
    }

    #[test]
    fn smoke_fails_an_endpoint_that_answers_without_its_key() {
        let model = crate::recipe::load("qwen4-35b-a3b").unwrap().model_id;

        // An endpoint that checks the key passes, and was asked without it.
        let (port, seen) = endpoint_stand_in(Serving::Guarded, model.clone());
        let ops = ops_at(port);
        let passed = smoke(&ops, "qwen4").unwrap();
        assert_eq!(passed["passed"][0], "auth");
        assert!(
            seen.lock()
                .unwrap()
                .iter()
                .any(|(path, keyed, status)| path == "/v1/chat/completions" && !keyed && *status == 401),
            "a keyless request was sent and refused"
        );

        // One that answers without the key fails the smoke test, before any
        // other check could pass it.
        let (port, _) = endpoint_stand_in(Serving::Open, model);
        let ops = ops_at(port);
        let error = smoke(&ops, "qwen4").unwrap_err().to_string();
        assert!(
            error.contains("accepted a request without its key (HTTP 200)"),
            "{error}"
        );
        let event = &ops.ledger.events(Some("qwen4"), 1).unwrap()[0];
        assert_eq!(
            (event["kind"].as_str(), event["outcome"].as_str()),
            (Some("smoke"), Some("error"))
        );
    }

    #[test]
    fn an_interrupt_ends_a_wait_at_once() {
        // The endpoint is still starting: without an interrupt this would
        // wait out the whole minute.
        let (port, seen) = endpoint_stand_in(Serving::Starting, String::new());
        let ops = ops_at(port);
        crate::interrupt::raise_for_test();
        let began = Instant::now();
        let error = wait(&ops, "qwen4", Duration::from_secs(60)).unwrap_err();
        assert!(
            began.elapsed() < Duration::from_secs(10),
            "waited {:?}",
            began.elapsed()
        );
        assert!(format!("{error:#}").contains("interrupted"), "{error:#}");
        assert!(!seen.lock().unwrap().is_empty(), "it was waiting on the endpoint");
        let event = &ops.ledger.events(Some("qwen4"), 1).unwrap()[0];
        assert_eq!(
            (event["kind"].as_str(), event["outcome"].as_str()),
            (Some("wait"), Some("error"))
        );
    }
}

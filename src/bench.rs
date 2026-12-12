//! Load benchmarks and their summaries in the ledger. (BENCH-001, MIG-003)
//!
//! `run` drives the endpoint with the built-in load generator (`load`,
//! D-013) and writes a `modelpnt-bench/1` report holding every request.
//! `import` reads those reports, and GuideLLM 0.9 reports from before.
//! The endpoint key stays in this process; nothing else is handed a secret.

use std::{
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};

use crate::{
    endpoint::Endpoint,
    ledger::{self, Benchmark},
    load::{self, Workload},
    ops::Ops,
    tooluse,
};

/// The report format `run` writes.
pub const FORMAT: &str = "modelpnt-bench/1";

/// Profiles: name, prompt tokens, output budget, stream counts in turn.
/// One stream is the synchronous strategy.
pub const PROFILES: &[(&str, u32, u32, &[usize])] = &[
    ("short", 256, 128, &[1]),
    ("coding", 4096, 256, &[1]),
    ("document", 16384, 256, &[1]),
    ("concurrency", 4096, 256, &[1, 2, 4, 8]),
];

pub struct RunOptions {
    pub profile: String,
    pub seconds: u32,
    pub input_tokens: Option<u32>,
    pub reasoning: String,
    pub experiment_run: Option<i64>,
    pub variant: Option<String>,
}

pub fn run(ops: &Ops, name: &str, options: &RunOptions) -> Result<Value> {
    if options.profile == "tools" {
        return run_tools(ops, name, &options.reasoning);
    }
    let deployment = ops.ledger.require(name)?;
    let recipe = ops.recipe_for(&deployment)?;
    let (_, input, output, streams) = *PROFILES
        .iter()
        .find(|p| p.0 == options.profile)
        .ok_or_else(|| anyhow!("profiles: short, coding, document, concurrency, tools"))?;
    let input = options.input_tokens.unwrap_or(input);
    if input == 0 || options.seconds == 0 {
        bail!("--input-tokens and --seconds must be positive");
    }
    if !["off", "low", "high"].contains(&options.reasoning.as_str()) {
        bail!("--reasoning is off, low or high");
    }

    let endpoint = Endpoint::new(ops, &recipe)?;
    let entry = endpoint.model_entry()?;
    let vllm = entry["owned_by"] == "vllm";
    let runtime = if vllm { "vllm" } else { "qwengine" };
    let context = entry["max_model_len"]
        .as_u64()
        .map_or_else(|| recipe.runtime(runtime).map(|r| r.context as u64), Ok)?;
    if u64::from(input + output + 512) > context {
        bail!("this workload exceeds the {context}-token context: set a smaller --input-tokens");
    }
    let sampling = sampling(vllm, &options.reasoning);
    let started = ledger::now();
    let mut workload = Workload {
        model: recipe.model_id.clone(),
        words: 0,
        output_tokens: output,
        sampling,
        seed: 42,
        run_tag: format!("{:x}", (started * 1000.0) as u64),
    };

    let stamp = ledger::timestamp(started).replace([' ', ':', '-'], "");
    let out = reports_dir(ops).join(format!("{stamp}-{name}-{}", options.profile));
    fs::create_dir_all(&out)?;
    let window = Duration::from_secs(u64::from(options.seconds));

    let detail = json!({"profile": options.profile, "seconds": options.seconds, "input_tokens": input, "report": out});
    ops.logged(Some(name), "benchmark", detail, || {
        let calibration = load::calibrate(&endpoint, &mut workload, input)?;
        // A report is read by people and other programs, so its own time is
        // RFC 3339 UTC; benchmarks.json keeps GuideLLM's numeric start_time,
        // its own format, which modelpnt also imports. (IFACE-018)
        let metadata = json!({
            "engine": format!("modelpnt {}", env!("CARGO_PKG_VERSION")), "checkpoint": recipe.checkpoint,
            "started_at": ledger::rfc3339(started),
            "model_revision": recipe.revision, "recipe": recipe.name, "deployment": name, "runtime": runtime,
            "profile": options.profile, "seconds_per_strategy": options.seconds, "seed": workload.seed,
            "input_tokens": input, "output_token_budget": output, "reasoning_effort": options.reasoning,
            "context_limit": context, "image": deployment.image, "config": deployment.config_id,
            "data_center": deployment.data_center, "cost_per_hr": deployment.cost_per_hr,
            "experiment_run": options.experiment_run, "variant": options.variant, "calibration": calibration,
        });
        fs::write(
            out.join("metadata.json"),
            serde_json::to_string_pretty(&metadata)? + "\n",
        )?;
        let mut strategies = Vec::new();
        for &n in streams {
            crate::interrupt::check()?;
            let start_time = ledger::now();
            let requests = load::run_strategy(&endpoint, &workload, n, window);
            strategies.push(json!({
                "streams": n, "start_time": start_time, "duration": window.as_secs_f64(),
                "summary": load::summarize(&requests, window),
                "requests": requests.iter().map(load::Request::to_json).collect::<Vec<_>>(),
            }));
            // Write after each strategy, so a stopped run keeps what it has.
            let report = json!({
                "format": FORMAT,
                "workload": {"prompt_tokens": input, "output_tokens": output, "words": workload.words,
                             "seed": workload.seed, "sampling": workload.sampling},
                "benchmarks": strategies,
            });
            fs::write(out.join("benchmarks.json"), serde_json::to_string(&report)? + "\n")?;
            // Kept on disk above; an interrupted window is not a measurement.
            crate::interrupt::check()?;
        }
        let imported = import(ops, &out, Some(name))?;
        Ok(json!({"report": out, "strategies": imported}))
    })
}

/// About how many minutes a run holds the Pod: each strategy's window
/// plus calibration, or the tool-use set's worst case.
pub fn estimate_minutes(profile: &str, seconds: u32) -> u64 {
    if profile == "tools" {
        return 5;
    }
    let strategies = PROFILES.iter().find(|p| p.0 == profile).map_or(1, |p| p.3.len()) as u64;
    (strategies * u64::from(seconds) + 60).div_ceil(60)
}

/// Greedy sampling at the given reasoning effort, in the form each
/// runtime reads.
fn sampling(vllm: bool, reasoning: &str) -> Value {
    if vllm && reasoning == "off" {
        json!({"temperature": 0, "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": false}})
    } else {
        json!({"temperature": 0, "reasoning_effort": reasoning})
    }
}

/// Run the tool-use task set once and record its score beside latency
/// and throughput, in a report like a load run's. (BENCH-002)
fn run_tools(ops: &Ops, name: &str, reasoning: &str) -> Result<Value> {
    let deployment = ops.ledger.require(name)?;
    let recipe = ops.recipe_for(&deployment)?;
    if !["off", "low", "high"].contains(&reasoning) {
        bail!("--reasoning is off, low or high");
    }
    let endpoint = Endpoint::new(ops, &recipe)?;
    let vllm = endpoint.model_entry()?["owned_by"] == "vllm";
    let runtime = if vllm { "vllm" } else { "qwengine" };
    let sampling = sampling(vllm, reasoning);
    let started = ledger::now();
    let stamp = ledger::timestamp(started).replace([' ', ':', '-'], "");
    let out = reports_dir(ops).join(format!("{stamp}-{name}-tools"));
    fs::create_dir_all(&out)?;

    let detail = json!({"profile": "tools", "task_set": tooluse::TASK_SET, "report": out});
    ops.logged(Some(name), "benchmark", detail, || {
        let ask = |body: &Value| endpoint.json("/v1/chat/completions", Some(body), tooluse::TIMEOUT);
        let outcomes = tooluse::run_tasks(&sampling, &recipe.model_id, &ask);
        tooluse::check_reachable(&outcomes)?;
        let seconds = ledger::now() - started;
        let metadata = json!({
            "engine": format!("modelpnt {}", env!("CARGO_PKG_VERSION")), "checkpoint": recipe.checkpoint,
            "started_at": ledger::rfc3339(started),
            "model_revision": recipe.revision, "recipe": recipe.name, "deployment": name, "runtime": runtime,
            "profile": "tools", "reasoning_effort": reasoning, "image": deployment.image,
            "config": deployment.config_id, "data_center": deployment.data_center,
            "cost_per_hr": deployment.cost_per_hr, "task_set": tooluse::TASK_SET,
        });
        fs::write(
            out.join("metadata.json"),
            serde_json::to_string_pretty(&metadata)? + "\n",
        )?;
        let report = json!({
            "format": FORMAT,
            "workload": {"sampling": sampling},
            "benchmarks": [{"streams": 1, "start_time": started, "duration": seconds,
                            "summary": tooluse::summary(&outcomes, seconds)}],
            "quality": tooluse::quality(&outcomes),
        });
        fs::write(out.join("benchmarks.json"), serde_json::to_string(&report)? + "\n")?;
        let imported = import(ops, &out, Some(name))?;
        Ok(json!({"report": out, "quality": report["quality"], "strategies": imported}))
    })
}

/// The folder modelpnt writes benchmark reports to, beside the ledger.
pub fn reports_dir(ops: &Ops) -> PathBuf {
    ops.db_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_default()
        .join("benchmarks")
}

/// A report folder an agent names: resolved inside modelpnt's own reports
/// folder and refused anywhere else, so an agent cannot make the server read
/// a folder of its choosing. A person may import any folder. (family
/// convention 5.2)
pub fn own_report(ops: &Ops, dir: &str) -> Result<PathBuf> {
    let root = fs::canonicalize(reports_dir(ops)).context("there are no benchmark reports yet")?;
    let folder = fs::canonicalize(root.join(dir)).with_context(|| format!("there is no report `{dir}`"))?;
    if !folder.starts_with(&root) || folder == root {
        bail!("`{dir}` is not one of modelpnt's benchmark reports; an agent imports those only, by folder name");
    }
    Ok(folder)
}

/// Read a report folder into the ledger: one of ours, or GuideLLM's. Older
/// folders from the Python CLI work too: their metadata names the image,
/// not the runtime.
pub fn import(ops: &Ops, dir: &Path, deployment: Option<&str>) -> Result<Vec<Value>> {
    let report = dir.join("benchmarks.json");
    let text = fs::read_to_string(&report).with_context(|| format!("no benchmarks.json at {}", report.display()))?;
    let report_json: Value =
        serde_json::from_str(&text).with_context(|| format!("{} is not JSON", report.display()))?;
    let metadata: Value = fs::read_to_string(dir.join("metadata.json"))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or(json!({}));
    let folder = dir.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let profile = metadata["profile"]
        .as_str()
        .map(str::to_string)
        .unwrap_or_else(|| folder.rsplit('-').next().unwrap_or("unknown").to_string());
    let recipe_name = metadata["recipe"].as_str().unwrap_or(crate::ops::DEFAULT_RECIPE);
    let image = metadata["image"]
        .as_str()
        .or(metadata["configured_image"].as_str())
        .or(metadata["configured_deployment"]["RUNPOD_IMAGE"].as_str());
    let runtime = metadata["runtime"].as_str().map(str::to_string).or_else(|| {
        let recipe = ops.recipe_named(recipe_name).ok()?;
        Some(recipe.runtime_for_image(image?, &ops.settings)?.name.clone())
    });
    let mut rows = Vec::new();
    let strategies = if report_json["format"] == FORMAT {
        native_summaries(&report_json)
    } else {
        summaries(&report_json)
    };
    for strategy in strategies {
        let b = Benchmark {
            deployment: deployment
                .map(str::to_string)
                .or(metadata["deployment"].as_str().map(str::to_string)),
            recipe: Some(recipe_name.to_string()),
            runtime: runtime.clone(),
            profile: profile.clone(),
            config_id: metadata["config"].as_str().map(str::to_string),
            experiment_run: metadata["experiment_run"].as_i64(),
            variant: metadata["variant"].as_str().map(str::to_string),
            cost_per_hr: metadata["cost_per_hr"].as_f64(),
            report: dir.to_string_lossy().into_owned(),
            metadata: metadata.clone(),
            // A tool-use run's score and the task set it was scored on. (BENCH-002)
            quality: report_json["quality"]["score"].as_f64(),
            task_set: report_json["quality"]["task_set"].as_str().map(str::to_string),
            ..strategy
        };
        let added = ops.ledger.add_benchmark(&b)?;
        rows.push(json!({
            "quality": b.quality, "task_set": b.task_set,
            "streams": b.streams, "ttft_p50_ms": b.ttft_p50_ms, "ttft_p95_ms": b.ttft_p95_ms,
            "latency_p95_s": b.latency_p95_s, "output_tps": b.output_tps,
            "completed": b.completed, "errored": b.errored, "incomplete": b.incomplete, "new": added,
        }));
    }
    ops.ledger.record(
        &ops.actor,
        deployment,
        "benchmark-import",
        "ok",
        json!({"report": dir, "strategies": rows.len()}),
    )?;
    Ok(rows)
}

/// One summary per strategy in a report `run` wrote.
pub fn native_summaries(report: &Value) -> Vec<Benchmark> {
    let workload = &report["workload"];
    report["benchmarks"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|b| {
            let s = &b["summary"];
            Benchmark {
                streams: b["streams"].as_i64(),
                input_tokens: workload["prompt_tokens"].as_i64(),
                output_budget: workload["output_tokens"].as_i64(),
                seconds: b["duration"].as_f64(),
                ttft_p50_ms: s["ttft_ms"]["p50"].as_f64(),
                ttft_p95_ms: s["ttft_ms"]["p95"].as_f64(),
                itl_p50_ms: s["itl_ms"]["p50"].as_f64(),
                latency_p95_s: s["latency_s"]["p95"].as_f64(),
                output_tps: s["output_tps"].as_f64(),
                completed: s["successful"].as_i64(),
                errored: s["errored"].as_i64(),
                incomplete: s["incomplete"].as_i64(),
                started_at: b["start_time"].as_f64(),
                ..Default::default()
            }
        })
        .collect()
}

/// One summary per strategy in a GuideLLM 0.9 report.
pub fn summaries(report: &Value) -> Vec<Benchmark> {
    let data = &report["config"]["spec"]["data"][0];
    report["benchmarks"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|b| {
            let m = &b["metrics"];
            let pct = |metric: &str, p: &str| m[metric]["successful"]["percentiles"][p].as_f64();
            let strategy = &b["config"]["strategy"];
            Benchmark {
                streams: strategy["streams"]
                    .as_i64()
                    .or(strategy["max_concurrency"].as_i64())
                    .or(Some(1)),
                input_tokens: data["prompt_tokens"].as_i64(),
                output_budget: data["output_tokens"].as_i64(),
                seconds: b["duration"].as_f64(),
                ttft_p50_ms: pct("time_to_first_token_ms", "p50"),
                ttft_p95_ms: pct("time_to_first_token_ms", "p95"),
                itl_p50_ms: pct("inter_token_latency_ms", "p50"),
                latency_p95_s: pct("request_latency", "p95"),
                output_tps: m["output_tokens_per_second"]["successful"]["mean"].as_f64(),
                completed: m["request_totals"]["successful"].as_i64(),
                errored: m["request_totals"]["errored"].as_i64(),
                incomplete: m["request_totals"]["incomplete"].as_i64(),
                started_at: b["start_time"].as_f64(),
                ..Default::default()
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dist(p50: f64, p95: f64) -> Value {
        json!({"successful": {"mean": p50, "percentiles": {"p50": p50, "p95": p95}}, "total": {"mean": p50}})
    }

    #[test]
    fn a_guidellm_report_gives_one_summary_per_strategy() {
        let strategies: Vec<Value> = [1, 2]
            .iter()
            .map(|streams| {
                json!({
                    "config": {"strategy": {"streams": streams}},
                    "duration": 90.0, "start_time": 1000.0 + f64::from(*streams),
                    "metrics": {
                        "request_totals": {"successful": 84, "errored": 0, "incomplete": 1},
                        "time_to_first_token_ms": dist(526.2, 555.3),
                        "inter_token_latency_ms": dist(2.6, 3.0),
                        "request_latency": dist(1.06, 1.21),
                        "output_tokens_per_second": dist(218.2, 218.2),
                    }
                })
            })
            .collect();
        let report = json!({
            "config": {"spec": {"data": [{"prompt_tokens": 4096, "output_tokens": 256}]}},
            "benchmarks": strategies,
        });
        let rows = summaries(&report);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[1].streams, Some(2));
        assert_eq!(rows[0].ttft_p95_ms, Some(555.3));
        assert_eq!(rows[0].latency_p95_s, Some(1.21));
        assert_eq!(rows[0].output_tps, Some(218.2));
        assert_eq!(rows[0].input_tokens, Some(4096));
        assert_eq!(rows[0].incomplete, Some(1));
    }

    #[test]
    fn our_report_gives_one_summary_per_strategy() {
        let requests = [load::Request {
            index: 0,
            start_s: 0.0,
            ttft_s: Some(0.5),
            latency_s: Some(1.0),
            prompt_tokens: Some(256),
            cached_tokens: None,
            output_tokens: Some(128),
            outcome: load::Outcome::Successful,
        }];
        let window = Duration::from_secs(2);
        let report = json!({
            "format": FORMAT, "workload": {"prompt_tokens": 256, "output_tokens": 128},
            "benchmarks": [{"streams": 1, "start_time": 5.0, "duration": 2.0,
                            "summary": load::summarize(&requests, window)}],
        });
        let rows = native_summaries(&report);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].ttft_p50_ms, Some(500.0));
        assert_eq!(rows[0].output_tps, Some(64.0));
        assert_eq!(rows[0].completed, Some(1));
        assert_eq!(rows[0].input_tokens, Some(256));
    }
}

#[cfg(test)]
mod profile_tests {
    use std::{
        io::{BufRead, BufReader, Read, Write},
        net::TcpListener,
        thread,
    };

    use super::*;
    use crate::{ledger::Ledger, settings::Settings};

    /// A chat endpoint on a loopback port that counts each prompt word and
    /// digit as a token, plus a template of 7, and streams four tokens.
    fn endpoint(model: String) -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(stream) = stream else { continue };
                let model = model.clone();
                thread::spawn(move || serve(stream, &model));
            }
        });
        port
    }

    fn serve(mut stream: std::net::TcpStream, model: &str) {
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        // A load worker keeps its connection, so answer request after request.
        loop {
            let mut first = String::new();
            if reader.read_line(&mut first).unwrap_or(0) == 0 {
                return;
            }
            let mut length = 0;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line.trim().is_empty() {
                    break;
                }
                if let Some(n) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    length = n.trim().parse().unwrap_or(0);
                }
            }
            let mut body = vec![0; length];
            if reader.read_exact(&mut body).is_err() {
                return;
            }
            let reply = if first.starts_with("GET /v1/models") {
                json!({"data": [{"id": model}]}).to_string()
            } else {
                let request: Value = serde_json::from_slice(&body).unwrap();
                let prompt = request["messages"][0]["content"].as_str().unwrap();
                let tokens =
                    prompt.split_whitespace().count() + prompt.chars().filter(char::is_ascii_digit).count() + 7;
                let mut events = String::new();
                for word in ["a", "b", "c", "d"] {
                    events += &format!("data: {}\n\n", json!({"choices": [{"delta": {"content": word}}]}));
                }
                events
                    + &format!(
                        "data: {}\n\ndata: [DONE]\n\n",
                        json!({"choices": [], "usage": {"prompt_tokens": tokens, "completion_tokens": 4}})
                    )
            };
            let head = format!("HTTP/1.1 200 OK\r\ncontent-length: {}\r\n\r\n", reply.len());
            if stream.write_all((head + &reply).as_bytes()).is_err() {
                return;
            }
        }
    }

    #[test]
    fn every_load_profile_runs_calibrated_and_stores_a_summary_per_strategy() {
        let recipe = crate::recipe::load("qwen4-35b-a3b").unwrap();
        let port = endpoint(recipe.model_id.clone());
        let dir = std::env::temp_dir().join(format!("modelpnt-profiles-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let ops = Ops {
            settings: Settings::from_pairs(&[("QW_API_KEY", &"x".repeat(32)), ("LOCAL_PORT", &port.to_string())]),
            ledger: Ledger::in_memory().unwrap(),
            actor: "cli".into(),
            recipe: None,
            db_path: dir.join("ledger.sqlite3"),
        };
        // The deployment names the preset it serves, so every benchmark
        // row names the preset it measured. (CONF-002)
        let preset = crate::config::Config::from_settings(&recipe, "qwengine", &ops.settings).unwrap();
        ops.ledger
            .add_preset("cli", &preset.id(), None, &preset.to_text())
            .unwrap();
        ops.ledger
            .save_deployment(&ledger::Deployment {
                name: "qwen4".into(),
                provider: "runpod".into(),
                recipe: recipe.name.clone(),
                runtime: "qwengine".into(),
                resource_id: "pod1".into(),
                config_id: Some(preset.id()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(
            PROFILES.iter().map(|p| p.0).collect::<Vec<_>>(),
            ["short", "coding", "document", "concurrency"]
        );
        for &(profile, prompt_tokens, output_tokens, streams) in PROFILES {
            let ran = run(
                &ops,
                "qwen4",
                &RunOptions {
                    profile: profile.into(),
                    seconds: 3,
                    input_tokens: None,
                    reasoning: "off".into(),
                    experiment_run: None,
                    variant: None,
                },
            )
            .unwrap_or_else(|e| panic!("{profile}: {e:#}"));
            let report = PathBuf::from(ran["report"].as_str().unwrap());

            // The prompt length was calibrated against the endpoint's count.
            let metadata: Value =
                serde_json::from_str(&fs::read_to_string(report.join("metadata.json")).unwrap()).unwrap();
            assert_eq!(metadata["profile"], profile);
            // Its own time is RFC 3339 UTC. (IFACE-018)
            let started_at = metadata["started_at"].as_str().unwrap();
            assert!(
                started_at.len() == 20 && started_at.ends_with('Z') && started_at.as_bytes()[10] == b'T',
                "{started_at}"
            );
            assert_eq!(
                metadata["calibration"]["measured_prompt_tokens"],
                f64::from(prompt_tokens),
                "{profile}"
            );
            let written: Value =
                serde_json::from_str(&fs::read_to_string(report.join("benchmarks.json")).unwrap()).unwrap();
            assert_eq!(written["workload"]["prompt_tokens"], prompt_tokens, "{profile}");
            assert_eq!(written["workload"]["output_tokens"], output_tokens, "{profile}");

            // One stored summary per strategy, each naming the preset.
            let rows: Vec<Value> = ops
                .ledger
                .benchmarks(100)
                .unwrap()
                .into_iter()
                .filter(|b| b["profile"] == profile)
                .collect();
            let mut counts: Vec<i64> = rows.iter().map(|b| b["streams"].as_i64().unwrap()).collect();
            counts.sort_unstable();
            let expected: Vec<i64> = streams.iter().map(|&n| n as i64).collect();
            assert_eq!(counts, expected, "{profile}");
            for row in &rows {
                assert_eq!(row["input_tokens"], prompt_tokens, "{profile}");
                assert_eq!(row["output_budget"], output_tokens, "{profile}");
                assert_eq!(row["errored"], 0, "{profile}: {row}");
                assert_eq!(row["preset_id"], preset.id().as_str(), "{profile}");
                assert_eq!(row["runtime"], "qwengine");
            }
            // Each strategy ran its streams side by side: every worker sent
            // at least one request. How many finished in the window depends
            // on how busy this machine is, so only the profile as a whole
            // must have finished some.
            for (strategy, &n) in written["benchmarks"].as_array().unwrap().iter().zip(streams) {
                assert_eq!(strategy["streams"], n, "{profile}");
                assert!(
                    strategy["requests"].as_array().unwrap().len() >= n,
                    "{profile}: {n} streams"
                );
            }
            let finished: i64 = rows.iter().map(|b| b["completed"].as_i64().unwrap()).sum();
            assert!(finished > 0, "{profile}: {rows:?}");
        }
        // The preset a row names is the configuration that ran.
        let (_, _, text) = ops.ledger.config(&preset.id()).unwrap().unwrap();
        assert_eq!(text, preset.to_text());
        fs::remove_dir_all(&dir).ok();
    }
}

#[cfg(test)]
mod tool_tests {
    use super::*;
    use crate::{ledger::Ledger, settings::Settings};

    #[test]
    fn a_tool_use_report_records_its_score_and_task_set() {
        let dir = std::env::temp_dir().join(format!("modelpnt-tools-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let outcomes = vec![
            tooluse::Outcome {
                id: "a",
                passed: true,
                latency_s: Some(1.0),
                output_tokens: Some(20),
                error: None,
            },
            tooluse::Outcome {
                id: "b",
                passed: false,
                latency_s: Some(2.0),
                output_tokens: Some(20),
                error: None,
            },
        ];
        let report = json!({
            "format": FORMAT, "workload": {},
            "benchmarks": [{"streams": 1, "start_time": 7.0, "duration": 4.0,
                            "summary": tooluse::summary(&outcomes, 4.0)}],
            "quality": tooluse::quality(&outcomes),
        });
        fs::write(dir.join("benchmarks.json"), report.to_string()).unwrap();
        fs::write(dir.join("metadata.json"), json!({"profile": "tools"}).to_string()).unwrap();
        let ops = Ops {
            settings: Settings::default(),
            ledger: Ledger::in_memory().unwrap(),
            actor: "cli".into(),
            recipe: None,
            db_path: dir.join("ledger.sqlite3"),
        };
        import(&ops, &dir, Some("qwen4")).unwrap();
        let rows = ops.ledger.benchmarks(5).unwrap();
        assert_eq!(rows[0]["quality"], 0.5);
        assert_eq!(rows[0]["task_set"], tooluse::TASK_SET);
        assert_eq!(rows[0]["output_tps"], 10.0);
        assert_eq!(rows[0]["profile"], "tools");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn an_older_ledger_gains_the_quality_columns() {
        let path = std::env::temp_dir().join(format!("modelpnt-old-{}.sqlite3", std::process::id()));
        {
            let db = rusqlite::Connection::open(&path).unwrap();
            db.execute_batch(
                "CREATE TABLE benchmarks (id INTEGER PRIMARY KEY, deployment TEXT, recipe TEXT, runtime TEXT,
                 profile TEXT NOT NULL, streams INTEGER, input_tokens INTEGER, output_budget INTEGER,
                 seconds REAL, ttft_p50_ms REAL, ttft_p95_ms REAL, itl_p50_ms REAL, latency_p95_s REAL,
                 output_tps REAL, completed INTEGER, errored INTEGER, incomplete INTEGER, started_at REAL,
                 config_id TEXT, experiment_run INTEGER, variant TEXT, cost_per_hr REAL,
                 report TEXT NOT NULL, metadata TEXT NOT NULL, UNIQUE(report, streams, started_at));
                 INSERT INTO benchmarks (profile, report, metadata) VALUES ('short', 'old', '{}');",
            )
            .unwrap();
        }
        let ledger = Ledger::open(&path).unwrap();
        let rows = ledger.benchmarks(5).unwrap();
        assert_eq!(rows.len(), 1, "the old row is kept");
        assert!(rows[0].get("quality").is_none(), "a load row carries no quality (A3)");
        drop(ledger);
        for suffix in ["", "-wal", "-shm"] {
            fs::remove_file(format!("{}{suffix}", path.display())).ok();
        }
    }
}

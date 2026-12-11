//! Load benchmarks with GuideLLM, and their summaries in the ledger.
//! (BENCH-001, MIG-003)
//!
//! Ported from the Python CLI's `benchmark.py`. Inputs are synthetic with
//! seed 42 and are counted with the checkpoint's own tokenizer, downloaded
//! at the pinned revision and checked against pinned SHA-256 sums.
//! GuideLLM gets the endpoint key in a private temporary file and no other
//! secret. (SAFE-003)

use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};

use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::{
    endpoint::Endpoint,
    http,
    ledger::{self, Benchmark},
    ops::Ops,
    recipe::Recipe,
    settings::PROVIDER_SECRETS,
};

pub const GUIDELLM_VERSION: &str = "0.9.0";

/// Profiles: input tokens, output budget, GuideLLM profile.
pub const PROFILES: &[(&str, u32, u32, &str)] = &[
    ("short", 256, 128, "kind=synchronous"),
    ("coding", 4096, 256, "kind=synchronous"),
    ("document", 16384, 256, "kind=synchronous"),
    ("concurrency", 4096, 256, r#"{"kind":"concurrent","streams":[1,2,4,8]}"#),
];

pub struct RunOptions {
    pub profile: String,
    pub seconds: u32,
    pub input_tokens: Option<u32>,
    pub reasoning: String,
    pub experiment_run: Option<i64>,
    pub variant: Option<String>,
}

/// Download, or reuse, the pinned tokenizer files; returns the folder
/// GuideLLM runs in (it resolves the model ID as a subfolder).
pub fn prepare_tokenizer(recipe: &Recipe, data_dir: &Path) -> Result<PathBuf> {
    let parent = data_dir.join("tokenizer").join(&recipe.revision);
    let dir = parent.join(&recipe.model_id);
    fs::create_dir_all(&dir)?;
    let agent = http::remote(Duration::from_secs(90));
    for (name, digest) in &recipe.tokenizer.files {
        let target = dir.join(name);
        if fs::read(&target).is_ok_and(|bytes| hex(&Sha256::digest(&bytes)) == *digest) {
            continue;
        }
        let path = if recipe.tokenizer.path.is_empty() {
            name.clone()
        } else {
            format!("{}/{name}", recipe.tokenizer.path)
        };
        let url = format!(
            "https://huggingface.co/{}/resolve/{}/{path}",
            recipe.checkpoint, recipe.revision
        );
        let mut response = agent
            .get(&url)
            .call()
            .with_context(|| format!("cannot download {name}"))?;
        if response.status().as_u16() != 200 {
            bail!("downloading {name} answered HTTP {}", response.status().as_u16());
        }
        let bytes = response
            .body_mut()
            .with_config()
            .limit(64 * 1024 * 1024)
            .read_to_vec()?;
        if hex(&Sha256::digest(&bytes)) != *digest {
            bail!("the pinned checksum failed for {name}");
        }
        fs::write(&target, bytes)?;
    }
    Ok(parent)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn guidellm(ops: &Ops) -> String {
    ops.settings.get_or("GUIDELLM", "guidellm").to_string()
}

/// Holds the endpoint key for GuideLLM and removes it afterwards.
struct KeyFile(PathBuf);

impl KeyFile {
    fn new(key: &str) -> Result<KeyFile> {
        let dir = std::env::temp_dir().join(format!("modelpnt-{}-{}", std::process::id(), ledger::now() as u64));
        fs::create_dir(&dir)?;
        let path = dir.join("api_key");
        let mut options = fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
            fs::set_permissions(&dir, fs::Permissions::from_mode(0o700))?;
            options.mode(0o600);
        }
        use std::io::Write;
        options.open(&path)?.write_all(key.as_bytes())?;
        Ok(KeyFile(path))
    }
}

impl Drop for KeyFile {
    fn drop(&mut self) {
        fs::remove_file(&self.0).ok();
        if let Some(dir) = self.0.parent() {
            fs::remove_dir(dir).ok();
        }
    }
}

pub fn run(ops: &Ops, name: &str, options: &RunOptions) -> Result<Value> {
    let deployment = ops.ledger.require(name)?;
    let recipe = ops.recipe_for(&deployment)?;
    let (_, input, output, profile) = *PROFILES
        .iter()
        .find(|p| p.0 == options.profile)
        .ok_or_else(|| anyhow!("profiles: short, coding, document, concurrency"))?;
    let input = options.input_tokens.unwrap_or(input);
    if input == 0 || options.seconds == 0 {
        bail!("--input-tokens and --seconds must be positive");
    }
    if !["off", "low", "high"].contains(&options.reasoning.as_str()) {
        bail!("--reasoning is off, low or high");
    }
    let version = Command::new(guidellm(ops)).arg("--version").output();
    let version = version.map(|o| String::from_utf8_lossy(&o.stdout).to_string() + &String::from_utf8_lossy(&o.stderr));
    match version {
        Err(_) => {
            bail!("cannot run guidellm: install guidellm=={GUIDELLM_VERSION} (Linux, macOS or WSL) or set GUIDELLM")
        }
        Ok(text) if !text.contains(GUIDELLM_VERSION) => {
            eprintln!(
                "warning: results were recorded with GuideLLM {GUIDELLM_VERSION}; this one says {}",
                text.trim()
            )
        }
        Ok(_) => {}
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
    let sampling = if vllm && options.reasoning == "off" {
        json!({"temperature": 0, "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": false}})
    } else {
        json!({"temperature": 0, "reasoning_effort": options.reasoning})
    };
    let mut warm = sampling.clone();
    warm["model"] = json!(recipe.model_id);
    warm["messages"] = json!([{"role": "user", "content": "Reply with OK."}]);
    warm["max_tokens"] = json!(32);
    endpoint.json("/v1/chat/completions", Some(&warm), Duration::from_secs(120))?;

    let data_dir = ops.db_path.parent().map(Path::to_path_buf).unwrap_or_default();
    let tokenizer = prepare_tokenizer(&recipe, &data_dir)?;
    let stamp = ledger::timestamp(ledger::now()).replace([' ', ':', '-'], "");
    let out = data_dir
        .join("benchmarks")
        .join(format!("{stamp}-{name}-{}", options.profile));
    fs::create_dir_all(&out)?;
    let metadata = json!({
        "guide_llm": GUIDELLM_VERSION, "checkpoint": recipe.checkpoint, "model_revision": recipe.revision,
        "recipe": recipe.name, "deployment": name, "runtime": runtime, "profile": options.profile,
        "seconds_per_strategy": options.seconds, "seed": 42, "input_tokens": input, "output_token_budget": output,
        "reasoning_effort": options.reasoning, "context_limit": context, "image": deployment.image,
        "config": deployment.config_id, "data_center": deployment.data_center, "cost_per_hr": deployment.cost_per_hr,
        "experiment_run": options.experiment_run, "variant": options.variant,
    });
    fs::write(
        out.join("metadata.json"),
        serde_json::to_string_pretty(&metadata)? + "\n",
    )?;

    let detail = json!({"profile": options.profile, "seconds": options.seconds, "input_tokens": input, "report": out});
    ops.logged(Some(name), "benchmark", detail, || {
        let key = KeyFile::new(ops.settings.endpoint_key()?)?;
        let mut body = sampling.clone();
        body["ignore_eos"] = json!(false);
        let backend = json!({
            "kind": "openai_http", "target": endpoint.base(), "model": recipe.model_id,
            "request_format": "/v1/chat/completions", "api_key_file": key.0, "timeout": 300,
            "extras": {"body": body},
        });
        let output_arg = |kind: &str, file: &str| json!({"kind": kind, "path": out.join(file)}).to_string();
        let mut command = Command::new(guidellm(ops));
        command
            .args(["run", "--backend", &backend.to_string()])
            .args([
                "--data",
                &format!("kind=synthetic_text,prompt_tokens={input},output_tokens={output}"),
            ])
            .args(["--profile", profile])
            .args([
                "--constraint",
                &format!("kind=max_duration,seconds={}", options.seconds),
            ])
            .args(["--seed", "kind=static,value=42"])
            .args(["--output", &output_arg("json", "benchmarks.json")])
            .args(["--output", &output_arg("csv", "benchmarks.csv")])
            .current_dir(&tokenizer)
            .env("NO_PROXY", "127.0.0.1,localhost")
            .env("no_proxy", "127.0.0.1,localhost")
            .env("HF_HUB_OFFLINE", "1")
            .env("HF_HUB_DISABLE_TELEMETRY", "1");
        for secret in PROVIDER_SECRETS.iter().chain(&["QW_API_KEY"]) {
            command.env_remove(secret);
        }
        let status = command.status().context("cannot run guidellm")?;
        drop(key);
        if !status.success() {
            bail!(
                "guidellm exited with {status}; partial reports are in {}",
                out.display()
            );
        }
        let imported = import(ops, &out, Some(name))?;
        Ok(json!({"report": out, "strategies": imported}))
    })
}

/// Read a GuideLLM report folder into the ledger. Older folders from the
/// Python CLI work too: their metadata names the image, not the runtime.
pub fn import(ops: &Ops, dir: &Path, deployment: Option<&str>) -> Result<Vec<Value>> {
    let report = dir.join("benchmarks.json");
    let text = fs::read_to_string(&report).with_context(|| format!("no GuideLLM report at {}", report.display()))?;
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
    for strategy in summaries(&report_json) {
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
            ..strategy
        };
        let added = ops.ledger.add_benchmark(&b)?;
        rows.push(json!({
            "streams": b.streams, "ttft_p50_ms": b.ttft_p50_ms, "ttft_p95_ms": b.ttft_p95_ms,
            "latency_p95_s": b.latency_p95_s, "output_tps": b.output_tps,
            "completed": b.completed, "errored": b.errored, "incomplete": b.incomplete, "new": added,
        }));
    }
    ops.ledger.record(
        ops.actor,
        deployment,
        "benchmark-import",
        "ok",
        json!({"report": dir, "strategies": rows.len()}),
    )?;
    Ok(rows)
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
    fn the_key_file_is_removed() {
        let path = {
            let key = KeyFile::new("test-key").unwrap();
            assert_eq!(fs::read_to_string(&key.0).unwrap(), "test-key");
            key.0.clone()
        };
        assert!(!path.exists());
    }
}

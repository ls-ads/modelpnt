//! Experiments: try several configurations on one deployment, benchmark
//! each the same way, and rank them. (EXP-001..004)
//!
//! An experiment is a small INI file: the deployment, a base
//! configuration, the variants (each a few changed values), the benchmark
//! profiles, and what "best" means. Its version is the hash of its text;
//! every run is kept in the ledger with that text, so `experiment rerun`
//! repeats it exactly, and every benchmark row names the configuration ID
//! it measured.
//!
//! Moving between variants replaces the container's image and environment
//! on the same Pod, so the model cache on the volume is reused and each
//! variant's cold start is measured from that request to the endpoint
//! answering.

use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::{bench, config::Config, endpoint, ledger, ops::Ops, tunnel};

#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub name: String,
    pub version: String,
    pub text: String,
    pub deployment: String,
    pub base: Option<String>,
    pub runtime: Option<String>,
    pub profiles: Vec<String>,
    pub seconds: u32,
    pub objective: Objective,
    pub max_ttft_p95_ms: Option<f64>,
    pub max_error_rate: f64,
    pub ready_timeout: Duration,
    pub variants: Vec<(String, BTreeMap<String, String>)>,
}

/// What the ranking puts first.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Objective {
    /// Lowest compute cost per million output tokens at the best throughput.
    Cost,
    /// Lowest p95 time to first token on one stream.
    Latency,
    /// Highest aggregate output tokens per second.
    Throughput,
    /// Shortest time from reconfiguration to a ready endpoint.
    ColdStart,
}

pub fn parse(text: &str) -> Result<Plan> {
    let mut head = BTreeMap::new();
    let mut variants: Vec<(String, BTreeMap<String, String>)> = Vec::new();
    let mut section = String::new();
    for (number, line) in text.lines().enumerate() {
        let line = line.trim().trim_start_matches('\u{feff}');
        if line.is_empty() || line.starts_with([';', '#']) {
            continue;
        }
        if let Some(name) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            section = name.trim().to_string();
            if let Some(variant) = section.strip_prefix("variant.") {
                if variants.iter().any(|(n, _)| n == variant) {
                    bail!("variant `{variant}` appears twice");
                }
                variants.push((variant.to_string(), BTreeMap::new()));
            } else if section != "experiment" {
                bail!("unknown section [{section}]: use [experiment] and [variant.NAME]");
            }
            continue;
        }
        let (k, v) = line
            .split_once('=')
            .ok_or_else(|| anyhow!("line {} is not `key = value`", number + 1))?;
        let (k, v) = (k.trim().to_string(), v.trim().to_string());
        match section.as_str() {
            "experiment" => {
                head.insert(k, v);
            }
            _ if section.starts_with("variant.") => {
                variants.last_mut().expect("a variant").1.insert(k, v);
            }
            _ => bail!("line {} sits outside a section", number + 1),
        }
    }
    let get = |k: &str| head.get(k).map(String::as_str).filter(|v| !v.is_empty());
    if variants.is_empty() {
        bail!("an experiment needs at least one [variant.NAME]");
    }
    let profiles: Vec<String> = get("profiles")
        .unwrap_or("short")
        .split(',')
        .map(|p| p.trim().to_string())
        .collect();
    for p in &profiles {
        if !bench::PROFILES.iter().any(|(name, ..)| name == p) {
            bail!("unknown profile `{p}`: short, coding, document or concurrency");
        }
    }
    let objective = match get("objective").unwrap_or("cost") {
        "cost" => Objective::Cost,
        "latency" | "ttft" => Objective::Latency,
        "throughput" => Objective::Throughput,
        "cold-start" | "coldstart" => Objective::ColdStart,
        other => bail!("objective `{other}`: cost, latency, throughput or cold-start"),
    };
    let number = |k: &str| {
        get(k)
            .map(|v| v.parse::<f64>().map_err(|_| anyhow!("`{k}` must be a number")))
            .transpose()
    };
    // The same bounds a benchmark and a wait take on their own, so an
    // experiment file cannot hold a Pod longer than those can. (BENCH-001)
    let bounded = |k: &str, default: f64, low: f64, high: f64| -> Result<f64> {
        let value = number(k)?.unwrap_or(default);
        if !(low..=high).contains(&value) {
            bail!("`{k}` must be from {low} to {high}");
        }
        Ok(value)
    };
    let seconds = bounded("seconds", 60.0, 1.0, 900.0)? as u32;
    let ready_timeout = Duration::from_secs(bounded("ready_timeout", 1800.0, 1.0, 3600.0)? as u64);
    let digest = Sha256::digest(text.replace("\r\n", "\n").as_bytes());
    Ok(Plan {
        name: get("name")
            .ok_or_else(|| anyhow!("[experiment] needs `name`"))?
            .to_string(),
        version: digest.iter().take(6).map(|b| format!("{b:02x}")).collect(),
        text: text.to_string(),
        deployment: get("deployment").unwrap_or(crate::ops::DEFAULT_NAME).to_string(),
        base: get("base").map(str::to_string),
        runtime: get("runtime").map(str::to_string),
        profiles,
        seconds,
        objective,
        max_ttft_p95_ms: number("max_ttft_p95_ms")?,
        max_error_rate: number("max_error_rate")?.unwrap_or(0.02),
        ready_timeout,
        variants,
    })
}

/// The configuration each variant would run, without touching anything.
/// Planning works before the deployment exists, from the default recipe,
/// so an experiment file can be checked and shared on its own.
pub fn configs(ops: &Ops, plan: &Plan) -> Result<Vec<(String, Config)>> {
    let deployment = ops.ledger.deployment(&plan.deployment)?;
    let recipe = match &deployment {
        Some(d) => ops.recipe_for(d)?,
        None => ops.recipe_named(crate::ops::DEFAULT_RECIPE)?,
    };
    let deployed_runtime = deployment
        .as_ref()
        .map_or(recipe.default_runtime.as_str(), |d| d.runtime.as_str());
    let base = match &plan.base {
        Some(key) => {
            let (_, _, text) = ops
                .ledger
                .config(key)?
                .ok_or_else(|| anyhow!("there is no configuration `{key}`"))?;
            Config::parse(&text)?
        }
        None => Config::from_settings(
            &recipe,
            plan.runtime.as_deref().unwrap_or(deployed_runtime),
            &ops.settings,
        )?,
    };
    base.check(&recipe)?;
    plan.variants
        .iter()
        .map(|(name, changes)| {
            Ok((
                name.clone(),
                base.with(changes, &recipe, &ops.settings)
                    .with_context(|| format!("variant {name}"))?,
            ))
        })
        .collect()
}

pub fn describe(ops: &Ops, plan: &Plan) -> Result<Value> {
    let variants: Vec<Value> = configs(ops, plan)?
        .iter()
        .map(|(name, c)| json!({"variant": name, "preset_id": c.id(), "runtime": c.runtime, "engine": c.engine}))
        .collect();
    Ok(json!({
        "name": plan.name, "text_id": plan.version, "deployment": plan.deployment,
        "profiles": plan.profiles, "seconds": plan.seconds, "objective": format!("{:?}", plan.objective),
        "variants": variants,
        "estimate": format!("about {} minutes of GPU time plus one restart per variant",
                            plan.variants.len() * plan.profiles.len() * (plan.seconds as usize * 4 / 60 + 1)),
    }))
}

/// Run every variant and rank them.
pub fn run(ops: &Ops, plan: &Plan) -> Result<Value> {
    // Even a run that cannot begin says what the Pod is doing; it changed
    // nothing, so the Pod is only read. (OPS-004)
    let begun = configs(ops, plan).and_then(|variants| {
        let run_id = ops
            .ledger
            .start_experiment(&plan.name, &plan.version, &plan.text, &plan.deployment)?;
        Ok((variants, run_id))
    });
    let (variants, run_id) = match begun {
        Ok(begun) => begun,
        Err(error) => return Err(error.context(pod_sentence(&pod_now(ops, plan, false)))),
    };
    let mut measured = Vec::new();
    let outcome = (|| -> Result<()> {
        for (name, config) in &variants {
            eprintln!("experiment {run_id}: variant {name} (config {})", config.id());
            measured.push(run_variant(ops, plan, run_id, name, config)?);
        }
        Ok(())
    })();
    let ranking = rank(plan, &measured);
    // Every exit says what the Pod is doing, from the provider. (OPS-004)
    let pod = pod_now(ops, plan, outcome.is_err());
    let status = if outcome.is_ok() { "done" } else { "failed" };
    let booked = (|| -> Result<()> {
        ops.ledger.finish_experiment(run_id, status, &ranking)?;
        ops.ledger.record(
            &ops.actor,
            Some(&plan.deployment),
            "experiment",
            status,
            json!({"run_id": run_id, "name": plan.name, "text_id": plan.version, "winner": ranking[0]["variant"]}),
        )?;
        Ok(())
    })();
    finish(outcome, booked, &pod)?;
    Ok(json!({"run_id": run_id, "text_id": plan.version, "ranking": ranking, "pod": pod}))
}

/// End an experiment: any error, the run's own or the ledger's, ends with
/// the sentence on what the Pod is doing, so no exit leaves it unsaid.
/// (OPS-004)
fn finish(outcome: Result<()>, booked: Result<()>, pod: &Value) -> Result<()> {
    match (outcome, booked) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(error), Ok(())) => Err(error.context(pod_sentence(pod))),
        (Ok(()), Err(books)) => Err(books
            .context("the experiment ran, but recording its end failed")
            .context(pod_sentence(pod))),
        (Err(error), Err(books)) => Err(error
            .context(format!("recording its end failed too ({books:#})"))
            .context(pod_sentence(pod))),
    }
}

/// After an experiment: a finished one leaves its Pod serving the last
/// variant, since the deployment was serving before it began; a failed or
/// interrupted one stops a Pod still running, so it bills nothing more,
/// keeping its volume. Either way the Pod's state is read back from the
/// provider and returned. (OPS-004)
fn pod_after(ops: &Ops, plan: &Plan, provider: &dyn crate::provider::Provider, pod: &str, failed: bool) -> Value {
    let read = |stop: Option<String>| match provider.instance(pod) {
        Ok(now) => json!({"resource_id": pod, "state": now.status, "stop_error": stop}),
        Err(error) => {
            json!({"resource_id": pod, "state": "unknown", "error": format!("{error:#}"), "stop_error": stop})
        }
    };
    let running = provider.instance(pod).map(|now| now.status == "RUNNING");
    if !failed || matches!(running, Ok(false)) {
        return read(None);
    }
    let reason = if crate::interrupt::requested() {
        "interrupted"
    } else {
        "experiment failed"
    };
    let stopped = ops.logged(
        Some(&plan.deployment),
        "stop",
        json!({"resource_id": pod, "reason": reason}),
        || crate::provider::stop(provider, pod).map(|()| json!({})),
    );
    read(stopped.err().map(|e| format!("{e:#}")))
}

/// The deployment's Pod after a run, read from the provider: stopped
/// first if the run `failed` (see `pod_after`).
fn pod_now(ops: &Ops, plan: &Plan, failed: bool) -> Value {
    match ops.ledger.require(&plan.deployment) {
        Ok(deployment) => match ops.provider(&deployment.provider) {
            Ok(provider) => pod_after(ops, plan, provider.as_ref(), &deployment.resource_id, failed),
            Err(error) => json!({"state": "unknown", "error": format!("{error:#}")}),
        },
        Err(error) => json!({"state": "unknown", "error": format!("{error:#}")}),
    }
}

/// One line for the person on what the Pod is doing now.
fn pod_sentence(pod: &Value) -> String {
    let id = pod["resource_id"].as_str().unwrap_or("the deployment's Pod");
    match (pod["state"].as_str(), pod["stop_error"].as_str()) {
        (_, Some(error)) => {
            format!("Pod {id} could not be stopped ({error}): it is billing; stop it with `modelpnt stop` now")
        }
        (Some("RUNNING"), None) => format!("Pod {id} is running and billing; stop it with `modelpnt stop` when done"),
        (Some("unknown") | None, None) => format!("Pod {id}'s state is unknown: check `modelpnt instance list` now"),
        (Some(state), None) => format!("Pod {id} is {state}: it bills no compute; its volume stays"),
    }
}

/// Read back, inside the running container, each engine setting the
/// variant changes, and record what was seen: without it a ranking cannot
/// show that its variants ran differently. A setting that did not arrive
/// stops the experiment. Only the variant's own keys are read; their values
/// are engine settings, never secrets (CONF-004). (EXP-001)
fn settings_reached(
    ops: &Ops,
    plan: &Plan,
    variant: &str,
    pod: &str,
    provider: &dyn crate::provider::Provider,
    env: &BTreeMap<String, String>,
) -> Result<()> {
    let changed = plan
        .variants
        .iter()
        .find(|(name, _)| name == variant)
        .map(|(_, values)| {
            values
                .keys()
                .filter(|k| env.contains_key(*k))
                .cloned()
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    if changed.is_empty() {
        return Ok(());
    }
    let mut seen = serde_json::Map::new();
    let checked = (|| -> Result<()> {
        for key in &changed {
            let value = provider
                .exec(pod, &["printenv", key])
                .with_context(|| format!("cannot read {key} inside the container"))?;
            let value = value.trim().to_string();
            seen.insert(key.clone(), json!(value));
            if value != env[key] {
                bail!(
                    "variant {variant}: the container has {key}={value:?}, not {:?}",
                    env[key]
                );
            }
        }
        Ok(())
    })();
    let outcome = if checked.is_ok() { "ok" } else { "error" };
    ops.ledger.record(
        &ops.actor,
        Some(&plan.deployment),
        "settings-check",
        outcome,
        json!({"variant": variant, "seen": seen}),
    )?;
    checked
}

fn run_variant(ops: &Ops, plan: &Plan, run_id: i64, variant: &str, config: &Config) -> Result<Value> {
    let mut deployment = ops.ledger.require(&plan.deployment)?;
    let recipe = ops.recipe_for(&deployment)?;
    ops.ledger
        .add_preset(&ops.actor, &config.id(), None, &config.to_text())?;
    let settings = config.apply(&recipe, &ops.settings)?;
    let provider = ops.provider(&deployment.provider)?;
    let mut env = recipe.pod_env(&settings)?;
    // The runtime's own context setting: `pod_env` sends only the engine's,
    // and the vLLM image reads its context from VLLM_CONTEXT, so without
    // this a variant's context never reaches its container.
    let runtime = recipe.runtime(&config.runtime)?;
    if let Some(name) = &runtime.context_env {
        env.insert(name.clone(), runtime.context_for(&settings)?.to_string());
    }

    let requested = ledger::now();
    let current = provider.instance(&deployment.resource_id)?;
    if current.status != "RUNNING" {
        bail!("start the deployment before running an experiment on it");
    }
    let changed = deployment.config_id.as_deref() != Some(config.id().as_str());
    if changed {
        ops.logged(
            Some(&plan.deployment),
            "reconfigure",
            json!({"preset_id": config.id(), "variant": variant}),
            || provider.reconfigure(&deployment.resource_id, &config.image, &env),
        )?;
    }
    deployment.runtime = config.runtime.clone();
    deployment.image = Some(config.image.clone());
    deployment.config_id = Some(config.id());
    deployment.requested_at = Some(requested);
    ops.ledger.save_deployment(&deployment)?;

    let (ready, child, instance) =
        ready_or_stop(ops, plan, variant, &deployment, provider.as_ref(), changed, requested)?;
    let result = (|| -> Result<Value> {
        settings_reached(ops, plan, variant, &deployment.resource_id, provider.as_ref(), &env)?;
        crate::interrupt::check()?;
        endpoint::smoke(ops, &plan.deployment).with_context(|| format!("variant {variant} failed its smoke test"))?;
        for profile in &plan.profiles {
            crate::interrupt::check()?;
            bench::run(
                ops,
                &plan.deployment,
                &bench::RunOptions {
                    profile: profile.clone(),
                    seconds: plan.seconds,
                    input_tokens: None,
                    reasoning: "off".into(),
                    experiment_run: Some(run_id),
                    variant: Some(variant.to_string()),
                },
            )?;
        }
        Ok(
            json!({"variant": variant, "preset_id": config.id(), "cold_start_s": ready,
                  "cost_per_hr": instance.cost_per_hr.or(deployment.cost_per_hr)}),
        )
    })();
    if let Some(mut c) = child {
        c.kill().ok();
        c.wait().ok();
    }
    let mut summary = result?;
    summary["benchmarks"] = json!(
        ops.ledger
            .experiment_benchmarks(run_id)?
            .into_iter()
            .filter(|b| b["variant"] == variant)
            .collect::<Vec<_>>()
    );
    Ok(summary)
}

/// Score each variant and put the best first. A variant that breaks a
/// limit (errors, latency) is ranked after every one that keeps them.
pub fn rank(plan: &Plan, measured: &[Value]) -> Value {
    let mut scored: Vec<Value> = measured
        .iter()
        .map(|m| {
            let rows: Vec<&Value> = m["benchmarks"].as_array().into_iter().flatten().collect();
            let best_tps = rows.iter().filter_map(|b| b["output_tps"].as_f64()).fold(0.0, f64::max);
            let single = rows.iter().filter(|b| b["streams"].as_i64().unwrap_or(1) == 1);
            let ttft_p95 = single
                .filter_map(|b| b["ttft_p95_ms"].as_f64())
                .fold(None, |a: Option<f64>, x| Some(a.map_or(x, |a| a.max(x))));
            let (done, failed) = rows.iter().fold((0, 0), |(d, f), b| {
                (
                    d + b["completed"].as_i64().unwrap_or(0),
                    f + b["errored"].as_i64().unwrap_or(0),
                )
            });
            let error_rate = if done + failed > 0 {
                failed as f64 / (done + failed) as f64
            } else {
                0.0
            };
            let cost = ledger::cost_per_million(m["cost_per_hr"].as_f64(), Some(best_tps));
            let mut broken = Vec::new();
            if error_rate > plan.max_error_rate {
                broken.push(format!("error rate {:.1}%", error_rate * 100.0));
            }
            if let (Some(limit), Some(seen)) = (plan.max_ttft_p95_ms, ttft_p95)
                && seen > limit
            {
                broken.push(format!("TTFT p95 {seen:.0} ms"));
            }
            json!({
                "variant": m["variant"], "preset_id": m["preset_id"], "cold_start_s": m["cold_start_s"],
                "best_output_tps": best_tps, "ttft_p95_ms_one_stream": ttft_p95, "error_rate": error_rate,
                "cost_per_hr": m["cost_per_hr"], "cost_per_million_output_tokens": cost, "limits_broken": broken,
            })
        })
        .collect();
    let key = |v: &Value| -> f64 {
        let n = |k: &str| v[k].as_f64();
        match plan.objective {
            Objective::Cost => n("cost_per_million_output_tokens").unwrap_or(f64::MAX),
            Objective::Latency => n("ttft_p95_ms_one_stream").unwrap_or(f64::MAX),
            Objective::Throughput => -n("best_output_tps").unwrap_or(0.0),
            Objective::ColdStart => n("cold_start_s").unwrap_or(f64::MAX),
        }
    };
    scored.sort_by(|a, b| {
        let broken = |v: &Value| v["limits_broken"].as_array().is_some_and(|l| !l.is_empty());
        broken(a).cmp(&broken(b)).then(key(a).total_cmp(&key(b)))
    });
    if scored.is_empty() {
        return json!([{"variant": null}]);
    }
    json!(scored)
}

/// Wait for a variant's Pod to answer: its SSH address, then the endpoint
/// through a fresh tunnel. Returns the seconds from the lifecycle request
/// and the tunnel it opened.
/// Wait for the variant, and if it never becomes ready, or the wait is
/// interrupted, stop the Pod (its volume stays) and say so, so it bills
/// no further. (EXP-001, COLD-002, OPS-004)
fn ready_or_stop(
    ops: &Ops,
    plan: &Plan,
    variant: &str,
    deployment: &crate::ledger::Deployment,
    provider: &dyn crate::provider::Provider,
    changed: bool,
    requested: f64,
) -> Result<(f64, Option<std::process::Child>, crate::provider::Instance)> {
    let error = match wait_ready(ops, plan, variant, deployment, provider, changed, requested) {
        Ok(found) => return Ok(found),
        Err(error) => error,
    };
    let reason = if crate::interrupt::requested() {
        "interrupted"
    } else {
        "variant never became ready"
    };
    let stopped = ops.logged(
        Some(&plan.deployment),
        "stop",
        json!({"resource_id": deployment.resource_id, "reason": reason}),
        || crate::provider::stop(provider, &deployment.resource_id).map(|()| json!({})),
    );
    Err(match stopped {
        Ok(_) => error.context("the Pod was stopped so it bills no further; its volume stays"),
        Err(_) => error.context(format!(
            "stopping Pod {} failed too: stop it with `modelpnt stop` now",
            deployment.resource_id
        )),
    })
}

fn wait_ready(
    ops: &Ops,
    plan: &Plan,
    variant: &str,
    deployment: &crate::ledger::Deployment,
    provider: &dyn crate::provider::Provider,
    changed: bool,
    requested: f64,
) -> Result<(f64, Option<std::process::Child>, crate::provider::Instance)> {
    // The SSH address can change with the container: wait for it, then
    // reopen the tunnel for this variant only.
    let started = Instant::now();
    let instance = loop {
        let instance = provider.instance(&deployment.resource_id)?;
        if instance.status == "RUNNING"
            && instance.ssh.is_some()
            && (!changed || started.elapsed() > Duration::from_secs(10))
        {
            break instance;
        }
        if started.elapsed() > plan.ready_timeout {
            bail!("variant {variant}: the Pod did not come back within the ready timeout");
        }
        crate::interrupt::sleep(Duration::from_secs(5))?;
    };
    let mut child = None;
    let ready = loop {
        if child.is_none()
            && let Ok(tunnel_plan) = tunnel::plan(ops, &plan.deployment)
        {
            child = tunnel::spawn(&tunnel_plan, &ops.settings).ok();
        }
        let left = plan.ready_timeout.saturating_sub(started.elapsed());
        match endpoint::wait(ops, &plan.deployment, left.min(Duration::from_secs(60))) {
            Ok(_) => break ledger::now() - requested,
            // An interrupt is not a slow start: it ends the wait at once.
            Err(_) if !left.is_zero() && !crate::interrupt::requested() => {
                // SSH may have started before sshd did; try a fresh tunnel.
                if let Some(mut c) = child.take() {
                    c.kill().ok();
                    c.wait().ok();
                }
            }
            Err(error) => {
                // Close this variant's tunnel too, so no ssh outlives it.
                if let Some(mut c) = child.take() {
                    c.kill().ok();
                    c.wait().ok();
                }
                return Err(error.context(format!("variant {variant} never became ready")));
            }
        }
    };
    Ok((ready, child, instance))
}

#[cfg(test)]
mod tests {
    use super::*;

    const FILE: &str = "[experiment]\nname = kv sweep\nprofiles = short, concurrency\nobjective = cost\nmax_ttft_p95_ms = 1000\n\n[variant.base]\n\n[variant.kv4]\nQW_KV = k8v4\n";

    #[test]
    fn experiments_parse_and_are_versioned_by_their_text() {
        let plan = parse(FILE).unwrap();
        assert_eq!(plan.variants.len(), 2);
        assert_eq!(plan.variants[1].1["QW_KV"], "k8v4");
        assert_eq!(plan.profiles, ["short", "concurrency"]);
        assert_eq!(plan.version, parse(&FILE.replace('\n', "\r\n")).unwrap().version);
        assert_ne!(plan.version, parse(&FILE.replace("k8v4", "k4v4")).unwrap().version);
        assert!(parse("[experiment]\nname = x\n").is_err());
        assert!(parse(&FILE.replace("short", "marathon")).is_err());
        assert!(parse(&FILE.replace("[variant.kv4]", "[variant.base]")).is_err());
    }

    #[test]
    fn ranking_puts_cheapest_first_and_limit_breakers_last() {
        let plan = parse(FILE).unwrap();
        let bench = |tps: f64, ttft: f64, errors: i64| json!([{"streams": 1, "output_tps": tps, "ttft_p95_ms": ttft, "completed": 100, "errored": errors}]);
        let measured = [
            json!({"variant": "slow", "cost_per_hr": 1.0, "benchmarks": bench(100.0, 500.0, 0)}),
            json!({"variant": "fast", "cost_per_hr": 1.0, "benchmarks": bench(300.0, 400.0, 0)}),
            json!({"variant": "fastest-but-laggy", "cost_per_hr": 1.0, "benchmarks": bench(400.0, 5000.0, 0)}),
        ];
        let ranking = rank(&plan, &measured);
        let order: Vec<&str> = ranking
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["variant"].as_str().unwrap())
            .collect();
        assert_eq!(order, ["fast", "slow", "fastest-but-laggy"]);
        let cost = ranking[0]["cost_per_million_output_tokens"].as_f64().unwrap();
        assert!((cost - 1_000_000.0 / (3600.0 * 300.0)).abs() < 1e-9);
    }

    #[test]
    fn every_objective_ranks_by_its_own_measure() {
        let mut plan = parse(FILE).unwrap();
        plan.max_ttft_p95_ms = None;
        let variant = |name: &str, tps: f64, ttft: f64, cold: f64| {
            json!({"variant": name, "cost_per_hr": 1.0, "cold_start_s": cold,
                   "benchmarks": [{"streams": 1, "output_tps": tps, "ttft_p95_ms": ttft, "completed": 100, "errored": 0}]})
        };
        // Each variant wins on exactly one measure.
        let measured = [
            variant("quick-start", 100.0, 900.0, 30.0),
            variant("low-latency", 200.0, 100.0, 300.0),
            variant("high-throughput", 400.0, 600.0, 200.0),
        ];
        let mut first = |objective| {
            plan.objective = objective;
            rank(&plan, &measured)[0]["variant"].as_str().unwrap().to_string()
        };
        assert_eq!(first(Objective::ColdStart), "quick-start");
        assert_eq!(first(Objective::Latency), "low-latency");
        assert_eq!(first(Objective::Throughput), "high-throughput");
        assert_eq!(first(Objective::Cost), "high-throughput", "same price, most tokens");
        // A variant over the error-rate limit goes last whatever the objective.
        let mut failing = measured.to_vec();
        failing[0]["benchmarks"][0]["errored"] = json!(50);
        plan.objective = Objective::ColdStart;
        assert_eq!(rank(&plan, &failing)[2]["variant"], "quick-start");
    }

    #[test]
    fn an_experiment_cannot_hold_a_pod_past_the_benchmark_limits() {
        let file = |extra: &str| format!("[experiment]\nname = x\nprofiles = short\n{extra}\n[variant.a]\n");
        assert!(parse(&file("seconds = 900")).is_ok());
        assert!(
            parse(&file("seconds = 901"))
                .unwrap_err()
                .to_string()
                .contains("from 1 to 900")
        );
        assert!(parse(&file("seconds = 0")).is_err());
        assert!(parse(&file("ready_timeout = 3601")).is_err());
        assert!(parse(&file("ready_timeout = 1e9")).is_err());
    }

    /// A container that answers `printenv` from a fixed environment, is
    /// running but never shows an SSH address, and logs any action taken.
    struct Container(
        BTreeMap<String, String>,
        std::sync::Mutex<Vec<String>>,
        /// How many stops fail before one works.
        std::sync::Mutex<u32>,
    );

    fn container(env: &[(&str, &str)]) -> Container {
        Container(
            env.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
            std::sync::Mutex::new(Vec::new()),
            std::sync::Mutex::new(0),
        )
    }

    impl crate::provider::Provider for Container {
        fn name(&self) -> &'static str {
            "fake"
        }
        fn create_instance(
            &self,
            _: &crate::recipe::Recipe,
            _: &crate::provider::InstanceSpec,
        ) -> Result<crate::provider::Instance> {
            unreachable!()
        }
        fn instance(&self, id: &str) -> Result<crate::provider::Instance> {
            let stopped = self.1.lock().unwrap().iter().any(|a| a.starts_with("Stop"));
            Ok(crate::provider::Instance {
                id: id.into(),
                status: if stopped { "EXITED" } else { "RUNNING" }.into(),
                ..Default::default()
            })
        }
        fn instances(&self) -> Result<Vec<crate::provider::Instance>> {
            unreachable!()
        }
        fn act(
            &self,
            id: &str,
            action: crate::provider::Action,
            _: Option<&str>,
        ) -> Result<Option<crate::provider::Instance>> {
            let mut failing = self.2.lock().unwrap();
            if *failing > 0 {
                *failing -= 1;
                anyhow::bail!("HTTP 502");
            }
            self.1.lock().unwrap().push(format!("{action:?} {id}"));
            Ok(None)
        }
        fn set_image(&self, _: &str, _: &str) -> Result<crate::provider::Instance> {
            unreachable!()
        }
        fn reconfigure(&self, _: &str, _: &str, _: &BTreeMap<String, String>) -> Result<crate::provider::Instance> {
            unreachable!()
        }
        fn exec(&self, _: &str, command: &[&str]) -> Result<String> {
            assert_eq!(command[0], "printenv", "only the variant's settings are read");
            self.0.get(command[1]).cloned().ok_or_else(|| anyhow!("exit code 1"))
        }
        fn volumes(&self) -> Result<Vec<crate::provider::Volume>> {
            unreachable!()
        }
        fn volume(&self, _: &str) -> Result<crate::provider::Volume> {
            unreachable!()
        }
        fn create_volume(&self, _: &str, _: &str, _: u32, _: &str) -> Result<crate::provider::Volume> {
            unreachable!()
        }
        fn delete_volume(&self, _: &str) -> Result<()> {
            unreachable!()
        }
        fn locations(&self) -> Result<Vec<crate::provider::Location>> {
            unreachable!()
        }
        fn cpu_flavors(&self) -> Result<Vec<crate::provider::CpuFlavor>> {
            unreachable!()
        }
    }

    #[test]
    fn a_variant_is_measured_only_once_its_settings_reached_the_container() {
        let ops = Ops {
            settings: crate::settings::Settings::default(),
            ledger: crate::ledger::Ledger::in_memory().unwrap(),
            actor: "cli".into(),
            recipe: None,
            db_path: std::env::temp_dir().join("modelpnt-experiment-test.sqlite3"),
        };
        let plan = parse(FILE).unwrap();
        let sent = BTreeMap::from([
            ("QW_KV".to_string(), "k8v4".to_string()),
            ("QW_API_KEY".to_string(), "never read back".to_string()),
        ]);
        let arrived = container(&[("QW_KV", "k8v4")]);
        settings_reached(&ops, &plan, "kv4", "pod1", &arrived, &sent).unwrap();
        let event = &ops.ledger.events(None, 1).unwrap()[0];
        assert_eq!(event["kind"], "settings-check");
        assert_eq!(event["detail"]["seen"], json!({"QW_KV": "k8v4"}), "{event}");

        // The base variant changes nothing, so nothing is read.
        settings_reached(&ops, &plan, "base", "pod1", &container(&[]), &sent).unwrap();

        // A setting that did not arrive stops the variant before it is measured.
        let stale = container(&[("QW_KV", "k8v8")]);
        let error = settings_reached(&ops, &plan, "kv4", "pod1", &stale, &sent).unwrap_err();
        assert!(format!("{error:#}").contains("QW_KV=\"k8v8\""), "{error:#}");
    }

    #[test]
    fn an_interrupt_while_a_variant_starts_stops_the_pod() {
        let ops = Ops {
            settings: crate::settings::Settings::default(),
            ledger: crate::ledger::Ledger::in_memory().unwrap(),
            actor: "cli".into(),
            recipe: None,
            db_path: std::env::temp_dir().join("modelpnt-experiment-interrupt.sqlite3"),
        };
        let plan = parse(FILE).unwrap();
        let deployment = crate::ledger::Deployment {
            name: "qwen4".into(),
            resource_id: "pod1".into(),
            ..Default::default()
        };
        let pod = container(&[]);
        crate::interrupt::raise_for_test();
        let error = ready_or_stop(&ops, &plan, "kv4", &deployment, &pod, true, ledger::now()).unwrap_err();
        let text = format!("{error:#}");
        assert!(text.contains("interrupted") && text.contains("stopped"), "{text}");
        assert_eq!(*pod.1.lock().unwrap(), ["Stop pod1"], "the Pod bills no further");
        assert_eq!(
            ops.ledger.events(None, 1).unwrap()[0]["detail"]["reason"],
            "interrupted"
        );
    }

    #[test]
    fn every_experiment_exit_says_what_the_pod_is_doing() {
        let ops = Ops {
            settings: crate::settings::Settings::default(),
            ledger: crate::ledger::Ledger::in_memory().unwrap(),
            actor: "cli".into(),
            recipe: None,
            db_path: std::env::temp_dir().join("modelpnt-experiment-exit.sqlite3"),
        };
        let plan = parse(FILE).unwrap();

        // Finished: the Pod keeps serving the last variant, and says so.
        let pod = container(&[]);
        let after = pod_after(&ops, &plan, &pod, "pod1", false);
        assert_eq!(after["state"], "RUNNING");
        assert!(pod.1.lock().unwrap().is_empty(), "a finished experiment stops nothing");
        assert!(pod_sentence(&after).contains("running and billing"), "{after}");

        // Failed: a running Pod is stopped, and the state is read back.
        let pod = container(&[]);
        let after = pod_after(&ops, &plan, &pod, "pod1", true);
        assert_eq!(*pod.1.lock().unwrap(), ["Stop pod1"]);
        assert_eq!(after["state"], "EXITED");
        assert!(pod_sentence(&after).contains("bills no compute"), "{after}");
        assert_eq!(
            ops.ledger.events(None, 1).unwrap()[0]["detail"]["reason"],
            "experiment failed"
        );

        // Already stopped (a variant that never became ready): not stopped twice.
        let after = pod_after(&ops, &plan, &pod, "pod1", true);
        assert_eq!(pod.1.lock().unwrap().len(), 1);
        assert_eq!(after["state"], "EXITED");

        // Interrupted: stopped, with the reason recorded.
        let pod = container(&[]);
        crate::interrupt::raise_for_test();
        pod_after(&ops, &plan, &pod, "pod1", true);
        assert_eq!(*pod.1.lock().unwrap(), ["Stop pod1"]);
        assert_eq!(
            ops.ledger.events(None, 1).unwrap()[0]["detail"]["reason"],
            "interrupted"
        );

        // A state nobody could read is said to be unknown.
        assert!(pod_sentence(&json!({"resource_id": "pod1", "state": "unknown"})).contains("instance list"));
    }

    #[test]
    fn a_stop_is_retried_and_every_exit_names_the_pod() {
        let ops = Ops {
            settings: crate::settings::Settings::default(),
            ledger: crate::ledger::Ledger::in_memory().unwrap(),
            actor: "cli".into(),
            recipe: None,
            db_path: std::env::temp_dir().join("modelpnt-experiment-retry.sqlite3"),
        };
        let plan = parse(FILE).unwrap();

        // Two failed stops, then one that works: the Pod is stopped.
        let pod = container(&[]);
        *pod.2.lock().unwrap() = 2;
        let after = pod_after(&ops, &plan, &pod, "pod1", true);
        assert_eq!(after["state"], "EXITED", "{after}");

        // Three failed stops: said to be billing, with what to do.
        let pod = container(&[]);
        *pod.2.lock().unwrap() = 3;
        let after = pod_after(&ops, &plan, &pod, "pod1", true);
        assert!(pod_sentence(&after).contains("could not be stopped"), "{after}");

        // Whatever fails at the end, the Pod's state is the error's last word.
        let state = json!({"resource_id": "pod1", "state": "RUNNING"});
        let said = |r: Result<()>| format!("{}", r.unwrap_err());
        let books = || Err(anyhow!("the ledger is locked"));
        assert!(said(finish(Err(anyhow!("smoke failed")), Ok(()), &state)).contains("Pod pod1 is running"));
        assert!(said(finish(Ok(()), books(), &state)).contains("Pod pod1 is running"));
        assert!(said(finish(Err(anyhow!("smoke failed")), books(), &state)).contains("Pod pod1 is running"));
        assert!(finish(Ok(()), Ok(()), &state).is_ok());
    }

    #[test]
    fn an_experiment_that_cannot_begin_still_says_what_the_pod_is_doing() {
        let ops = Ops {
            settings: crate::settings::Settings::default(),
            ledger: crate::ledger::Ledger::in_memory().unwrap(),
            actor: "cli".into(),
            recipe: None,
            db_path: std::env::temp_dir().join("modelpnt-experiment-early.sqlite3"),
        };
        let mut plan = parse(FILE).unwrap();
        // Its base configuration is missing, so no variant can be made.
        plan.base = Some("no-such-config".into());
        let text = format!("{:#}", run(&ops, &plan).unwrap_err());
        assert!(text.contains("no configuration `no-such-config`"), "{text}");
        assert!(text.contains("instance list"), "the Pod's state, here unknown: {text}");
    }

    #[test]
    fn an_experiments_limits_are_the_benchmarks_and_the_waits_own() {
        // The limits a benchmark and a wait take on their own, from the
        // operation table both faces check.
        let limits = |op: &str, param: &str| match crate::table::find(op).unwrap().param(param).unwrap().kind {
            crate::table::Kind::Int { min, max } => (min, max),
            other => panic!("{op}.{param} is {other:?}"),
        };
        let file = |extra: &str| format!("[experiment]\nname = x\nprofiles = short\n{extra}\n[variant.a]\n");
        for (key, (op, param)) in [
            ("seconds", ("run_benchmark", "seconds")),
            ("ready_timeout", ("wait", "timeout_s")),
        ] {
            let (min, max) = limits(op, param);
            assert!(parse(&file(&format!("{key} = {min}"))).is_ok(), "{key} = {min}");
            assert!(parse(&file(&format!("{key} = {max}"))).is_ok(), "{key} = {max}");
            for outside in [min - 1, max + 1] {
                let error = parse(&file(&format!("{key} = {outside}"))).unwrap_err().to_string();
                assert!(
                    error.contains(&format!("from {min} to {max}")),
                    "{key} = {outside}: {error}"
                );
            }
        }
        // The bounds reach the plan as given, at both edges.
        let plan = parse(&file("ready_timeout = 3600\nseconds = 1")).unwrap();
        assert_eq!(plan.ready_timeout, Duration::from_secs(3600));
        assert_eq!(plan.seconds, 1);
        assert_eq!(
            parse(&file("ready_timeout = 1")).unwrap().ready_timeout,
            Duration::from_secs(1)
        );
        assert!(parse(&file("ready_timeout = -5")).is_err());
    }

    #[test]
    fn an_experiment_moves_the_pod_between_runtimes() {
        let recipe = crate::recipe::load("qwen4-35b-a3b").unwrap();
        // The Pod as the provider sees it: running until a stop.
        let status = std::sync::Arc::new(std::sync::Mutex::new("RUNNING".to_string()));
        let seen_status = status.clone();
        let (api, seen) = crate::fanout::stand_in::serve(move |method, path, body| {
            let pod = |status: &str| json!({"id": "pod1", "name": "modelpnt-qwen4", "status": status, "cost": 0.89});
            match (method, path) {
                ("GET", "/pods/pod1") => (200, pod(&seen_status.lock().unwrap())),
                ("PATCH", "/pods/pod1") => (200, pod("RUNNING")),
                ("POST", "/pods/pod1/action") => {
                    if body["action"] == "stop" {
                        *seen_status.lock().unwrap() = "EXITED".into();
                    }
                    (200, json!({}))
                }
                _ => (404, json!({"code": "not_found"})),
            }
        });
        // Changing a Pod's settings resends the SSH public key; a throwaway.
        let dir = std::env::temp_dir().join(format!("modelpnt-experiment-runtimes-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("id_test.pub"), "ssh-ed25519 AAAAtest modelpnt-test\n").unwrap();
        let key_path = dir.join("id_test").to_string_lossy().into_owned();
        let ops = Ops {
            settings: crate::settings::Settings::from_pairs(&[
                ("QW_API_KEY", &"x".repeat(32)),
                ("RUNPOD_API_KEY", "rpa_test"),
                ("MODELPNT_RUNPOD_API", &api),
                ("SSH_KEY_PATH", &key_path),
            ]),
            ledger: crate::ledger::Ledger::in_memory().unwrap(),
            actor: "cli".into(),
            recipe: None,
            db_path: dir.join("ledger.sqlite3"),
        };
        let base = Config::from_settings(&recipe, "qwengine", &ops.settings).unwrap();
        ops.ledger
            .save_deployment(&crate::ledger::Deployment {
                name: "qwen4".into(),
                provider: "runpod".into(),
                recipe: recipe.name.clone(),
                runtime: "qwengine".into(),
                resource_id: "pod1".into(),
                config_id: Some(base.id()),
                ..Default::default()
            })
            .unwrap();
        let plan = parse(
            "[experiment]\nname = runtimes\nready_timeout = 1\nseconds = 1\n\n[variant.vllm]\nruntime = vllm\nVLLM_CONTEXT = 4096\n\n[variant.qwengine]\n",
        )
        .unwrap();

        // Each variant runs its own runtime, image and engine settings.
        let planned = describe(&ops, &plan).unwrap();
        let runtimes: Vec<&str> = planned["variants"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["runtime"].as_str().unwrap())
            .collect();
        assert_eq!(runtimes, ["vllm", "qwengine"]);
        let variants = configs(&ops, &plan).unwrap();
        let vllm = &variants[0].1;
        assert_eq!(vllm.image, recipe.runtime("vllm").unwrap().image);
        assert_eq!(variants[1].1.image, recipe.runtime("qwengine").unwrap().image);
        assert_eq!(variants[1].1.id(), base.id(), "the base variant is what is deployed");

        // Run: the Pod is reconfigured to the other runtime's image. This
        // stand-in never shows an SSH address, so the variant never becomes
        // ready, and the Pod is stopped rather than left billing.
        let error = format!("{:#}", run(&ops, &plan).unwrap_err());
        assert!(
            error.contains("never became ready") || error.contains("did not come back"),
            "{error}"
        );
        let patches: Vec<Value> = seen
            .lock()
            .unwrap()
            .iter()
            .filter(|(m, p, _)| m == "PATCH" && p == "/pods/pod1")
            .map(|(_, _, b)| b.clone())
            .collect();
        assert_eq!(patches.len(), 1, "{patches:?}");
        assert_eq!(patches[0]["image"], vllm.image.as_str());
        assert_eq!(
            patches[0]["env"]["VLLM_CONTEXT"], "4096",
            "the variant's context reaches its container"
        );
        let deployment = ops.ledger.require("qwen4").unwrap();
        assert_eq!(deployment.runtime, "vllm");
        assert_eq!(deployment.image.as_deref(), Some(vllm.image.as_str()));
        assert_eq!(deployment.config_id, Some(vllm.id()));
        let events = ops.ledger.events(Some("qwen4"), 50).unwrap();
        let reconfigured = events.iter().find(|e| e["kind"] == "reconfigure").unwrap();
        assert_eq!(reconfigured["detail"]["variant"], "vllm");
        assert_eq!(reconfigured["detail"]["preset_id"], vllm.id().as_str());
        assert!(
            crate::fanout::stand_in::saw(&seen, "POST", "/pods/pod1/action") && *status.lock().unwrap() == "EXITED",
            "stopped"
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}

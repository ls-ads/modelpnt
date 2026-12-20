//! Every operation in the table, run the same way for both faces.
//! (IFACE-001, IFACE-007, IFACE-008)
//!
//! The MCP server calls this after its power and confirm checks; the CLI
//! turns its flags into the same arguments and calls it too. So a CLI
//! command's `--json` is the MCP result by construction: same validation,
//! same defaults, same paging, same report of what a write changed.

use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::{
    bench, endpoint, experiment, fanout,
    install::{self, For},
    ops::{DeployOptions, Ops},
    provider::Action,
    table::{self, Op, Power},
};

/// Run one operation. `args` are checked against the table first.
pub fn call(ops: &Ops, tool: &str, args: &Value, reader: For) -> Result<Value> {
    let op = table::find(tool).ok_or_else(|| anyhow!("modelpnt has no operation `{tool}`"))?;
    if op.needs_confirm() && args["confirm"] != true {
        // A benchmark says how long it would hold the Pod. (BENCH-002)
        let how_long = match tool {
            "run_benchmark" => format!(
                " It would hold the Pod busy for about {} minutes.",
                bench::estimate_minutes(
                    args["profile"].as_str().unwrap_or_default(),
                    args["seconds"].as_u64().unwrap_or(90) as u32
                )
            ),
            _ => String::new(),
        };
        bail!(
            "`{tool}` spends money or cannot be undone: confirm it with --yes, or confirm: true over MCP, once the person agrees.{how_long}"
        );
    }
    // Checked after confirmation, so a missing `confirm` gets the sentence
    // that says what it would cost.
    op.check(args).map_err(|e| anyhow!(e))?;
    // A write reports what it changed: the ledger events it recorded.
    // (family convention 7.10)
    let before = (!op.hints.read_only && !op.dry_run(args))
        .then(|| ops.ledger.last_event_id())
        .transpose()?;
    // An argument left out that the person has a default for is filled in
    // here, for both faces, and the result says which were. (defaults)
    let (args, defaults_used) = crate::defaults::fill(&ops.settings, op, args)?;
    let args = &args;
    let mut value = route(ops, op, args, reader)?;
    if !defaults_used.is_empty() && value.is_object() {
        value["defaults_used"] = json!(defaults_used);
    }
    if let Some(before) = before {
        let events = ops.ledger.events_after(before)?;
        if !value.is_object() {
            value = json!({"items": value});
        }
        value["changed"] = json!({
            "event_ids": events.iter().map(|e| e["event_id"].clone()).collect::<Vec<_>>(),
            "kinds": events.iter().map(|e| e["kind"].clone()).collect::<Vec<_>>(),
        });
    }
    Ok(value)
}

fn route(ops: &Ops, op: &Op, args: &Value, reader: For) -> Result<Value> {
    let arg = |name: &str| op.arg(args, name);
    let text = |name: &str| arg(name).as_str().map(str::to_string);
    let int = |name: &str| arg(name).as_i64().unwrap_or_default();
    let name = text("name").unwrap_or_default();
    let limit = int("limit").max(0) as usize;
    let cursor = text("cursor");
    let query = query_key(op.name, args);
    // Lists fetch one page past the cursor, plus one row to know if more remain.
    let page = |rows: Vec<Value>| page(rows, limit, cursor.as_deref(), &query);
    let enough = || -> Result<u32> { Ok((offset(cursor.as_deref(), &query)? + limit + 1) as u32) };
    let items = |v: Value| v.as_array().cloned().unwrap_or_default();
    let list = |name: &str| -> Vec<String> {
        items(arg(name).clone())
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect()
    };
    match op.name {
        "status" => ops.status(),
        "balance" => crate::runpod_balance::check(&ops.settings),
        "plan_build" | "run_build" | "show_build" | "list_builds" | "cancel_build" => {
            crate::builds::call(ops, op.name, args)
        }
        "plan_job" | "add_job" | "run_job" | "show_job" | "list_jobs" | "cancel_job" | "remove_job" => {
            crate::jobs::call(ops, op.name, args)
        }
        "add_workspace" | "show_workspace" | "list_workspaces" | "plan_workspace" | "remove_workspace"
        | "add_worker" | "show_worker" | "list_workers" | "remove_worker" | "start_worker" | "stop_worker"
        | "set_runner" | "plan_task" | "run_task" | "show_task" | "list_tasks" | "wait_task" | "cancel_task"
        | "list_artifacts" | "pull_artifact" => crate::tasks::call(ops, op.name, args),
        "status_colab" | "run_colab" | "show_colab" | "stop_colab" | "plan_session" | "start_session"
        | "show_session" | "stop_session" => {
            crate::colab_jobs::call(ops, op.name, args, crate::inputs::time_for(reader))
        }
        "plan_input" | "add_input" => crate::inputs::call(ops, op.name, args, reader),
        "plan_batch" | "run_batch" | "show_batch" | "stop_batch" => {
            crate::batches::call(ops, op.name, args, crate::inputs::time_for(reader))
        }
        "plan_podsession" | "start_podsession" | "show_podsession" | "stop_podsession" | "run_podjob"
        | "show_podjob" | "wait_podjob" | "pull_podjob" => {
            crate::batches::sessions::call(ops, op.name, args, crate::inputs::time_for(reader))
        }
        "list_podsessions" => page(crate::batches::sessions::sessions(ops)?),
        "plan_pipeline" | "run_pipeline" | "show_pipeline" | "stop_pipeline" => {
            crate::pipelines::call(ops, op.name, args, crate::inputs::time_for(reader))
        }
        "list_pipelines" => {
            let mut listed = page(crate::pipelines::runs(ops)?)?;
            listed["defined"] = json!(crate::pipelines::definitions(ops));
            Ok(listed)
        }
        "send_input" => crate::pipelines::send_input(ops, args),
        "list_batches" => page(crate::batches::runs(ops)?),
        "list_colabs" => page(crate::colab_jobs::runs(ops)?),
        "list_sessions" => page(crate::colab_sessions::sessions(ops)?),
        "quota_google" => crate::provider::google_quota(&ops.settings, args["region"].as_str()),
        "list_recipes" if arg("kind") == "batch" => page(ops.batch_recipes()?),
        "list_recipes" => page(items(ops.recipes()?)),
        "list_deployments" => page(items(ops.deployments()?)),
        "show_deployment" => ops.show_deployment(&name),
        "adopt" => ops.adopt(
            &name,
            &text("resource_id").unwrap_or_default(),
            &text("recipe").unwrap_or_default(),
        ),
        "list_events" => page(ops.ledger.events(args["name"].as_str(), enough()?)?),
        "list_benchmarks" => page(ops.ledger.benchmarks(enough()?)?),
        "import_benchmarks" => {
            let mut reports = Vec::new();
            for dir in arg("dirs").as_array().into_iter().flatten().filter_map(Value::as_str) {
                let folder = match reader {
                    For::Person { .. } => std::path::PathBuf::from(dir),
                    For::Agent => bench::own_report(ops, dir)?,
                };
                reports.push(json!({"report": dir, "strategies": bench::import(ops, &folder, None)?}));
            }
            Ok(json!({"imported": reports}))
        }
        "list_presets" => page(ops.ledger.configs()?),
        "show_preset" => crate::mcp::show_preset(ops, &text("preset").unwrap_or_default()),
        "add_preset" => match text("text") {
            Some(shared) => {
                if args.get("runtime").is_some() || args.get("set").is_some() {
                    bail!("add_preset takes text, or runtime and set, not both");
                }
                crate::mcp::add_preset_text(ops, &shared, text("label").as_deref())
            }
            None => {
                let changes = arg("set")
                    .as_object()
                    .map(|m| {
                        m.iter()
                            .map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_string()))
                            .collect()
                    })
                    .unwrap_or_default();
                crate::mcp::save_config(
                    ops,
                    &name,
                    text("runtime").as_deref(),
                    text("label").as_deref(),
                    &changes,
                )
            }
        },
        "plan_experiment" => experiment::describe(ops, &experiment::parse(&text("text").unwrap_or_default())?),
        "list_experiments" => page(ops.ledger.experiments(enough()?)?),
        "show_experiment" => {
            let run_id = int("run_id");
            let mut recorded = ops
                .ledger
                .experiment(run_id)?
                .with_context(|| format!("there is no experiment run {run_id}"))?;
            recorded["benchmarks"] = json!(ops.ledger.experiment_benchmarks(run_id)?);
            Ok(recorded)
        }
        "list_locations" => page(items(ops.locations(&text("recipe").unwrap_or_default())?)),
        "list_instances" => page(items(ops.instances()?)),
        "list_volumes" => page(items(ops.volumes()?)),
        "add_volume" => ops.volume_create(
            &text("recipe").unwrap_or_default(),
            text("data_center").as_deref(),
            text("provider").as_deref(),
        ),
        "terminate_instance" => {
            ops.instance_terminate(&text("pod_id").unwrap_or_default(), text("provider").as_deref())
        }
        "remove_volume" => ops.volume_remove(&text("volume_id").unwrap_or_default(), text("provider").as_deref()),
        "plan_caches" => crate::cache::plan(ops, &text("recipe").unwrap_or_default(), &list("data_centers")),
        "add_caches" => crate::cache::add(
            ops,
            &text("recipe").unwrap_or_default(),
            &list("data_centers"),
            Duration::from_secs(int("timeout_minutes") as u64 * 60),
        ),
        "list_caches" => {
            let listed = crate::cache::list(ops)?;
            let mut paged = page(items(listed["items"].clone()))?;
            paged["monthly_usd"] = listed["monthly_usd"].clone();
            Ok(paged)
        }
        "remove_cache" => crate::cache::remove(ops, &text("cache").unwrap_or_default()),
        "diagnose" => ops.diagnose(&name),
        "show_log" => Ok(json!({"log": ops.logs(&name, int("lines") as u32)?})),
        "install" => {
            let mut allow = Vec::new();
            for word in arg("allow").as_array().into_iter().flatten().filter_map(Value::as_str) {
                allow.push(
                    Power::named(word)
                        .ok_or_else(|| anyhow!("`allow` takes {}, not `{word}`", Power::WORDS.join(", ")))?,
                );
            }
            let scope = text("scope").unwrap_or_else(|| "user".into());
            let deny = arg("deny");
            let deny: Vec<&str> = deny
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .collect();
            install::snippet(
                ops,
                &name,
                &text("target").unwrap_or_default(),
                reader,
                &allow,
                &scope,
                &deny,
            )
        }
        "wait" => endpoint::wait(ops, &name, Duration::from_secs(int("timeout_s") as u64)),
        "smoke" => endpoint::smoke(ops, &name),
        "start" => ops.act(&name, Action::Start),
        "stop" => ops.act(&name, Action::Stop),
        "restart" => ops.act(&name, Action::Restart),
        "switch" => ops.switch(&name, &text("runtime").unwrap_or_default()),
        "terminate" => ops.act(&name, Action::Terminate),
        "deploy"
            if matches!(reader, For::Agent)
                && text("preset").is_some_and(|p| ops.ledger.config(&p).ok().flatten().is_none()) =>
        {
            // A person may name a preset file; an agent names a saved preset
            // only, so the server never reads a path an agent chose.
            bail!(
                "there is no preset `{}` in the ledger; add it with add_preset first",
                text("preset").unwrap_or_default()
            )
        }
        "plan_deploy" => crate::plan_deploy(
            ops,
            &name,
            text("recipe").as_deref(),
            text("preset").as_deref(),
            DeployOptions {
                provider: text("provider"),
                runtime: text("runtime"),
                data_center: text("data_center"),
                volume_id: text("volume_id"),
            },
        ),
        "deploy" => crate::cli_deploy(
            ops,
            &name,
            text("recipe").as_deref(),
            text("preset").as_deref(),
            DeployOptions {
                provider: text("provider"),
                runtime: text("runtime"),
                data_center: text("data_center"),
                volume_id: text("volume_id"),
            },
        ),
        "fanout" => fanout::search(
            ops,
            fanout::Request {
                name: &name,
                recipe: &text("recipe").unwrap_or_default(),
                runtime: text("runtime").as_deref(),
                selectors: arg("regions")
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect(),
                interval: Duration::from_secs(int("interval_s") as u64),
                cleanup: arg("cleanup") == true,
            },
        ),
        "run_benchmark" => bench::run(
            ops,
            &name,
            &bench::RunOptions {
                profile: text("profile").unwrap_or_default(),
                seconds: int("seconds") as u32,
                input_tokens: args["input_tokens"].as_u64().map(|v| v as u32),
                reasoning: text("reasoning").unwrap_or_default(),
                experiment_run: None,
                variant: None,
            },
        ),
        "run_experiment" => experiment::run(ops, &experiment::parse(&text("text").unwrap_or_default())?),
        "rerun_experiment" => {
            let run_id = int("run_id");
            let recorded = ops
                .ledger
                .experiment(run_id)?
                .with_context(|| format!("there is no experiment run {run_id}"))?;
            experiment::run(ops, &experiment::parse(recorded["text"].as_str().unwrap_or_default())?)
        }
        // The one documented exception to running every operation here: a
        // tunnel is a long-lived ssh child, which the MCP server holds across
        // calls (open_tunnel, close_tunnel) and the CLI holds until Ctrl-C
        // (`tunnel open`). Over MCP they pass the same table check of power
        // and arguments as every tool; the CLI is the person and takes only
        // the deployment name. Only the holding differs. (convention audit 2)
        "open_tunnel" | "close_tunnel" => bail!(
            "{} is held by the MCP server; on the CLI run `modelpnt tunnel open`",
            op.name
        ),
        other => unreachable!("the table's operation `{other}` has no route"),
    }
}

/// What a cursor is bound to: the operation and every argument except the
/// cursor and the page size. (A11)
pub(crate) fn query_key(tool: &str, args: &Value) -> String {
    let mut args = args.clone();
    if let Some(map) = args.as_object_mut() {
        map.remove("cursor");
        map.remove("limit");
    }
    let digest = Sha256::digest(format!("{tool}\n{args}").as_bytes());
    digest.iter().take(6).map(|b| format!("{b:02x}")).collect()
}

/// One page of a list, and the opaque cursor for the next, which is null on
/// the last page. (family convention 7.9, A1, A11)
pub(crate) fn page(rows: Vec<Value>, limit: usize, cursor: Option<&str>, query: &str) -> Result<Value> {
    let start = offset(cursor, query)?;
    if cursor.is_some() && start >= rows.len() {
        bail!("`cursor` is past the end of this list; start again without it");
    }
    let more = rows.len() > start + limit;
    let items: Vec<Value> = rows.into_iter().skip(start).take(limit).collect();
    let next = more.then(|| URL_SAFE_NO_PAD.encode(format!("{query}:{}", start + limit)));
    Ok(json!({"items": items, "next_cursor": next}))
}

/// The offset a cursor names, if this server gave it for this query.
fn offset(cursor: Option<&str>, query: &str) -> Result<usize> {
    let Some(cursor) = cursor else { return Ok(0) };
    let text = URL_SAFE_NO_PAD
        .decode(cursor)
        .ok()
        .and_then(|b| String::from_utf8(b).ok())
        .ok_or_else(|| anyhow!("`cursor` is not one this server gave; start again without it"))?;
    let (bound, n) = text
        .split_once(':')
        .ok_or_else(|| anyhow!("`cursor` is not one this server gave; start again without it"))?;
    if bound != query {
        bail!("`cursor` belongs to a different list or filter; start again without it");
    }
    n.parse()
        .map_err(|_| anyhow!("`cursor` is not one this server gave; start again without it"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pages_follow_their_cursor_to_the_end() {
        let rows: Vec<Value> = (0..5).map(|n| json!({"n": n})).collect();
        let q = query_key("list_events", &json!({"name": "a", "limit": 2}));
        let first = page(rows.clone(), 2, None, &q).unwrap();
        assert_eq!(first["items"], json!([{"n": 0}, {"n": 1}]));
        let next = first["next_cursor"].as_str().unwrap().to_string();
        let second = page(rows.clone(), 2, Some(&next), &q).unwrap();
        assert_eq!(second["items"][0]["n"], 2);
        let last = page(rows.clone(), 2, second["next_cursor"].as_str(), &q).unwrap();
        assert_eq!(last["items"], json!([{"n": 4}]));
        assert!(last["next_cursor"].is_null());
        assert!(page(rows.clone(), 2, Some("nonsense"), &q).is_err());
        // Bound to its query: another filter or list refuses it; the page
        // size may change. (A11)
        let other = query_key("list_events", &json!({"name": "b"}));
        assert!(page(rows.clone(), 2, Some(&next), &other).is_err());
        assert_eq!(query_key("list_events", &json!({"name": "a", "limit": 9})), q);
        // A cursor past the end is refused, not answered with nothing.
        let far = URL_SAFE_NO_PAD.encode(format!("{q}:9"));
        assert!(page(rows, 2, Some(&far), &q).is_err());
    }

    const RECIPES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/recipes");

    fn ops(settings: &[(&str, &str)]) -> Ops {
        crate::colab_jobs::tests::ops(settings)
    }

    /// Through the dispatcher, as both faces call it: a call that leaves
    /// out what the person configured gets it, and its result says so.
    #[test]
    fn a_result_names_every_default_the_call_was_given() {
        use crate::defaults::{BUCKET, MAX_LIFE_S, PREFIX_ROOT, RECIPES_DIR, SLOTS};
        let ops = ops(&[
            (BUCKET, "bucket-placeholder"),
            (PREFIX_ROOT, "art"),
            (RECIPES_DIR, RECIPES),
            (MAX_LIFE_S, "14400"),
            (SLOTS, "2"),
        ]);
        let plan = call(
            &ops,
            "plan_pipeline",
            &json!({"pipeline": "character", "asset": "stump-01"}),
            For::Agent,
        )
        .unwrap();
        assert_eq!(plan["plan"]["bucket"], "bucket-placeholder");
        assert_eq!(plan["plan"]["prefix"], "art/stump-01");
        assert_eq!(
            plan["defaults_used"],
            json!([
                {"param": "bucket", "value": "bucket-placeholder", "from": "per-user config"},
                {"param": "prefix", "value": "art/stump-01", "from": "per-user config"},
            ])
        );
        // The plan itself shows what is and is not configured.
        assert_eq!(plan["defaults"]["set"]["prefix_root"], "art");
        assert_eq!(plan["defaults"]["unset"][0]["default"], "project");
        // A session's limits, from the same place.
        let session = call(&ops, "plan_session", &json!({}), For::Agent).unwrap();
        assert_eq!(session["plan"]["max_life_s"], 14400);
        assert_eq!(session["plan"]["slots"], 2);
        let used: Vec<&str> = session["defaults_used"]
            .as_array()
            .unwrap()
            .iter()
            .map(|u| u["param"].as_str().unwrap())
            .collect();
        assert_eq!(used, ["max_life_s", "slots"]);
        // Given, it wins and nothing is reported.
        let given = json!({"pipeline": "motion", "bucket": "other-bucket", "prefix": "clips/walk"});
        let plan = call(&ops, "plan_pipeline", &given, For::Agent).unwrap();
        assert_eq!(plan["plan"]["bucket"], "other-bucket");
        assert!(plan.get("defaults_used").is_none());
        // With no asset and no prefix there is no folder to default to.
        let error = call(&ops, "plan_pipeline", &json!({"pipeline": "motion"}), For::Agent).unwrap_err();
        assert!(error.to_string().contains("or `asset`"), "{error}");
        // Nothing configured: the refusal names the command a person runs.
        let bare = self::ops(&[(crate::defaults::RECIPES_DIR, RECIPES)]);
        let error = call(
            &bare,
            "plan_pipeline",
            &json!({"pipeline": "motion", "asset": "walk"}),
            For::Agent,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("modelpnt config set batch --bucket BUCKET"), "{error}");
        let error = call(&bare, "plan_session", &json!({}), For::Agent)
            .unwrap_err()
            .to_string();
        assert!(error.contains("--session-max-life-seconds"), "{error}");
    }

    /// `status` is the call an agent makes first: it must answer from the
    /// ledger alone, with no key configured, even when the ledger holds
    /// what would make another operation ask a provider.
    #[test]
    fn status_answers_from_the_ledger_alone_and_says_what_to_call() {
        let ops = ops(&[
            (crate::defaults::BUCKET, "bucket-placeholder"),
            (crate::defaults::RECIPES_DIR, RECIPES),
        ]);
        let none = call(&ops, "status", &json!({}), For::Agent).unwrap();
        let work = &none["gpu_work"];
        assert!(work["session"].is_null());
        assert!(work["next"]["first"].as_str().unwrap().contains("start_session"));
        assert!(
            work["next"]["rigged_asset_from_image"]
                .as_str()
                .unwrap()
                .contains("pipeline=character")
        );
        assert_eq!(work["defaults"]["set"]["bucket"], "bucket-placeholder");
        assert!(work["verified"]["colab"].as_array().unwrap().contains(&json!("unirig")));
        // A session, a run queued on it, a pipeline, and a batch run past
        // its delete-by time, as earlier operations recorded them.
        let later = crate::ledger::now() + 3600.0;
        let record = |kind: &str, outcome: &str, detail: Value| {
            ops.ledger.record("mcp:test", None, kind, outcome, detail).unwrap();
        };
        record(
            "start_session",
            "started",
            json!({"session_id": "s-0123456789ab", "runtime": "runtimes/modelpnt-x", "stop_at_unix": later,
                "max_life_s": 7200, "idle_s": 600, "slots": 2}),
        );
        record(
            "run_colab",
            "started",
            json!({"colab_id": "c-0123456789ab", "session_id": "s-0123456789ab", "runtime": "runtimes/modelpnt-x",
                "recipe": "unirig", "prefix": "art/stump-01/3-unirig", "stop_at_unix": later}),
        );
        record(
            "run_pipeline",
            "started",
            json!({"pipeline_id": "p-0123456789ab", "pipeline": "character", "target": "colab",
                "steps": [{"step": 1, "recipe": "trellis2-512", "state": "finished", "run_id": "c-1"}]}),
        );
        record(
            "run_batch",
            "started",
            json!({"batch_id": "b-0123456789ab", "recipe": "momask", "pod_id": "pod1", "stop_at_unix": 1.0}),
        );
        // The overdue batch run makes the batch list ask RunPod, which
        // without a key it cannot: status does not.
        assert!(call(&ops, "list_batches", &json!({}), For::Agent).is_err());
        let seen = call(&ops, "status", &json!({}), For::Agent).unwrap();
        let work = &seen["gpu_work"];
        assert_eq!(work["session"]["session_id"], "s-0123456789ab");
        assert_eq!(work["session"]["slots"], 2);
        assert_eq!(work["session_runs_open"][0]["colab_id"], "c-0123456789ab");
        assert_eq!(work["pipelines"][0]["pipeline_id"], "p-0123456789ab");
        assert_eq!(work["pipelines"][0]["state"], "running");
        assert_eq!(work["batches"][0]["batch_id"], "b-0123456789ab");
        assert!(work["next"]["first"].as_str().unwrap().contains("show_session"));
        // Reading changed nothing.
        assert!(seen.get("changed").is_none());
        assert_eq!(ops.ledger.batch_events().unwrap().len(), 1);
    }

    #[test]
    fn the_batch_recipes_are_listed_with_what_they_take_make_and_where_they_ran() {
        let ops = ops(&[(crate::defaults::RECIPES_DIR, RECIPES)]);
        let listed = call(
            &ops,
            "list_recipes",
            &json!({"kind": "batch", "limit": 500}),
            For::Agent,
        )
        .unwrap();
        let items = listed["items"].as_array().unwrap();
        let of = |name: &str| {
            items
                .iter()
                .find(|r| r["recipe"] == name)
                .unwrap_or_else(|| panic!("{name}"))
        };
        assert_eq!(of("unirig")["takes"], json!([{"kind": "mesh", "file": "mesh.glb"}]));
        assert_eq!(of("unirig")["product"], json!({"kind": "rig", "file": "rigged.glb"}));
        assert_eq!(of("unirig")["verified"], json!({"colab": "passed", "runpod": "passed"}));
        assert_eq!(of("bpt")["verified"], json!({"colab": "failed", "runpod": "passed"}));
        assert_eq!(of("trellis2-512")["verified"]["runpod"], "passed");
        assert_eq!(
            of("hunyuan3d-21")["verified"],
            json!({"colab": "not run", "runpod": "passed"})
        );
        // Every recipe the record names is one this list has.
        for name in crate::verified::record().runs.keys() {
            of(name);
        }
        // The endpoint recipes are still the default, paged the same way.
        let endpoints = call(&ops, "list_recipes", &json!({"limit": 1}), For::Agent).unwrap();
        assert!(endpoints["items"][0].get("takes").is_none());
        // The defined pipelines come with the list of pipeline runs.
        let pipelines = call(&ops, "list_pipelines", &json!({}), For::Agent).unwrap();
        assert_eq!(pipelines["items"], json!([]));
        assert_eq!(pipelines["defined"][0]["pipeline"], "character");
        assert_eq!(
            pipelines["defined"][0]["steps"],
            json!(["trellis2-512", "meshanything-v2", "unirig"])
        );
    }
}

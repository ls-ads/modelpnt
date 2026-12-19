//! Durable tasks on a persistent worker VM. (docs/worker-protocol.md)
//!
//! A workspace names a local tree and what of it may be uploaded; a worker
//! names a VM the person made and the bucket prefix it reads; a task is one
//! unit of work queued for a worker. Everything travels through the bucket:
//! modelpnt writes a source snapshot and a manifest, the runner on the VM
//! writes status, log, result and artifacts. A manifest carries no command
//! line and no secret, only a recipe name and checked values.
use std::{
    collections::BTreeMap,
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::{
    dispatch,
    ledger::{self, TaskRow, Worker, Workspace},
    ops::Ops,
    provider::{Action, google::NamedVm},
    snapshot,
    storage::{self, Bucket, Store},
};

pub const RECIPES: &[&str] = &["rust-build", "rust-test", "rust-clippy", "render-glb", "decimate-glb"];
/// render-glb's whole-number params, each with its lowest and highest
/// value. The runner applies the defaults: 4 views, 1024 pixels, 32 samples.
pub const RENDER_RANGES: &[(&str, u64, u64)] = &[("views", 1, 8), ("size", 256, 2048), ("samples", 1, 256)];
/// decimate-glb's target, one of the two: the triangles each file is
/// brought down to, or the share of its own triangles it keeps.
pub const DECIMATE_RANGES: &[(&str, u64, u64)] = &[("faces", 100, 1_000_000), ("percent", 1, 99)];
/// The recipes that work on the snapshot's `.glb` files and take no packages.
const GLB_RECIPES: &[&str] = &["render-glb", "decimate-glb"];
/// The targets a runner builds for. The MSVC target is reserved until the
/// owner has accepted its SDK's licence terms, so it is not offered.
pub const TARGETS: &[&str] = &["x86_64-unknown-linux-gnu", "x86_64-pc-windows-gnu"];
/// Every state a task can be in on the worker's side.
pub const STATES: &[&str] = &[
    "queued",
    "running",
    "passed",
    "failed",
    "cancelled",
    "timed_out",
    "refused",
    "interrupted",
];
/// A task whose queue write failed or was never answered: it may or may
/// not be on the worker. Only the ledger knows this state.
const UNSENT: &str = "unsent";
/// The longest one `wait_task` call holds an MCP connection.
pub const MOST_WAIT_S: i64 = 50;

/// The worker's VM, as far as tasks need it.
pub trait Machine {
    /// Compute Engine's status word, such as RUNNING or TERMINATED.
    fn status(&self) -> Result<String>;
    fn request(&self, action: Action) -> Result<()>;
}

impl Machine for NamedVm {
    fn status(&self) -> Result<String> {
        NamedVm::status(self)
    }
    fn request(&self, action: Action) -> Result<()> {
        NamedVm::request(self, action)
    }
}

/// A worker's bucket prefix and VM.
pub struct Remote<'a> {
    pub store: &'a dyn Store,
    pub vm: &'a dyn Machine,
}

// ---- names and values

/// A workspace or worker name, as the protocol spells it.
fn label(s: &str) -> bool {
    (1..=40).contains(&s.len())
        && s.as_bytes()[0].is_ascii_alphanumeric()
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// `t-YYYYMMDDTHHMMSSZ-xxxxxxxx`.
fn task_id_shape(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 27
        && b.iter().enumerate().all(|(i, c)| match i {
            0 => *c == b't',
            1 | 18 => *c == b'-',
            10 => *c == b'T',
            17 => *c == b'Z',
            2..=16 => c.is_ascii_digit(),
            _ => c.is_ascii_digit() || (b'a'..=b'f').contains(c),
        })
}

fn sha_shape(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// A package, binary or feature name.
fn cargo_name(s: &str) -> bool {
    (1..=64).contains(&s.len())
        && !s.starts_with('-')
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b))
}

fn profile_name(s: &str) -> bool {
    (1..=32).contains(&s.len())
        && s.as_bytes()[0].is_ascii_lowercase()
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

fn test_arg(s: &str) -> bool {
    (1..=80).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_:=.,-".contains(&b))
        // These would point the test harness's output somewhere else.
        && !s.starts_with("--format")
        && !s.starts_with("--logfile")
}

/// An artifact's file name: one plain part, safe to create in a folder on
/// any of the three platforms.
fn artifact_name(s: &str) -> bool {
    let stem = s.split('.').next().unwrap_or_default().to_ascii_uppercase();
    let reserved = ["CON", "PRN", "AUX", "NUL"].contains(&stem.as_str())
        || (stem.len() == 4
            && (stem.starts_with("COM") || stem.starts_with("LPT"))
            && stem.as_bytes()[3].is_ascii_digit());
    (1..=128).contains(&s.len())
        && !s.starts_with(['.', '-'])
        && !s.ends_with('.')
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"_-.".contains(&b))
        && !reserved
}

fn text<'a>(args: &'a Value, key: &str) -> Result<&'a str> {
    args[key]
        .as_str()
        .filter(|s| !s.is_empty())
        .with_context(|| format!("`{key}` is missing"))
}

fn texts(args: &Value, key: &str) -> Vec<String> {
    args[key]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|v| v.as_str().map(str::to_string))
        .collect()
}

/// Text a worker wrote, cut to a length and to printable characters, so
/// nothing it says can break a result or flood one.
fn clean(value: &Value, most: usize) -> Value {
    match value.as_str() {
        Some(s) => json!(s.chars().filter(|c| !c.is_control()).take(most).collect::<String>()),
        None => Value::Null,
    }
}

/// An error as a result may carry it. What is wrong with a key is the
/// person's to read at a terminal: a result says only that one is needed.
fn said(error: &anyhow::Error) -> String {
    if error.downcast_ref::<crate::settings::KeyProblem>().is_some() {
        return "a Google Cloud key needs the person's attention".into();
    }
    format!("{error:#}")
}

fn count(value: &Value) -> Value {
    value.as_u64().map_or(Value::Null, |n| json!(n))
}

/// A recipe's params, exactly as the runner checks them. Only what the
/// call gave is sent: the runner refuses a param its recipe does not have,
/// and takes a missing optional one as its default.
fn task_params(recipe: &str, args: &Value) -> Result<Value> {
    ensure!(RECIPES.contains(&recipe), "`recipe` is one of: {}", RECIPES.join(", "));
    let takes: &[&str] = match recipe {
        "rust-build" => &["packages", "bin", "profile", "target", "features", "jobs"],
        "rust-test" => &["packages", "profile", "features", "jobs", "test_args"],
        "render-glb" => &["views", "size", "samples", "wireframe"],
        "decimate-glb" => &["faces", "percent"],
        _ => &["packages", "features", "jobs"],
    };
    let mut params = Map::new();
    for key in [
        "packages",
        "bin",
        "profile",
        "target",
        "features",
        "jobs",
        "test_args",
        "views",
        "size",
        "samples",
        "wireframe",
        "faces",
        "percent",
    ] {
        let value = &args[key];
        // An empty list is a flag left out, and so is a switch left off.
        if value.is_null() || value.as_array().is_some_and(Vec::is_empty) || value == &json!(false) {
            continue;
        }
        ensure!(takes.contains(&key), "`{recipe}` takes no `{key}`");
        let ok = match key {
            "packages" | "features" => {
                let names = texts(args, key);
                names.len() <= 64 && names.iter().all(|n| cargo_name(n))
            }
            "test_args" => {
                let words = texts(args, key);
                words.len() <= 32 && words.iter().all(|w| test_arg(w))
            }
            "bin" => value.as_str().is_some_and(cargo_name),
            "profile" => value.as_str().is_some_and(profile_name),
            "target" => value.as_str().is_some_and(|t| TARGETS.contains(&t)),
            "wireframe" => value.is_boolean(),
            "views" | "size" | "samples" | "faces" | "percent" => {
                let (low, high) = range(key).unwrap_or((0, 0));
                value.as_u64().is_some_and(|n| (low..=high).contains(&n))
            }
            _ => value.as_u64().is_some_and(|n| n <= 256),
        };
        ensure!(ok, "`{key}` is not valid for `{recipe}`: {}", rule(key));
        params.insert(key.to_string(), value.clone());
    }
    ensure!(
        GLB_RECIPES.contains(&recipe) || params.contains_key("packages"),
        "`packages` names at least one package"
    );
    // A target is one figure: the runner refuses none, and refuses both.
    ensure!(
        recipe != "decimate-glb" || params.contains_key("faces") != params.contains_key("percent"),
        "`decimate-glb` takes exactly one of `faces` and `percent`"
    );
    Ok(Value::Object(params))
}

/// The lowest and highest value of a bounded whole-number param.
fn range(key: &str) -> Option<(u64, u64)> {
    let found = RENDER_RANGES.iter().chain(DECIMATE_RANGES).find(|(k, ..)| *k == key);
    found.map(|r| (r.1, r.2))
}

/// What a param's value must be, for the error that refuses one.
fn rule(key: &str) -> String {
    match range(key) {
        Some((low, high)) => format!("a whole number from {low} to {high}"),
        None if key == "jobs" => "a whole number from 0 to 256".into(),
        None => "names are letters, digits, _ and - and do not start with -".into(),
    }
}

/// The queue manifest: exactly the protocol's fields, and nothing else.
fn manifest(row: &TaskRow) -> Value {
    json!({
        "protocol": 1,
        "task_id": row.task_id,
        "workspace": row.workspace,
        "recipe": row.recipe,
        "source_sha256": row.source_sha256,
        "params": row.params,
        "timeout_s": row.timeout_s,
        "submitted_at": ledger::rfc3339(row.submitted_at),
        "owner": row.owner,
    })
}

/// What names the work itself: the same workspace, recipe, params and
/// source are the same task, whoever asks and whenever.
fn claim_of(workspace: &str, recipe: &str, params: &Value, source_sha256: &str) -> String {
    let sorted: BTreeMap<&String, &Value> = params.as_object().into_iter().flatten().collect();
    let canonical = json!([workspace, recipe, sorted, source_sha256]).to_string();
    format!("{:x}", Sha256::digest(canonical))
}

fn new_task_id(now: f64, claim: &str) -> String {
    let stamp: String = ledger::rfc3339(now).chars().filter(|c| !"-:".contains(*c)).collect();
    // Distinct for two tasks in one second, without a random source.
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos());
    let salt = format!("{claim}/{now}/{nanos}/{}", std::process::id());
    format!("t-{stamp}-{}", &format!("{:x}", Sha256::digest(salt))[..8])
}

/// The most a task can cost while it runs: the worker's hourly figure for
/// the whole timeout, rounded up to a cent.
fn cents(hourly_cents: i64, seconds: i64) -> i64 {
    (hourly_cents * seconds + 3599) / 3600
}

// ---- workspaces and workers

fn worker_named(ops: &Ops, name: &str) -> Result<Worker> {
    ops.ledger
        .worker(name)?
        .with_context(|| format!("there is no worker `{name}`; `worker list` shows them"))
}

fn workspace_named(ops: &Ops, name: &str) -> Result<Workspace> {
    ops.ledger
        .workspace(name)?
        .with_context(|| format!("there is no workspace `{name}`; `workspace list` shows them"))
}

fn add_workspace(ops: &Ops, args: &Value) -> Result<Value> {
    let name = text(args, "name")?;
    ensure!(
        label(name),
        "a workspace name is 1 to 40 lowercase letters, digits and hyphens, not starting with a hyphen"
    );
    let patterns = texts(args, "patterns");
    snapshot::check_patterns(&patterns)?;
    let worker = worker_named(ops, text(args, "worker")?)?;
    let given = Path::new(text(args, "root")?);
    ensure!(
        given.is_absolute(),
        "`root` is a full path to the workspace's directory"
    );
    let root = fs::canonicalize(given)
        .ok()
        .filter(|p| p.is_dir())
        .with_context(|| format!("`root` {} is not a directory", given.display()))?;
    // Windows spells a canonical path with a prefix nothing else needs.
    let root = root.to_str().context("`root` is not UTF-8")?;
    let root = root.strip_prefix(r"\\?\").unwrap_or(root).to_string();
    let workspace = Workspace {
        name: name.to_string(),
        root,
        patterns,
        worker: worker.name,
    };
    ops.ledger.add_workspace(&workspace)?;
    ops.ledger
        .record(&ops.actor, None, "add_workspace", "ok", workspace.summary())?;
    Ok(workspace.summary())
}

fn plan_workspace(ops: &Ops, args: &Value) -> Result<Value> {
    let workspace = workspace_named(ops, text(args, "name")?)?;
    let shot = snapshot::build(Path::new(&workspace.root), &workspace.patterns)?;
    // Counts and a hash only: a plan needs no power, so it names no file.
    Ok(
        json!({"dry_run": true, "workspace": workspace.name, "files": shot.files, "bytes": shot.bytes,
              "archive_bytes": shot.archive.len(), "source_sha256": shot.sha256}),
    )
}

fn add_worker(ops: &Ops, args: &Value) -> Result<Value> {
    let plain = |s: &str, most: usize| {
        (1..=most).contains(&s.len())
            && s.as_bytes()[0].is_ascii_lowercase()
            && !s.ends_with('-')
            && s.bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
    };
    let worker = Worker {
        name: text(args, "name")?.to_string(),
        project: text(args, "project")?.to_string(),
        zone: text(args, "zone")?.to_string(),
        instance: text(args, "instance")?.to_string(),
        bucket: text(args, "bucket")?.to_string(),
        prefix: args["prefix"].as_str().unwrap_or("mp").to_string(),
        machine_type: text(args, "machine_type")?.to_string(),
        hourly_cents: args["hourly_cents"].as_i64().context("`hourly_cents` is missing")?,
        idle_shutdown_s: args["idle_shutdown_s"].as_i64().unwrap_or(900),
    };
    ensure!(
        label(&worker.name),
        "a worker name is 1 to 40 lowercase letters, digits and hyphens, not starting with a hyphen"
    );
    ensure!(
        plain(&worker.project, 30) && worker.project.len() >= 6,
        "`project` is a Google Cloud project ID"
    );
    ensure!(
        plain(&worker.zone, 40) && plain(&worker.instance, 63) && plain(&worker.machine_type, 40),
        "`zone`, `instance` and `machine_type` are Google Cloud names: lowercase letters, digits and hyphens"
    );
    ensure!(
        storage::bucket_name(&worker.bucket) && storage::prefix_name(&worker.prefix),
        "`bucket` is a bucket name without gs://, and `prefix` a folder in it"
    );
    ops.ledger.add_worker(&worker)?;
    ops.ledger
        .record(&ops.actor, None, "add_worker", "ok", json!({"worker": worker.name}))?;
    Ok(worker.summary())
}

/// What the runner last said about itself, checked field by field.
fn heartbeat(store: &dyn Store, worker: &str) -> Result<Value> {
    let Some(bytes) = store.get(&format!("workers/{worker}/heartbeat.json"), None)? else {
        return Ok(Value::Null);
    };
    let beat: Value = serde_json::from_slice(&bytes).map_err(|_| anyhow!("the worker's heartbeat is not JSON"))?;
    ensure!(
        beat["protocol"] == 1 && beat["worker"] == worker,
        "the heartbeat is for another worker or protocol"
    );
    let recipes: Vec<Value> = beat["recipes"]
        .as_array()
        .into_iter()
        .flatten()
        .take(32)
        .map(|r| clean(r, 40))
        .collect();
    Ok(json!({
        "state": beat["state"].as_str().filter(|s| ["idle", "running", "stopping"].contains(s)),
        "task_id": beat["task_id"].as_str().filter(|s| task_id_shape(s)),
        "updated_at": clean(&beat["updated_at"], 40),
        "idle_since": clean(&beat["idle_since"], 40),
        "runner_version": clean(&beat["runner_version"], 40),
        "recipes": recipes,
        "machine_type": clean(&beat["machine_type"], 40),
        "vcpus": count(&beat["vcpus"]),
        "disk_free_gb": count(&beat["disk_free_gb"]),
    }))
}

fn show_worker(worker: &Worker, remote: &Remote) -> Value {
    let mut shown = worker.summary();
    let mut problems = Vec::new();
    let mut note = |what: &str, error: anyhow::Error| problems.push(format!("{what}: {}", said(&error)));
    match remote.vm.status() {
        Ok(status) => shown["instance_status"] = json!(status),
        Err(e) => note("instance", e),
    }
    match heartbeat(remote.store, &worker.name) {
        Ok(beat) => shown["heartbeat"] = beat,
        Err(e) => note("heartbeat", e),
    }
    match remote.store.list(&format!("queue/{}", worker.name)) {
        Ok(waiting) => shown["queued"] = json!(waiting.len()),
        Err(e) => note("queue", e),
    }
    shown["problems"] = json!(problems);
    shown
}

fn switch_worker(ops: &Ops, tool: &str, worker: &Worker, remote: &Remote) -> Result<Value> {
    let action = if tool == "start_worker" {
        Action::Start
    } else {
        Action::Stop
    };
    let before = remote.vm.status()?;
    let detail = json!({"worker": worker.name, "instance_status": before});
    ops.ledger.record(&ops.actor, None, tool, "requested", detail)?;
    remote.vm.request(action)?;
    Ok(
        json!({"worker": worker.name, "requested": action.word(), "instance_status_before": before,
              "next": "worker show"}),
    )
}

/// Start the worker's VM unless it is running or on its way up. A worker
/// powers itself off when idle, and can do so just as a task is queued,
/// so this runs after queueing and again whenever a queued task is read.
/// Never an error: the task is queued whether or not the start worked.
fn ensure_running(ops: &Ops, worker: &str, remote: &Remote, why: &str) -> Value {
    let status = match remote.vm.status() {
        Ok(status) => status,
        Err(e) => return json!({"worker_status": "unknown", "worker_problem": said(&e)}),
    };
    if matches!(status.as_str(), "RUNNING" | "PROVISIONING" | "STAGING") {
        return json!({"worker_status": status, "worker_started": false});
    }
    let detail = json!({"worker": worker, "instance_status": status, "for": why});
    match remote.vm.request(Action::Start) {
        Ok(()) => {
            let _ = ops.ledger.record(&ops.actor, None, "start_worker", "requested", detail);
            json!({"worker_status": status, "worker_started": true})
        }
        // A VM still stopping refuses a start; the next read tries again.
        Err(e) => json!({"worker_status": status, "worker_started": false, "worker_problem": said(&e)}),
    }
}

// ---- tasks

/// Everything a task run needs, checked, before anything is written.
struct Prepared {
    workspace: Workspace,
    worker: Worker,
    recipe: String,
    params: Value,
    timeout_s: i64,
}

fn prepare(ops: &Ops, args: &Value) -> Result<Prepared> {
    let recipe = text(args, "recipe")?;
    let params = task_params(recipe, args)?;
    let timeout_s = args["timeout_s"].as_i64().unwrap_or(1800);
    ensure!((1..=86400).contains(&timeout_s), "`timeout_s` must be from 1 to 86400");
    let workspace = workspace_named(ops, text(args, "workspace")?)?;
    let worker = worker_named(ops, args["worker"].as_str().unwrap_or(&workspace.worker))?;
    Ok(Prepared {
        workspace,
        worker,
        recipe: recipe.to_string(),
        params,
        timeout_s,
    })
}

fn plan_task(ops: &Ops, args: &Value, open: impl FnOnce(&Worker, &str) -> Result<Value>) -> Result<Value> {
    let p = prepare(ops, args)?;
    let shot = snapshot::build(Path::new(&p.workspace.root), &p.workspace.patterns)?;
    let claim = claim_of(&p.workspace.name, &p.recipe, &p.params, &shot.sha256);
    let mut plan = json!({
        "dry_run": true, "workspace": p.workspace.name, "worker": p.worker.name, "recipe": p.recipe,
        "params": p.params, "timeout_s": p.timeout_s, "source_sha256": shot.sha256, "files": shot.files,
        "bytes": shot.bytes, "archive_bytes": shot.archive.len(),
        "already_queued": ops.ledger.live_task(&claim)?,
        "estimated_max_cents": cents(p.worker.hourly_cents, p.timeout_s),
        "idle_tail_cents": cents(p.worker.hourly_cents, p.worker.idle_shutdown_s),
    });
    // What the cloud says is a courtesy in a plan: without a credential the
    // plan still stands, and says what it could not see.
    let seen = open(&p.worker, &shot.sha256)
        .unwrap_or_else(|e| json!({"worker_status": "unknown", "worker_problem": said(&e)}));
    for (key, value) in seen.as_object().into_iter().flatten() {
        plan[key] = value.clone();
    }
    Ok(plan)
}

/// The cloud half of a plan: whether the snapshot is already uploaded and
/// whether the VM would need starting. Reads only.
fn plan_remote(remote: &Remote, source_sha256: &str) -> Result<Value> {
    let status = remote.vm.status()?;
    Ok(json!({
        "worker_status": status,
        "worker_needs_start": !matches!(status.as_str(), "RUNNING" | "PROVISIONING" | "STAGING"),
        "source_uploaded": remote.store.exists(&format!("source/{source_sha256}.tar.gz"))?,
    }))
}

fn run_task(ops: &Ops, p: &Prepared, remote: &Remote) -> Result<Value> {
    let shot = snapshot::build(Path::new(&p.workspace.root), &p.workspace.patterns)?;
    let claim = claim_of(&p.workspace.name, &p.recipe, &p.params, &shot.sha256);
    // The snapshot goes first: it is named by its content, so writing it
    // twice, or for a task that turns out to be queued already, harms
    // nothing, and no manifest ever names a snapshot that is not there.
    let source = format!("source/{}.tar.gz", shot.sha256);
    let uploaded = !remote.store.exists(&source)? && remote.store.put(&source, &shot.archive, true)?;
    let now = ledger::now();
    // The owner is the actor's word; anything unusual in it stays here.
    let owner: String = ops
        .actor
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || ":_.-".contains(*c))
        .take(64)
        .collect();
    let row = TaskRow {
        task_id: new_task_id(now, &claim),
        workspace: p.workspace.name.clone(),
        worker: p.worker.name.clone(),
        recipe: p.recipe.clone(),
        params: p.params.clone(),
        source_sha256: shot.sha256.clone(),
        claim,
        timeout_s: p.timeout_s,
        owner,
        submitted_at: now,
    };
    let holder = ops.ledger.claim_task(&row)?;
    if holder != row.task_id {
        let mut earlier = ops.ledger.task(&holder)?.unwrap_or_else(|| json!({"task_id": holder}));
        earlier["already"] = json!(true);
        earlier["next"] = json!("wait_task");
        return Ok(earlier);
    }
    let id = &row.task_id;
    // Status before the manifest: once the runner can see the task, the
    // status object is the runner's to rewrite.
    let status = json!({"protocol": 1, "task_id": id, "state": "queued", "worker": row.worker,
                        "updated_at": ledger::rfc3339(now), "log_bytes": 0});
    let queued = remote
        .store
        .put(&format!("tasks/{id}/status.json"), status.to_string().as_bytes(), true)
        .and_then(|_| {
            remote.store.put(
                &format!("queue/{}/{id}.json", row.worker),
                manifest(&row).to_string().as_bytes(),
                true,
            )
        });
    if let Err(error) = queued {
        // The write may have landed all the same. The claim is released so
        // the work can be asked for again; reading the task says what the
        // worker saw of this one.
        ops.ledger.update_task(id, UNSENT, None, None, None)?;
        ops.ledger.record(
            &ops.actor,
            None,
            "run_task",
            "unconfirmed",
            json!({"task_id": id, "workspace": row.workspace, "worker": row.worker}),
        )?;
        return Err(error.context(format!(
            "task {id} may not have been queued; `task show {id}` says whether the worker has it"
        )));
    }
    let estimate = cents(p.worker.hourly_cents, p.timeout_s);
    ops.ledger.record(
        &ops.actor,
        None,
        "run_task",
        "queued",
        json!({"task_id": id, "workspace": row.workspace, "worker": row.worker, "recipe": row.recipe,
               "source_sha256": row.source_sha256, "timeout_s": row.timeout_s, "estimated_max_cents": estimate}),
    )?;
    let mut result = json!({"task_id": id, "state": "queued", "workspace": row.workspace, "worker": row.worker,
        "recipe": row.recipe, "source_sha256": row.source_sha256, "source_uploaded": uploaded,
        "files": shot.files, "estimated_max_cents": estimate, "next": "wait_task"});
    // Only now, with the manifest in the queue, is the VM looked at: a
    // worker that powered off a moment ago is started again.
    let vm = ensure_running(ops, &row.worker, remote, id);
    for (key, value) in vm.as_object().into_iter().flatten() {
        result[key] = value.clone();
    }
    Ok(result)
}

fn task_row(ops: &Ops, task_id: &str) -> Result<Value> {
    ensure!(
        task_id_shape(task_id),
        "`task_id` looks like t-20261218T201500Z-3f9c2a1b"
    );
    ops.ledger
        .task(task_id)?
        .with_context(|| format!("there is no task `{task_id}` in this ledger; `task list` shows them"))
}

/// One of the task's JSON objects, refused unless it is about this task.
fn task_object(store: &dyn Store, task_id: &str, file: &str) -> Result<Option<Value>> {
    let Some(bytes) = store.get(&format!("tasks/{task_id}/{file}"), None)? else {
        return Ok(None);
    };
    let value: Value = serde_json::from_slice(&bytes).map_err(|_| anyhow!("the task's {file} is not JSON"))?;
    ensure!(
        value["protocol"] == 1 && value["task_id"] == task_id,
        "the task's {file} is for another task or protocol"
    );
    ensure!(
        value["state"].as_str().is_some_and(|s| STATES.contains(&s)),
        "the task's {file} has no known state"
    );
    Ok(Some(value))
}

/// The artifacts a result lists, each checked: a name that is one plain
/// file name, a SHA-256 and a size. Anything else is counted, not kept.
fn listed_artifacts(result: &Value) -> (Vec<Value>, usize) {
    let all = result["artifacts"].as_array().cloned().unwrap_or_default();
    let good: Vec<Value> = all
        .iter()
        .filter(|a| {
            a["name"].as_str().is_some_and(artifact_name)
                && a["sha256"].as_str().is_some_and(sha_shape)
                && a["bytes"].is_u64()
        })
        .map(|a| json!({"name": a["name"], "sha256": a["sha256"], "bytes": a["bytes"]}))
        .collect();
    let refused = all.len() - good.len();
    (good, refused)
}

fn terminal(state: &str) -> bool {
    STATES.contains(&state) && !matches!(state, "queued" | "running")
}

/// Read what the worker says about a task, record it, and return it.
fn refresh(ops: &Ops, task_id: &str, remote: &Remote) -> Result<Value> {
    let mut shown = task_row(ops, task_id)?;
    let before = shown["state"].as_str().unwrap_or_default().to_string();
    let worker = shown["worker"].as_str().unwrap_or_default().to_string();
    let result = task_object(remote.store, task_id, "result.json")?;
    let status = match &result {
        Some(_) => None,
        None => task_object(remote.store, task_id, "status.json")?,
    };
    let mut state = result
        .as_ref()
        .or(status.as_ref())
        .and_then(|v| v["state"].as_str())
        .unwrap_or(&before)
        .to_string();
    if before == UNSENT && state == "queued" {
        // The status object is our own. Only a manifest says the task
        // reached the worker.
        let reached = remote.store.exists(&format!("queue/{worker}/{task_id}.json"))?
            || remote.store.exists(&format!("claimed/{worker}/{task_id}.json"))?;
        if !reached {
            state = UNSENT.to_string();
        }
    }
    shown["state"] = json!(state);
    if let Some(status) = &status {
        shown["step"] = clean(&status["step"], 80);
        shown["started_at"] = clean(&status["started_at"], 40);
        shown["worker_updated_at"] = clean(&status["updated_at"], 40);
        shown["log_bytes"] = count(&status["log_bytes"]);
    }
    let mut artifacts = None;
    if let Some(result) = &result {
        let (good, refused) = listed_artifacts(result);
        shown["exit_code"] = result["exit_code"].as_i64().map_or(Value::Null, |n| json!(n));
        shown["duration_s"] = result["duration_s"].as_f64().map_or(Value::Null, |n| json!(n));
        shown["started_at"] = clean(&result["started_at"], 40);
        shown["finished_at"] = clean(&result["finished_at"], 40);
        shown["machine_type"] = clean(&result["machine_type"], 40);
        shown["toolchain"] = json!({"rustc": clean(&result["toolchain"]["rustc"], 40),
                                     "cargo": clean(&result["toolchain"]["cargo"], 40),
                                     "blender": clean(&result["toolchain"]["blender"], 40)});
        shown["cache"] = json!({"target_dir_warm": result["cache"]["target_dir_warm"].as_bool(),
                                 "sccache_hits": count(&result["cache"]["sccache_hits"]),
                                 "sccache_misses": count(&result["cache"]["sccache_misses"])});
        shown["refusal"] = clean(&result["refusal"], 500);
        shown["artifacts"] = json!(good);
        shown["artifacts_refused"] = if refused > 0 { json!(refused) } else { Value::Null };
        // A result for other source than was queued is not this task's.
        ensure!(
            result["source_sha256"].is_null() || result["source_sha256"] == shown["source_sha256"],
            "the task's result names a different source snapshot"
        );
        artifacts = Some(json!(good));
    }
    let changed = ops.ledger.update_task(
        task_id,
        &state,
        shown["exit_code"].as_i64(),
        shown["duration_s"].as_f64(),
        artifacts.as_ref(),
    )?;
    if changed {
        ops.ledger.record(
            &ops.actor,
            None,
            "task-state",
            &state,
            json!({"task_id": task_id, "from": before}),
        )?;
    }
    shown["done"] = json!(terminal(&state) || state == UNSENT);
    if state == "queued" {
        let vm = ensure_running(ops, &worker, remote, task_id);
        for (key, value) in vm.as_object().into_iter().flatten() {
            shown[key] = value.clone();
        }
    }
    Ok(shown)
}

/// The end of the task's log, with anything that is one of this machine's
/// own secrets taken out, should a build ever echo one.
fn log_tail(ops: &Ops, task_id: &str, bytes: u64, store: &dyn Store) -> Result<Value> {
    let Some(raw) = store.get(&format!("tasks/{task_id}/log.txt"), Some(bytes))? else {
        return Ok(Value::Null);
    };
    let mut log: String = String::from_utf8_lossy(&raw)
        .chars()
        .filter(|c| !c.is_control() || matches!(c, '\n' | '\t'))
        .collect();
    for secret in ops.settings.secret_values() {
        log = log.replace(secret, "[redacted]");
    }
    Ok(json!(log))
}

fn wait_task(ops: &Ops, task_id: &str, timeout: Duration, pause: Duration, remote: &Remote) -> Result<Value> {
    let until = Instant::now() + timeout;
    loop {
        let shown = refresh(ops, task_id, remote)?;
        let left = until.saturating_duration_since(Instant::now());
        if shown["done"] == true || left.is_zero() {
            return Ok(shown);
        }
        std::thread::sleep(pause.min(left));
    }
}

fn cancel_task(ops: &Ops, task_id: &str, remote: &Remote) -> Result<Value> {
    let row = task_row(ops, task_id)?;
    let state = row["state"].as_str().unwrap_or_default();
    ensure!(!terminal(state), "task {task_id} has already ended: {state}");
    let detail = json!({"task_id": task_id, "state": state});
    ops.ledger
        .record(&ops.actor, None, "cancel_task", "requested", detail)?;
    // The object's presence is the request; writing it twice asks once.
    remote.store.put(&format!("tasks/{task_id}/cancel"), b"", false)?;
    Ok(json!({"task_id": task_id, "cancel_requested": true, "state": state, "next": "wait_task"}))
}

// ---- artifacts

fn artifacts_of(ops: &Ops, task_id: &str, store: &dyn Store) -> Result<Vec<Value>> {
    let row = task_row(ops, task_id)?;
    let result = task_object(store, task_id, "result.json")?.with_context(|| {
        format!(
            "task {task_id} has no result yet: it is {}",
            row["state"].as_str().unwrap_or("unknown")
        )
    })?;
    Ok(listed_artifacts(&result).0)
}

fn file_sha256(path: &Path) -> Result<String> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            return Ok(format!("{:x}", hasher.finalize()));
        }
        hasher.update(&buffer[..n]);
    }
}

/// Writes through to a file while hashing what passes.
struct Hashing {
    file: fs::File,
    hasher: Sha256,
    bytes: u64,
}

impl Write for Hashing {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        let n = self.file.write(data)?;
        self.hasher.update(&data[..n]);
        self.bytes += n as u64;
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.file.flush()
    }
}

fn pull_artifacts(ops: &Ops, args: &Value, store: &dyn Store) -> Result<Value> {
    let task_id = text(args, "task_id")?;
    let listed = artifacts_of(ops, task_id, store)?;
    let wanted = texts(args, "names");
    for name in &wanted {
        ensure!(
            listed.iter().any(|a| a["name"] == name.as_str()),
            "task {task_id} has no artifact `{name}`; `artifact list` shows them"
        );
    }
    let dir = PathBuf::from(text(args, "dir")?);
    ensure!(dir.is_absolute(), "`dir` is a full path to the folder to write into");
    fs::create_dir_all(&dir).with_context(|| format!("cannot create {}", dir.display()))?;
    let mut items = Vec::new();
    for artifact in &listed {
        let (name, sha256) = (
            artifact["name"].as_str().unwrap_or_default(),
            artifact["sha256"].as_str().unwrap_or_default(),
        );
        if !wanted.is_empty() && !wanted.iter().any(|w| w == name) {
            continue;
        }
        // Checked when listed, and again here where it becomes a path.
        ensure!(artifact_name(name), "an artifact name is not a plain file name");
        let bytes = artifact["bytes"].as_u64().unwrap_or_default();
        let target = dir.join(name);
        let had = target.is_file();
        let outcome = if had && file_sha256(&target)? == sha256 {
            "present"
        } else {
            let partial = dir.join(format!(".{name}.part"));
            let mut sink = Hashing {
                file: fs::File::create(&partial).with_context(|| format!("cannot write in {}", dir.display()))?,
                hasher: Sha256::new(),
                bytes: 0,
            };
            let fetched = store
                .download(&format!("tasks/{task_id}/artifacts/{name}"), bytes, &mut sink)
                .and_then(|found| {
                    ensure!(found, "artifact `{name}` is listed but is not in the bucket");
                    sink.flush()?;
                    let got = format!("{:x}", sink.hasher.clone().finalize());
                    ensure!(
                        got == sha256 && sink.bytes == bytes,
                        "artifact `{name}` does not match its recorded SHA-256; nothing was kept"
                    );
                    Ok(())
                });
            drop(sink);
            if let Err(error) = fetched {
                let _ = fs::remove_file(&partial);
                return Err(error);
            }
            fs::rename(&partial, &target).with_context(|| format!("cannot write {}", target.display()))?;
            if had { "replaced" } else { "pulled" }
        };
        items.push(json!({"name": name, "sha256": sha256, "bytes": bytes, "outcome": outcome}));
    }
    ops.ledger.record(
        &ops.actor,
        None,
        "pull_artifact",
        "ok",
        json!({"task_id": task_id, "artifacts": items}),
    )?;
    Ok(json!({"task_id": task_id, "dir": dir.to_string_lossy(), "artifacts": items}))
}

// ---- the operations

/// Run one of the task operations. Arguments were checked against the
/// table; what the table cannot say is checked here.
pub fn call(ops: &Ops, tool: &str, args: &Value) -> Result<Value> {
    let limit = args["limit"].as_u64().unwrap_or(50) as usize;
    let page =
        |rows: Vec<Value>| dispatch::page(rows, limit, args["cursor"].as_str(), &dispatch::query_key(tool, args));
    // Everything below this match talks to one worker's bucket and VM.
    let worker = match tool {
        "add_workspace" => return add_workspace(ops, args),
        "show_workspace" => return Ok(workspace_named(ops, text(args, "name")?)?.summary()),
        "list_workspaces" => return page(ops.ledger.workspaces()?.iter().map(Workspace::summary).collect()),
        "plan_workspace" => return plan_workspace(ops, args),
        "remove_workspace" => {
            let name = text(args, "name")?;
            ensure!(ops.ledger.forget_workspace(name)?, "there is no workspace `{name}`");
            ops.ledger
                .record(&ops.actor, None, tool, "ok", json!({"workspace": name}))?;
            return Ok(json!({"workspace": name, "removed": true}));
        }
        "add_worker" => return add_worker(ops, args),
        "list_workers" => return page(ops.ledger.workers()?.iter().map(Worker::summary).collect()),
        "remove_worker" => {
            let name = text(args, "name")?;
            let used: Vec<String> = ops
                .ledger
                .workspaces()?
                .into_iter()
                .filter(|w| w.worker == name)
                .map(|w| w.name)
                .collect();
            ensure!(
                used.is_empty(),
                "worker `{name}` is the worker of workspace {}; remove that first",
                used.join(", ")
            );
            ensure!(ops.ledger.forget_worker(name)?, "there is no worker `{name}`");
            ops.ledger
                .record(&ops.actor, None, tool, "ok", json!({"worker": name}))?;
            // The VM and the bucket are the person's: only the record goes.
            return Ok(json!({"worker": name, "removed": true, "note": "the VM and the bucket are untouched"}));
        }
        "list_tasks" => {
            let state = args["state"].as_str();
            let rows = ops.ledger.tasks(args["workspace"].as_str(), state, 100_000)?;
            return page(rows);
        }
        "plan_task" => {
            return plan_task(ops, args, |worker, source_sha256| {
                let bucket = Bucket::new(&ops.settings, &worker.bucket, &worker.prefix)?;
                let vm = NamedVm::new(&ops.settings, &worker.project, &worker.zone, &worker.instance)?;
                let remote = Remote {
                    store: &bucket,
                    vm: &vm,
                };
                plan_remote(&remote, source_sha256)
            });
        }
        "show_worker" | "start_worker" | "stop_worker" => worker_named(ops, text(args, "name")?)?,
        "run_task" => prepare(ops, args)?.worker,
        _ => {
            let row = task_row(ops, text(args, "task_id")?)?;
            worker_named(ops, row["worker"].as_str().unwrap_or_default())?
        }
    };
    let bucket = Bucket::new(&ops.settings, &worker.bucket, &worker.prefix)?;
    let vm = NamedVm::new(&ops.settings, &worker.project, &worker.zone, &worker.instance)?;
    let remote = Remote {
        store: &bucket,
        vm: &vm,
    };
    match tool {
        "show_worker" => Ok(show_worker(&worker, &remote)),
        "start_worker" | "stop_worker" => switch_worker(ops, tool, &worker, &remote),
        "run_task" => run_task(ops, &prepare(ops, args)?, &remote),
        "show_task" => {
            let task_id = text(args, "task_id")?;
            let mut shown = refresh(ops, task_id, &remote)?;
            if let Some(bytes) = args["log_tail_bytes"].as_u64().filter(|n| *n > 0) {
                shown["log_tail"] = log_tail(ops, task_id, bytes, remote.store)?;
            }
            Ok(shown)
        }
        "wait_task" => wait_task(
            ops,
            text(args, "task_id")?,
            Duration::from_secs(args["timeout_s"].as_u64().unwrap_or(30).min(MOST_WAIT_S as u64)),
            Duration::from_secs(3),
            &remote,
        ),
        "cancel_task" => cancel_task(ops, text(args, "task_id")?, &remote),
        "list_artifacts" => page(artifacts_of(ops, text(args, "task_id")?, remote.store)?),
        "pull_artifact" => pull_artifacts(ops, args, remote.store),
        other => bail!("`{other}` is not a task operation"),
    }
}

#[cfg(test)]
mod tests;

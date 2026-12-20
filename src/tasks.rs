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
    dispatch, exec_host,
    ledger::{self, TaskRow, Worker, Workspace},
    ops::Ops,
    provider::{Action, google::NamedVm},
    snapshot,
    storage::{self, Bucket, Store},
};

pub const RECIPES: &[&str] = &[
    "rust-build",
    "rust-test",
    "rust-clippy",
    "render-glb",
    "decimate-glb",
    exec_host::RECIPE,
];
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
    /// Create the VM from an instance payload: an exec host only.
    fn create(&self, payload: &Value) -> Result<()>;
    /// Delete the VM and the disks that go with it: an exec host only.
    fn delete(&self) -> Result<()>;
    /// The vCPU and disk quotas of the VM's project and region, read
    /// before an exec host is created or started.
    fn quota(&self) -> Result<Value>;
    /// The VM's metadata, key by key.
    fn metadata(&self) -> Result<BTreeMap<String, String>>;
    /// Set these metadata keys, keeping every other. Nothing is restarted:
    /// what runs on the VM goes on, and reads the new values when it looks.
    fn set_metadata(&self, items: &[(&str, &str)]) -> Result<()>;
}

impl Machine for NamedVm {
    fn status(&self) -> Result<String> {
        NamedVm::status(self)
    }
    fn request(&self, action: Action) -> Result<()> {
        NamedVm::request(self, action)
    }
    fn create(&self, payload: &Value) -> Result<()> {
        NamedVm::create(self, payload)
    }
    fn delete(&self) -> Result<()> {
        NamedVm::delete(self)
    }
    fn quota(&self) -> Result<Value> {
        NamedVm::quota(self)
    }
    fn metadata(&self) -> Result<BTreeMap<String, String>> {
        NamedVm::metadata(self)
    }
    fn set_metadata(&self, items: &[(&str, &str)]) -> Result<()> {
        NamedVm::set_metadata(self, items)
    }
}

/// A worker's bucket prefix and VM.
pub struct Remote<'a> {
    pub store: &'a dyn Store,
    /// The bucket's shared `sync/files`, outside any prefix: an exec host's
    /// synced files and outputs, one copy for every host in the bucket.
    pub files: &'a dyn Store,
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
    let given = |key: &str| !args[key].is_null() && args[key].as_array().is_none_or(|a| !a.is_empty());
    // Only run-command carries a command line, and it takes nothing else.
    if recipe == exec_host::RECIPE {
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
            "faces",
            "percent",
        ] {
            ensure!(!given(key), "`{recipe}` takes no `{key}`");
        }
        ensure!(args["wireframe"] != true, "`{recipe}` takes no `wireframe`");
        return exec_host::params(args);
    }
    for key in ["command", "outputs", "platform", "blender"] {
        ensure!(
            !given(key),
            "`{recipe}` takes no `{key}`: only {} does",
            exec_host::RECIPE
        );
    }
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
    let mut manifest = json!({
        "protocol": 1,
        "task_id": row.task_id,
        "workspace": row.workspace,
        "recipe": row.recipe,
        "source_sha256": row.source_sha256,
        "params": row.params,
        "timeout_s": row.timeout_s,
        "submitted_at": ledger::rfc3339(row.submitted_at),
        "owner": row.owner,
    });
    // A command's files are in the bucket's shared folder. Said in the
    // manifest, so a runner that only knows its prefix refuses the task.
    if row.recipe == exec_host::RECIPE {
        manifest[exec_host::FILES_AT] = json!(exec_host::FILES_AT_BUCKET);
    }
    manifest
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

/// Runs a step against the bucket and VM a worker record names: the real
/// ones, or stand-ins in tests.
type WithRemote<'a> = &'a dyn Fn(&Worker, &mut dyn FnMut(&Remote) -> Result<()>) -> Result<()>;

fn add_worker(ops: &Ops, args: &Value, with_remote: WithRemote) -> Result<Value> {
    let plain = |s: &str, most: usize| {
        (1..=most).contains(&s.len())
            && s.as_bytes()[0].is_ascii_lowercase()
            && !s.ends_with('-')
            && s.bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
    };
    let exec = args["profile"].as_str() == Some(exec_host::PROFILE);
    let create = args["create"] == true;
    ensure!(
        !create || exec,
        "modelpnt creates only exec hosts: add `profile: {}` to create one, or leave `create` out to record \
         a VM you made",
        exec_host::PROFILE
    );
    // An exec host modelpnt makes has a stated default machine and price;
    // anything else is the person's to say.
    let machine_type = match args["machine_type"].as_str() {
        Some(m) => m.to_string(),
        None if create => exec_host::DEFAULT_MACHINE_TYPE.to_string(),
        None => bail!("`machine_type` is missing"),
    };
    let hourly_cents = match args["hourly_cents"].as_i64() {
        Some(c) => c,
        None if create && machine_type == exec_host::DEFAULT_MACHINE_TYPE => exec_host::DEFAULT_HOURLY_CENTS,
        None => bail!("`hourly_cents` is missing: what the VM costs an hour while running, in US cents"),
    };
    let mut worker = Worker {
        name: text(args, "name")?.to_string(),
        project: text(args, "project")?.to_string(),
        zone: text(args, "zone")?.to_string(),
        instance: text(args, "instance")?.to_string(),
        bucket: text(args, "bucket")?.to_string(),
        prefix: args["prefix"].as_str().unwrap_or("mp").to_string(),
        machine_type,
        hourly_cents,
        idle_shutdown_s: args["idle_shutdown_s"].as_i64().unwrap_or(900),
        profile: Value::Null,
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
    if exec {
        // An exec host that never powers off would bill until its delete date.
        ensure!(
            worker.idle_shutdown_s > 0,
            "an exec host powers itself off when idle: `idle_shutdown_s` is above 0"
        );
        worker.profile = exec_host::profile(args, create, ledger::now())?;
    }
    ensure!(
        ops.ledger.worker(&worker.name)?.is_none(),
        "there is already a worker `{}`; remove it first to change it",
        worker.name
    );
    if create {
        let account = args["service_account"].as_str().unwrap_or_default();
        let payload = exec_host::payload(&worker, account, &worker.profile)?;
        let hours = worker.profile["lifetime_days"].as_i64().unwrap_or_default() * 24;
        let disk_gb = worker.profile["disk_gb"].as_i64().unwrap_or_default();
        let plan = json!({
            "worker": worker.name, "instance": worker.instance, "zone": worker.zone,
            "machine_type": worker.machine_type, "disk_gb": disk_gb, "image": "debian-12",
            "labels": payload["labels"], "delete_at": worker.profile["delete_at"],
            "cleanup": worker.profile["cleanup"], "idle_shutdown_s": worker.idle_shutdown_s,
            "hourly_cents": worker.hourly_cents,
            // The most it can cost: running every hour until Compute Engine
            // deletes it. Idle power-off makes the real figure far smaller.
            "most_cents_if_never_idle": worker.hourly_cents * hours,
            // pd-balanced at about 10 US cents per GB-month, boot disk included.
            "disk_cents_per_month": (disk_gb + 30) * 10,
            "metadata_keys": payload["metadata"]["items"].as_array().into_iter().flatten()
                .map(|i| i["key"].clone()).collect::<Vec<_>>(),
        });
        // The quotas are read before anything is made: a create Google
        // refuses half way can leave a disk behind.
        let mut room = Ok(Value::Null);
        with_remote(&worker, &mut |remote| {
            room = host_room(ops, &worker, remote.vm, disk_gb);
            Ok(())
        })?;
        if args["confirm"] != true {
            let mut planned = json!({"dry_run": true, "would_create": plan,
                                     "next": "the same call with confirm: true (--yes) creates the VM and records it"});
            match &room {
                Ok(checked) => planned["quota"] = checked.clone(),
                Err(no_room) => {
                    planned["fits"] = json!(false);
                    planned["quota_problem"] = json!(format!("{no_room:#}"));
                    planned["next"] = json!("make room as quota_problem says, then plan again");
                }
            }
            return Ok(planned);
        }
        room?;
        let mut created = Ok(());
        with_remote(&worker, &mut |remote| {
            // The runner goes first: the VM fetches it at its first boot.
            exec_host::upload_runner(remote.store)?;
            ops.ledger.record(
                &ops.actor,
                None,
                "create_worker",
                "requested",
                json!({"worker": worker.name, "instance": worker.instance, "machine_type": worker.machine_type,
                       "delete_at": worker.profile["delete_at"]}),
            )?;
            created = remote.vm.create(&payload);
            Ok(())
        })?;
        if let Err(error) = created {
            // The insert may have made a VM all the same: record the worker
            // so it can be seen and removed, and say so.
            if !crate::provider::made_nothing(&error) {
                ops.ledger.add_worker(&worker)?;
            }
            return Err(error.context(format!(
                "creating {} did not finish; `worker show {}` says whether it exists",
                worker.instance, worker.name
            )));
        }
        ops.ledger.add_worker(&worker)?;
        ops.ledger.record(
            &ops.actor,
            None,
            "add_worker",
            "ok",
            json!({"worker": worker.name, "created": true}),
        )?;
        let mut shown = worker.summary();
        shown["created"] = json!(plan);
        shown["next"] = json!("worker show: the first boot installs the toolset, which takes several minutes");
        return Ok(shown);
    }
    ops.ledger.add_worker(&worker)?;
    ops.ledger
        .record(&ops.actor, None, "add_worker", "ok", json!({"worker": worker.name}))?;
    Ok(worker.summary())
}

/// Forget a worker, and for an exec host modelpnt made, delete its VM and
/// disks when asked. A host still running a task is not deleted.
fn remove_worker(ops: &Ops, args: &Value, with_remote: WithRemote) -> Result<Value> {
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
    let worker = worker_named(ops, name)?;
    let mut removed = json!({"worker": name, "removed": true});
    if args["delete_vm"] == true {
        ensure!(
            worker.exec_host() && worker.profile["created"] == true,
            "modelpnt deletes only an exec host it created; this VM is the person's to delete"
        );
        if let Some(holder) = ops.ledger.busy_with(name)? {
            bail!("worker `{name}` still has task {holder}; cancel it or wait for it first");
        }
        ops.ledger.record(
            &ops.actor,
            None,
            "delete_worker_vm",
            "requested",
            json!({"worker": name, "instance": worker.instance}),
        )?;
        with_remote(&worker, &mut |remote| remote.vm.delete())?;
        removed["vm_deleted"] = json!(true);
        removed["note"] = json!("the VM and its disks are deleted; the bucket is untouched");
    } else {
        // The VM and the bucket are the person's: only the record goes.
        removed["note"] = json!("the VM and the bucket are untouched");
    }
    ensure!(ops.ledger.forget_worker(name)?, "there is no worker `{name}`");
    ops.ledger
        .record(&ops.actor, None, "remove_worker", "ok", json!({"worker": name}))?;
    Ok(removed)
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
        // Only a runner that installs Blender by version lists them.
        "blender_versions": beat["blender_versions"].as_array().map(|versions| {
            versions.iter().take(32).map(|v| clean(v, 20)).collect::<Vec<_>>()
        }),
        "machine_type": clean(&beat["machine_type"], 40),
        "vcpus": count(&beat["vcpus"]),
        "disk_free_gb": count(&beat["disk_free_gb"]),
    }))
}

fn show_worker(worker: &Worker, remote: &Remote) -> Value {
    let mut shown = worker.summary();
    if worker.exec_host() {
        // Past its date, a host modelpnt made should be gone: say so loudly.
        shown["delete_overdue"] = json!(exec_host::overdue(&worker.profile, ledger::now()));
    }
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
    if action == Action::Start && worker.exec_host() && !up(&before) {
        host_room(ops, worker, remote.vm, 0)?;
    }
    let detail = json!({"worker": worker.name, "instance_status": before});
    ops.ledger.record(&ops.actor, None, tool, "requested", detail)?;
    remote.vm.request(action)?;
    Ok(
        json!({"worker": worker.name, "requested": action.word(), "instance_status_before": before,
              "next": "worker show"}),
    )
}

/// Move an exec host modelpnt created onto this build's runner, without
/// creating it again and without touching a task it is running.
///
/// A host fetches its runner only at boot, from the bucket, and keeps it
/// only if its SHA-256 is the one `mp-runner-sha256` in the VM's metadata
/// pins. So this uploads the runner and its scripts, then sets the pin and
/// the startup script, and nothing else: no stop, no reset. The runner now
/// running goes on. The host takes the new one at its next boot, and a host
/// boots only after it has powered itself off, which a runner does only
/// between tasks: when its idle period ends, or, for a runner of this build
/// or later, within a minute of finding the pin changed. Without `confirm`
/// this is the plan, and nothing is sent or changed.
fn set_runner(ops: &Ops, worker: &Worker, remote: &Remote, confirm: bool) -> Result<Value> {
    ensure!(
        worker.exec_host() && worker.profile["created"] == true,
        "modelpnt updates the runner only on an exec host it created; for another worker, follow \
         `Updating the runner` in recipes/rust-worker/README.md"
    );
    let new_pin = exec_host::runner_sha256();
    let metadata = remote.vm.metadata()?;
    let now_pin = metadata.get("mp-runner-sha256").filter(|p| sha_shape(p)).cloned();
    let script_changes = metadata.get("startup-script").map(String::as_str) != Some(exec_host::STARTUP_SCRIPT);
    let status = remote.vm.status()?;
    let open = ops.ledger.busy_with(&worker.name)?;
    let beat = heartbeat(remote.store, &worker.name).unwrap_or(Value::Null);
    // Every worker reading the same runner folder fetches the new runner at
    // its next boot too; one pinned to another keeps its installed copy.
    let sharing: Vec<String> = ops
        .ledger
        .workers()?
        .into_iter()
        .filter(|w| w.name != worker.name && w.bucket == worker.bucket && w.prefix == worker.prefix)
        .map(|w| w.name)
        .collect();
    let mut shown = json!({
        "worker": worker.name, "instance": worker.instance, "instance_status": status,
        "runner_sha256_now": now_pin, "runner_sha256_new": new_pin,
        "startup_script_changes": script_changes, "task_open": open,
        "heartbeat_state": beat["state"], "blender_versions_new": exec_host::blender_versions(),
    });
    if now_pin.as_deref() == Some(new_pin.as_str()) && !script_changes {
        shown["up_to_date"] = json!(true);
        shown["next"] = json!("nothing to do: the host is pinned to this build's runner");
        return Ok(shown);
    }
    shown["switch"] = json!(if up(&status) {
        "The runner on the host goes on with what it is doing, a running task included. The host takes the \
         new runner at its next boot, after it powers off between tasks: when its idle period ends, and, once \
         it runs a runner of this build or later, within a minute of becoming idle after the pin changes. \
         modelpnt starts it again when a task is queued."
    } else {
        "The VM is not running: it boots the new runner when modelpnt next starts it for a task."
    });
    shown["shares_runner_folder_with"] = json!(sharing);
    if !confirm {
        shown["dry_run"] = json!(true);
        shown["would"] = json!([
            format!(
                "upload {} to runner/ in gs://{}/{}",
                exec_host::RUNNER_FILES.map(|(n, _)| n).join(", "),
                worker.bucket,
                worker.prefix
            ),
            "set the VM's metadata mp-runner-sha256 to runner_sha256_new, and startup-script to this build's",
            "nothing else: the VM is not stopped, started or reset",
        ]);
        shown["next"] = json!("the same call with confirm: true (--yes) makes the change");
        return Ok(shown);
    }
    let detail = json!({"worker": worker.name, "instance": worker.instance, "from": now_pin, "to": new_pin});
    ops.ledger
        .record(&ops.actor, None, "set_runner", "requested", detail.clone())?;
    // The runner goes first, as for a new host: a host that boots between
    // the two steps finds the old pin and a runner that does not match it,
    // and keeps the runner it has.
    exec_host::upload_runner(remote.store)?;
    remote.vm.set_metadata(&[
        ("mp-runner-sha256", new_pin.as_str()),
        ("startup-script", exec_host::STARTUP_SCRIPT),
    ])?;
    ops.ledger.record(&ops.actor, None, "set_runner", "ok", detail)?;
    shown["updated"] = json!(true);
    shown["next"] = json!("worker show: heartbeat.blender_versions appears once the host runs the new runner");
    Ok(shown)
}

fn up(status: &str) -> bool {
    matches!(status, "RUNNING" | "PROVISIONING" | "STAGING")
}

fn region_of(zone: &str) -> &str {
    zone.rsplit_once('-').map(|(r, _)| r).unwrap_or(zone)
}

/// Whether an exec host fits in its project's vCPU and disk quotas, as
/// Google reports them now, before it is created (`disk_gb` > 0) or
/// started. A refusal names the quota and what to stop or raise.
fn host_room(ops: &Ops, worker: &Worker, vm: &dyn Machine, disk_gb: i64) -> Result<Value> {
    let neighbours: Vec<Worker> = ops
        .ledger
        .workers()?
        .into_iter()
        .filter(|w| {
            w.name != worker.name && w.project == worker.project && region_of(&w.zone) == region_of(&worker.zone)
        })
        .collect();
    let quota = vm
        .quota()
        .context("the project's vCPU and disk quotas could not be read, so nothing was created or started")?;
    exec_host::room(&quota, &worker.machine_type, disk_gb, &neighbours)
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
    if up(&status) {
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
    // A command line runs only where the person provisioned for it.
    ensure!(
        recipe != exec_host::RECIPE || worker.exec_host(),
        "`{recipe}` runs only on an exec host, and worker `{}` is not one",
        worker.name
    );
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
    let mut plan = json!({
        "dry_run": true, "workspace": p.workspace.name, "worker": p.worker.name, "recipe": p.recipe,
        "params": p.params, "timeout_s": p.timeout_s,
        "estimated_max_cents": cents(p.worker.hourly_cents, p.timeout_s),
        "idle_tail_cents": cents(p.worker.hourly_cents, p.worker.idle_shutdown_s),
    });
    let source_sha256 = if p.recipe == exec_host::RECIPE {
        // Counts and hashes only, as for a snapshot; nothing is sent.
        let survey = exec_host::survey(
            Path::new(&p.workspace.root),
            &p.workspace.patterns,
            &ops_dir(ops),
            &p.workspace.name,
            &place(&p.worker),
        )?;
        for (key, value) in survey.as_object().into_iter().flatten() {
            plan[key] = value.clone();
        }
        plan["host_busy_with"] = json!(ops.ledger.busy_with(&p.worker.name)?);
        survey["tree_sha256"].as_str().unwrap_or_default().to_string()
    } else {
        let shot = snapshot::build(Path::new(&p.workspace.root), &p.workspace.patterns)?;
        plan["source_sha256"] = json!(shot.sha256);
        plan["files"] = json!(shot.files);
        plan["bytes"] = json!(shot.bytes);
        plan["archive_bytes"] = json!(shot.archive.len());
        shot.sha256
    };
    let claim = claim_of(&p.workspace.name, &p.recipe, &p.params, &source_sha256);
    plan["already_queued"] = json!(ops.ledger.live_task(&claim)?);
    // What the cloud says is a courtesy in a plan: without a credential the
    // plan still stands, and says what it could not see.
    let seen = open(&p.worker, &source_sha256)
        .unwrap_or_else(|e| json!({"worker_status": "unknown", "worker_problem": said(&e)}));
    for (key, value) in seen.as_object().into_iter().flatten() {
        plan[key] = value.clone();
    }
    Ok(plan)
}

/// The cloud half of a plan: whether the snapshot is already uploaded and
/// whether the VM would need starting. Reads only.
fn plan_remote(remote: &Remote, source_sha256: &str, exec: bool) -> Result<Value> {
    let status = remote.vm.status()?;
    let name = if exec {
        format!("sync/trees/{source_sha256}.json")
    } else {
        format!("source/{source_sha256}.tar.gz")
    };
    Ok(json!({
        "worker_status": status,
        "worker_needs_start": !matches!(status.as_str(), "RUNNING" | "PROVISIONING" | "STAGING"),
        "source_uploaded": remote.store.exists(&name)?,
    }))
}

/// The folder beside the ledger where per-workspace sync caches live.
fn ops_dir(ops: &Ops) -> PathBuf {
    ops.db_path.parent().map(Path::to_path_buf).unwrap_or_default()
}

/// Which bucket a worker's synced files are in: every prefix of it shares them.
fn place(worker: &Worker) -> String {
    worker.bucket.clone()
}

fn run_task(ops: &Ops, p: &Prepared, remote: &Remote, replacing: Option<&str>) -> Result<Value> {
    // The source goes first: it is named by its content, so writing it
    // twice, or for a task that turns out to be queued already, harms
    // nothing, and no manifest ever names source that is not there.
    // A stopped exec host is started for the run: if its quota has no room,
    // say so now rather than queue a run that cannot start.
    if p.worker.exec_host()
        && let Ok(status) = remote.vm.status()
        && !up(&status)
    {
        host_room(ops, &p.worker, remote.vm, 0).context("the run was not queued")?;
    }
    let (source_sha256, uploaded, files, sync) = if p.recipe == exec_host::RECIPE {
        // Only what changed since the last sync is sent. (exec_host)
        let synced = exec_host::push(
            Path::new(&p.workspace.root),
            &p.workspace.patterns,
            &ops_dir(ops),
            &p.workspace.name,
            &place(&p.worker),
            remote.store,
            remote.files,
        )?;
        let sent = synced.summary["sent_files"].as_u64().unwrap_or_default() > 0;
        let files = synced.summary["files"].as_u64().unwrap_or_default();
        (synced.tree_sha256, sent, files, Some(synced.summary))
    } else {
        let shot = snapshot::build(Path::new(&p.workspace.root), &p.workspace.patterns)?;
        let source = format!("source/{}.tar.gz", shot.sha256);
        let uploaded = !remote.store.exists(&source)? && remote.store.put(&source, &shot.archive, true)?;
        (shot.sha256, uploaded, shot.files as u64, None)
    };
    let claim = claim_of(&p.workspace.name, &p.recipe, &p.params, &source_sha256);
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
        source_sha256: source_sha256.clone(),
        claim,
        timeout_s: p.timeout_s,
        owner,
        submitted_at: now,
    };
    let already = |holder: &str| -> Result<Value> {
        let mut earlier = ops.ledger.task(holder)?.unwrap_or_else(|| json!({"task_id": holder}));
        earlier["already"] = json!(true);
        earlier["next"] = json!("wait_task");
        Ok(earlier)
    };
    if p.worker.exec_host() {
        // The same work asked for again is the task already there.
        if let Some(holder) = ops.ledger.live_task(&row.claim)? {
            return already(&holder);
        }
        // One heavy job per host: a second is refused, never queued behind
        // the first, unless the caller names the task it replaces.
        if let Some(replaced) = replacing {
            cancel_task(ops, replaced, remote)?;
        }
        if let Some(holder) = ops.ledger.claim_host(&row, replacing)? {
            bail!(
                "worker `{}` is busy with task {holder}: one run at a time per exec host. Wait for it \
                 (wait_task), or pass replace_task_id: {holder} to stop it and run this instead",
                p.worker.name
            );
        }
    } else {
        ensure!(replacing.is_none(), "`replace_task_id` is for an exec host's runs only");
        let holder = ops.ledger.claim_task(&row)?;
        if holder != row.task_id {
            return already(&holder);
        }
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
        "files": files, "estimated_max_cents": estimate, "next": "wait_task"});
    if let Some(sync) = sync {
        result["sync"] = sync;
    }
    if let Some(replaced) = replacing {
        result["replaced"] = json!(replaced);
    }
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

/// Whether a worker is an exec host, whose queued tasks are checked for a
/// manifest that never arrived: such a task would hold the host forever.
fn exec_queued(ops: &Ops, worker: &str) -> bool {
    ops.ledger.worker(worker).ok().flatten().is_some_and(|w| w.exec_host())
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
    if (before == UNSENT || exec_queued(ops, &worker)) && state == "queued" && status.is_some() {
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
        // A synced file the bucket lost: forget what this machine believes
        // is stored, so the next run checks every file again.
        if result["refusal"]
            .as_str()
            .is_some_and(|r| r.starts_with(exec_host::MISSING))
        {
            let workspace = shown["workspace"].as_str().unwrap_or_default().to_string();
            exec_host::forget_stored(&ops_dir(ops), &workspace);
        }
        // A runner from before the bucket's shared folder: say what to do.
        if result["refusal"]
            .as_str()
            .is_some_and(|r| r.starts_with(exec_host::OLD_RUNNER))
        {
            shown["fix"] = json!(format!(
                "the host runs a runner older than this modelpnt, which looks for synced files only under its \
                 own prefix. Move it to this build's runner with `modelpnt runner set {worker} --yes` (MCP \
                 set_runner), let it reboot, then run again"
            ));
        }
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
    if shown["recipe"] == exec_host::RECIPE && result.is_some() {
        shown["outputs_at"] = json!(format!("tasks/{task_id}/artifacts/outputs.json"));
        // Where the outputs were made: the same asset built elsewhere can differ.
        if let Some(platform) = result.as_ref().and_then(|r| r["toolchain"]["platform"].as_str()) {
            shown["platform"] = clean(&json!(platform), 40);
        }
        // And with which Blender: its output differs from one version to the next.
        if let Some(blender) = result.as_ref().and_then(|r| r["toolchain"]["blender"].as_str()) {
            shown["blender"] = clean(&json!(blender), 20);
        }
        shown["next"] = json!("pull_artifact brings the log's artifacts and the named output folders here");
    }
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

fn pull_artifacts(ops: &Ops, args: &Value, remote: &Remote) -> Result<Value> {
    let store = remote.store;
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
    // A command's output folders come back by their paths under `dir`,
    // only the files that differ from what is already there.
    let mut outputs = Value::Null;
    if listed.iter().any(|a| a["name"] == "outputs.json")
        && (wanted.is_empty() || wanted.iter().any(|w| w == "outputs.json"))
        && let Some(listing) = exec_host::outputs_listing(store, task_id)?
    {
        outputs = exec_host::pull_outputs(&listing, &dir, store, remote.files)?;
    }
    ops.ledger.record(
        &ops.actor,
        None,
        "pull_artifact",
        "ok",
        json!({"task_id": task_id, "artifacts": items, "outputs": outputs}),
    )?;
    let mut pulled = json!({"task_id": task_id, "dir": dir.to_string_lossy(), "artifacts": items});
    if !outputs.is_null() {
        pulled["outputs"] = outputs;
    }
    Ok(pulled)
}

// ---- the operations

fn live_remote(ops: &Ops, worker: &Worker, step: &mut dyn FnMut(&Remote) -> Result<()>) -> Result<()> {
    let bucket = Bucket::new(&ops.settings, &worker.bucket, &worker.prefix)?;
    let files = bucket.shared_files();
    let vm = NamedVm::new(&ops.settings, &worker.project, &worker.zone, &worker.instance)?;
    step(&Remote {
        store: &bucket,
        files: &files,
        vm: &vm,
    })
}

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
        "add_worker" => return add_worker(ops, args, &|w, step| live_remote(ops, w, step)),
        "list_workers" => return page(ops.ledger.workers()?.iter().map(Worker::summary).collect()),
        "remove_worker" => return remove_worker(ops, args, &|w, step| live_remote(ops, w, step)),
        "list_tasks" => {
            let state = args["state"].as_str();
            let rows = ops.ledger.tasks(args["workspace"].as_str(), state, 100_000)?;
            return page(rows);
        }
        "plan_task" => {
            return plan_task(ops, args, |worker, source_sha256| {
                let bucket = Bucket::new(&ops.settings, &worker.bucket, &worker.prefix)?;
                let files = bucket.shared_files();
                let vm = NamedVm::new(&ops.settings, &worker.project, &worker.zone, &worker.instance)?;
                let remote = Remote {
                    store: &bucket,
                    files: &files,
                    vm: &vm,
                };
                plan_remote(&remote, source_sha256, worker.exec_host())
            });
        }
        "show_worker" | "start_worker" | "stop_worker" | "set_runner" => worker_named(ops, text(args, "name")?)?,
        "run_task" => prepare(ops, args)?.worker,
        _ => {
            let row = task_row(ops, text(args, "task_id")?)?;
            worker_named(ops, row["worker"].as_str().unwrap_or_default())?
        }
    };
    let bucket = Bucket::new(&ops.settings, &worker.bucket, &worker.prefix)?;
    let files = bucket.shared_files();
    let vm = NamedVm::new(&ops.settings, &worker.project, &worker.zone, &worker.instance)?;
    let remote = Remote {
        store: &bucket,
        files: &files,
        vm: &vm,
    };
    match tool {
        "show_worker" => Ok(show_worker(&worker, &remote)),
        "start_worker" | "stop_worker" => switch_worker(ops, tool, &worker, &remote),
        "set_runner" => set_runner(ops, &worker, &remote, args["confirm"] == true),
        "run_task" => run_task(ops, &prepare(ops, args)?, &remote, args["replace_task_id"].as_str()),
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
        "pull_artifact" => pull_artifacts(ops, args, &remote),
        other => bail!("`{other}` is not a task operation"),
    }
}

#[cfg(test)]
mod tests;

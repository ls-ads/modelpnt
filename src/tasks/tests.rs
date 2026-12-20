//! Tasks against a bucket held in memory and a VM that only remembers what
//! was asked of it. Nothing here reaches a network.
use super::*;
use crate::{settings::Settings, snapshot::tests::Tree, storage::memory::Memory};
use std::cell::RefCell;

/// A VM that answers a status and remembers what was asked of it.
struct Vm {
    status: RefCell<&'static str>,
    asked: RefCell<Vec<&'static str>>,
    /// The payload of a create, when one was asked for.
    created: RefCell<Option<Value>>,
    /// What the project's quotas look like, as `NamedVm::quota` returns them.
    quota: RefCell<Value>,
    /// The VM's metadata: a create's items, then whatever was set.
    metadata: RefCell<BTreeMap<String, String>>,
}

/// Room for one more small host: 32 vCPUs and 500 GB of SSD, part used.
fn roomy() -> Value {
    json!({"region": "us-central1",
           "global": {"CPUS_ALL_REGIONS": {"limit": 32.0, "usage": 16.0, "remaining": 16.0}},
           "regional": {"C2D_CPUS": {"limit": 24.0, "usage": 0.0, "remaining": 24.0},
                        "CPUS": {"limit": 24.0, "usage": 16.0, "remaining": 8.0},
                        "SSD_TOTAL_GB": {"limit": 500.0, "usage": 360.0, "remaining": 140.0}}})
}

/// Two 16-vCPU workers already use the project's 32 vCPUs.
fn full() -> Value {
    let mut quota = roomy();
    quota["global"]["CPUS_ALL_REGIONS"] = json!({"limit": 32.0, "usage": 32.0, "remaining": 0.0});
    quota
}

impl Vm {
    fn new(status: &'static str) -> Vm {
        Vm {
            status: RefCell::new(status),
            asked: RefCell::new(Vec::new()),
            created: RefCell::new(None),
            quota: RefCell::new(roomy()),
            metadata: RefCell::new(BTreeMap::new()),
        }
    }
}

impl Machine for Vm {
    fn status(&self) -> Result<String> {
        Ok(self.status.borrow().to_string())
    }
    fn request(&self, action: Action) -> Result<()> {
        ensure!(
            *self.status.borrow() != "STOPPING",
            "provider HTTP 400 (RESOURCE_NOT_READY)"
        );
        self.asked.borrow_mut().push(action.word());
        Ok(())
    }
    fn create(&self, payload: &Value) -> Result<()> {
        *self.created.borrow_mut() = Some(payload.clone());
        for item in payload["metadata"]["items"].as_array().into_iter().flatten() {
            self.metadata.borrow_mut().insert(
                item["key"].as_str().unwrap().to_string(),
                item["value"].as_str().unwrap().to_string(),
            );
        }
        self.asked.borrow_mut().push("create");
        Ok(())
    }
    fn delete(&self) -> Result<()> {
        self.asked.borrow_mut().push("delete");
        Ok(())
    }
    fn quota(&self) -> Result<Value> {
        Ok(self.quota.borrow().clone())
    }
    fn metadata(&self) -> Result<BTreeMap<String, String>> {
        Ok(self.metadata.borrow().clone())
    }
    fn set_metadata(&self, items: &[(&str, &str)]) -> Result<()> {
        for (key, value) in items {
            self.metadata.borrow_mut().insert(key.to_string(), value.to_string());
        }
        self.asked.borrow_mut().push("set_metadata");
        Ok(())
    }
}

fn ops() -> Ops {
    Ops {
        settings: Settings::from_pairs(&[("RUNPOD_API_KEY", "rpa_very_secret_value")]),
        ledger: ledger::Ledger::in_memory().unwrap(),
        actor: "mcp:claude-code".into(),
        recipe: None,
        db_path: std::env::temp_dir().join("modelpnt-tasks-test.sqlite3"),
    }
}

fn worker_args() -> Value {
    json!({"name": "build-1", "project": "my-project", "zone": "us-central1-a", "instance": "build-1",
           "bucket": "my-bucket", "machine_type": "c2d-highcpu-16", "hourly_cents": 60})
}

/// A ledger with one worker and one workspace over a small tree.
fn registered(tree: &Tree) -> Ops {
    tree.file("Cargo.toml", "[workspace]\n")
        .file("game/src/main.rs", "fn main() {}\n")
        .file("target/debug/game", "built")
        .file(".env", "SECRET=1");
    let ops = ops();
    call(&ops, "add_worker", &worker_args()).unwrap();
    call(
        &ops,
        "add_workspace",
        &json!({"name": "my-game", "root": tree.0.to_str().unwrap(), "worker": "build-1",
                "patterns": ["**", "!target/**"]}),
    )
    .unwrap();
    ops
}

fn build_args() -> Value {
    json!({"workspace": "my-game", "recipe": "rust-build", "packages": ["game"], "bin": "game",
           "profile": "measure", "target": "x86_64-unknown-linux-gnu", "jobs": 0, "confirm": true})
}

fn run(ops: &Ops, args: &Value, store: &Memory, vm: &Vm) -> Result<Value> {
    run_task(
        ops,
        &prepare(ops, args)?,
        &Remote {
            store,
            files: store,
            vm,
        },
        None,
    )
}

fn run_id(ops: &Ops, args: &Value, store: &Memory, vm: &Vm) -> String {
    run(ops, args, store, vm).unwrap()["task_id"]
        .as_str()
        .unwrap()
        .to_string()
}

fn kinds(ops: &Ops) -> Vec<String> {
    let mut events = ops.ledger.events(None, 100).unwrap();
    events.reverse();
    events
        .iter()
        .map(|e| format!("{}:{}", e["kind"].as_str().unwrap(), e["outcome"].as_str().unwrap()))
        .collect()
}

#[test]
fn the_manifest_is_exactly_the_protocols() {
    let row = TaskRow {
        task_id: new_task_id(1_797_624_900.0, "claim"),
        workspace: "my-game".into(),
        worker: "build-1".into(),
        recipe: "rust-build".into(),
        params: task_params("rust-build", &build_args()).unwrap(),
        source_sha256: "a".repeat(64),
        claim: "claim".into(),
        timeout_s: 1800,
        owner: "mcp:claude-code".into(),
        submitted_at: 1_797_624_900.0,
    };
    let m = manifest(&row);
    // The protocol's fields and no other: the runner refuses an unknown
    // top-level field.
    let mut keys: Vec<&str> = m.as_object().unwrap().keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        [
            "owner",
            "params",
            "protocol",
            "recipe",
            "source_sha256",
            "submitted_at",
            "task_id",
            "timeout_s",
            "workspace"
        ]
    );
    assert_eq!(m["protocol"], 1);
    assert!(task_id_shape(m["task_id"].as_str().unwrap()), "{}", m["task_id"]);
    assert!(m["task_id"].as_str().unwrap().starts_with("t-20261218T201500Z-"));
    assert_eq!(m["submitted_at"], "2026-12-18T20:15:00Z");
    assert_eq!(
        m["params"],
        json!({"packages": ["game"], "bin": "game", "profile": "measure",
               "target": "x86_64-unknown-linux-gnu", "jobs": 0})
    );
    assert_eq!(
        (&m["timeout_s"], &m["owner"], &m["recipe"]),
        (&json!(1800), &json!("mcp:claude-code"), &json!("rust-build"))
    );
    assert_eq!(m["source_sha256"], "a".repeat(64));
    // No null and nothing the call did not give.
    assert!(m["params"].as_object().unwrap().values().all(|v| !v.is_null()));
    assert!(m["params"].get("features").is_none());
    for bad in [
        "t-1",
        "t-20261218T201500Z-3F9C2A1B",
        "x-20261218T201500Z-3f9c2a1b",
        "t-20261218T201500Z-3f9c2a1b/..",
    ] {
        assert!(!task_id_shape(bad), "{bad}");
    }
    assert!(task_id_shape("t-20261218T201500Z-3f9c2a1b"));
    assert!(label("my-game") && label("0a") && !label("-a") && !label("A") && !label(&"a".repeat(41)));
}

#[test]
fn every_param_is_checked_as_the_runner_checks_it() {
    let base = |recipe: &str| json!({"recipe": recipe, "packages": ["game"]});
    let with = |recipe: &str, key: &str, value: Value| {
        let mut args = base(recipe);
        args[key] = value;
        task_params(recipe, &args)
    };
    let long = "a".repeat(81);
    for recipe in RECIPES.iter().filter(|r| r.starts_with("rust-")) {
        assert_eq!(
            task_params(recipe, &base(recipe)).unwrap(),
            json!({"packages": ["game"]})
        );
        assert!(
            task_params(recipe, &json!({"recipe": recipe})).is_err(),
            "packages are required"
        );
        assert!(with(recipe, "packages", json!([])).is_err());
        for bad in ["-p", "a b", "a/b", "a;b", "", "$(x)", &long] {
            assert!(with(recipe, "packages", json!([bad])).is_err(), "{recipe} {bad:?}");
            assert!(with(recipe, "features", json!([bad])).is_err(), "{recipe} {bad:?}");
        }
        assert!(with(recipe, "features", json!(["dev_tools", "fast-math"])).is_ok());
        assert!(with(recipe, "jobs", json!(256)).is_ok());
        assert!(with(recipe, "jobs", json!(257)).is_err());
        assert!(with(recipe, "jobs", json!(-1)).is_err());
        // An empty list is a flag left out, whatever the recipe.
        assert_eq!(
            with(recipe, "test_args", json!([])).unwrap(),
            json!({"packages": ["game"]})
        );
    }
    assert!(task_params("rust-deploy", &base("rust-deploy")).is_err());
    // Each recipe takes only its own params.
    assert!(with("rust-build", "bin", json!("game")).is_ok());
    assert!(with("rust-build", "bin", json!("-game")).is_err());
    assert!(with("rust-test", "bin", json!("game")).is_err());
    assert!(with("rust-clippy", "bin", json!("game")).is_err());
    assert!(with("rust-build", "test_args", json!(["x"])).is_err());
    assert!(with("rust-clippy", "test_args", json!(["x"])).is_err());
    assert!(with("rust-clippy", "profile", json!("release")).is_err());
    assert!(with("rust-test", "target", json!(TARGETS[0])).is_err());
    for target in TARGETS {
        assert!(with("rust-build", "target", json!(target)).is_ok());
    }
    // Reserved until its licence terms are accepted.
    assert!(with("rust-build", "target", json!("x86_64-pc-windows-msvc")).is_err());
    for profile in ["dev", "release", "measure", "ci-fast"] {
        assert!(with("rust-build", "profile", json!(profile)).is_ok(), "{profile}");
        assert!(with("rust-test", "profile", json!(profile)).is_ok(), "{profile}");
    }
    for profile in ["Release", "9x", "-x", "a b", &long[..33]] {
        assert!(with("rust-build", "profile", json!(profile)).is_err(), "{profile}");
    }
    for ok in [
        "--nocapture",
        "--test-threads=1",
        "module::test_name",
        "--skip",
        "slow,fast",
    ] {
        assert!(with("rust-test", "test_args", json!([ok])).is_ok(), "{ok}");
    }
    for bad in ["--format=json", "--format", "--logfile=x", "a b", "$(x)", "a/b", &long] {
        assert!(with("rust-test", "test_args", json!([bad])).is_err(), "{bad}");
    }
}

#[test]
fn render_params_are_bounded_and_need_no_packages() {
    let render = |args: Value| task_params("render-glb", &args);
    // Nothing given: the runner's defaults apply, so nothing is sent.
    assert_eq!(render(json!({})).unwrap(), json!({}));
    assert_eq!(
        render(json!({"views": 8, "size": 2048, "samples": 1, "wireframe": true})).unwrap(),
        json!({"views": 8, "size": 2048, "samples": 1, "wireframe": true})
    );
    // A switch left off is left out, as a CLI flag not given is.
    assert_eq!(render(json!({"wireframe": false})).unwrap(), json!({}));
    let one = |key: &str, value: Value| {
        let mut args = json!({});
        args[key] = value;
        render(args)
    };
    for &(key, low, high) in RENDER_RANGES {
        assert!(one(key, json!(low)).is_ok() && one(key, json!(high)).is_ok());
        let error = one(key, json!(high + 1)).unwrap_err().to_string();
        assert!(error.contains(&format!("from {low} to {high}")), "{error}");
        assert!(one(key, json!(low - 1)).is_err(), "{key}");
        assert!(one(key, json!("4")).is_err(), "{key}");
    }
    assert!(render(json!({"wireframe": "yes"})).is_err());
    // Each side takes only its own params.
    assert!(render(json!({"packages": ["game"]})).is_err());
    assert!(render(json!({"test_args": ["x"]})).is_err());
    for cargo in ["rust-build", "rust-test", "rust-clippy"] {
        assert!(task_params(cargo, &json!({"packages": ["game"], "views": 4})).is_err());
        assert!(task_params(cargo, &json!({"packages": ["game"], "wireframe": true})).is_err());
        assert!(task_params(cargo, &json!({})).is_err(), "cargo still needs packages");
    }
}

#[test]
fn decimate_params_are_one_bounded_target_and_no_packages() {
    let decimate = |args: Value| task_params("decimate-glb", &args);
    assert_eq!(decimate(json!({"faces": 5000})).unwrap(), json!({"faces": 5000}));
    assert_eq!(decimate(json!({"percent": 25})).unwrap(), json!({"percent": 25}));
    // One target, never none and never two.
    for bad in [json!({}), json!({"faces": 5000, "percent": 25})] {
        let error = decimate(bad).unwrap_err().to_string();
        assert!(error.contains("exactly one of `faces` and `percent`"), "{error}");
    }
    for &(key, low, high) in DECIMATE_RANGES {
        let one = |value: Value| {
            let mut args = json!({});
            args[key] = value;
            decimate(args)
        };
        assert!(one(json!(low)).is_ok() && one(json!(high)).is_ok());
        let error = one(json!(high + 1)).unwrap_err().to_string();
        assert!(error.contains(&format!("from {low} to {high}")), "{error}");
        assert!(one(json!(low - 1)).is_err(), "{key}");
        assert!(one(json!(0.5)).is_err() && one(json!("5000")).is_err(), "{key}");
    }
    // Each recipe takes only its own params.
    assert!(decimate(json!({"faces": 5000, "packages": ["game"]})).is_err());
    assert!(decimate(json!({"faces": 5000, "views": 4})).is_err());
    assert!(decimate(json!({"faces": 5000, "wireframe": true})).is_err());
    assert!(task_params("render-glb", &json!({"faces": 5000})).is_err());
    assert!(task_params("rust-build", &json!({"packages": ["game"], "percent": 50})).is_err());
}

#[test]
fn a_run_uploads_once_queues_once_and_starts_a_stopped_worker() {
    let tree = Tree::new("run");
    let ops = registered(&tree);
    let (store, vm) = (Memory::default(), Vm::new("TERMINATED"));
    // A timeout outside the protocol's range is refused before anything
    // is read or written.
    for timeout in [0, 86401] {
        let mut args = build_args();
        args["timeout_s"] = json!(timeout);
        assert!(run(&ops, &args, &store, &vm).is_err());
    }
    assert!(store.names().is_empty());

    let first = run(&ops, &build_args(), &store, &vm).unwrap();
    let id = first["task_id"].as_str().unwrap().to_string();
    let sha = first["source_sha256"].as_str().unwrap().to_string();
    assert_eq!(first["state"], "queued");
    assert_eq!((&first["source_uploaded"], &first["files"]), (&json!(true), &json!(2)));
    assert_eq!(first["estimated_max_cents"], 30);
    // The bucket holds the snapshot, the status and the manifest, and
    // nothing else; each was written create-only, status before manifest.
    let (source, status, queue) = (
        format!("source/{sha}.tar.gz"),
        format!("tasks/{id}/status.json"),
        format!("queue/build-1/{id}.json"),
    );
    assert_eq!(store.names(), vec![queue.clone(), source.clone(), status.clone()]);
    assert_eq!(
        *store.puts.borrow(),
        vec![(source.clone(), true), (status.clone(), true), (queue.clone(), true)]
    );
    let queued = store.json(&queue);
    assert_eq!(queued["task_id"], id.as_str());
    assert_eq!(
        (&queued["source_sha256"], &queued["owner"]),
        (&json!(sha), &json!("mcp:claude-code"))
    );
    assert_eq!(
        store.json(&status),
        json!({"protocol": 1, "task_id": id, "state": "queued", "worker": "build-1",
               "updated_at": queued["submitted_at"], "log_bytes": 0})
    );
    // Only allow-listed files travelled: no build output, no .env.
    let archive = store.objects.borrow()[&source].clone();
    assert_eq!(format!("{:x}", Sha256::digest(&archive)), sha);
    let names: Vec<String> = crate::snapshot::tests::unpack(&archive)
        .into_iter()
        .map(|(n, _)| n)
        .collect();
    assert_eq!(names, vec!["Cargo.toml", "game/src/main.rs"]);
    // The VM was looked at after queueing, and started.
    assert_eq!(
        (&first["worker_status"], &first["worker_started"]),
        (&json!("TERMINATED"), &json!(true))
    );
    assert_eq!(*vm.asked.borrow(), vec!["start"]);
    assert_eq!(kinds(&ops)[2..], ["run_task:queued", "start_worker:requested"]);

    // The same work again is the same task: nothing uploaded or queued.
    *vm.status.borrow_mut() = "RUNNING";
    let again = run(&ops, &build_args(), &store, &vm).unwrap();
    assert_eq!((&again["task_id"], &again["already"]), (&json!(id), &json!(true)));
    assert_eq!(store.names().len(), 3);
    assert_eq!(store.puts.borrow().len(), 3);
    // Different params are different work, on the same snapshot.
    let mut other = build_args();
    other["profile"] = json!("release");
    let second = run(&ops, &other, &store, &vm).unwrap();
    assert_ne!(second["task_id"], id.as_str());
    assert_eq!(
        (&second["source_uploaded"], &second["worker_started"]),
        (&json!(false), &json!(false))
    );
    assert_eq!(*vm.asked.borrow(), vec!["start"]);
    // Once the first has ended, the same work can be queued again.
    ops.ledger.update_task(&id, "passed", Some(0), None, None).unwrap();
    let rerun = run(&ops, &build_args(), &store, &vm).unwrap();
    assert!(rerun["already"].is_null() && rerun["task_id"] != id.as_str());
    // Changed source is different work too.
    tree.file("game/src/main.rs", "fn main() { loop {} }\n");
    let changed = run(&ops, &other, &store, &vm).unwrap();
    assert!(changed["already"].is_null());
    assert_ne!(changed["source_sha256"], sha.as_str());
    assert_eq!(changed["source_uploaded"], true);
    // Nothing recorded names the bucket, the project or a secret.
    let recorded = format!(
        "{:?}{:?}",
        ops.ledger.events(None, 100).unwrap(),
        ops.ledger.tasks(None, None, 100).unwrap()
    );
    for private in ["my-bucket", "my-project", "rpa_very_secret_value", "SECRET"] {
        assert!(!recorded.contains(private), "{private}");
    }
}

#[test]
fn a_queue_write_that_fails_leaves_the_task_unsent_and_the_work_free_to_ask_again() {
    let tree = Tree::new("unsent");
    let ops = registered(&tree);
    let (store, vm) = (Memory::default(), Vm::new("RUNNING"));
    *store.broken.borrow_mut() = Some("queue/".into());
    let error = format!("{:#}", run(&ops, &build_args(), &store, &vm).unwrap_err());
    assert!(
        error.contains("may not have been queued") && error.contains("outcome unknown"),
        "{error}"
    );
    let row = ops.ledger.tasks(None, None, 10).unwrap().remove(0);
    let id = row["task_id"].as_str().unwrap().to_string();
    assert!(error.contains(&id));
    assert_eq!(row["state"], "unsent");
    assert!(kinds(&ops).contains(&"run_task:unconfirmed".to_string()));
    // Our own status object does not make it queued: only a manifest does.
    let remote = Remote {
        store: &store,
        files: &store,
        vm: &vm,
    };
    let shown = refresh(&ops, &id, &remote).unwrap();
    assert_eq!((&shown["state"], &shown["done"]), (&json!("unsent"), &json!(true)));
    // If the write landed after all, the task is the worker's.
    store.set(&format!("claimed/build-1/{id}.json"), &json!({}));
    assert_eq!(refresh(&ops, &id, &remote).unwrap()["state"], "queued");
    // And the claim was free meanwhile: asking again queues a new task.
    ops.ledger.update_task(&id, "unsent", None, None, None).unwrap();
    *store.broken.borrow_mut() = None;
    let retry = run(&ops, &build_args(), &store, &vm).unwrap();
    assert!(retry["already"].is_null() && retry["task_id"] != id.as_str());
}

#[test]
fn a_task_is_read_from_the_worker_recorded_and_its_log_scrubbed() {
    let tree = Tree::new("show");
    let ops = registered(&tree);
    let (store, vm) = (Memory::default(), Vm::new("RUNNING"));
    let remote = Remote {
        store: &store,
        files: &store,
        vm: &vm,
    };
    let id = run_id(&ops, &build_args(), &store, &vm);
    let sha = ops.ledger.task(&id).unwrap().unwrap()["source_sha256"].clone();

    // Still queued and the worker has powered off: it is started again.
    *vm.status.borrow_mut() = "TERMINATED";
    let queued = refresh(&ops, &id, &remote).unwrap();
    assert_eq!((&queued["state"], &queued["done"]), (&json!("queued"), &json!(false)));
    assert_eq!((&queued["worker_started"], vm.asked.borrow().len()), (&json!(true), 1));
    // A VM still stopping refuses the start; that is said, not raised.
    *vm.status.borrow_mut() = "STOPPING";
    let stopping = refresh(&ops, &id, &remote).unwrap();
    assert_eq!(stopping["worker_started"], false);
    assert!(
        stopping["worker_problem"]
            .as_str()
            .unwrap()
            .contains("RESOURCE_NOT_READY")
    );

    store.set(
        &format!("tasks/{id}/status.json"),
        &json!({"protocol": 1, "task_id": id, "state": "running", "worker": "build-1",
                "step": "cargo build\u{7}", "started_at": "2026-12-18T20:16:00Z",
                "updated_at": "2026-12-18T20:16:30Z", "log_bytes": 18234}),
    );
    let running = refresh(&ops, &id, &remote).unwrap();
    assert_eq!(
        (&running["state"], &running["step"]),
        (&json!("running"), &json!("cargo build"))
    );
    assert_eq!(
        (&running["log_bytes"], &running["done"]),
        (&json!(18234), &json!(false))
    );
    assert!(
        running["worker_started"].is_null(),
        "a running task's worker is left alone"
    );
    assert_eq!(ops.ledger.task(&id).unwrap().unwrap()["state"], "running");

    store.objects.borrow_mut().insert(
        format!("tasks/{id}/log.txt"),
        b"line one\nkey rpa_very_secret_value\x1b[0m\nlast line\n".to_vec(),
    );
    let tail = log_tail(&ops, &id, 4096, &store).unwrap();
    assert_eq!(tail, "line one\nkey [redacted][0m\nlast line\n");
    assert_eq!(log_tail(&ops, &id, 10, &store).unwrap(), "last line\n");

    store.set(
        &format!("tasks/{id}/result.json"),
        &json!({"protocol": 1, "task_id": id, "state": "passed", "exit_code": 0, "worker": "build-1",
                "machine_type": "c2d-highcpu-16", "source_sha256": sha, "recipe": "rust-build", "params": {},
                "started_at": "2026-12-18T20:16:00Z", "finished_at": "2026-12-18T20:18:22Z", "duration_s": 142.3,
                "toolchain": {"rustc": "1.100.1", "cargo": "1.100.1"},
                "cache": {"target_dir_warm": true, "sccache_hits": 0, "sccache_misses": 0},
                "artifacts": [{"name": "game", "sha256": "b".repeat(64), "bytes": 123456},
                              {"name": "../../evil", "sha256": "b".repeat(64), "bytes": 1},
                              {"name": "short-hash", "sha256": "abc", "bytes": 1}],
                "refusal": null}),
    );
    let done = refresh(&ops, &id, &remote).unwrap();
    assert_eq!(
        (&done["state"], &done["done"], &done["exit_code"]),
        (&json!("passed"), &json!(true), &json!(0))
    );
    assert_eq!(done["duration_s"], 142.3);
    assert_eq!(done["toolchain"]["rustc"], "1.100.1");
    assert_eq!(done["cache"]["target_dir_warm"], true);
    assert_eq!(
        done["artifacts"],
        json!([{"name": "game", "sha256": "b".repeat(64), "bytes": 123456}])
    );
    assert_eq!(done["artifacts_refused"], 2);
    let row = ops.ledger.task(&id).unwrap().unwrap();
    assert_eq!((&row["state"], &row["exit_code"]), (&json!("passed"), &json!(0)));
    assert_eq!(row["artifacts"][0]["name"], "game");
    // Each change of state was recorded once.
    let states = || -> Vec<String> {
        kinds(&ops)
            .into_iter()
            .filter(|k| k.starts_with("task-state"))
            .collect()
    };
    assert_eq!(states(), ["task-state:running", "task-state:passed"]);
    refresh(&ops, &id, &remote).unwrap();
    assert_eq!(states().len(), 2);

    // An interrupted task has a result with no exit code.
    let mut release = build_args();
    release["profile"] = json!("release");
    let other = run_id(&ops, &release, &store, &vm);
    let result = format!("tasks/{other}/result.json");
    store.set(
        &result,
        &json!({"protocol": 1, "task_id": other, "state": "interrupted", "exit_code": null, "artifacts": []}),
    );
    let cut = refresh(&ops, &other, &remote).unwrap();
    assert_eq!((&cut["state"], &cut["done"]), (&json!("interrupted"), &json!(true)));
    assert!(cut["exit_code"].is_null());

    // What is not about this task, or not a known state, is refused.
    for bad in [
        json!({"protocol": 1, "task_id": id, "state": "passed"}),
        json!({"protocol": 2, "task_id": other, "state": "passed"}),
        json!({"protocol": 1, "task_id": other, "state": "exploded"}),
        json!({"protocol": 1, "task_id": other, "state": "passed", "source_sha256": "c".repeat(64)}),
    ] {
        store.set(&result, &bad);
        assert!(refresh(&ops, &other, &remote).is_err(), "{bad}");
    }
    assert!(
        refresh(&ops, "t-20000101T000000Z-00000000", &remote).is_err(),
        "unknown to this ledger"
    );
    assert!(refresh(&ops, "../../etc", &remote).is_err());
}

#[test]
fn a_wait_is_bounded_and_a_cancel_is_one_object() {
    let tree = Tree::new("wait");
    let ops = registered(&tree);
    let (store, vm) = (Memory::default(), Vm::new("RUNNING"));
    let remote = Remote {
        store: &store,
        files: &store,
        vm: &vm,
    };
    let id = run_id(&ops, &build_args(), &store, &vm);
    let began = Instant::now();
    let waiting = wait_task(
        &ops,
        &id,
        Duration::from_millis(120),
        Duration::from_millis(20),
        &remote,
    )
    .unwrap();
    assert_eq!((&waiting["state"], &waiting["done"]), (&json!("queued"), &json!(false)));
    assert!(began.elapsed() >= Duration::from_millis(120) && began.elapsed() < Duration::from_secs(5));
    // The table caps one call well under a minute.
    let limit = crate::table::find("wait_task")
        .unwrap()
        .param("timeout_s")
        .unwrap()
        .kind;
    assert!(matches!(limit, crate::table::Kind::Int { min: 1, max: 50 }));

    let cancelled = cancel_task(&ops, &id, &remote).unwrap();
    assert_eq!(cancelled["cancel_requested"], true);
    assert_eq!(store.objects.borrow()[&format!("tasks/{id}/cancel")], b"");
    cancel_task(&ops, &id, &remote).unwrap();
    store.set(
        &format!("tasks/{id}/result.json"),
        &json!({"protocol": 1, "task_id": id, "state": "cancelled", "exit_code": null}),
    );
    let began = Instant::now();
    let ended = wait_task(&ops, &id, Duration::from_secs(30), Duration::from_secs(3), &remote).unwrap();
    assert_eq!((&ended["state"], &ended["done"]), (&json!("cancelled"), &json!(true)));
    assert!(
        began.elapsed() < Duration::from_secs(2),
        "an ended task returns at once"
    );
    assert!(cancel_task(&ops, &id, &remote).is_err(), "nothing left to cancel");
}

#[test]
fn artifacts_are_pulled_by_hash_into_one_folder_and_nowhere_else() {
    let tree = Tree::new("pull");
    let ops = registered(&tree);
    let (store, vm) = (Memory::default(), Vm::new("RUNNING"));
    let id = run_id(&ops, &build_args(), &store, &vm);
    let out = Tree::new("pull-out");
    let dir = out.0.join("bin");
    let args = |names: Value| json!({"task_id": id, "dir": dir.to_str().unwrap(), "names": names});
    let pull = |names: Value| {
        pull_artifacts(
            &ops,
            &args(names),
            &Remote {
                store: &store,
                files: &store,
                vm: &vm,
            },
        )
    };
    assert!(pull(json!([])).is_err(), "no result yet");

    let (game, tool) = (b"game binary".to_vec(), b"tool binary".to_vec());
    let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
    let object = |name: &str| format!("tasks/{id}/artifacts/{name}");
    store.objects.borrow_mut().insert(object("game"), game.clone());
    store.objects.borrow_mut().insert(object("tool.exe"), tool.clone());
    let result = |game_sha: &str| {
        let odd = |name: &str| json!({"name": name, "sha256": sha(&tool), "bytes": tool.len()});
        json!({"protocol": 1, "task_id": id, "state": "passed", "exit_code": 0,
               "artifacts": [{"name": "game", "sha256": game_sha, "bytes": game.len()}, odd("tool.exe"),
                             odd("../escape"), odd("sub/dir"), odd(".hidden"), odd("NUL"), odd("C:evil")]})
    };
    let result_object = format!("tasks/{id}/result.json");
    store.set(&result_object, &result(&sha(&game)));
    // Only plain file names are artifacts at all.
    assert_eq!(artifacts_of(&ops, &id, &store).unwrap().len(), 2);
    for name in [
        "../escape",
        "sub/dir",
        ".hidden",
        "NUL",
        "C:evil",
        "..",
        "/abs",
        "a\\b",
        "com1.txt",
        "x.",
    ] {
        assert!(!artifact_name(name), "{name}");
        assert!(pull(json!([name])).is_err(), "{name}");
    }
    assert!(
        pull_artifacts(
            &ops,
            &json!({"task_id": id, "dir": "relative/dir"}),
            &Remote {
                store: &store,
                files: &store,
                vm: &vm
            }
        )
        .is_err()
    );
    assert!(!dir.exists(), "a refused pull makes nothing");

    let pulled = pull(json!(["game"])).unwrap();
    assert_eq!(
        pulled["artifacts"],
        json!([{"name": "game", "sha256": sha(&game), "bytes": game.len(), "outcome": "pulled"}])
    );
    assert_eq!(fs::read(dir.join("game")).unwrap(), game);
    // All of them: the one already there is left alone.
    let all = pull(json!([])).unwrap();
    let outcomes: Vec<&str> = all["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["outcome"].as_str().unwrap())
        .collect();
    assert_eq!(outcomes, ["present", "pulled"]);
    // A stale file is replaced by the recorded one.
    fs::write(dir.join("game"), b"old build").unwrap();
    assert_eq!(pull(json!(["game"])).unwrap()["artifacts"][0]["outcome"], "replaced");
    assert_eq!(fs::read(dir.join("game")).unwrap(), game);
    let files = || -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    };
    assert_eq!(files(), ["game", "tool.exe"], "no partial file is left");
    assert_eq!(fs::read_dir(&out.0).unwrap().count(), 1, "nothing outside the folder");

    // Bytes that do not match the recorded hash are not kept.
    store.set(&result_object, &result(&"0".repeat(64)));
    let error = pull(json!(["game"])).unwrap_err().to_string();
    assert!(error.contains("does not match"), "{error}");
    assert_eq!(
        fs::read(dir.join("game")).unwrap(),
        game,
        "the file there before is untouched"
    );
    assert_eq!(files(), ["game", "tool.exe"]);
    // Listed but missing from the bucket.
    store.set(&result_object, &result(&sha(&game)));
    store.objects.borrow_mut().remove(&object("game"));
    fs::remove_file(dir.join("game")).unwrap();
    assert!(pull(json!(["game"])).is_err());
    assert_eq!(files(), ["tool.exe"]);
}

#[test]
fn workspaces_and_workers_are_checked_when_registered() {
    let tree = Tree::new("register");
    let ops = registered(&tree);
    let root = tree.0.to_str().unwrap();
    // A workspace: a name, a real directory, patterns inside it, a known worker.
    let space = |key: &str, value: Value| {
        let mut args = json!({"name": "other", "root": root, "worker": "build-1", "patterns": ["src/**"]});
        args[key] = value;
        call(&ops, "add_workspace", &args)
    };
    for (key, bad) in [
        ("name", json!("Has Space")),
        ("name", json!("-lead")),
        ("name", json!("a".repeat(41))),
        ("name", json!("my-game")),
        ("root", json!("relative/path")),
        ("root", json!(tree.0.join("missing").to_str().unwrap())),
        ("root", json!(tree.0.join("Cargo.toml").to_str().unwrap())),
        ("patterns", json!([])),
        ("patterns", json!(["../**"])),
        ("patterns", json!(["/etc/**"])),
        ("patterns", json!(["!only/exclusions"])),
        ("worker", json!("no-such-worker")),
    ] {
        assert!(space(key, bad.clone()).is_err(), "{key} {bad}");
    }
    assert_eq!(ops.ledger.workspaces().unwrap().len(), 1);
    let shown = call(&ops, "show_workspace", &json!({"name": "my-game"})).unwrap();
    assert_eq!(shown["patterns"], json!(["**", "!target/**"]));
    assert!(!shown["root"].as_str().unwrap().starts_with(r"\\?\"));

    let plan = call(&ops, "plan_workspace", &json!({"name": "my-game"})).unwrap();
    assert_eq!(
        (&plan["files"], &plan["bytes"], &plan["dry_run"]),
        (&json!(2), &json!(25), &json!(true))
    );
    assert_eq!(plan["source_sha256"].as_str().unwrap().len(), 64);
    assert!(!plan.to_string().contains("main.rs"), "a plan names no file");
    assert_eq!(call(&ops, "plan_workspace", &json!({"name": "my-game"})).unwrap(), plan);

    // A worker: every part a name that is safe in a URL.
    let worker = |key: &str, value: Value| {
        let mut args = worker_args();
        args["name"] = json!("second");
        args[key] = value;
        call(&ops, "add_worker", &args)
    };
    for (key, bad) in [
        ("name", json!("Bad_Name")),
        ("name", json!("build-1")),
        ("project", json!("short")),
        ("project", json!("my-project/other")),
        ("zone", json!("us-central1-a/../x")),
        ("instance", json!("vm?x=1")),
        ("instance", json!("")),
        ("bucket", json!("gs://my-bucket")),
        ("bucket", json!("b")),
        ("prefix", json!("../mp")),
        ("prefix", json!("")),
        ("machine_type", json!("c2d highcpu")),
    ] {
        assert!(worker(key, bad.clone()).is_err(), "{key} {bad}");
    }
    let added = worker("prefix", json!("team/mp")).unwrap();
    assert_eq!(
        (&added["prefix"], &added["idle_shutdown_s"]),
        (&json!("team/mp"), &json!(900))
    );
    let listed = call(&ops, "list_workers", &json!({})).unwrap();
    assert_eq!(listed["items"].as_array().unwrap().len(), 2);
    // A worker a workspace names stays until the workspace goes.
    let gone = json!({"name": "build-1", "confirm": true});
    let error = call(&ops, "remove_worker", &gone).unwrap_err();
    assert!(error.to_string().contains("my-game"));
    call(&ops, "remove_workspace", &json!({"name": "my-game", "confirm": true})).unwrap();
    call(&ops, "remove_worker", &gone).unwrap();
    assert!(call(&ops, "remove_worker", &gone).is_err());
    assert!(call(&ops, "show_workspace", &json!({"name": "my-game"})).is_err());
}

#[test]
fn a_plan_estimates_and_reads_but_never_writes() {
    let tree = Tree::new("plan");
    let ops = registered(&tree);
    let (store, vm) = (Memory::default(), Vm::new("TERMINATED"));
    let remote = Remote {
        store: &store,
        files: &store,
        vm: &vm,
    };
    let mut args = build_args();
    args.as_object_mut().unwrap().remove("confirm");
    args["timeout_s"] = json!(3600);
    let events = ops.ledger.last_event_id().unwrap();
    let plan = plan_task(&ops, &args, |_, sha| plan_remote(&remote, sha, false)).unwrap();
    assert_eq!((&plan["dry_run"], &plan["worker"]), (&json!(true), &json!("build-1")));
    assert_eq!(
        (&plan["estimated_max_cents"], &plan["idle_tail_cents"]),
        (&json!(60), &json!(15))
    );
    assert_eq!(
        (&plan["worker_needs_start"], &plan["source_uploaded"]),
        (&json!(true), &json!(false))
    );
    assert!(plan["already_queued"].is_null());
    assert!(store.names().is_empty() && vm.asked.borrow().is_empty());
    assert_eq!(ops.ledger.last_event_id().unwrap(), events);
    assert!(ops.ledger.tasks(None, None, 10).unwrap().is_empty());
    // Without a credential the plan still stands, and says what it could not see.
    let offline = plan_task(&ops, &args, |_, _| bail!("no Google Cloud credential is configured")).unwrap();
    assert_eq!(offline["worker_status"], "unknown");
    let keyless = plan_task(&ops, &args, |_, _| {
        Err(crate::settings::KeyProblem("run `modelpnt config set google`".into()).into())
    })
    .unwrap();
    assert!(
        !keyless.to_string().contains("config set"),
        "machine setup stays out of a result"
    );
    assert_eq!(offline["source_sha256"], plan["source_sha256"]);
    // The plan names the task that already holds this work.
    args["confirm"] = json!(true);
    let id = json!(run_id(&ops, &args, &store, &vm));
    let after = plan_task(&ops, &args, |_, sha| plan_remote(&remote, sha, false)).unwrap();
    assert_eq!(
        (&after["already_queued"], &after["source_uploaded"]),
        (&id, &json!(true))
    );
    // An unknown workspace, worker or recipe is refused in the plan too.
    for (key, bad) in [("workspace", "nope"), ("worker", "nope"), ("recipe", "nope")] {
        let mut wrong = args.clone();
        wrong[key] = json!(bad);
        assert!(
            plan_task(&ops, &wrong, |_, sha| plan_remote(&remote, sha, false)).is_err(),
            "{key}"
        );
    }
    // Listing pages and filters from the ledger alone.
    let listed = call(
        &ops,
        "list_tasks",
        &json!({"workspace": "my-game", "state": "queued", "limit": 1}),
    )
    .unwrap();
    assert_eq!(listed["items"][0]["task_id"], id);
    assert!(listed["next_cursor"].is_null());
    let passed = call(&ops, "list_tasks", &json!({"state": "passed"})).unwrap();
    assert!(passed["items"].as_array().unwrap().is_empty());
}

#[test]
fn a_worker_is_shown_with_what_could_be_read_and_switched_by_request() {
    let tree = Tree::new("worker");
    let ops = registered(&tree);
    let worker = ops.ledger.worker("build-1").unwrap().unwrap();
    let (store, vm) = (Memory::default(), Vm::new("RUNNING"));
    let remote = Remote {
        store: &store,
        files: &store,
        vm: &vm,
    };
    let bare = show_worker(&worker, &remote);
    assert_eq!(
        (&bare["instance_status"], &bare["queued"]),
        (&json!("RUNNING"), &json!(0))
    );
    assert!(bare["heartbeat"].is_null());
    store.set(
        "workers/build-1/heartbeat.json",
        &json!({"protocol": 1, "worker": "build-1", "updated_at": "2026-12-18T20:15:00Z", "state": "idle",
                "task_id": null, "idle_since": "2026-12-18T20:10:00Z", "runner_version": "1",
                "recipes": ["rust-build", "rust-test", "rust-clippy"], "machine_type": "c2d-highcpu-16",
                "vcpus": 16, "disk_free_gb": 71, "token": "should never be relayed"}),
    );
    store.set("queue/build-1/t-20261218T201500Z-3f9c2a1b.json", &json!({}));
    let shown = show_worker(&worker, &remote);
    assert_eq!(
        (&shown["heartbeat"]["state"], &shown["heartbeat"]["vcpus"]),
        (&json!("idle"), &json!(16))
    );
    assert_eq!(shown["heartbeat"]["recipes"].as_array().unwrap().len(), 3);
    assert_eq!(shown["queued"], 1);
    assert!(!shown.to_string().contains("should never be relayed"));
    // A heartbeat for another worker is a problem, not a result.
    store.set(
        "workers/build-1/heartbeat.json",
        &json!({"protocol": 1, "worker": "other", "state": "idle"}),
    );
    let wrong = show_worker(&worker, &remote);
    assert!(wrong["heartbeat"].is_null());
    assert!(wrong["problems"][0].as_str().unwrap().starts_with("heartbeat"));

    let stopped = switch_worker(&ops, "stop_worker", &worker, &remote).unwrap();
    assert_eq!(
        (&stopped["requested"], &stopped["instance_status_before"]),
        (&json!("stop"), &json!("RUNNING"))
    );
    switch_worker(&ops, "start_worker", &worker, &remote).unwrap();
    assert_eq!(*vm.asked.borrow(), vec!["stop", "start"]);
    assert_eq!(kinds(&ops)[2..], ["stop_worker:requested", "start_worker:requested"]);
}

#[test]
fn the_table_gives_each_operation_the_power_its_consequence_needs() {
    use crate::table::{Power, TASK_STATES, find};
    let powers = |name: &str| find(name).unwrap().powers.to_vec();
    // Naming a local tree, uploading it and writing local files are content.
    assert_eq!(powers("add_workspace"), [Power::Content]);
    assert_eq!(powers("run_task"), [Power::Deploy, Power::Content]);
    assert_eq!(powers("pull_artifact"), [Power::Content]);
    for name in [
        "run_task",
        "cancel_task",
        "start_worker",
        "stop_worker",
        "remove_worker",
        "remove_workspace",
    ] {
        assert!(find(name).unwrap().needs_confirm(), "{name}");
    }
    for name in [
        "plan_task",
        "plan_workspace",
        "list_tasks",
        "list_artifacts",
        "list_workers",
        "list_workspaces",
    ] {
        let op = find(name).unwrap();
        assert!(
            op.powers.is_empty() && op.hints.read_only && !op.needs_confirm(),
            "{name}"
        );
    }
    assert_eq!(STATES.len() + 1, TASK_STATES.len());
    assert!(STATES.iter().all(|s| TASK_STATES.contains(s)));
}

// ---- exec hosts

const ACCOUNT: &str = "worker@my-project.iam.gserviceaccount.com";

fn host_args() -> Value {
    json!({"name": "heavy-1", "project": "my-project", "zone": "us-central1-a", "instance": "heavy-1",
           "bucket": "my-bucket", "profile": "exec-host", "owner": "someone", "purpose": "game-builds",
           "service_account": ACCOUNT})
}

type Step<'s> = &'s mut dyn FnMut(&Remote) -> Result<()>;

/// The same bucket and VM for every step, as one worker's would be.
fn with<'a>(store: &'a Memory, vm: &'a Vm) -> impl Fn(&Worker, Step) -> Result<()> + 'a {
    move |_, step| {
        step(&Remote {
            store,
            files: store,
            vm,
        })
    }
}

/// A ledger with an exec host and a workspace over a small tree.
fn host_registered(tree: &Tree, store: &Memory, vm: &Vm) -> Ops {
    tree.file("Cargo.toml", "[workspace]\n")
        .file("game/src/main.rs", "fn main() {}\n")
        .file("assets/big.bin", "ASSET")
        .file(".env", "SECRET=1");
    let mut ops = ops();
    // Each in-memory bucket needs its own stored-file cache. The workspace
    // excludes target/** and the fixture removes that directory on drop.
    ops.db_path = tree.0.join("target").join("ledger.sqlite3");
    let mut args = host_args();
    args["create"] = json!(true);
    args["confirm"] = json!(true);
    add_worker(&ops, &args, &with(store, vm)).unwrap();
    call(
        &ops,
        "add_workspace",
        &json!({"name": "my-game", "root": tree.0.to_str().unwrap(), "worker": "heavy-1",
                "patterns": ["**", "!target/**"]}),
    )
    .unwrap();
    ops
}

fn command_args(words: &[&str]) -> Value {
    json!({"workspace": "my-game", "recipe": "run-command", "command": words, "outputs": ["captures"],
           "timeout_s": 600, "confirm": true})
}

#[test]
fn an_exec_host_is_planned_then_created_with_its_runner_and_recorded() {
    let ops = ops();
    let (store, vm) = (Memory::default(), Vm::new("RUNNING"));
    let mut args = host_args();
    args["create"] = json!(true);
    // Without confirm: the plan, and nothing made, sent or recorded.
    let plan = add_worker(&ops, &args, &with(&store, &vm)).unwrap();
    assert_eq!(plan["dry_run"], true);
    let would = &plan["would_create"];
    assert_eq!(would["machine_type"], "c2d-standard-8");
    assert_eq!(would["hourly_cents"], 37);
    assert_eq!(would["most_cents_if_never_idle"], 37 * 24 * 14);
    assert_eq!(would["disk_gb"], 90);
    assert_eq!(plan["quota"]["checked"]["SSD_TOTAL_GB"]["need"], 120);
    assert_eq!(plan["quota"]["checked"]["C2D_CPUS"]["need"], 8);
    assert!(vm.created.borrow().is_none() && store.names().is_empty());
    assert!(ops.ledger.worker("heavy-1").unwrap().is_none());
    assert!(crate::table::find("add_worker").unwrap().dry_run(&args));
    // Confirmed: the runner goes up first, then the VM is created and recorded.
    args["confirm"] = json!(true);
    let made = add_worker(&ops, &args, &with(&store, &vm)).unwrap();
    assert_eq!(made["profile"]["kind"], "exec-host");
    assert_eq!(made["profile"]["cleanup"], "deleted-at-date");
    assert_eq!(
        store.names(),
        ["runner/decimate_glb.py", "runner/render_glb.py", "runner/runner.py"]
    );
    let payload = vm.created.borrow().clone().unwrap();
    assert_eq!(payload["labels"]["owner"], "someone");
    let worker = ops.ledger.worker("heavy-1").unwrap().unwrap();
    assert!(worker.exec_host());
    assert_eq!(kinds(&ops), ["create_worker:requested", "add_worker:ok"]);
    // A plain worker is never created, and an exec host never idles forever.
    let mut plain = args.clone();
    plain["profile"] = json!("task");
    plain["name"] = json!("other");
    assert!(add_worker(&ops, &plain, &with(&store, &vm)).is_err());
    let mut forever = args.clone();
    forever["name"] = json!("forever");
    forever["idle_shutdown_s"] = json!(0);
    assert!(add_worker(&ops, &forever, &with(&store, &vm)).is_err());
    // Adopting a VM the person made records the profile; deleting it is theirs.
    let mut adopted = host_args();
    adopted["name"] = json!("adopted");
    adopted["machine_type"] = json!("c2d-standard-8");
    adopted["hourly_cents"] = json!(37);
    let shown = add_worker(&ops, &adopted, &with(&store, &vm)).unwrap();
    assert_eq!(shown["profile"]["cleanup"], "person-removes");
    let refused = remove_worker(
        &ops,
        &json!({"name": "adopted", "delete_vm": true, "confirm": true}),
        &with(&store, &vm),
    );
    assert!(
        refused
            .unwrap_err()
            .to_string()
            .contains("only an exec host it created")
    );
}

#[test]
fn a_command_syncs_the_tree_and_holds_the_host_alone() {
    let tree = Tree::new("exec-run");
    let (store, vm) = (Memory::default(), Vm::new("TERMINATED"));
    let ops = host_registered(&tree, &store, &vm);
    let words = ["cargo", "build", "--release"];
    let first = run(&ops, &command_args(&words), &store, &vm).unwrap();
    let id = first["task_id"].as_str().unwrap().to_string();
    assert_eq!(first["worker_started"], true);
    assert_eq!(first["sync"]["files"], 3, "{first}");
    let tree_sha = first["source_sha256"].as_str().unwrap();
    assert!(store.names().contains(&format!("sync/trees/{tree_sha}.json")));
    // The manifest carries the command as words and the tree as its source.
    let manifest = store.json(&format!("queue/heavy-1/{id}.json"));
    assert_eq!(manifest["recipe"], "run-command");
    assert_eq!(manifest["params"], json!({"command": words, "outputs": ["captures"]}));
    assert_eq!(manifest["source_sha256"], tree_sha);
    // Its files are in the bucket's shared folder, and the manifest says so:
    // a runner from before that folder refuses the field instead of looking
    // under its prefix and finding nothing.
    assert_eq!(manifest["files_at"], "bucket");
    // The same work again is the same task.
    let again = run(&ops, &command_args(&words), &store, &vm).unwrap();
    assert_eq!(
        (again["task_id"].as_str(), &again["already"]),
        (Some(id.as_str()), &json!(true))
    );
    // Other work is refused while it holds the host, naming the holder.
    let busy = run(&ops, &command_args(&["cargo", "test"]), &store, &vm)
        .unwrap_err()
        .to_string();
    assert!(busy.contains(&id) && busy.contains("replace_task_id"), "{busy}");
    // Naming it replaces it: a stop is asked of the runner, and the new run queued.
    let mut replacing = command_args(&["cargo", "test"]);
    replacing["replace_task_id"] = json!(id);
    let second = run_task(
        &ops,
        &prepare(&ops, &replacing).unwrap(),
        &Remote {
            store: &store,
            files: &store,
            vm: &vm,
        },
        Some(&id),
    )
    .unwrap();
    assert_eq!(second["replaced"], json!(id));
    assert!(store.names().contains(&format!("tasks/{id}/cancel")));
    assert_ne!(second["task_id"], json!(id));
    // A command line runs only on an exec host, and only run-command takes one.
    let plain = Tree::new("exec-plain");
    let plain_ops = registered(&plain);
    let mut on_plain = command_args(&words);
    on_plain["workspace"] = json!("my-game");
    assert!(
        prepare(&plain_ops, &on_plain)
            .err()
            .unwrap()
            .to_string()
            .contains("only on an exec host")
    );
    let mut mixed = build_args();
    mixed["command"] = json!(["ls"]);
    assert!(prepare(&plain_ops, &mixed).is_err());
    let mut extra = command_args(&words);
    extra["packages"] = json!(["game"]);
    assert!(prepare(&ops, &extra).is_err());
}

#[test]
fn a_task_that_never_reached_the_host_does_not_hold_it() {
    let tree = Tree::new("exec-stale");
    let (store, vm) = (Memory::default(), Vm::new("RUNNING"));
    let ops = host_registered(&tree, &store, &vm);
    let id = run_id(&ops, &command_args(&["make"]), &store, &vm);
    // As if this machine stopped between the status and the manifest.
    store.objects.borrow_mut().remove(&format!("queue/heavy-1/{id}.json"));
    let shown = refresh(
        &ops,
        &id,
        &Remote {
            store: &store,
            files: &store,
            vm: &vm,
        },
    )
    .unwrap();
    assert_eq!(
        (shown["state"].as_str(), &shown["done"]),
        (Some("unsent"), &json!(true))
    );
    assert!(run(&ops, &command_args(&["make", "all"]), &store, &vm).is_ok());
}

#[test]
fn independent_exec_hosts_do_not_share_stored_file_hints() {
    let first = Tree::new("first-sync");
    let second = Tree::new("second-sync");
    for tree in [&first, &second] {
        let (store, vm) = (Memory::default(), Vm::new("RUNNING"));
        let ops = host_registered(tree, &store, &vm);
        let started = run(&ops, &command_args(&["capture"]), &store, &vm).unwrap();
        assert_eq!(started["sync"]["sent_files"], 3);
    }
}

#[test]
fn a_commands_outputs_come_back_under_their_paths() {
    let tree = Tree::new("exec-out");
    let (store, vm) = (Memory::default(), Vm::new("RUNNING"));
    let ops = host_registered(&tree, &store, &vm);
    let id = run_id(&ops, &command_args(&["capture"]), &store, &vm);
    let shot = b"frame".to_vec();
    let digest = format!("{:x}", Sha256::digest(&shot));
    let listing = json!({"protocol": 1, "task_id": id, "truncated": false,
                         "files": [["captures/frame-1.png", digest, shot.len()]]})
    .to_string()
    .into_bytes();
    let listing_sha = format!("{:x}", Sha256::digest(&listing));
    store
        .objects
        .borrow_mut()
        .insert(format!("sync/files/{digest}"), shot.clone());
    store
        .objects
        .borrow_mut()
        .insert(format!("tasks/{id}/artifacts/outputs.json"), listing.clone());
    store.set(
        &format!("tasks/{id}/result.json"),
        &json!({"protocol": 1, "task_id": id, "state": "passed", "exit_code": 0,
                "artifacts": [{"name": "outputs.json", "sha256": listing_sha, "bytes": listing.len()}]}),
    );
    let shown = refresh(
        &ops,
        &id,
        &Remote {
            store: &store,
            files: &store,
            vm: &vm,
        },
    )
    .unwrap();
    assert_eq!(shown["outputs_at"], format!("tasks/{id}/artifacts/outputs.json"));
    // The host is free once the run has ended.
    assert!(ops.ledger.busy_with("heavy-1").unwrap().is_none());
    let out = Tree::new("exec-out-dir");
    let pulled = pull_artifacts(
        &ops,
        &json!({"task_id": id, "dir": out.0.to_str().unwrap()}),
        &Remote {
            store: &store,
            files: &store,
            vm: &vm,
        },
    )
    .unwrap();
    assert_eq!(pulled["outputs"]["pulled"], 1);
    assert_eq!(fs::read(out.0.join("captures").join("frame-1.png")).unwrap(), shot);
    // A run the runner refused for a missing file makes the next sync ask about every file.
    let next = run_id(&ops, &command_args(&["capture", "again"]), &store, &vm);
    store.set(
        &format!("tasks/{next}/result.json"),
        &json!({"protocol": 1, "task_id": next, "state": "refused", "exit_code": null,
                "refusal": format!("{}: assets/big.bin", exec_host::MISSING), "artifacts": []}),
    );
    refresh(
        &ops,
        &next,
        &Remote {
            store: &store,
            files: &store,
            vm: &vm,
        },
    )
    .unwrap();
    store
        .objects
        .borrow_mut()
        .retain(|name, _| !name.starts_with("sync/files/"));
    let healed = run(&ops, &command_args(&["capture", "third"]), &store, &vm).unwrap();
    assert_eq!(healed["sync"]["sent_files"], 3);
    // An old runner's refusal of the shared folder says what to do.
    let id = healed["task_id"].as_str().unwrap().to_string();
    store.set(
        &format!("tasks/{id}/result.json"),
        &json!({"protocol": 1, "task_id": id, "state": "refused", "exit_code": null,
                "refusal": "unknown manifest field 'files_at'", "artifacts": []}),
    );
    let shown = refresh(
        &ops,
        &id,
        &Remote {
            store: &store,
            files: &store,
            vm: &vm,
        },
    )
    .unwrap();
    let fix = shown["fix"].as_str().unwrap();
    assert!(
        fix.contains("runner set heavy-1 --yes") && fix.contains("older"),
        "{fix}"
    );
}

#[test]
fn only_a_created_idle_exec_host_is_deleted_with_its_record() {
    let tree = Tree::new("exec-delete");
    let (store, vm) = (Memory::default(), Vm::new("RUNNING"));
    let ops = host_registered(&tree, &store, &vm);
    call(&ops, "remove_workspace", &json!({"name": "my-game", "confirm": true})).unwrap();
    call(
        &ops,
        "add_workspace",
        &json!({"name": "my-game", "root": tree.0.to_str().unwrap(), "worker": "heavy-1", "patterns": ["**"]}),
    )
    .unwrap();
    let id = run_id(&ops, &command_args(&["make"]), &store, &vm);
    call(&ops, "remove_workspace", &json!({"name": "my-game", "confirm": true})).unwrap();
    let args = json!({"name": "heavy-1", "delete_vm": true, "confirm": true});
    let busy = remove_worker(&ops, &args, &with(&store, &vm)).unwrap_err().to_string();
    assert!(busy.contains(&id), "{busy}");
    ops.ledger.update_task(&id, "passed", Some(0), None, None).unwrap();
    let removed = remove_worker(&ops, &args, &with(&store, &vm)).unwrap();
    assert_eq!(removed["vm_deleted"], true);
    assert!(vm.asked.borrow().contains(&"delete"));
    assert!(ops.ledger.worker("heavy-1").unwrap().is_none());
}

#[test]
fn a_host_is_created_or_started_only_when_the_quota_has_room() {
    let ops = ops();
    let (store, vm) = (Memory::default(), Vm::new("TERMINATED"));
    // Two 16-vCPU workers recorded in the same project and region.
    for name in ["build-1", "build-2"] {
        let mut args = worker_args();
        args["name"] = json!(name);
        args["instance"] = json!(name);
        args["project"] = json!("my-project");
        args["zone"] = json!("us-central1-b");
        args["machine_type"] = json!("c2d-highcpu-16");
        call(&ops, "add_worker", &args).unwrap();
    }
    *vm.quota.borrow_mut() = full();
    let mut args = host_args();
    args["create"] = json!(true);
    // The plan says why, and names what to stop.
    let plan = add_worker(&ops, &args, &with(&store, &vm)).unwrap();
    assert_eq!(plan["fits"], false);
    let problem = plan["quota_problem"].as_str().unwrap();
    for part in [
        "CPUS_ALL_REGIONS",
        "needs 8 vCPUs",
        "0 of 32",
        "worker stop",
        "build-1 (c2d-highcpu-16, 16 vCPUs)",
        "build-2",
    ] {
        assert!(problem.contains(part), "{part}: {problem}");
    }
    // Confirmed, it is refused before anything is uploaded, recorded or created.
    args["confirm"] = json!(true);
    let refused = add_worker(&ops, &args, &with(&store, &vm)).unwrap_err();
    assert!(format!("{refused:#}").contains("CPUS_ALL_REGIONS"));
    assert!(vm.created.borrow().is_none() && store.names().is_empty());
    assert!(ops.ledger.worker("heavy-1").unwrap().is_none());
    // Too little SSD quota for the disks: the plan says so too.
    let mut no_disk = roomy();
    no_disk["regional"]["SSD_TOTAL_GB"] = json!({"limit": 500.0, "usage": 480.0, "remaining": 20.0});
    *vm.quota.borrow_mut() = no_disk;
    args["confirm"] = json!(false);
    let plan = add_worker(&ops, &args, &with(&store, &vm)).unwrap();
    assert!(plan["quota_problem"].as_str().unwrap().contains("SSD_TOTAL_GB"));
    assert!(plan["quota_problem"].as_str().unwrap().contains("disk_gb"));
    // With room it is made; once the quota fills, a stopped host is not started.
    *vm.quota.borrow_mut() = roomy();
    args["confirm"] = json!(true);
    add_worker(&ops, &args, &with(&store, &vm)).unwrap();
    *vm.quota.borrow_mut() = full();
    let worker = ops.ledger.worker("heavy-1").unwrap().unwrap();
    let remote = Remote {
        store: &store,
        files: &store,
        vm: &vm,
    };
    let refused = switch_worker(&ops, "start_worker", &worker, &remote).unwrap_err();
    assert!(format!("{refused:#}").contains("CPUS_ALL_REGIONS"));
    assert!(!vm.asked.borrow().contains(&"start"));
    // ... and a run that would start it is not queued.
    let tree = Tree::new("exec-quota");
    tree.file("Cargo.toml", "[workspace]\n");
    call(
        &ops,
        "add_workspace",
        &json!({"name": "my-game", "root": tree.0.to_str().unwrap(), "worker": "heavy-1", "patterns": ["**"]}),
    )
    .unwrap();
    let refused = run(&ops, &command_args(&["make"]), &store, &vm).unwrap_err();
    assert!(format!("{refused:#}").contains("the run was not queued"), "{refused:#}");
    assert!(store.names().iter().all(|n| !n.starts_with("queue/")));
    // Stopping a host needs no room.
    assert!(switch_worker(&ops, "stop_worker", &worker, &remote).is_ok());
}

#[test]
fn a_run_states_its_platform_and_the_outputs_record_where_they_were_made() {
    let tree = Tree::new("exec-platform");
    let (store, vm) = (Memory::default(), Vm::new("RUNNING"));
    let ops = host_registered(&tree, &store, &vm);
    let mut args = command_args(&["blender", "-b"]);
    args["platform"] = json!("linux-x86_64");
    let id = run_id(&ops, &args, &store, &vm);
    let manifest = store.json(&format!("queue/heavy-1/{id}.json"));
    assert_eq!(manifest["params"]["platform"], "linux-x86_64");
    for bad in ["Linux", "x86_64", "linux x86", "linux-x86_64;rm"] {
        let mut wrong = command_args(&["blender"]);
        wrong["platform"] = json!(bad);
        assert!(prepare(&ops, &wrong).is_err(), "{bad}");
    }
    let mut elsewhere = build_args();
    elsewhere["platform"] = json!("linux-x86_64");
    assert!(task_params("rust-build", &elsewhere).is_err());
    store.set(
        &format!("tasks/{id}/result.json"),
        &json!({"protocol": 1, "task_id": id, "state": "passed", "exit_code": 0,
                "toolchain": {"rustc": null, "cargo": null, "blender": "4.5.18", "platform": "linux-x86_64"},
                "artifacts": []}),
    );
    let shown = refresh(
        &ops,
        &id,
        &Remote {
            store: &store,
            files: &store,
            vm: &vm,
        },
    )
    .unwrap();
    assert_eq!(shown["platform"], "linux-x86_64");
}

#[test]
fn a_run_names_its_blender_and_the_version_is_recorded() {
    let tree = Tree::new("exec-blender");
    let (store, vm) = (Memory::default(), Vm::new("RUNNING"));
    let ops = host_registered(&tree, &store, &vm);
    // Without a version the params are what they always were.
    let plain = run_id(&ops, &command_args(&["blender", "-b"]), &store, &vm);
    let manifest = store.json(&format!("queue/heavy-1/{plain}.json"));
    assert!(manifest["params"].get("blender").is_none(), "{manifest}");
    ops.ledger.update_task(&plain, "passed", Some(0), None, None).unwrap();
    // A version the runner knows goes into the manifest as given.
    let mut args = command_args(&["blender", "-b", "--python", "build.py"]);
    args["blender"] = json!("5.3.0");
    let id = run_id(&ops, &args, &store, &vm);
    let manifest = store.json(&format!("queue/heavy-1/{id}.json"));
    assert_eq!(manifest["params"]["blender"], "5.3.0");
    ops.ledger.update_task(&id, "running", None, None, None).unwrap();
    store.set(
        &format!("tasks/{id}/result.json"),
        &json!({"protocol": 1, "task_id": id, "state": "passed", "exit_code": 0,
                "toolchain": {"rustc": null, "cargo": null, "blender": "5.3.0", "platform": "linux-x86_64"},
                "artifacts": []}),
    );
    let shown = refresh(
        &ops,
        &id,
        &Remote {
            store: &store,
            files: &store,
            vm: &vm,
        },
    )
    .unwrap();
    assert_eq!(
        (&shown["platform"], &shown["blender"]),
        (&json!("linux-x86_64"), &json!("5.3.0"))
    );
}

#[test]
fn an_unknown_blender_is_refused_before_anything_is_queued() {
    let tree = Tree::new("exec-blender-unknown");
    let (store, vm) = (Memory::default(), Vm::new("TERMINATED"));
    let ops = host_registered(&tree, &store, &vm);
    let before = store.names();
    for bad in [json!("9.9.9"), json!("5.3"), json!(""), json!(5), json!(["5.3.0"])] {
        let mut args = command_args(&["blender", "-b"]);
        args["blender"] = bad.clone();
        let refused = format!("{:#}", run(&ops, &args, &store, &vm).unwrap_err());
        assert!(refused.contains("4.5.18, 5.3.0"), "{bad}: {refused}");
    }
    // Nothing was sent, queued or started, and no task was recorded.
    assert_eq!(store.names(), before);
    assert!(!vm.asked.borrow().contains(&"start"));
    assert!(ops.ledger.tasks(None, None, 10).unwrap().is_empty());
    // Only run-command takes a version.
    let mut build = build_args();
    build["blender"] = json!("5.3.0");
    assert!(task_params("rust-build", &build).is_err());
    let mut render = json!({"recipe": "render-glb"});
    render["blender"] = json!("5.3.0");
    assert!(task_params("render-glb", &render).is_err());
}

#[test]
fn set_runner_plans_then_pins_the_new_runner_and_restarts_nothing() {
    let tree = Tree::new("exec-update");
    let (store, vm) = (Memory::default(), Vm::new("RUNNING"));
    let ops = host_registered(&tree, &store, &vm);
    // A live host created by an older build: its pin and its bucket hold another runner.
    vm.metadata
        .borrow_mut()
        .insert("mp-runner-sha256".into(), "0".repeat(64));
    store
        .objects
        .borrow_mut()
        .insert("runner/runner.py".into(), b"old runner".to_vec());
    // A task is running on it.
    let id = run_id(&ops, &command_args(&["make"]), &store, &vm);
    ops.ledger.update_task(&id, "running", None, None, None).unwrap();
    vm.asked.borrow_mut().clear();
    let worker = ops.ledger.worker("heavy-1").unwrap().unwrap();
    let remote = Remote {
        store: &store,
        files: &store,
        vm: &vm,
    };
    let events = ops.ledger.events(None, 100).unwrap().len();
    // Without confirm: the plan, and nothing sent, set or recorded.
    let plan = set_runner(&ops, &worker, &remote, false).unwrap();
    assert_eq!(plan["dry_run"], true);
    assert_eq!(plan["runner_sha256_now"], "0".repeat(64));
    assert_eq!(plan["runner_sha256_new"], exec_host::runner_sha256());
    assert_eq!(plan["task_open"], id);
    assert_eq!(plan["blender_versions_new"], json!(["4.5.18", "5.3.0"]));
    assert!(plan["switch"].as_str().unwrap().contains("a running task included"));
    assert_eq!(store.objects.borrow()["runner/runner.py"], b"old runner");
    assert_eq!(vm.metadata.borrow()["mp-runner-sha256"], "0".repeat(64));
    assert!(vm.asked.borrow().is_empty());
    assert_eq!(ops.ledger.events(None, 100).unwrap().len(), events);
    // Confirmed: the runner and its scripts are uploaded, then the pin and the
    // startup script set. The VM is not stopped, started or reset, so the
    // task it is running goes on; the host switches at its next boot.
    let done = set_runner(&ops, &worker, &remote, true).unwrap();
    assert_eq!(done["updated"], true);
    for (name, text) in exec_host::RUNNER_FILES {
        assert_eq!(store.objects.borrow()[&format!("runner/{name}")], text.as_bytes());
    }
    assert_eq!(vm.metadata.borrow()["mp-runner-sha256"], exec_host::runner_sha256());
    assert_eq!(vm.metadata.borrow()["startup-script"], exec_host::STARTUP_SCRIPT);
    assert_eq!(*vm.asked.borrow(), ["set_metadata"]);
    assert_eq!(ops.ledger.task(&id).unwrap().unwrap()["state"], "running");
    assert_eq!(
        kinds(&ops)[kinds(&ops).len() - 2..],
        ["set_runner:requested", "set_runner:ok"]
    );
    // A second call finds nothing to do.
    let again = set_runner(&ops, &worker, &remote, true).unwrap();
    assert_eq!(again["up_to_date"], true);
    assert_eq!(*vm.asked.borrow(), ["set_metadata"]);
}

#[test]
fn set_runner_touches_only_an_exec_host_modelpnt_created() {
    let tree = Tree::new("exec-update-other");
    let ops = registered(&tree);
    let (store, vm) = (Memory::default(), Vm::new("RUNNING"));
    let worker = ops.ledger.worker("build-1").unwrap().unwrap();
    let refused = set_runner(
        &ops,
        &worker,
        &Remote {
            store: &store,
            files: &store,
            vm: &vm,
        },
        true,
    )
    .unwrap_err();
    assert!(refused.to_string().contains("README"), "{refused}");
    assert!(vm.asked.borrow().is_empty() && store.names().is_empty());
}

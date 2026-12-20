//! A RunPod session against the batch tests' stand-ins: RunPod's API on
//! loopback, a fake Pod that answers the session's programs, and a bucket
//! in memory. Nothing reaches RunPod, Google or a real ssh.

use std::{collections::BTreeMap, rc::Rc};

use super::*;
use crate::batches::sessions::{
    Buckets, find_job, find_session, plan, pull_job, records, run_job, session_file, session_files, show, show_job,
    spec, start, stop, sweep, wait_job,
};
use crate::storage::{Store, memory::Memory};

/// The LTX-2.5 recipe: five staged files and two inputs a job brings.
const LTX: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/recipes/ltx25-i2v/recipe.ini");

/// A Pod with a session's supervisor on it, as far as the programs sent
/// to it can tell.
struct Pod {
    balance: f64,
    started: Cell<bool>,
    status: RefCell<Value>,
    job_status: RefCell<Value>,
    /// Every program, with the token that rode ahead of it.
    calls: RefCell<Vec<(String, String)>>,
}

impl Pod {
    fn new() -> Pod {
        Pod {
            balance: 25.0,
            started: Cell::new(false),
            status: RefCell::new(json!({"state": "preparing", "queued": [], "life_remaining_s": 3000,
                "prepare": {"step": "weights", "restore": {"bytes": 5, "of_bytes": 10, "mb_per_s": 400.0}}})),
            job_status: RefCell::new(json!({"state": "queued", "storage": {"state": "off"}})),
            calls: RefCell::new(Vec::new()),
        }
    }

    fn sent(&self, word: &str) -> Vec<(String, String)> {
        let calls = self.calls.borrow();
        calls.iter().filter(|(_, p)| p.contains(word)).cloned().collect()
    }
}

impl Outside for Pod {
    fn balance_usd(&self) -> Result<f64> {
        Ok(self.balance)
    }

    fn public_key(&self) -> Result<String> {
        Ok(PUBLIC_KEY.into())
    }

    fn send(
        &self,
        _: &Instance,
        path: &std::path::Path,
        remote: &str,
        size: u64,
        sha: &str,
        _: Duration,
    ) -> Result<()> {
        let bytes = std::fs::read(path)?;
        assert_eq!(size, bytes.len() as u64);
        assert_eq!(sha, format!("{:x}", Sha256::digest(bytes)));
        self.calls.borrow_mut().push((String::new(), remote.to_owned()));
        Ok(())
    }
    fn python(&self, _: &Instance, token: &str, program: &str) -> Result<String> {
        self.calls.borrow_mut().push((token.to_string(), program.to_string()));
        if program.contains("'--status'") && self.status.borrow()["conflict"] == true {
            return Err(provider::ProviderError {
                status: 409,
                code: "Conflict".into(),
                capacity: false,
            }
            .into());
        }
        Ok(if program.contains("--query-gpu=name,driver_version") {
            self.status.borrow()["host"].to_string()
        } else if program.contains("b64encode(block)") {
            json!({"data":"YWJj","size":3,"digest":format!("{:x}",Sha256::digest(b"abc"))}).to_string()
        } else if program.contains("launcher.py', ") && program.contains("'--status'") {
            self.job_status.borrow().to_string()
        } else if program.contains("'--upload'") {
            json!({"state": "ok"}).to_string()
        } else if program.contains("'--status'") {
            match self.started.get() {
                true => self.status.borrow().to_string(),
                false => json!({"state": "missing"}).to_string(),
            }
        } else if program.contains("'--job'") {
            json!({"queued": true, "queue_position": 1}).to_string()
        } else if program.contains("'--token'") {
            json!({"delivered": true}).to_string()
        } else {
            self.started.set(true);
            json!({"supervisor_pid": 5, "ready": true}).to_string()
        })
    }
}

/// One memory per prefix, as Cloud Storage keeps them apart.
#[derive(Default)]
struct Memories(RefCell<BTreeMap<String, Rc<Memory>>>);

impl Memories {
    fn of(&self, prefix: &str) -> Rc<Memory> {
        self.0.borrow_mut().entry(prefix.to_string()).or_default().clone()
    }
}

struct Shared(Rc<Memory>);

impl Store for Shared {
    fn put(&self, name: &str, body: &[u8], create_only: bool) -> Result<bool> {
        self.0.put(name, body, create_only)
    }
    fn get(&self, name: &str, tail: Option<u64>) -> Result<Option<Vec<u8>>> {
        self.0.get(name, tail)
    }
    fn exists(&self, name: &str) -> Result<bool> {
        self.0.exists(name)
    }
    fn list(&self, folder: &str) -> Result<Vec<String>> {
        self.0.list(folder)
    }
    fn delete(&self, name: &str) -> Result<()> {
        self.0.delete(name)
    }
    fn download(&self, name: &str, most: u64, to: &mut dyn std::io::Write) -> Result<bool> {
        self.0.download(name, most, to)
    }
}

impl Buckets for Memories {
    fn at(&self, bucket: &str, prefix: &str) -> Result<Box<dyn Store>> {
        assert_eq!(bucket, "art-bucket");
        Ok(Box::new(Shared(self.of(prefix))))
    }
}

fn session_args(extra: Value) -> Value {
    let mut args = json!({"recipe": PLAIN, "bucket": "art-bucket", "prefix": "art/s", "max_life_s": 3600,
                          "purpose": "two test clips"});
    args.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    args
}

/// A started session, its Pod and its bucket.
fn started(world: &World) -> (Pod, Memories, String) {
    let pod = Pod::new();
    let buckets = Memories::default();
    let spec = spec(&session_args(json!({}))).unwrap();
    let answer = start(&world.ops, &world.runpod, &pod, &spec, Duration::ZERO).unwrap();
    assert_eq!(answer["state"], "running", "{answer}");
    (pod, buckets, answer["session_id"].as_str().unwrap().to_string())
}

/// Two small files on this machine for a job of the plain recipe.
fn job_files() -> (tempfile_dir::Dir, Value) {
    let dir = tempfile_dir::Dir::new();
    std::fs::write(dir.path().join("source.png"), b"picture").unwrap();
    std::fs::write(dir.path().join("weights.tar"), b"tar").unwrap();
    let inputs = json!({"source.png": dir.path().join("source.png"), "weights.tar": dir.path().join("weights.tar")});
    (dir, inputs)
}

/// A scratch folder under the sandbox, removed afterwards.
mod tempfile_dir {
    pub(super) struct Dir(std::path::PathBuf);

    impl Dir {
        pub(super) fn new() -> Dir {
            let path = crate::folders::sandbox()
                .unwrap()
                .join(format!("session-test-{}", crate::colab_jobs::request_id()));
            std::fs::create_dir_all(&path).unwrap();
            Dir(path)
        }

        pub(super) fn path(&self) -> &std::path::Path {
            &self.0
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

#[test]
fn a_plan_splits_the_recipes_inputs_and_prices_the_whole_lifetime() {
    let world = world();
    let pod = Pod::new();
    let ltx = spec(&session_args(
        json!({"recipe": LTX, "weights_prefix": "exp/w", "max_life_s": 5400}),
    ))
    .unwrap();
    let planned = plan(&world.ops, &world.runpod, &pod, &ltx).unwrap();
    assert_eq!(planned["gpu"]["gpu"], "NVIDIA A40");
    // The ceiling is the price for every second the session may exist.
    assert_eq!(planned["max_cost_usd"], json!(0.6));
    assert_eq!(planned["weights"].as_array().unwrap().len(), 5);
    assert_eq!(planned["job_inputs"], json!(["source.png", "prompt.txt"]));
    assert_eq!(planned["weights_prefix"], "exp/w");
    // Nothing has run yet, so nothing is claimed for a job's time.
    assert!(planned["per_job"]["measured_s"].is_null());
    assert!(planned["token"].as_str().unwrap().contains("standard input"));
    assert!(world.created().is_empty());
    for bad in [
        json!({"idle_s": 10}),
        json!({"max_life_s": 60}),
        json!({"first_job_grace_s": -1}),
        json!({"purpose": "two\nlines"}),
        json!({"prefix": "../up"}),
    ] {
        assert!(spec(&session_args(bad.clone())).is_err(), "{bad}");
    }
}

#[test]
fn a_session_starts_one_pod_that_ends_itself_and_hands_the_token_only_on_standard_input() {
    let world = world();
    let (pod, _buckets, session_id) = started(&world);
    let created = world.created();
    assert_eq!(created.len(), 1);
    let body = created[0].to_string();
    assert!(created[0]["name"].as_str().unwrap().starts_with("modelpnt-session-"));
    // The Pod's own command waits for the supervisor's release file.
    assert!(body.contains(&format!("/root/modelpnt/{session_id}/release")));
    assert!(!body.contains(TOKEN));
    // The token rode ahead of the start program and is in no program.
    let starts = pod.sent("Popen");
    assert_eq!(starts.len(), 1);
    assert_eq!(starts[0].0, TOKEN);
    assert!(pod.calls.borrow().iter().all(|(_, program)| !program.contains(TOKEN)));
    assert!(!world.events().contains(TOKEN));
    let session = find_session(&world.ops, &session_id).unwrap();
    assert_eq!(session.state(), "running");
    assert_eq!(session.detail["record_prefix"], format!("art/s/sessions/{session_id}"));
    assert_eq!(session.detail["purpose"], "two test clips");
    assert_eq!(session.detail["owner"], "cli:script");
    // Starting twice for the same answer starts once.
    pod.started.set(true);
    let spec = crate::batches::sessions::spec(&session_args(json!({}))).unwrap();
    let again = start(&world.ops, &world.runpod, &pod, &spec, Duration::ZERO).unwrap();
    assert_ne!(again["session_id"], json!(session_id));
}

#[test]
fn a_job_sends_its_inputs_to_its_own_folder_and_is_queued_with_a_fresh_token() {
    let world = world();
    let (pod, buckets, session_id) = started(&world);
    let (_dir, inputs) = job_files();
    let job = |extra: Value| {
        let mut args = json!({"session_id": session_id, "inputs": inputs});
        args.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        run_job(&world.ops, &world.runpod, &pod, &buckets, &args)
    };
    // Refused before anything is sent: a missing input, one the recipe
    // does not take, a param it does not have, a value on two lines.
    let missing = json!({"inputs": {"source.png": inputs["source.png"]}});
    assert!(job(missing).unwrap_err().to_string().contains("weights.tar"));
    let extra = json!({"inputs": {"source.png": inputs["source.png"], "weights.tar": inputs["weights.tar"],
                                  "other.png": inputs["source.png"]}});
    assert!(job(extra).unwrap_err().to_string().contains("other.png"));
    assert!(
        job(json!({"params": {"steps": "9"}}))
            .unwrap_err()
            .to_string()
            .contains("low_vram")
    );
    assert!(job(json!({"params": {"low_vram": "a\nb"}})).is_err());
    assert!(pod.sent("'--job'").is_empty());
    let queued = job(json!({"params": {"low_vram": "true"}})).unwrap();
    assert_eq!(queued["state"], "queued");
    let job_id = queued["job_id"].as_str().unwrap();
    let prefix = format!("art/s/sessions/{session_id}/jobs/{job_id}");
    assert_eq!(queued["prefix"], prefix);
    let held = buckets.of(&prefix);
    assert_eq!(held.objects.borrow()["inputs/source.png"], b"picture");
    assert_eq!(held.objects.borrow()["inputs/weights.tar"], b"tar");
    let sent = pod.sent("'--job'");
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].0, TOKEN);
    // The job's file says where it runs and what it may change: the
    // session's work folder, this job's params, and no release file.
    let packed = sent[0]
        .1
        .split("b64decode('")
        .nth(1)
        .unwrap()
        .split('\'')
        .next()
        .unwrap();
    let file: Value = serde_json::from_slice(&STANDARD_TEST.decode(packed).unwrap()).unwrap();
    assert_eq!(file["recipe"]["params"]["low_vram"], "true");
    assert_eq!(file["work_dir"], format!("/root/modelpnt/{session_id}/work"));
    assert_eq!(file["prefix"], prefix);
    assert!(file["release_file"].is_null());
    // Its allowance counts from its turn; only the session's end is fixed now.
    let session = find_session(&world.ops, &session_id).unwrap();
    assert_eq!(file["stop_at_unix"], session.detail["work_stop_at_unix"]);
    let record = find_job(&world.ops, job_id).unwrap();
    assert_eq!(record.state(), "queued");
    // What an input holds stays the caller's: only names are recorded.
    assert!(!world.events().contains("picture"));
}

use base64::{Engine, engine::general_purpose::STANDARD as STANDARD_TEST};

#[test]
fn a_finished_job_is_recorded_with_its_time_and_pulled_and_a_plan_then_quotes_it() {
    let world = world();
    let (pod, buckets, session_id) = started(&world);
    let (_dir, inputs) = job_files();
    let args = json!({"session_id": session_id, "inputs": inputs});
    let job_id = run_job(&world.ops, &world.runpod, &pod, &buckets, &args).unwrap()["job_id"]
        .as_str()
        .unwrap()
        .to_string();
    *pod.job_status.borrow_mut() = json!({"state": "running", "stage": "generate", "storage": {"state": "ok"}});
    let seen = show_job(&world.ops, &world.runpod, &pod, &buckets, &json!({"job_id": job_id})).unwrap();
    assert_eq!(
        (seen["state"].as_str(), seen["stage"].as_str()),
        (Some("running"), Some("generate"))
    );
    *pod.job_status.borrow_mut() = json!({"state": "finished", "stage": "generate", "elapsed_s": 64,
        "exit_code": 0, "storage": {"state": "ok"}, "outputs": [{"name": "video.mp4", "bytes": 3}]});
    let waited = wait_job(&world.ops, &world.runpod, &pod, &buckets, &json!({"job_id": job_id})).unwrap();
    assert_eq!(waited["state"], "finished");
    assert_eq!(find_job(&world.ops, &job_id).unwrap().detail["elapsed_s"], 64);
    // The outputs come from the bucket, into a folder of the job's own.
    let prefix = format!("art/s/sessions/{session_id}/jobs/{job_id}");
    buckets
        .of(&prefix)
        .objects
        .borrow_mut()
        .insert("out/video.mp4".into(), b"mp4".to_vec());
    let dir = tempfile_dir::Dir::new();
    let pulled = pull_job(&world.ops, &buckets, &json!({"job_id": job_id, "dir": dir.path()})).unwrap();
    assert_eq!(pulled["files"], json!([{"name": "video.mp4", "bytes": 3}]));
    assert_eq!(
        std::fs::read(dir.path().join(&job_id).join("video.mp4")).unwrap(),
        b"mp4"
    );
    // The next plan of the recipe quotes the job it measured.
    let spec = spec(&session_args(json!({}))).unwrap();
    let planned = plan(&world.ops, &world.runpod, &pod, &spec).unwrap();
    assert_eq!(planned["per_job"]["measured_s"], 64.0);
}

#[test]
fn a_read_brings_a_fresh_token_records_the_preparation_and_ends_a_released_session() {
    let world = world();
    let (pod, buckets, session_id) = started(&world);
    let read = || {
        show(
            &world.ops,
            &world.runpod,
            &pod,
            &buckets,
            &json!({"session_id": session_id}),
        )
        .unwrap()
    };
    let seen = read();
    assert_eq!(
        (seen["state"].as_str(), seen["activity"].as_str()),
        (Some("running"), Some("preparing"))
    );
    assert_eq!(seen["prepare"]["restore"]["mb_per_s"], 400.0);
    let tokens = pod.sent("'--token'");
    assert_eq!(tokens.len(), 1);
    assert_eq!(tokens[0].0, TOKEN);
    pod.status.borrow_mut()["prepare"] = json!({"step": "ready", "ready_after_s": 300.0});
    pod.status.borrow_mut()["state"] = json!("idle");
    read();
    assert!(
        find_session(&world.ops, &session_id).unwrap().detail["ready_after_s"]
            .as_f64()
            .unwrap()
            >= 300.0
    );
    // The supervisor ended the session and put its record in the bucket:
    // the Pod is removed and the session is ended as it was meant to.
    let record = format!("art/s/sessions/{session_id}");
    buckets.of(&record).objects.borrow_mut().insert(
        "out/status.json".into(),
        json!({"run_id": session_id, "state": "released", "reason": "idle",
               "prepare": {"step": "ready", "ready_after_s": 300.0}})
        .to_string()
        .into_bytes(),
    );
    pod.status.borrow_mut()["state"] = json!("released");
    let ended = read();
    assert_eq!(ended["state"], "ended");
    assert!(world.pods().is_empty());
    assert_eq!(ended["reason"], "idle");
}

#[test]
fn a_gone_pod_leaves_its_jobs_ended_as_the_bucket_says_and_the_rest_interrupted() {
    let world = world();
    let (pod, buckets, session_id) = started(&world);
    let (_dir, inputs) = job_files();
    let args = json!({"session_id": session_id, "inputs": inputs});
    let first = run_job(&world.ops, &world.runpod, &pod, &buckets, &args).unwrap()["job_id"].clone();
    let second = run_job(&world.ops, &world.runpod, &pod, &buckets, &args).unwrap()["job_id"].clone();
    let prefix = format!("art/s/sessions/{session_id}/jobs/{}", first.as_str().unwrap());
    buckets.of(&prefix).objects.borrow_mut().insert(
        "out/status.json".into(),
        json!({"run_id": first, "state": "finished", "started_unix": 100.0, "ended_unix": 170.0})
            .to_string()
            .into_bytes(),
    );
    world.account.lock().unwrap().pods.clear();
    let record = format!("art/s/sessions/{session_id}");
    buckets
        .of(&record)
        .objects
        .borrow_mut()
        .insert("out/prepare.log".into(), b"pip: no matching distribution".to_vec());
    let seen = show(
        &world.ops,
        &world.runpod,
        &pod,
        &buckets,
        &json!({"session_id": session_id}),
    )
    .unwrap();
    // No record of its own in the bucket: the Pod went without one. What
    // its preparation printed is there to say why.
    assert_eq!(seen["state"], "interrupted");
    assert_eq!(seen["prepare_log"], "pip: no matching distribution");
    let first = find_job(&world.ops, first.as_str().unwrap()).unwrap();
    assert_eq!((first.state(), &first.detail["elapsed_s"]), ("finished", &json!(70.0)));
    assert_eq!(
        find_job(&world.ops, second.as_str().unwrap()).unwrap().state(),
        "interrupted"
    );
    // A job on an ended session is refused.
    assert!(run_job(&world.ops, &world.runpod, &pod, &buckets, &args).is_err());
}

#[test]
fn a_stop_and_an_overdue_session_both_leave_no_pod() {
    let world = world();
    let (pod, buckets, session_id) = started(&world);
    let stopped = stop(&world.ops, &world.runpod, &buckets, &json!({"session_id": session_id})).unwrap();
    assert_eq!(stopped["state"], "stopped");
    assert!(world.pods().is_empty());
    let spec = spec(&session_args(json!({}))).unwrap();
    let other = start(&world.ops, &world.runpod, &pod, &spec, Duration::ZERO).unwrap();
    let mut late = find_session(&world.ops, other["session_id"].as_str().unwrap()).unwrap();
    late.detail["stop_at_unix"] = json!(now() - 5.0);
    world
        .ops
        .ledger
        .record(
            "cli:script",
            None,
            "start_podsession",
            &late.outcome,
            late.detail.clone(),
        )
        .unwrap();
    let swept = sweep(&world.ops, &world.runpod, &buckets).unwrap();
    assert_eq!(swept.len(), 1);
    assert!(world.pods().is_empty());
    let states: Vec<String> = records(&world.ops, "start_podsession")
        .unwrap()
        .iter()
        .map(|s| s.state().to_string())
        .collect();
    assert_eq!(states, ["stopped", "deadline"]);
}

#[test]
fn an_interruption_keeps_only_the_observed_phase_and_provider_outcome() {
    let world = world();
    let pod = Pod::new();
    let buckets = Memories::default();
    let spec = spec(&session_args(json!({"ssh_files":true}))).unwrap();
    let session = start(&world.ops, &world.runpod, &pod, &spec, Duration::ZERO).unwrap();
    let args = json!({"session_id":session["session_id"]});
    let read = || show(&world.ops, &world.runpod, &pod, &buckets, &args).unwrap();
    pod.status.borrow_mut()["prepare"] = json!({"step":"prepare","phase":"untrusted text"});
    assert_eq!(read()["last_prepare_phase"], "prepare");
    pod.status.borrow_mut()["prepare"] = json!({"step":"prepare","phase":"packages"});
    let during = read();
    assert_eq!(during["last_prepare_phase"], "packages");
    assert!(during["last_prepare_seen"].is_string());
    world.account.lock().unwrap().pods.clear();
    let ended = read();
    assert_eq!(ended["state"], "interrupted");
    assert_eq!(ended["provider_end"], "not_found");
    assert!(ended["provider_end_seen"].is_string());
    assert_eq!(ended["last_prepare_phase"], "packages");
    assert_eq!(ended["last_prepare_seen"], during["last_prepare_seen"]);
    assert!(ended["ready_after_s"].is_null());
    assert!(!ended.to_string().contains("untrusted text"));
    assert_eq!(read()["provider_end_seen"], ended["provider_end_seen"]);
}

#[test]
fn ssh_files_keep_tokens_local_through_session_job_and_collection() {
    let world = world();
    let pod = Pod::new();
    let buckets = Memories::default();
    let spec = spec(&session_args(json!({"ssh_files":true}))).unwrap();
    let quote = plan(&world.ops, &world.runpod, &pod, &spec).unwrap();
    assert_eq!(quote["ssh_files"], true);
    assert!(quote["token"].as_str().unwrap().contains("No storage credentials"));
    let start = start(&world.ops, &world.runpod, &pod, &spec, Duration::ZERO).unwrap();
    let sid = &start["session_id"];
    let session = show(&world.ops, &world.runpod, &pod, &buckets, &json!({"session_id":sid})).unwrap();
    assert_eq!(session["ssh_files"], true);
    let (_dir, inputs) = job_files();
    let req = json!({"session_id":sid,"inputs":inputs});
    let job = run_job(&world.ops, &world.runpod, &pod, &buckets, &req).unwrap();
    assert_eq!(pod.sent(".inputs/").len(), 2);
    *pod.job_status.borrow_mut() = json!({"state":"finished","exit_code":0,"storage":{"state":"local"}});
    let result = wait_job(
        &world.ops,
        &world.runpod,
        &pod,
        &buckets,
        &json!({"job_id":job["job_id"]}),
    )
    .unwrap();
    assert_eq!(result["storage"]["transfer"], "ssh");
    let dir = tempfile_dir::Dir::new();
    pull_job(&world.ops, &buckets, &json!({"job_id":job["job_id"],"dir":dir.path()})).unwrap();
    assert_eq!(
        std::fs::read(dir.path().join(job["job_id"].as_str().unwrap()).join("candidate.glb")).unwrap(),
        b"abc"
    );
    assert!(pod.calls.borrow().iter().all(|(token, program)| token.is_empty()
        && !program.contains(TOKEN)
        && !program.contains("'--token'")
        && !program.contains("'--upload'")));
}

#[test]
fn ssh_weights_are_checked_before_upload() {
    let bucket = Memory::default();
    let body = colab_jobs::request_id();
    let file = crate::recipe::Fetch {
        input: "weights/model.bin".into(),
        repo: "sample/weights".into(),
        revision: "a".repeat(40),
        path: "model.bin".into(),
        sha256: Some(format!("{:x}", Sha256::digest(body.as_bytes()))),
        blob: None,
    };
    bucket.put("inputs/weights/model.bin", b"wrong", false).unwrap();
    assert!(crate::batches::sessions::cache_weight(&bucket, &file).is_err());
    bucket.put("inputs/weights/model.bin", body.as_bytes(), false).unwrap();
    crate::batches::sessions::cache_weight(&bucket, &file).unwrap();
}

#[test]
fn a_session_conflict_is_not_proof_of_shutdown_or_readiness() {
    let world = world();
    let (pod, buckets, id) = started(&world);
    pod.status.borrow_mut()["conflict"] = json!(true);
    let result = show(&world.ops, &world.runpod, &pod, &buckets, &json!({"session_id":id})).unwrap();
    assert_eq!(result["state"], "unknown");
    assert_eq!(result["last_recorded_state"], "running");
    assert_eq!(result["provider_status"], 409);
    assert_eq!(world.pods().len(), 1);
}

#[test]
fn ssh_prepare_failure_retains_a_safe_stage_and_exit_code() {
    let world = world();
    let pod = Pod::new();
    let buckets = Memories::default();
    let spec = spec(&session_args(json!({"ssh_files":true}))).unwrap();
    let result = start(&world.ops, &world.runpod, &pod, &spec, Duration::ZERO).unwrap();
    *pod.status.borrow_mut() =
        json!({"state":"released","prepare":{"step":"failed","exit_code":2,"failed_stage":"install","reason":TOKEN}});
    let id = &result["session_id"];
    let seen = show(&world.ops, &world.runpod, &pod, &buckets, &json!({"session_id":id})).unwrap();
    assert_eq!(seen["state"], "failed");
    assert_eq!(
        find_session(&world.ops, id.as_str().unwrap()).unwrap().text("reason"),
        "session preparation failed at install (exit 2)"
    );
    assert!(!world.events().contains(TOKEN));
    assert!(world.pods().is_empty());
}

#[test]
fn resident_trellis_requires_ssh_and_fixed_export_settings() {
    use crate::batches::sessions::{check_resident, session_file};
    let recipe = concat!(env!("CARGO_MANIFEST_DIR"), "/recipes/trellis2-512/recipe.ini");
    let mut args = session_args(json!({"recipe":recipe}));
    assert!(spec(&args).err().unwrap().to_string().contains("ssh-files"));
    args["ssh_files"] = json!(true);
    let spec = spec(&args).unwrap();
    let file = session_file(&json!({"session_id":"ps-sample","work_stop_at_unix":12345}), &spec);
    assert_eq!(file["resident"], true);
    assert_eq!(file["bucket"], "");
    assert_eq!(file["slots"], 1);
    assert_eq!(file["stop_at_unix"], 12345);
    let mut params = file["recipe"]["params"].clone();
    params["seed"] = json!("43");
    check_resident(&params).unwrap();
    for (target, texture) in [("1350", "512"), ("6500", "1024")] {
        let mut animal = params.clone();
        animal["decimation_target"] = json!(target);
        animal["texture_size"] = json!(texture);
        check_resident(&animal).unwrap();
    }
    for (key, value) in [
        ("decimation_target", "6500"),
        ("texture_size", "1024"),
        ("seed", "-1"),
        ("background", "other"),
        ("session_pipeline", "off"),
        ("texture_size", "2048"),
        ("decimation_target", "50000"),
    ] {
        let mut bad = params.clone();
        bad[key] = json!(value);
        assert!(check_resident(&bad).is_err());
    }
}

#[test]
fn resident_weight_transfer_reserves_work_time_and_never_renews_the_deadline() {
    use crate::batches::sessions::weight_timeout;
    assert_eq!(weight_timeout(3600, 2700.9).unwrap().as_secs(), 2100);
    assert_eq!(weight_timeout(3600, 610.9).unwrap().as_secs(), 10);
    assert!(weight_timeout(3600, 600.9).is_err());
    assert!(weight_timeout(3600, -1.).is_err());
    assert_eq!(weight_timeout(1200, 650.).unwrap().as_secs(), 350);
}

#[test]
fn direct_weights_require_resident_ssh_and_recheck_the_hourly_price() {
    assert!(spec(&session_args(json!({"ssh_files":true,"direct_weights":true}))).is_err());
    let recipe = concat!(env!("CARGO_MANIFEST_DIR"), "/recipes/trellis2-512/recipe.ini");
    let args = session_args(json!({"recipe":recipe,"ssh_files":true,"direct_weights":true}));
    assert!(spec(&args).is_ok());
    let world = world();
    let pod = Pod::new();
    let wrong = spec(&session_args(json!({"expect_hourly":"0.00001","ssh_files":true}))).unwrap();
    let error = start(&world.ops, &world.runpod, &pod, &wrong, Duration::ZERO).unwrap_err();
    assert!(error.to_string().contains("price changed"));
    assert!(world.created().is_empty());
}

#[test]
fn hf_probe_requires_direct_and_uses_the_standard_image() {
    let recipe = concat!(env!("CARGO_MANIFEST_DIR"), "/recipes/trellis2-512/recipe.ini");
    let mut args = session_args(json!({"recipe":recipe,"ssh_files":true,"hf_probe":true}));
    assert!(spec(&args).is_err());
    args["direct_weights"] = json!(true);
    let probe = spec(&args).unwrap();
    assert_eq!(probe.job.image(), crate::batches::IMAGE);
    assert_eq!(probe.boot_limit(), 2100.);
}

#[test]
fn private_worker_is_staged_only_with_explicit_resident_opt_in() {
    let recipe = concat!(env!("CARGO_MANIFEST_DIR"), "/recipes/trellis2-512/recipe.ini");
    assert!(spec(&session_args(json!({"worker_https":true,"ssh_files":true}))).is_err());
    let mut args = session_args(json!({"recipe":recipe,"ssh_files":true}));
    let detail = json!({"session_id":"ps-test","record_prefix":"art/ps-test","work_stop_at_unix":5000});
    let normal = spec(&args).unwrap();
    assert!(!session_files(&detail, &normal).iter().any(|(n, _)| n == "worker.py"));
    args["worker_https"] = json!(true);
    let pilot = spec(&args).unwrap();
    let files = session_files(&detail, &pilot);
    assert_eq!(session_file(&detail, &pilot)["worker_https"], true);
    for name in ["worker.py", "transport.py"] {
        assert_eq!(files.iter().filter(|(n, _)| n == name).count(), 1);
    }
    assert_eq!(normal.job.digest(), pilot.job.digest());
    assert_eq!(normal.job.image(), pilot.job.image());
    args["worker_base_image"] = json!(true);
    let stock = spec(&args).unwrap();
    assert_eq!(stock.job.image(), crate::batches::IMAGE);
    assert_eq!(session_file(&detail, &stock)["work_dir"], "/root/modelpnt/ps-test/work");
    args["worker_https"] = json!(false);
    assert!(spec(&args).is_err());
    args["worker_https"] = json!(true);
    args["hf_probe"] = json!(true);
    args["direct_weights"] = json!(true);
    assert!(spec(&args).is_err());
}

#[test]
fn series_checks_every_cutout_before_admission() {
    use crate::batches::sessions::series_sources;
    let (dir, _) = job_files();
    let path = dir.path().join("pilot.png");
    std::fs::write(&path, b"\x89PNG\r\n\x1a\n").unwrap();
    let mut args = json!({"inputs":{"source.png":path},"worker_https":true});
    let extra = vec![json!(path); 15];
    assert_eq!(series_sources(&args, &extra).unwrap().len(), 16);
    assert!(series_sources(&args, &vec![json!(path); 16]).is_err());
    assert!(series_sources(&args, &[json!(path), Value::Null]).is_err());
    args["worker_https"] = json!(false);
    assert!(series_sources(&args, &extra).is_err());
    args["worker_https"] = json!(true);
    std::fs::write(&path, b"broken").unwrap();
    assert!(series_sources(&args, &extra).is_err());
}

#[test]
fn native_pack_checks_before_rental_and_sends_over_ssh_once() {
    let dir = tempfile_dir::Dir::new();
    let recipe = dir.path().join("recipe.ini");
    let pack = dir.path().join("native-pack.zip");
    let sha = format!("{:x}", Sha256::digest(b"verified wheel pack"));
    let base = include_str!("../../../recipes/trellis2-512/recipe.ini")
        .split("\n[fetch]")
        .next()
        .unwrap()
        .lines()
        .filter(|s| {
            !s.starts_with("runpod_image = ")
                && !s.starts_with("support = ")
                && !s.starts_with("inputs = ")
                && !s.starts_with("gated = ")
        })
        .collect::<Vec<_>>()
        .join("\n")
        .replace(
            "[batch]",
            &format!("[batch]\nsupport = trellis_pack.py\ninputs = source.png\ngated =\nrunpod_gpus = {RTX4090}"),
        );
    for name in ["run.py", "trellis_pack.py"] {
        std::fs::write(dir.path().join(name), b"# fixture").unwrap();
    }
    std::fs::write(&recipe, format!("{base}\nnative_pack = {sha}\n[params]\nsession_pipeline = resident\nbackground = alpha-only\nstop_after = none\nseed = 42\ndecimation_target = 700\ntexture_size = 512\n")).unwrap();
    let world = world_as("cli:script", &[(STORAGE_TOKEN, "")]);
    let pod = Pod::new();
    let mut args =
        session_args(json!({"recipe": recipe,"ssh_files":true,"worker_https":true,"worker_base_image":true}));
    let pilot = spec(&args).unwrap();
    assert!(plan(&world.ops, &world.runpod, &pod, &pilot).is_err());
    std::fs::write(&pack, b"wrong").unwrap();
    assert!(start(&world.ops, &world.runpod, &pod, &pilot, Duration::ZERO).is_err());
    assert!(pod.calls.borrow().is_empty());
    std::fs::write(&pack, b"verified wheel pack").unwrap();
    let preview = plan(&world.ops, &world.runpod, &pod, &pilot).unwrap();
    assert_eq!(preview["native_pack"]["sha256"], sha);
    assert_eq!(preview["native_pack"]["source"], "ssh");
    let mut direct = args.clone();
    direct["direct_weights"] = json!(true);
    let plan_direct = plan(&world.ops, &world.runpod, &pod, &spec(&direct).unwrap()).unwrap();
    assert_eq!(plan_direct["native_pack"]["source"], "gcs_then_ssh");
    assert_eq!(plan_direct["native_pack"]["staged_input"], format!("native/{sha}.zip"));
    let mut checked = std::fs::read_to_string(&recipe).unwrap();
    checked.push_str("native_python = 3.10.18\nnative_driver = 555.30\nnative_glibc = 2.39\n");
    std::fs::write(&recipe, &checked).unwrap();
    let pilot = spec(&args).unwrap();
    let mismatch = world_as("cli:script", &[(STORAGE_TOKEN, "")]);
    let host = json!({"gpu":RTX4090,"arch":"x86_64","driver":"555.30","libc":["glibc","2.39"]});
    let wrong = Pod::new();
    wrong.status.borrow_mut()["host"] = host.clone();
    wrong.status.borrow_mut()["host"]["driver"] = json!("other private information");
    let err = start(&mismatch.ops, &mismatch.runpod, &wrong, &pilot, Duration::ZERO).unwrap_err();
    assert!(format!("{err:#}").contains("host mismatch at driver"));
    assert!(!format!("{err:#}").contains("private information"));
    assert!(wrong.sent("/weights/").is_empty());
    assert!(mismatch.account.lock().unwrap().pods.is_empty());
    let qualified = checked.replace(
        "support = trellis_pack.py",
        "support = trellis_pack.py, native_driver.py",
    ) + "native_driver_policy = cuda124\n";
    std::fs::write(dir.path().join("native_driver.py"), b"# fixture").unwrap();
    std::fs::write(&recipe, &qualified).unwrap();
    let cuda = spec(&args).unwrap();
    for gpu in ["NVIDIA L40S", "NVIDIA L40", "NVIDIA RTX 6000 Ada Generation"] {
        let profile = qualified.replace(RTX4090, gpu) + &format!("native_gpu = {gpu}\n");
        std::fs::write(&recipe, &profile).unwrap();
        assert!(spec(&args).is_ok());
    }
    std::fs::write(&recipe, qualified.clone() + "native_gpu = NVIDIA A40\n").unwrap();
    assert!(spec(&args).is_err());
    std::fs::write(&recipe, &qualified).unwrap();
    let trial = world_as("cli:script", &[(STORAGE_TOKEN, "")]);
    let other = Pod::new();
    other.status.borrow_mut()["host"] = host.clone();
    other.status.borrow_mut()["host"]["driver"] = json!("580.10");
    other.status.borrow_mut()["host"]["driver_api"] = json!(12030);
    other.status.borrow_mut()["host"]["qualified"] = json!(false);
    assert!(start(&trial.ops, &trial.runpod, &other, &cuda, Duration::ZERO).is_err());
    assert!(other.sent("/weights/").is_empty());
    assert!(trial.account.lock().unwrap().pods.is_empty());
    let capable = world_as("cli:script", &[(STORAGE_TOKEN, "")]);
    other.status.borrow_mut()["host"]["driver_api"] = json!(13000);
    other.status.borrow_mut()["host"]["qualified"] = json!(true);
    assert_eq!(
        start(&capable.ops, &capable.runpod, &other, &cuda, Duration::ZERO).unwrap()["state"],
        "running"
    );
    assert_eq!(other.sent("/weights/native-pack.zip").len(), 1);
    std::fs::write(&recipe, &checked).unwrap();
    pod.status.borrow_mut()["host"] = host;
    let result = start(&world.ops, &world.runpod, &pod, &pilot, Duration::ZERO).unwrap();
    assert_eq!(result["state"], "running");
    assert_eq!(pod.sent("/weights/native-pack.zip").len(), 1);
    assert!(pod.calls.borrow().iter().all(|(token, _)| token.is_empty()));
    args["gpu"] = json!("NVIDIA A40");
    assert!(plan(&world.ops, &world.runpod, &pod, &spec(&args).unwrap()).is_err());
    args["ssh_files"] = json!(false);
    assert!(spec(&args).is_err());
}

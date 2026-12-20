//! RunPod sessions: one Pod that prepares one batch recipe once and then
//! runs the jobs queued on it, until nothing has been queued for its idle
//! window or its lifetime is up.
//!
//! A batch run pays for its whole preparation every time: a fresh Pod, the
//! recipe's install, and every staged input fetched from the bucket, which
//! for a video model is tens of GB. A session pays for it once. Its Pod
//! fetches the recipe's staged files (`[fetch]`) from the weights prefix
//! into one folder, runs the recipe's own preparation (`run.py --prepare`:
//! the card, the install, the weights check, and whatever the recipe keeps
//! loaded, such as a model server), and then takes jobs. A job is the
//! recipe's other inputs, an image and a prompt for instance, sent to its
//! own prefix in the bucket; its outputs go back there.
//!
//! The Pod is the batch Pod: the same image, the same PID 1 that waits for
//! a release file or its delete-by time, the same `stopAt`, and the same
//! sweep by every later call. What differs is who writes the release file:
//! the session's supervisor (`pod_session.py`, beside the Colab session's
//! queue `colab_session.py`), when its idle window or lifetime ends or its
//! preparation fails. It first puts the session's status in the bucket,
//! so a read after the Pod is gone knows how it ended.
//!
//! The storage token never reaches the Pod's environment, command or the
//! provider's API. It rides on standard input of the SSH command that
//! starts the session, and again with every job queued and every
//! `show_podsession`, into the supervisor's memory (a named pipe, 0600, as
//! for a Colab session). A token lasts about an hour; a queue that outlives
//! it waits, for at most its idle window, for the next call to bring one.

use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Value, json};

use super::{
    BOOT_LIMIT_S, BOOT_NOTE, Duration, Job, LAUNCHER, Live, MAX_RUN_S, MIN_RUN_S, Outside, START_LIMIT_S, anywhere,
    cents_up, check_balance, choose, ending, job as batch_job, location, max_cost_usd, named, offer, offers, pause,
    placement, pod_command, required_token, run_dir, sites, upload_grace_s,
};
use crate::{
    colab_jobs::{self, REPORTED},
    interrupt,
    ledger::{WorkingPod, now, rfc3339},
    ops::Ops,
    provider::{
        self, Instance, Provider,
        runpod::{BatchPod, Runpod},
    },
    storage,
    storage::Store,
};

/// The shortest and longest a session may be given: a batch run's.
pub const MIN_LIFE_S: i64 = MIN_RUN_S;
pub const MAX_LIFE_S: i64 = MAX_RUN_S;
/// How long a session waits with nothing queued before it ends itself.
pub const IDLE_S: i64 = 600;
pub const MIN_IDLE_S: i64 = 60;
pub const MAX_IDLE_S: i64 = 3600;
/// How long, once prepared, a session waits for its first job: the
/// caller may still be sending its inputs.
pub const GRACE_S: i64 = 300;
pub const MAX_GRACE_S: i64 = 1800;
/// A job's own hard limit, inside the session's lifetime.
pub const JOB_RUN_S: i64 = 1800;
pub const MIN_JOB_RUN_S: i64 = 60;
/// How long `wait_podjob` waits by default, and at most.
pub const WAIT_S: i64 = 600;
pub const MAX_WAIT_S: i64 = 3600;
/// A job's input is a file on this machine: an image, a prompt, a clip.
const MOST_INPUT: u64 = 64 << 20;
/// How much of the end of a preparation's log a read returns.
const LOG_TAIL: u64 = 3000;
/// The most one output file `pull_podjob` writes.
const MOST_OUTPUT: u64 = 8 << 30;
/// The files the Pod is given beside the recipe's scripts: the launcher
/// that runs each job, the Colab session's queue, and this session's
/// supervisor, which prepares before the queue and ends the Pod after it.
const SUPERVISOR: &str = "pod_session.py";
const FILES: [(&str, &str); 3] = [
    ("launcher.py", LAUNCHER),
    ("modelpnt_session.py", include_str!("../colab_session.py")),
    (SUPERVISOR, include_str!("../pod_session.py")),
];
/// Said in a plan: how the token is handled for as long as a session lives.
const TOKEN_NOTE: &str = "the storage token goes to the Pod only on the standard input of an SSH command from this \
     machine: at start, with every run_podjob and with every show_podsession, into the supervisor's memory; never \
     in the Pod's environment, its command or RunPod's API. A token lasts about an hour, so a queue longer than \
     that needs a show_podsession (or another run_podjob) within the hour; a job that finds its token refused waits \
     up to idle_s for one, then fails";
/// Why a session that was never started has no Pod any more.
const NEVER_STARTED: &str = "the Pod ended before the session was started on it: nothing called show_podsession in \
     time, so the Pod ended itself at its start-by time, or RunPod took it back";

/// Where the bucket is, for this module: tests stand in a memory for it.
pub(crate) trait Buckets {
    fn at(&self, bucket: &str, prefix: &str) -> Result<Box<dyn Store>>;
}

struct LiveBuckets<'a>(&'a Ops);

impl Buckets for LiveBuckets<'_> {
    fn at(&self, bucket: &str, prefix: &str) -> Result<Box<dyn Store>> {
        Ok(Box::new(storage::Bucket::new(&self.0.settings, bucket, prefix)?))
    }
}

/// A session as asked for, before anything is asked of RunPod.
pub(crate) struct Spec {
    ssh_files: bool,
    direct_weights: bool,
    hf_probe: bool,
    worker_https: bool,
    worker_base_image: bool,
    /// The recipe, the GPU choice and the weights prefix, as a batch run of
    /// the same recipe would have them, with the lifetime as its limit.
    pub(super) job: Job,
    /// The session's own folder: its record, and each job's under jobs/.
    prefix: String,
    idle_s: i64,
    grace_s: i64,
    purpose: String,
}

fn resident(recipe: &crate::recipe::BatchRecipe) -> bool {
    recipe.name == "trellis2-512"
        && recipe
            .params
            .get("session_pipeline")
            .is_some_and(|value| value == "resident")
}

pub(super) fn check_resident(params: &Value) -> Result<()> {
    ensure!(
        params["session_pipeline"] == "resident"
            && params["background"] == "alpha-only"
            && params["stop_after"] == "none"
            && matches!(
                (params["decimation_target"].as_str(), params["texture_size"].as_str()),
                (Some("700" | "1350"), Some("512")) | (Some("6500"), Some("1024"))
            ),
        "resident TRELLIS requires alpha-only, stop_after=none and target/texture 700/512, 1350/512 or 6500/1024"
    );
    ensure!(
        params["seed"]
            .as_str()
            .and_then(|s| s.parse::<u32>().ok())
            .is_some_and(|n| n <= i32::MAX as u32),
        "TRELLIS seed must be 0 to 2147483647"
    );
    Ok(())
}

// One shared transfer window. Never reset it for the next file, retry
// or extend the Pod's stop. Reserve part of the session for useful work.
fn transfer_reserve(life: i64) -> i64 {
    (life / 4).min(600)
}

pub(super) fn weight_timeout(life: i64, remaining: f64) -> Result<Duration> {
    let available = (remaining - transfer_reserve(life) as f64).floor();
    ensure!(
        available >= 1.,
        "too little session time left for weights and inference"
    );
    Ok(Duration::from_secs(available as u64))
}

impl Spec {
    fn work_dir(&self, dir: &str) -> String {
        if self.job.prebuilt() {
            format!("{}/{}", super::PREBUILT_ROOT, self.job.recipe.name)
        } else {
            format!("{dir}/work")
        }
    }

    pub(super) fn boot_limit(&self) -> f64 {
        if self.hf_probe {
            (self.max_life_s() - 300).min(2100) as f64
        } else {
            BOOT_LIMIT_S
        }
    }

    fn max_life_s(&self) -> i64 {
        self.job.max_run_s
    }

    /// The recipe's staged files: fetched once by the session.
    fn weights(&self) -> Vec<String> {
        self.job.recipe.fetch.iter().map(|fetch| fetch.input.clone()).collect()
    }

    /// The recipe's other inputs: what each job brings.
    fn job_inputs(&self) -> Vec<String> {
        let weights = self.weights();
        let inputs = self.job.recipe.inputs.iter();
        inputs.filter(|name| !weights.contains(name)).cloned().collect()
    }
}

pub(crate) fn spec(args: &Value) -> Result<Spec> {
    let text = |name: &str| args[name].as_str().filter(|s| !s.is_empty());
    let prefix = text("prefix").context("a session needs prefix, its own folder in the bucket")?;
    ensure!(
        storage::prefix_name(prefix),
        "prefix is a path of plain names, such as art/session-01"
    );
    let weights_prefix = text("weights_prefix").unwrap_or(prefix);
    let max_life_s = args["max_life_s"]
        .as_i64()
        .context("a session needs max_life_s, its hard limit")?;
    ensure!(
        (MIN_LIFE_S..=MAX_LIFE_S).contains(&max_life_s),
        "max_life_s is {MIN_LIFE_S} to {MAX_LIFE_S}"
    );
    let mut job = batch_job(&json!({
        "recipe": args["recipe"], "bucket": args["bucket"], "prefix": weights_prefix,
        "expect_hourly":args["expect_hourly"], "max_run_s": max_life_s, "gpu": args["gpu"], "secure": args["secure"], "countries": args["countries"],
    }))?;
    ensure!(
        job.scripts
            .iter()
            .all(|(name, _)| !FILES.iter().any(|(own, _)| own == name)),
        "a recipe's scripts may not be named as the session's own files"
    );
    let idle_s = args["idle_s"].as_i64().unwrap_or(IDLE_S);
    ensure!(
        (MIN_IDLE_S..=MAX_IDLE_S).contains(&idle_s),
        "idle_s is {MIN_IDLE_S} to {MAX_IDLE_S}"
    );
    let grace_s = args["first_job_grace_s"].as_i64().unwrap_or(GRACE_S);
    ensure!(
        (0..=MAX_GRACE_S).contains(&grace_s),
        "first_job_grace_s is 0 to {MAX_GRACE_S}"
    );
    let purpose = text("purpose").unwrap_or_default();
    ensure!(
        purpose.chars().count() <= 200 && !purpose.chars().any(char::is_control),
        "purpose is one line of at most 200 characters"
    );
    let ssh_files = args["ssh_files"] == true;
    if resident(&job.recipe) {
        ensure!(ssh_files, "resident TRELLIS requires --ssh-files");
        check_resident(&json!(job.recipe.params))?;
    }
    if ssh_files {
        ensure!(
            !job.recipe.private() && job.recipe.shared_from.is_none(),
            "SSH files require a non-quarantined recipe without shared inputs"
        );
        for name in job.recipe.outputs.iter().chain(
            job.recipe
                .inputs
                .iter()
                .filter(|n| !job.recipe.fetch.iter().any(|f| &f.input == *n)),
        ) {
            super::local::flat(name)?;
        }
    }
    let direct_weights = args["direct_weights"] == true;
    ensure!(
        !direct_weights || (ssh_files && resident(&job.recipe)),
        "direct weights require a resident TRELLIS SSH session"
    );
    let hf_probe = args["hf_probe"] == true;
    let worker_https = args["worker_https"] == true;
    let pack = job.recipe.pins.get("native_pack");
    if let Some(pin) = pack {
        native_host(&job)?;
        ensure!(
            resident(&job.recipe)
                && ssh_files
                && !hf_probe
                && !job.prebuilt()
                && pin.len() == 64
                && pin.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                && job.scripts.iter().any(|(name, _)| name == "trellis_pack.py"),
            "native packs require a stock resident TRELLIS SSH session, pack helper and SHA-256 pin"
        );
    }
    ensure!(
        !worker_https || (resident(&job.recipe) && ssh_files && (job.prebuilt() || pack.is_some()) && !hf_probe),
        "private HTTPS needs prebuilt or native pack resident TRELLIS with --ssh-files and no HF probe"
    );
    let worker_base_image = args["worker_base_image"] == true;
    ensure!(
        !worker_base_image || worker_https,
        "worker base image requires a private worker session"
    );
    if worker_base_image {
        job.recipe.runpod_image = None;
    }
    if hf_probe {
        ensure!(direct_weights, "HF probe requires direct weights and SSH files");
        super::direct::probe_file(&job)?;
        job.recipe.runpod_image = None;
    }
    Ok(Spec {
        worker_base_image,
        worker_https,
        hf_probe,
        direct_weights,
        ssh_files,
        job,
        prefix: prefix.to_string(),
        idle_s,
        grace_s,
        purpose: purpose.to_string(),
    })
}

/// One record kind of the ledger, read back as its latest state: a session
/// (`start_podsession`) or a job (`run_podjob`).
pub(super) struct Record {
    kind: &'static str,
    pub(super) detail: Value,
    pub(super) outcome: String,
    time: f64,
}

impl Record {
    pub(super) fn text(&self, key: &str) -> &str {
        self.detail[key].as_str().unwrap_or_default()
    }

    pub(super) fn state(&self) -> &str {
        match (self.kind, self.outcome.as_str()) {
            ("start_podsession", "started") => "running",
            ("start_podsession", "ok") => "ended",
            (_, "ok") => "finished",
            (_, other) => other,
        }
    }

    /// No end was recorded yet.
    pub(super) fn open(&self) -> bool {
        ["requested", "booting", "started", "queued", "running"].contains(&self.outcome.as_str())
    }

    fn pod_gone(&self) -> bool {
        self.detail["pod"] == "gone"
    }

    fn overdue(&self) -> bool {
        !self.pod_gone() && now() > self.detail["stop_at_unix"].as_f64().unwrap_or(0.0)
    }

    /// Record a change: a new outcome, new facts, or both.
    fn note(&mut self, ops: &Ops, outcome: Option<&str>, facts: Value) -> Result<()> {
        if let Some(facts) = facts.as_object() {
            for (key, value) in facts {
                self.detail[key] = value.clone();
            }
        }
        if let Some(outcome) = outcome {
            self.outcome = outcome.to_string();
        }
        ops.ledger
            .record(&ops.actor, None, self.kind, &self.outcome, self.detail.clone())?;
        Ok(())
    }

    fn session_summary(&self) -> Value {
        let mut shown = json!({"state": self.state(), "requested": rfc3339(self.time), "overdue": self.overdue()});
        for key in [
            "worker_https",
            "worker_base_image",
            "hf_probe",
            "direct_weights",
            "weight_transfers",
            "provider_end",
            "provider_end_seen",
            "last_prepare_phase",
            "last_prepare_seen",
            "ssh_files",
            "session_id",
            "pod_id",
            "pod_name",
            "pod",
            "stop_at",
            "gpu",
            "cloud",
            "usd_per_hour",
            "max_cost_usd",
            "recipe",
            "output_use",
            "bucket",
            "prefix",
            "record_prefix",
            "weights_prefix",
            "max_life_s",
            "idle_s",
            "purpose",
            "owner",
            "location",
            "image",
            "reason",
            "ready_after_s",
            "restore",
            "ended",
            "start_by",
        ] {
            if !self.detail[key].is_null() {
                shown[key] = self.detail[key].clone();
            }
        }
        shown
    }

    fn job_summary(&self) -> Value {
        let mut shown = json!({"state": self.state(), "queued": rfc3339(self.time)});
        for key in [
            "ssh_files",
            "worker_https",
            "controller_id",
            "series_id",
            "connection_seq",
            "admission_ms",
            "collection_ms",
            "artifacts",
            "result_dir",
            "job_id",
            "session_id",
            "recipe",
            "bucket",
            "prefix",
            "output_folder",
            "inputs",
            "params",
            "max_run_s",
            "queue_position",
            "elapsed_s",
            "stage",
            "exit_code",
            "reason",
            "output_use",
        ] {
            if !self.detail[key].is_null() {
                shown[key] = self.detail[key].clone();
            }
        }
        shown
    }
}

pub(super) fn records(ops: &Ops, kind: &'static str) -> Result<Vec<Record>> {
    let (events, id_key) = match kind {
        "start_podsession" => (ops.ledger.pod_session_events()?, "session_id"),
        _ => (ops.ledger.pod_job_events()?, "job_id"),
    };
    let mut found: Vec<Record> = Vec::new();
    for (time, outcome, detail) in events {
        match found.iter_mut().find(|r| r.detail[id_key] == detail[id_key]) {
            Some(record) => {
                record.outcome = outcome;
                record.detail = detail;
            }
            None => found.push(Record {
                kind,
                detail,
                outcome,
                time,
            }),
        }
    }
    Ok(found)
}

pub(super) fn find_session(ops: &Ops, session_id: &str) -> Result<Record> {
    records(ops, "start_podsession")?
        .into_iter()
        .find(|r| r.text("session_id") == session_id)
        .with_context(|| format!("there is no RunPod session `{session_id}` in this ledger: see podsession list"))
}

pub(super) fn find_job(ops: &Ops, job_id: &str) -> Result<Record> {
    records(ops, "run_podjob")?
        .into_iter()
        .find(|r| r.text("job_id") == job_id)
        .with_context(|| format!("there is no session job `{job_id}` in this ledger: see podsession show"))
}

fn jobs_of(ops: &Ops, session_id: &str) -> Result<Vec<Record>> {
    Ok(records(ops, "run_podjob")?
        .into_iter()
        .filter(|r| r.text("session_id") == session_id)
        .collect())
}

/// What the ledger has measured for a recipe on sessions: the median time
/// from request to prepared, and the median job. None until one has run.
fn measured(ops: &Ops, recipe: &str) -> Result<(Option<f64>, Option<f64>)> {
    fn median(mut values: Vec<f64>) -> Option<f64> {
        values.sort_by(f64::total_cmp);
        values.get(values.len() / 2).copied()
    }
    let sessions = records(ops, "start_podsession")?;
    let ready = sessions
        .iter()
        .filter(|s| s.text("recipe") == recipe)
        .filter_map(|s| s.detail["ready_after_s"].as_f64());
    let jobs = records(ops, "run_podjob")?;
    let done = jobs
        .iter()
        .filter(|j| j.text("recipe") == recipe && j.outcome == "ok")
        .filter_map(|j| j.detail["elapsed_s"].as_f64());
    Ok((median(ready.collect()), median(done.collect())))
}

/// The Pods a session may have: the one recorded, or, when the create's
/// answer was lost, whatever is listed under its own unique name.
fn pods_of(runpod: &Runpod, session: &Record) -> Result<Vec<String>> {
    if let Some(id) = session.detail["pod_id"].as_str() {
        return Ok(vec![id.to_string()]);
    }
    let name = session.text("pod_name");
    Ok(runpod
        .instances()?
        .into_iter()
        .filter(|pod| !name.is_empty() && pod.name == name)
        .map(|pod| pod.id)
        .collect())
}

/// Terminate a session's Pods. A Pod already ending (409) is passed back
/// as that, for the caller to treat as no failure.
fn remove_pods(ops: &Ops, runpod: &Runpod, session: &Record) -> Result<Vec<String>> {
    let ids = pods_of(runpod, session)?;
    for id in &ids {
        if let Err(error) = provider::terminate(runpod, id) {
            if ending(&error) {
                return Err(error);
            }
            ops.ledger.teardown_failed(id, "terminate failed")?;
            return Err(error.context(format!(
                "Pod {id} of session {} could not be terminated and may still bill: \
                 `modelpnt instance terminate {id} --yes`",
                session.text("session_id")
            )));
        }
        ops.ledger.forget_working_pod(id)?;
    }
    Ok(ids)
}

/// A status.json the Pod put in the bucket: the session's under its
/// prefix, or a job's under its own. Only one written for this id counts:
/// an earlier user of the same prefix leaves its own behind.
fn stored(buckets: &dyn Buckets, record: &Record, id_key: &str, folder: &str) -> Option<Value> {
    // A session's own record is in its own folder under the prefix.
    let prefix = record.detail["record_prefix"].as_str().unwrap_or(record.text("prefix"));
    let store = buckets.at(record.text("bucket"), prefix).ok()?;
    let bytes = store.get(&format!("{folder}/status.json"), None).ok()??;
    let status: Value = serde_json::from_slice(&bytes).ok()?;
    (status["run_id"] == record.detail[id_key]).then_some(status)
}

/// The end of the preparation's log a session left in the bucket.
fn stored_log(buckets: &dyn Buckets, session: &Record) -> Option<String> {
    let store = buckets.at(session.text("bucket"), session.text("record_prefix")).ok()?;
    let bytes = store.get("out/prepare.log", Some(LOG_TAIL)).ok()??;
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

/// The ledger outcome for how a session ended, as its supervisor said:
/// its idle window or lifetime is the end it is meant to have.
fn session_outcome(status: &Value) -> &'static str {
    match status["reason"].as_str() {
        Some("idle" | "lifetime") => "ok",
        _ => "failed",
    }
}

/// Close a session whose Pod is gone, and every job of it still open: with
/// what the Pod left in the bucket, else as `fallback`.
fn close(ops: &Ops, buckets: &dyn Buckets, session: &mut Record, fallback: &'static str) -> Result<()> {
    let end = (session.open() && session.detail["ssh_files"] != true)
        .then(|| stored(buckets, session, "session_id", "out"))
        .flatten();
    let outcome = end.as_ref().map_or(fallback, session_outcome);
    let mut facts = json!({"pod": "gone"});
    if let Some(end) = &end {
        facts["reason"] = end["reason"].clone();
        facts["ended"] = json!({"reason": end["reason"], "prepare": end["prepare"]["step"],
                                "ready_after_s": end["prepare"]["ready_after_s"]});
        if let Some(ready) = end["prepare"]["ready_after_s"].as_f64() {
            facts["ready_after_s"] = json!(ready);
        }
    }
    let outcome = session.open().then_some(outcome);
    session.note(ops, outcome, facts)?;
    for mut job in jobs_of(ops, session.text("session_id"))?
        .into_iter()
        .filter(Record::open)
    {
        settle_from_bucket(ops, buckets, &mut job, true)?;
    }
    Ok(())
}

/// Bring a job's record up to what its launcher left in the bucket. With
/// `gone`, its session has ended, so a job with nothing stored never ran
/// to an end.
fn settle_from_bucket(ops: &Ops, buckets: &dyn Buckets, job: &mut Record, gone: bool) -> Result<Option<Value>> {
    let folder = job.text("output_folder").to_string();
    let status = (job.detail["ssh_files"] != true)
        .then(|| stored(buckets, job, "job_id", &folder))
        .flatten();
    match status
        .as_ref()
        .and_then(|s| colab_jobs::ended_as(s["state"].as_str().unwrap_or_default()))
    {
        Some(outcome) => {
            let outcome = outcome.to_string();
            job.note(ops, Some(&outcome), job_facts(status.as_ref().unwrap()))?;
        }
        None if gone => job.note(
            ops,
            Some("interrupted"),
            json!({"reason": "the session ended before this job did, and the job stored no end"}),
        )?,
        None => {}
    }
    Ok(status)
}

/// What a job's record keeps of its launcher's status.
fn job_facts(status: &Value) -> Value {
    let elapsed = match (status["started_unix"].as_f64(), status["ended_unix"].as_f64()) {
        (Some(start), Some(end)) => json!((end - start).round()),
        _ => status["elapsed_s"].clone(),
    };
    json!({"elapsed_s": elapsed, "stage": status["stage"], "exit_code": status["exit_code"],
           "reason": status["reason"]})
}

/// End every session past its delete-by time whose Pod may still exist.
pub(super) fn sweep(ops: &Ops, runpod: &Runpod, buckets: &dyn Buckets) -> Result<Vec<Value>> {
    let mut ended = Vec::new();
    for mut session in records(ops, "start_podsession")?.into_iter().filter(Record::overdue) {
        let ids = match remove_pods(ops, runpod, &session) {
            Err(error) if ending(&error) => continue,
            removed => removed?,
        };
        close(ops, buckets, &mut session, "deadline")?;
        ended.push(json!({"session_id": session.text("session_id"), "pods_terminated": ids}));
    }
    Ok(ended)
}

/// Every session in the ledger, newest first. Asks RunPod nothing unless
/// one is past its delete-by time, which it then ends.
pub fn sessions(ops: &Ops) -> Result<Vec<Value>> {
    let all = records(ops, "start_podsession")?;
    if all.iter().any(Record::overdue) {
        sweep(ops, &Runpod::new(&ops.settings)?, &LiveBuckets(ops))
            .context("a RunPod session is past its delete-by time and its Pod could not be removed")?;
    }
    Ok(records(ops, "start_podsession")?
        .iter()
        .rev()
        .map(Record::session_summary)
        .collect())
}

// --- the Python sent to the Pod -------------------------------------------

fn pack(files: &[(String, String)]) -> String {
    let map: serde_json::Map<String, Value> = files.iter().map(|(name, text)| (name.clone(), json!(text))).collect();
    STANDARD.encode(Value::Object(map).to_string())
}

/// The Python that asks the supervisor for its status, or says `missing`
/// when the session was never laid out on this Pod.
fn status_program(dir: &str) -> String {
    format!(
        "import json, os, subprocess, sys\n\
         _mp_dir = '{dir}'\n\
         if not os.path.exists(os.path.join(_mp_dir, '{SUPERVISOR}')):\n\
         \x20   print(json.dumps({{'state': 'missing'}}))\n\
         else:\n\
         \x20   print(subprocess.run([sys.executable, os.path.join(_mp_dir, '{SUPERVISOR}'), _mp_dir, '--status'],\n\
         \x20       capture_output=True, text=True, timeout=120).stdout)\n"
    )
}

/// The Python that lays out the session's folder and starts its supervisor
/// detached, the token on its standard input. Sent twice it starts once:
/// a folder with a status is left alone.
fn start_program(dir: &str, files: &[(String, String)]) -> String {
    format!(
        "import base64, json, os, subprocess, sys, time\n\
         _mp_dir = '{dir}'\n\
         _mp_pid = None\n\
         if not os.path.exists(os.path.join(_mp_dir, 'status.json')):\n\
         \x20   for _mp_name, _mp_text in json.loads(base64.b64decode('{packed}')).items():\n\
         \x20       _mp_path = os.path.join(_mp_dir, _mp_name)\n\
         \x20       os.makedirs(os.path.dirname(_mp_path), exist_ok=True)\n\
         \x20       with open(_mp_path, 'w', encoding='utf-8', newline='') as _mp_file:\n\
         \x20           _mp_file.write(_mp_text)\n\
         \x20   _mp_child = subprocess.Popen(\n\
         \x20       [sys.executable, os.path.join(_mp_dir, '{SUPERVISOR}'), _mp_dir], stdin=subprocess.PIPE,\n\
         \x20       stdout=open(os.path.join(_mp_dir, 'supervisor.log'), 'ab'), stderr=subprocess.STDOUT,\n\
         \x20       start_new_session=True)\n\
         \x20   _mp_child.stdin.write((globals().pop('_mp_token', '') + '\\n').encode())\n\
         \x20   _mp_child.stdin.close()\n\
         \x20   _mp_pid = _mp_child.pid\n\
         for _mp_turn in range(100):\n\
         \x20   if os.path.exists(os.path.join(_mp_dir, 'status.json')): break\n\
         \x20   time.sleep(0.1)\n\
         _mp_progress = {{}}\n\
         for _mp_turn in range(50):\n\
         \x20   _mp_path = os.path.join(_mp_dir, 'prepare.json')\n\
         \x20   if os.path.isfile(_mp_path):\n\
         \x20       with open(_mp_path) as f: _mp_progress = json.load(f)\n\
         \x20       if _mp_progress.get('step') in ('ready', 'failed'): break\n\
         \x20   time.sleep(0.1)\n\
         print(json.dumps({{'supervisor_pid': _mp_pid, 'ready': os.path.exists(os.path.join(_mp_dir, 'status.json')), 'prepare': _mp_progress}}))\n",
        packed = pack(files)
    )
}

/// The Python that lays out one job's folder and puts it on the queue,
/// with a fresh token for the supervisor. Sent twice it queues once.
fn job_program(dir: &str, run: &str, job: &Value) -> String {
    let packed = STANDARD.encode(job.to_string());
    format!(
        "import base64, os, subprocess, sys\n\
         _mp_run = '{run}'\n\
         os.makedirs(_mp_run, exist_ok=True)\n\
         if not os.path.exists(os.path.join(_mp_run, 'queued.json')):\n\
         \x20   with open(os.path.join(_mp_run, 'job.json'), 'wb') as _mp_file:\n\
         \x20       _mp_file.write(base64.b64decode('{packed}'))\n\
         print(subprocess.run([sys.executable, '{dir}/{SUPERVISOR}', '{dir}', '--job', _mp_run],\n\
         \x20   input=globals().pop('_mp_token', '') + '\\n', capture_output=True, text=True, timeout=120).stdout)\n"
    )
}

/// The Python that hands the supervisor a fresh token, and nothing else.
fn token_program(dir: &str) -> String {
    format!(
        "import subprocess, sys\n\
         print(subprocess.run([sys.executable, '{dir}/{SUPERVISOR}', '{dir}', '--token'],\n\
         \x20   input=globals().pop('_mp_token', '') + '\\n', capture_output=True, text=True, timeout=60).stdout)\n"
    )
}

/// The Python that asks a job's launcher something: its status, or to
/// upload with a fresh token.
fn launcher_program(dir: &str, run: &str, mode: &str, extra: &str, with_token: bool) -> String {
    let input = if with_token {
        "input=globals().pop('_mp_token', '') + '\\n', "
    } else {
        ""
    };
    format!(
        "import subprocess, sys\n\
         print(subprocess.run([sys.executable, '{dir}/launcher.py', '{run}', '{mode}'{extra}], {input}\
         capture_output=True, text=True, timeout=240).stdout)\n"
    )
}

/// session.json: what the supervisor is told. No secret.
pub(super) fn session_file(detail: &Value, spec: &Spec) -> Value {
    json!({
        "session_id": detail["session_id"], "idle_s": spec.idle_s, "max_life_s": spec.max_life_s(),
        // Work stops ahead of the Pod, so the record reaches the bucket.
        "stop_at_unix": detail["work_stop_at_unix"], "poll_s": if resident(&spec.job.recipe) {1} else {5}, "slots": 1,
        "worker_https":spec.worker_https, "resident":resident(&spec.job.recipe),
        "first_job_grace_s": spec.grace_s, "purpose": spec.purpose,
        "ssh_files":spec.ssh_files, "bucket": if spec.ssh_files {""} else {&spec.job.bucket}, "prefix": detail["record_prefix"], "weights_prefix": spec.job.prefix,
        "prebuilt_image":spec.job.recipe.runpod_image,
        "work_dir": spec.work_dir(&run_dir(detail["session_id"].as_str().unwrap_or_default())),
        "entry": spec.job.scripts[0].0, "weights": spec.weights(), "recipe": spec.job.recipe.summary(),
    })
}

/// Every file the session's folder starts with.
pub(super) fn session_files(detail: &Value, spec: &Spec) -> Vec<(String, String)> {
    let mut files: Vec<(String, String)> = FILES.iter().map(|(n, t)| (n.to_string(), t.to_string())).collect();
    if spec.worker_https {
        files.extend(super::worker::FILES.iter().map(|(n, t)| (n.to_string(), t.to_string())));
    }
    files.push(("session.json".into(), session_file(detail, spec).to_string()));
    files.extend(
        spec.job
            .scripts
            .iter()
            .map(|(name, text)| (format!("scripts/{name}"), text.clone())),
    );
    files
}

// --- plan, start, show, stop -----------------------------------------------

// BATCH-048. Fixed probe, no recipe text or credentials in the command.
// Older archives without a host hint still have the full post-install check.
const NATIVE_HOST: &str = r#"import json, platform, subprocess
device = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version",
                                  "--format=csv,noheader", "-i", "0"], timeout=15).decode()
name, driver = (part.strip() for part in device.split(","))
print(json.dumps(dict(gpu=name, driver=driver, arch=platform.machine(), libc=platform.libc_ver())))
"#;

const QUALIFY_CUDA124: &str = concat!(
    include_str!("../../recipes/trellis2-512/native_driver.py"),
    "\nprint(json.dumps(probe()))\n"
);

fn native_host(job: &Job) -> Result<Option<Value>> {
    let params = &job.recipe.params;
    let qualify = match params.get("native_driver_policy").map(String::as_str) {
        Some("cuda124") => {
            ensure!(
                job.scripts.iter().any(|(name, _)| name == "native_driver.py")
                    && job.recipe.pins.get("cuda").is_some_and(|cuda| cuda == "12.4"),
                "CUDA 12.4 qualification needs its native driver helper and matching pins"
            );
            true
        }
        None | Some("exact") => false,
        _ => bail!("unknown native driver policy"),
    };
    if !qualify
        && !["native_driver", "native_glibc", "native_python"]
            .iter()
            .any(|key| params.contains_key(*key))
    {
        return Ok(None);
    }
    let version = |name: &str, parts: std::ops::RangeInclusive<usize>| -> Result<&str> {
        let value = params.get(name).context("incomplete native host profile")?;
        ensure!(
            parts.contains(&value.split('.').count())
                && value
                    .split('.')
                    .all(|n| (1..=4).contains(&n.len()) && n.bytes().all(|b| b.is_ascii_digit())),
            "invalid native host profile"
        );
        Ok(value.as_str())
    };
    let python = version("native_python", 3..=3)?;
    ensure!(
        python.starts_with("3.10.") && python.len() <= 8,
        "expected a CPython 3.10 patch"
    );
    Ok(Some(json!({
        "qualify":qualify, "driver": version("native_driver", 2..=3)?,
        "libc": ["glibc",version("native_glibc", 2..=2)?],
        "gpu":super::native_target(job)?, "arch":"x86_64"
    })))
}

fn check_native_host(expected: &Value, actual: &Value) -> Result<()> {
    for field in ["gpu", "arch", "libc", "driver"] {
        if field == "driver" && expected["qualify"] == true {
            if actual["qualified"] != true || actual["driver_api"].as_u64().unwrap_or(0) < 12040 {
                return Err(PrepareFailure("native CUDA 12.4 check failed before transfer".into()).into());
            }
            continue;
        }
        if actual[field] != expected[field] {
            return Err(PrepareFailure(format!("native pack host mismatch at {field} before transfer")).into());
        }
    }
    Ok(())
}

/// A separately trusted local bundle, never a path supplied by the worker.
/// Check before planning, before rental and again before streaming the bytes.
fn native_pack(job: &Job) -> Result<Option<(std::path::PathBuf, u64, String)>> {
    let Some(pin) = job.recipe.pins.get("native_pack") else {
        return Ok(None);
    };
    let path = std::path::Path::new(&job.recipe_path).with_file_name("native-pack.zip");
    let meta = std::fs::symlink_metadata(&path).context("native pack unavailable")?;
    ensure!(
        meta.is_file() && (1..=2_u64 << 30).contains(&meta.len()),
        "expected a regular native pack up to 2 GiB"
    );
    let (bytes, sha, _) = crate::inputs::digests(&path, false)?;
    ensure!(
        bytes == meta.len() && sha == *pin,
        "native pack SHA-256 or size mismatch"
    );
    Ok(Some((path, bytes, sha)))
}

pub(super) fn plan(ops: &Ops, runpod: &Runpod, outside: &dyn Outside, spec: &Spec) -> Result<Value> {
    let job = &spec.job;
    let pack = native_pack(job)?;
    let offered = offers(runpod, job)?;
    let choice = choose(job, &offered)?;
    let gpu = &choice.chosen;
    let free = match job.constrained() {
        true => anywhere(runpod, job.secure).ok().and_then(|all| choose(job, &all).ok()),
        false => None,
    };
    let most = max_cost_usd(gpu.usd_per_hour, spec.max_life_s());
    let balance = outside.balance_usd().ok();
    let (ready_s, job_s) = measured(ops, &job.recipe.name)?;
    let per_hour = gpu.usd_per_hour;
    if spec.hf_probe {
        let file = super::direct::probe_file(job)?;
        let size = super::direct::probe_size(ops, job)?;
        return Ok(
            json!({"hf_probe":true, "gpu":offer(gpu), "image":job.image(), "disk_gb":job.disk_gb(),
            "max_life_s":spec.max_life_s(), "usd_per_hour":per_hour,"max_cost_usd":cents_up(most),
            "balance_usd":balance, "source":"huggingface", "input":file.input, "bytes":size,
            "sha256":file.sha256, "fallback":false, "boot_limit_s":spec.boot_limit(),
            "note":"A temporary Hub URL goes via SSH stdin. Verify one file, then terminate without inference."}),
        );
    }
    let mut staging = job.staging_plan(ops);
    if spec.direct_weights
        && let Some(details) = staging.as_mut().filter(|v| v.is_object())
    {
        details["note"] = json!(
            "Requires verified staging before start. Large pinned weights can download directly on the Pod. Other files use SSH."
        );
    }
    let at = |seconds: f64| cents_up(per_hour * seconds / 3600.0);
    Ok(json!({
        "recipe": job.recipe.summary(),
        "gpu": offer(gpu),
        "runner_up": choice.runner_up.as_ref().map(offer),
        "placement": placement(job, gpu, free.as_ref().map(|free| &free.chosen)),
        "max_life_s": spec.max_life_s(), "idle_s": spec.idle_s, "first_job_grace_s": spec.grace_s,
        "usd_per_hour": per_hour,
        "max_cost_usd": cents_up(most),
        "balance_usd": balance,
        "affordable": balance.map(|balance| check_balance(gpu, spec.max_life_s(), balance).is_ok()),
        "mcp_compute_budget": ops.ledger.budget()?,
        "ssh_key": outside.public_key().map_or_else(|error| error.to_string(), |_| "ok".into()),
        "prepare": {
            "measured_s": ready_s,
            "usd": ready_s.map(at),
            "note": "from the request to ready for jobs: the Pod booting, the staged files fetched in parallel \
                     ranges, the recipe's install and its preparation; measured_s is the median of this ledger's \
                     sessions of the recipe, null until one has run",
        },
        "per_job": {
            "measured_s": job_s,
            "usd": job_s.map(at),
            "note": "one job on a prepared session, from its turn to its outputs in the bucket: the median of \
                     this ledger's finished jobs of the recipe, null until one has run. Every job needs confirm",
        },
        "least_cost_usd": ready_s.zip(job_s).map(|(ready, one)| at(ready + one + spec.idle_s as f64)),
        "weights": spec.weights(), "weights_prefix": job.prefix,
        "native_pack": pack.map(|(_, bytes, sha)|json!({"bytes":bytes,"sha256":sha,
            "source":if spec.direct_weights {"gcs_then_ssh"} else {"ssh"},
            "staged_input":spec.direct_weights.then(||super::direct::pack_name(&sha))})),
        "job_inputs": spec.job_inputs(),
        "worker_base_image":spec.worker_base_image,"worker_https":spec.worker_https, "job_params": job.recipe.params, "resident":resident(&job.recipe),
        "weight_transfer_reserve_s":resident(&job.recipe).then(|| transfer_reserve(spec.max_life_s())),
        "staging": staging,
        "boot": BOOT_NOTE,
        "image": job.image(), "disk_gb": job.disk_gb(),
        "volume": "none: the staged files are fetched to the container disk, which ends with the Pod",
        "bucket": job.bucket, "prefix": spec.prefix,
        "pod_name": named("session", &job.recipe.name, "ps-ID", now() + spec.max_life_s() as f64),
        "ssh_files":spec.ssh_files,
        "direct_weights":spec.direct_weights,
        "token": if spec.direct_weights {"Large weights: short-lived Hugging Face link, then read-only access to one staged object, then SSH. Cloud Storage egress is outside the GPU cap. Job files stay on SSH."} else if spec.ssh_files {"No storage credentials on the Pod. This machine verifies staged weights before creation and streams files over SSH. Use podjob wait before idle shutdown to save outputs locally."}else{TOKEN_NOTE},
        "sha256": job.digest(),
        "lifetime": "the Pod ends itself idle_s after its last job ends (first_job_grace_s more before the first), \
                     when its preparation fails, and at max_life_s from the request at the latest: by its own \
                     command, by RunPod's stop time, and by the next session command",
    }))
}

/// The session a booting or running record was started from, unchanged.
pub(super) fn check_controller(session: &Record) -> Result<()> {
    ensure!(
        session.outcome == "started"
            && !session.pod_gone()
            && reload(session)?.worker_https
            && session.detail["worker_files"]["worker.py"] == super::worker::hash(super::worker::FILES[1].1.as_bytes()),
        "requires a running compatible worker session"
    );
    Ok(())
}

fn reload(session: &Record) -> Result<Spec> {
    let detail = &session.detail;
    let spec = spec(&json!({
        "recipe": detail["recipe_path"], "bucket": detail["bucket"], "prefix": detail["prefix"],
        "weights_prefix": detail["weights_prefix"], "max_life_s": detail["max_life_s"],
        "idle_s": detail["idle_s"], "first_job_grace_s": detail["first_job_grace_s"],
        "worker_base_image":detail["worker_base_image"], "worker_https":detail["worker_https"], "hf_probe":detail["hf_probe"], "purpose": detail["purpose"], "ssh_files":detail["ssh_files"], "direct_weights":detail["direct_weights"],
    }))?;
    ensure!(
        spec.job.digest() == session.text("sha256"),
        "the recipe's scripts changed since session {} was requested: stop it and start another",
        session.text("session_id")
    );
    Ok(spec)
}

/// Start the supervisor on a Pod that answers, unless it is there already.
/// Ok(Some(why)) means the Pod does not answer over SSH yet.
fn finish_probe(ops: &Ops, runpod: &Runpod, session: &mut Record) -> Result<Value> {
    let ids = remove_pods(ops, runpod, session)?;
    let elapsed = now() - session.time;
    session.note(ops, Some("ok"), json!({"pod":"gone","elapsed_s":elapsed}))?;
    Ok(json!({"session_id":session.text("session_id"),"state":"finished",
        "terminated":ids, "pod_id":session.text("pod_id"), "probe_ready_s":session.detail["probe_ready_s"],
        "elapsed_s":elapsed,"usd_per_hour":session.detail["usd_per_hour"],
        "weight_transfers":session.detail["weight_transfers"]}))
}

fn start_on(
    ops: &Ops,
    outside: &dyn Outside,
    session: &mut Record,
    pod: &Instance,
    token: &str,
    spec: &Spec,
) -> Result<Option<String>> {
    if pod.ssh.is_none() {
        return Ok(Some(format!(
            "RunPod shows the Pod {} with no SSH address yet: its image is still being pulled or its container \
             has not started",
            pod.status
        )));
    }
    let dir = run_dir(session.text("session_id"));
    if spec.hf_probe {
        if !matches!(outside.python(pod, "", "print('ready')"),Ok(s) if s.trim()=="ready") {
            return Ok(Some("waiting for SSH and Python".into()));
        }
        let ready = now();
        let size = session.detail["probe_size"].as_u64().context("missing probe size")?;
        let receipt = super::direct::probe(ops, outside, pod, &spec.job, &dir, size)?;
        session.detail["probe_ready_s"] = json!(ready - session.time);
        session.detail["weight_transfers"] = receipt;
        return Ok(None);
    }
    let seen = match outside.python(pod, "", &status_program(&dir)) {
        Ok(seen) => seen,
        Err(error) => return Ok(Some(format!("the container is up but not reachable: {error:#}"))),
    };
    if colab_jobs::launcher_line(&seen).is_ok_and(|status| status["state"] != "missing") {
        return Ok(None);
    }
    if spec.ssh_files {
        ensure!(token.is_empty(), "SSH file sessions do not take a token");
        if let Some((path, bytes, sha)) = native_pack(&spec.job)? {
            if let Some(expected) = native_host(&spec.job)? {
                let program = if expected["qualify"] == true {
                    QUALIFY_CUDA124
                } else {
                    NATIVE_HOST
                };
                let actual = outside
                    .python(pod, "", program)
                    .and_then(|text| colab_jobs::launcher_line(&text))
                    .map_err(|_| PrepareFailure("native host probe failed before transfer".into()))?;
                check_native_host(&expected, &actual)?;
            }
            let end = session.detail["work_stop_at_unix"]
                .as_f64()
                .context("missing session work deadline")?;
            let remote = format!("{dir}/weights/native-pack.zip");
            let facts = if spec.direct_weights {
                super::direct::Weight {
                    file: None,
                    path: &path,
                    remote: &remote,
                    size: bytes,
                    sha: &sha,
                    stop: end - transfer_reserve(spec.max_life_s()) as f64,
                }
                .send(ops, outside, pod, &spec.job)?
            } else {
                let timeout = weight_timeout(spec.max_life_s(), end - now())?;
                let transfer = Instant::now();
                outside.send(pod, &path, &remote, bytes, &sha, timeout)?;
                json!({"source":"ssh","bytes":bytes,"sha256":sha,"elapsed_s":transfer.elapsed().as_secs_f64()})
            };
            session.detail["weight_transfers"]["native-pack.zip"] = facts;
        }
        for weight in &spec.job.recipe.fetch {
            let path = weight_path(weight)?;
            if spec.direct_weights
                && let Some(sha) = weight.sha256.as_deref()
                && let Some(size) = session.detail["direct_sizes"][&weight.input].as_u64()
            {
                let stop = session.detail["work_stop_at_unix"]
                    .as_f64()
                    .context("missing session work deadline")?
                    - transfer_reserve(spec.max_life_s()) as f64;
                let transfer = super::direct::Weight {
                    file: Some(weight),
                    path: &path,
                    size,
                    sha,
                    remote: &format!("{dir}/weights/{}", weight.input),
                    stop,
                };
                let facts = transfer.send(ops, outside, pod, &spec.job)?;
                session.detail["weight_transfers"][&weight.input] = facts;
                continue;
            }
            let (size, sha) = verify_weight(&path, weight)?;
            let timeout = if resident(&spec.job.recipe) {
                let stop = session.detail["work_stop_at_unix"]
                    .as_f64()
                    .context("missing session work deadline")?;
                weight_timeout(spec.max_life_s(), stop - now())?
            } else {
                Duration::from_secs(900)
            };
            outside.send(
                pod,
                &path,
                &format!("{dir}/weights/{}", weight.input),
                size,
                &sha,
                timeout,
            )?;
        }
    }
    let printed = outside
        .python(pod, token, &start_program(&dir, &session_files(&session.detail, spec)))
        .context("the session's files could not be copied to the Pod")?;
    let reply = colab_jobs::launcher_line(&printed)?;
    if reply["prepare"]["step"] == "failed" {
        return Err(prepare_error(&reply["prepare"]).into());
    }
    ensure!(reply["ready"] == true, "the session's supervisor did not start");
    Ok(None)
}

// Only fixed stage names and numeric exit codes may reach the ledger.
#[derive(Debug)]
struct PrepareFailure(String);
impl std::fmt::Display for PrepareFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for PrepareFailure {}
fn prepare_error(progress: &Value) -> PrepareFailure {
    let stage = progress["failed_stage"]
        .as_str()
        .filter(|s| matches!(*s, "install" | "weights" | "gpu"))
        .unwrap_or("startup");
    let code = progress["exit_code"]
        .as_i64()
        .map_or_else(String::new, |n| format!(" (exit {n})"));
    PrepareFailure(format!("session preparation failed at {stage}{code}"))
}

fn booting_next(session: &Record) -> String {
    format!(
        "NOT STARTED YET: the Pod exists and bills, and nothing is prepared on it until you call show_podsession \
         with this session_id. Call it about once a minute until state is running; the call that finds the Pod \
         answering starts the supervisor. Check prepare.step for readiness. If nothing \
         calls it, the Pod ends itself at {} having done nothing",
        session.text("start_by")
    )
}

pub(super) fn start(
    ops: &Ops,
    runpod: &Runpod,
    outside: &dyn Outside,
    spec: &Spec,
    time: std::time::Duration,
) -> Result<Value> {
    let asked = Instant::now();
    let job = &spec.job;
    native_pack(job)?;
    let probe_size = spec.hf_probe.then(|| super::direct::probe_size(ops, job)).transpose()?;
    let survey = if spec.hf_probe { None } else { job.survey(ops)? };
    let token = if spec.ssh_files {
        String::new()
    } else {
        required_token(ops)?
    };
    let public_key = outside.public_key()?;
    let choice = choose(job, &offers(runpod, job)?)?;
    let gpu = choice.chosen;
    if let Some(price) = job.expect_hourly {
        ensure!(
            gpu.usd_per_hour == price,
            "GPU price changed to {} USD/hour; re-plan before running",
            gpu.usd_per_hour
        );
    }
    let (data_centers, countries) = sites(job, &gpu);
    let balance = outside
        .balance_usd()
        .context("the RunPod balance could not be read, so the session's cost cannot be checked against it")?;
    check_balance(&gpu, spec.max_life_s(), balance)?;
    // The staged files are verified in the bucket before a Pod is paid for.
    let mut staged = Value::Null;
    if let Some(survey) = survey.as_ref().filter(|survey| survey.pending()) {
        ensure!(
            !spec.direct_weights,
            "direct mode requires verified staged weights. Stage them separately before starting"
        );
        staged = crate::inputs::stage(ops, survey, &crate::inputs::Budget::time(time))?;
        if staged["done"] != true {
            return Ok(json!({
                "started": false, "state": "staging", "inputs": staged,
                "next": "no Pod was created: call start_podsession again with the same arguments; staging \
                         resumes and the session starts once every staged file is verified",
            }));
        }
    }
    // A direct receiver has the SHA-256 pin and needs only the staged size.
    // Avoid downloading and hashing the entire file locally unless SSH wins.
    let mut direct_sizes = json!({});
    if !spec.hf_probe && spec.ssh_files && !job.recipe.fetch.is_empty() {
        let bucket = LiveBuckets(ops).at(&job.bucket, &job.prefix)?;
        for weight in &job.recipe.fetch {
            if spec.direct_weights
                && weight.sha256.is_some()
                && weight.blob.is_none()
                && let Some(size) = survey.as_ref().and_then(|s| s.verified_size(&weight.input))
                && (8 * 1024 * 1024..=64_u64 << 30).contains(&size)
            {
                direct_sizes[&weight.input] = json!(size);
                continue;
            }
            cache_weight(bucket.as_ref(), weight)?;
        }
    }
    let session_id = format!("ps-{}", &colab_jobs::request_id().replace('-', "")[..12]);
    // Each session keeps its record and its jobs in a folder of its own, so
    // two sessions, or a batch run, of one prefix never share a file.
    let record_prefix = format!("{}/sessions/{session_id}", spec.prefix);
    ensure!(
        storage::prefix_name(&format!("{record_prefix}/jobs/pj-000000000000")),
        "prefix is too long to hold a session's jobs"
    );
    let stop_at = (now() + spec.max_life_s() as f64).floor();
    let stop_text = rfc3339(stop_at);
    let start_by = stop_at.min(
        (now()
            + if spec.hf_probe {
                spec.boot_limit()
            } else {
                START_LIMIT_S as f64
            })
        .floor(),
    );
    let name = named("session", &job.recipe.name, &session_id, stop_at);
    let most = max_cost_usd(gpu.usd_per_hour, spec.max_life_s());
    let mut session = Record {
        kind: "start_podsession",
        outcome: "requested".into(),
        time: now(),
        detail: json!({
            "session_id": session_id, "pod_name": name, "recipe": job.recipe.name, "recipe_path": job.recipe_path,
            "sha256": job.digest(), "output_use": job.recipe.output_use, "owner": ops.actor,
            "purpose": spec.purpose, "bucket": job.bucket, "prefix": spec.prefix, "weights_prefix": job.prefix,
            "worker_base_image":spec.worker_base_image,"worker_https":spec.worker_https, "ssh_files": spec.ssh_files, "direct_weights":spec.direct_weights, "hf_probe":spec.hf_probe, "probe_size":probe_size, "direct_sizes":direct_sizes, "record_prefix": record_prefix,
            "output_folder": job.recipe.output_folder(),
            "max_life_s": spec.max_life_s(), "idle_s": spec.idle_s, "first_job_grace_s": spec.grace_s,
            "stop_at_unix": stop_at, "stop_at": stop_text, "start_by_unix": start_by, "start_by": rfc3339(start_by),
            "work_stop_at_unix": stop_at - upload_grace_s(spec.max_life_s()) as f64,
            "gpu": gpu.id, "cloud": gpu.cloud, "usd_per_hour": gpu.usd_per_hour, "max_cost_usd": cents_up(most),
            "image": job.image(), "disk_gb": job.disk_gb(),
            "placement": if job.constrained() {
                json!({"why": job.placement_reason(), "data_centers": data_centers, "countries": countries})
            } else {
                Value::Null
            },
        }),
    };
    if spec.worker_https {
        session.detail["worker_files"] = Value::Object(
            session_files(&session.detail, spec)
                .into_iter()
                .map(|(name, src)| (name, json!(super::worker::hash(src.as_bytes()))))
                .collect(),
        );
    }
    interrupt::check()?;
    let lease = if ops.actor.starts_with("mcp") {
        Some(
            ops.ledger
                .reserve_priced(&ops.actor, &name, &stop_text, gpu.usd_per_hour)?,
        )
    } else {
        None
    };
    session.note(ops, None, json!({}))?;
    let pod_spec = BatchPod {
        name: name.clone(),
        image: job.image().into(),
        gpu: gpu.id.clone(),
        cloud: gpu.cloud.clone(),
        disk_gb: job.disk_gb(),
        stop_at: stop_text.clone(),
        command: pod_command(&session_id, start_by, stop_at),
        public_key,
        data_centers: data_centers.clone(),
        graphics: job.recipe.graphics,
    };
    let pod = match runpod.create_batch_pod(&pod_spec) {
        Ok(pod) => pod,
        Err(error) if provider::made_nothing(&error) => {
            session.note(
                ops,
                Some("failed"),
                json!({"pod": "gone", "reason": "RunPod refused the Pod"}),
            )?;
            let hint = match &choice.runner_up {
                Some(next) if provider::is_capacity(&error) => format!(": try --gpu \"{}\"", next.id),
                _ => String::new(),
            };
            return Err(error.context(format!("RunPod created no Pod for session {session_id}{hint}")));
        }
        Err(error) => match provider::find_lost(runpod, &name) {
            Ok(mut found) if !found.is_empty() => found.remove(0),
            _ => {
                session.note(ops, Some("unconfirmed"), json!({}))?;
                return Err(error.context(format!(
                    "the create's answer was lost: a Pod named {name} may be billing until {stop_text}; \
                     `modelpnt podsession stop --session-id {session_id} --yes` removes it if it exists"
                )));
            }
        },
    };
    let purpose = match spec.purpose.as_str() {
        "" => format!("session {session_id}"),
        purpose => format!("session {session_id}: {purpose}"),
    };
    let recorded = ops
        .ledger
        .save_working_pod(&WorkingPod {
            pod_id: pod.id.clone(),
            provider: runpod.name().into(),
            data_center: pod.data_center.clone().unwrap_or_default(),
            purpose,
            cost_per_hr: pod.cost_per_hr,
            teardown_error: None,
        })
        .and_then(|()| {
            session.note(
                ops,
                Some("booting"),
                json!({"pod_id": pod.id, "data_center": pod.data_center, "cost_per_hr": pod.cost_per_hr,
                       "location": location(job, pod.data_center.as_deref())}),
            )
        })
        .and_then(|()| {
            if let Some(price) = job.expect_hourly {
                ensure!(
                    pod.cost_per_hr == Some(price),
                    "created Pod did not confirm the expected hourly price"
                );
            }
            let landed = pod.data_center.as_deref().unwrap_or_default();
            ensure!(
                !job.constrained() || data_centers.iter().any(|id| id == landed),
                "RunPod placed the Pod in `{landed}`, which is not one of the data centers asked for ({})",
                data_centers.join(", ")
            );
            Ok(())
        })
        .and_then(|()| match &lease {
            Some(lease) => lease.check(&ops.ledger, &pod),
            None => Ok(()),
        });
    let started = recorded.and_then(|()| {
        let until = Instant::now()
            + time
                .saturating_sub(asked.elapsed())
                .min(Duration::from_secs_f64(spec.boot_limit()));
        loop {
            interrupt::check()?;
            let seen = runpod.instance(&pod.id)?;
            let Some(waiting) = start_on(ops, outside, &mut session, &seen, &token, spec)? else {
                if !spec.hf_probe {
                    session.note(ops, Some("started"), json!({"started_unix": now()}))?;
                }
                return Ok(None);
            };
            if Instant::now() >= until {
                return Ok(Some(waiting));
            }
            interrupt::sleep(pause())?;
        }
    });
    let shown = |state: &str| {
        json!({
            "session_id": session_id, "pod_id": pod.id, "pod_name": name, "state": state, "gpu": offer(&gpu),
            "max_cost_usd": cents_up(most), "stop_at": stop_text, "start_by": rfc3339(start_by),
            "max_life_s": spec.max_life_s(), "idle_s": spec.idle_s, "inputs": staged,
            "job_inputs": spec.job_inputs(), "ssh_files":spec.ssh_files, "weight_transfers": session.detail["weight_transfers"],
        })
    };
    match started {
        Ok(None) if spec.hf_probe => finish_probe(ops, runpod, &mut session),
        Ok(None) => {
            let mut result = shown("running");
            result["activity"] = json!("preparing");
            result["next"] = json!(
                "the session is preparing: show_podsession says how far (prepare.step, restore progress). Queue \
                 jobs with run_podjob at any time, even now: they wait for the preparation. The Pod ends itself \
                 idle_s after its last job"
            );
            Ok(result)
        }
        Ok(Some(waiting)) if time.as_secs_f64() < spec.boot_limit() => {
            let mut result = shown("booting");
            result["boot"] = json!(waiting);
            result["next"] = json!(booting_next(&session));
            Ok(result)
        }
        other => {
            let reason = match &other {
                Ok(waiting) => format!(
                    "the Pod did not answer over SSH in time: {}",
                    waiting.as_deref().unwrap_or_default()
                ),
                Err(error) => error.downcast_ref::<PrepareFailure>().map_or_else(
                    || "the session could not be started on the Pod".to_string(),
                    ToString::to_string,
                ),
            };
            let removed = remove_pods(ops, runpod, &session);
            let facts = match &removed {
                Ok(_) => json!({"pod": "gone", "reason": reason}),
                Err(_) => json!({"reason": reason}),
            };
            session.note(ops, Some("failed"), facts)?;
            removed?;
            match other {
                Err(error) => Err(error.context(format!("session {session_id} did not start; its Pod was terminated"))),
                Ok(_) => bail!("session {session_id} did not start: {reason}; its Pod was terminated"),
            }
        }
    }
}

/// The Pod a session runs on, when RunPod still has it running. None when
/// it is gone or has stopped.
pub(super) fn live_pod(runpod: &Runpod, session: &Record) -> Result<Option<Instance>> {
    Ok(observe_pod(runpod, session)?.0)
}

// BATCH-047. Preserve only an allowlisted outcome. Do not archive the response.
fn observe_pod(runpod: &Runpod, session: &Record) -> Result<(Option<Instance>, &'static str)> {
    let Some(pod_id) = session.detail["pod_id"].as_str() else {
        return Ok((None, "unconfirmed"));
    };
    match runpod.instance(pod_id) {
        Ok(pod) => match pod.status.as_str() {
            "TERMINATED" => Ok((None, "terminated")),
            "EXITED" => Ok((None, "exited")),
            "ERROR" => Ok((None, "error")),
            _ => Ok((Some(pod), "present")),
        },
        Err(error) if provider::status_of(&error) == Some(404) => Ok((None, "not_found")),
        Err(error) => Err(error.context(format!(
            "cannot read Pod {pod_id} of session {}",
            session.text("session_id")
        ))),
    }
}

fn observed_phase(prepare: &Value) -> Option<&str> {
    match prepare["step"].as_str()? {
        "prepare" => match prepare["phase"].as_str() {
            Some(stage @ ("torch" | "packages" | "flash" | "native" | "verify" | "load")) => Some(stage),
            _ => Some("prepare"),
        },
        step @ ("weights" | "failed" | "ready") => Some(step),
        _ => None,
    }
}

/// What the supervisor is known to report: only these reach a caller.
const SUPERVISOR_REPORTED: &[&str] = &[
    "slots",
    "current",
    "queued",
    "done",
    "reason",
    "life_remaining_s",
    "idle_remaining_s",
    "token_age_s",
    "gpu",
];

pub(super) fn show(
    ops: &Ops,
    runpod: &Runpod,
    outside: &dyn Outside,
    buckets: &dyn Buckets,
    args: &Value,
) -> Result<Value> {
    let mut session = find_session(ops, args["session_id"].as_str().unwrap_or_default())?;
    let with_jobs = |ops: &Ops, session: &Record| -> Result<Value> {
        let mut result = session.session_summary();
        let jobs = jobs_of(ops, session.text("session_id"))?;
        result["jobs"] = json!(jobs.iter().map(Record::job_summary).collect::<Vec<_>>());
        // A session that failed says why in its preparation's own log,
        // which its supervisor put in the bucket before the Pod ended.
        if ["failed", "interrupted"].contains(&session.state())
            && session.detail["ssh_files"] != true
            && let Some(log) = stored_log(buckets, session)
        {
            result["prepare_log"] = json!(log);
        }
        Ok(result)
    };
    if session.pod_gone() {
        return with_jobs(ops, &session);
    }
    let (pod, observation) = observe_pod(runpod, &session)?;
    let Some(pod) = pod else {
        if session.detail["pod_id"].is_null() && !pods_of(runpod, &session)?.is_empty() {
            let mut result = with_jobs(ops, &session)?;
            result["next"] = json!("the Pod's creation was never confirmed: podsession stop removes it");
            return Ok(result);
        }
        let never_started = session.outcome == "booting";
        if session.detail["provider_end"].is_null() {
            session.note(
                ops,
                None,
                json!({"provider_end":observation,"provider_end_seen":rfc3339(now())}),
            )?;
        }
        remove_pods(ops, runpod, &session)?;
        close(
            ops,
            buckets,
            &mut session,
            if never_started { "failed" } else { "interrupted" },
        )?;
        if never_started && session.detail["reason"].is_null() {
            session.note(ops, None, json!({"reason": NEVER_STARTED}))?;
        }
        return with_jobs(ops, &session);
    };
    let ssh_files = session.detail["ssh_files"] == true;
    let token = if ssh_files {
        String::new()
    } else {
        colab_jobs::storage_token(ops)?.unwrap_or_default()
    };
    if session.outcome == "booting" {
        let spec = reload(&session)?;
        ensure!(
            ssh_files || !token.is_empty(),
            "a bucket session requires a storage token"
        );
        let boot = start_on(ops, outside, &mut session, &pod, &token, &spec);
        if spec.hf_probe {
            match &boot {
                Ok(None) => return finish_probe(ops, runpod, &mut session),
                Err(_) => {
                    remove_pods(ops, runpod, &session)?;
                    session.note(ops, Some("failed"), json!({"pod":"gone"}))?;
                }
                _ => {}
            }
        }
        if let Err(error) = &boot
            && let Some(reason) = error.downcast_ref::<PrepareFailure>()
        {
            session.note(ops, Some("failed"), json!({"reason":reason.to_string()}))?;
            remove_pods(ops, runpod, &session)?;
            session.note(ops, None, json!({"pod":"gone"}))?;
            return with_jobs(ops, &session);
        }
        if let Some(waiting) = boot? {
            if now() - session.time > spec.boot_limit() {
                remove_pods(ops, runpod, &session)?;
                let reason = format!("the Pod did not answer over SSH in time: {waiting}");
                session.note(ops, Some("failed"), json!({"pod": "gone", "reason": reason}))?;
                return with_jobs(ops, &session);
            }
            let mut result = with_jobs(ops, &session)?;
            result["pod_status"] = json!(pod.status);
            result["boot"] = json!(waiting);
            result["next"] = json!(booting_next(&session));
            return Ok(result);
        }
        session.note(ops, Some("started"), json!({"started_unix": now()}))?;
    }
    let dir = run_dir(session.text("session_id"));
    // A queue can outlive the token it started with: every read brings a
    // fresh one. A refusal here is not the read's failure.
    if !token.is_empty() {
        let _ = outside.python(&pod, &token, &token_program(&dir));
    }
    let reply = outside
        .python(&pod, "", &status_program(&dir))
        .and_then(|printed| colab_jobs::launcher_line(&printed))
        .with_context(|| format!("cannot read session {} on Pod {}", session.text("session_id"), pod.id));
    let seen = match reply {
        Err(error) if ending(&error) => {
            let mut result = with_jobs(ops, &session)?;
            result["last_recorded_state"] = result["state"].clone();
            result["state"] = json!("unknown");
            result["provider_status"] = json!(409);
            result["next"] = json!(
                "RunPod refused the SSH host key lookup. The session could be ending. No supervisor status was read. Check inventory before another launch."
            );
            return Ok(result);
        }
        other => other?,
    };
    let activity = seen["state"].as_str().unwrap_or_default().to_string();
    let prepare = &seen["prepare"];
    if ssh_files
        && let Some(phase) = observed_phase(prepare)
        && session.text("last_prepare_phase") != phase
    {
        session.note(
            ops,
            None,
            json!({"last_prepare_phase":phase,"last_prepare_seen":rfc3339(now())}),
        )?;
    }
    if let Some(ready) = prepare["ready_after_s"].as_f64()
        && session.detail["ready_after_s"].is_null()
    {
        // Counted from the request, so a plan's figure includes the boot.
        let from_request = ready + session.detail["started_unix"].as_f64().unwrap_or(session.time) - session.time;
        session.note(
            ops,
            None,
            json!({"ready_after_s": from_request.round(), "restore": prepare["restore"]}),
        )?;
    }
    // The supervisor has ended (or died): the Pod is on its way out, or,
    // if the supervisor died, would bill until its delete-by time.
    if ["released", "interrupted"].contains(&activity.as_str()) {
        if ssh_files && prepare["step"] == "failed" {
            session.note(
                ops,
                Some("failed"),
                json!({"reason":prepare_error(prepare).to_string()}),
            )?;
        }
        remove_pods(ops, runpod, &session)?;
        close(
            ops,
            buckets,
            &mut session,
            if ssh_files && activity == "released" {
                session_outcome(&seen)
            } else if activity == "interrupted" {
                "interrupted"
            } else {
                "failed"
            },
        )?;
        let mut result = with_jobs(ops, &session)?;
        result["activity"] = json!(activity);
        result["prepare"] = prepare.clone();
        if let Some(log) = seen["prepare_log"].as_str() {
            result["prepare_log"] = json!(log);
        }
        return Ok(result);
    }
    let mut result = with_jobs(ops, &session)?;
    result["activity"] = json!(activity);
    for key in SUPERVISOR_REPORTED {
        if !seen[*key].is_null() {
            result[*key] = seen[*key].clone();
        }
    }
    result["prepare"] = json!({
        "step": prepare["step"], "restore": prepare["restore"], "ready_after_s": prepare["ready_after_s"],
        "reason": prepare["reason"], "prepared": prepare["prepared"],
    });
    if let Some(log) = seen["prepare_log"].as_str() {
        result["prepare_log"] = json!(log);
    }
    if ssh_files {
        result["next"] = json!("Use podjob wait for each job to collect its outputs over SSH before idle shutdown.");
    } else if token.is_empty() {
        result["next"] = json!(format!(
            "no storage token is configured here, so none was sent: a queue that outlives the one it has \
             waits for one. Configure {} and call show_podsession",
            colab_jobs::STORAGE_TOKEN
        ));
    }
    Ok(result)
}

pub(super) fn stop(ops: &Ops, runpod: &Runpod, buckets: &dyn Buckets, args: &Value) -> Result<Value> {
    let mut session = find_session(ops, args["session_id"].as_str().unwrap_or_default())?;
    if session.pod_gone() {
        return Ok(json!({"session_id": session.text("session_id"), "terminated": [], "state": session.state()}));
    }
    let ids = remove_pods(ops, runpod, &session)?;
    let open = session.open();
    session.note(ops, open.then_some("stopped"), json!({"pod": "gone"}))?;
    for mut job in jobs_of(ops, session.text("session_id"))?
        .into_iter()
        .filter(Record::open)
    {
        settle_from_bucket(ops, buckets, &mut job, true)?;
    }
    Ok(json!({"session_id": session.text("session_id"), "terminated": ids, "state": session.state()}))
}

// --- jobs --------------------------------------------------------------------

/// The text map a job gives, checked: names, then values.
fn text_map(args: &Value, key: &str) -> Result<Vec<(String, String)>> {
    match &args[key] {
        Value::Null => Ok(Vec::new()),
        Value::Object(map) => map
            .iter()
            .map(|(name, value)| {
                let value = value.as_str().with_context(|| format!("{key} maps names to text"))?;
                Ok((name.clone(), value.to_string()))
            })
            .collect(),
        _ => bail!("{key} maps names to text"),
    }
}

fn worker_png(file: &str) -> Result<Vec<u8>> {
    let path = std::path::Path::new(file);
    let meta = path.symlink_metadata()?;
    ensure!(
        meta.is_file()
            && path
                .file_name()
                .is_some_and(|s| !s.to_string_lossy().to_ascii_lowercase().contains(".env"))
            && meta.len() <= 16 << 20
            && path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("png")),
        "expected a regular PNG up to 16 MiB"
    );
    let mut data = Vec::new();
    use std::io::Read;
    std::fs::File::open(path)?.take((16 << 20) + 1).read_to_end(&mut data)?;
    ensure!(
        data.len() <= 16 << 20 && data.starts_with(b"\x89PNG\r\n\x1a\n"),
        "invalid PNG"
    );
    Ok(data)
}

pub(super) fn series_sources<'a>(args: &'a Value, paths: &'a [Value]) -> Result<Vec<&'a str>> {
    ensure!(
        args["worker_https"] == true && (1..=15).contains(&paths.len()),
        "a private HTTPS series takes 1 to 15 additional cutouts"
    );
    let mut inputs = Vec::new();
    for path in std::iter::once(&args["inputs"]["source.png"]).chain(paths) {
        let name = path.as_str().context("missing series PNG path")?;
        // Check the whole sequence before the first job. Still read each file again
        // at admission, so replacing a local input cannot bypass the limits.
        worker_png(name)?;
        inputs.push(name);
    }
    Ok(inputs)
}

fn series(
    ops: &Ops,
    runpod: &Runpod,
    outside: &dyn Outside,
    buckets: &dyn Buckets,
    args: &Value,
    paths: &[Value],
) -> Result<Value> {
    let sources = series_sources(args, paths)?;
    let mut next = args.clone();
    let mut connection = super::worker::Series::new();
    let mut jobs = Vec::new();
    let start = Instant::now();
    for path in sources {
        interrupt::check()?;
        next["inputs"]["source.png"] = json!(path);
        let admission = run_one(ops, runpod, outside, buckets, &next, Some(&mut connection))
            .with_context(|| format!("series {} stopped after {} collected jobs", connection.id, jobs.len()))?;
        let id = admission["job_id"].as_str().context("missing worker job ID")?;
        let query = json!({"job_id":id});
        loop {
            interrupt::check()?;
            let state = show_one(ops, runpod, outside, buckets, &query, Some(&mut connection)).with_context(|| {
                format!(
                    "series {} stopped, check podjob show for {id} before resubmitting",
                    connection.id
                )
            })?;
            if !find_job(ops, id)?.open() {
                ensure!(
                    state["state"] == "finished" && state["result_dir"].is_string(),
                    "series {} stopped at {id}, check podjob show",
                    connection.id
                );
                jobs.push(state);
                break;
            }
            interrupt::sleep(Duration::from_secs(2))?;
        }
    }
    Ok(
        json!({"series_id":connection.id,"jobs":jobs,"requests":connection.sequence,"wall_ms":start.elapsed().as_millis()}),
    )
}

pub(super) fn run_job(
    ops: &Ops,
    runpod: &Runpod,
    outside: &dyn Outside,
    buckets: &dyn Buckets,
    args: &Value,
) -> Result<Value> {
    let extra = args["then_sources"].as_array().filter(|items| !items.is_empty());
    if args["controller"] == true {
        ensure!(
            args["worker_https"] == true && extra.is_none(),
            "controller requires worker_https and a single job"
        );
        let session = find_session(ops, args["session_id"].as_str().unwrap_or_default())?;
        let mut link = super::controller::connect(ops, &session)?;
        return run_one(ops, runpod, outside, buckets, args, Some(&mut link));
    }
    if let Some(paths) = extra {
        return series(ops, runpod, outside, buckets, args, paths);
    }
    run_one(ops, runpod, outside, buckets, args, None)
}

fn run_one(
    ops: &Ops,
    runpod: &Runpod,
    outside: &dyn Outside,
    buckets: &dyn Buckets,
    args: &Value,
    connection: Option<&mut super::worker::Series>,
) -> Result<Value> {
    let session = find_session(ops, args["session_id"].as_str().unwrap_or_default())?;
    ensure!(
        session.outcome == "started" && !session.pod_gone(),
        "session {} is {}: a job is queued only on a running session (show_podsession starts a booting one)",
        session.text("session_id"),
        session.state()
    );
    let spec = reload(&session)?;
    let https = args["worker_https"] == true;
    ensure!(
        !https || spec.worker_https,
        "this session did not enable --worker-https"
    );
    let wanted = spec.job_inputs();
    let inputs = text_map(args, "inputs")?;
    let given: Vec<&str> = inputs.iter().map(|(name, _)| name.as_str()).collect();
    let missing: Vec<&str> = wanted
        .iter()
        .map(String::as_str)
        .filter(|n| !given.contains(n))
        .collect();
    ensure!(
        missing.is_empty(),
        "a {} job needs inputs {}: name each with the path of a file on this machine",
        spec.job.recipe.name,
        missing.join(", ")
    );
    if let Some(extra) = given.iter().find(|name| !wanted.iter().any(|w| w == *name)) {
        bail!("{extra} is not an input a job of {} takes", spec.job.recipe.name);
    }
    for (name, path) in &inputs {
        let size = std::fs::metadata(path)
            .map_err(|_| anyhow!("cannot read the file given for {name}"))?
            .len();
        ensure!(
            size > 0 && size <= MOST_INPUT,
            "{name} must be a file of 1 byte to {} MiB",
            MOST_INPUT >> 20
        );
    }
    let params = text_map(args, "params")?;
    if https {
        ensure!(
            params
                .iter()
                .all(|(k, _)| matches!(k.as_str(), "seed" | "decimation_target" | "texture_size")),
            "private worker accepts only seed, decimation_target and texture_size overrides"
        );
    }
    let mut summary = spec.job.recipe.summary();
    for (name, value) in &params {
        ensure!(
            spec.job.recipe.params.contains_key(name),
            "{name} is not one of recipe {}'s params ({})",
            spec.job.recipe.name,
            spec.job.recipe.params.keys().cloned().collect::<Vec<_>>().join(", ")
        );
        ensure!(
            value.chars().count() <= 200 && !value.chars().any(char::is_control),
            "params values are one line of at most 200 characters"
        );
        summary["params"][name] = json!(value);
    }
    if resident(&spec.job.recipe) {
        check_resident(&summary["params"])?;
    }
    let max_run_s = args["max_run_s"].as_i64().unwrap_or(JOB_RUN_S);
    ensure!(
        (MIN_JOB_RUN_S..=MAX_LIFE_S).contains(&max_run_s),
        "max_run_s is {MIN_JOB_RUN_S} to {MAX_LIFE_S}"
    );
    let work_stop = session.detail["work_stop_at_unix"].as_f64().unwrap_or(0.0);
    ensure!(
        now() + 60.0 < work_stop,
        "session {} is about to reach its lifetime: start another",
        session.text("session_id")
    );
    let token = if spec.ssh_files {
        String::new()
    } else {
        required_token(ops)?
    };
    let pod = live_pod(runpod, &session)?.with_context(|| {
        format!(
            "session {}'s Pod is gone: see show_podsession",
            session.text("session_id")
        )
    })?;
    let job_id = format!("pj-{}", &colab_jobs::request_id().replace('-', "")[..12]);
    let prefix = format!("{}/jobs/{job_id}", session.text("record_prefix"));
    ensure!(
        storage::prefix_name(&prefix),
        "the session's prefix is too long to hold jobs"
    );
    let bucket = session.text("bucket").to_string();
    let output_folder = spec.job.recipe.output_folder();
    let mut job = Record {
        kind: "run_podjob",
        outcome: "requested".into(),
        time: now(),
        detail: json!({
            "worker_https":https, "job_id": job_id, "session_id": session.text("session_id"), "recipe": spec.job.recipe.name,
            "ssh_files":spec.ssh_files,"outputs":spec.job.recipe.outputs,"bucket": bucket, "prefix": prefix, "output_folder": output_folder,
            "output_use": spec.job.recipe.output_use,
            // Only the names: what an input holds is the caller's own.
            "inputs": wanted, "params": params.iter().map(|(n, v)| (n.clone(), json!(v))).collect::<serde_json::Map<_, _>>(),
            "max_run_s": max_run_s,
        }),
    };
    if let Some(link) = connection.as_ref() {
        ensure!(
            session.detail["worker_files"]["worker.py"] == super::worker::hash(super::worker::FILES[1].1.as_bytes()),
            "series requires a new session staged with the current worker"
        );
        job.detail["series_id"] = json!(link.id);
        if args["controller"] == true {
            job.detail["controller_id"] = json!(link.id);
        }
    }
    let pilot = if https {
        ensure!(
            inputs.len() == 1 && inputs[0].0 == "source.png",
            "private worker accepts one cutout"
        );
        let data = worker_png(&inputs[0].1)?;
        job.detail["input_sha256"] = json!(super::worker::hash(&data));
        Some(data)
    } else {
        None
    };
    job.note(ops, None, json!({}))?;
    let admission = Instant::now();
    let dir = run_dir(session.text("session_id"));
    let run = format!("{dir}/jobs/{job_id}");
    if spec.ssh_files && !https {
        for (name, path) in &inputs {
            let path = std::path::PathBuf::from(path);
            ensure!(
                path.symlink_metadata()?.is_file()
                    && !path
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .to_ascii_lowercase()
                        .contains(".env"),
                "unsafe input file"
            );
            let (size, sha, _) = crate::inputs::digests(&path, false)?;
            outside.send(
                &pod,
                &path,
                &format!("{run}.inputs/{name}"),
                size,
                &sha,
                Duration::from_secs(900),
            )?;
        }
    } else if !spec.ssh_files {
        let store = buckets.at(&bucket, &prefix)?;
        for (name, path) in &inputs {
            store
                .put_file(&format!("inputs/{name}"), std::path::Path::new(path))
                .with_context(|| format!("{name} could not be sent to the bucket"))?;
        }
    }
    let file = json!({
        "local_transfer":spec.ssh_files, "resident":resident(&spec.job.recipe),
        "poll_s": if resident(&spec.job.recipe) {1} else {5},
        "run_id": job_id, "colab_id": job_id, "entry": spec.job.scripts[0].0,
        // The session's own stop. max_run_s counts from the job's turn (the
        // launcher's start), not from now: a job queued while the session
        // prepares, or behind another, keeps its whole allowance.
        "stop_at_unix": work_stop, "max_run_s": max_run_s,
        "out_name": output_folder, "bucket": if spec.ssh_files {""} else {&bucket}, "prefix": prefix,
        "inputs": wanted, "output_use": spec.job.recipe.output_use, "recipe": summary,
        "session_id": session.text("session_id"), "session_dir": dir, "work_dir": spec.work_dir(&dir), "prebuilt_image":spec.job.recipe.runpod_image,
        "runtime_location": session.detail["location"], "exclusive": true,
    });
    let answer = if let Some(data) = pilot {
        let params = &file["recipe"]["params"];
        let selected = [
            "session_pipeline",
            "background",
            "stop_after",
            "seed",
            "decimation_target",
            "texture_size",
        ];
        let values = Value::Object(selected.iter().map(|&k| (k.to_string(), params[k].clone())).collect());
        let remote = super::worker::Remote {
            ops,
            runpod,
            pod: &pod,
            session: &session,
        };
        let requests = remote.admission(&job_id, &data, &values, max_run_s);
        if args["controller"] == true {
            job.note(
                ops,
                None,
                json!({"admission_sha256":super::worker::hash(&serde_json::to_vec(&requests)?)}),
            )?;
        }
        remote
            .admit(connection, &job_id, &requests)
            .with_context(|| format!("check podjob show for {job_id} before any resubmission"))?
    } else {
        let printed = outside
            .python(&pod, &token, &job_program(&dir, &run, &file))
            .context("the job could not be handed to the session")?;
        colab_jobs::launcher_line(&printed)?
    };
    job.detail["admission_ms"] = json!(admission.elapsed().as_millis());
    if args["controller"] == true {
        job.detail["connection_seq"] = answer["connection_seq"].clone();
    }
    job.detail["upload_ms"] = answer["upload_ms"].clone();
    if answer["queued"] != true {
        let reason = answer["reason"]
            .as_str()
            .unwrap_or("the session did not take the job")
            .to_string();
        job.note(ops, Some("failed"), json!({"reason": reason}))?;
        bail!("job {job_id} was not queued: {reason}");
    }
    job.note(ops, Some("queued"), json!({"queue_position": answer["queue_position"]}))?;
    let (_, job_s) = measured(ops, &spec.job.recipe.name)?;
    Ok(json!({
        "job_id": job_id, "session_id": session.text("session_id"), "state": "queued",
        "controller_id":job.detail["controller_id"],"connection_seq":job.detail["connection_seq"],
        "worker_https":https, "admission_ms":job.detail["admission_ms"], "queue_position": answer["queue_position"], "prefix": prefix, "max_run_s": max_run_s,
        "measured_job_s": job_s,
        "next": "wait_podjob for its end, then pull_podjob for its outputs; show_podjob reads it at any time",
    }))
}

pub(super) fn show_job(
    ops: &Ops,
    runpod: &Runpod,
    outside: &dyn Outside,
    buckets: &dyn Buckets,
    args: &Value,
) -> Result<Value> {
    show_one(ops, runpod, outside, buckets, args, None)
}

fn show_one(
    ops: &Ops,
    runpod: &Runpod,
    outside: &dyn Outside,
    buckets: &dyn Buckets,
    args: &Value,
    connection: Option<&mut super::worker::Series>,
) -> Result<Value> {
    let mut job = find_job(ops, args["job_id"].as_str().unwrap_or_default())?;
    if !job.open() {
        return Ok(job.job_summary());
    }
    let session = find_session(ops, job.text("session_id"))?;
    let mut attached = if connection.is_none() && job.detail["controller_id"].is_string() {
        super::controller::connect(ops, &session)
            .ok()
            .filter(|link| job.detail["controller_id"] == link.id)
    } else {
        None
    };
    let mut connection = connection.or(attached.as_mut());
    let pod = match session.outcome == "started" && !session.pod_gone() {
        true => live_pod(runpod, &session)?,
        false => None,
    };
    let Some(pod) = pod else {
        // The Pod is gone: the bucket says how the job ended, if it did.
        let gone = !session.open() || session.pod_gone();
        let stored = settle_from_bucket(ops, buckets, &mut job, gone)?;
        let mut result = job.job_summary();
        if let Some(stored) = stored {
            result["storage"] = stored["storage"].clone();
        }
        return Ok(result);
    };
    let dir = run_dir(session.text("session_id"));
    let run = format!("{dir}/jobs/{}", job.text("job_id"));
    let bytes = args["log_bytes"].as_i64().unwrap_or(2000).clamp(0, 16384);
    let read_job_id = job.text("job_id").to_owned();
    let read = || {
        outside
            .python(
                &pod,
                "",
                &launcher_program(&dir, &run, "--status", &format!(", '{bytes}'"), false),
            )
            .and_then(|printed| colab_jobs::launcher_line(&printed))
            .with_context(|| format!("cannot read job {} on Pod {}", read_job_id, pod.id))
    };
    let mut seen = if let Some(link) = connection.as_deref_mut() {
        ensure!(job.detail["series_id"] == link.id, "job does not belong to this series");
        let remote = super::worker::Remote {
            ops,
            runpod,
            pod: &pod,
            session: &session,
        };
        let status = remote.status(link, job.text("job_id"))?;
        job.detail["connection_seq"] = json!(link.sequence);
        status
    } else {
        if job.detail["controller_id"].is_string() {
            // Keep provenance but do not report the admission sequence as a fresh read.
            job.detail["connection_seq"] = Value::Null;
        }
        read()?
    };
    let state = seen["state"].as_str().unwrap_or_default().to_string();
    let ended = colab_jobs::ended_as(&state).map(str::to_string);
    // Ended with its outputs still on the Pod, usually for a token that ran
    // out: one fresh token, once.
    if session.detail["ssh_files"] == true {
        if ended.is_some() {
            // The bucket's output namespace is deliberately read-only to
            // this client. Publish a local result only after every hash matches.
            let cache = crate::folders::data_dir()
                .context("missing data directory")?
                .join("ssh-results")
                .join(colab_jobs::request_id());
            std::fs::create_dir_all(&cache)?;
            let folder = job.text("output_folder");
            if state == "finished" {
                let names: Vec<String> = serde_json::from_value(job.detail["outputs"].clone())?;
                let started = Instant::now();
                let mut collected = Vec::new();
                for name in names {
                    super::local::flat(&name)?;
                    // TRELLIS can validate its GLB even if no renderer is available.
                    if job.text("recipe") == "trellis2-512"
                        && matches!(name.as_str(), "preview-030.png" | "preview-210.png")
                        && seen["outputs"]
                            .as_array()
                            .is_some_and(|outputs| !outputs.iter().any(|o| o["name"] == name))
                    {
                        continue;
                    }
                    collected.push(name);
                }
                if job.detail["worker_https"] == true {
                    let remote = super::worker::Remote {
                        ops,
                        runpod,
                        pod: &pod,
                        session: &session,
                    };
                    job.detail["artifacts"] =
                        remote.collect(connection.as_deref_mut(), job.text("job_id"), &collected, &cache)?;
                    if let Some(link) = connection {
                        job.detail["connection_seq"] = json!(link.sequence);
                    }
                } else {
                    for name in &collected {
                        super::local::pull(outside, &pod, &format!("{run}/{folder}/{name}"), &cache.join(name))?;
                    }
                }
                job.detail["collection_ms"] = json!(started.elapsed().as_millis());
                job.detail["outputs"] = json!(collected);
            }
            seen["storage"] =
                json!({"state":"ok","transfer":if job.detail["worker_https"]==true {"private-https"}else{"ssh"}});
            job.detail["result_dir"] = json!(cache);
        }
    } else if ended.is_some()
        && seen["storage"]["state"] != "ok"
        && let Ok(Some(token)) = colab_jobs::storage_token(ops)
        && outside
            .python(&pod, &token, &launcher_program(&dir, &run, "--upload", "", true))
            .is_ok()
    {
        seen = read()?;
    }
    if let Some(outcome) = &ended {
        let stored = seen["storage"]["state"] == "ok";
        let mut facts = job_facts(&seen);
        facts["stored"] = json!(stored);
        job.note(ops, Some(outcome), facts)?;
    } else if state == "running" && job.outcome == "queued" {
        job.note(ops, Some("running"), json!({}))?;
    }
    let mut result = job.job_summary();
    for key in REPORTED {
        if !seen[*key].is_null() {
            result[*key] = seen[*key].clone();
        }
    }
    result["state"] = json!(job.state());
    Ok(result)
}

pub(super) fn wait_job(
    ops: &Ops,
    runpod: &Runpod,
    outside: &dyn Outside,
    buckets: &dyn Buckets,
    args: &Value,
) -> Result<Value> {
    let limit = args["timeout_s"].as_i64().unwrap_or(WAIT_S).clamp(1, MAX_WAIT_S);
    let until = Instant::now() + Duration::from_secs(limit as u64);
    let started = Instant::now();
    loop {
        let mut seen = show_job(ops, runpod, outside, buckets, args)?;
        let open = find_job(ops, args["job_id"].as_str().unwrap_or_default())?.open();
        if !open || Instant::now() >= until {
            seen["waited_s"] = json!(started.elapsed().as_secs());
            if open {
                seen["next"] = json!("still running: call wait_podjob again");
            }
            return Ok(seen);
        }
        interrupt::sleep(if cfg!(test) { pause() } else { Duration::from_secs(10) })?;
    }
}

/// Copy a job's outputs from the bucket into DIR/JOB_ID/.
pub(super) fn pull_job(ops: &Ops, buckets: &dyn Buckets, args: &Value) -> Result<Value> {
    let job = find_job(ops, args["job_id"].as_str().unwrap_or_default())?;
    let dir = args["dir"]
        .as_str()
        .filter(|s| !s.is_empty())
        .context("give dir, a folder on this machine")?;
    let folder = job.text("output_folder").to_string();
    let target = std::path::Path::new(dir).join(job.text("job_id"));
    let mut files = Vec::new();
    if job.detail["ssh_files"] == true {
        ensure!(
            job.state() == "finished" && job.detail["result_dir"].is_string(),
            "no collected results for this job; wait for completion first"
        );
        let cache = std::path::Path::new(job.text("result_dir"));
        let names: Vec<String> = serde_json::from_value(job.detail["outputs"].clone())?;
        std::fs::create_dir_all(&target)?;
        for name in names {
            super::local::flat(&name)?;
            let mut source = std::fs::File::open(cache.join(&name))?;
            let mut dest = std::fs::File::create_new(target.join(&name))?;
            let bytes = std::io::copy(&mut source, &mut dest)?;
            files.push(json!({"name":name,"bytes":bytes}));
        }
        return Ok(json!({"job_id":job.text("job_id"),"state":job.state(),"dir":target,"files":files}));
    }
    let store = buckets.at(job.text("bucket"), job.text("prefix"))?;
    for name in store.list(&folder)? {
        // Every name a listing gives back is one of the folder's plain parts.
        let Some(relative) = name.strip_prefix(&format!("{folder}/")) else {
            continue;
        };
        let path = relative.split('/').fold(target.clone(), |path, part| path.join(part));
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).with_context(|| format!("cannot create {}", parent.display()))?;
        }
        let mut file = std::fs::File::create(&path).with_context(|| format!("cannot write {}", path.display()))?;
        if store.download(&name, MOST_OUTPUT, &mut file)? {
            files.push(json!({"name": relative, "bytes": file.metadata().map(|m| m.len()).unwrap_or(0)}));
        }
    }
    let mut result = json!({"job_id": job.text("job_id"), "state": job.state(), "dir": target, "files": files});
    if files.is_empty() {
        result["next"] = json!("nothing is in the bucket for this job yet: wait_podjob, then pull again");
    }
    Ok(result)
}

/// Every session operation. `time` is how long a start may wait for its Pod.
pub fn call(ops: &Ops, tool: &str, args: &Value, time: std::time::Duration) -> Result<Value> {
    let buckets = LiveBuckets(ops);
    let work = match tool {
        "plan_podsession" | "start_podsession" => Some(spec(args)?),
        "show_podsession" | "stop_podsession" => {
            find_session(ops, args["session_id"].as_str().unwrap_or_default())?;
            None
        }
        "run_podjob" => {
            find_session(ops, args["session_id"].as_str().unwrap_or_default())?;
            None
        }
        "show_podjob" | "wait_podjob" => {
            find_job(ops, args["job_id"].as_str().unwrap_or_default())?;
            None
        }
        // Reads the bucket only.
        "pull_podjob" => return pull_job(ops, &buckets, args),
        _ => bail!("unknown session operation"),
    };
    let runpod = Runpod::new(&ops.settings)?;
    let outside = Live { ops, runpod: &runpod };
    let swept = sweep(ops, &runpod, &buckets)?;
    let mut result = match (tool, &work) {
        ("plan_podsession", Some(spec)) => plan(ops, &runpod, &outside, spec),
        ("start_podsession", Some(spec)) => start(ops, &runpod, &outside, spec, time),
        ("show_podsession", _) => show(ops, &runpod, &outside, &buckets, args),
        ("stop_podsession", _) => stop(ops, &runpod, &buckets, args),
        ("run_podjob", _) => run_job(ops, &runpod, &outside, &buckets, args),
        ("show_podjob", _) => show_job(ops, &runpod, &outside, &buckets, args),
        ("wait_podjob", _) => wait_job(ops, &runpod, &outside, &buckets, args),
        _ => Err(anyhow!("unknown session operation")),
    }?;
    if !swept.is_empty() {
        result["ended_overdue"] = json!(swept);
    }
    Ok(result)
}

// A staged object is only a source of bytes. Check the recipe pin before
// billing, then recheck when a later show resumes a booting session.
fn weight_path(file: &crate::recipe::Fetch) -> Result<std::path::PathBuf> {
    let root = crate::folders::data_dir()
        .context("missing data directory")?
        .join("ssh-weights");
    std::fs::create_dir_all(&root)?;
    let key = file
        .sha256
        .as_ref()
        .or(file.blob.as_ref())
        .context("missing weight pin")?;
    ensure!(key.bytes().all(|b| b.is_ascii_hexdigit()), "invalid weight pin");
    Ok(root.join(key))
}

fn verify_weight(path: &std::path::PathBuf, file: &crate::recipe::Fetch) -> Result<(u64, String)> {
    let (size, sha, blob) = crate::inputs::digests(path, file.blob.is_some())?;
    ensure!(
        file.sha256.as_ref().is_none_or(|pin| pin == &sha) && file.blob == blob,
        "staged weight failed its pin"
    );
    Ok((size, sha))
}

pub(super) fn cache_weight(store: &dyn Store, file: &crate::recipe::Fetch) -> Result<()> {
    let path = weight_path(file)?;
    if path.is_file() {
        return verify_weight(&path, file).map(|_| ());
    }
    let part = path.with_extension(colab_jobs::request_id());
    let save = || -> Result<()> {
        let mut target = std::fs::File::create_new(&part)?;
        ensure!(
            store.download(&format!("inputs/{}", file.input), 64 << 30, &mut target)?,
            "staged weight missing"
        );
        drop(target);
        verify_weight(&part, file)?;
        std::fs::rename(&part, &path)?;
        Ok(())
    };
    let result = save();
    if result.is_err() {
        let _ = std::fs::remove_file(part);
    }
    result
}

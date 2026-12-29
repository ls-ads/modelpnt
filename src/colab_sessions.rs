//! A Colab session: one GPU runtime kept for a bounded time, with a queue
//! that detached runs are submitted to, so the environment the first run
//! builds is still on the disk for the next.
//!
//! "Session" here is modelpnt's: a runtime with an owner, a purpose, an
//! idle window and a hard lifetime, named `s-` and twelve hex digits. The
//! ledger also records a `session` for every run, which is Colab's own
//! word for a kernel on a runtime.
//!
//! A session is not a server. Nothing listens on the runtime: a run reaches
//! it as any detached run does, through Colab's API and the bucket, and is
//! queued by a file. A supervisor inside the runtime (`colab_session.py`)
//! starts queued runs in order: one at a time, or up to `slots` at once
//! when the GPU memory each declares fits on the card together.
//!
//! The runtime exists only while it has work, or inside the idle window,
//! and never past its lifetime. Three things hold that:
//!
//! 1. The supervisor ends the session when nothing has been queued or
//!    running for `idle_s`, or at the lifetime, and asks Colab to take the
//!    runtime back. Before a first run is queued the window starts
//!    `first_job_grace_s` late, and no later.
//! 2. Every later Colab operation releases the runtime of a session that is
//!    past its lifetime, whose supervisor has ended it or has died (`sweep`).
//! 3. `stop_session` releases it at once.
//!
//! Nothing here, and nothing in the supervisor, makes activity to hold a
//! runtime: reading a session's status does not restart its idle window,
//! and a runtime Colab takes back is not replaced.
use crate::{
    colab::Colab,
    colab_jobs::{self, Job, Run},
    inputs,
    ledger::{now, rfc3339},
    ops::Ops,
};
use anyhow::{Context, Result, bail, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::time::Duration;

/// Default for new sessions and for A100-only recipe pipelines.
pub(crate) const ACCELERATOR: &str = "A100";
/// The longest a session's runtime may exist. (table: `max_life_s`)
pub const MAX_LIFE_S: i64 = 43_200;
pub const MIN_LIFE_S: i64 = 600;
/// How long an empty queue keeps the runtime. (table: `idle_s`)
pub const IDLE_S: i64 = 600;
pub const MIN_IDLE_S: i64 = 60;
pub const MAX_IDLE_S: i64 = 3600;
/// The most runs that may share the card. (table: `slots`)
pub const MAX_SLOTS: i64 = 8;
/// How long the idle window waits for a first run. (table: `first_job_grace_s`)
pub const GRACE_S: i64 = 300;
pub const MAX_GRACE_S: i64 = 1800;
/// A run is not queued on a session with less than this left to live.
const LEAST_LEFT_S: f64 = 120.0;

const SUPERVISOR: (&str, &str) = ("modelpnt_session.py", include_str!("colab_session.py"));

/// What no run has shown yet, said wherever a release is promised.
pub(crate) const SELF_RELEASE_UNVERIFIED: &str = "UNVERIFIED beyond one observation (a session's runtime was gone at \
    its idle deadline with no delete recorded): that a runtime made through Colab's API can give itself back from \
    inside (the request google.colab.runtime.unassign() makes). If it cannot, the runtime stays until the next \
    Colab operation releases it, or Colab reclaims it.";

pub(crate) fn session_name(id: &str) -> bool {
    id.strip_prefix("s-")
        .is_some_and(|hex| hex.len() == 12 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
}

fn session_dir(session_id: &str) -> String {
    format!("{}/sessions/{session_id}", colab_jobs::RUN_ROOT)
}

/// What a session is asked to be, checked before anything is allocated.
struct Spec {
    accelerator: String,
    max_life_s: i64,
    idle_s: i64,
    slots: i64,
    first_job_grace_s: i64,
    highmem: bool,
    purpose: String,
}

fn spec(args: &Value) -> Result<Spec> {
    let accelerator = args["accelerator"].as_str().unwrap_or(ACCELERATOR);
    ensure!(
        crate::table::SESSION_ACCELERATORS.contains(&accelerator),
        "unsupported session accelerator"
    );
    ensure!(
        accelerator == ACCELERATOR || args["highmem"] != true,
        "{accelerator} requires standard host memory"
    );
    let max_life_s = args["max_life_s"]
        .as_i64()
        .context("a session needs max_life_s, the hard limit on how long its runtime exists")?;
    ensure!(
        (MIN_LIFE_S..=MAX_LIFE_S).contains(&max_life_s),
        "max_life_s is {MIN_LIFE_S} to {MAX_LIFE_S}"
    );
    let idle_s = args["idle_s"].as_i64().unwrap_or(IDLE_S);
    ensure!(
        (MIN_IDLE_S..=MAX_IDLE_S).contains(&idle_s),
        "idle_s is {MIN_IDLE_S} to {MAX_IDLE_S}"
    );
    let slots = args["slots"].as_i64().unwrap_or(1);
    ensure!((1..=MAX_SLOTS).contains(&slots), "slots is 1 to {MAX_SLOTS}");
    let first_job_grace_s = args["first_job_grace_s"].as_i64().unwrap_or(GRACE_S);
    ensure!(
        (0..=MAX_GRACE_S).contains(&first_job_grace_s),
        "first_job_grace_s is 0 to {MAX_GRACE_S}"
    );
    let purpose = args["purpose"].as_str().unwrap_or_default().to_string();
    ensure!(
        purpose.len() <= 80
            && purpose
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b" ._-/".contains(&b)),
        "purpose is at most 80 letters, digits, spaces and ._-/"
    );
    Ok(Spec {
        accelerator: accelerator.into(),
        max_life_s,
        idle_s,
        slots,
        first_job_grace_s,
        highmem: args["highmem"] == true,
        purpose,
    })
}

impl Spec {
    fn runtime(&self) -> Value {
        let shape = if self.highmem {
            "SHAPE_HIGHMEM"
        } else {
            "SHAPE_STANDARD"
        };
        json!({"variant":"VARIANT_GPU","accelerator":self.accelerator,"shape":shape})
    }

    /// What `start_session` would do, and what it costs. Offline.
    fn plan(&self) -> Value {
        json!({
            "runtimeSpec": self.runtime(), "accelerator": self.accelerator,
            "max_life_s": self.max_life_s, "idle_s": self.idle_s, "purpose": self.purpose,
            "slots": self.slots, "first_job_grace_s": self.first_job_grace_s,
            "sharing": if self.slots == 1 {
                "one run at a time".to_string()
            } else {
                format!(
                    "up to {} runs at once on the one card, which Colab hands out with 40 GB or 80 GB: a run \
                     starts beside others only when the GPU memory it declares fits in the card's total less what \
                     the running ones declared and a 2 GB margin, and in what is free at that moment. A run marked \
                     exclusive or declaring nothing runs alone, two runs of one recipe never overlap, and a run \
                     passed over three times by later ones is passed over no more",
                    self.slots
                )
            },
            "billing": format!(
                "personal Colab compute units, consumed for the whole time the runtime is up, idle time included: \
                 at most {} s. Nothing reads the remaining balance.", self.max_life_s),
            "release": [
                format!(
                    "its supervisor gives the runtime back when nothing has been queued or running for {} s; until \
                     a first run is queued that window starts {} s after the session did",
                    self.idle_s, self.first_job_grace_s
                ),
                format!("and at the latest {} s after start_session, whatever is queued or running", self.max_life_s),
                "every later Colab operation releases a session past its lifetime, or one that has ended or died",
                "stop_session releases it at once",
            ],
            "keep_alive": "none: reading status does not restart the idle window, and a runtime Colab takes back \
                           is not replaced",
            "unverified": [SELF_RELEASE_UNVERIFIED],
            "next": "start_session with the same arguments and confirm; then run_colab with session_id",
        })
    }
}

/// One session as the ledger knows it: its first record, and the outcome
/// of its last.
pub(crate) struct Session {
    detail: Value,
    outcome: String,
    time: f64,
}

impl Session {
    fn text(&self, key: &str) -> &str {
        self.detail[key].as_str().unwrap_or_default()
    }

    fn id(&self) -> &str {
        self.text("session_id")
    }

    fn stop_at(&self) -> f64 {
        self.detail["stop_at_unix"].as_f64().unwrap_or(0.0)
    }

    /// `running` means only that no end was recorded.
    fn state(&self) -> &str {
        match self.outcome.as_str() {
            "started" => "running",
            other => other,
        }
    }

    fn live(&self) -> bool {
        self.outcome == "started"
    }

    fn summary(&self) -> Value {
        json!({
            "session_id": self.id(), "runtime": self.text("runtime"), "state": self.state(),
            "started": rfc3339(self.time), "stop_at": self.detail["stop_at"],
            "overdue": self.live() && now() > self.stop_at(),
            "max_life_s": self.detail["max_life_s"], "idle_s": self.detail["idle_s"],
            "slots": self.detail["slots"].as_i64().unwrap_or(1),
            "accelerator": self.detail["runtimeSpec"]["accelerator"], "purpose": self.detail["purpose"],
            "started_by": self.detail["started_by"], "self_release": self.detail["self_release"],
        })
    }
}

fn ledger_sessions(ops: &Ops) -> Result<Vec<Session>> {
    let mut sessions: Vec<Session> = Vec::new();
    for (time, outcome, detail) in ops.ledger.session_events()? {
        match sessions
            .iter_mut()
            .find(|s| s.detail["session_id"] == detail["session_id"])
        {
            Some(session) => session.outcome = outcome,
            None if outcome == "started" => sessions.push(Session { detail, outcome, time }),
            None => {}
        }
    }
    Ok(sessions)
}

fn find(ops: &Ops, session_id: &str) -> Result<Session> {
    ledger_sessions(ops)?
        .into_iter()
        .find(|s| s.id() == session_id)
        .with_context(|| format!("there is no Colab session `{session_id}` in this ledger: see session list"))
}

/// Bind code jobs to the recorded GPU. A recipe can run only on a card it
/// explicitly supports. Do this before staging inputs or requesting renewal.
pub(crate) fn bind_job(ops: &Ops, job: &mut Job, explicit: bool) -> Result<()> {
    let Some(id) = job.session_id.as_deref() else {
        return Ok(());
    };
    let session = find(ops, id)?;
    let gpu = session.detail["runtimeSpec"]["accelerator"]
        .as_str()
        .context("missing session accelerator")?;
    ensure!(
        crate::table::SESSION_ACCELERATORS.contains(&gpu),
        "unsupported session accelerator"
    );
    ensure!(
        (!explicit && job.recipe.is_none()) || job.accelerators.iter().any(|g| g == gpu),
        "session {id} has {gpu}, incompatible with this request"
    );
    let highmem = session.detail["highmem"] == true;
    ensure!(highmem || !job.highmem, "session {id} was started without highmem");
    job.highmem = highmem;
    job.accelerators = vec![gpu.to_string()];
    Ok(())
}

/// The session on a runtime, if it has not ended.
pub(crate) fn on_runtime(ops: &Ops, runtime: &str) -> Result<Option<Session>> {
    Ok(ledger_sessions(ops)?
        .into_iter()
        .find(|s| s.live() && s.text("runtime") == runtime))
}

/// Sessions with no end recorded, for `status_colab`.
pub(crate) fn live_sessions(ops: &Ops) -> Result<Vec<Value>> {
    Ok(ledger_sessions(ops)?
        .iter()
        .filter(|s| s.live())
        .map(Session::summary)
        .collect())
}

/// Record how a session ended, once.
pub(crate) fn end(ops: &Ops, session: &Session, outcome: &str) -> Result<()> {
    if session.live() {
        ops.ledger
            .record(&ops.actor, None, "start_session", outcome, session.detail.clone())?;
    }
    Ok(())
}

/// The session's runs that have no end recorded.
fn open_runs(ops: &Ops, session: &Session) -> Result<Vec<Run>> {
    Ok(colab_jobs::ledger_runs(ops)?
        .into_iter()
        .filter(|run| run.outcome == "started" && run.detail["session_id"] == session.id())
        .collect())
}

/// A session's plan needs neither the network nor a quota project.
pub(crate) fn offline(tool: &str, args: &Value) -> Result<Option<Value>> {
    Ok(match tool {
        "plan_session" => Some(json!({"dry_run": true, "plan": spec(args)?.plan()})),
        _ => None,
    })
}

/// Every session in the ledger, newest first. No provider call.
pub fn sessions(ops: &Ops) -> Result<Vec<Value>> {
    Ok(ledger_sessions(ops)?.iter().rev().map(Session::summary).collect())
}

/// Refuse what can be refused before the network is asked anything.
pub(crate) fn check(ops: &Ops, tool: &str, args: &Value) -> Result<()> {
    match tool {
        "start_session" => {
            ensure!(args["confirm"] == true, "confirm the session: it spends compute units");
            spec(args)?;
        }
        "stop_session" => {
            ensure!(args["confirm"] == true, "confirm termination");
            find(ops, args["session_id"].as_str().unwrap_or_default())?;
        }
        _ => {
            find(ops, args["session_id"].as_str().unwrap_or_default())?;
        }
    }
    Ok(())
}

/// The Python that asks a session's supervisor to end one run: unqueued if
/// it is still waiting, stopped by its launcher if it is running.
pub(crate) fn cancel_cell(session_id: &str, colab_id: &str) -> String {
    let dir = session_dir(session_id);
    format!(
        "import subprocess, sys\n\
         print(subprocess.run([sys.executable, '{dir}/{}', '{dir}', '--cancel', '{}'], \
         capture_output=True, text=True, timeout=120).stdout)\n",
        SUPERVISOR.0,
        colab_jobs::run_dir(colab_id)
    )
}

/// The Python that asks a session's supervisor something in one short call.
pub(crate) fn ask(session_id: &str, mode: &str, with_token: bool) -> String {
    let dir = session_dir(session_id);
    let input = if with_token {
        "input=globals().pop('_mp_token', '') + '\\n', "
    } else {
        ""
    };
    format!(
        "import subprocess, sys\n\
         print(subprocess.run([sys.executable, '{dir}/{}', '{dir}', '{mode}'], \
         {input}capture_output=True, text=True, timeout=120).stdout)\n",
        SUPERVISOR.0
    )
}

fn pack(files: &[(String, String)]) -> String {
    let map: serde_json::Map<String, Value> = files.iter().map(|(name, text)| (name.clone(), json!(text))).collect();
    STANDARD.encode(Value::Object(map).to_string())
}

/// The Python that writes a folder's files, unless the file `done` is
/// already there: the cell can then be sent again without disturbing what
/// the first sending started. `folder` is a variable name.
fn lay_out(folder: &str, path: &str, done: &str, files: &[(String, String)]) -> String {
    format!(
        "import base64, json, os, subprocess, sys, time\n\
         {folder} = '{path}'\n\
         if not os.path.exists(os.path.join({folder}, '{done}')):\n\
         \x20   os.makedirs({folder}, exist_ok=True)\n\
         \x20   for _mp_name, _mp_text in json.loads(base64.b64decode('{}')).items():\n\
         \x20       with open(os.path.join({folder}, _mp_name), 'w', encoding='utf-8', newline='') as _mp_file:\n\
         \x20           _mp_file.write(_mp_text)\n",
        pack(files)
    )
}

/// The Python that lays out a session's folder and starts its supervisor
/// detached, then says whether it came up and whether this runtime has the
/// address a runtime gives itself back through.
fn start_cell(session_id: &str, files: &[(String, String)]) -> String {
    lay_out("_mp_dir", &session_dir(session_id), "status.json", files)
        + &format!(
            "_mp_child = subprocess.Popen(\n\
             \x20   [sys.executable, os.path.join(_mp_dir, '{}'), _mp_dir], stdin=subprocess.PIPE,\n\
             \x20   stdout=open(os.path.join(_mp_dir, 'supervisor.log'), 'ab'), stderr=subprocess.STDOUT,\n\
             \x20   start_new_session=True)\n\
             _mp_child.stdin.write(b'\\n')\n\
             _mp_child.stdin.close()\n\
             for _mp_turn in range(100):\n\
             \x20   if os.path.exists(os.path.join(_mp_dir, 'status.json')): break\n\
             \x20   time.sleep(0.1)\n\
             print(json.dumps({{'supervisor_pid': _mp_child.pid,\n\
             \x20   'ready': os.path.exists(os.path.join(_mp_dir, 'status.json')),\n\
             \x20   'release_address': bool(os.environ.get('TBE_RUNTIME_ADDR'))}}))\n",
            SUPERVISOR.0
        )
}

/// The Python that lays out a run's folder and puts it in the session's
/// queue. The token set by the call before goes to the supervisor through
/// its pipe and is forgotten by the kernel. Sent twice it queues the run
/// once: the folder is left alone once it is queued, and so is the queue.
fn submit_cell(session_id: &str, run: &str, files: &[(String, String)]) -> String {
    let dir = session_dir(session_id);
    lay_out("_mp_run", run, "queued.json", files)
        + &format!(
            "print(subprocess.run([sys.executable, '{dir}/{}', '{dir}', '--enqueue', _mp_run],\n\
             \x20   input=globals().pop('_mp_token', '') + '\\n', capture_output=True, text=True, timeout=120).stdout)\n",
            SUPERVISOR.0
        )
}

/// What the supervisor is known to report: only these reach a caller.
const REPORTED: &[&str] = &[
    "current",
    "queued",
    "waiting",
    "slots",
    "gpu",
    "vram_declared_gb",
    "vram_margin_gb",
    "done",
    "reason",
    "life_remaining_s",
    "idle_remaining_s",
    "token_age_s",
    "release",
];

/// Ask the supervisor for its status on the kernel the session started
/// with, or a new one if that kernel is gone.
fn status(client: &dyn Colab, session: &Session) -> Result<Value> {
    let read =
        |kernel: &str| colab_jobs::launcher_reply(&client.execute(kernel, &ask(session.id(), "--status", false))?);
    read(session.text("session")).or_else(|_| read(&client.create_session(session.text("runtime"), "")?))
}

/// What a sweep released, and what it could not.
#[derive(Default)]
pub(crate) struct Swept {
    ended: Vec<Value>,
    failed: Vec<Value>,
}

impl Swept {
    /// Say so in the operation's own answer.
    pub(crate) fn note(self, result: &mut Value) {
        if !result.is_object() {
            return;
        }
        if !self.ended.is_empty() {
            result["released_overdue"] = json!(self.ended);
        }
        if !self.failed.is_empty() {
            result["release_failed"] = json!(self.failed);
        }
    }

    fn release(&mut self, client: &dyn Colab, live: &mut Vec<Value>, runtime: &str, why: &str) -> bool {
        let done = colab_jobs::owned(runtime) && colab_jobs::release(client, runtime).is_ok();
        if done {
            live.retain(|r| r["name"] != runtime);
            self.ended.push(json!({"runtime": runtime, "why": why}));
        } else {
            self.failed.push(json!({"runtime": runtime, "why": why,
                "next": "the runtime may still bill: stop_colab it, and check status_colab"}));
        }
        done
    }
}

/// Release every runtime that should no longer exist: a detached run's
/// past its stop time, and a session's past its lifetime, ended by its
/// supervisor or left by a supervisor that died. A session whose runtime
/// is already gone is closed in the ledger. Only the end each was created
/// with is carried out, so this asks for no power.
pub(crate) fn sweep(ops: &Ops, client: &dyn Colab, live: &mut Vec<Value>) -> Result<Swept> {
    let mut swept = Swept::default();
    let present = |live: &Vec<Value>, name: &str| live.iter().any(|r| r["name"] == name);
    for session in ledger_sessions(ops)?.into_iter().filter(Session::live) {
        let runtime = session.text("runtime").to_string();
        let overdue = now() > session.stop_at();
        if !present(live, &runtime) {
            // Given back by its supervisor, or taken back by Colab: from
            // here the two cannot be told apart.
            close(
                ops,
                &session,
                if overdue { "expired" } else { "released" },
                "interrupted",
            )?;
            continue;
        }
        if overdue {
            if swept.release(client, live, &runtime, "the session is past its lifetime") {
                close(ops, &session, "expired", "deadline")?;
            }
            continue;
        }
        // Alive and within its lifetime: the supervisor says whether the
        // session is over. A status that cannot be read changes nothing.
        let Ok(seen) = status(client, &session) else { continue };
        let (why, outcome) = match (seen["state"].as_str(), seen["reason"].as_str()) {
            (Some("released"), Some("lifetime")) => ("the session reached its lifetime", "expired"),
            (Some("released"), _) => ("the session's idle window ended", "idle"),
            (Some("interrupted" | "missing"), _) => ("the session's supervisor is gone", "interrupted"),
            _ => continue,
        };
        if swept.release(client, live, &runtime, why) {
            close(ops, &session, outcome, "interrupted")?;
        }
    }
    for run in colab_jobs::ledger_runs(ops)? {
        let runtime = run.text("runtime").to_string();
        if run.in_session() || !run.overdue() || !present(live, &runtime) {
            continue;
        }
        if swept.release(client, live, &runtime, "the run is past its stop time") {
            // The launcher's own word if it reached the bucket; otherwise
            // the run was stopped at its time.
            if colab_jobs::close_gone(ops, &run, "deadline")?.is_none() {
                colab_jobs::end_run(ops, &run, "deadline")?;
            }
        }
    }
    Ok(swept)
}

/// Close a session and its runs once its runtime is gone. Each run ended
/// as its launcher last wrote to the bucket; `otherwise` is recorded for a
/// run that left nothing there. A run whose bucket cannot be read now is
/// left open, and `show_colab` settles it later.
fn close(ops: &Ops, session: &Session, outcome: &str, otherwise: &str) -> Result<()> {
    for run in open_runs(ops, session)? {
        colab_jobs::close_gone(ops, &run, otherwise)?;
    }
    end(ops, session, outcome)
}

/// `start_session`, `show_session` and `stop_session`, after the sweep.
pub(crate) fn call(ops: &Ops, client: &dyn Colab, tool: &str, args: &Value, live: &[Value]) -> Result<Value> {
    if tool == "start_session" {
        let session = start(ops, client, &spec(args)?, live)?;
        let mut result = session.summary();
        result["billing"] = json!("compute units are consumed until the runtime is released, idle time included");
        result["next"] = json!("run_colab with this session_id queues a run; show_session reads the queue");
        return Ok(result);
    }
    let session = find(ops, args["session_id"].as_str().unwrap_or_default())?;
    let runtime = session.text("runtime");
    let present = live.iter().any(|r| r["name"] == runtime);
    if tool == "stop_session" {
        if !session.live() || !present {
            // Already ended, here or by the sweep: nothing to stop.
            let ended = find(ops, session.id())?;
            if ended.live() {
                close(ops, &ended, "released", "interrupted")?;
            }
            let mut result = find(ops, session.id())?.summary();
            result["deleted"] = json!(false);
            return Ok(result);
        }
        ops.ledger.record(
            &ops.actor,
            None,
            "stop_session",
            "requested",
            json!({"runtime": runtime}),
        )?;
        colab_jobs::release(client, runtime)?;
        for run in open_runs(ops, &session)? {
            colab_jobs::end_run(ops, &run, "stopped")?;
        }
        end(ops, &session, "stopped")?;
        let result = json!({"session_id": session.id(), "runtime": runtime, "deleted": true, "state": "stopped"});
        ops.ledger
            .record(&ops.actor, None, "stop_session", "ok", result.clone())?;
        return Ok(result);
    }
    // show_session
    let mut result = session.summary();
    result["runtime_present"] = json!(session.live() && present);
    result["runs"] = json!(
        colab_jobs::ledger_runs(ops)?
            .iter()
            .filter(|run| run.detail["session_id"] == session.id())
            .map(|run| json!({"colab_id": run.text("colab_id"), "state": run.state(), "prefix": run.detail["prefix"]}))
            .collect::<Vec<_>>()
    );
    if !session.live() || !present {
        return Ok(result);
    }
    if args["upload"] == true {
        // A queue can outlast a token: this brings the supervisor a fresh one.
        let token =
            colab_jobs::storage_token(ops)?.context("configure MODELPNT_STORAGE_TOKEN to send a fresh token")?;
        let kernel = session.text("session");
        colab_jobs::give_token(client, kernel, &token)?;
        let reply = colab_jobs::launcher_reply(&client.execute(kernel, &ask(session.id(), "--token", true))?)?;
        result["token_delivered"] = json!(reply["delivered"] == true);
    }
    let seen = status(client, &session)
        .with_context(|| format!("cannot read session {} on {runtime}: check colab status", session.id()))?;
    // The supervisor's word for what the runtime is doing: idle, busy or
    // waiting for a token. The ledger's `running` says only that it is up.
    result["activity"] = seen["state"].clone();
    for key in REPORTED {
        if !seen[*key].is_null() {
            result[*key] = seen[*key].clone();
        }
    }
    Ok(result)
}

/// Allocate the session's runtime and start its supervisor. The runtime is
/// released again unless the supervisor is seen to be up.
fn start(ops: &Ops, client: &dyn Colab, spec: &Spec, live: &[Value]) -> Result<Session> {
    if let Some(other) = ledger_sessions(ops)?.iter().find(|s| s.live()) {
        bail!(
            "session {} is still up until {}: queue runs on it, or stop_session it first",
            other.id(),
            other.text("stop_at")
        );
    }
    let subscription = client.subscription()?;
    ensure!(
        matches!(
            subscription["tier"].as_str(),
            Some("SUBSCRIPTION_TIER_PRO" | "SUBSCRIPTION_TIER_PRO_PLUS")
        ),
        "expected personal Colab Pro or Pro+"
    );
    let runtime_spec = spec.runtime();
    ensure!(
        client.eligible_specs()?.contains(&runtime_spec),
        "this account cannot have an {} now, and a session is not started on anything else",
        spec.accelerator
    );
    let id = colab_jobs::request_id();
    let short = format!("modelpnt-{}", id.replace('-', ""));
    let name = format!("runtimes/{short}");
    ensure!(live.iter().all(|r| r["name"] != name), "runtime name collision");
    let session_id = format!("s-{}", &short[9..21]);
    // The lifetime counts from the request, so allocation and setup come
    // out of it and never extend it.
    let stop_at = now() + spec.max_life_s as f64;
    let mut detail = json!({
        "session_id": session_id, "runtime": name, "runtimeSpec": runtime_spec, "request_id": id,
        "max_life_s": spec.max_life_s, "idle_s": spec.idle_s, "highmem": spec.highmem,
        "slots": spec.slots, "first_job_grace_s": spec.first_job_grace_s,
        "stop_at_unix": stop_at.floor(), "stop_at": rfc3339(stop_at),
        "purpose": spec.purpose, "started_by": ops.actor,
    });
    colab_jobs::check_interrupt()?;
    ops.ledger.claim_session(&ops.actor, &detail)?;
    // As for a run: the server may allocate even if the response is lost,
    // so this one name is reconciled and nothing else is created or borrowed.
    let runtime = match client.create_runtime(&short, &runtime_spec, &id) {
        Ok(runtime) => runtime,
        Err(error) => match crate::colab::reconcile_creation(client.runtimes(), &name, error) {
            Ok(runtime) => runtime,
            Err(error) => {
                ops.ledger
                    .record(&ops.actor, None, "start_session", "unconfirmed", detail)?;
                return Err(error);
            }
        },
    };
    let mut lease = colab_jobs::Lease {
        client,
        name: &name,
        active: true,
    };
    let started = (|| -> Result<(String, String, bool)> {
        ensure!(
            runtime["name"] == name && runtime["runtimeSpec"] == runtime_spec,
            "allocated Colab spec did not match"
        );
        let (kernel, device) = colab_jobs::open(client, &name, &spec.accelerator)?;
        let info = json!({
            "session_id": session_id, "runtime": name, "purpose": spec.purpose, "started_by": ops.actor,
            "idle_s": spec.idle_s, "max_life_s": spec.max_life_s, "stop_at_unix": stop_at.floor(),
            "stop_at": rfc3339(stop_at), "slots": spec.slots, "first_job_grace_s": spec.first_job_grace_s,
        });
        let files = vec![
            ("launcher.py".to_string(), colab_jobs::LAUNCHER.to_string()),
            (SUPERVISOR.0.to_string(), SUPERVISOR.1.to_string()),
            ("session.json".to_string(), info.to_string()),
        ];
        let reply =
            colab_jobs::launcher_reply(&colab_jobs::upload(client, &kernel, &start_cell(&session_id, &files))?)?;
        ensure!(
            reply["supervisor_pid"].is_number() && reply["ready"] == true,
            "the session's supervisor did not start"
        );
        Ok((kernel, device, reply["release_address"] == true))
    })();
    match started {
        Ok((kernel, device, address)) => {
            detail["session"] = json!(kernel);
            detail["device"] = json!(device);
            detail["self_release"] = json!(if address {
                "the runtime has a management address; unverified until a session is seen to end itself"
            } else {
                "unavailable: this runtime has no management address, so only a later Colab operation or \
                 stop_session releases it"
            });
            ops.ledger
                .record(&ops.actor, None, "start_session", "started", detail.clone())?;
            lease.active = false;
            Ok(Session {
                detail,
                outcome: "started".into(),
                time: now(),
            })
        }
        Err(error) => {
            let cleanup = colab_jobs::release(client, &name);
            lease.active = false;
            let outcome = if cleanup.is_err() { "cleanup_failed" } else { "failed" };
            ops.ledger.record(&ops.actor, None, "start_session", outcome, detail)?;
            cleanup?;
            Err(error)
        }
    }
}

/// Queue a detached run on a session's runtime. Nothing is allocated for
/// it: a session that has ended refuses the run, unless the caller asked
/// for a new session like it with `renew`.
pub(crate) fn submit(
    ops: &Ops,
    client: &dyn Colab,
    job: Job,
    survey: Option<inputs::Survey>,
    time: Duration,
    live: &[Value],
) -> Result<Value> {
    let asked = job.session_id.as_deref().unwrap_or_default();
    let mut session = find(ops, asked)?;
    let present = live.iter().any(|r| r["name"] == session.text("runtime"));
    ensure!(
        job.renew || (session.live() && present),
        "session {asked} has ended ({}): nothing was allocated. Start one with start_session, or pass renew to \
         start a new session with the same lifetime and idle window and queue this run on it",
        if session.live() { "released" } else { session.state() }
    );
    let highmem = session.detail["highmem"] == true;
    let gpu = session.detail["runtimeSpec"]["accelerator"]
        .as_str()
        .context("missing session accelerator")?;
    ensure!(
        job.accelerators.iter().any(|g| g == gpu) && crate::table::SESSION_ACCELERATORS.contains(&gpu),
        "this job does not support the session GPU {gpu}"
    );
    ensure!(
        highmem || !job.highmem,
        "this work needs extra host memory and session {asked} was started without highmem"
    );
    // A bucket's token is needed now, before anything is queued or paid for.
    let token = match &job.bucket {
        Some(_) => {
            Some(colab_jobs::storage_token(ops)?.context("configure COLAB_STORAGE_TOKEN for this bucket first")?)
        }
        None => None,
    };
    let claim = job.digest();
    if let Some(same) = colab_jobs::ledger_runs(ops)?
        .iter()
        .find(|run| run.outcome == "started" && run.detail["claim"] == claim && run.in_session())
    {
        bail!(
            "the same work is already queued or running as {}: show_colab it first",
            same.text("colab_id")
        );
    }
    // Stage what the bucket does not hold verified, as for any recipe run.
    let mut staged = Value::Null;
    if let Some(survey) = survey.as_ref().filter(|survey| survey.pending()) {
        staged = inputs::stage(ops, survey, &inputs::Budget::time(time))?;
        if staged["done"] != true {
            return Ok(json!({
                "staged": false, "state": "staging", "inputs": staged, "session_id": asked,
                "next": "nothing was queued: call run_colab again with the same arguments; staging resumes and \
                         the run is queued once every input is verified",
            }));
        }
    }
    let mut renewed = None;
    if !(session.live() && present) {
        // Asked for by `renew`: a new runtime, with the limits the person
        // gave the old one.
        if session.live() {
            close(ops, &session, "released", "interrupted")?;
        }
        let like = Spec {
            accelerator: gpu.to_string(),
            max_life_s: session.detail["max_life_s"].as_i64().unwrap_or(MIN_LIFE_S),
            idle_s: session.detail["idle_s"].as_i64().unwrap_or(IDLE_S),
            slots: session.detail["slots"].as_i64().unwrap_or(1),
            first_job_grace_s: session.detail["first_job_grace_s"].as_i64().unwrap_or(GRACE_S),
            highmem,
            purpose: session.text("purpose").to_string(),
        };
        renewed = Some(asked.to_string());
        session = start(ops, client, &like, live)?;
    }
    let left = session.stop_at() - now();
    ensure!(
        left >= LEAST_LEFT_S,
        "session {} ends in {} s: too little for a run. Start another with start_session",
        session.id(),
        left.max(0.0) as i64
    );
    let colab_id = run_name(ops, &session, &claim)?;
    let job = Job {
        session_id: Some(session.id().to_string()),
        ..job
    };
    // A queued run's allowance counts from its own start, on the runtime's
    // clock; the latest it can run to is the session's own stop time.
    let files = job.files(&colab_id, session.stop_at());
    let cell = submit_cell(session.id(), &colab_jobs::run_dir(&colab_id), &files);
    let runtime = session.text("runtime").to_string();
    // Each run is queued through a kernel of its own, which `show_colab`
    // then reads it through. A kernel runs one cell at a time, so on a
    // shared one this call would wait behind another run's upload or
    // status read; and nothing in the cell waits for the supervisor. If it
    // is not seen to answer it is sent once more: sent twice, it queues the
    // run once.
    let queue = || -> Result<(String, Value)> {
        let kernel = client.create_session(&runtime, "").or_else(|_| {
            client
                .execute(session.text("session"), "pass")
                .map(|_| session.text("session").to_string())
        })?;
        if let Some(token) = &token {
            colab_jobs::give_token(client, &kernel, token)?;
        }
        let reply = colab_jobs::launcher_reply(&colab_jobs::upload(client, &kernel, &cell)?)?;
        Ok((kernel, reply))
    };
    let (kernel, reply) = queue().or_else(|_| queue()).with_context(|| {
        format!(
            "session {} on {runtime} did not confirm run {colab_id}, and nothing was recorded. The same call \
             again is safe: it queues the run once, whether or not this one arrived",
            session.id()
        )
    })?;
    ensure!(
        reply["queued"] == true,
        "session {} has ended on its runtime and took no run: nothing was queued. The next Colab operation \
         releases it; start another with start_session",
        session.id()
    );
    let detail = json!({
        "colab_id": colab_id, "session_id": session.id(), "runtime": runtime, "session": kernel,
        "runtimeSpec": session.detail["runtimeSpec"], "request_id": colab_jobs::request_id(), "claim": claim,
        "max_run_s": job.max_run_s, "stop_at_unix": session.stop_at(), "stop_at": session.detail["stop_at"],
        "bucket": job.bucket, "prefix": job.prefix, "output_folder": job.output_folder(),
        "recipe": job.recipe.as_ref().map(|r| r.name.as_str()),
        "output_use": job.recipe.as_ref().map(|r| r.output_use.as_str()),
        "vram_gb": job.vram_gb, "exclusive": job.exclusive,
    });
    ops.ledger.record(&ops.actor, None, "run_colab", "started", detail)?;
    Ok(json!({
        "colab_id": colab_id, "session_id": session.id(), "renewed_from": renewed, "runtime": runtime,
        "detached": true, "state": "queued", "queue_position": reply["queue_position"],
        "vram_gb": job.vram_gb, "exclusive": job.exclusive,
        "already_queued": reply["already"] == true,
        "max_run_s": job.max_run_s, "session_stop_at": session.detail["stop_at"],
        "output_folder": job.output_folder(), "inputs": staged,
        "next": "show_colab reads this run; show_session reads the queue. The session gives its runtime back \
                 when the queue has been empty for its idle window, and at its lifetime",
    }))
}

/// The id of the run a submission makes. It follows from the session, the
/// work and how often this ledger has recorded that work on that session,
/// so a submission whose answer was lost names the same run when it is
/// made again, and the same work queued a second time on purpose does not.
fn run_name(ops: &Ops, session: &Session, claim: &str) -> Result<String> {
    let before = colab_jobs::ledger_runs(ops)?
        .iter()
        .filter(|run| run.detail["claim"] == claim && run.detail["session_id"] == session.id())
        .count();
    let name = Sha256::digest(format!("{}\n{claim}\n{before}", session.id()));
    Ok(format!("c-{}", &format!("{name:x}")[..12]))
}

#[cfg(test)]
mod tests;

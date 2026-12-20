//! The ledger: deployments, what was done to them and by whom, and the
//! benchmarks run against them. (CORE-002)
//!
//! One SQLite file in WAL mode, so the viewer can read while a CLI command
//! or the MCP server writes. No secret is ever stored here. (SAFE-001)

use std::{
    path::Path,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, bail};
use rusqlite::{Connection, OptionalExtension, Row, params};
use serde_json::{Value, json};

mod spending;
mod tasks;
pub use tasks::{TaskRow, Worker, Workspace};

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS deployments (
    name TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    recipe TEXT NOT NULL,
    runtime TEXT NOT NULL,
    resource_id TEXT NOT NULL,
    data_center TEXT,
    volume_id TEXT,
    status TEXT,
    image TEXT,
    cost_per_hr REAL,
    requested_at REAL,
    config_id TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    time REAL NOT NULL,
    actor TEXT NOT NULL,
    deployment TEXT,
    kind TEXT NOT NULL,
    outcome TEXT NOT NULL,
    detail TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_deployment ON events(deployment, id);
CREATE TABLE IF NOT EXISTS benchmarks (
    id INTEGER PRIMARY KEY,
    deployment TEXT,
    recipe TEXT,
    runtime TEXT,
    profile TEXT NOT NULL,
    streams INTEGER,
    input_tokens INTEGER,
    output_budget INTEGER,
    seconds REAL,
    ttft_p50_ms REAL,
    ttft_p95_ms REAL,
    itl_p50_ms REAL,
    latency_p95_s REAL,
    output_tps REAL,
    completed INTEGER,
    errored INTEGER,
    incomplete INTEGER,
    started_at REAL,
    config_id TEXT,
    experiment_run INTEGER,
    variant TEXT,
    cost_per_hr REAL,
    report TEXT NOT NULL,
    metadata TEXT NOT NULL,
    quality REAL,
    task_set TEXT,
    UNIQUE(report, streams, started_at)
);
CREATE TABLE IF NOT EXISTS volumes (
    volume_id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    data_center TEXT NOT NULL,
    size_gb INTEGER NOT NULL,
    volume_type TEXT NOT NULL,
    price_gb_month REAL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS working_pods (
    pod_id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    data_center TEXT NOT NULL,
    purpose TEXT NOT NULL,
    cost_per_hr REAL,
    created_at REAL NOT NULL,
    teardown_error TEXT
);
CREATE TABLE IF NOT EXISTS caches (
    volume_id TEXT PRIMARY KEY,
    recipe TEXT NOT NULL,
    data_center TEXT NOT NULL,
    size_gb INTEGER NOT NULL,
    volume_type TEXT NOT NULL,
    price_gb_month REAL,
    state TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS configs (
    id TEXT PRIMARY KEY,
    name TEXT,
    text TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS experiment_runs (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    version TEXT NOT NULL,
    text TEXT NOT NULL,
    deployment TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at REAL NOT NULL,
    finished_at REAL,
    ranking TEXT
);
CREATE TABLE IF NOT EXISTS workers (
    name TEXT PRIMARY KEY,
    project TEXT NOT NULL,
    zone TEXT NOT NULL,
    instance TEXT NOT NULL,
    bucket TEXT NOT NULL,
    prefix TEXT NOT NULL,
    machine_type TEXT NOT NULL,
    hourly_cents INTEGER NOT NULL,
    idle_shutdown_s INTEGER NOT NULL,
    created_at REAL NOT NULL,
    profile TEXT
);
CREATE TABLE IF NOT EXISTS workspaces (
    name TEXT PRIMARY KEY,
    root TEXT NOT NULL,
    patterns TEXT NOT NULL,
    worker TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS tasks (
    task_id TEXT PRIMARY KEY,
    workspace TEXT NOT NULL,
    worker TEXT NOT NULL,
    recipe TEXT NOT NULL,
    params TEXT NOT NULL,
    source_sha256 TEXT NOT NULL,
    claim TEXT NOT NULL,
    state TEXT NOT NULL,
    timeout_s INTEGER NOT NULL,
    owner TEXT NOT NULL,
    submitted_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    exit_code INTEGER,
    duration_s REAL,
    artifacts TEXT
);
CREATE INDEX IF NOT EXISTS tasks_claim ON tasks(claim, state);
";

pub struct Ledger {
    db: Connection,
    /// Opened as it is, never created or upgraded (the MCP server's way
    /// in): a second connection is opened the same way. (A17)
    as_is: bool,
}

/// A Pod a running command made for its own work. It bills by the hour,
/// so it is in the ledger from creation until the provider confirms it gone.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WorkingPod {
    pub pod_id: String,
    pub provider: String,
    pub data_center: String,
    pub purpose: String,
    pub cost_per_hr: Option<f64>,
    pub teardown_error: Option<String>,
}

impl WorkingPod {
    pub fn summary(&self) -> Value {
        let mut row = json!({"pod_id": self.pod_id, "provider": self.provider, "data_center": self.data_center,
                             "purpose": self.purpose, "cost_per_hr": self.cost_per_hr,
                             "bills": "every hour until terminated",
                             "next": format!("modelpnt instance terminate {} --yes, if no command is still using it", self.pod_id)});
        if let Some(error) = &self.teardown_error {
            row["teardown_failed"] = json!(error);
        }
        row
    }
}

/// A volume modelpnt made for a deployment. It bills every month until
/// removed, so it stays in the ledger, and in `status`, until then.
#[derive(Clone, Debug, PartialEq)]
pub struct OwnedVolume {
    pub volume_id: String,
    pub provider: String,
    pub data_center: String,
    pub size_gb: u32,
    pub volume_type: String,
    pub price_gb_month: Option<f64>,
}

impl OwnedVolume {
    pub fn summary(&self) -> Value {
        let monthly = self
            .price_gb_month
            .map(|p| (p * f64::from(self.size_gb) * 100.0).round() / 100.0);
        json!({"volume_id": self.volume_id, "provider": self.provider, "data_center": self.data_center,
               "size_gb": self.size_gb, "type": self.volume_type, "monthly_usd": monthly,
               "bills": "every month until removed"})
    }
}

/// A network volume holding a recipe's model cache. It bills every month
/// until removed. (COLD-003)
#[derive(Clone, Debug, PartialEq)]
pub struct Cache {
    pub volume_id: String,
    pub recipe: String,
    pub data_center: String,
    pub size_gb: u32,
    pub volume_type: String,
    pub price_gb_month: Option<f64>,
    /// `filling`, `filled`, or `partial` when a fill did not finish.
    pub state: String,
}

impl Cache {
    /// What it costs each month, where the price is known.
    pub fn monthly_usd(&self) -> Option<f64> {
        self.price_gb_month
            .map(|p| (p * f64::from(self.size_gb) * 100.0).round() / 100.0)
    }

    pub fn summary(&self) -> Value {
        json!({"volume_id": self.volume_id, "recipe": self.recipe, "data_center": self.data_center,
               "size_gb": self.size_gb, "volume_type": self.volume_type, "state": self.state,
               "monthly_usd": self.monthly_usd(), "bills": "every month until removed"})
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Deployment {
    pub name: String,
    pub provider: String,
    pub recipe: String,
    pub runtime: String,
    pub resource_id: String,
    pub data_center: Option<String>,
    pub volume_id: Option<String>,
    pub status: Option<String>,
    pub image: Option<String>,
    pub cost_per_hr: Option<f64>,
    pub requested_at: Option<f64>,
    /// The configuration it was deployed or last switched with.
    pub config_id: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Benchmark {
    pub deployment: Option<String>,
    pub recipe: Option<String>,
    pub runtime: Option<String>,
    pub profile: String,
    pub streams: Option<i64>,
    pub input_tokens: Option<i64>,
    pub output_budget: Option<i64>,
    pub seconds: Option<f64>,
    pub ttft_p50_ms: Option<f64>,
    pub ttft_p95_ms: Option<f64>,
    pub itl_p50_ms: Option<f64>,
    pub latency_p95_s: Option<f64>,
    pub output_tps: Option<f64>,
    pub completed: Option<i64>,
    pub errored: Option<i64>,
    pub incomplete: Option<i64>,
    pub started_at: Option<f64>,
    pub config_id: Option<String>,
    pub experiment_run: Option<i64>,
    pub variant: Option<String>,
    pub cost_per_hr: Option<f64>,
    pub report: String,
    pub metadata: Value,
    /// The share of tool-use tasks passed, 0 to 1, for a tool-use run.
    pub quality: Option<f64>,
    /// The task set's version the quality was scored on.
    pub task_set: Option<String>,
}

/// Columns added since a ledger may have been made, added in place so an
/// older ledger keeps its rows.
/// The ledger is missing or older than this version: only the person sets
/// it up or upgrades it, at a terminal. (A17)
#[derive(Debug)]
pub struct NotReady;

/// The one sentence every MCP tool answers while the ledger is not ready.
pub const NOT_READY: &str =
    "modelpnt's ledger needs setting up or upgrading, which only the person does: run `modelpnt status` at a terminal";

impl std::fmt::Display for NotReady {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(NOT_READY)
    }
}

impl std::error::Error for NotReady {}

/// Every table, column and index of this version, read from a fresh
/// in-memory ledger.
fn layout(db: &Connection) -> Result<std::collections::BTreeSet<String>> {
    let mut items = std::collections::BTreeSet::new();
    let mut objects = db.prepare("SELECT type, name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'")?;
    let objects: Vec<(String, String)> = objects
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<rusqlite::Result<_>>()?;
    for (kind, name) in objects {
        if kind == "table" {
            let mut columns = db.prepare("SELECT name FROM pragma_table_info(?1)")?;
            for column in columns.query_map([&name], |r| r.get::<_, String>(0))? {
                items.insert(format!("{name}.{}", column?));
            }
        }
        items.insert(format!("{kind} {name}"));
    }
    Ok(items)
}

/// Whether a ledger has everything this version would create or add.
fn is_current(db: &Connection) -> Result<bool> {
    let fresh = Connection::open_in_memory()?;
    fresh.execute_batch(SCHEMA)?;
    upgrade(&fresh)?;
    let have = layout(db)?;
    Ok(layout(&fresh)?.is_subset(&have))
}

fn upgrade(db: &Connection) -> Result<()> {
    let mut statement = db.prepare("SELECT name FROM pragma_table_info('benchmarks')")?;
    let columns: Vec<String> = statement
        .query_map([], |r| r.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    // A tool-use score beside throughput, and the task set it was scored on. (BENCH-002)
    for (column, kind) in [("quality", "REAL"), ("task_set", "TEXT")] {
        if !columns.iter().any(|c| c == column) {
            db.execute_batch(&format!("ALTER TABLE benchmarks ADD COLUMN {column} {kind}"))?;
        }
    }
    // An exec host's profile: owner, purpose, lifetime and cleanup. (docs/exec-hosts.md)
    let mut statement = db.prepare("SELECT name FROM pragma_table_info('workers')")?;
    let columns: Vec<String> = statement
        .query_map([], |r| r.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    if !columns.iter().any(|c| c == "profile") {
        db.execute_batch("ALTER TABLE workers ADD COLUMN profile TEXT")?;
    }
    Ok(())
}

pub fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or(Duration::ZERO)
        .as_secs_f64()
}

/// Seconds since the epoch as `YYYY-MM-DD HH:MM:SS` UTC, for people.
pub fn timestamp(seconds: f64) -> String {
    let secs = seconds.max(0.0) as i64;
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    // Civil-from-days, Howard Hinnant's algorithm.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02} {:02}:{:02}:{:02}",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

/// Seconds since the epoch as RFC 3339 UTC, for JSON and state files.
/// (IFACE-018)
pub fn rfc3339(seconds: f64) -> String {
    timestamp(seconds).replacen(' ', "T", 1) + "Z"
}

/// An RFC 3339 UTC time as `YYYY-MM-DD HH:MM:SS`, for text; anything else
/// is returned unchanged.
pub fn for_people(text: &str) -> String {
    let b = text.as_bytes();
    let shaped = b.len() == 20
        && b[10] == b'T'
        && b[19] == b'Z'
        && [4, 7].iter().all(|&i| b[i] == b'-')
        && [13, 16].iter().all(|&i| b[i] == b':');
    if shaped {
        format!("{} {}", &text[..10], &text[11..19])
    } else {
        text.to_string()
    }
}

impl Ledger {
    /// SQLite's own integrity check: empty when the file is sound.
    pub fn integrity(&self) -> Result<Vec<String>> {
        let mut statement = self.db.prepare("PRAGMA integrity_check")?;
        let lines = statement.query_map([], |row| row.get::<_, String>(0))?;
        Ok(lines
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .filter(|l| l != "ok")
            .collect())
    }

    pub fn open(path: &Path) -> Result<Ledger> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).with_context(|| format!("cannot create {}", parent.display()))?;
        }
        let db = Connection::open(path).with_context(|| format!("cannot open the ledger {}", path.display()))?;
        db.busy_timeout(Duration::from_secs(5))?;
        db.pragma_update(None, "journal_mode", "WAL")?;
        db.execute_batch(SCHEMA)?;
        upgrade(&db)?;
        Ok(Ledger { db, as_is: false })
    }

    /// Open a ledger that exists and is current, creating and changing
    /// nothing: the MCP server's way in. A ledger that is missing, or older
    /// than this version, is `NotReady`; setting it up or upgrading it is
    /// the person's act at the CLI. (A17)
    pub fn open_existing(path: &Path) -> Result<Ledger> {
        if !path.is_file() {
            return Err(NotReady.into());
        }
        let db = Connection::open_with_flags(
            path,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_WRITE | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .with_context(|| format!("cannot open the ledger {}", path.display()))?;
        db.busy_timeout(Duration::from_secs(5))?;
        if !is_current(&db)? {
            return Err(NotReady.into());
        }
        Ok(Ledger { db, as_is: true })
    }

    /// A second connection to the same ledger, for work on other threads.
    /// An in-memory ledger cannot be shared, so it gets a fresh one.
    pub fn reopen(&self) -> Result<Ledger> {
        match self.db.path().filter(|p| !p.is_empty()) {
            Some(path) if self.as_is => Ledger::open_existing(Path::new(path)),
            Some(path) => Ledger::open(Path::new(path)),
            None => Ledger::in_memory(),
        }
    }

    pub fn in_memory() -> Result<Ledger> {
        let db = Connection::open_in_memory()?;
        db.execute_batch(SCHEMA)?;
        upgrade(&db)?;
        Ok(Ledger { db, as_is: false })
    }

    // ---- deployments

    pub fn deployment(&self, name: &str) -> Result<Option<Deployment>> {
        Ok(self
            .db
            .query_row("SELECT * FROM deployments WHERE name = ?1", [name], deployment_row)
            .optional()?)
    }

    pub fn require(&self, name: &str) -> Result<Deployment> {
        match self.deployment(name)? {
            Some(deployment) => Ok(deployment),
            None => bail!("there is no deployment `{name}`: deploy one, or `modelpnt adopt {name} --pod-id POD_ID`"),
        }
    }

    pub fn deployments(&self) -> Result<Vec<Deployment>> {
        let mut statement = self.db.prepare("SELECT * FROM deployments ORDER BY name")?;
        let rows = statement.query_map([], deployment_row)?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn save_deployment(&self, d: &Deployment) -> Result<()> {
        let at = now();
        self.db.execute(
            "INSERT INTO deployments (name, provider, recipe, runtime, resource_id, data_center, volume_id, status,
                 image, cost_per_hr, requested_at, config_id, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?13, ?12, ?12)
             ON CONFLICT(name) DO UPDATE SET provider = ?2, recipe = ?3, runtime = ?4, resource_id = ?5,
                 data_center = ?6, volume_id = ?7, status = ?8, image = ?9, cost_per_hr = ?10,
                 requested_at = ?11, config_id = ?13, updated_at = ?12",
            params![
                d.name,
                d.provider,
                d.recipe,
                d.runtime,
                d.resource_id,
                d.data_center,
                d.volume_id,
                d.status,
                d.image,
                d.cost_per_hr,
                d.requested_at,
                at,
                d.config_id
            ],
        )?;
        Ok(())
    }

    pub fn forget_deployment(&self, name: &str) -> Result<()> {
        self.db.execute("DELETE FROM deployments WHERE name = ?1", [name])?;
        Ok(())
    }

    // ---- events

    /// Record what was done, by whom, and how it went. `detail` must hold
    /// no secret: callers pass resource IDs, settings names and outcomes.
    pub fn record(
        &self,
        actor: &str,
        deployment: Option<&str>,
        kind: &str,
        outcome: &str,
        detail: Value,
    ) -> Result<i64> {
        self.db.execute(
            "INSERT INTO events (time, actor, deployment, kind, outcome, detail) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![now(), actor, deployment, kind, outcome, detail.to_string()],
        )?;
        Ok(self.db.last_insert_rowid())
    }

    /// Reserve a single submission before the remote POST. An ambiguous
    /// response must not allow a second agent to submit the same work.
    pub(crate) fn claim_job(&self, actor: &str, key: &str, detail: Value) -> Result<()> {
        let count = self.db.execute(
            "INSERT INTO events (time, actor, kind, outcome, detail)
             SELECT ?1, ?2, 'run_job', 'requested', ?3
             WHERE NOT EXISTS (SELECT 1 FROM events WHERE kind='run_job'
               AND outcome='requested' AND json_extract(detail,'$.claim')=?4)",
            params![now(), actor, detail.to_string(), key],
        )?;
        anyhow::ensure!(
            count == 1,
            "job already submitted, check job show before planning new work"
        );
        Ok(())
    }

    /// Keep two sessions from allocating for the same Python worker at once.
    /// An interrupted reservation can age out after the transport deadline,
    /// but a runtime still present at the provider always keeps its claim.
    pub(crate) fn claim_colab(&self, actor: &str, detail: &Value, live: &[Value]) -> Result<()> {
        let names: Vec<&str> = live.iter().filter_map(|r| r["name"].as_str()).collect();
        let count = self.db.execute(
            "INSERT INTO events (time, actor, kind, outcome, detail)
             SELECT ?1, ?2, 'run_colab', 'requested', ?3 WHERE NOT EXISTS (
               SELECT 1 FROM events e WHERE e.kind='run_colab' AND e.outcome='requested'
                 AND json_extract(e.detail,'$.claim')=json_extract(?3,'$.claim')
                 AND (json_extract(e.detail,'$.runtime') IN (SELECT value FROM json_each(?4))
                   OR (e.time>?1-600 AND NOT EXISTS (
                     SELECT 1 FROM events t WHERE t.id>e.id AND t.kind='run_colab'
                     AND t.outcome IN ('ok','failed','interrupted','stopped','deadline')
                     AND json_extract(t.detail,'$.request_id')=json_extract(e.detail,'$.request_id')))))",
            params![now(), actor, detail.to_string(), serde_json::to_string(&names)?],
        )?;
        anyhow::ensure!(
            count == 1,
            "matching worker is pending or running, check colab status and event list"
        );
        Ok(())
    }

    /// Every event of a detached Colab run, oldest first: time, outcome and
    /// detail. A run's state is its last event.
    pub(crate) fn colab_events(&self) -> Result<Vec<(f64, String, Value)>> {
        self.run_events("run_colab", "colab_id")
    }

    /// Every event of a Colab session, oldest first, as `colab_events`.
    pub(crate) fn session_events(&self) -> Result<Vec<(f64, String, Value)>> {
        self.run_events("start_session", "session_id")
    }

    /// Keep two callers from allocating a session's runtime at once: a
    /// request made in the last ten minutes that nothing has answered yet
    /// refuses the next. Every later record of that request answers it.
    pub(crate) fn claim_session(&self, actor: &str, detail: &Value) -> Result<()> {
        let count = self.db.execute(
            "INSERT INTO events (time, actor, kind, outcome, detail)
             SELECT ?1, ?2, 'start_session', 'requested', ?3 WHERE NOT EXISTS (
               SELECT 1 FROM events e WHERE e.kind='start_session' AND e.outcome='requested'
                 AND e.time>?1-600 AND NOT EXISTS (
                   SELECT 1 FROM events t WHERE t.id>e.id AND t.kind='start_session'
                   AND json_extract(t.detail,'$.request_id')=json_extract(e.detail,'$.request_id')))",
            params![now(), actor, detail.to_string()],
        )?;
        anyhow::ensure!(
            count == 1,
            "another session is being started, check session list and colab status"
        );
        Ok(())
    }

    /// Every event of a pipeline, oldest first: each carries the whole
    /// record as it then stood, so the last one is the pipeline now.
    pub(crate) fn pipeline_events(&self) -> Result<Vec<(f64, String, Value)>> {
        self.run_events("run_pipeline", "pipeline_id")
    }

    /// Every event of a RunPod batch run, oldest first, as `colab_events`.
    pub(crate) fn batch_events(&self) -> Result<Vec<(f64, String, Value)>> {
        self.run_events("run_batch", "batch_id")
    }

    /// Every record of a RunPod session, oldest first.
    pub(crate) fn pod_session_events(&self) -> Result<Vec<(f64, String, Value)>> {
        self.run_events("start_podsession", "session_id")
    }

    /// Every record of a job queued on a RunPod session, oldest first.
    pub(crate) fn pod_job_events(&self) -> Result<Vec<(f64, String, Value)>> {
        self.run_events("run_podjob", "job_id")
    }

    /// The events of one kind whose detail carries a run's id.
    fn run_events(&self, kind: &str, id_key: &str) -> Result<Vec<(f64, String, Value)>> {
        let mut statement = self.db.prepare(
            "SELECT time, outcome, detail FROM events WHERE kind=?1
             AND json_extract(detail,?2) IS NOT NULL ORDER BY id",
        )?;
        let rows = statement.query_map([kind, &format!("$.{id_key}")], |row| {
            let detail: String = row.get(2)?;
            Ok((
                row.get(0)?,
                row.get(1)?,
                serde_json::from_str(&detail).unwrap_or(Value::Null),
            ))
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Include claims not yet visible to builds.list. The single INSERT
    /// serializes agents using separate connections to this ledger.
    pub(crate) fn claim_build(&self, actor: &str, detail: &Value, visible: &[String], active: u32) -> Result<()> {
        let count = self.db.execute(
            "INSERT INTO events (time,actor,kind,outcome,detail)
             SELECT ?1,?2,'run_build','requested',?3
             WHERE NOT EXISTS (SELECT 1 FROM events WHERE kind='run_build'
               AND outcome='requested' AND json_extract(detail,'$.claim')=json_extract(?3,'$.claim'))
             AND ?5 + json_extract(?3,'$.slots') + (
               SELECT COALESCE(SUM(json_extract(detail,'$.slots')),0) FROM events
               WHERE kind='run_build' AND outcome='requested' AND time>?1-1500
                 AND json_extract(detail,'$.pool')=json_extract(?3,'$.pool')
                 AND json_extract(detail,'$.claim') NOT IN (SELECT value FROM json_each(?4))
             ) <= 2",
            params![
                now(),
                actor,
                detail.to_string(),
                serde_json::to_string(visible)?,
                active
            ],
        )?;
        anyhow::ensure!(
            count == 1,
            "build name already claimed or queue full, inspect build list and event list"
        );
        Ok(())
    }

    pub fn events(&self, deployment: Option<&str>, limit: u32) -> Result<Vec<Value>> {
        let mut statement = self.db.prepare(
            "SELECT id, time, actor, deployment, kind, outcome, detail FROM events
             WHERE ?1 IS NULL OR deployment = ?1 ORDER BY id DESC LIMIT ?2",
        )?;
        let rows = statement.query_map(params![deployment, limit], |row| {
            let detail: String = row.get(6)?;
            Ok(json!({
                "event_id": row.get::<_, i64>(0)?,
                "time": rfc3339(row.get(1)?),
                "actor": row.get::<_, String>(2)?,
                "deployment": row.get::<_, Option<String>>(3)?,
                "kind": row.get::<_, String>(4)?,
                "outcome": row.get::<_, String>(5)?,
                "detail": serde_json::from_str::<Value>(&detail).unwrap_or(Value::Null),
            }))
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Events recorded after `id`, oldest first: what a write changed.
    pub fn events_after(&self, id: i64) -> Result<Vec<Value>> {
        let mut rows = self.events(None, 1000)?;
        rows.retain(|e| e["event_id"].as_i64().is_some_and(|e| e > id));
        rows.reverse();
        Ok(rows)
    }

    /// SQLite's change counter for this connection: it moves when another
    /// connection commits. Reading it touches no table. (11.5)
    pub fn data_version(&self) -> Result<i64> {
        Ok(self.db.query_row("PRAGMA data_version", [], |row| row.get(0))?)
    }

    pub fn last_event_id(&self) -> Result<i64> {
        Ok(self
            .db
            .query_row("SELECT COALESCE(MAX(id), 0) FROM events", [], |row| row.get(0))?)
    }

    // ---- benchmarks

    /// Store one strategy's summary. Importing the same report twice keeps
    /// one row per strategy.
    pub fn add_benchmark(&self, b: &Benchmark) -> Result<bool> {
        let changed = self.db.execute(
            "INSERT OR IGNORE INTO benchmarks (deployment, recipe, runtime, profile, streams, input_tokens,
                 output_budget, seconds, ttft_p50_ms, ttft_p95_ms, itl_p50_ms, latency_p95_s, output_tps,
                 completed, errored, incomplete, started_at, report, metadata, config_id, experiment_run, variant,
                 cost_per_hr, quality, task_set)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20, ?21,
                 ?22, ?23, ?24, ?25)",
            params![
                b.deployment,
                b.recipe,
                b.runtime,
                b.profile,
                b.streams,
                b.input_tokens,
                b.output_budget,
                b.seconds,
                b.ttft_p50_ms,
                b.ttft_p95_ms,
                b.itl_p50_ms,
                b.latency_p95_s,
                b.output_tps,
                b.completed,
                b.errored,
                b.incomplete,
                b.started_at,
                b.report,
                b.metadata.to_string(),
                b.config_id,
                b.experiment_run,
                b.variant,
                b.cost_per_hr,
                b.quality,
                b.task_set
            ],
        )?;
        Ok(changed > 0)
    }

    pub fn benchmarks(&self, limit: u32) -> Result<Vec<Value>> {
        let mut statement = self.db.prepare(
            "SELECT id, deployment, recipe, runtime, profile, streams, input_tokens, output_budget, seconds,
                 ttft_p50_ms, ttft_p95_ms, itl_p50_ms, latency_p95_s, output_tps, completed, errored, incomplete,
                 started_at, report, config_id, experiment_run, variant, cost_per_hr, quality, task_set
             FROM benchmarks ORDER BY started_at DESC, streams LIMIT ?1",
        )?;
        let rows = statement.query_map([limit], |row| {
            let started: Option<f64> = row.get(17)?;
            let quality: Option<f64> = row.get(23)?;
            let task_set: Option<String> = row.get(24)?;
            Ok(json!({
                "benchmark_id": row.get::<_, i64>(0)?,
                "deployment": row.get::<_, Option<String>>(1)?,
                "recipe": row.get::<_, Option<String>>(2)?,
                "runtime": row.get::<_, Option<String>>(3)?,
                "profile": row.get::<_, String>(4)?,
                "streams": row.get::<_, Option<i64>>(5)?,
                "input_tokens": row.get::<_, Option<i64>>(6)?,
                "output_budget": row.get::<_, Option<i64>>(7)?,
                "seconds": row.get::<_, Option<f64>>(8)?,
                "ttft_p50_ms": row.get::<_, Option<f64>>(9)?,
                "ttft_p95_ms": row.get::<_, Option<f64>>(10)?,
                "itl_p50_ms": row.get::<_, Option<f64>>(11)?,
                "latency_p95_s": row.get::<_, Option<f64>>(12)?,
                "output_tps": row.get::<_, Option<f64>>(13)?,
                "completed": row.get::<_, Option<i64>>(14)?,
                "errored": row.get::<_, Option<i64>>(15)?,
                "incomplete": row.get::<_, Option<i64>>(16)?,
                "started": started.map(rfc3339),
                "report": row.get::<_, String>(18)?,
                "preset_id": row.get::<_, Option<String>>(19)?,
                "run_id": row.get::<_, Option<i64>>(20)?,
                "variant": row.get::<_, Option<String>>(21)?,
                "cost_per_hr": row.get::<_, Option<f64>>(22)?,
                "cost_per_million_output_tokens": cost_per_million(row.get(22)?, row.get(13)?),
            }))
            .map(|mut row: Value| {
                // Only a profile that measures quality carries it. (A3)
                if let (Some(q), Some(set)) = (quality, task_set) {
                    row["quality"] = json!(q);
                    row["task_set"] = json!(set);
                }
                row
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    // ---- configurations and experiments

    /// Keep a configuration under its content ID. Saving the same text
    /// again changes nothing but, when given, the name.
    /// Save a preset. Nothing saved is ever changed: the same text again
    /// is a no-op, and a label already given to a preset, or a new label for
    /// a labelled preset, is refused, so a later preset can never take the
    /// place of one someone named. (family convention 8.1, 8.7)
    ///
    /// Returns whether the preset is new. Its author is whoever added it
    /// first, recorded once through [`Ledger::add_preset`]; labelling an
    /// existing preset never makes the labeller its author.
    pub fn save_config(&self, id: &str, name: Option<&str>, text: &str) -> Result<bool> {
        if let Some(name) = name {
            let holder: Option<String> = self
                .db
                .query_row(
                    "SELECT id FROM configs WHERE name = ?1 AND id != ?2",
                    params![name, id],
                    |r| r.get(0),
                )
                .optional()?;
            if let Some(holder) = holder {
                bail!("the label `{name}` is already preset {holder}; choose another label");
            }
            let current: Option<Option<String>> = self
                .db
                .query_row("SELECT name FROM configs WHERE id = ?1", [id], |r| r.get(0))
                .optional()?;
            if let Some(Some(current)) = current
                && current != name
            {
                bail!("preset {id} is already labelled `{current}`; a saved preset is not relabelled");
            }
        }
        let existed = self
            .db
            .query_row("SELECT 1 FROM configs WHERE id = ?1", [id], |_| Ok(()))
            .optional()?
            .is_some();
        self.db.execute(
            "INSERT INTO configs (id, name, text, created_at) VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(id) DO UPDATE SET name = COALESCE(name, ?2)",
            params![id, name, text, now()],
        )?;
        Ok(!existed)
    }

    /// Save a preset and record who did what: `preset-add` once, by its
    /// author, when it is new; `preset-label` when someone only labels it.
    pub fn add_preset(&self, actor: &str, id: &str, label: Option<&str>, text: &str) -> Result<bool> {
        let new = self.save_config(id, label, text)?;
        if new {
            self.record(
                actor,
                None,
                "preset-add",
                "ok",
                json!({"preset_id": id, "label": label}),
            )?;
        } else if label.is_some() {
            self.record(
                actor,
                None,
                "preset-label",
                "ok",
                json!({"preset_id": id, "label": label}),
            )?;
        }
        Ok(new)
    }

    /// A configuration by ID, unique ID prefix, or name (the newest one).
    /// Record a model cache volume, or update its state. (COLD-003)
    pub fn save_cache(&self, cache: &Cache) -> Result<()> {
        let now = now();
        self.db.execute(
            "INSERT INTO caches (volume_id, recipe, data_center, size_gb, volume_type, price_gb_month, state,
                                 created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?8)
             ON CONFLICT(volume_id) DO UPDATE SET state = ?7, price_gb_month = ?6, updated_at = ?8",
            rusqlite::params![
                cache.volume_id,
                cache.recipe,
                cache.data_center,
                cache.size_gb,
                cache.volume_type,
                cache.price_gb_month,
                cache.state,
                now
            ],
        )?;
        Ok(())
    }

    pub fn caches(&self) -> Result<Vec<Cache>> {
        let mut statement = self.db.prepare(
            "SELECT volume_id, recipe, data_center, size_gb, volume_type, price_gb_month, state
             FROM caches ORDER BY data_center",
        )?;
        let rows = statement.query_map([], |r| {
            Ok(Cache {
                volume_id: r.get(0)?,
                recipe: r.get(1)?,
                data_center: r.get(2)?,
                size_gb: r.get(3)?,
                volume_type: r.get(4)?,
                price_gb_month: r.get(5)?,
                state: r.get(6)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Record a volume modelpnt made, so `status` shows it until it is
    /// removed: it bills every month meanwhile.
    pub fn save_volume(&self, v: &OwnedVolume) -> Result<()> {
        self.db.execute(
            "INSERT OR REPLACE INTO volumes (volume_id, provider, data_center, size_gb, volume_type, price_gb_month,
                                             created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            rusqlite::params![
                v.volume_id,
                v.provider,
                v.data_center,
                v.size_gb,
                v.volume_type,
                v.price_gb_month,
                now()
            ],
        )?;
        Ok(())
    }

    pub fn owned_volumes(&self) -> Result<Vec<OwnedVolume>> {
        let mut statement = self.db.prepare(
            "SELECT volume_id, provider, data_center, size_gb, volume_type, price_gb_month
             FROM volumes ORDER BY created_at",
        )?;
        let rows = statement.query_map([], |r| {
            Ok(OwnedVolume {
                volume_id: r.get(0)?,
                provider: r.get(1)?,
                data_center: r.get(2)?,
                size_gb: r.get(3)?,
                volume_type: r.get(4)?,
                price_gb_month: r.get(5)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Record a Pod a command made for its own work (a search's candidate,
    /// a cache fill) the moment the provider names it, so a crash or an
    /// interrupt never leaves a billing Pod that `status` cannot show.
    pub fn save_working_pod(&self, pod: &WorkingPod) -> Result<()> {
        self.db.execute(
            "INSERT OR REPLACE INTO working_pods (pod_id, provider, data_center, purpose, cost_per_hr, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            rusqlite::params![
                pod.pod_id,
                pod.provider,
                pod.data_center,
                pod.purpose,
                pod.cost_per_hr,
                now()
            ],
        )?;
        Ok(())
    }

    pub fn working_pods(&self) -> Result<Vec<WorkingPod>> {
        let mut statement = self.db.prepare(
            "SELECT pod_id, provider, data_center, purpose, cost_per_hr, teardown_error
             FROM working_pods ORDER BY created_at",
        )?;
        let rows = statement.query_map([], |r| {
            Ok(WorkingPod {
                pod_id: r.get(0)?,
                provider: r.get(1)?,
                data_center: r.get(2)?,
                purpose: r.get(3)?,
                cost_per_hr: r.get(4)?,
                teardown_error: r.get(5)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Forget a working Pod once the provider confirms it is gone, or once
    /// it becomes a deployment, which the ledger tracks on its own.
    pub fn forget_working_pod(&self, pod_id: &str) -> Result<bool> {
        Ok(self
            .db
            .execute("DELETE FROM working_pods WHERE pod_id = ?1", [pod_id])?
            > 0)
    }

    /// Keep a Pod whose teardown failed in `status`, with a safe reason.
    pub fn teardown_failed(&self, pod_id: &str, reason: &str) -> Result<()> {
        self.db.execute(
            "UPDATE working_pods SET teardown_error = ?2 WHERE pod_id = ?1",
            [pod_id, reason],
        )?;
        Ok(())
    }

    pub fn forget_volume(&self, volume_id: &str) -> Result<bool> {
        Ok(self
            .db
            .execute("DELETE FROM volumes WHERE volume_id = ?1", [volume_id])?
            > 0)
    }

    pub fn remove_cache(&self, volume_id: &str) -> Result<bool> {
        Ok(self
            .db
            .execute("DELETE FROM caches WHERE volume_id = ?1", [volume_id])?
            > 0)
    }

    /// Who added a preset and when, from its `preset-add` event.
    pub fn preset_added(&self, id: &str) -> Result<Option<(String, String)>> {
        let mut statement = self.db.prepare(
            "SELECT actor, time FROM events WHERE kind = 'preset-add' AND outcome = 'ok'
             AND json_extract(detail, '$.preset_id') = ?1 ORDER BY id LIMIT 1",
        )?;
        let mut rows = statement.query_map([id], |r| Ok((r.get::<_, String>(0)?, rfc3339(r.get(1)?))))?;
        Ok(rows.next().transpose()?)
    }

    pub fn config(&self, key: &str) -> Result<Option<(String, Option<String>, String)>> {
        let mut statement = self.db.prepare(
            "SELECT id, name, text FROM configs WHERE id = ?1 OR name = ?1 OR id LIKE ?1 || '%'
             ORDER BY (id = ?1) DESC, (name = ?1) DESC, created_at DESC",
        )?;
        let found: Vec<(String, Option<String>, String)> = statement
            .query_map([key], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
            .collect::<rusqlite::Result<_>>()?;
        let exact = found
            .iter()
            .any(|(id, name, _)| id == key || name.as_deref() == Some(key));
        if !exact && found.len() > 1 {
            bail!("`{key}` matches more than one configuration: give more of its ID");
        }
        Ok(found.into_iter().next())
    }

    pub fn configs(&self) -> Result<Vec<Value>> {
        let mut statement = self
            .db
            .prepare("SELECT id, name, created_at FROM configs ORDER BY created_at DESC")?;
        let rows = statement.query_map([], |r| {
            Ok(
                json!({"preset_id": r.get::<_, String>(0)?, "label": r.get::<_, Option<String>>(1)?,
                      "created": rfc3339(r.get(2)?)}),
            )
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn start_experiment(&self, name: &str, version: &str, text: &str, deployment: &str) -> Result<i64> {
        // One Pod runs one experiment at a time, so a run on this deployment
        // still marked running was stopped without finishing.
        self.db.execute(
            "UPDATE experiment_runs SET status = 'interrupted', finished_at = ?2
             WHERE deployment = ?1 AND status = 'running'",
            params![deployment, now()],
        )?;
        self.db.execute(
            "INSERT INTO experiment_runs (name, version, text, deployment, status, started_at)
             VALUES (?1, ?2, ?3, ?4, 'running', ?5)",
            params![name, version, text, deployment, now()],
        )?;
        Ok(self.db.last_insert_rowid())
    }

    pub fn finish_experiment(&self, id: i64, status: &str, ranking: &Value) -> Result<()> {
        self.db.execute(
            "UPDATE experiment_runs SET status = ?2, finished_at = ?3, ranking = ?4 WHERE id = ?1",
            params![id, status, now(), ranking.to_string()],
        )?;
        Ok(())
    }

    pub fn experiment(&self, id: i64) -> Result<Option<Value>> {
        Ok(self
            .db
            .query_row(
                "SELECT id, name, version, text, deployment, status, started_at, finished_at, ranking
                 FROM experiment_runs WHERE id = ?1",
                [id],
                experiment_row,
            )
            .optional()?)
    }

    pub fn experiments(&self, limit: u32) -> Result<Vec<Value>> {
        let mut statement = self.db.prepare(
            "SELECT id, name, version, text, deployment, status, started_at, finished_at, ranking
             FROM experiment_runs ORDER BY id DESC LIMIT ?1",
        )?;
        let rows = statement.query_map([limit], experiment_row)?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// The benchmark rows one experiment run produced.
    pub fn experiment_benchmarks(&self, run: i64) -> Result<Vec<Value>> {
        Ok(self
            .benchmarks(10_000)?
            .into_iter()
            // Rows name the run `run_id`, as every other run reference does.
            .filter(|b| b["run_id"] == run)
            .collect())
    }
}

fn experiment_row(row: &Row) -> rusqlite::Result<Value> {
    let ranking: Option<String> = row.get(8)?;
    let finished: Option<f64> = row.get(7)?;
    Ok(json!({
        "run_id": row.get::<_, i64>(0)?, "name": row.get::<_, String>(1)?, "text_id": row.get::<_, String>(2)?,
        "text": row.get::<_, String>(3)?, "deployment": row.get::<_, String>(4)?,
        "status": row.get::<_, String>(5)?, "started": rfc3339(row.get(6)?),
        "finished": finished.map(rfc3339),
        "ranking": ranking.and_then(|r| serde_json::from_str::<Value>(&r).ok()),
    }))
}

/// Compute cost per million output tokens at a sustained rate: the hourly
/// price over the tokens an hour produces. Storage and idle time are extra.
pub fn cost_per_million(cost_per_hr: Option<f64>, output_tps: Option<f64>) -> Option<f64> {
    match (cost_per_hr, output_tps) {
        (Some(cost), Some(tps)) if tps > 0.0 => Some(cost * 1_000_000.0 / (3600.0 * tps)),
        _ => None,
    }
}

fn deployment_row(row: &Row) -> rusqlite::Result<Deployment> {
    Ok(Deployment {
        name: row.get("name")?,
        provider: row.get("provider")?,
        recipe: row.get("recipe")?,
        runtime: row.get("runtime")?,
        resource_id: row.get("resource_id")?,
        data_center: row.get("data_center")?,
        volume_id: row.get("volume_id")?,
        status: row.get("status")?,
        image: row.get("image")?,
        cost_per_hr: row.get("cost_per_hr")?,
        requested_at: row.get("requested_at")?,
        config_id: row.get("config_id")?,
    })
}

impl Deployment {
    pub fn summary(&self) -> Value {
        json!({
            "name": self.name, "provider": self.provider, "recipe": self.recipe, "runtime": self.runtime,
            "resource_id": self.resource_id, "data_center": self.data_center, "volume_id": self.volume_id,
            "status": self.status, "image": self.image, "cost_per_hr": self.cost_per_hr,
            "requested": self.requested_at.map(rfc3339), "preset_id": self.config_id,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ledger opened as it is opens its second connection as it is: one
    /// removed, or swapped for an older one, after the MCP server started
    /// is neither created nor upgraded by an agent's call. (A17)
    #[test]
    fn a_second_connection_never_creates_or_upgrades_what_was_opened_as_is() {
        let path = std::env::temp_dir().join(format!("modelpnt-as-is-{}.sqlite3", std::process::id()));
        let clear = || {
            for suffix in ["", "-wal", "-shm"] {
                std::fs::remove_file(format!("{}{suffix}", path.display())).ok();
            }
        };
        clear();
        drop(Ledger::open(&path).unwrap());
        let serving = Ledger::open_existing(&path).unwrap();
        assert!(serving.reopen().is_ok(), "a current ledger opens again");

        // Removed after the server started (where an open file can be
        // removed: not on Windows).
        clear();
        if !path.exists() {
            let error = serving.reopen().err().expect("refused");
            assert!(error.is::<NotReady>(), "{error:#}");
            assert!(!path.exists(), "the second connection created the ledger");
        }

        // Swapped for an older one.
        {
            let older = Connection::open(&path).unwrap();
            older.execute_batch(SCHEMA).unwrap();
            older
                .execute_batch("ALTER TABLE benchmarks DROP COLUMN task_set")
                .unwrap();
        }
        let error = serving.reopen().err().expect("refused");
        assert!(error.is::<NotReady>(), "{error:#}");
        let columns: Vec<String> = Connection::open(&path)
            .unwrap()
            .prepare("SELECT name FROM pragma_table_info('benchmarks')")
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        assert!(
            !columns.iter().any(|c| c == "task_set"),
            "the second connection upgraded it"
        );
        drop(serving);
        clear();
    }

    fn sample() -> Deployment {
        Deployment {
            name: "qwen4".into(),
            provider: "runpod".into(),
            recipe: "qwen4-35b-a3b".into(),
            runtime: "qwengine".into(),
            resource_id: "abc123".into(),
            data_center: Some("EUR-NO-1".into()),
            volume_id: Some("vol1".into()),
            status: Some("RUNNING".into()),
            image: None,
            cost_per_hr: Some(0.89),
            requested_at: Some(1.0),
            config_id: None,
        }
    }

    #[test]
    fn deployments_round_trip_and_update() {
        let ledger = Ledger::in_memory().unwrap();
        ledger.save_deployment(&sample()).unwrap();
        let mut changed = sample();
        changed.status = Some("EXITED".into());
        ledger.save_deployment(&changed).unwrap();
        assert_eq!(ledger.require("qwen4").unwrap(), changed);
        assert_eq!(ledger.deployments().unwrap().len(), 1);
        ledger.forget_deployment("qwen4").unwrap();
        assert!(ledger.require("qwen4").is_err());
    }

    #[test]
    fn events_are_newest_first_and_filtered() {
        let ledger = Ledger::in_memory().unwrap();
        ledger.record("cli", Some("a"), "deploy", "ok", json!({})).unwrap();
        ledger.record("mcp", Some("b"), "stop", "ok", json!({"x": 1})).unwrap();
        let all = ledger.events(None, 10).unwrap();
        assert_eq!(all[0]["actor"], "mcp");
        assert_eq!(ledger.events(Some("a"), 10).unwrap().len(), 1);
        assert_eq!(ledger.last_event_id().unwrap(), 2);
    }

    #[test]
    fn cost_per_million_follows_rate_and_throughput() {
        // $1.39/hr at 260.944 tok/s: about $1.48 per million output tokens.
        let cost = cost_per_million(Some(1.39), Some(260.944)).unwrap();
        assert!((cost - 1.4797).abs() < 0.001, "{cost}");
        assert_eq!(cost_per_million(None, Some(100.0)), None);
        assert_eq!(cost_per_million(Some(1.0), Some(0.0)), None);
    }

    #[test]
    fn a_saved_preset_is_never_replaced_or_relabelled() {
        let ledger = Ledger::in_memory().unwrap();
        ledger.save_config("aaa", Some("fast"), "one").unwrap();
        assert!(
            ledger.save_config("bbb", Some("fast"), "two").is_err(),
            "a used label is refused"
        );
        assert!(
            ledger.save_config("aaa", Some("other"), "one").is_err(),
            "no relabelling"
        );
        ledger.save_config("aaa", Some("fast"), "one").unwrap();
        ledger.save_config("aaa", None, "one").unwrap();
        assert_eq!(ledger.config("fast").unwrap().unwrap().0, "aaa");
    }

    #[test]
    fn an_experiment_keeps_its_text_version_and_ranking() {
        let ledger = Ledger::in_memory().unwrap();
        let text = "[experiment]\nname = kv\n";
        let id = ledger.start_experiment("kv", "abc123", text, "qwen4").unwrap();
        ledger
            .finish_experiment(id, "done", &json!([{"variant": "a"}]))
            .unwrap();
        let run = ledger.experiment(id).unwrap().unwrap();
        assert_eq!(run["run_id"], id);
        assert_eq!(run["text"], text);
        assert_eq!(run["text_id"], "abc123");
        assert_eq!(run["status"], "done");
        assert_eq!(run["ranking"][0]["variant"], "a");
        assert_eq!(ledger.experiments(10).unwrap().len(), 1);
    }

    #[test]
    fn importing_a_benchmark_twice_keeps_one_row() {
        let ledger = Ledger::in_memory().unwrap();
        let b = Benchmark {
            profile: "short".into(),
            streams: Some(1),
            started_at: Some(5.0),
            report: "r".into(),
            ..Default::default()
        };
        assert!(ledger.add_benchmark(&b).unwrap());
        assert!(!ledger.add_benchmark(&b).unwrap());
        assert_eq!(ledger.benchmarks(10).unwrap().len(), 1);
    }

    #[test]
    fn timestamps_are_utc_civil_time() {
        assert_eq!(timestamp(0.0), "1970-01-01 00:00:00");
        assert_eq!(timestamp(1_796_939_025.7), "2026-12-10 21:43:45");
        assert_eq!(rfc3339(1_796_939_025.7), "2026-12-10T21:43:45Z");
        assert_eq!(for_people("2026-12-10T21:43:45Z"), "2026-12-10 21:43:45");
        assert_eq!(for_people("2026-12-10"), "2026-12-10");
    }

    #[test]
    fn a_new_experiment_closes_one_left_running_on_its_deployment() {
        let ledger = Ledger::in_memory().unwrap();
        let first = ledger.start_experiment("a", "v", "t", "qwen4").unwrap();
        let other = ledger.start_experiment("b", "v", "t", "other").unwrap();
        ledger.start_experiment("c", "v", "t", "qwen4").unwrap();
        assert_eq!(ledger.experiment(first).unwrap().unwrap()["status"], "interrupted");
        assert_eq!(
            ledger.experiment(other).unwrap().unwrap()["status"],
            "running",
            "another Pod's run is left alone"
        );
    }

    #[test]
    fn an_experiment_finds_its_own_benchmarks() {
        let ledger = Ledger::in_memory().unwrap();
        let row = |run, started, report: &str| Benchmark {
            profile: "short".into(),
            streams: Some(1),
            started_at: Some(started),
            report: report.into(),
            output_tps: Some(226.0),
            experiment_run: run,
            variant: Some("kv4".into()),
            ..Default::default()
        };
        ledger.add_benchmark(&row(Some(2), 1.0, "mine")).unwrap();
        ledger.add_benchmark(&row(Some(1), 2.0, "older run")).unwrap();
        ledger.add_benchmark(&row(None, 3.0, "no run")).unwrap();
        let found = ledger.experiment_benchmarks(2).unwrap();
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(found[0]["report"], "mine");
        assert_eq!(found[0]["output_tps"], 226.0);
    }

    #[test]
    fn labelling_a_preset_does_not_make_the_labeller_its_author() {
        let ledger = Ledger::in_memory().unwrap();
        assert!(ledger.add_preset("cli", "aaa", None, "one").unwrap());
        assert!(!ledger.add_preset("mcp:agent", "aaa", Some("fast"), "one").unwrap());
        assert_eq!(
            ledger.preset_added("aaa").unwrap().unwrap().0,
            "cli",
            "the person who added it"
        );
        assert_eq!(ledger.events(None, 1).unwrap()[0]["kind"], "preset-label");
    }

    #[test]
    fn a_preset_first_added_by_deploy_experiment_or_file_keeps_that_author() {
        use crate::{config::Config, ops::Ops, settings::Settings};
        // A Runpod stand-in that makes one Pod per request.
        let deadline = rfc3339(now() + 3600.0);
        let returned = deadline.clone();
        let (api, _) = crate::fanout::stand_in::serve(move |method, path, body| match (method, path) {
            ("GET", p) if p.starts_with("/pods/pod-") => {
                (200, json!({"id": &p[6..], "status":"RUNNING", "stopAt":returned}))
            }
            ("GET", "/pods") => (200, json!([])),
            ("POST", "/pods") => (
                200,
                json!({"id": format!("pod-{}", body["name"].as_str().unwrap_or_default()),
                       "name": body["name"], "status": "RUNNING", "dataCenterId": "EU-RO-1"}),
            ),
            _ => (404, json!({"code": "not_found"})),
        });
        let as_actor = |actor: &str, ledger: Ledger, settings: Settings| Ops {
            settings,
            ledger,
            actor: actor.into(),
            recipe: None,
            db_path: std::env::temp_dir().join("modelpnt-ledger-author.sqlite3"),
        };
        let key = "k".repeat(40);
        let with_api = Settings::from_pairs(&[
            ("RUNPOD_STOP_AT", deadline.as_str()),
            ("QW_API_KEY", key.as_str()),
            ("RUNPOD_API_KEY", "rpa_test"),
            ("MODELPNT_RUNPOD_API", api.as_str()),
        ]);
        let recipe = crate::recipe::load("qwen4-35b-a3b").unwrap();
        let options = || crate::ops::DeployOptions {
            provider: None,
            runtime: None,
            data_center: Some("EU-RO-1".into()),
            volume_id: Some("vol1".into()),
        };
        // Whoever first adds a preset is its author; a later label, or a
        // later deploy of the same preset, by anyone else changes nothing.
        let check = |ledger: &Ledger, id: &str, author: &str| {
            assert_eq!(ledger.preset_added(id).unwrap().unwrap().0, author, "preset {id}");
            ledger
                .add_preset("cli:terminal", id, Some(&format!("label-{id}")), "ignored")
                .unwrap();
            assert_eq!(ledger.preset_added(id).unwrap().unwrap().0, author, "labelled {id}");
            let adds = ledger
                .events(None, 100)
                .unwrap()
                .into_iter()
                .filter(|e| e["kind"] == "preset-add" && e["detail"]["preset_id"] == id)
                .count();
            assert_eq!(adds, 1, "added once: {id}");
        };

        // By deploy. A second deploy of the same preset, by someone else
        // on the same ledger, is not a second author.
        let path = std::env::temp_dir().join(format!("modelpnt-ledger-author-{}.sqlite3", std::process::id()));
        for suffix in ["", "-wal", "-shm"] {
            std::fs::remove_file(format!("{}{suffix}", path.display())).ok();
        }
        let agent = as_actor("mcp:agent", Ledger::open(&path).unwrap(), with_api.clone());
        let config = Config::from_settings(&recipe, "qwengine", &agent.settings).unwrap();
        agent.deploy_with("qwen4", &config, options()).unwrap();
        assert_eq!(agent.ledger.require("qwen4").unwrap().config_id, Some(config.id()));
        let person = as_actor("cli:terminal", agent.ledger.reopen().unwrap(), with_api.clone());
        person.deploy_with("qwen5", &config, options()).unwrap();
        check(&person.ledger, &config.id(), "mcp:agent");
        drop((agent, person));
        for suffix in ["", "-wal", "-shm"] {
            std::fs::remove_file(format!("{}{suffix}", path.display())).ok();
        }

        // By `preset add --file`, which hands the file's text to the same
        // operation an agent's add_preset uses.
        let script = as_actor("cli:script", Ledger::in_memory().unwrap(), Settings::default());
        let shared = config
            .with(
                &std::collections::BTreeMap::from([("QW_KV".into(), "k8v4".into())]),
                &recipe,
                &Settings::default(),
            )
            .unwrap();
        let added = crate::mcp::add_preset_text(&script, &shared.to_text(), None).unwrap();
        assert_eq!(added["preset_id"], shared.id().as_str());
        check(&script.ledger, &shared.id(), "cli:script");

        // By an experiment, which saves each variant's preset before it
        // touches the Pod (here it can go no further: no provider key).
        let runner = as_actor(
            "mcp:runner",
            Ledger::in_memory().unwrap(),
            Settings::from_pairs(&[("QW_API_KEY", key.as_str())]),
        );
        runner
            .ledger
            .save_deployment(&Deployment {
                name: "qwen4".into(),
                provider: "runpod".into(),
                recipe: recipe.name.clone(),
                runtime: "qwengine".into(),
                resource_id: "pod1".into(),
                ..Default::default()
            })
            .unwrap();
        let plan = crate::experiment::parse("[experiment]\nname = kv\n\n[variant.kv4]\nQW_KV = k4v4\n").unwrap();
        let variant = crate::experiment::configs(&runner, &plan).unwrap().remove(0).1;
        assert!(crate::experiment::run(&runner, &plan).is_err());
        check(&runner.ledger, &variant.id(), "mcp:runner");
    }

    /// An existing ledger opened as is (the MCP server's way) makes the
    /// write-ahead log and shared-memory files beside it while it is open,
    /// as SQLite does for any WAL ledger, even only reading; they hold no
    /// more than the ledger does, and a clean close folds them back and
    /// removes them. The ledger's own schema is untouched. (A17, review 7)
    #[test]
    fn opening_as_is_makes_only_the_wal_files_and_a_clean_close_removes_them() {
        let path = std::env::temp_dir().join(format!("modelpnt-ledger-wal-{}.sqlite3", std::process::id()));
        let side = |suffix: &str| std::path::PathBuf::from(format!("{}{suffix}", path.display()));
        for suffix in ["", "-wal", "-shm"] {
            std::fs::remove_file(side(suffix)).ok();
        }
        drop(Ledger::open(&path).unwrap());
        assert!(
            !side("-wal").exists() && !side("-shm").exists(),
            "set up and closed cleanly"
        );
        let version = |db: &Connection| {
            db.query_row("SELECT group_concat(sql, ';') FROM sqlite_master", [], |r| {
                r.get::<_, String>(0)
            })
            .unwrap()
        };
        let before = version(&Connection::open(&path).unwrap());

        let ledger = Ledger::open_existing(&path).unwrap();
        ledger.events(None, 1).unwrap();
        assert!(
            side("-wal").exists() && side("-shm").exists(),
            "a read opens the WAL files"
        );
        drop(ledger);
        assert!(
            !side("-wal").exists() && !side("-shm").exists(),
            "a clean close removes them"
        );
        assert_eq!(
            version(&Connection::open(&path).unwrap()),
            before,
            "the schema is untouched"
        );
        for suffix in ["", "-wal", "-shm"] {
            std::fs::remove_file(side(suffix)).ok();
        }
    }
}

//! Workers, workspaces and tasks, as the ledger remembers them.
//!
//! A worker row adopts a VM the person made; a workspace row names a local
//! tree and what of it may leave the machine; a task row is one unit of
//! work queued for a worker. No row holds a credential.
use super::{Ledger, now, rfc3339};
use anyhow::{Result, ensure};
use rusqlite::{OptionalExtension, Row, params};
use serde_json::{Value, json};

/// A persistent VM that runs tasks, and the bucket it exchanges them through.
#[derive(Clone, Debug, PartialEq)]
pub struct Worker {
    pub name: String,
    pub project: String,
    pub zone: String,
    pub instance: String,
    pub bucket: String,
    pub prefix: String,
    pub machine_type: String,
    pub hourly_cents: i64,
    pub idle_shutdown_s: i64,
}

impl Worker {
    pub fn summary(&self) -> Value {
        json!({"worker": self.name, "project": self.project, "zone": self.zone, "instance": self.instance,
               "bucket": self.bucket, "prefix": self.prefix, "machine_type": self.machine_type,
               "hourly_cents": self.hourly_cents, "idle_shutdown_s": self.idle_shutdown_s})
    }

    fn from_row(row: &Row) -> rusqlite::Result<Worker> {
        Ok(Worker {
            name: row.get(0)?,
            project: row.get(1)?,
            zone: row.get(2)?,
            instance: row.get(3)?,
            bucket: row.get(4)?,
            prefix: row.get(5)?,
            machine_type: row.get(6)?,
            hourly_cents: row.get(7)?,
            idle_shutdown_s: row.get(8)?,
        })
    }
}

/// A registered source tree: where it is, what of it may be uploaded, and
/// the worker its tasks go to unless a call names another.
#[derive(Clone, Debug, PartialEq)]
pub struct Workspace {
    pub name: String,
    pub root: String,
    pub patterns: Vec<String>,
    pub worker: String,
}

impl Workspace {
    pub fn summary(&self) -> Value {
        json!({"workspace": self.name, "root": self.root, "patterns": self.patterns, "worker": self.worker})
    }

    fn from_row(row: &Row) -> rusqlite::Result<Workspace> {
        let patterns: String = row.get(2)?;
        Ok(Workspace {
            name: row.get(0)?,
            root: row.get(1)?,
            patterns: serde_json::from_str(&patterns).unwrap_or_default(),
            worker: row.get(3)?,
        })
    }
}

/// A task as it is queued. `claim` names the work itself, so the same work
/// is not queued twice while it is still waiting or running.
#[derive(Clone, Debug)]
pub struct TaskRow {
    pub task_id: String,
    pub workspace: String,
    pub worker: String,
    pub recipe: String,
    pub params: Value,
    pub source_sha256: String,
    pub claim: String,
    pub timeout_s: i64,
    pub owner: String,
    pub submitted_at: f64,
}

const WORKER_COLUMNS: &str = "name,project,zone,instance,bucket,prefix,machine_type,hourly_cents,idle_shutdown_s";
const TASK_COLUMNS: &str = "task_id,workspace,worker,recipe,params,source_sha256,state,timeout_s,owner,\
                            submitted_at,updated_at,exit_code,duration_s,artifacts";

fn task_json(row: &Row) -> rusqlite::Result<Value> {
    let text = |i: usize| -> rusqlite::Result<Value> {
        let s: Option<String> = row.get(i)?;
        Ok(s.and_then(|s| serde_json::from_str(&s).ok()).unwrap_or(Value::Null))
    };
    Ok(json!({
        "task_id": row.get::<_, String>(0)?,
        "workspace": row.get::<_, String>(1)?,
        "worker": row.get::<_, String>(2)?,
        "recipe": row.get::<_, String>(3)?,
        "params": text(4)?,
        "source_sha256": row.get::<_, String>(5)?,
        "state": row.get::<_, String>(6)?,
        "timeout_s": row.get::<_, i64>(7)?,
        "owner": row.get::<_, String>(8)?,
        "submitted_at": rfc3339(row.get(9)?),
        "updated_at": rfc3339(row.get(10)?),
        "exit_code": row.get::<_, Option<i64>>(11)?,
        "duration_s": row.get::<_, Option<f64>>(12)?,
        "artifacts": text(13)?,
    }))
}

impl Ledger {
    /// Record a worker. A name already taken is refused, never replaced:
    /// where uploads go must not change under a workspace that names it.
    pub fn add_worker(&self, w: &Worker) -> Result<()> {
        let made = self.db.execute(
            &format!(
                "INSERT OR IGNORE INTO workers ({WORKER_COLUMNS},created_at) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)"
            ),
            params![
                w.name,
                w.project,
                w.zone,
                w.instance,
                w.bucket,
                w.prefix,
                w.machine_type,
                w.hourly_cents,
                w.idle_shutdown_s,
                now()
            ],
        )?;
        ensure!(
            made == 1,
            "there is already a worker `{}`; remove it first to change it",
            w.name
        );
        Ok(())
    }

    pub fn worker(&self, name: &str) -> Result<Option<Worker>> {
        Ok(self
            .db
            .query_row(
                &format!("SELECT {WORKER_COLUMNS} FROM workers WHERE name=?1"),
                [name],
                Worker::from_row,
            )
            .optional()?)
    }

    pub fn workers(&self) -> Result<Vec<Worker>> {
        let mut statement = self
            .db
            .prepare(&format!("SELECT {WORKER_COLUMNS} FROM workers ORDER BY name"))?;
        let rows = statement.query_map([], Worker::from_row)?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn forget_worker(&self, name: &str) -> Result<bool> {
        Ok(self.db.execute("DELETE FROM workers WHERE name=?1", [name])? == 1)
    }

    pub fn add_workspace(&self, w: &Workspace) -> Result<()> {
        let made = self.db.execute(
            "INSERT OR IGNORE INTO workspaces (name,root,patterns,worker,created_at) VALUES (?1,?2,?3,?4,?5)",
            params![w.name, w.root, serde_json::to_string(&w.patterns)?, w.worker, now()],
        )?;
        ensure!(
            made == 1,
            "there is already a workspace `{}`; remove it first to change it",
            w.name
        );
        Ok(())
    }

    pub fn workspace(&self, name: &str) -> Result<Option<Workspace>> {
        Ok(self
            .db
            .query_row(
                "SELECT name,root,patterns,worker FROM workspaces WHERE name=?1",
                [name],
                Workspace::from_row,
            )
            .optional()?)
    }

    pub fn workspaces(&self) -> Result<Vec<Workspace>> {
        let mut statement = self
            .db
            .prepare("SELECT name,root,patterns,worker FROM workspaces ORDER BY name")?;
        let rows = statement.query_map([], Workspace::from_row)?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn forget_workspace(&self, name: &str) -> Result<bool> {
        Ok(self.db.execute("DELETE FROM workspaces WHERE name=?1", [name])? == 1)
    }

    /// Queue a task unless the same work is already waiting or running.
    /// The single INSERT serializes agents on separate connections to this
    /// ledger, so two of them asking at once get one task. Returns the
    /// task that holds the claim: this one, or the earlier one.
    pub fn claim_task(&self, t: &TaskRow) -> Result<String> {
        let made = self.db.execute(
            "INSERT INTO tasks (task_id,workspace,worker,recipe,params,source_sha256,claim,state,timeout_s,owner,
                                submitted_at,updated_at)
             SELECT ?1,?2,?3,?4,?5,?6,?7,'queued',?8,?9,?10,?10
             WHERE NOT EXISTS (SELECT 1 FROM tasks WHERE claim=?7 AND state IN ('queued','running'))",
            params![
                t.task_id,
                t.workspace,
                t.worker,
                t.recipe,
                t.params.to_string(),
                t.source_sha256,
                t.claim,
                t.timeout_s,
                t.owner,
                t.submitted_at
            ],
        )?;
        if made == 1 {
            return Ok(t.task_id.clone());
        }
        self.live_task(&t.claim)?
            .ok_or_else(|| anyhow::anyhow!("the task that held this claim ended meanwhile; run it again"))
    }

    /// The waiting or running task that holds a claim, if one does.
    pub fn live_task(&self, claim: &str) -> Result<Option<String>> {
        Ok(self
            .db
            .query_row(
                "SELECT task_id FROM tasks WHERE claim=?1 AND state IN ('queued','running')
                 ORDER BY submitted_at LIMIT 1",
                [claim],
                |r| r.get(0),
            )
            .optional()?)
    }

    pub fn task(&self, task_id: &str) -> Result<Option<Value>> {
        Ok(self
            .db
            .query_row(
                &format!("SELECT {TASK_COLUMNS} FROM tasks WHERE task_id=?1"),
                [task_id],
                task_json,
            )
            .optional()?)
    }

    /// Tasks, newest first, for one workspace or state when given.
    pub fn tasks(&self, workspace: Option<&str>, state: Option<&str>, limit: u32) -> Result<Vec<Value>> {
        let mut statement = self.db.prepare(&format!(
            "SELECT {TASK_COLUMNS} FROM tasks WHERE (?1 IS NULL OR workspace=?1) AND (?2 IS NULL OR state=?2)
             ORDER BY submitted_at DESC, task_id DESC LIMIT ?3"
        ))?;
        let rows = statement.query_map(params![workspace, state, limit], task_json)?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// What the worker last said about a task. Returns whether the state
    /// changed, so the caller records the change once.
    pub fn update_task(
        &self,
        task_id: &str,
        state: &str,
        exit_code: Option<i64>,
        duration_s: Option<f64>,
        artifacts: Option<&Value>,
    ) -> Result<bool> {
        let changed = self.db.execute(
            "UPDATE tasks SET state=?2, updated_at=?3 WHERE task_id=?1 AND state<>?2",
            params![task_id, state, now()],
        )? == 1;
        self.db.execute(
            "UPDATE tasks SET exit_code=COALESCE(?2,exit_code), duration_s=COALESCE(?3,duration_s),
                              artifacts=COALESCE(?4,artifacts) WHERE task_id=?1",
            params![task_id, exit_code, duration_s, artifacts.map(Value::to_string)],
        )?;
        Ok(changed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(task_id: &str, claim: &str) -> TaskRow {
        TaskRow {
            task_id: task_id.into(),
            workspace: "zoo".into(),
            worker: "w1".into(),
            recipe: "rust-build".into(),
            params: json!({"packages": ["game"]}),
            source_sha256: "a".repeat(64),
            claim: claim.into(),
            timeout_s: 1800,
            owner: "mcp:test".into(),
            submitted_at: now(),
        }
    }

    #[test]
    fn the_same_work_is_claimed_once_until_it_ends() {
        let l = Ledger::in_memory().unwrap();
        assert_eq!(l.claim_task(&row("t-1", "c")).unwrap(), "t-1");
        assert_eq!(l.claim_task(&row("t-2", "c")).unwrap(), "t-1");
        assert_eq!(l.claim_task(&row("t-3", "other")).unwrap(), "t-3");
        // Running still holds the claim; an ended task frees it.
        assert!(l.update_task("t-1", "running", None, None, None).unwrap());
        assert_eq!(l.claim_task(&row("t-4", "c")).unwrap(), "t-1");
        assert!(l.update_task("t-1", "passed", Some(0), Some(1.5), None).unwrap());
        assert!(!l.update_task("t-1", "passed", None, None, None).unwrap());
        assert_eq!(l.claim_task(&row("t-5", "c")).unwrap(), "t-5");
        let done = l.task("t-1").unwrap().unwrap();
        assert_eq!((&done["state"], &done["exit_code"]), (&json!("passed"), &json!(0)));
        assert_eq!(l.tasks(Some("zoo"), Some("queued"), 10).unwrap().len(), 2);
        assert_eq!(l.tasks(None, None, 10).unwrap().len(), 3);
        assert!(l.tasks(Some("other"), None, 10).unwrap().is_empty());
    }

    #[test]
    fn two_connections_asking_at_once_get_one_task() {
        let path = std::env::temp_dir().join(format!("modelpnt-task-claim-{}-{}.sqlite3", std::process::id(), now()));
        let l = Ledger::open(&path).unwrap();
        let gate = std::sync::Arc::new(std::sync::Barrier::new(2));
        let handles = ["t-a", "t-b"].map(|id| {
            let other = Ledger::open_existing(&path).unwrap();
            let gate = gate.clone();
            std::thread::spawn(move || {
                gate.wait();
                other.claim_task(&row(id, "same")).unwrap()
            })
        });
        let got = handles.map(|h| h.join().unwrap());
        assert_eq!(got[0], got[1]);
        assert_eq!(l.tasks(None, None, 10).unwrap().len(), 1);
        drop(l);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn workers_and_workspaces_are_added_once_and_removed() {
        let l = Ledger::in_memory().unwrap();
        let worker = Worker {
            name: "w1".into(),
            project: "p".into(),
            zone: "us-central1-a".into(),
            instance: "vm".into(),
            bucket: "b".into(),
            prefix: "mp".into(),
            machine_type: "c2d-highcpu-16".into(),
            hourly_cents: 60,
            idle_shutdown_s: 900,
        };
        l.add_worker(&worker).unwrap();
        assert!(l.add_worker(&worker).is_err());
        assert_eq!(l.worker("w1").unwrap(), Some(worker));
        let space = Workspace {
            name: "zoo".into(),
            root: "/src/zoo".into(),
            patterns: vec!["src/**".into(), "!target/**".into()],
            worker: "w1".into(),
        };
        l.add_workspace(&space).unwrap();
        assert!(l.add_workspace(&space).is_err());
        assert_eq!(l.workspaces().unwrap(), vec![space]);
        assert!(l.forget_workspace("zoo").unwrap() && !l.forget_workspace("zoo").unwrap());
        assert!(l.forget_worker("w1").unwrap() && l.workers().unwrap().is_empty());
    }
}

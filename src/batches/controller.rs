//! Foreground owner of one worker stream. Local clients share the ledger's
//! trust boundary. The disposable mailbox carries no SSH or TLS material.
use super::{
    sessions::{self, Record},
    worker::{self, Remote, Series},
};
use crate::{interrupt, ledger::now, ops::Ops, provider::runpod::Runpod};
use anyhow::{Context, Result, ensure};
use rusqlite::{Connection, OpenFlags, OptionalExtension, params};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

fn directory(ops: &Ops, s: &Record) -> Result<PathBuf> {
    let key = serde_json::to_vec(&(ops.db_path.canonicalize()?, s.text("session_id"), s.text("pod_id")))?;
    Ok(crate::folders::data_dir()
        .context("missing local data directory")?
        .join(format!("controller-{}", worker::hash(&key))))
}

fn database(dir: &Path, create: bool) -> Result<Connection> {
    let mut flags = OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NOFOLLOW;
    if create {
        flags |= OpenFlags::SQLITE_OPEN_CREATE;
    }
    let db = Connection::open_with_flags(dir.join("ipc.sqlite"), flags)?;
    db.busy_timeout(Duration::from_secs(3))?;
    db.execute_batch(
        "PRAGMA secure_delete=ON; PRAGMA journal_mode=MEMORY; PRAGMA temp_store=MEMORY; PRAGMA trusted_schema=OFF;",
    )?;
    Ok(db)
}

struct Owner {
    db: Connection,
    _lock: File,
}
impl Owner {
    fn new(dir: &Path) -> Result<Self> {
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.recursive(true).create(dir)?;
        ensure!(dir.symlink_metadata()?.is_dir(), "invalid controller directory");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            ensure!(
                dir.metadata()?.permissions().mode() & 0o077 == 0,
                "controller directory must be private"
            );
        }
        let lock = File::options()
            .create(true)
            .truncate(false)
            .write(true)
            .open(dir.join("owner"))?;
        lock.try_lock().context("controller already running")?;
        let db = database(dir, true)?;
        db.execute_batch(
            "DROP TABLE IF EXISTS active; DROP TABLE IF EXISTS queue;
            CREATE TABLE active(id TEXT PRIMARY KEY,stop INTEGER DEFAULT 0);
            CREATE TABLE queue(n INTEGER PRIMARY KEY AUTOINCREMENT, expires REAL, body BLOB, reply BLOB);",
        )?;
        Ok(Self { db, _lock: lock })
    }
}
impl Drop for Owner {
    fn drop(&mut self) {
        let _ = self.db.execute_batch("DELETE FROM active; DELETE FROM queue;");
    }
}

fn client(dir: &Path) -> Result<Connection> {
    let file = File::options().write(true).open(dir.join("owner"))?;
    match file.try_lock() {
        Err(fs::TryLockError::WouldBlock) => database(dir, false),
        _ => anyhow::bail!("controller is offline"),
    }
}
pub(super) fn connect(ops: &Ops, s: &Record) -> Result<Series> {
    let db = client(&directory(ops, s)?).context("start the local controller first")?;
    Ok(Series::attached(
        db.query_row("SELECT id FROM active WHERE stop=0", [], |r| r.get(0))
            .context("controller not ready")?,
    ))
}

const POLL: Duration = Duration::from_millis(20);

fn enqueue(db: &Connection, id: &str, body: &[u8], expires: f64) -> Result<i64> {
    ensure!(body.len() <= 64 * 1024 * 1024, "controller batch too large");
    ensure!(db.execute("INSERT INTO queue(expires,body) SELECT ?1,?2 FROM active WHERE id=?3 AND stop=0 AND (SELECT count(*) FROM queue)<8",
        params![expires,body,id])?==1,"controller unavailable or full");
    Ok(db.last_insert_rowid())
}

pub(super) fn exchange(remote: &Remote<'_>, id: &str, requests: &[Value], end: Instant) -> Result<Vec<Value>> {
    let dir = directory(remote.ops, remote.session)?;
    let db = client(&dir)?;
    let n = enqueue(
        &db,
        id,
        &serde_json::to_vec(requests)?,
        now() + end.saturating_duration_since(Instant::now()).as_secs_f64(),
    )?;
    let result = (|| {
        let mut check = Instant::now();
        loop {
            interrupt::check()?;
            ensure!(Instant::now() < end, "controller timed out");
            let reply: Option<Vec<u8>> = db
                .query_row(
                    "SELECT reply FROM queue,active WHERE n=?1 AND id=?2",
                    params![n, id],
                    |r| r.get(0),
                )
                .context("controller stopped")?;
            if let Some(bytes) = reply {
                ensure!(!bytes.is_empty(), "controller rejected the request or lost the stream");
                return Ok(serde_json::from_slice(&bytes)?);
            }
            if check.elapsed() >= Duration::from_secs(1) {
                client(&dir)?;
                check = Instant::now();
            }
            std::thread::sleep(POLL);
        }
    })();
    let _ = db.execute(
        "DELETE FROM queue WHERE n=?1 AND EXISTS(SELECT 1 FROM active WHERE id=?2)",
        params![n, id],
    );
    result
}

fn authorize(job: &Value, sid: &str, id: &str, requested: bool, batch: &[Value]) -> Result<()> {
    ensure!(
        job["controller_id"] == id && job["session_id"] == sid && job["worker_https"] == true,
        "wrong controller"
    );
    let path = format!("/v1/jobs/{}", job["job_id"].as_str().context("missing job")?);
    if requested && job["admission_sha256"] == worker::hash(&serde_json::to_vec(batch)?) {
        return Ok(());
    }
    let outputs = job["outputs"].as_array().context("missing outputs")?;
    ensure!(!batch.is_empty() && batch.len() <= outputs.len().max(1), "bad batch");
    for request in batch {
        let route = request["path"].as_str().context("missing route")?;
        ensure!(
            request["method"] == "GET"
                && request["body_base64"] == ""
                && (route == path
                    || route
                        .strip_prefix(&format!("{path}/artifacts/"))
                        .is_some_and(|name| super::local::flat(name).is_ok() && outputs.iter().any(|v| v == name))),
            "unexpected worker route"
        );
    }
    Ok(())
}
fn validated(remote: &Remote<'_>, id: &str, body: &[u8]) -> Result<Vec<Value>> {
    let batch: Vec<Value> = serde_json::from_slice(body)?;
    let jid = batch
        .last()
        .and_then(|r| r["path"].as_str())
        .and_then(|p| p.strip_prefix("/v1/jobs/"))
        .and_then(|p| p.split('/').next())
        .context("missing job")?;
    let job = sessions::find_job(remote.ops, jid)?;
    ensure!(job.open(), "closed job");
    authorize(
        &job.detail,
        remote.session.text("session_id"),
        id,
        job.outcome == "requested",
        &batch,
    )?;
    Ok(batch)
}

fn pump(
    db: &Connection,
    remote: &Remote<'_>,
    series: &mut Series,
    idle: Duration,
    deadline: f64,
) -> Result<&'static str> {
    let mut activity = Instant::now();
    let mut traffic = activity;
    let mut admitted = std::collections::HashSet::new();
    loop {
        interrupt::check()?;
        if now() + 1.0 >= deadline {
            return Ok("deadline");
        }
        if activity.elapsed() >= idle {
            return Ok("idle");
        }
        if db.query_row("SELECT stop FROM active", [], |r| r.get::<_, bool>(0))? {
            return Ok("requested");
        }
        let pending = db
            .query_row(
                "SELECT n,body FROM queue WHERE body IS NOT NULL ORDER BY n LIMIT 1",
                [],
                |r| Ok((r.get::<_, i64>(0)?, r.get::<_, Vec<u8>>(1)?)),
            )
            .optional()?;
        if let Some((n, body)) = pending {
            if db.execute(
                "UPDATE queue SET body=NULL WHERE n=?1 AND expires>?2",
                params![n, now()],
            )? == 0
            {
                db.execute("DELETE FROM queue WHERE n=?1", [n])?;
                continue;
            }
            let reply = if let Ok(batch) = validated(remote, &series.id, &body) {
                if batch[0]["method"] == "PUT" && !admitted.insert(worker::hash(&serde_json::to_vec(&batch)?)) {
                    db.execute("UPDATE queue SET reply=x'' WHERE n=?1", [n])?;
                    continue;
                }
                let replies = series.batch(remote, &batch)?;
                activity = Instant::now();
                traffic = activity;
                serde_json::to_vec(&replies)?
            } else {
                Vec::new()
            };
            db.execute("UPDATE queue SET reply=?1 WHERE n=?2", params![reply, n])?;
        } else if traffic.elapsed() >= Duration::from_secs(10) {
            db.execute("DELETE FROM queue WHERE expires<=?1", [now()])?;
            ping(series, remote)?;
            traffic = Instant::now();
        } else {
            std::thread::sleep(POLL);
        }
    }
}
fn ping(series: &mut Series, remote: &Remote<'_>) -> Result<()> {
    series.batch(remote, &[json!({"method":"GET","path":"/v1/session","body_base64":""})])?;
    Ok(())
}

/// Run locally until stopped. Never create, extend, or terminate a Pod.
pub fn serve(ops: &Ops, sid: &str, idle_s: u64, stop: bool) -> Result<Value> {
    let session = sessions::find_session(ops, sid)?;
    let dir = directory(ops, &session)?;
    if stop {
        ensure!(
            client(&dir)?.execute("UPDATE active SET stop=1", [])? == 1,
            "controller not ready"
        );
        return Ok(json!({"session_id":sid,"stop_requested":true}));
    }
    ensure!((1..=3600).contains(&idle_s), "idle seconds must be 1..3600");
    sessions::check_controller(&session)?;
    let deadline = session.detail["work_stop_at_unix"]
        .as_f64()
        .context("missing deadline")?;
    let owner = Owner::new(&dir)?;
    let start = Instant::now();
    let runpod = Runpod::new(&ops.settings)?;
    let pod = sessions::live_pod(&runpod, &session)?.context("Pod gone")?;
    let remote = Remote {
        ops,
        runpod: &runpod,
        pod: &pod,
        session: &session,
    };
    let mut series = Series::new();
    ping(&mut series, &remote)?;
    let mut facts = json!({"controller_id":series.id,"session_id":sid,"setup_ms":start.elapsed().as_millis(),"idle_s":idle_s,"pid":std::process::id()});
    owner.db.execute("INSERT INTO active(id) VALUES(?)", [&series.id])?;
    ops.ledger
        .record(&ops.actor, None, "trellis_controller", "ready", facts.clone())?;
    eprintln!("modelpnt controller ready for {sid}");
    let result = pump(&owner.db, &remote, &mut series, Duration::from_secs(idle_s), deadline);
    facts["requests"] = json!(series.sequence);
    facts["reason"] = json!(result.as_ref().copied().unwrap_or("interrupted"));
    drop(series);
    drop(owner);
    ops.ledger
        .record(&ops.actor, None, "trellis_controller", "stopped", facts.clone())?;
    result?;
    Ok(facts)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn one_owner_and_no_replay() -> Result<()> {
        let dir = std::env::temp_dir().join(crate::colab_jobs::request_id());
        let owner = Owner::new(&dir)?;
        assert!(Owner::new(&dir).is_err());
        owner.db.execute("INSERT INTO active(id) VALUES('first')", [])?;
        let db = client(&dir)?;
        assert!(enqueue(&db, "other", b"no", now() + 5.).is_err());
        for _ in 0..8 {
            enqueue(&db, "first", b"request", now() + 5.)?;
        }
        assert!(enqueue(&db, "first", b"full", now() + 5.).is_err());
        drop(owner);
        assert!(client(&dir).is_err());
        let second = Owner::new(&dir)?;
        assert!(enqueue(&db, "first", b"stale", now() + 5.).is_err());
        assert_eq!(
            second
                .db
                .query_row("SELECT count(*) FROM queue", [], |r| r.get::<_, i64>(0))?,
            0
        );
        drop(db);
        drop(second);
        fs::remove_dir_all(dir)?;
        Ok(())
    }
    #[test]
    fn exact_admission_and_scoped_reads() -> Result<()> {
        let batch = [json!({"method":"PUT","path":"/v1/jobs/j","body_base64":"YQ=="})];
        let job = json!({"controller_id":"c","session_id":"s","job_id":"j","worker_https":true,"outputs":["mesh.glb"],"admission_sha256":worker::hash(&serde_json::to_vec(&batch)?)});
        authorize(&job, "s", "c", true, &batch)?;
        assert!(authorize(&job, "s", "c", false, &batch).is_err());
        let mut tampered = batch;
        tampered[0]["body_base64"] = json!("Yg==");
        assert!(authorize(&job, "s", "c", true, &tampered).is_err());
        let get = |p: &str| [json!({"method":"GET","path":p,"body_base64":""})];
        authorize(&job, "s", "c", false, &get("/v1/jobs/j/artifacts/mesh.glb"))?;
        let status = get("/v1/jobs/j");
        authorize(&job, "s", "c", false, &status)?;
        assert!(authorize(&job, "x", "c", false, &status).is_err());
        assert!(authorize(&job, "s", "x", false, &status).is_err());
        for p in [
            "/v1/session",
            "/v1/jobs/k",
            "/v1/jobs/j/artifacts/other",
            "/v1/jobs/j/artifacts/../mesh.glb",
        ] {
            assert!(authorize(&job, "s", "c", false, &get(p)).is_err());
        }
        Ok(())
    }
}

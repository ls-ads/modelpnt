//! Opt-in TRELLIS I/O. One pinned SSH process owns the loopback forwarding
//! and the ephemeral Pod worker. Only timing and digest receipts reach disk.
use super::*;
use base64::{Engine, engine::general_purpose::STANDARD};
use sessions::Record;
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    process::{Child, Stdio},
    sync::mpsc,
    thread,
};

const CLIENT: &str = include_str!("../../tools/trellis_pilot/client.py");
const BRIDGE: &str = include_str!("../../tools/trellis_pilot/bridge.py");
pub(super) const FILES: [(&str, &str); 2] = [
    ("transport.py", include_str!("../../tools/trellis_pilot/transport.py")),
    ("worker.py", include_str!("../../tools/trellis_pilot/worker.py")),
];

pub(super) fn hash(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

struct Guard(Child);
impl Drop for Guard {
    fn drop(&mut self) {
        self.0.stdin.take();
        self.0.kill().ok();
        self.0.wait().ok();
    }
}

fn limit(end: Instant) -> Result<Duration> {
    end.checked_duration_since(Instant::now())
        .context("worker deadline reached")
}

fn request(method: &str, path: &str, data: &[u8]) -> Value {
    json!({"method":method,"path":path,"body_base64":STANDARD.encode(data)})
}

fn decoded(reply: &Value) -> Result<Vec<u8>> {
    ensure!(
        matches!(reply["status"].as_u64(), Some(200..=202)),
        "worker refused request (HTTP {})",
        reply["status"].as_u64().unwrap_or_default()
    );
    STANDARD
        .decode(reply["body_base64"].as_str().context("missing HTTPS body")?)
        .context("invalid HTTPS body")
}

fn client(input: Value, end: Instant) -> Result<Vec<Value>> {
    let mut child = Guard(
        crate::child::pilot_python()
            .args(["-I", "-B", "-c", CLIENT])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .context("cannot start the local private HTTPS client")?,
    );
    let mut sink = child.0.stdin.take().context("missing client stdin")?;
    let source = child.0.stdout.take().context("missing client stdout")?;
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let mut data = Vec::new();
        let wrote = serde_json::to_writer(&mut sink, &input).is_ok();
        drop(sink);
        if wrote && source.take(115 << 20).read_to_end(&mut data).is_ok() {
            tx.send(data).ok();
        }
    });
    let bytes = rx
        .recv_timeout(limit(end)?)
        .context("private HTTPS transfer interrupted")?;
    serde_json::from_slice(&bytes).map_err(|_| anyhow!("private HTTPS client failed"))
}

fn round_trip(ops: &Ops, runpod: &Runpod, pod: &Instance, session: &Record, requests: &[Value]) -> Result<Vec<Value>> {
    let left = session.detail["work_stop_at_unix"]
        .as_f64()
        .context("no worker deadline")?
        - now();
    ensure!(
        left > 1.0 && session.detail["worker_https"] == true,
        "private worker unavailable"
    );
    let end = Instant::now() + Duration::from_secs_f64(left.min(170.0));
    let (args, _, _) = crate::tunnel::pinned(ops, runpod, pod)?;
    let local = TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port();
    let forward = format!("127.0.0.1:{local}:127.0.0.1:{local}");
    let work = if session.detail["worker_base_image"] == true {
        let id = session.text("session_id");
        let suffix = id.strip_prefix("ps-").context("invalid worker session")?;
        ensure!(
            suffix.len() == 12 && suffix.bytes().all(|c| c.is_ascii_hexdigit()),
            "invalid session ID"
        );
        format!("{}/work", run_dir(id))
    } else {
        format!("{PREBUILT_ROOT}/trellis2-512")
    };
    let command = format!(
        "{work}/env/bin/python -I -B -u -c 'import base64;exec(base64.b64decode(\"{}\"))'",
        STANDARD.encode(BRIDGE)
    );
    let mut child = Guard(
        crate::child::ssh(crate::tunnel::ssh_program())
            .args([
                "-T",
                "-a",
                "-x",
                "-F",
                "none",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=20",
                "-o",
                "ExitOnForwardFailure=yes",
                "-L",
                &forward,
            ])
            .args(args)
            .arg(command)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .context("private worker SSH launch failed")?,
    );
    let source = child.0.stdout.take().context("missing SSH stdout")?;
    let mut sink = child.0.stdin.take().context("missing SSH stdin")?;
    let info = json!({"folder":run_dir(session.text("session_id")), "location":session.detail["location"],
        "port":local, "recipe_digest":session.text("sha256"), "hashes":session.detail["worker_files"]});
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let mut line = String::new();
        if writeln!(sink, "{info}").is_ok() && BufReader::new(source.take(512)).read_line(&mut line).is_ok() {
            tx.send((sink, line)).ok();
        }
    });
    let (_pipe, line) = rx
        .recv_timeout(limit(end)?.min(Duration::from_secs(45)))
        .context("private SSH worker timed out")?;
    let auth: Value = serde_json::from_str(&line)
        .map_err(|_| anyhow!("SSH worker could not initialize, check session readiness and pins"))?;
    let input = json!({"local_port":local,"remote_port":local,"fingerprint":auth["fingerprint"],"secret":auth["secret"],"requests":requests});
    let replies = client(input, end)?;
    for reply in &replies {
        ensure!(
            matches!(reply["status"].as_u64(), Some(200..=202)),
            "private worker response HTTP {}",
            reply["status"].as_u64().unwrap_or_default()
        );
    }
    ensure!(requests.len() == replies.len(), "incomplete worker response");
    Ok(replies)
}

pub(super) struct Remote<'a> {
    pub ops: &'a Ops,
    pub runpod: &'a Runpod,
    pub pod: &'a Instance,
    pub session: &'a Record,
}

impl Remote<'_> {
    pub fn admit(&self, id: &str, data: &[u8], params: &Value, max_run_s: i64) -> Result<Value> {
        let sha = hash(data);
        let manifest = json!({"version":1,"session_id":self.session.text("session_id"),"recipe":"trellis2-512",
            "recipe_sha256": self.session.text("sha256"), "inputs":{"source.png":{"bytes":data.len(),"sha256":sha}},
            "params":params,"max_run_s":max_run_s});
        let requests = [
            request("PUT", &format!("/v1/blobs/{sha}"), data),
            request("PUT", &format!("/v1/jobs/{id}"), manifest.to_string().as_bytes()),
        ];
        let replies = round_trip(self.ops, self.runpod, self.pod, self.session, &requests)?;
        let receipt: Value = serde_json::from_slice(&decoded(&replies[1])?).context("invalid admission receipt")?;
        ensure!(
            receipt["job_id"] == id && receipt["state"] == "queued",
            "unexpected worker admission"
        );
        Ok(
            json!({"queued":true,"queue_position":receipt["position"].as_u64(),"upload_ms":replies[0]["total_ms"][0].as_u64()}),
        )
    }

    pub fn collect(&self, id: &str, names: &[String], cache: &std::path::Path) -> Result<Value> {
        let requests: Vec<_> = names
            .iter()
            .map(|n| request("GET", &format!("/v1/jobs/{id}/artifacts/{n}"), &[]))
            .collect();
        let replies = round_trip(self.ops, self.runpod, self.pod, self.session, &requests)?;
        let mut facts = json!({});
        for (name, reply) in names.iter().zip(replies) {
            super::local::flat(name)?;
            let bytes = decoded(&reply)?;
            let sha = hash(&bytes);
            ensure!(reply["sha256"] == sha, "artifact checksum failed");
            std::fs::File::create_new(cache.join(name))?.write_all(&bytes)?;
            facts[name] = json!({"sha256":sha,"bytes":bytes.len(),"ms":reply["total_ms"][0].as_u64()});
        }
        Ok(facts)
    }
}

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

fn start_client(stream: bool) -> Result<Guard> {
    Ok(Guard(
        crate::child::pilot_python()
            .args(["-I", "-B", "-c", CLIENT])
            .args(stream.then_some("--stream"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .context("cannot start the local private HTTPS client")?,
    ))
}

fn client(input: Value, end: Instant) -> Result<Vec<Value>> {
    let mut child = start_client(false)?;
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

struct Tunnel {
    _child: Guard,
    _pipe: std::process::ChildStdin,
}

fn tunnel(
    ops: &Ops,
    runpod: &Runpod,
    pod: &Instance,
    session: &Record,
    persistent: bool,
) -> Result<(Tunnel, Value, Instant)> {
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
        "persistent":persistent,"port":local, "recipe_digest":session.text("sha256"), "hashes":session.detail["worker_files"]});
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
    let input =
        json!({"local_port":local,"remote_port":local,"fingerprint":auth["fingerprint"],"secret":auth["secret"]});
    Ok((Tunnel { _child: child, _pipe }, input, end))
}

fn checked(replies: Vec<Value>, count: usize) -> Result<Vec<Value>> {
    for reply in &replies {
        ensure!(
            matches!(reply["status"].as_u64(), Some(200..=202)),
            "private worker response HTTP {}",
            reply["status"].as_u64().unwrap_or_default()
        );
    }
    ensure!(count == replies.len(), "incomplete worker response");
    Ok(replies)
}

// Only this thread holds the client pipes. Dropping the scope kills both
// children, unblocking all reads even if the remote endpoint stopped replying.
struct Stream {
    _tunnel: Tunnel,
    _child: Guard,
    send: mpsc::Sender<Value>,
    receive: mpsc::Receiver<Vec<u8>>,
    pod_id: String,
    session_id: String,
}

impl Stream {
    fn connect(remote: &Remote<'_>) -> Result<Self> {
        let (ssh, config, _) = tunnel(remote.ops, remote.runpod, remote.pod, remote.session, true)?;
        let mut child = start_client(true)?;
        let mut sink = child.0.stdin.take().context("missing stream stdin")?;
        let mut source = BufReader::new(child.0.stdout.take().context("missing stream stdout")?);
        let (send, requests) = mpsc::channel::<Value>();
        let (tx, receive) = mpsc::channel();
        thread::spawn(move || {
            if writeln!(sink, "{config}").is_err() {
                return;
            }
            for request in requests {
                let mut data = Vec::new();
                if writeln!(sink, "{request}").is_err()
                    || source.by_ref().take(115 << 20).read_until(b'\n', &mut data).is_err()
                    || data.last() != Some(&b'\n')
                    || tx.send(data).is_err()
                {
                    break;
                }
            }
        });
        Ok(Self {
            _tunnel: ssh,
            _child: child,
            send,
            receive,
            pod_id: remote.pod.id.clone(),
            session_id: remote.session.text("session_id").to_owned(),
        })
    }
}

pub(super) struct Series {
    relay: bool,
    stream: Option<Stream>,
    pub id: String,
    pub sequence: u64,
}

impl Series {
    pub fn new() -> Self {
        Self {
            relay: false,
            stream: None,
            id: colab_jobs::request_id(),
            sequence: 0,
        }
    }
    pub(super) fn attached(id: String) -> Self {
        Self {
            relay: true,
            id,
            ..Self::new()
        }
    }
    pub(super) fn batch(&mut self, remote: &Remote<'_>, requests: &[Value]) -> Result<Vec<Value>> {
        let left = remote.session.detail["work_stop_at_unix"]
            .as_f64()
            .context("no work deadline")?
            - now();
        ensure!(left > 1.0, "worker session expired");
        let end = Instant::now() + Duration::from_secs_f64(left.min(170.0));
        if self.relay {
            let replies = checked(
                super::controller::exchange(remote, &self.id, requests, end)?,
                requests.len(),
            )?;
            self.sequence = replies
                .last()
                .and_then(|r| r["connection_seq"].as_u64())
                .context("missing sequence")?;
            return Ok(replies);
        }
        if self.stream.is_none() {
            ensure!(self.sequence == 0, "cannot resume a broken worker stream");
            self.stream = Some(Stream::connect(remote)?);
        }
        let stream = self.stream.as_ref().context("missing worker stream")?;
        ensure!(
            stream.pod_id == remote.pod.id && stream.session_id == remote.session.text("session_id"),
            "worker session changed"
        );
        stream
            .send
            .send(json!({"requests":requests}))
            .map_err(|_| anyhow!("closed worker input"))?;
        let data = stream
            .receive
            .recv_timeout(limit(end)?)
            .context("worker connection interrupted")?;
        let replies = checked(
            serde_json::from_slice(&data).map_err(|_| anyhow!("invalid worker stream reply"))?,
            requests.len(),
        )?;
        for reply in &replies {
            self.sequence += 1;
            ensure!(
                reply["connection_seq"] == self.sequence,
                "unexpected HTTPS request sequence"
            );
        }
        Ok(replies)
    }
}

pub(super) struct Remote<'a> {
    pub ops: &'a Ops,
    pub runpod: &'a Runpod,
    pub pod: &'a Instance,
    pub session: &'a Record,
}

impl Remote<'_> {
    fn exchange(&self, series: Option<&mut Series>, requests: &[Value]) -> Result<Vec<Value>> {
        if let Some(connection) = series {
            return connection.batch(self, requests);
        }
        let (_ssh, mut input, end) = tunnel(self.ops, self.runpod, self.pod, self.session, false)?;
        input["requests"] = json!(requests);
        checked(client(input, end)?, requests.len())
    }

    pub fn status(&self, series: &mut Series, id: &str) -> Result<Value> {
        let reply = self.exchange(Some(series), &[request("GET", &format!("/v1/jobs/{id}"), &[])])?;
        let report: Value = serde_json::from_slice(&decoded(&reply[0])?).context("invalid worker status")?;
        ensure!(report["job_id"] == id, "wrong job in worker reply");
        Ok(report)
    }

    pub fn admission(&self, id: &str, data: &[u8], params: &Value, max_run_s: i64) -> [Value; 2] {
        let sha = hash(data);
        let manifest = json!({"version":1,"session_id":self.session.text("session_id"),"recipe":"trellis2-512",
            "recipe_sha256": self.session.text("sha256"), "inputs":{"source.png":{"bytes":data.len(),"sha256":sha}},
            "params":params,"max_run_s":max_run_s});
        [
            request("PUT", &format!("/v1/blobs/{sha}"), data),
            request("PUT", &format!("/v1/jobs/{id}"), manifest.to_string().as_bytes()),
        ]
    }

    pub fn admit(&self, series: Option<&mut Series>, id: &str, requests: &[Value; 2]) -> Result<Value> {
        let replies = self.exchange(series, requests)?;
        let receipt: Value = serde_json::from_slice(&decoded(&replies[1])?).context("invalid admission receipt")?;
        ensure!(
            receipt["job_id"] == id && receipt["state"] == "queued",
            "unexpected worker admission"
        );
        Ok(
            json!({"queued":true,"connection_seq":replies[1]["connection_seq"],"queue_position":receipt["position"].as_u64(),"upload_ms":replies[0]["total_ms"][0].as_u64()}),
        )
    }

    pub fn collect(
        &self,
        series: Option<&mut Series>,
        id: &str,
        names: &[String],
        cache: &std::path::Path,
    ) -> Result<Value> {
        let requests: Vec<_> = names
            .iter()
            .map(|n| request("GET", &format!("/v1/jobs/{id}/artifacts/{n}"), &[]))
            .collect();
        let replies = self.exchange(series, &requests)?;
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

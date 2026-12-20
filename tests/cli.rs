//! The binary end to end against a local stand-in for the Runpod API:
//! deploy, status, stop, a second deploy refused, terminate, and the
//! ledger and events left behind. No network, no real keys.

// A release binary ignores the test config folder and would read and write
// the person's real config, so these tests build only in a debug profile.
#[cfg(not(debug_assertions))]
compile_error!("run the CLI tests in a debug build: a release binary uses your real per-user config");

use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    path::PathBuf,
    process::Command,
    sync::{Arc, Mutex},
    thread,
};

use serde_json::{Value, json};

/// Method, path and body of each request the stand-in saw.
type Seen = Arc<Mutex<Vec<(String, String, Value)>>>;

/// Answer Runpod-shaped requests and remember what was asked.
fn stand_in() -> (String, Seen) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = seen.clone();
    // A loopback port nothing listens on, for the one Pod with an SSH
    // address: a real ssh to it fails at once.
    let closed = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    thread::spawn(move || {
        let mut status = "RUNNING".to_string();
        let mut stop_at = Value::Null;
        let mut image = "ghcr.io/ls-ads/runpod-qwen4-35b-a3b-nvfp4-abliterated@sha256:85adbe3ef21117f7f55e6664e0aecc659f9da280a968dedd579309f14bdb79b8".to_string();
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut first = String::new();
            reader.read_line(&mut first).unwrap();
            let (mut length, mut auth) = (0, String::new());
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line.trim().is_empty() {
                    break;
                }
                let lower = line.to_ascii_lowercase();
                if let Some(v) = lower.strip_prefix("content-length:") {
                    length = v.trim().parse().unwrap();
                }
                if lower.starts_with("authorization:") {
                    auth = line.trim().to_string();
                }
            }
            let mut body = vec![0; length];
            reader.read_exact(&mut body).unwrap();
            let body: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
            let mut parts = first.split_whitespace();
            let (method, path) = (parts.next().unwrap().to_string(), parts.next().unwrap().to_string());
            assert_eq!(
                auth.to_ascii_lowercase(),
                "authorization: bearer rpa_test",
                "every call carries the key"
            );
            log.lock().unwrap().push((method.clone(), path.clone(), body.clone()));
            // The Pod holds the stop time its create asked for, as Runpod
            // does, and reports it; none means null.
            if method == "POST" && path == "/pods" {
                stop_at = body["stopAt"].clone();
            }
            // switch replaces the image on the same Pod, and the Pod keeps it.
            if method == "PATCH" && path == "/pods/pod123" {
                image = body["image"].as_str().unwrap_or(&image).to_string();
            }
            let pod = |status: &str| {
                json!({"id": "pod123", "name": "modelpnt-qwen4", "status": status, "dataCenterId": "EUR-NO-1",
                       "image": image, "stopAt": stop_at,
                       "cost": 0.89, "mounts": {"network": [{"volumeId": "vol1", "path": "/runpod-volume"}]}})
            };
            let reply = match (method.as_str(), path.as_str()) {
                ("POST", "/pods") => pod("RUNNING"),
                ("GET", "/pods/pod123") => pod(&status),
                ("GET", "/pods") => json!([pod(&status)]),
                ("PATCH", "/pods/pod123") => pod(&status),
                ("DELETE", "/network-volumes/vol1" | "/network-volumes/vol2") => json!({}),
                ("POST", "/network-volumes") => json!({"id": "vol2", "name": "cache", "dataCenterId": "EUR-NO-1",
                                                      "size": 75, "type": "STANDARD"}),
                ("GET", "/network-volumes") => json!([{"id": "vol1", "name": "cache", "dataCenterId": "EUR-NO-1",
                                                       "size": 75, "type": "STANDARD"}]),
                ("GET", "/catalog/datacenters?include=GPU_AVAILABILITY") => json!({"dataCenters": [
                    {"id": "EUR-NO-1", "region": "EUROPE", "networkVolumeTypes": ["STANDARD"],
                     "networkVolumePrice": {"standardPerGbMonth": 0.07}}]}),
                // CPU Pods, which fill a model cache.
                ("GET", "/catalog/cpus?include=AVAILABILITY&product=POD") => json!({"cpus": [
                    {"id": "cpu3c", "vcpu": {"min": 2, "max": 32}, "price": {"securePerVcpu": 0.03},
                     "dataCenters": [{"id": "EUR-NO-1", "availability": "HIGH"}]}]}),
                // A command in the Pod: a cache fill's exit file reads 0, so
                // the fill has finished; anything else echoes its command.
                ("POST", "/pods/pod123/exec") => {
                    let command: Vec<&str> = body["command"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(Value::as_str)
                        .collect();
                    let stdout = if command.first() == Some(&"cat") {
                        "0".to_string()
                    } else {
                        format!("ran {}", command.join(" "))
                    };
                    json!({"exitCode": 0, "stdout": stdout})
                }
                ("POST", "/pods/pod123/action") => {
                    status = match body["action"].as_str() {
                        Some("stop") => "EXITED".into(),
                        Some("terminate") => "TERMINATED".into(),
                        _ => "RUNNING".into(),
                    };
                    pod(&status)
                }
                // A second Pod, the only one with an SSH address.
                ("GET", "/pods/pod456") => json!({"id": "pod456", "name": "modelpnt-sshy", "status": "RUNNING",
                    "dataCenterId": "EUR-NO-1", "image": image, "cost": 0.89,
                    "ssh": {"direct": {"host": "127.0.0.1", "port": closed, "username": "root"}}}),
                ("POST", "/pods/pod456/exec") => json!({"exitCode": 0,
                    "stdout": "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIGl4dGVzdGtleXRlc3RrZXl0ZXN0a2V5dGVzdGtl root@pod"}),
                _ => json!({"code": "not_found"}),
            };
            let text = reply.to_string();
            let code = if reply["code"] == "not_found" {
                "404 Not Found"
            } else {
                "200 OK"
            };
            write!(stream, "HTTP/1.1 {code}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}", text.len()).unwrap();
        }
    });
    (base, seen)
}

struct Run {
    home: PathBuf,
    env_file: PathBuf,
    api: String,
}

impl Run {
    fn new(api: String, label: &str) -> Run {
        let home = std::env::temp_dir().join(format!("modelpnt-cli-{}-{label}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        std::fs::create_dir_all(&home).unwrap();
        let env_file = home.join("test.env");
        std::fs::write(
            &env_file,
            "RUNPOD_API_KEY=rpa_test\nQW_API_KEY=abcdefghijklmnopqrstuvwxyz0123456789\nRUNPOD_DATACENTER=EUR-NO-1\nRUNPOD_VOLUME_ID=vol1\n",
        )
        .unwrap();
        Run { home, env_file, api }
    }

    /// Run with `--json`, as an agent's script would.
    fn modelpnt(&self, args: &[&str]) -> (bool, String, String) {
        let mut with_json = vec!["--json"];
        with_json.extend_from_slice(args);
        let out = self.raw(&with_json);
        (
            out.status.success(),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    }

    /// Serve MCP with these lines on stdin; the replies, one per line.
    fn serve(&self, lines: &[Value]) -> Vec<Value> {
        self.serve_with(&[], lines)
    }

    /// Serve MCP with launch flags, such as `--allow-bench`.
    fn serve_with(&self, flags: &[&str], lines: &[Value]) -> Vec<Value> {
        let mut args = vec!["mcp"];
        args.extend_from_slice(flags);
        let mut child = self
            .command(&args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        {
            let mut input = child.stdin.take().unwrap();
            for line in lines {
                writeln!(input, "{line}").unwrap();
            }
        }
        let out = child.wait_with_output().unwrap();
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    fn raw(&self, args: &[&str]) -> std::process::Output {
        self.command(args).stdin(std::process::Stdio::null()).output().unwrap()
    }

    /// Run a command that starts a program a test just placed. On Linux a
    /// newly written program can be briefly "busy" while another test
    /// thread's fork still holds it open for writing; that is the tests'
    /// race, not modelpnt's, so it is tried again.
    fn output_placed(&self, args: &[&str], path: &std::ffi::OsStr) -> std::process::Output {
        self.output_placed_with(args, path, &[])
    }

    /// `output_placed` with these variables exported to modelpnt too.
    fn output_placed_with(
        &self,
        args: &[&str],
        path: &std::ffi::OsStr,
        exported: &[(&str, &str)],
    ) -> std::process::Output {
        for _ in 0..20 {
            let out = self
                .command(args)
                .envs(exported.iter().copied())
                .env("PATH", path)
                .stdin(std::process::Stdio::null())
                .output()
                .unwrap();
            if !String::from_utf8_lossy(&out.stderr).contains("Text file busy") {
                return out;
            }
            thread::sleep(std::time::Duration::from_millis(100));
        }
        panic!("the placed program stayed busy");
    }

    /// The folder of stand-in programs, the only one on a test's PATH.
    fn bin(&self) -> PathBuf {
        let bin = self.home.join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        bin
    }

    /// Every run is contained, so even a mistake cannot reach the person's
    /// real programs, settings or credential store. The binary starts from
    /// an empty environment, so nothing exported here (a key, a token, an
    /// editor) reaches it, and gets back only: PATH holding the test's
    /// stand-ins alone; ssh as the stand-in's path (Windows would otherwise
    /// use its own OpenSSH); every home, settings and temporary folder
    /// inside the test's own; the credential store off. On Windows the few
    /// system variables a program needs to start are kept. This is the only
    /// place a test starts the binary. (family test rule)
    fn bare(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_modelpnt"));
        let decoy = self.home.join("decoy");
        let temp = self.home.join("tmp");
        std::fs::create_dir_all(&temp).unwrap();
        let ssh = if cfg!(windows) { "ssh.cmd" } else { "ssh" };
        command.env_clear();
        for name in ["SystemRoot", "windir", "SystemDrive"] {
            if let Some(value) = std::env::var_os(name) {
                command.env(name, value);
            }
        }
        for name in [
            "HOME",
            "USERPROFILE",
            "APPDATA",
            "LOCALAPPDATA",
            "XDG_CONFIG_HOME",
            "XDG_DATA_HOME",
            "XDG_STATE_HOME",
            "XDG_CACHE_HOME",
        ] {
            command.env(name, &decoy);
        }
        command
            .env("TEMP", &temp)
            .env("TMP", &temp)
            .env("TMPDIR", &temp)
            .env("PATH", self.bin())
            .env("MODELPNT_TEST_SSH", self.bin().join(ssh))
            .env("MODELPNT_HOME", &self.home)
            // The per-user config folder is asked of the OS; only a debug
            // build takes this test folder instead. (A12)
            .env("MODELPNT_TEST_OS_HOME", self.home.join("os"))
            .env("MODELPNT_KEYRING", "off")
            .env("MODELPNT_RUNPOD_API", &self.api);
        command
    }

    /// `bare` with the test's env file and these arguments.
    fn command(&self, args: &[&str]) -> Command {
        let mut command = self.bare();
        command.args(["--env-file", self.env_file.to_str().unwrap()]).args(args);
        command
    }

    /// Allow agent powers for this ledger in the per-user config, as the
    /// person would at a terminal (off one, `config set ledger` refuses).
    fn allow(&self, powers: &str) {
        let key = modelpnt::machine::ledger_key(&self.home.join("modelpnt.sqlite3"));
        let dir = self.home.join("os").join("modelpnt");
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("config.ini");
        let text = std::fs::read_to_string(&file).unwrap_or_default();
        std::fs::write(&file, format!("{text}\n[ledger {key}]\nallow = {powers}\n")).unwrap();
    }

    /// Drop a setting from the env file, so the config or a default applies.
    fn unset(&self, name: &str) {
        let text = std::fs::read_to_string(&self.env_file).unwrap();
        let kept: String = text
            .lines()
            .filter(|l| !l.starts_with(&format!("{name}=")))
            .map(|l| format!("{l}\n"))
            .collect();
        std::fs::write(&self.env_file, kept).unwrap();
    }

    /// Add a setting to the env file.
    fn set(&self, name: &str, value: &str) {
        let text = std::fs::read_to_string(&self.env_file).unwrap();
        std::fs::write(&self.env_file, format!("{text}{name}={value}\n")).unwrap();
    }

    /// Every ledger event, newest first.
    fn events(&self) -> Vec<Value> {
        let (ok, out, err) = self.modelpnt(&["event", "list", "--limit", "500"]);
        assert!(ok, "{err}");
        serde_json::from_str::<Value>(&out).unwrap()["items"]
            .as_array()
            .unwrap()
            .clone()
    }
}

/// A tools/call request.
fn tool_call(id: u32, name: &str, arguments: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "method": "tools/call", "params": {"name": name, "arguments": arguments}})
}

/// The MCP handshake a session starts with, naming the client.
fn initialize() -> Value {
    json!({"jsonrpc": "2.0", "id": 0, "method": "initialize",
           "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}}})
}

/// Whether the reply to request `id` is an error, and its text.
fn tool_text(replies: &[Value], id: u32) -> (bool, String) {
    let reply = replies
        .iter()
        .find(|r| r["id"] == id)
        .unwrap_or_else(|| panic!("no reply {id}: {replies:?}"));
    (
        reply["result"]["isError"] == true,
        reply["result"]["content"][0]["text"].as_str().unwrap_or("").to_string(),
    )
}

/// A stand-in for the engine behind the tunnel: it lists the model, refuses
/// a request without a key, streams, and makes the smoke test's tool call.
/// Anything else gets a plain answer with no tool call. Returns its port.
fn engine_stand_in() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut first = String::new();
            // A readiness probe connects and says nothing.
            if reader.read_line(&mut first).unwrap_or(0) == 0 {
                continue;
            }
            let (mut length, mut keyed) = (0, false);
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line.trim().is_empty() {
                    break;
                }
                let lower = line.to_ascii_lowercase();
                if let Some(v) = lower.strip_prefix("content-length:") {
                    length = v.trim().parse().unwrap_or(0);
                }
                keyed |= lower.starts_with("authorization: bearer abcdefghijklmnopqrstuvwxyz0123456789");
            }
            let mut body = vec![0; length];
            let _ = reader.read_exact(&mut body);
            let body: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
            let path = first.split_whitespace().nth(1).unwrap_or("").to_string();
            let (status, kind, text) = if !keyed {
                (
                    "401 Unauthorized",
                    "application/json",
                    json!({"error": "no key"}).to_string(),
                )
            } else if path == "/v1/models" {
                (
                    "200 OK",
                    "application/json",
                    json!({"object": "list", "data": [{"id": "qwen4-35b-a3b", "owned_by": "qwengine",
                                                         "max_model_len": 65536}]})
                    .to_string(),
                )
            } else if body["stream"] == true {
                let chunk = json!({"choices": [{"delta": {"content": "READY"}}]});
                (
                    "200 OK",
                    "text/event-stream",
                    format!("data: {chunk}\n\ndata: [DONE]\n\n"),
                )
            } else if body["messages"][0]["content"]
                .as_str()
                .is_some_and(|m| m.contains("record_status"))
            {
                let call = json!({"type": "function", "function": {"name": "record_status",
                                                                     "arguments": "{\"status\": \"ready\"}"}});
                (
                    "200 OK",
                    "application/json",
                    json!({"choices": [{"message": {"role": "assistant", "tool_calls": [call]}}]}).to_string(),
                )
            } else {
                (
                    "200 OK",
                    "application/json",
                    json!({"choices": [{"message": {"role": "assistant", "content": "I would rather not."}}],
                           "usage": {"completion_tokens": 5}})
                    .to_string(),
                )
            };
            let _ = write!(
                stream,
                "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
                text.len()
            );
        }
    });
    port
}

#[test]
fn a_deployment_lives_and_dies_in_the_ledger() {
    let (api, seen) = stand_in();
    let run = Run::new(api, "life");

    // Without --yes, deploy shows what it would create and spends nothing:
    // the preset and who made it, the recipe, GPU and price. (IFACE-022)
    let (ok, out, err) = run.modelpnt(&["deploy"]);
    assert!(ok, "{err}");
    let plan: Value = serde_json::from_str(&out).unwrap();
    assert!(plan["preset_text"].as_str().unwrap().contains("QW_KV = k8v8"), "{plan}");
    assert_eq!(
        plan["preset_added"]["actor"],
        "this deploy, from the recipe and your settings"
    );
    assert_eq!(plan["gpu"], "NVIDIA GeForce RTX 5090");
    assert!(plan["price_per_hr"].is_null() && plan["confirm"].as_str().unwrap().contains("--yes"));
    assert!(seen.lock().unwrap().is_empty(), "a plan asks nothing of the provider");
    assert!(!out.contains("abcdefghijklmnopqrstuvwxyz0123456789"));
    let planned_id = plan["preset_id"].clone();
    let (ok, out, err) = run.modelpnt(&["deploy", "--yes"]);
    assert!(ok, "{err}");
    let deployed: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(deployed["deployment"]["resource_id"], "pod123");
    assert_eq!(
        deployed["deployment"]["preset_id"], planned_id,
        "the plan shows what is deployed"
    );
    assert!(
        deployed["deployment"]["preset_id"]
            .as_str()
            .is_some_and(|c| c.len() == 12)
    );

    // The create body carries the engine settings and the key, but the key
    // never reaches our output or the ledger.
    // The name is checked against the provider's listing first. (OPS-003)
    let create = {
        let seen = seen.lock().unwrap();
        assert_eq!((seen[0].0.as_str(), seen[0].1.as_str()), ("GET", "/pods"));
        seen.iter()
            .find(|(m, p, _)| m == "POST" && p == "/pods")
            .unwrap()
            .2
            .clone()
    };
    assert_eq!(create["env"]["QW_KV"], "k8v8");
    assert_eq!(create["gpu"]["id"], "NVIDIA GeForce RTX 5090");
    assert!(!out.contains("abcdefghijklmnopqrstuvwxyz0123456789"));

    let (ok, _, err) = run.modelpnt(&["deploy", "--yes"]);
    assert!(
        !ok && err.contains("already exists"),
        "a second deploy is refused: {err}"
    );

    // filepnt is registered through its own `config set`, and granting
    // powers prints both halves of the grant. (IFACE-015)
    let (ok, out, err) = run.modelpnt(&["install", "filepnt"]);
    assert!(ok, "{err}");
    let filepnt: Value = serde_json::from_str(&out).unwrap();
    let words: Vec<&str> = filepnt["command"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert_eq!(&words[..4], ["filepnt", "config", "set", "modelpnt-qwen4"]);
    assert!(words.contains(&"--key-env") && words.contains(&"--model") && !words.contains(&"--api-key-env"));
    assert!(
        filepnt["how"].as_str().unwrap().contains("--model modelpnt-qwen4"),
        "{filepnt}"
    );
    // The older `--allow LIST` is still accepted; its flags pass through,
    // and only content takes the ledger's allowance. (IFACE-026, IFACE-027)
    let (ok, out, err) = run.modelpnt(&[
        "install",
        "mcp-claude-code",
        "--print",
        "--allow",
        "lifecycle,bench,content",
    ]);
    assert!(ok, "{err}");
    let mcp: Value = serde_json::from_str(&out).unwrap();
    let command = mcp["command"].to_string();
    assert!(
        command.contains("--allow-content")
            && command.contains("--allow-lifecycle")
            && command.contains("--allow-bench"),
        "{mcp}"
    );
    assert_eq!(mcp["allowance"], "modelpnt config set ledger --allow content");
    let (ok, _, err) = run.modelpnt(&["install", "filepnt", "--allow", "deploy"]);
    assert!(!ok && err.contains("MCP server"), "{err}");

    let (ok, out, _) = run.modelpnt(&["stop"]);
    assert!(ok);
    assert!(out.contains("EXITED"));
    let (_, out, _) = run.modelpnt(&["deployment", "list"]);
    assert!(out.contains("EXITED"));

    // Starting resumes billing, so it is confirmed. (LIFE-001, IFACE-019)
    let (ok, _, err) = run.modelpnt(&["start"]);
    assert!(!ok && err.contains("--yes"), "start needs --yes: {err}");
    let (ok, out, err) = run.modelpnt(&["start", "--yes"]);
    assert!(ok && out.contains("RUNNING"), "{err}");
    // Restarting and switching interrupt a serving model: confirmed too.
    let (ok, _, err) = run.modelpnt(&["restart"]);
    assert!(
        !ok && err.contains("--yes"),
        "restart needs --yes off a terminal: {err}"
    );
    let (ok, _, err) = run.modelpnt(&["restart", "--yes"]);
    assert!(ok, "{err}");
    let (ok, _, err) = run.modelpnt(&["switch", "--runtime", "vllm"]);
    assert!(!ok && err.contains("--yes"), "{err}");
    // A preset recorded before the switch no longer describes the Pod.
    {
        let ledger = modelpnt::ledger::Ledger::open(&run.home.join("modelpnt.sqlite3")).unwrap();
        let mut d = ledger.deployment("qwen4").unwrap().unwrap();
        d.config_id = Some("1ca48878f115".into());
        ledger.save_deployment(&d).unwrap();
    }
    // Switching puts the other runtime's pinned image on the same Pod.
    let (ok, out, err) = run.modelpnt(&["switch", "--runtime", "vllm", "--yes"]);
    assert!(ok, "{err}");
    let after = modelpnt::ledger::Ledger::open(&run.home.join("modelpnt.sqlite3"))
        .unwrap()
        .deployment("qwen4")
        .unwrap()
        .unwrap();
    assert_eq!(after.config_id, None, "so an experiment variant matching it is applied");
    let patch = seen
        .lock()
        .unwrap()
        .iter()
        .rev()
        .find(|(m, _, _)| m == "PATCH")
        .cloned()
        .unwrap();
    assert!(patch.2["image"].as_str().unwrap().contains("@sha256:"), "{out}");
    let (_, shown, _) = run.modelpnt(&["deployment", "show"]);
    assert!(shown.contains("vllm"), "{shown}");
    // Adopting the same Pod again under its name re-records it; under a
    // name that points elsewhere it is refused.
    let (ok, _, err) = run.modelpnt(&["adopt", "--resource-id", "pod123"]);
    assert!(ok, "{err}");
    let (ok, _, err) = run.modelpnt(&["adopt", "--resource-id", "pod999"]);
    assert!(!ok && err.contains("already points at"), "{err}");
    let (ok, _, _) = run.modelpnt(&["stop"]);
    assert!(ok);

    let (ok, _, err) = run.modelpnt(&["terminate"]);
    assert!(!ok && err.contains("--yes"), "terminate needs --yes");
    let (ok, _, err) = run.modelpnt(&["volume", "remove", "vol1", "--yes"]);
    assert!(
        !ok && err.contains("terminate it first"),
        "a volume in use is kept: {err}"
    );
    // Every volume shows what it costs a month, since it bills until removed.
    let (ok, out, err) = run.modelpnt(&["volume", "list"]);
    assert!(ok, "{err}");
    let volumes: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(volumes["items"][0]["monthly_usd"], 5.25, "{out}");
    let (ok, out, _) = run.modelpnt(&["terminate", "--yes"]);
    assert!(ok && out.contains("volume_kept"));
    // A script (stdin is not a terminal) is limited like an agent: it may
    // remove only a volume modelpnt made. (A16)
    let (ok, _, err) = run.modelpnt(&["volume", "remove", "vol1", "--yes"]);
    assert!(!ok && err.contains("agent or a script"), "{err}");
    modelpnt::ledger::Ledger::open(&run.home.join("modelpnt.sqlite3"))
        .unwrap()
        .save_volume(&modelpnt::ledger::OwnedVolume {
            volume_id: "vol1".into(),
            provider: "runpod".into(),
            data_center: "EUR-NO-1".into(),
            size_gb: 75,
            volume_type: "STANDARD".into(),
            price_gb_month: None,
        })
        .unwrap();
    let (ok, out, err) = run.modelpnt(&["volume", "remove", "vol1", "--yes"]);
    assert!(ok && out.contains("vol1"), "{err}");
    // Its events name the script as the actor.
    let (_, out, _) = run.modelpnt(&["event", "list", "--limit", "1"]);
    assert!(out.contains("cli:script"), "{out}");
    assert!(
        seen.lock()
            .unwrap()
            .iter()
            .any(|(m, p, _)| m == "DELETE" && p == "/network-volumes/vol1"),
        "the volume is deleted at the provider"
    );
    // The account's Pods come from the provider, not the ledger, so a
    // teardown can be checked against what is really billing.
    let (ok, out, err) = run.modelpnt(&["instance", "list"]);
    assert!(ok, "{err}");
    let pods: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(pods["items"][0]["resource_id"], "pod123", "{out}");
    let (_, out, _) = run.modelpnt(&["deployment", "list"]);
    assert_eq!(
        out.trim(),
        r#"{"items":[],"next_cursor":null}"#,
        "a page always has items and next_cursor (A1, A3)"
    );

    // A Pod deleted outside modelpnt is terminated by forgetting it, so
    // its name can be deployed again.
    modelpnt::ledger::Ledger::open(&run.home.join("modelpnt.sqlite3"))
        .unwrap()
        .save_deployment(&modelpnt::ledger::Deployment {
            name: "qwen4".into(),
            provider: "runpod".into(),
            recipe: "qwen4-35b-a3b".into(),
            runtime: "qwengine".into(),
            resource_id: "podgone".into(),
            data_center: None,
            volume_id: None,
            status: Some("RUNNING".into()),
            image: None,
            cost_per_hr: None,
            requested_at: None,
            config_id: None,
        })
        .unwrap();
    let (ok, _, err) = run.modelpnt(&["terminate", "--yes"]);
    assert!(ok, "a Pod already gone is terminated: {err}");
    let (_, out, _) = run.modelpnt(&["deployment", "list"]);
    assert_eq!(out.trim(), r#"{"items":[],"next_cursor":null}"#);

    let (_, out, _) = run.modelpnt(&["event", "list"]);
    let events: Value = serde_json::from_str(&out).unwrap();
    let kinds: Vec<&str> = events["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["kind"].as_str().unwrap())
        .collect();
    for kind in ["deploy", "stop", "start", "restart", "switch", "adopt", "terminate"] {
        assert!(kinds.contains(&kind), "{kind} is recorded: {kinds:?}");
    }
    let ledger = std::fs::read(run.home.join("modelpnt.sqlite3")).unwrap();
    assert!(
        !String::from_utf8_lossy(&ledger).contains("abcdefghijklmnopqrstuvwxyz0123456789"),
        "no key in the ledger"
    );
    assert!(!String::from_utf8_lossy(&ledger).contains("rpa_test"));
}

#[test]
fn presets_are_shown_and_added_by_content() {
    let run = Run::new("http://127.0.0.1:9".into(), "share");
    let (ok, out, err) = run.modelpnt(&["preset", "add", "--label", "kv4", "--set", "QW_KV=k8v4"]);
    assert!(ok, "{err}");
    let id = serde_json::from_str::<Value>(&out).unwrap()["preset_id"]
        .as_str()
        .unwrap()
        .to_string();
    let file = run.home.join("shared.ini");
    let (ok, out, err) = run.modelpnt(&["preset", "show", "kv4"]);
    assert!(ok, "{err}");
    let shown: Value = serde_json::from_str(&out).unwrap();
    let text = shown["text"].as_str().unwrap();
    std::fs::write(&file, text).unwrap();
    assert!(text.contains("QW_KV = k8v4") && !text.contains("QW_API_KEY") && !text.contains("rpa_test"));

    let other = Run::new("http://127.0.0.1:9".into(), "other");
    let (ok, out, _) = other.modelpnt(&["preset", "add", "--file", file.to_str().unwrap()]);
    assert!(ok);
    assert_eq!(
        serde_json::from_str::<Value>(&out).unwrap()["preset_id"],
        id.as_str(),
        "same text, same version"
    );
}

/// `status` reads the ledger only: it works with no provider reachable.
/// (IFACE-005)
#[test]
fn status_needs_no_provider() {
    let run = Run::new("http://127.0.0.1:9".into(), "status");
    let (ok, out, err) = run.modelpnt(&["status"]);
    assert!(ok, "{err}");
    let overview: Value = serde_json::from_str(&out).unwrap();
    // Empty lists are left out of a result; the overview still answers.
    assert_eq!(overview["presets"], 0, "{overview}");
    assert!(overview.get("deployments").is_none(), "{overview}");
    // It says it is the ledger's view, and names what asks the provider. (OPS-003)
    let note = overview["note"].as_str().unwrap();
    assert!(
        note.contains("ledger's view") && note.contains("instance list"),
        "{note}"
    );
}

/// Text for people by default, the MCP result with --json, and exits 0, 1
/// and 2, with an error on one line. (IFACE-006, IFACE-018)
#[test]
fn output_and_exits_follow_the_family() {
    let run = Run::new("http://127.0.0.1:9".into(), "output");
    let text = run.raw(&["preset", "add", "--label", "kv4", "--set", "QW_KV=k8v4"]);
    assert!(text.status.success());
    let text = String::from_utf8_lossy(&text.stdout);
    assert!(text.starts_with("preset_id: ") && !text.contains('{'), "{text}");

    let listed = run.raw(&["preset", "list"]);
    let listed = String::from_utf8_lossy(&listed.stdout);
    let header = listed.lines().next().unwrap();
    assert!(header.starts_with("preset_id") && header.contains("label"), "{listed}");
    // A time in text is UTC with a space; in JSON it is RFC 3339.
    let row = listed.lines().nth(1).unwrap();
    // Columns are split by two or more spaces; the time has one inside it.
    let time = row
        .split("  ")
        .map(str::trim)
        .find(|cell| cell.len() == 19 && cell.as_bytes()[4] == b'-')
        .unwrap_or_else(|| panic!("no time column in {row}"));
    assert!(
        &time[10..11] == " " && &time[13..14] == ":" && !row.contains('Z'),
        "{row}"
    );
    let (_, json, _) = run.modelpnt(&["preset", "list"]);
    let created = serde_json::from_str::<Value>(&json).unwrap()["items"][0]["created"].clone();
    assert!(
        created
            .as_str()
            .is_some_and(|t| t.len() == 20 && t.ends_with('Z') && &t[10..11] == "T"),
        "{json}"
    );

    let missing = run.raw(&["preset", "show", "nothing"]);
    assert_eq!(missing.status.code(), Some(1));
    let err = String::from_utf8_lossy(&missing.stderr);
    assert!(
        err.starts_with("modelpnt: there is no preset") && err.lines().count() == 1,
        "{err}"
    );

    // No command off a terminal is a usage error; so is a bad flag.
    assert_eq!(run.raw(&[]).status.code(), Some(2));
    assert_eq!(run.raw(&["status", "--bogus"]).status.code(), Some(2));
}

/// Machine setup names keys and never holds them; content needs both
/// halves, the launch flag and this ledger's allowance. (IFACE-004, IFACE-009,
/// IFACE-026)
#[test]
fn config_names_keys_and_powers_need_both_halves() {
    let run = Run::new("http://127.0.0.1:9".into(), "config");
    let (ok, out, err) = run.modelpnt(&[
        "config",
        "set",
        "runpod",
        "--data-center",
        "EUR-NO-1",
        "--key-env",
        "MY_RUNPOD",
    ]);
    assert!(ok, "{err}");
    let entry: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(entry["data_center"], "EUR-NO-1");
    let (ok, _, err) = run.modelpnt(&[
        "config",
        "set",
        "runpod",
        "--volume-id",
        "rpa_ABCDEFGHIJKLMNOPQRSTUV0123",
    ]);
    assert!(!ok && err.contains("looks like a secret"), "{err}");

    // An unset key variable is an error for `check`, which exits 1.
    let checked = run.raw(&["config", "check"]);
    assert_eq!(checked.status.code(), Some(1));
    // The top-level check finds the same problem and names where it is. (IFACE-020)
    let checked = run.raw(&["--json", "check"]);
    assert_eq!(checked.status.code(), Some(1));
    let report: Value = serde_json::from_slice(&checked.stdout).unwrap();
    let problems = report["problems"].to_string();
    assert!(problems.contains("config: [runpod]"), "{problems}");
    assert!(
        !problems.contains("ledger:") && !problems.contains("recipe "),
        "{problems}"
    );

    // Off a terminal, nothing grants an allowance; asked for at launch
    // without one, content is withheld and the server still starts, naming
    // the line that allows it. (IFACE-026)
    let (ok, _, err) = run.modelpnt(&["config", "set", "ledger", "--allow", "content"]);
    assert!(!ok && err.contains("type the ledger's name"), "{err}");
    let logs = [initialize(), tool_call(1, "show_log", json!({}))];
    let withheld = |replies: &[Value]| {
        let (failed, text) = tool_text(replies, 1);
        failed && text.contains("needs content") && text.contains("config set ledger --allow content")
    };
    assert!(withheld(&run.serve_with(&["--allow-content"], &logs)));

    // An allowance planted where APPDATA, HOME or XDG_CONFIG_HOME point
    // is not honoured. (A12)
    let ledger = run.home.join("modelpnt.sqlite3");
    let key = std::fs::canonicalize(&ledger)
        .unwrap()
        .to_string_lossy()
        .replace('\\', "/");
    let key = key.strip_prefix("//?/").unwrap_or(&key).to_string();
    let decoy = run.home.join("decoy");
    for dir in [
        decoy.join("modelpnt"),
        decoy.join(".config/modelpnt"),
        decoy.join("Library/Application Support/modelpnt"),
    ] {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.ini"), format!("[ledger {key}]\nallow = content\n")).unwrap();
    }
    assert!(
        withheld(&run.serve_with(&["--allow-content"], &logs)),
        "a planted allowance was honoured"
    );

    // The person's own file can allow it; then content is held.
    let (_, path, _) = run.modelpnt(&["config", "path"]);
    let dir = serde_json::from_str::<Value>(&path).unwrap()["path"]
        .as_str()
        .unwrap()
        .to_string();
    let file = std::path::Path::new(&dir).join("config.ini");
    let text = std::fs::read_to_string(&file).unwrap() + &format!("\n[ledger {key}]\nallow = content\n");
    std::fs::write(&file, text).unwrap();
    let (_, text) = tool_text(&run.serve_with(&["--allow-content"], &logs), 1);
    assert!(!text.contains("needs content"), "{text}");
}

/// The CLI runs the same operations as MCP: lists page with a cursor and a
/// write says which ledger events it recorded. (IFACE-007, IFACE-008)
#[test]
fn lists_page_and_writes_report_what_changed() {
    let run = Run::new("http://127.0.0.1:9".into(), "paging");
    for kv in ["k8v8", "k8v4", "k4v4"] {
        let (ok, out, err) = run.modelpnt(&["preset", "add", "--label", kv, "--set", &format!("QW_KV={kv}")]);
        assert!(ok, "{err}");
        let added: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(added["changed"]["kinds"][0], "preset-add", "{added}");
    }
    let (_, out, _) = run.modelpnt(&["preset", "list", "--limit", "2"]);
    let first: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(first["items"].as_array().unwrap().len(), 2);
    let cursor = first["next_cursor"].as_str().unwrap();
    let (_, out, _) = run.modelpnt(&["preset", "list", "--limit", "2", "--cursor", cursor]);
    let second: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(second["items"].as_array().unwrap().len(), 1);
    assert!(second["next_cursor"].is_null(), "null on the last page: {second}");
    let (ok, _, err) = run.modelpnt(&["preset", "list", "--cursor", "made-up"]);
    assert!(!ok && err.contains("cursor"), "{err}");
}

#[test]
fn a_variant_that_never_becomes_ready_stops_the_pod() {
    let (api, seen) = stand_in();
    let run = Run::new(api, "never-ready");
    // The tunnel's key: a settings change must carry its public half.
    let key = run.home.join("id_test");
    std::fs::write(key.with_extension("pub"), "ssh-ed25519 AAAAtest me\n").unwrap();
    let mut env = std::fs::read_to_string(&run.env_file).unwrap();
    env.push_str(&format!("SSH_KEY_PATH={}\n", key.display()));
    std::fs::write(&run.env_file, env).unwrap();

    let (ok, _, err) = run.modelpnt(&["deploy", "--yes"]);
    assert!(ok, "{err}");
    // The stand-in's Pod never shows an SSH address, so it never becomes ready.
    let file = run.home.join("kv.ini");
    std::fs::write(
        &file,
        "[experiment]\nname = never ready\nprofiles = short\nseconds = 1\nready_timeout = 1\n\n[variant.kv4]\nQW_KV = k8v4\n",
    )
    .unwrap();
    let (ok, _, err) = run.modelpnt(&["experiment", "run", file.to_str().unwrap(), "--yes"]);
    assert!(!ok, "the experiment fails");
    assert!(err.contains("stopped"), "and says the Pod was stopped: {err}");

    let requests = seen.lock().unwrap();
    let patch = requests
        .iter()
        .find(|(m, _, _)| m == "PATCH")
        .expect("the variant changes the Pod");
    assert_eq!(
        patch.2["env"]["PUBLIC_KEY"], "ssh-ed25519 AAAAtest me",
        "the image needs it to restart"
    );
    assert_eq!(patch.2["env"]["QW_KV"], "k8v4");
    assert!(
        requests
            .iter()
            .any(|(m, p, b)| m == "POST" && p == "/pods/pod123/action" && b["action"] == "stop"),
        "the Pod is stopped so it bills no further"
    );
}

#[test]
fn a_volume_modelpnt_makes_stays_in_status_until_removed() {
    let (api, seen) = stand_in();
    let run = Run::new(api, "volume-status");
    let (ok, _, err) = run.modelpnt(&["volume", "add", "--yes"]);
    assert!(ok, "{err}");
    let asked = seen.lock().unwrap().len();

    // status reads the ledger only, and shows the volume and its cost.
    let (ok, out, err) = run.modelpnt(&["status"]);
    assert!(ok, "{err}");
    let status: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(status["volumes"][0]["volume_id"], "vol2", "{out}");
    assert_eq!(status["volumes"][0]["monthly_usd"], 5.25, "75 GB at $0.07");
    assert!(status["volumes"][0]["bills"].as_str().unwrap().contains("every month"));
    assert_eq!(seen.lock().unwrap().len(), asked, "status asks nothing of the provider");

    let (ok, _, err) = run.modelpnt(&["volume", "remove", "vol2", "--yes"]);
    assert!(ok, "{err}");
    let (_, out, _) = run.modelpnt(&["status"]);
    let status: Value = serde_json::from_str(&out).unwrap();
    assert!(
        status
            .get("volumes")
            .is_none_or(|v| v.as_array().is_some_and(Vec::is_empty)),
        "{out}"
    );
}

/// The real OS lookup, with no test override, is not moved by the
/// variables a decoy would set. Read-only: it only prints the path. (A12)
#[test]
fn the_config_folder_comes_from_the_os_not_the_environment() {
    let (api, _) = stand_in();
    let run = Run::new(api, "os-lookup");
    let decoy = run.home.join("decoy");
    // The one test that asks the real OS: it must, to show the lookup is
    // not moved by the variables. `config path` only prints the folder; it
    // creates and writes nothing. Everything else is contained as usual.
    let out = run
        .bare()
        .args(["config", "path"])
        .env_remove("MODELPNT_TEST_OS_HOME")
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && text.contains("modelpnt"),
        "the OS answered: {text}"
    );
    assert!(
        !text.contains(&*decoy.to_string_lossy()) && !text.contains("decoy"),
        "the decoy is never the config folder: {text}"
    );
}

/// The env file is named on the command line only: a variable cannot point
/// modelpnt at a file of keys. (A14)
#[test]
fn the_env_file_is_not_named_by_the_environment() {
    let (api, _) = stand_in();
    let run = Run::new(api, "env-file-var");
    let out = run
        .bare()
        .args(["volume", "list"])
        .env("MODELPNT_ENV_FILE", &run.env_file)
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success() && err.contains("RUNPOD_API_KEY"),
        "the file the variable names was not read: {err}"
    );
    // Named with --env-file, the same file is read.
    let (ok, _, err) = run.modelpnt(&["volume", "list"]);
    assert!(ok, "{err}");
}

/// A tunnel opened before the Pod has an SSH address waits for one rather
/// than quitting, and `wait` with no tunnel says so rather than timing out
/// in silence. (OPS-003, third live window)
#[test]
fn a_tunnel_waits_for_ssh_and_wait_names_a_missing_tunnel() {
    let (api, seen) = stand_in();
    let run = Run::new(api, "tunnel");
    // A local port nothing listens on.
    let free = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let settings = std::fs::read_to_string(&run.env_file).unwrap();
    std::fs::write(&run.env_file, format!("{settings}LOCAL_PORT={free}\n")).unwrap();
    let (ok, _, err) = run.modelpnt(&["deploy", "--yes"]);
    assert!(ok, "{err}");

    // The stand-in's Pod never gets an SSH address.
    let before = seen.lock().unwrap().len();
    let (ok, _, err) = run.modelpnt(&["tunnel", "open", "--ssh-timeout-s", "3"]);
    assert!(!ok);
    assert!(err.contains("Waiting for Pod pod123's SSH address"), "{err}");
    assert!(err.contains("no SSH address within 3 s"), "{err}");
    let polls = seen.lock().unwrap()[before..]
        .iter()
        .filter(|(m, p, _)| m == "GET" && p == "/pods/pod123")
        .count();
    assert!(polls >= 2, "it kept asking: {polls}");

    let (ok, _, err) = run.modelpnt(&["wait", "--timeout-s", "2"]);
    assert!(!ok);
    assert!(
        err.contains(&format!("nothing ever listened on 127.0.0.1:{free}")),
        "{err}"
    );
    assert!(err.contains("tunnel open"), "{err}");
}

/// Answer Google Compute Engine's two aggregated lists, and nothing else.
fn google_stand_in() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut first = String::new();
            reader.read_line(&mut first).unwrap();
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line.trim().is_empty() {
                    break;
                }
            }
            let path = first.split_whitespace().nth(1).unwrap_or("").to_string();
            let body = if path.contains("/aggregated/instances") {
                json!({"items": {"zones/us-central1-a": {"instances": [
                    {"name": "modelpnt-qwen4-1a2b3c", "zone": "zones/us-central1-a", "status": "RUNNING",
                     "scheduling": {"terminationTime": "2026-12-12T14:00:00Z"}}]}}})
            } else if path.contains("/aggregated/disks") {
                json!({"items": {"zones/us-central1-a": {"disks": [
                    {"name": "modelpnt-cache", "zone": "zones/us-central1-a", "sizeGb": "100", "type": "zones/us-central1-a/diskTypes/pd-balanced"}]}}})
            } else {
                json!({"error": {"code": 404, "status": "NOT_FOUND"}})
            };
            let text = body.to_string();
            let status = if text.contains("NOT_FOUND") {
                "404 Not Found"
            } else {
                "200 OK"
            };
            let _ = stream.write_all(
                format!(
                    "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{text}",
                    text.len()
                )
                .as_bytes(),
            );
        }
    });
    base
}

#[test]
fn google_vms_and_disks_are_listed_with_the_persons_price() {
    let (api, _) = stand_in();
    let run = Run::new(api, "google-lists");
    let settings = std::fs::read_to_string(&run.env_file).unwrap();
    std::fs::write(
        &run.env_file,
        format!(
            "{settings}GOOGLE_PROJECT=my-project\nGOOGLE_ACCESS_TOKEN=token\nMODELPNT_GOOGLE_API={}\nGOOGLE_USD_PER_HR=1.25\n",
            google_stand_in()
        ),
    )
    .unwrap();
    // Both accounts in one list, so a teardown can be checked everywhere.
    let (ok, out, err) = run.modelpnt(&["instance", "list"]);
    assert!(ok, "{err}");
    let pods: Value = serde_json::from_str(&out).unwrap();
    let google = pods["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["provider"] == "google")
        .unwrap_or_else(|| panic!("{out}"));
    assert_eq!(google["resource_id"], "us-central1-a/modelpnt-qwen4-1a2b3c");
    assert_eq!(google["cost_per_hr"], 1.25, "the person's figure: {out}");
    assert_eq!(google["price_source"], "your GOOGLE_USD_PER_HR");
    assert_eq!(
        google["stop_at"], "2026-12-12T14:00:00Z",
        "as Compute Engine reports it: {out}"
    );
    assert!(
        pods["items"]
            .as_array()
            .unwrap()
            .iter()
            .any(|p| p["provider"] == "runpod"),
        "{out}"
    );

    let (ok, out, err) = run.modelpnt(&["volume", "list"]);
    assert!(ok, "{err}");
    let disks: Value = serde_json::from_str(&out).unwrap();
    let disk = disks["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["provider"] == "google")
        .unwrap_or_else(|| panic!("{out}"));
    assert_eq!(disk["volume_id"], "us-central1-a/modelpnt-cache");
    assert_eq!(disk["bills"], "every month until removed");

    // A figure that is not a price is refused rather than recorded.
    let settings = std::fs::read_to_string(&run.env_file).unwrap();
    std::fs::write(
        &run.env_file,
        settings.replace("GOOGLE_USD_PER_HR=1.25", "GOOGLE_USD_PER_HR=cheap"),
    )
    .unwrap();
    let (ok, _, err) = run.modelpnt(&["instance", "list"]);
    assert!(!ok && err.contains("GOOGLE_USD_PER_HR"), "{err}");
}

#[test]
fn over_mcp_the_ledger_is_never_created_or_upgraded() {
    let (api, _) = stand_in();
    let run = Run::new(api, "mcp-ledger");
    let ledger = run.home.join("modelpnt.sqlite3");
    let calls = |tool: &str, id: u32| json!({"jsonrpc": "2.0", "id": id, "method": "tools/call", "params": {"name": tool, "arguments": {}}});
    let session = [
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize",
               "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}}}),
        calls("status", 2),
        calls("list_instances", 3),
        calls("terminate", 4),
        // A fanout, confirmed: it would open a second connection to the
        // ledger, which must be refused as the first was. (review 4)
        tool_call(5, "fanout", json!({"confirm": true})),
    ];
    let said = |replies: &[Value], id: u32| {
        let reply = replies
            .iter()
            .find(|r| r["id"] == id)
            .unwrap_or_else(|| panic!("{replies:?}"));
        (
            reply["result"]["isError"] == true,
            reply["result"]["content"][0]["text"].as_str().unwrap_or("").to_string(),
        )
    };

    // No ledger yet: every tool, read or write, answers the one sentence,
    // and no file is made.
    let replies = run.serve(&session);
    for id in [2, 3, 4, 5] {
        let (failed, text) = said(&replies, id);
        assert!(failed && text == modelpnt::ledger::NOT_READY, "{id}: {text}");
    }
    assert!(!ledger.exists(), "the server created the ledger");

    // The person sets it up at the CLI; then the server answers.
    let (ok, _, err) = run.modelpnt(&["status"]);
    assert!(ok, "{err}");
    let (failed, text) = said(&run.serve(&session), 2);
    assert!(!failed && text.contains("note"), "{text}");

    // An older ledger (a column this version adds is missing) is neither
    // used nor upgraded over MCP.
    rusqlite::Connection::open(&ledger)
        .unwrap()
        .execute_batch("ALTER TABLE benchmarks DROP COLUMN task_set")
        .unwrap();
    let (failed, text) = said(&run.serve(&session), 2);
    assert!(failed && text == modelpnt::ledger::NOT_READY, "{text}");
    let columns: Vec<String> = rusqlite::Connection::open(&ledger)
        .unwrap()
        .prepare("SELECT name FROM pragma_table_info('benchmarks')")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert!(!columns.iter().any(|c| c == "task_set"), "the server upgraded it");

    // A ledger that is not a database at all: the server still starts and
    // answers the sentence, and the file is left as it was.
    std::fs::remove_file(&ledger).unwrap();
    std::fs::write(&ledger, b"not a database").unwrap();
    let (failed, text) = said(&run.serve(&session), 2);
    assert!(failed && text == modelpnt::ledger::NOT_READY, "{text}");
    assert_eq!(std::fs::read(&ledger).unwrap(), b"not a database");
}

/// Every command that spends or destroys is refused without --yes, before
/// anything is asked of the provider or recorded. A missing flag is a usage
/// error; a benchmark, which asks at a terminal, is refused with the fix.
/// (LIFE-001, COLD-003, IFACE-010, BENCH-002, IFACE-006)
#[test]
fn spending_and_destroying_commands_are_refused_without_yes() {
    let (api, seen) = stand_in();
    let run = Run::new(api, "refused");
    let experiment = "[experiment]\nname = refused\nprofiles = short\n\n[variant.kv4]\nQW_KV = k8v4\n";
    let commands: [&[&str]; 8] = [
        &["volume", "add"],
        &["volume", "remove", "vol1"],
        &["cache", "add", "--data-center", "EUR-NO-1"],
        &["cache", "remove", "EUR-NO-1"],
        &["fanout", "--regions", "EUR-NO-1"],
        &["experiment", "run", "--text", experiment],
        &["experiment", "rerun", "1"],
        &["instance", "terminate", "pod123"],
    ];
    for args in commands {
        let out = run.raw(args);
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{args:?}: {err}");
        assert!(err.contains("--yes"), "{args:?} names the flag it needs: {err}");
    }

    // Off a terminal nobody can be asked, so the run is refused, on one
    // line that says how to confirm it and what it would hold.
    let out = run.raw(&["benchmark", "run", "--profile", "short"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert_eq!(err.lines().count(), 1, "{err}");
    assert!(
        err.starts_with("modelpnt: `run_benchmark` spends money") && err.contains("confirm it with --yes"),
        "{err}"
    );
    assert!(err.contains("hold the Pod busy for about"), "{err}");

    assert!(
        seen.lock().unwrap().is_empty(),
        "a refusal asks nothing of the provider"
    );
    assert!(run.events().is_empty(), "and records nothing");
}

/// Over MCP, with every power granted, an experiment and the other spends
/// are still refused until the call carries confirm: true. (IFACE-010)
#[test]
fn over_mcp_an_experiment_and_other_spends_need_confirm() {
    let (api, seen) = stand_in();
    let run = Run::new(api, "mcp-confirm");
    // The person makes the ledger and allows the powers.
    let (ok, _, err) = run.modelpnt(&["status"]);
    assert!(ok, "{err}");
    run.allow("lifecycle deploy bench");
    let experiment = "[experiment]\nname = refused\nprofiles = short\n\n[variant.kv4]\nQW_KV = k8v4\n";
    let calls = [
        ("run_experiment", json!({"text": experiment})),
        ("run_experiment", json!({"text": experiment, "confirm": false})),
        ("rerun_experiment", json!({"run_id": 1})),
        ("fanout", json!({"regions": ["EUR-NO-1"]})),
        ("add_caches", json!({"data_centers": ["EUR-NO-1"]})),
        ("add_volume", json!({})),
        ("remove_volume", json!({"volume_id": "vol1"})),
        ("remove_cache", json!({"cache": "EUR-NO-1"})),
        ("run_benchmark", json!({"profile": "short"})),
    ];
    let mut session = vec![initialize()];
    for (n, (tool, args)) in calls.iter().enumerate() {
        session.push(tool_call(n as u32 + 1, tool, args.clone()));
    }
    let replies = run.serve_with(&["--allow-lifecycle", "--allow-deploy", "--allow-bench"], &session);
    for (n, (tool, _)) in calls.iter().enumerate() {
        let (failed, text) = tool_text(&replies, n as u32 + 1);
        assert!(failed, "{tool} ran unconfirmed: {text}");
        assert!(
            text.contains("confirm: true") && !text.contains("needs --allow"),
            "{tool} is refused for confirmation, not power: {text}"
        );
    }
    assert!(seen.lock().unwrap().is_empty(), "nothing reached the provider");
    assert!(run.events().is_empty(), "nothing was recorded");
}

/// `fanout` as a command: it finds capacity, keeps the winner as the
/// deployment with the rate the provider charges, and the volume it made
/// stays in `status` with its monthly cost. (MIG-001, OPS-002, COST-001)
#[test]
fn a_fanout_keeps_its_winner_with_its_rate_and_its_volume_in_status() {
    let (api, seen) = stand_in();
    let run = Run::new(api, "fanout");
    // No configured cache volume: the search makes one.
    run.unset("RUNPOD_VOLUME_ID");
    let (ok, out, err) = run.modelpnt(&["fanout", "--regions", "EUR-NO-1", "--yes"]);
    assert!(ok, "{err}");
    let found: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(found["winner"], "EUR-NO-1", "{out}");
    {
        let seen = seen.lock().unwrap();
        let made = |path: &str| seen.iter().any(|(m, p, _)| m == "POST" && p == path);
        assert!(made("/network-volumes") && made("/pods"), "{seen:?}");
    }

    let (_, out, _) = run.modelpnt(&["deployment", "list"]);
    let kept = &serde_json::from_str::<Value>(&out).unwrap()["items"][0];
    assert_eq!(kept["resource_id"], "pod123", "{out}");
    assert_eq!(kept["volume_id"], "vol2", "{out}");
    assert_eq!(kept["cost_per_hr"], 0.89, "the provider's rate is recorded: {out}");

    let asked = seen.lock().unwrap().len();
    let (ok, out, err) = run.modelpnt(&["status"]);
    assert!(ok, "{err}");
    let status: Value = serde_json::from_str(&out).unwrap();
    let volume = &status["volumes"][0];
    assert_eq!(volume["volume_id"], "vol2", "{out}");
    let size = volume["size_gb"].as_f64().unwrap();
    assert_eq!(
        volume["monthly_usd"].as_f64(),
        Some((0.07 * size * 100.0).round() / 100.0),
        "at the catalog's $0.07 per GB-month: {out}"
    );
    assert_eq!(seen.lock().unwrap().len(), asked, "status asks nothing of the provider");

    let fanout = run.events().into_iter().find(|e| e["kind"] == "fanout").unwrap();
    assert_eq!(fanout["outcome"], "ok", "{fanout}");
}

/// `cache add` makes a volume, fills it on a CPU Pod that is then
/// terminated, and the volume stays in `status` with its monthly cost until
/// `cache remove`. The fill is checked every 30 s, so this test takes that
/// long. (OPS-002, COLD-003)
#[test]
fn a_cache_volume_stays_in_status_with_its_monthly_cost() {
    let (api, seen) = stand_in();
    let run = Run::new(api, "cache-status");
    let (ok, out, err) = run.modelpnt(&[
        "cache",
        "add",
        "--data-center",
        "EUR-NO-1",
        "--timeout-minutes",
        "5",
        "--yes",
    ]);
    assert!(ok, "{err}");
    assert_eq!(
        serde_json::from_str::<Value>(&out).unwrap()["caches"][0]["state"],
        "filled",
        "{out}"
    );
    {
        let seen = seen.lock().unwrap();
        let cpu_pod = seen
            .iter()
            .find(|(m, p, _)| m == "POST" && p == "/pods")
            .map(|(_, _, b)| b.clone())
            .unwrap();
        assert!(
            cpu_pod["cpu"]["id"] == "cpu3c" && cpu_pod.get("gpu").is_none(),
            "the fill runs on the catalog's CPU Pod, with no GPU: {cpu_pod}"
        );
        assert!(
            seen.iter()
                .any(|(m, p, b)| m == "POST" && p == "/pods/pod123/action" && b["action"] == "terminate"),
            "and that Pod is terminated"
        );
    }

    let asked = seen.lock().unwrap().len();
    let (_, out, _) = run.modelpnt(&["status"]);
    let status: Value = serde_json::from_str(&out).unwrap();
    let cache = &status["caches"][0];
    assert_eq!(cache["volume_id"], "vol2", "{out}");
    let size = cache["size_gb"].as_f64().unwrap();
    assert_eq!(
        cache["monthly_usd"].as_f64(),
        Some((0.07 * size * 100.0).round() / 100.0),
        "{out}"
    );
    assert!(cache["bills"].as_str().unwrap().contains("every month"), "{out}");
    assert!(status.get("working_pods").is_none(), "no fill Pod is left: {out}");
    assert_eq!(seen.lock().unwrap().len(), asked, "status asks nothing of the provider");

    let (ok, _, err) = run.modelpnt(&["cache", "remove", "EUR-NO-1", "--yes"]);
    assert!(ok, "{err}");
    let (_, out, _) = run.modelpnt(&["status"]);
    assert!(
        serde_json::from_str::<Value>(&out).unwrap().get("caches").is_none(),
        "{out}"
    );
}

/// Run modelpnt as `Run::command` would, but at a pseudo-terminal, as
/// the person at a keyboard: `script` gives it one. `script` itself starts
/// from the same empty environment `bare` gives the binary.
#[cfg(unix)]
fn at_a_terminal(run: &Run, args: &[&str]) -> std::process::Output {
    let inner = run.command(args);
    let words: Vec<String> = std::iter::once(inner.get_program())
        .chain(inner.get_args())
        .map(|w| w.to_string_lossy().into_owned())
        .collect();
    // By its path: the test's PATH holds only stand-ins.
    let mut script = Command::new("/usr/bin/script");
    if cfg!(target_os = "linux") {
        let quoted: Vec<String> = words
            .iter()
            .map(|w| format!("'{}'", w.replace('\'', "'\\''")))
            .collect();
        script.args(["-qec", &quoted.join(" "), "/dev/null"]);
    } else {
        script.args(["-q", "/dev/null"]).args(&words);
    }
    // get_envs does not carry bare's env_clear, so clear here too.
    script.env_clear().env("SHELL", "/bin/sh");
    for (name, value) in inner.get_envs() {
        if let Some(value) = value {
            script.env(name, value);
        }
    }
    script.stdin(std::process::Stdio::null()).output().expect("script runs")
}

/// At a pseudo-terminal, as at a keyboard, the actor is the person.
/// Unix only: Windows has no `script`, and a pseudo-console there needs
/// the Win32 API, which this crate reaches only through unsafe code; on
/// Windows the refusal from a script is tested, not the terminal's yes.
/// (A16)
#[cfg(unix)]
#[test]
fn at_a_pseudo_terminal_the_actor_is_the_person() {
    let (api, _) = stand_in();
    let run = Run::new(api, "pty");
    let out = at_a_terminal(&run, &["--json", "deploy", "--yes"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));
    let events = run.events();
    let deploy = events
        .iter()
        .find(|e| e["kind"] == "deploy")
        .expect("deploy is recorded");
    assert_eq!(deploy["actor"], "cli:terminal", "{deploy}");

    // The person at a terminal may set a key command, which a script may
    // not; a script may still remove it. (A16, review 6)
    let config = run.home.join("os/modelpnt/config.ini");
    let out = at_a_terminal(
        &run,
        &["config", "set", "runpod", "--key-command", "echo from-the-person"],
    );
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));
    let written = std::fs::read_to_string(&config).unwrap();
    assert!(written.contains("echo from-the-person"), "{written}");
    let (ok, _, err) = run.modelpnt(&["config", "remove", "runpod", "--yes"]);
    assert!(ok, "a script removes a key command: {err}");
    let written = std::fs::read_to_string(&config).unwrap();
    assert!(!written.contains("from-the-person"), "{written}");
}

/// A Pod's automatic stop time is shown as the provider reports it, not
/// as it was asked for: the time the create sent where the provider holds
/// it, and null where none is scheduled. (OPS-003)
#[test]
fn a_pods_stop_time_is_read_back_from_the_provider() {
    let (api, seen) = stand_in();
    let run = Run::new(api, "stop-at");
    let (ok, out, err) = run.modelpnt(&["instance", "list"]);
    assert!(ok, "{err}");
    assert_eq!(
        serde_json::from_str::<Value>(&out).unwrap()["items"][0]["stop_at"],
        Value::Null,
        "{out}"
    );

    run.set("RUNPOD_STOP_AT", "2099-01-01T00:00:00Z");
    let (ok, out, err) = run.modelpnt(&["deploy", "--yes"]);
    assert!(ok, "{err}");
    let made: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(made["instance"]["stop_at"], "2099-01-01T00:00:00Z", "{out}");
    let sent = seen
        .lock()
        .unwrap()
        .iter()
        .find(|(m, p, _)| m == "POST" && p == "/pods")
        .unwrap()
        .2
        .clone();
    assert_eq!(sent["stopAt"], "2099-01-01T00:00:00Z");
    let (ok, out, err) = run.modelpnt(&["instance", "list"]);
    assert!(ok, "{err}");
    assert_eq!(
        serde_json::from_str::<Value>(&out).unwrap()["items"][0]["stop_at"],
        "2099-01-01T00:00:00Z",
        "{out}"
    );
    // A deployment shows its Pod's stop time too. (review 6)
    let (ok, out, err) = run.modelpnt(&["deployment", "show"]);
    assert!(ok, "{err}");
    assert_eq!(
        serde_json::from_str::<Value>(&out).unwrap()["instance"]["stop_at"],
        "2099-01-01T00:00:00Z",
        "{out}"
    );
}

/// No test starts the binary, or any program, outside `Run::bare`: the
/// only other start is `script`, which runs the binary as `bare` built it.
/// (family test rule)
#[test]
fn every_test_starts_the_binary_through_the_confined_helper() {
    let source = include_str!("cli.rs").replace("\r\n", "\n");
    let starts: Vec<&str> = source
        .lines()
        // Code, not this test's own quoted lines.
        .filter(|line| line.contains(&["Command", "::new("].concat()) && !line.trim_start().starts_with('"'))
        .collect();
    assert_eq!(
        starts,
        [
            "        let mut command = Command::new(env!(\"CARGO_BIN_EXE_modelpnt\"));",
            "    let mut script = Command::new(\"/usr/bin/script\");",
        ],
        "a program is started outside Run::bare"
    );
}

/// Each check and benchmark is an event naming who ran it, as each
/// lifecycle action is. (CORE-002)
#[test]
fn checks_and_benchmarks_are_recorded_with_their_actor() {
    let (api, _) = stand_in();
    let run = Run::new(api, "recorded");
    run.set("LOCAL_PORT", &engine_stand_in().to_string());
    let (ok, _, err) = run.modelpnt(&["deploy", "--yes"]);
    assert!(ok, "{err}");
    for args in [
        &["diagnose"][..],
        &["wait", "--timeout-s", "20"],
        &["smoke"],
        &["benchmark", "run", "--profile", "tools", "--yes"],
        &["stop"],
    ] {
        let (ok, _, err) = run.modelpnt(args);
        assert!(ok, "{args:?}: {err}");
    }
    let events = run.events();
    for kind in ["deploy", "diagnose", "wait", "smoke", "benchmark", "stop"] {
        let event = events
            .iter()
            .find(|e| e["kind"] == kind)
            .unwrap_or_else(|| panic!("{kind} is recorded: {events:?}"));
        assert_eq!(event["actor"], "cli:script", "{event}");
        assert_eq!(event["deployment"], "qwen4", "{event}");
        assert_eq!(event["outcome"], "ok", "{event}");
    }
    // The benchmark's own row is kept too, with the task set it scored.
    let (_, out, _) = run.modelpnt(&["benchmark", "list"]);
    let row = &serde_json::from_str::<Value>(&out).unwrap()["items"][0];
    assert_eq!(row["deployment"], "qwen4", "{out}");
    assert_eq!(row["task_set"], "modelpnt-tools/1", "{out}");
    // The report's own time is RFC 3339 UTC. (IFACE-018)
    let report = std::path::PathBuf::from(row["report"].as_str().expect("the report's folder"));
    let metadata: Value =
        serde_json::from_str(&std::fs::read_to_string(report.join("metadata.json")).unwrap()).unwrap();
    let started_at = metadata["started_at"].as_str().unwrap();
    assert!(started_at.len() == 20 && started_at.ends_with('Z'), "{started_at}");
}

/// `status` reads the ledger and records nothing; `deployment show` asks
/// the provider and records what it says. (IFACE-005)
#[test]
fn status_records_nothing_and_deployment_show_asks_the_provider() {
    let (api, seen) = stand_in();
    let run = Run::new(api, "show");
    let (ok, _, err) = run.modelpnt(&["deploy", "--yes"]);
    assert!(ok, "{err}");
    let (events, asked) = (run.events().len(), seen.lock().unwrap().len());
    let (ok, out, err) = run.modelpnt(&["status"]);
    assert!(ok, "{err}");
    assert!(out.contains("pod123"), "{out}");
    assert_eq!(run.events().len(), events, "status records no event");
    assert_eq!(seen.lock().unwrap().len(), asked, "status asks nothing of the provider");

    // The ledger says EXITED; the provider says RUNNING, and show says so.
    {
        let ledger = modelpnt::ledger::Ledger::open(&run.home.join("modelpnt.sqlite3")).unwrap();
        let mut d = ledger.deployment("qwen4").unwrap().unwrap();
        d.status = Some("EXITED".into());
        ledger.save_deployment(&d).unwrap();
    }
    let (ok, out, err) = run.modelpnt(&["deployment", "show"]);
    assert!(ok, "{err}");
    assert!(
        seen.lock().unwrap()[asked..]
            .iter()
            .any(|(m, p, _)| m == "GET" && p == "/pods/pod123"),
        "show asks the provider"
    );
    assert!(out.contains("RUNNING") && !out.contains("EXITED"), "{out}");
    let recorded = modelpnt::ledger::Ledger::open(&run.home.join("modelpnt.sqlite3"))
        .unwrap()
        .deployment("qwen4")
        .unwrap()
        .unwrap();
    assert_eq!(recorded.status.as_deref(), Some("RUNNING"), "and records it");
}

/// `--json` prints exactly what the MCP tool returns. (IFACE-006)
#[test]
fn json_output_is_the_mcp_result() {
    let (api, _) = stand_in();
    let run = Run::new(api, "same-json");
    let (ok, _, err) = run.modelpnt(&["preset", "add", "--label", "kv4", "--set", "QW_KV=k8v4"]);
    assert!(ok, "{err}");
    let (ok, _, err) = run.modelpnt(&["deploy", "--yes"]);
    assert!(ok, "{err}");
    // Reads that record nothing, so the order of the two faces' calls
    // cannot change an answer.
    let pairs: [(&[&str], &str, Value); 5] = [
        (&["status"], "status", json!({})),
        (&["preset", "list"], "list_presets", json!({})),
        (&["preset", "show", "kv4"], "show_preset", json!({"preset": "kv4"})),
        (&["deployment", "list"], "list_deployments", json!({})),
        (&["recipe", "list"], "list_recipes", json!({})),
    ];
    let mut session = vec![initialize()];
    for (n, (_, tool, args)) in pairs.iter().enumerate() {
        session.push(tool_call(n as u32 + 1, tool, args.clone()));
    }
    // Without --allow-content an agent is not shown what a person wrote,
    // such as a preset's label (IFACE-021); with it, the agent gets the
    // same result plus a note that those values are data.
    run.allow("content");
    let replies = run.serve_with(&["--allow-content"], &session);
    for (n, (args, tool, _)) in pairs.iter().enumerate() {
        let (ok, out, err) = run.modelpnt(args);
        assert!(ok, "{err}");
        let (failed, text) = tool_text(&replies, n as u32 + 1);
        assert!(!failed, "{tool}: {text}");
        let mut mcp: Value = serde_json::from_str(&text).unwrap();
        mcp.as_object_mut().unwrap().remove("data_note");
        // Over MCP, status also says what the server itself holds.
        if *tool == "status" {
            assert!(
                mcp["server"]["powers_on"]
                    .as_array()
                    .unwrap()
                    .contains(&json!("content"))
            );
            mcp.as_object_mut().unwrap().remove("server");
        }
        assert_eq!(
            serde_json::from_str::<Value>(&out).unwrap(),
            mcp,
            "`{}` --json and {tool} differ",
            args.join(" ")
        );
    }
}

/// A child program's failure is named in our error, and our exit stays 1
/// rather than becoming the child's. `opencode` runs as a command here,
/// with a stand-in OpenCode that exits 2. (IFACE-006, MIG-001)
#[test]
fn a_child_programs_exit_code_is_named_not_passed_on() {
    let (api, _) = stand_in();
    let run = Run::new(api, "child");
    let (ok, _, err) = run.modelpnt(&["deploy", "--yes"]);
    assert!(ok, "{err}");
    // The stand-in is modelpnt itself, which exits 2 on a flag it does not know.
    let bin = run.home.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let name = if cfg!(windows) { "opencode.exe" } else { "opencode" };
    std::fs::copy(env!("CARGO_BIN_EXE_modelpnt"), bin.join(name)).unwrap();
    let out = run.output_placed(&["opencode", "--", "--not-an-opencode-flag"], bin.as_os_str());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("modelpnt: opencode exited with code 2"), "{err}");
    assert_eq!(out.status.code(), Some(1), "not the child's 2: {err}");
    assert!(run.events().iter().any(|e| e["kind"] == "opencode"));
}

/// `check` finds a problem in the ledger and one in a recipe, names where
/// each is, and exits 1; a clean setup exits 0. (IFACE-020)
#[test]
fn check_reports_ledger_and_recipe_problems() {
    let run = Run::new("http://127.0.0.1:9".into(), "check");
    let checked = run.raw(&["--json", "check"]);
    assert_eq!(
        checked.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&checked.stdout)
    );

    // A deployment whose recipe no longer loads.
    modelpnt::ledger::Ledger::open(&run.home.join("modelpnt.sqlite3"))
        .unwrap()
        .save_deployment(&modelpnt::ledger::Deployment {
            name: "orphan".into(),
            provider: "runpod".into(),
            recipe: "no-such-recipe".into(),
            runtime: "qwengine".into(),
            resource_id: "podx".into(),
            ..Default::default()
        })
        .unwrap();
    let checked = run.raw(&["--json", "check"]);
    assert_eq!(checked.status.code(), Some(1));
    let report: Value = serde_json::from_slice(&checked.stdout).unwrap();
    let problems = report["problems"].to_string();
    assert!(
        problems.contains("ledger: deployment orphan names recipe no-such-recipe"),
        "{problems}"
    );
    assert_eq!(report["errors"], 1, "{report}");

    // A recipe given by path that does not load.
    let broken = run.home.join("broken.ini");
    std::fs::write(&broken, "[recipe]\nname = broken\n").unwrap();
    let checked = run.raw(&["--json", "--recipe", broken.to_str().unwrap(), "check"]);
    assert_eq!(checked.status.code(), Some(1));
    let report: Value = serde_json::from_slice(&checked.stdout).unwrap();
    let problems = report["problems"].to_string();
    assert!(
        problems.contains(&format!("recipe {}", broken.display()).replace('\\', "\\\\")),
        "{problems}"
    );
}

/// A deploy's plan names the recipe, who added the preset and when, the GPU
/// and the last price the provider charged, the same on both faces.
/// (IFACE-022, COST-001)
#[test]
fn a_deploy_plan_shows_the_same_on_both_faces() {
    let (api, seen) = stand_in();
    let run = Run::new(api, "plan-faces");
    let (ok, _, err) = run.modelpnt(&["preset", "add", "--label", "kv4", "--set", "QW_KV=k8v4"]);
    assert!(ok, "{err}");
    // A deployment records the rate the provider charges for it.
    let (ok, _, err) = run.modelpnt(&["deploy", "--yes"]);
    assert!(ok, "{err}");
    let (_, out, _) = run.modelpnt(&["deployment", "list"]);
    assert_eq!(
        serde_json::from_str::<Value>(&out).unwrap()["items"][0]["cost_per_hr"],
        0.89,
        "{out}"
    );

    let asked = seen.lock().unwrap().len();
    let (ok, out, err) = run.modelpnt(&["deploy", "second", "--preset", "kv4"]);
    assert!(ok, "{err}");
    let cli: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(cli["recipe"], "qwen4-35b-a3b", "{cli}");
    assert_eq!(cli["preset_added"]["actor"], "cli:script", "{cli}");
    let time = cli["preset_added"]["time"].as_str().unwrap_or_default();
    assert!(time.len() == 20 && time.ends_with('Z') && &time[10..11] == "T", "{cli}");
    assert_eq!(cli["gpu"], "NVIDIA GeForce RTX 5090");
    assert_eq!(cli["price_per_hr"], 0.89, "the last price charged: {cli}");
    assert!(cli["preset_text"].as_str().unwrap().contains("QW_KV = k8v4"));

    let replies = run.serve(&[
        initialize(),
        tool_call(1, "plan_deploy", json!({"name": "second", "preset": "kv4"})),
    ]);
    let (failed, text) = tool_text(&replies, 1);
    assert!(!failed, "{text}");
    let mcp: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(mcp, cli, "plan_deploy and `deploy` without --yes agree");
    assert_eq!(seen.lock().unwrap().len(), asked, "a plan asks nothing of the provider");
}

/// `tools` lists what MCP tools/list does, and `--help` lists each flag's
/// allowed values. (IFACE-016)
#[test]
fn tools_lists_the_mcp_operations_and_help_lists_allowed_values() {
    let run = Run::new("http://127.0.0.1:9".into(), "tools");
    let (ok, _, err) = run.modelpnt(&["status"]);
    assert!(ok, "{err}");
    let (ok, out, err) = run.modelpnt(&["tools"]);
    assert!(ok, "{err}");
    let cli: Value = serde_json::from_str(&out).unwrap();
    let replies = run.serve(&[initialize(), json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})]);
    let listed = &replies.iter().find(|r| r["id"] == 1).unwrap()["result"]["tools"];
    // `tools --json` goes through the result shaping every command's output
    // does, which leaves out an empty `properties` or `required`; tools/list
    // sends the manifest as built. An absent and an empty list mean the
    // same to a JSON Schema reader, so the two are compared shaped alike.
    assert_eq!(
        cli["tools"],
        modelpnt::table::compact(listed.clone()),
        "`tools --json` and tools/list differ"
    );
    assert_eq!(cli["tools"].as_array().unwrap().len(), listed.as_array().unwrap().len());
    // Text for people names every operation too.
    let text = String::from_utf8_lossy(&run.raw(&["tools"]).stdout).into_owned();
    for tool in listed.as_array().unwrap() {
        let name = tool["name"].as_str().unwrap();
        assert!(
            text.lines().any(|l| l.starts_with(&format!("{name} "))),
            "{name}: {text}"
        );
    }

    let help = |args: &[&str]| {
        let mut args = args.to_vec();
        args.push("--help");
        let out = run.raw(&args);
        assert!(out.status.success());
        String::from_utf8_lossy(&out.stdout).into_owned()
    };
    let allowed: [(&[&str], &[&str]); 5] = [
        (&["benchmark", "run"], modelpnt::table::PROFILES),
        (&["benchmark", "run"], modelpnt::table::REASONING),
        (&["deploy"], modelpnt::provider::NAMES),
        (&["install"], modelpnt::install::TARGETS),
        (&["install"], modelpnt::table::Power::WORDS),
    ];
    for (command, values) in allowed {
        let text = help(command);
        let listed = text.split("ossible values").skip(1).collect::<Vec<_>>().join(" ");
        for value in values {
            assert!(
                listed.contains(value),
                "`{} --help` lists {value} as allowed: {text}",
                command.join(" ")
            );
        }
    }
}

/// The per-user config sets the SSH key, the local port and the default
/// volume; a bad port is refused; and the env file and the environment
/// still override it. (IFACE-004)
#[test]
fn config_sets_the_ssh_key_port_and_volume_and_the_environment_wins() {
    let (api, seen) = stand_in();
    let run = Run::new(api, "config-applies");
    run.unset("RUNPOD_VOLUME_ID");
    // Run from the test folder and name the key relative to it: the test
    // folder's own name (long, with digits) reads as a secret to the config's
    // check, which a key under ~/.ssh does not.
    let cli = |args: &[&str], env: Option<(&str, &str)>| {
        let mut command = run.command(&[&["--json"][..], args].concat());
        command.current_dir(&run.home);
        if let Some((k, v)) = env {
            command.env(k, v);
        }
        let out = command.stdin(std::process::Stdio::null()).output().unwrap();
        (
            out.status.success(),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    };
    std::fs::create_dir_all(run.home.join("keys")).unwrap();
    std::fs::write(run.home.join("keys/id_config"), "not a real key\n").unwrap();
    std::fs::write(run.home.join("keys/id_config.pub"), "ssh-ed25519 AAAAconfig me\n").unwrap();
    let free = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let (ok, _, err) = cli(
        &[
            "config",
            "set",
            "runpod",
            "--volume-id",
            "volcfg",
            "--ssh-key",
            "keys/id_config",
        ],
        None,
    );
    assert!(ok, "{err}");
    // A script may not set or change a key command, which modelpnt runs
    // later; it may still name a variable, and the config is left as it
    // was. (A16)
    let before = std::fs::read_to_string(run.home.join("os/modelpnt/config.ini")).unwrap_or_default();
    let (ok, _, err) = cli(&["config", "set", "runpod", "--key-command", "echo planted"], None);
    assert!(!ok && err.contains("needs the person at a terminal"), "{err}");
    let after = std::fs::read_to_string(run.home.join("os/modelpnt/config.ini")).unwrap_or_default();
    assert_eq!(before, after, "nothing was written");
    assert!(!after.contains("planted"));
    let (ok, _, err) = cli(&["config", "set", "endpoint", "--local-port", "80"], None);
    assert!(!ok && err.contains("1024-65535"), "a privileged port is refused: {err}");
    let (ok, _, err) = cli(&["config", "set", "endpoint", "--local-port", &free.to_string()], None);
    assert!(ok, "{err}");

    // The default volume comes from the config, unless the environment
    // names another.
    let plan = |env| {
        let (ok, out, err) = cli(&["deploy"], env);
        assert!(ok, "{err}");
        serde_json::from_str::<Value>(&out).unwrap()
    };
    assert_eq!(plan(None)["volume_id"], "volcfg");
    assert_eq!(plan(Some(("RUNPOD_VOLUME_ID", "volenv")))["volume_id"], "volenv");

    // The port from the config is where the endpoint is looked for...
    let (ok, _, err) = cli(&["deploy", "--yes"], None);
    assert!(ok, "{err}");
    let (ok, _, err) = cli(&["wait", "--timeout-s", "1"], None);
    assert!(!ok && err.contains(&format!("127.0.0.1:{free},")), "{err}");
    // ...until the env file names another.
    let other = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    run.set("LOCAL_PORT", &other.to_string());
    let (ok, _, err) = cli(&["wait", "--timeout-s", "1"], None);
    assert!(!ok && err.contains(&format!("127.0.0.1:{other},")), "{err}");

    // The SSH key from the config: a settings change carries its public half.
    std::fs::write(
        run.home.join("kv.ini"),
        "[experiment]\nname = key\nprofiles = short\nseconds = 1\nready_timeout = 1\n\n[variant.kv4]\nQW_KV = k8v4\n",
    )
    .unwrap();
    let (ok, _, _) = cli(&["experiment", "run", "kv.ini", "--yes"], None);
    assert!(!ok, "the stand-in's Pod never becomes ready");
    let patch = seen
        .lock()
        .unwrap()
        .iter()
        .find(|(m, _, _)| m == "PATCH")
        .cloned()
        .expect("the variant changes the Pod");
    assert_eq!(patch.2["env"]["PUBLIC_KEY"], "ssh-ed25519 AAAAconfig me");
}

/// ssh's failure is named, not passed on as modelpnt's own exit: a
/// stand-in ssh fails as ssh does when nothing listens, with 255. The real
/// ssh is never run, so no test reaches the person's ssh settings.
/// (IFACE-006)
#[test]
fn a_failed_ssh_is_named_not_passed_on() {
    let (api, _) = stand_in();
    let run = Run::new(api, "ssh-child");
    #[cfg(windows)]
    std::fs::write(
        run.bin().join("ssh.cmd"),
        format!(
            "@set > \"{}\"\r\n@echo ssh: connect to host 127.0.0.1: Connection refused 1>&2\r\n@exit /b 255\r\n",
            run.home.join("ssh-env").display()
        ),
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let ssh = run.bin().join("ssh");
        std::fs::write(
            &ssh,
            format!(
                "#!/bin/sh\n/usr/bin/env > '{}'\necho 'ssh: connect to host 127.0.0.1: Connection refused' >&2\nexit 255\n",
                run.home.join("ssh-env").display()
            ),
        )
        .unwrap();
        std::fs::set_permissions(&ssh, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let (ok, _, err) = run.modelpnt(&["adopt", "--resource-id", "pod456", "sshy"]);
    assert!(ok, "{err}");
    // Keys exported in modelpnt's environment, one under a name of the
    // person's choosing, and the endpoint key: ssh gets none of them.
    // (SAFE-003, family rule)
    let out = run.output_placed_with(
        &["tunnel", "open", "sshy", "--ssh-timeout-s", "5"],
        run.bin().as_os_str(),
        &[
            ("RUNPOD_API_KEY", "rpa_test"),
            ("HF_TOKEN", "hf_exported_token_value"),
            ("MY_RUNPOD_KEY", "rpa_test"),
            ("QW_API_KEY", "endpoint-key-value-for-ssh"),
        ],
    );
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("modelpnt: ssh exited with code 255"), "{err}");
    let given = std::fs::read_to_string(run.home.join("ssh-env")).expect("ssh recorded its environment");
    assert!(
        given.to_uppercase().contains("PATH="),
        "the record is an environment: {given}"
    );
    for secret in [
        "rpa_test",
        "hf_exported_token_value",
        "endpoint-key-value-for-ssh",
        "RUNPOD_API_KEY",
        "HF_TOKEN",
        "MY_RUNPOD_KEY",
        "QW_API_KEY",
    ] {
        assert!(!given.contains(secret), "ssh was given {secret}");
    }
    assert_eq!(out.status.code(), Some(1), "not ssh's 255: {err}");
    let tunnel = run
        .events()
        .into_iter()
        .find(|e| e["kind"] == "tunnel")
        .expect("the tunnel is recorded");
    assert_eq!(tunnel["outcome"], "error");
    assert_eq!(tunnel["detail"]["exit"], 255);
}

/// The printed filepnt command names the endpoint key's variable only,
/// never the file holding the provider keys, and `install filepnt --run`
/// refuses until a file holding the endpoint key alone exists: no filepnt
/// is started. (SAFE-003, INST-003, family rule)
#[test]
fn install_filepnt_never_points_filepnt_at_the_keys_file() {
    let (api, _) = stand_in();
    let run = Run::new(api, "filepnt-run");
    let (ok, _, err) = run.modelpnt(&["deploy", "--yes"]);
    assert!(ok, "{err}");
    let (ok, out, err) = run.modelpnt(&["install", "filepnt"]);
    assert!(ok, "{err}");
    let env_file = run.env_file.to_string_lossy().into_owned();
    assert!(!out.contains("--env-file") && !out.contains(&env_file), "{out}");
    let printed: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(printed["command"][0], "filepnt");

    // A filepnt that would succeed (modelpnt itself, which knows no such
    // flags, fails; either way it must not be started).
    let bin = run.bin();
    let name = if cfg!(windows) { "filepnt.exe" } else { "filepnt" };
    std::fs::copy(env!("CARGO_BIN_EXE_modelpnt"), bin.join(name)).unwrap();
    let out = run.output_placed(&["--json", "install", "filepnt", "--run"], bin.as_os_str());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success());
    assert!(err.contains("needs a file holding only the endpoint key"), "{err}");
    assert!(!err.contains("filepnt config exited"), "filepnt was started: {err}");
}

/// A person's MCP snippet launches the server without naming the keys
/// file, and says how to give it a key instead. `--with-env-file` names it,
/// only at a terminal, and says in one line what that puts in the agent
/// host's config. (SAFE-003, datapnt-convention ruling)
#[test]
fn an_mcp_snippet_names_the_keys_file_only_when_asked_at_a_terminal() {
    let (api, _) = stand_in();
    let run = Run::new(api, "mcp-keys");
    let (ok, _, err) = run.modelpnt(&["deploy", "--yes"]);
    assert!(ok, "{err}");
    let env_file = run.env_file.to_string_lossy().into_owned();
    for target in ["mcp-claude-code", "mcp-opencode"] {
        let (ok, out, err) = run.modelpnt(&["install", target, "--print"]);
        assert!(ok, "{err}");
        assert!(
            !out.contains("--env-file") && !out.contains(&env_file),
            "{target}: {out}"
        );
        let plain: Value = serde_json::from_str(&out).unwrap();
        assert!(
            plain["keys"]
                .as_str()
                .is_some_and(|k| k.contains("modelpnt secret set")),
            "{target}: {out}"
        );

        // From a script the old form is refused.
        let (ok, _, err) = run.modelpnt(&["install", target, "--print", "--with-env-file"]);
        assert!(!ok && err.contains("at a terminal"), "{target}: {err}");

        // At a terminal, the person gets it, told what it places where.
        let out = run
            .command(&["--json", "install", target, "--print", "--with-env-file"])
            .env("MODELPNT_TEST_TERMINAL", "1")
            .stdin(std::process::Stdio::null())
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let asked: Value = serde_json::from_slice(&out.stdout).unwrap();
        let text = asked.to_string();
        assert!(
            text.contains("--env-file") && text.contains(&env_file.replace('\\', "\\\\")),
            "{target}: {text}"
        );
        assert!(
            asked["keys"]
                .as_str()
                .unwrap()
                .contains("puts the path of your keys file"),
            "{text}"
        );
    }
}

/// OpenCode, end to end: a stand-in records the environment it was given.
/// The provider key under its own name, under a name of the person's
/// choosing, and inside a longer value, and the HF token, all exported to
/// modelpnt: none reaches it. The endpoint key does, by name, as the
/// settings hold it. (SAFE-003, family rule)
#[test]
fn opencode_gets_the_endpoint_key_and_no_provider_key() {
    let (api, _) = stand_in();
    let run = Run::new(api, "opencode-env");
    let (ok, _, err) = run.modelpnt(&["deploy", "--yes"]);
    assert!(ok, "{err}");
    let record = run.home.join("opencode-env");
    let bin = run.bin();
    #[cfg(windows)]
    let mut args = vec!["opencode".to_string()];
    #[cfg(unix)]
    let args = ["opencode".to_string()];
    #[cfg(windows)]
    {
        // cmd.exe, renamed, stands in: `set` writes its environment.
        let cmd = std::path::PathBuf::from(std::env::var_os("SystemRoot").unwrap()).join("System32/cmd.exe");
        std::fs::copy(cmd, bin.join("opencode.exe")).unwrap();
        args.extend(["--".into(), "/C".into(), format!("set > {}", record.display())]);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let script = bin.join("opencode");
        std::fs::write(&script, format!("#!/bin/sh\n/usr/bin/env > '{}'\n", record.display())).unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let out = run.output_placed_with(
        &args,
        bin.as_os_str(),
        &[
            ("RUNPOD_API_KEY", "rpa_test"),
            ("HF_TOKEN", "hf_exported_token_value"),
            ("MY_RUNPOD_KEY", "rpa_test"),
            ("MY_RUNPOD_URL", "https://api.example/v1?key=rpa_test&x=1"),
        ],
    );
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let given = std::fs::read_to_string(&record).expect("the stand-in recorded its environment");
    for secret in [
        "rpa_test",
        "hf_exported_token_value",
        "RUNPOD_API_KEY",
        "HF_TOKEN",
        "MY_RUNPOD_KEY",
        "MY_RUNPOD_URL",
    ] {
        assert!(!given.contains(secret), "OpenCode was given {secret}");
    }
    assert!(
        given.contains("QW_API_KEY=abcdefghijklmnopqrstuvwxyz0123456789"),
        "{given}"
    );
    assert!(given.contains("OPENCODE_CONFIG_CONTENT="), "{given}");
}

/// One registration serves every session: the person's MCP launch names
/// no ledger and no keys file, and registers for the person, not the
/// project, unless asked. `--db` given to install pins the launch to that
/// ledger, and a launch that names one still serves it. (IFACE-025, A19)
#[test]
fn the_mcp_server_is_registered_once_per_person() {
    let (api, _) = stand_in();
    let run = Run::new(api, "mcp-once");
    let (ok, _, err) = run.modelpnt(&["deploy", "--yes"]);
    assert!(ok, "{err}");
    let words = |out: &str, pointer: &str| -> Vec<String> {
        let plan: Value = serde_json::from_str(out).unwrap();
        serde_json::from_value(plan.pointer(pointer).cloned().unwrap_or_else(|| panic!("{out}"))).unwrap()
    };

    // Claude Code: user scope, `modelpnt mcp` with no ledger, then powers.
    let (ok, out, err) = run.modelpnt(&["install", "mcp-claude-code", "--print", "--allow", "content"]);
    assert!(ok, "{err}");
    let command = words(&out, "/command");
    assert_eq!(
        command[..6],
        ["claude", "mcp", "add", "--scope", "user", "modelpnt"],
        "{out}"
    );
    let launch = &command[command.iter().position(|w| w == "--").unwrap() + 1..];
    assert_eq!(launch[1..], ["mcp", "--allow-content"], "{out}");
    assert!(!out.contains("--db") && !out.contains("modelpnt.sqlite3"), "{out}");

    // Asked for, the per-project form.
    let (ok, out, err) = run.modelpnt(&["install", "mcp-claude-code", "--print", "--scope", "project"]);
    assert!(ok, "{err}");
    assert_eq!(words(&out, "/command")[3..5], ["--scope", "project"], "{out}");

    // OpenCode: the person's own config by default, the project's if asked.
    let (ok, out, err) = run.modelpnt(&["install", "mcp-opencode"]);
    assert!(ok, "{err}");
    let plan: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(plan["file"], "~/.config/opencode/opencode.json", "{out}");
    assert_eq!(words(&out, "/config/mcp/modelpnt/command")[1..], ["mcp"], "{out}");
    let (ok, out, err) = run.modelpnt(&["install", "mcp-opencode", "--scope", "project"]);
    assert!(ok, "{err}");
    let plan: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(plan["file"], "opencode.json", "{out}");

    // `--db` given to install pins the launch to that ledger, and such a
    // launch still serves it while the per-user one does not exist: the
    // ledger, deployment and all, is moved away from the per-user place.
    let other = run.home.join("elsewhere.sqlite3");
    let other_text = other.to_string_lossy().into_owned();
    for end in ["", "-wal", "-shm"] {
        let from = run.home.join(format!("modelpnt.sqlite3{end}"));
        if from.exists() {
            std::fs::rename(from, run.home.join(format!("elsewhere.sqlite3{end}"))).unwrap();
        }
    }
    let (ok, out, err) = run.modelpnt(&["--db", &other_text, "install", "mcp-claude-code", "--print"]);
    assert!(ok, "{err}");
    let command = words(&out, "/command");
    let launch = &command[command.iter().position(|w| w == "--").unwrap() + 1..];
    assert_eq!(launch[1..], ["--db", other_text.as_str(), "mcp"], "{out}");
    assert!(!run.home.join("modelpnt.sqlite3").exists());
    let session = [
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize",
               "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}}}),
        tool_call(2, "status", json!({})),
    ];
    let mut child = run
        .command(&["--db", &other_text, "mcp"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    {
        let mut input = child.stdin.take().unwrap();
        for line in &session {
            writeln!(input, "{line}").unwrap();
        }
    }
    let out = child.wait_with_output().unwrap();
    let reply: Value = String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .find(|r| r["id"] == 2)
        .unwrap();
    assert_ne!(reply["result"]["isError"], true, "{reply}");
}

/// Powers are on by default but content: a freshly registered server may
/// spend (each spend still confirmed), and is narrowed by `--deny-...` at
/// launch or `config set ledger --deny` at a terminal, which no script can
/// lift. A withheld power never stops the server: the refusal names the
/// line that grants it. (IFACE-026, A20)
#[test]
fn powers_are_on_by_default_except_content() {
    let (api, _) = stand_in();
    let run = Run::new(api, "mcp-defaults");
    let (ok, _, err) = run.modelpnt(&["status"]);
    assert!(ok, "{err}");
    let session = |calls: &[(&str, Value)]| {
        let mut lines = vec![initialize()];
        for (n, (tool, args)) in calls.iter().enumerate() {
            lines.push(tool_call(n as u32 + 1, tool, args.clone()));
        }
        lines
    };
    let deploy = ("deploy", json!({"confirm": true}));
    let logs = ("show_log", json!({}));

    // No provider deadline means no allocation, even after confirmation.
    let replies = run.serve_with(&[], &session(std::slice::from_ref(&deploy)));
    let (failed, text) = tool_text(&replies, 1);
    assert!(failed && text.contains("stop time"), "{text}");
    run.set(
        "RUNPOD_STOP_AT",
        &modelpnt::ledger::rfc3339(modelpnt::ledger::now() + 3600.0),
    );
    // No flag, no allowance: deploy runs, confirmed; content is refused
    // with what grants it; the instructions say which is which.
    let replies = run.serve_with(&[], &session(&[deploy.clone(), logs.clone()]));
    let (failed, text) = tool_text(&replies, 1);
    assert!(!failed, "a fresh server may deploy: {text}");
    let (failed, text) = tool_text(&replies, 2);
    assert!(
        failed && text.contains("--allow-content") && text.contains("modelpnt config set ledger --allow content"),
        "{text}"
    );
    let init = replies.iter().find(|r| r["id"] == 0).unwrap();
    let instructions = init["result"]["instructions"].as_str().unwrap();
    assert!(
        instructions.contains("On: lifecycle, deploy, bench") && instructions.contains("Withheld: content"),
        "{instructions}"
    );

    // An already-on power asked for is accepted and changes nothing;
    // content asked for at launch but not allowed: the server still starts.
    let replies = run.serve_with(
        &["--allow-bench", "--allow-content"],
        &session(std::slice::from_ref(&logs)),
    );
    let (failed, text) = tool_text(&replies, 1);
    assert!(
        failed && text.contains("modelpnt config set ledger --allow content"),
        "{text}"
    );

    // Denied at launch: every spend is refused, naming the flag.
    let replies = run.serve_with(
        &["--deny-spend"],
        &session(&[
            deploy.clone(),
            ("start", json!({})),
            ("run_benchmark", json!({"profile": "short", "confirm": true})),
        ]),
    );
    for id in 1..=3 {
        let (failed, text) = tool_text(&replies, id);
        assert!(failed && text.contains("--deny-spend"), "{id}: {text}");
    }
    let replies = run.serve_with(&["--deny-deploy"], &session(std::slice::from_ref(&deploy)));
    let (failed, text) = tool_text(&replies, 1);
    assert!(failed && text.contains("--deny-deploy"), "{text}");

    // Denied for the ledger, from a script: narrowing needs no terminal.
    let (ok, _, err) = run.modelpnt(&["config", "set", "ledger", "--deny", "deploy"]);
    assert!(ok, "{err}");
    let replies = run.serve_with(&[], &session(std::slice::from_ref(&deploy)));
    let (failed, text) = tool_text(&replies, 1);
    assert!(failed && text.contains("config set ledger --deny"), "{text}");
    // Lifting it is a widening: not from a script.
    let (ok, _, err) = run.modelpnt(&["config", "set", "ledger", "--deny", "none"]);
    assert!(!ok && err.contains("terminal"), "{err}");
    let replies = run.serve_with(&["--allow-deploy"], &session(&[deploy]));
    let (failed, _) = tool_text(&replies, 1);
    assert!(failed, "a launch flag does not lift the person's denial");
}

/// Registering the MCP server needs no deployment, recipe or ledger entry:
/// the launch line names none. From an empty folder, with no ledger, and
/// with a ledger whose deployments do not include the default name (the
/// state the earlier tests never had, since each deployed `qwen4` first),
/// both MCP targets print, with and without launch flags. The endpoint
/// targets still need the deployment. (IFACE-025, IFACE-027, A17, A19)
#[test]
fn registering_the_mcp_server_needs_no_deployment() {
    let (api, _) = stand_in();
    let run = Run::new(api, "mcp-no-deployment");
    let empty = run.home.join("empty");
    std::fs::create_dir_all(&empty).unwrap();
    let install = |args: &[&str]| {
        let mut all = vec!["--json", "install"];
        all.extend_from_slice(args);
        let out = run
            .command(&all)
            .current_dir(&empty)
            .stdin(std::process::Stdio::null())
            .output()
            .unwrap();
        (
            out.status.success(),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    };
    let check = |when: &str| {
        for args in [
            &["mcp-claude-code", "--print"][..],
            &["mcp-claude-code", "--print", "--allow-content"],
            &["mcp-claude-code", "--print", "--deny-spend"],
            &["mcp-opencode"],
        ] {
            let (ok, out, err) = install(args);
            assert!(ok, "{when}, {args:?}: {err}");
            assert!(out.contains("\"mcp\""), "{when}, {args:?}: {out}");
        }
        let (ok, _, err) = install(&["opencode"]);
        assert!(
            !ok && err.contains("no deployment"),
            "{when}: the endpoint target needs one: {err}"
        );
    };
    check("no ledger");
    // Andrew's state: a ledger with a deployment, none named qwen4.
    let (ok, _, err) = run.modelpnt(&["deploy", "other", "--yes"]);
    assert!(ok, "{err}");
    check("no qwen4");
}

/// A stand-in `claude` in the test's own bin folder: it records each call
/// and does nothing else. No test reaches the person's real `claude`.
/// (IFACE-027, A21)
fn stand_in_claude(bin: &std::path::Path) {
    if cfg!(windows) {
        std::fs::write(
            bin.join("claude.cmd"),
            "@echo off\r\necho %*>>\"%~dp0claude-calls.txt\"\r\nexit /b 0\r\n",
        )
        .unwrap();
    } else {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let script = bin.join("claude");
            std::fs::write(
                &script,
                "#!/bin/sh\necho \"$*\" >> \"${0%/*}/claude-calls.txt\"\nexit 0\n",
            )
            .unwrap();
            std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
    }
}

/// One install command: bare, it registers modelpnt with Claude Code,
/// performing exactly its one line at that scope, launch flags passed
/// through as `modelpnt mcp` spells them; `--print` shows it and changes
/// nothing; `--run` is still accepted and changes nothing. What is
/// registered already is read from Claude Code's own files (the sandbox
/// home's .claude.json, or $CLAUDE_CONFIG_DIR's, and the folder's
/// .mcp.json), never by asking `claude`: identical is left alone, different
/// refused unless --replace (with --print, noted), a narrower scope named.
/// Plain output is lines to paste and `#` lines; JSON is the family's one
/// shape. Nothing else is written. (IFACE-027, A21)
#[test]
fn install_mcp_claude_code_registers_exactly_its_line() {
    let (api, _) = stand_in();
    let run = Run::new(api, "claude-run");
    let bin = run.bin();
    let folder = run.home.join("project");
    std::fs::create_dir_all(&folder).unwrap();
    let user_config = run.home.join("decoy").join(".claude.json");
    std::fs::create_dir_all(user_config.parent().unwrap()).unwrap();
    let calls_file = bin.join("claude-calls.txt");
    let install_with = |args: &[&str], env: &[(&str, &std::path::Path)]| {
        let mut all = vec!["install", "mcp-claude-code"];
        all.extend_from_slice(args);
        for _ in 0..20 {
            let out = run
                .bare()
                .args(&all)
                .env("PATH", &bin)
                .envs(env.iter().map(|(k, v)| (*k, *v)))
                .current_dir(&folder)
                .stdin(std::process::Stdio::null())
                .output()
                .unwrap();
            let err = String::from_utf8_lossy(&out.stderr).into_owned();
            if !err.contains("Text file busy") {
                return (
                    out.status.success(),
                    String::from_utf8_lossy(&out.stdout).into_owned(),
                    err,
                );
            }
            thread::sleep(std::time::Duration::from_millis(100));
        }
        panic!("the stand-in stayed busy");
    };
    let json_with = |args: &[&str], env: &[(&str, &std::path::Path)]| {
        let mut all = vec!["--json"];
        all.extend_from_slice(args);
        let (ok, out, err) = install_with(&all, env);
        let value: Value = serde_json::from_str(&out).unwrap_or(Value::Null);
        (ok, value, out, err)
    };
    let json = |args: &[&str]| json_with(args, &[]);
    let calls = || {
        let text = std::fs::read_to_string(&calls_file).unwrap_or_default();
        std::fs::remove_file(&calls_file).ok();
        text.lines().map(|l| l.trim().to_string()).collect::<Vec<_>>()
    };
    let shape = |v: &Value| {
        for field in [
            "target",
            "scope",
            "line",
            "command",
            "allowance",
            "status",
            "existing",
            "said",
        ] {
            assert!(v.get(field).is_some(), "no `{field}` in {v}");
        }
    };

    // No `claude` on PATH: one sentence, the line, a failure.
    let (ok, _, err) = install_with(&[], &[]);
    assert!(
        !ok && err.contains("`claude`") && err.contains("claude mcp add --scope user modelpnt -- modelpnt mcp"),
        "{err}"
    );

    // --print: the line, the tool named bare, flags passed through, the
    // content allowance as its own line; nothing run, exit 0.
    stand_in_claude(&bin);
    let (ok, plan, out, err) = json(&["--print", "--allow-content", "--deny-spend"]);
    assert!(ok, "{err}");
    shape(&plan);
    assert_eq!(plan["target"], "mcp-claude-code");
    assert_eq!(plan["scope"], "user");
    assert_eq!(plan["status"], "printed", "{out}");
    let line = "claude mcp add --scope user modelpnt -- modelpnt mcp --allow-content --deny-spend";
    assert_eq!(plan["line"], line, "{out}");
    assert_eq!(plan["command"], json!(line.split(' ').collect::<Vec<_>>()));
    assert_eq!(plan["allowance"], "modelpnt config set ledger --allow content");
    assert!(plan["existing"].is_null() && plan["said"].is_null(), "{out}");
    let (ok, text, err) = install_with(&["--print", "--allow-content", "--deny-spend"], &[]);
    assert!(ok, "{err}");
    let pasted: Vec<&str> = text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .collect();
    assert_eq!(pasted, [line, "modelpnt config set ledger --allow content"], "{text}");
    assert!(calls().is_empty(), "--print ran claude");

    // Bare: registers exactly that line, asks `claude` nothing else, writes
    // nothing of modelpnt's own; plain output is the line and one sentence.
    let (ok, done, out, err) = json(&["--deny-spend"]);
    assert!(ok, "{err}");
    shape(&done);
    assert_eq!(done["status"], "registered", "{out}");
    let said = done["said"].as_str().unwrap_or_default();
    assert!(said.contains("modelpnt") && said.contains("user scope"), "{out}");
    assert_eq!(calls(), ["mcp add --scope user modelpnt -- modelpnt mcp --deny-spend"]);
    assert!(
        !run.home.join("os").join("modelpnt").join("config.ini").exists(),
        "install wrote modelpnt's own config"
    );
    let (ok, text, err) = install_with(&[], &[]);
    assert!(ok, "{err}");
    let pasted: Vec<&str> = text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .collect();
    assert_eq!(
        pasted,
        ["claude mcp add --scope user modelpnt -- modelpnt mcp"],
        "{text}"
    );
    assert_eq!(calls(), ["mcp add --scope user modelpnt -- modelpnt mcp"]);

    // --run is no flag of the MCP targets: refused, nothing run.
    for target in ["mcp-claude-code", "mcp-opencode"] {
        let out = run
            .bare()
            .args(["install", target, "--run"])
            .env("PATH", &bin)
            .current_dir(&folder)
            .stdin(std::process::Stdio::null())
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success() && err.contains("--run"), "{target}: {err}");
    }
    assert!(calls().is_empty(), "--run ran claude");

    // Claude Code's files, as it writes them.
    let server = |args: &[&str]| json!({"modelpnt": {"type": "stdio", "command": "modelpnt", "args": args, "env": {}}});
    let write = |path: &std::path::Path, value: Value| std::fs::write(path, value.to_string()).unwrap();

    // The same registration already there: unchanged, exit 0, no call.
    write(&user_config, json!({"mcpServers": server(&["mcp", "--deny-spend"])}));
    let (ok, v, out, err) = json(&["--deny-spend"]);
    assert!(ok && v["status"] == "unchanged", "{out}{err}");
    assert!(calls().is_empty());

    // In $CLAUDE_CONFIG_DIR when that is set.
    let elsewhere = run.home.join("claude-config");
    std::fs::create_dir_all(&elsewhere).unwrap();
    write(&elsewhere.join(".claude.json"), json!({"mcpServers": server(&["mcp"])}));
    let (ok, v, out, err) = json_with(&[], &[("CLAUDE_CONFIG_DIR", &elsewhere)]);
    assert!(ok && v["status"] == "unchanged", "{out}{err}");
    assert!(calls().is_empty());

    // A different one: both shown, refused non-zero; with --print noted,
    // exit 0; --replace removes and adds.
    write(&user_config, json!({"mcpServers": server(&["mcp"])}));
    let (ok, v, out, _) = json(&["--deny-spend"]);
    assert!(!ok, "{out}");
    shape(&v);
    assert_eq!(v["status"], "refused", "{out}");
    assert_eq!(v["existing"], "modelpnt mcp", "{out}");
    assert!(v["said"].as_str().unwrap_or_default().contains("--replace"), "{out}");
    let (ok, text, _) = install_with(&["--deny-spend"], &[]);
    assert!(
        !ok && text.contains("modelpnt mcp --deny-spend") && text.contains("# "),
        "{text}"
    );
    let (ok, v, out, err) = json(&["--deny-spend", "--print"]);
    assert!(
        ok && v["status"] == "printed" && v["existing"] == "modelpnt mcp",
        "{out}{err}"
    );
    assert!(calls().is_empty());
    let (ok, v, out, err) = json(&["--deny-spend", "--replace"]);
    assert!(
        ok && v["status"] == "replaced" && v["existing"] == "modelpnt mcp",
        "{out}{err}"
    );
    assert_eq!(
        calls(),
        [
            "mcp remove modelpnt --scope user",
            "mcp add --scope user modelpnt -- modelpnt mcp --deny-spend"
        ]
    );

    // A local registration for this folder takes precedence: named, left
    // alone; the user registration is still added. Claude Code keys the
    // folder by its real path (on macOS the temporary /var is /private/var).
    std::fs::remove_file(&user_config).unwrap();
    let real = std::fs::canonicalize(&folder).unwrap();
    let key = real.to_string_lossy().trim_start_matches(r"\\?\").replace('\\', "/");
    write(
        &user_config,
        json!({"projects": {key: {"mcpServers": server(&["mcp"])}}}),
    );
    let (ok, v, out, err) = json(&[]);
    assert!(ok && v["status"] == "registered", "{out}{err}");
    let said = v["said"].as_str().unwrap_or_default();
    assert!(
        said.contains("local scope") && said.contains("takes precedence"),
        "{out}"
    );
    assert_eq!(calls(), ["mcp add --scope user modelpnt -- modelpnt mcp"]);
    std::fs::remove_file(&user_config).unwrap();

    // The per-project form reads the folder's .mcp.json.
    let (ok, v, out, err) = json(&["--scope", "project"]);
    assert!(ok && v["scope"] == "project", "{out}{err}");
    assert_eq!(calls(), ["mcp add --scope project modelpnt -- modelpnt mcp"]);
    write(&folder.join(".mcp.json"), json!({"mcpServers": server(&["mcp"])}));
    let (ok, v, out, err) = json(&["--scope", "project"]);
    assert!(ok && v["status"] == "unchanged", "{out}{err}");
    let (ok, v, out, err) = json(&[]);
    let said = v["said"].as_str().unwrap_or_default();
    assert!(
        ok && said.contains("project scope") && said.contains("takes precedence"),
        "{out}{err}"
    );
    assert_eq!(calls(), ["mcp add --scope user modelpnt -- modelpnt mcp"]);
}

/// `restart` and `switch` ask at a terminal: a yes goes ahead, anything
/// else refuses and changes nothing. The debug build's test hook stands in
/// for the terminal. (IFACE-023)
#[test]
fn restart_and_switch_ask_at_a_terminal() {
    let (api, seen) = stand_in();
    let run = Run::new(api, "asked");
    let (ok, _, err) = run.modelpnt(&["deploy", "--yes"]);
    assert!(ok, "{err}");
    let answer = |args: &[&str], reply: &str| {
        let mut child = run
            .command(args)
            .env("MODELPNT_TEST_TERMINAL", "1")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        writeln!(child.stdin.take().unwrap(), "{reply}").unwrap();
        child.wait_with_output().unwrap()
    };
    let actions = || {
        seen.lock()
            .unwrap()
            .iter()
            .filter(|(m, p, _)| (m == "POST" && p.ends_with("/action")) || m == "PATCH")
            .count()
    };
    for args in [&["restart"][..], &["switch", "--runtime", "vllm"][..]] {
        let before = actions();
        let out = answer(args, "n");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{args:?}: a no refuses");
        assert!(err.contains("[y/N]"), "{args:?} asked: {err}");
        assert_eq!(actions(), before, "{args:?}: nothing sent after a no");

        let out = answer(args, "y");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{args:?}: {err}");
        assert!(err.contains("[y/N]"), "{args:?} asked: {err}");
        assert_eq!(actions(), before + 1, "{args:?}: sent after a yes");
    }
}

#[test]
fn guarded_mcp_deploy_releases_expensive_pod_and_keeps_reservation() {
    let (api, seen) = stand_in();
    let run = Run::new(api, "spend-guard");
    let (ok, _, err) = run.modelpnt(&["budget", "--cap-cents", "50", "--hourly-cents", "50"]);
    assert!(!ok && err.contains("terminal"), "{err}");
    let ledger = modelpnt::ledger::Ledger::open(&run.home.join("modelpnt.sqlite3")).unwrap();
    ledger.set_budget(50, 50).unwrap();
    run.set(
        "RUNPOD_STOP_AT",
        &modelpnt::ledger::rfc3339(modelpnt::ledger::now() + 3600.0),
    );
    let call = || run.serve_with(&[], &[initialize(), tool_call(1, "deploy", json!({"confirm":true}))]);
    let (failed, text) = tool_text(&call(), 1);
    assert!(failed && text.contains("terminated"), "{text}");
    assert!(
        seen.lock()
            .unwrap()
            .iter()
            .any(|(m, p, b)| m == "POST" && p == "/pods/pod123/action" && b["action"] == "terminate")
    );
    let (failed, text) = tool_text(&call(), 1);
    assert!(failed && text.contains("reservation"), "{text}");
    assert_eq!(
        seen.lock()
            .unwrap()
            .iter()
            .filter(|(m, p, _)| m == "POST" && p == "/pods")
            .count(),
        1
    );
}

/// The objects a Cloud Storage stand-in holds, by full object name.
type Objects = Arc<Mutex<std::collections::BTreeMap<String, Vec<u8>>>>;

/// A stand-in for Cloud Storage and for one Compute Engine VM, on one
/// port: objects are kept in memory, the VM is stopped until started.
/// Returns its address, its objects and each request's method and path.
fn worker_stand_in() -> (String, Objects, Arc<Mutex<Vec<String>>>) {
    worker_stand_in_at("TERMINATED")
}

/// As `worker_stand_in`, with the VM in this state to begin with.
fn worker_stand_in_at(state: &'static str) -> (String, Objects, Arc<Mutex<Vec<String>>>) {
    fn unescape(text: &str) -> String {
        let bytes = text.as_bytes();
        let (mut out, mut i) = (Vec::new(), 0);
        while i < bytes.len() {
            if bytes[i] == b'%' {
                out.push(u8::from_str_radix(&text[i + 1..i + 3], 16).unwrap());
                i += 3;
            } else {
                out.push(bytes[i]);
                i += 1;
            }
        }
        String::from_utf8(out).unwrap()
    }
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let objects: Objects = Arc::default();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let (held, log) = (objects.clone(), seen.clone());
    thread::spawn(move || {
        let mut vm = state;
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut first = String::new();
            reader.read_line(&mut first).unwrap();
            let (mut length, mut auth) = (0, String::new());
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line.trim().is_empty() {
                    break;
                }
                let lower = line.to_ascii_lowercase();
                if let Some(v) = lower.strip_prefix("content-length:") {
                    length = v.trim().parse().unwrap();
                }
                if lower.starts_with("authorization:") {
                    auth = line.trim().to_ascii_lowercase();
                }
            }
            let mut body = vec![0; length];
            reader.read_exact(&mut body).unwrap();
            assert_eq!(auth, "authorization: bearer token", "every request is signed");
            let mut parts = first.split_whitespace();
            let (method, target) = (parts.next().unwrap().to_string(), parts.next().unwrap().to_string());
            log.lock().unwrap().push(format!("{method} {target}"));
            let (path, query) = target.split_once('?').unwrap_or((&target, ""));
            let field = |name: &str| {
                query
                    .split('&')
                    .find_map(|f| f.strip_prefix(&format!("{name}=")))
                    .map(unescape)
            };
            let mut held = held.lock().unwrap();
            let missing = (404, b"{}".to_vec());
            let (status, answer): (u16, Vec<u8>) = if path == "/upload/storage/v1/b/my-bucket/o" {
                let name = field("name").unwrap();
                if query.contains("ifGenerationMatch=0") && held.contains_key(&name) {
                    (412, b"{}".to_vec())
                } else {
                    held.insert(name, body);
                    (200, b"{}".to_vec())
                }
            } else if path == "/storage/v1/b/my-bucket/o" {
                let lead = field("prefix").unwrap();
                let items: Vec<Value> = held
                    .keys()
                    .filter(|k| k.starts_with(&lead))
                    .map(|k| json!({"name": k}))
                    .collect();
                (200, json!({"items": items}).to_string().into_bytes())
            } else if let Some(name) = path.strip_prefix("/storage/v1/b/my-bucket/o/") {
                match held.get(&unescape(name)) {
                    None => missing,
                    Some(bytes) if query == "alt=media" => (200, bytes.clone()),
                    Some(bytes) => (200, json!({"size": bytes.len().to_string()}).to_string().into_bytes()),
                }
            } else if path == "/projects/worker-project/zones/us-central1-a/instances/build-1" {
                (200, json!({"name": "build-1", "status": vm}).to_string().into_bytes())
            } else if path.ends_with("/instances/build-1/start") && method == "POST" {
                vm = "RUNNING";
                (
                    200,
                    json!({"name": "op1", "status": "RUNNING"}).to_string().into_bytes(),
                )
            } else {
                missing
            };
            drop(held);
            let _ = stream.write_all(
                format!(
                    "HTTP/1.1 {status} X\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    answer.len()
                )
                .as_bytes(),
            );
            let _ = stream.write_all(&answer);
        }
    });
    (base, objects, seen)
}

/// A task end to end from the command line: registered, planned, queued
/// with its source, read back, and its artifact pulled, against stand-ins
/// for the bucket and the VM. Over MCP the same operations need their
/// powers.
#[test]
fn a_task_is_queued_watched_and_its_artifact_pulled() {
    let (api, _) = stand_in();
    let run = Run::new(api, "tasks");
    let (cloud, objects, seen) = worker_stand_in();
    run.set("GOOGLE_ACCESS_TOKEN", "token");
    run.set("MODELPNT_GOOGLE_API", &cloud);
    run.set("MODELPNT_GOOGLE_STORAGE_API", &cloud);
    let tree = run.home.join("app");
    std::fs::create_dir_all(tree.join("game/src")).unwrap();
    std::fs::create_dir_all(tree.join("target/debug")).unwrap();
    std::fs::write(tree.join("Cargo.toml"), "[workspace]\n").unwrap();
    std::fs::write(tree.join("game/src/main.rs"), "fn main() {}\n").unwrap();
    std::fs::write(tree.join("target/debug/game"), "built").unwrap();
    let json = |args: &[&str]| -> Value {
        let (ok, out, err) = run.modelpnt(args);
        assert!(ok, "{args:?}: {err}");
        serde_json::from_str(&out).unwrap()
    };

    let worker = json(&[
        "worker",
        "add",
        "build-1",
        "--project",
        "worker-project",
        "--zone",
        "us-central1-a",
        "--instance",
        "build-1",
        "--bucket",
        "my-bucket",
        "--machine-type",
        "c2d-highcpu-16",
        "--hourly-cents",
        "60",
    ]);
    assert_eq!(worker["prefix"], "mp");
    let root = tree.to_str().unwrap();
    json(&[
        "workspace",
        "add",
        "app",
        "--root",
        root,
        "--worker",
        "build-1",
        "--pattern",
        "**",
        "!target/**",
    ]);
    let plan = json(&["workspace", "plan", "app"]);
    assert_eq!((&plan["files"], &plan["dry_run"]), (&json!(2), &json!(true)));
    assert!(
        seen.lock().unwrap().is_empty(),
        "registering and planning stay on this machine"
    );

    let task = [
        "app",
        "--recipe",
        "rust-test",
        "--packages",
        "game",
        "--test-args=--nocapture",
    ];
    let with = |verb: &'static str, extra: &[&'static str]| -> Vec<&'static str> {
        ["task", verb]
            .into_iter()
            .chain(task)
            .chain(extra.iter().copied())
            .collect()
    };
    let planned = json(&with("plan", &[]));
    assert_eq!(
        (
            &planned["worker_needs_start"],
            &planned["source_uploaded"],
            &planned["estimated_max_cents"]
        ),
        (&json!(true), &json!(false), &json!(30))
    );
    assert_eq!(planned["source_sha256"], plan["source_sha256"]);
    assert!(objects.lock().unwrap().is_empty(), "a plan writes nothing");
    // Without --yes nothing is uploaded or queued.
    let (ok, _, err) = run.modelpnt(&with("run", &[]));
    assert!(!ok && err.contains("--yes"), "{err}");
    assert!(objects.lock().unwrap().is_empty());

    let queued = json(&with("run", &["--yes"]));
    let id = queued["task_id"].as_str().unwrap().to_string();
    assert_eq!(
        (&queued["state"], &queued["worker_started"]),
        (&json!("queued"), &json!(true))
    );
    let sha = queued["source_sha256"].as_str().unwrap();
    let manifest: Value =
        serde_json::from_slice(&objects.lock().unwrap()[&format!("mp/queue/build-1/{id}.json")]).unwrap();
    assert_eq!(
        manifest,
        json!({"protocol": 1, "task_id": id, "workspace": "app", "recipe": "rust-test", "source_sha256": sha,
               "params": {"packages": ["game"], "test_args": ["--nocapture"]}, "timeout_s": 1800,
               "submitted_at": manifest["submitted_at"], "owner": "cli:script"})
    );
    {
        let asked = seen.lock().unwrap();
        let uploads: Vec<&String> = asked.iter().filter(|r| r.starts_with("POST /upload/")).collect();
        assert_eq!(uploads.len(), 3, "{asked:?}");
        assert!(
            uploads.iter().all(|r| r.ends_with("&ifGenerationMatch=0")),
            "{uploads:?}"
        );
        assert!(uploads[0].contains(&format!("name=mp%2Fsource%2F{sha}.tar.gz")));
        // The VM is looked at and started only after the manifest is queued.
        let queue = asked.iter().position(|r| r.contains("name=mp%2Fqueue%2F")).unwrap();
        let start = asked
            .iter()
            .position(|r| r.ends_with("/instances/build-1/start"))
            .unwrap();
        assert!(queue < start, "{asked:?}");
    }
    // The same work again is the same task.
    let again = json(&with("run", &["--yes"]));
    assert_eq!((&again["task_id"], &again["already"]), (&json!(id), &json!(true)));

    // The worker finishes: a result, a log and one artifact appear.
    let tests = br#"{"protocol":1,"suites":1,"passed":3,"failed":0,"ignored":0,"failures":[]}"#.to_vec();
    let digest = {
        use sha2::{Digest, Sha256};
        format!("{:x}", Sha256::digest(&tests))
    };
    {
        let mut held = objects.lock().unwrap();
        held.insert(format!("mp/tasks/{id}/artifacts/tests.json"), tests.clone());
        held.insert(
            format!("mp/tasks/{id}/log.txt"),
            b"running 3 tests\ntest result: ok\n".to_vec(),
        );
        held.insert(
            format!("mp/tasks/{id}/result.json"),
            json!({"protocol": 1, "task_id": id, "state": "passed", "exit_code": 0, "source_sha256": sha,
                   "duration_s": 12.5, "artifacts": [{"name": "tests.json", "sha256": digest, "bytes": tests.len()}]})
            .to_string()
            .into_bytes(),
        );
    }
    let done = json(&["task", "wait", &id, "--timeout-s", "5"]);
    assert_eq!(
        (&done["state"], &done["done"], &done["exit_code"]),
        (&json!("passed"), &json!(true), &json!(0))
    );
    let shown = json(&["task", "show", &id, "--log-tail-bytes", "16"]);
    assert_eq!(shown["log_tail"], "test result: ok\n");
    let listed = json(&["task", "list", "--workspace", "app", "--state", "passed"]);
    assert_eq!(listed["items"][0]["task_id"], id.as_str());
    let artifacts = json(&["artifact", "list", &id]);
    assert_eq!(
        artifacts["items"],
        json!([{"name": "tests.json", "sha256": digest, "bytes": tests.len()}])
    );
    let out = run.home.join("pulled");
    let pulled = json(&["artifact", "pull", &id, "--dir", out.to_str().unwrap()]);
    assert_eq!(pulled["artifacts"][0]["outcome"], "pulled");
    assert_eq!(std::fs::read(out.join("tests.json")).unwrap(), tests);
    let (ok, _, err) = run.modelpnt(&["task", "cancel", &id, "--yes"]);
    assert!(!ok && err.contains("already ended"), "{err}");
    let status = json(&["worker", "show", "build-1"]);
    assert_eq!(
        (&status["instance_status"], &status["queued"]),
        (&json!("RUNNING"), &json!(1))
    );

    // Nothing in the ledger's events names the token or the bucket.
    let events = serde_json::to_string(&run.events()).unwrap();
    assert!(
        !events.contains("my-bucket") && !events.contains("\"token\""),
        "{events}"
    );
    assert!(events.contains("run_task") && events.contains("pull_artifact") && events.contains("task-state"));

    // Over MCP: reading a task needs nothing, its log and uploading or
    // writing files need content, and a spend needs confirm.
    let before = seen.lock().unwrap().len();
    let replies = run.serve(&[
        initialize(),
        tool_call(1, "show_task", json!({"task_id": id})),
        tool_call(2, "show_task", json!({"task_id": id, "log_tail_bytes": 100})),
        tool_call(
            3,
            "run_task",
            json!({"workspace": "app", "recipe": "rust-clippy", "packages": ["game"], "confirm": true}),
        ),
        tool_call(4, "pull_artifact", json!({"task_id": id, "dir": out.to_str().unwrap()})),
        tool_call(
            5,
            "add_workspace",
            json!({"name": "other", "root": root, "patterns": ["**"], "worker": "build-1"}),
        ),
        tool_call(6, "cancel_task", json!({"task_id": id})),
        tool_call(
            7,
            "plan_task",
            json!({"workspace": "app", "recipe": "rust-clippy", "packages": ["game"]}),
        ),
    ]);
    let (failed, text) = tool_text(&replies, 1);
    assert!(!failed && text.contains("\"passed\""), "{text}");
    for id in [2, 3, 4, 5] {
        let (failed, text) = tool_text(&replies, id);
        assert!(failed && text.contains("--allow-content"), "{id}: {text}");
    }
    let (failed, text) = tool_text(&replies, 6);
    assert!(failed && text.contains("confirm"), "{text}");
    let (failed, text) = tool_text(&replies, 7);
    assert!(!failed && text.contains("\"dry_run\":true"), "{text}");
    let after: Vec<String> = seen.lock().unwrap()[before..].to_vec();
    assert!(
        after.iter().all(|r| r.starts_with("GET ")),
        "refused calls and plans write nothing: {after:?}"
    );
}

/// An exec host's run from the command line and over MCP: the same
/// arguments are accepted for a command, its files go up once into the
/// bucket's shared folder whichever host runs it, and `artifact pull` and
/// MCP `pull_artifact` both bring the output folders back.
#[test]
fn an_exec_host_run_is_the_same_from_the_cli_and_mcp_and_its_files_are_sent_once_per_bucket() {
    let (api, _) = stand_in();
    let run = Run::new(api, "exec-hosts");
    let (cloud, objects, seen) = worker_stand_in_at("RUNNING");
    run.set("GOOGLE_ACCESS_TOKEN", "token");
    run.set("MODELPNT_GOOGLE_API", &cloud);
    run.set("MODELPNT_GOOGLE_STORAGE_API", &cloud);
    let json = |args: &[&str]| -> Value {
        let (ok, out, err) = run.modelpnt(args);
        assert!(ok, "{args:?}: {err}");
        serde_json::from_str(&out).unwrap()
    };
    // A tree of 300 small files.
    let tree = run.home.join("game");
    std::fs::create_dir_all(tree.join("src")).unwrap();
    for n in 0..300 {
        std::fs::write(tree.join(format!("src/m{n:03}.rs")), format!("pub fn f{n}() {{}}\n")).unwrap();
    }
    for (name, prefix) in [("heavy-1", "hosts/one"), ("heavy-2", "hosts/two")] {
        json(&[
            "worker",
            "add",
            name,
            "--project",
            "worker-project",
            "--zone",
            "us-central1-a",
            "--instance",
            "build-1",
            "--bucket",
            "my-bucket",
            "--prefix",
            prefix,
            "--machine-type",
            "c2d-standard-8",
            "--hourly-cents",
            "37",
            "--profile",
            "exec-host",
            "--owner",
            "tester",
            "--purpose",
            "builds",
        ]);
    }
    json(&[
        "workspace",
        "add",
        "game",
        "--root",
        tree.to_str().unwrap(),
        "--worker",
        "heavy-1",
        "--pattern",
        "**",
    ]);
    let command = [
        "task",
        "run",
        "game",
        "--recipe",
        "run-command",
        "--outputs",
        "captures",
        "--platform",
        "linux-x86_64",
        "--blender",
        "5.3.0",
        "--yes",
        "--",
        "cargo",
        "run",
        "--bin",
        "capture",
    ];
    let uploads = |seen: &[String], what: &str| {
        seen.iter()
            .filter(|r| r.starts_with("POST /upload/") && r.contains(what))
            .count()
    };
    let lists = |seen: &[String]| {
        seen.iter()
            .filter(|r| r.starts_with("GET /storage/v1/b/my-bucket/o?prefix=sync%2Ffiles%2F"))
            .count()
    };

    // The first host: one listing, each file once into the shared folder.
    let first = json(&command);
    let id = first["task_id"].as_str().unwrap().to_string();
    assert_eq!(
        (&first["sync"]["sent_files"], &first["sync"]["lookup_requests"]),
        (&json!(300), &json!(1)),
        "{first}"
    );
    {
        let asked = seen.lock().unwrap().clone();
        assert_eq!(
            uploads(&asked, "name=sync%2Ffiles%2F"),
            300,
            "the files are outside every prefix"
        );
        assert_eq!(uploads(&asked, "name=hosts%2Fone%2Fsync%2Ftrees%2F"), 1);
        assert_eq!(lists(&asked), 1);
    }
    let manifest: Value =
        serde_json::from_slice(&objects.lock().unwrap()[&format!("hosts/one/queue/heavy-1/{id}.json")]).unwrap();
    assert_eq!(manifest["files_at"], "bucket");
    assert_eq!(
        manifest["params"],
        json!({"command": ["cargo", "run", "--bin", "capture"], "outputs": ["captures"],
               "platform": "linux-x86_64", "blender": "5.3.0"})
    );

    // The second host, its own prefix, the same tree: only the tree list goes up.
    let before = seen.lock().unwrap().len();
    let mut second_command = command.to_vec();
    second_command.splice(3..3, ["--worker", "heavy-2"]);
    // Other work, so it is not the first host's task returned again.
    second_command.push("--again");
    let second = json(&second_command);
    assert_eq!(second["sync"]["sent_files"], 0, "{second}");
    {
        let asked = seen.lock().unwrap()[before..].to_vec();
        assert_eq!(uploads(&asked, "name=sync%2Ffiles%2F"), 0);
        assert_eq!(lists(&asked), 0);
        assert_eq!(uploads(&asked, "name=hosts%2Ftwo%2Fsync%2Ftrees%2F"), 1);
    }

    // Over MCP, run_task and plan_task offer the run-command fields, and a
    // plan with all of them is taken as the command line takes them.
    run.allow("content");
    let plan = json!({"workspace": "game", "recipe": "run-command", "command": ["cargo", "run"],
                      "outputs": ["captures"], "platform": "linux-x86_64", "blender": "5.3.0"});
    let replies = run.serve_with(
        &["--allow-content"],
        &[
            initialize(),
            json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}),
            tool_call(2, "plan_task", plan),
        ],
    );
    let tools = &replies.iter().find(|r| r["id"] == 1).unwrap()["result"]["tools"];
    for name in ["run_task", "plan_task"] {
        let schema = &tools.as_array().unwrap().iter().find(|t| t["name"] == name).unwrap()["inputSchema"];
        for field in ["command", "outputs", "platform", "blender"] {
            assert!(
                schema["properties"][field].is_object(),
                "{name} lacks {field}: {schema}"
            );
        }
        let recipes = schema["properties"]["recipe"]["enum"].as_array().unwrap();
        assert!(recipes.contains(&json!("run-command")), "{name}: {recipes:?}");
    }
    let (failed, text) = tool_text(&replies, 2);
    assert!(!failed && text.contains("\"dry_run\":true"), "{text}");

    // The runner ends the first task with one output file in the shared folder.
    let frame = b"frame bytes".to_vec();
    let sha = |bytes: &[u8]| {
        use sha2::{Digest, Sha256};
        format!("{:x}", Sha256::digest(bytes))
    };
    let listing = json!({"protocol": 1, "task_id": id, "platform": "linux-x86_64", "blender": "5.3.0",
                         "files": [["captures/frame.png", sha(&frame), frame.len()]], "truncated": false,
                         "files_at": "bucket"})
    .to_string()
    .into_bytes();
    {
        let mut held = objects.lock().unwrap();
        held.insert(format!("sync/files/{}", sha(&frame)), frame.clone());
        held.insert(format!("hosts/one/tasks/{id}/artifacts/outputs.json"), listing.clone());
        held.insert(format!("hosts/one/tasks/{id}/log.txt"), b"done\n".to_vec());
        held.insert(
            format!("hosts/one/tasks/{id}/result.json"),
            json!({"protocol": 1, "task_id": id, "state": "passed", "exit_code": 0,
                   "artifacts": [{"name": "outputs.json", "sha256": sha(&listing), "bytes": listing.len()}]})
            .to_string()
            .into_bytes(),
        );
    }
    let (by_cli, by_mcp) = (run.home.join("pulled-cli"), run.home.join("pulled-mcp"));
    let pulled = json(&["artifact", "pull", &id, "--dir", by_cli.to_str().unwrap()]);
    let replies = run.serve_with(
        &["--allow-content"],
        &[
            initialize(),
            tool_call(
                1,
                "pull_artifact",
                json!({"task_id": id, "dir": by_mcp.to_str().unwrap()}),
            ),
        ],
    );
    let (failed, text) = tool_text(&replies, 1);
    assert!(!failed, "{text}");
    let over_mcp: Value = serde_json::from_str(&text).unwrap();
    for (dir, answer) in [(&by_cli, &pulled), (&by_mcp, &over_mcp)] {
        assert_eq!(
            std::fs::read(dir.join("captures").join("frame.png")).unwrap(),
            frame,
            "{answer}"
        );
        assert_eq!(answer["outputs"]["pulled"], 1, "{answer}");
        assert_eq!(answer["outputs"]["blender"], "5.3.0", "{answer}");
        assert!(dir.join("outputs.json").is_file(), "{answer}");
    }
}

/// A batch recipe's own prebuilt image is named by digest or not at all:
/// both faces refuse a tag the same way, from the recipe file, before
/// RunPod is asked anything, and both take a digest and go on to RunPod.
/// (The plan and run on such an image are in src/batches/tests.rs.)
#[test]
fn a_prebuilt_image_named_by_tag_is_refused_by_both_faces_and_one_named_by_digest_is_taken() {
    let (api, seen) = stand_in();
    let run = Run::new(api, "prebuilt-image");
    // A copy of a shipped batch recipe with its shared scripts, laid out
    // as in the repository so its `support` paths hold.
    let shipped = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("recipes");
    let recipes = run.home.join("recipes");
    for folder in ["stable-point-aware-3d", "batch_common"] {
        std::fs::create_dir_all(recipes.join(folder)).unwrap();
        for file in std::fs::read_dir(shipped.join(folder)).unwrap() {
            let file = file.unwrap().path();
            if file.is_file() {
                std::fs::copy(&file, recipes.join(folder).join(file.file_name().unwrap())).unwrap();
            }
        }
    }
    let path = recipes.join("stable-point-aware-3d").join("recipe.ini");
    let original = std::fs::read_to_string(&path).unwrap();
    let state = |image: &str| {
        let text = original.replacen("[batch]", &format!("[batch]\nrunpod_image = {image}"), 1);
        assert_ne!(text, original);
        std::fs::write(&path, text).unwrap();
    };
    let recipe = path.to_str().unwrap();
    let cli = [
        "batch",
        "plan",
        "--recipe",
        recipe,
        "--bucket",
        "art",
        "--prefix",
        "art/x",
        "--max-run-s",
        "3600",
    ];
    let mcp = json!({"recipe": recipe, "bucket": "art", "prefix": "art/x", "max_run_s": 3600});

    state("ghcr.io/example/env:latest");
    let (ok, _, err) = run.modelpnt(&cli);
    assert!(!ok && err.contains("pinned by digest"), "{err}");
    let replies = run.serve(&[initialize(), tool_call(1, "plan_batch", mcp.clone())]);
    let (failed, text) = tool_text(&replies, 1);
    assert!(failed && text.contains("pinned by digest"), "{text}");
    assert!(seen.lock().unwrap().is_empty(), "nothing was asked of RunPod");

    // By digest the recipe is taken, and the plan goes on to RunPod's GPU
    // list, which this stand-in does not keep: both faces get that far.
    state(&format!("ghcr.io/example/env@sha256:{}", "a".repeat(64)));
    let (ok, _, err) = run.modelpnt(&cli);
    assert!(!ok && !err.contains("pinned by digest"), "{err}");
    let asked = seen.lock().unwrap().len();
    assert!(asked > 0, "the CLI went on to RunPod");
    let replies = run.serve(&[initialize(), tool_call(1, "plan_batch", mcp)]);
    let (failed, text) = tool_text(&replies, 1);
    assert!(failed && !text.contains("pinned by digest"), "{text}");
    assert!(seen.lock().unwrap().len() > asked, "and so did the MCP server");
}

/// A RunPod session and its jobs answer the same on both faces: a session
/// that cannot be is refused before RunPod is asked anything, and a job or
/// session the ledger does not hold is named as missing. (The sessions
/// themselves are in src/batches/tests/sessions.rs.)
#[test]
fn a_pod_session_is_refused_alike_by_both_faces_before_runpod_is_asked() {
    let (api, seen) = stand_in();
    let run = Run::new(api, "pod-session");
    let recipe = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("recipes/stable-point-aware-3d/recipe.ini");
    let recipe = recipe.to_str().unwrap();
    let cli = [
        "podsession",
        "plan",
        "--recipe",
        recipe,
        "--bucket",
        "art",
        "--prefix",
        "art/x",
        "--max-life-s",
        "3600",
        "--idle-s",
        "5",
    ];
    let (ok, _, err) = run.modelpnt(&cli);
    assert!(!ok && err.contains("idle_s"), "{err}");
    let mcp = json!({"recipe": recipe, "bucket": "art", "prefix": "art/x", "max_life_s": 3600, "idle_s": 5});
    let replies = run.serve(&[initialize(), tool_call(1, "plan_podsession", mcp)]);
    let (failed, text) = tool_text(&replies, 1);
    assert!(failed && text.contains("idle_s"), "{text}");
    for (words, tool, args) in [
        (
            vec!["podjob", "show", "--job-id", "pj-000000000000"],
            "show_podjob",
            json!({"job_id": "pj-000000000000"}),
        ),
        (
            vec!["podsession", "show", "--session-id", "ps-000000000000"],
            "show_podsession",
            json!({"session_id": "ps-000000000000"}),
        ),
    ] {
        let (ok, _, err) = run.modelpnt(&words);
        assert!(!ok && err.contains("000000000000"), "{err}");
        let replies = run.serve(&[initialize(), tool_call(1, tool, args)]);
        let (failed, text) = tool_text(&replies, 1);
        assert!(failed && text.contains("000000000000"), "{text}");
    }
    assert!(seen.lock().unwrap().is_empty(), "nothing was asked of RunPod");
}

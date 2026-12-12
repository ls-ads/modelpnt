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
    thread::spawn(move || {
        let mut status = "RUNNING".to_string();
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
            // switch replaces the image on the same Pod, and the Pod keeps it.
            if method == "PATCH" && path == "/pods/pod123" {
                image = body["image"].as_str().unwrap_or(&image).to_string();
            }
            let pod = |status: &str| {
                json!({"id": "pod123", "name": "modelpnt-qwen4", "status": status, "dataCenterId": "EUR-NO-1",
                       "image": image,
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
                ("POST", "/pods/pod123/action") => {
                    status = match body["action"].as_str() {
                        Some("stop") => "EXITED".into(),
                        Some("terminate") => "TERMINATED".into(),
                        _ => "RUNNING".into(),
                    };
                    pod(&status)
                }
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
        let mut child = self
            .command(&["mcp"])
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

    fn command(&self, args: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_modelpnt"));
        command
            .args(["--env-file", self.env_file.to_str().unwrap()])
            .args(args)
            .env("MODELPNT_HOME", &self.home)
            // The per-user config folder is asked of the OS; only a debug
            // build takes this test folder instead. The variables a decoy
            // would use point elsewhere, and must never be honoured. (A12)
            .env("MODELPNT_TEST_OS_HOME", self.home.join("os"))
            .env("APPDATA", self.home.join("decoy"))
            .env("XDG_CONFIG_HOME", self.home.join("decoy"))
            .env("HOME", self.home.join("decoy"))
            .env("MODELPNT_KEYRING", "off")
            .env("MODELPNT_RUNPOD_API", &self.api)
            .env_remove("RUNPOD_API_KEY")
            .env_remove("QW_API_KEY");
        command
    }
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
    let (ok, out, err) = run.modelpnt(&["install", "mcp-claude-code", "--allow", "lifecycle,bench"]);
    assert!(ok, "{err}");
    let mcp: Value = serde_json::from_str(&out).unwrap();
    let command = mcp["command"].to_string();
    assert!(
        command.contains("--allow-lifecycle") && command.contains("--allow-bench"),
        "{mcp}"
    );
    assert_eq!(
        mcp["allowance"]["command"],
        serde_json::json!(["modelpnt", "config", "set", "ledger", "--allow", "lifecycle,bench"])
    );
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

/// Machine setup names keys and never holds them; agent powers need both
/// halves, the launch flag and this ledger's allowance. (IFACE-004, IFACE-009)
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

    // Off a terminal, nothing grants an allowance.
    let (ok, _, err) = run.modelpnt(&["config", "set", "ledger", "--allow", "bench"]);
    assert!(!ok && err.contains("type the ledger's name"), "{err}");
    let refused = run.raw(&["mcp", "--allow-bench"]);
    assert_eq!(refused.status.code(), Some(1));
    let err = String::from_utf8_lossy(&refused.stderr);
    assert!(
        err.contains("--allow-bench") && err.contains("config set ledger --allow bench"),
        "{err}"
    );

    // An allowance planted where APPDATA, HOME or XDG_CONFIG_HOME point
    // is not honoured, and the refusal names the file that was read. (A12)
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
        std::fs::write(dir.join("config.ini"), format!("[ledger {key}]\nallow = bench\n")).unwrap();
    }
    let refused = run.raw(&["mcp", "--allow-bench"]);
    assert_eq!(refused.status.code(), Some(1));
    let err = String::from_utf8_lossy(&refused.stderr);
    let real = run.home.join("os").join("modelpnt").join("config.ini");
    assert!(
        err.contains(&real.display().to_string()),
        "the refusal names the file read: {err}"
    );

    // The person's own file can allow it; then the server starts.
    let (_, path, _) = run.modelpnt(&["config", "path"]);
    let dir = serde_json::from_str::<Value>(&path).unwrap()["path"]
        .as_str()
        .unwrap()
        .to_string();
    let file = std::path::Path::new(&dir).join("config.ini");
    let text = std::fs::read_to_string(&file).unwrap() + &format!("\n[ledger {key}]\nallow = bench\n");
    std::fs::write(&file, text).unwrap();
    let started = run.raw(&["mcp", "--allow-bench"]);
    assert!(started.status.success(), "{}", String::from_utf8_lossy(&started.stderr));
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
    let out = Command::new(env!("CARGO_BIN_EXE_modelpnt"))
        .args(["config", "path"])
        .env("MODELPNT_HOME", &run.home)
        .env_remove("MODELPNT_TEST_OS_HOME")
        .env("APPDATA", &decoy)
        .env("XDG_CONFIG_HOME", &decoy)
        .env("HOME", &decoy)
        .env("USERPROFILE", &decoy)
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
    let out = Command::new(env!("CARGO_BIN_EXE_modelpnt"))
        .args(["volume", "list"])
        .env("MODELPNT_HOME", &run.home)
        .env("MODELPNT_TEST_OS_HOME", run.home.join("os"))
        .env("MODELPNT_KEYRING", "off")
        .env("MODELPNT_RUNPOD_API", &run.api)
        .env_remove("RUNPOD_API_KEY")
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
                    {"name": "modelpnt-qwen4-1a2b3c", "zone": "zones/us-central1-a", "status": "RUNNING"}]}}})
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
    for id in [2, 3, 4] {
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
}

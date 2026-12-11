//! `modelpnt mcp`: the Model Context Protocol on standard input and output,
//! for the agent harness a person runs. (MCP-001)
//!
//! Newline-delimited JSON-RPC 2.0, served as gridpnt and storypnt serve it:
//! the 2025 revisions with `initialize`, and the 2026 one where each
//! request names its version in `_meta`.
//!
//! Every operation comes from `table` and is always listed. What an agent
//! may do is fixed when the server starts (D-019): reading, the tunnel and
//! the checks always; `--allow-lifecycle`, `--allow-deploy`, `--allow-bench`
//! and `--allow-content` for the rest. A call without its power is refused
//! by naming it. Every call goes through `ops` and is recorded with actor
//! `mcp`, so the viewer shows it. Nothing but replies is written to
//! standard output.

use std::{
    io::{self, BufRead, Write},
    process::Child,
    time::Duration,
};

use anyhow::{Result, anyhow, bail};
use serde_json::{Value, json};

use crate::{
    bench,
    config::Config,
    endpoint, experiment, fanout, install,
    ops::{DEFAULT_NAME, DEFAULT_RECIPE, DeployOptions, Ops},
    provider::Action,
    table::{self, Power},
    tunnel,
};

const LEGACY_VERSIONS: &[&str] = &["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
const MODERN_VERSIONS: &[&str] = &["2026-07-28"];
const VERSION_KEY: &str = "io.modelcontextprotocol/protocolVersion";
const SERVER_KEY: &str = "io.modelcontextprotocol/serverInfo";
const CLIENT_KEY: &str = "io.modelcontextprotocol/clientInfo";
const LIST_TTL_MS: u64 = 3_600_000;

const PARSE_ERROR: i64 = -32700;
const INVALID_REQUEST: i64 = -32600;
const NO_SUCH_METHOD: i64 = -32601;
const INVALID_PARAMS: i64 = -32602;
const UNSUPPORTED_VERSION: i64 = -32022;

const INSTRUCTIONS: &str = "modelpnt manages private model endpoints on rented GPUs. Deployments are named \
(default `qwen4`). Call status first. To use an endpoint: open_tunnel, then wait, then smoke. \
Presets are content-addressed and hold no secrets; experiments try variants on one deployment and rank \
them. Every tool is listed; one that needs a power the person did not grant is refused, naming the power.";

#[derive(Clone, Copy, Debug, Default)]
pub struct Powers {
    pub lifecycle: bool,
    pub deploy: bool,
    pub bench: bool,
    pub content: bool,
}

impl Powers {
    pub fn has(&self, power: Power) -> bool {
        match power {
            Power::Lifecycle => self.lifecycle,
            Power::Deploy => self.deploy,
            Power::Bench => self.bench,
            Power::Content => self.content,
        }
    }

    /// The instructions, saying which powers this server holds.
    fn instructions(&self) -> String {
        let granted: Vec<&str> = Power::ALL.iter().filter(|p| self.has(**p)).map(|p| p.word()).collect();
        let all: Vec<&str> = Power::ALL.iter().map(|p| p.word()).collect();
        let granted = if granted.is_empty() {
            "none".to_string()
        } else {
            granted.join(", ")
        };
        format!("{INSTRUCTIONS} Powers: {}. Granted: {granted}.", all.join(", "))
    }
}

pub struct Server {
    ops: Ops,
    powers: Powers,
    tunnels: Vec<(String, Child)>,
}

impl Drop for Server {
    fn drop(&mut self) {
        for (_, child) in &mut self.tunnels {
            child.kill().ok();
            child.wait().ok();
        }
    }
}

impl Server {
    pub fn new(ops: Ops, powers: Powers) -> Server {
        Server {
            ops,
            powers,
            tunnels: Vec::new(),
        }
    }

    pub fn tools(&self) -> Vec<Value> {
        table::OPS.iter().map(table::Op::manifest).collect()
    }

    fn call(&mut self, tool: &str, args: &Value) -> Result<Value> {
        let op = table::find(tool).ok_or_else(|| anyhow!("modelpnt has no tool `{tool}`"))?;
        op.check(args).map_err(|e| anyhow!(e))?;
        if let Some(missing) = op.powers.iter().find(|p| !self.powers.has(**p)) {
            bail!(
                "{tool} needs the {} power, which the person grants by starting `modelpnt mcp {}`",
                missing.word(),
                missing.flag()
            );
        }
        if op.needs_confirm() && args["confirm"] != true {
            bail!("{tool} spends money or cannot be undone: call it with confirm: true once the person agrees");
        }
        let s = |k: &str| args[k].as_str();
        let name = s("name").unwrap_or(DEFAULT_NAME).to_string();
        let ops = &self.ops;
        match tool {
            "list_recipes" => ops.recipes(),
            "list_deployments" => ops.deployments(),
            "status" => ops.status(),
            "show_deployment" => ops.show_deployment(&name),
            "list_events" => ops.events(s("name"), args["limit"].as_u64().unwrap_or(50) as u32),
            "list_benchmarks" => Ok(json!(
                ops.ledger.benchmarks(args["limit"].as_u64().unwrap_or(50) as u32)?
            )),
            "list_presets" => Ok(json!(ops.ledger.configs()?)),
            "show_preset" => show_preset(ops, s("preset").unwrap_or_default()),
            "add_preset" => {
                let changes = args["set"].as_object().map(|m| {
                    m.iter()
                        .map(|(k, v)| (k.clone(), v.as_str().map_or_else(|| v.to_string(), str::to_string)))
                        .collect()
                });
                save_config(ops, &name, s("runtime"), s("label"), &changes.unwrap_or_default())
            }
            "plan_experiment" => experiment::describe(ops, &experiment::parse(s("text").unwrap_or_default())?),
            "list_experiments" => Ok(json!(
                ops.ledger.experiments(args["limit"].as_u64().unwrap_or(20) as u32)?
            )),
            "list_locations" => ops.locations(DEFAULT_RECIPE),
            "list_volumes" => ops.volumes(),
            "diagnose" => ops.diagnose(&name),
            "show_log" => Ok(json!({"log": ops.logs(&name, args["lines"].as_u64().unwrap_or(200) as u32)?})),
            "install" => install::snippet(ops, &name, s("target").unwrap_or_default(), install::For::Agent),
            "open_tunnel" => {
                if self
                    .tunnels
                    .iter_mut()
                    .any(|(n, c)| *n == name && c.try_wait().ok().flatten().is_none())
                {
                    return Ok(json!({"open": true, "already": true}));
                }
                let plan = tunnel::plan(&self.ops, &name)?;
                let child = tunnel::spawn(&plan)?;
                self.tunnels.retain(|(n, _)| *n != name);
                self.tunnels.push((name, child));
                Ok(
                    json!({"open": true, "base_url": format!("http://127.0.0.1:{}/v1", plan.local_port),
                          "next": "wait, then smoke"}),
                )
            }
            "close_tunnel" => {
                let mut closed = false;
                self.tunnels.retain_mut(|(n, c)| {
                    if *n == name {
                        c.kill().ok();
                        c.wait().ok();
                        closed = true;
                        false
                    } else {
                        true
                    }
                });
                Ok(json!({"closed": closed}))
            }
            "wait" => endpoint::wait(
                ops,
                &name,
                Duration::from_secs(args["timeout_s"].as_u64().unwrap_or(300)),
            ),
            "smoke" => endpoint::smoke(ops, &name),
            "start" => ops.act(&name, Action::Start),
            "stop" => ops.act(&name, Action::Stop),
            "restart" => ops.act(&name, Action::Restart),
            "switch" => ops.switch(&name, s("runtime").unwrap_or_default()),
            "deploy" => deploy(ops, &name, args),
            "terminate" => ops.act(&name, Action::Terminate),
            "fanout" => fanout::search(
                ops,
                fanout::Request {
                    name: &name,
                    recipe: s("recipe").unwrap_or(DEFAULT_RECIPE),
                    runtime: s("runtime"),
                    selectors: args["regions"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect(),
                    interval: Duration::from_secs(args["interval_s"].as_u64().unwrap_or(60)),
                    cleanup: false,
                },
            ),
            "run_benchmark" => bench::run(
                ops,
                &name,
                &bench::RunOptions {
                    profile: s("profile").unwrap_or("short").to_string(),
                    seconds: args["seconds"].as_u64().unwrap_or(90) as u32,
                    input_tokens: args["input_tokens"].as_u64().map(|v| v as u32),
                    reasoning: "off".into(),
                    experiment_run: None,
                    variant: None,
                },
            ),
            "run_experiment" => experiment::run(ops, &experiment::parse(s("text").unwrap_or_default())?),
            _ => unreachable!("every operation in the table is handled"),
        }
    }

    /// Serve until standard input ends.
    pub fn serve(&mut self, mut input: impl BufRead, mut output: impl Write) -> io::Result<()> {
        let mut line = Vec::new();
        loop {
            line.clear();
            if input.read_until(b'\n', &mut line)? == 0 {
                return Ok(());
            }
            let reply = match std::str::from_utf8(&line) {
                Ok(text) if text.trim().is_empty() => continue,
                Ok(text) => match serde_json::from_str::<Value>(text.trim()) {
                    Ok(message) => self.answer(&message),
                    Err(error) => Some(failure(Value::Null, PARSE_ERROR, &format!("not JSON: {error}"))),
                },
                Err(_) => Some(failure(Value::Null, PARSE_ERROR, "not JSON: the line is not UTF-8")),
            };
            if let Some(reply) = reply {
                serde_json::to_writer(&mut output, &reply).map_err(io::Error::other)?;
                output.write_all(b"\n")?;
                output.flush()?;
            }
        }
    }

    pub fn answer(&mut self, message: &Value) -> Option<Value> {
        if message.is_array() {
            return Some(failure(
                Value::Null,
                INVALID_REQUEST,
                "send one message to a line, not a batch",
            ));
        }
        let id = message.get("id").cloned();
        let Some(method) = message.get("method").and_then(Value::as_str) else {
            return id.map(|id| failure(id, INVALID_REQUEST, "a request needs a method"));
        };
        let id = id?;
        let params = message.get("params").cloned().unwrap_or_else(|| json!({}));
        let client = params
            .get("clientInfo")
            .or_else(|| params.get("_meta").and_then(|m| m.get(CLIENT_KEY)));
        if let Some(name) = client.and_then(|c| c.get("name")).and_then(Value::as_str) {
            self.ops.actor = client_actor(name);
        }
        let modern = params
            .get("_meta")
            .and_then(|m| m.get(VERSION_KEY))
            .and_then(Value::as_str);
        Some(match modern {
            Some(version) if !MODERN_VERSIONS.contains(&version) => failure_with(
                id,
                UNSUPPORTED_VERSION,
                &format!("modelpnt does not speak protocol version {version}"),
                json!({"supported": MODERN_VERSIONS, "requested": version}),
            ),
            Some(_) => {
                let result = match method {
                    "server/discover" => Ok(
                        json!({"supportedVersions": MODERN_VERSIONS, "capabilities": capabilities(),
                                                  "instructions": self.powers.instructions(), "ttlMs": LIST_TTL_MS, "cacheScope": "public"}),
                    ),
                    _ => self.common(method, &params),
                };
                match result {
                    Ok(mut result) => {
                        if let Some(fields) = result.as_object_mut() {
                            fields.insert("resultType".into(), json!("complete"));
                            fields.insert("_meta".into(), json!({SERVER_KEY: server_info()}));
                            if method.ends_with("/list") {
                                fields.insert("ttlMs".into(), json!(LIST_TTL_MS));
                                fields.insert("cacheScope".into(), json!("private"));
                            }
                        }
                        success(id, result)
                    }
                    Err((code, message)) => failure(id, code, &message),
                }
            }
            None => match method {
                "initialize" => {
                    let asked = params.get("protocolVersion").and_then(Value::as_str);
                    let version = asked
                        .filter(|a| LEGACY_VERSIONS.contains(a))
                        .unwrap_or(LEGACY_VERSIONS[0]);
                    success(
                        id,
                        json!({"protocolVersion": version, "capabilities": capabilities(),
                                       "serverInfo": server_info(), "instructions": self.powers.instructions()}),
                    )
                }
                "ping" => success(id, json!({})),
                _ => match self.common(method, &params) {
                    Ok(result) => success(id, result),
                    Err((code, message)) => failure(id, code, &message),
                },
            },
        })
    }

    fn common(&mut self, method: &str, params: &Value) -> Result<Value, (i64, String)> {
        match method {
            "tools/list" => Ok(json!({"tools": self.tools()})),
            "tools/call" => {
                let name = params
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or((INVALID_PARAMS, "say which tool: name".to_string()))?;
                let arguments = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
                if !arguments.is_object() {
                    return Err((INVALID_PARAMS, "a tool's arguments are an object".to_string()));
                }
                if table::find(name).is_none() {
                    return Err((
                        INVALID_PARAMS,
                        format!("modelpnt has no tool `{name}`; tools/list names them"),
                    ));
                }
                let (text, failed) = match self.call(name, &arguments) {
                    Ok(value) => (
                        serde_json::to_string(&table::shape(for_agent(value))).unwrap_or_default(),
                        false,
                    ),
                    Err(error) => (format!("{error:#}"), true),
                };
                Ok(json!({"content": [{"type": "text", "text": text}], "isError": failed}))
            }
            _ => Err((NO_SUCH_METHOD, format!("modelpnt does not answer {method}"))),
        }
    }
}

/// A preset's canonical text, by ID, ID prefix or name. Shared by the CLI
/// and MCP.
pub fn show_preset(ops: &Ops, key: &str) -> Result<Value> {
    let (id, label, text) = ops
        .ledger
        .config(key)?
        .ok_or_else(|| anyhow!("there is no preset `{key}`: `modelpnt preset list` names them"))?;
    Ok(json!({"preset_id": id, "name": label, "text": text}))
}

/// Save the configuration a deployment (or the default recipe) would use,
/// with changes. Shared by the CLI and MCP.
pub fn save_config(
    ops: &Ops,
    name: &str,
    runtime: Option<&str>,
    label: Option<&str>,
    changes: &std::collections::BTreeMap<String, String>,
) -> Result<Value> {
    let deployment = ops.ledger.deployment(name)?;
    let recipe = match &deployment {
        Some(d) => ops.recipe_for(d)?,
        None => ops.recipe_named(DEFAULT_RECIPE)?,
    };
    let runtime = runtime
        .map(str::to_string)
        .or(deployment.map(|d| d.runtime))
        .unwrap_or_else(|| recipe.default_runtime.clone());
    let config = Config::from_settings(&recipe, &runtime, &ops.settings)?.with(changes, &recipe, &ops.settings)?;
    let id = config.id();
    ops.ledger.save_config(&id, label, &config.to_text())?;
    ops.ledger.record(
        &ops.actor,
        None,
        "config-save",
        "ok",
        json!({"config": id, "label": label}),
    )?;
    Ok(json!({"preset_id": id, "text": config.to_text()}))
}

fn deploy(ops: &Ops, name: &str, args: &Value) -> Result<Value> {
    let s = |k: &str| args[k].as_str().map(str::to_string);
    crate::cli_deploy(
        ops,
        name,
        s("recipe").as_deref(),
        s("preset").as_deref(),
        DeployOptions {
            runtime: s("runtime"),
            data_center: s("data_center"),
            volume_id: s("volume_id"),
        },
    )
}

/// What an agent may receive: an operation's own products, never machine
/// setup. The SSH address and local report folders are taken out of every
/// result. (IFACE-012, family convention 5.2)
pub fn for_agent(value: Value) -> Value {
    const WITHHELD: &[&str] = &["ssh", "report", "report_dir", "db_path", "env_file"];
    match value {
        Value::Object(map) => Value::Object(
            map.into_iter()
                .filter(|(k, _)| !WITHHELD.contains(&k.as_str()))
                .map(|(k, v)| (k, for_agent(v)))
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.into_iter().map(for_agent).collect()),
        other => other,
    }
}

/// `mcp` and the client's name, as the ledger records the actor: printable,
/// no spaces, at most 40 characters. (IFACE-017)
fn client_actor(name: &str) -> String {
    let clean: String = name.chars().filter(|c| c.is_ascii_graphic()).take(40).collect();
    if clean.is_empty() {
        "mcp".into()
    } else {
        format!("mcp {clean}")
    }
}

fn capabilities() -> Value {
    json!({"tools": {}})
}

fn server_info() -> Value {
    json!({"name": "modelpnt", "version": env!("CARGO_PKG_VERSION")})
}

fn success(id: Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}

fn failure(id: Value, code: i64, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}

fn failure_with(id: Value, code: i64, message: &str, data: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message, "data": data}})
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ledger::Ledger, settings::Settings};

    fn server(powers: Powers) -> Server {
        let ops = Ops {
            settings: Settings::default(),
            ledger: Ledger::in_memory().unwrap(),
            actor: "mcp".into(),
            recipe: None,
            db_path: std::env::temp_dir().join("modelpnt-test.sqlite3"),
        };
        Server::new(ops, powers)
    }

    fn names(server: &Server) -> Vec<String> {
        server
            .tools()
            .iter()
            .map(|t| t["name"].as_str().unwrap().to_string())
            .collect()
    }

    fn call(s: &mut Server, name: &str, arguments: Value) -> Value {
        s.answer(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                         "params": {"name": name, "arguments": arguments}}))
            .unwrap()
    }

    #[test]
    fn every_tool_is_listed_whatever_was_granted() {
        let plain = names(&server(Powers::default()));
        for name in [
            "smoke",
            "deploy",
            "terminate",
            "stop",
            "run_benchmark",
            "run_experiment",
            "show_log",
        ] {
            assert!(plain.contains(&name.to_string()), "{name}");
        }
        assert_eq!(plain.len(), table::OPS.len());
    }

    #[test]
    fn an_ungranted_call_is_refused_by_naming_its_power() {
        let mut s = server(Powers::default());
        let reply = call(&mut s, "terminate", json!({"confirm": true}));
        assert_eq!(reply["result"]["isError"], true);
        let text = reply["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("--allow-deploy"), "{text}");
        let logs = call(&mut s, "show_log", json!({}));
        assert!(
            logs["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("--allow-content")
        );
        let listed = call(&mut s, "list_recipes", json!({}));
        assert_eq!(listed["result"]["isError"], false);
        let text = listed["result"]["content"][0]["text"].as_str().unwrap();
        assert!(
            text.starts_with("{\"items\":") && text.contains("qwen4-35b-a3b"),
            "{text}"
        );
    }

    #[test]
    fn unknown_tools_and_bad_arguments_are_told_apart() {
        let mut s = server(Powers::default());
        let unknown = call(&mut s, "drop_database", json!({}));
        assert_eq!(unknown["error"]["code"], INVALID_PARAMS);
        let bad = call(&mut s, "list_events", json!({"limit": 0}));
        assert_eq!(bad["result"]["isError"], true);
        assert!(
            bad["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("1 to 500")
        );
        let extra = call(&mut s, "list_recipes", json!({"all": true}));
        assert!(
            extra["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("takes none")
        );
    }

    #[test]
    fn spending_needs_confirm_even_with_the_power() {
        let mut s = server(Powers {
            deploy: true,
            ..Powers::default()
        });
        for (tool, args) in [
            ("deploy", json!({})),
            ("fanout", json!({"regions": ["US"], "confirm": false})),
            ("terminate", json!({"confirm": false})),
        ] {
            let reply = call(&mut s, tool, args);
            let text = reply["result"]["content"][0]["text"].as_str().unwrap();
            assert!(text.contains("confirm"), "{tool}: {text}");
        }
    }

    #[test]
    fn the_client_is_named_in_the_actor_and_machine_detail_is_withheld() {
        let mut s = server(Powers::default());
        s.answer(&json!({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                         "params": {"clientInfo": {"name": "claude code\n", "version": "1"}}}))
            .unwrap();
        assert_eq!(s.ops.actor, "mcp claudecode");
        call(&mut s, "add_preset", json!({"label": "x"}));
        let events = s.ops.ledger.events(None, 1).unwrap();
        assert_eq!(events[0]["actor"], "mcp claudecode");
        let shown = for_agent(json!({"instance": {"id": "p", "ssh": "root@1.2.3.4:22"},
                                     "rows": [{"report": "C:/x", "profile": "short"}]}));
        assert_eq!(shown, json!({"instance": {"id": "p"}, "rows": [{"profile": "short"}]}));
        let snippet = call(&mut s, "install", json!({"target": "mcp-claude-code"}));
        let text = snippet["result"]["content"][0]["text"].as_str().unwrap();
        assert!(!text.contains("--db") && !text.contains("sqlite3"), "{text}");
    }

    #[test]
    fn instructions_say_which_powers_are_granted() {
        let mut s = server(Powers {
            bench: true,
            ..Powers::default()
        });
        let init = s
            .answer(&json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}))
            .unwrap();
        let text = init["result"]["instructions"].as_str().unwrap();
        assert!(text.ends_with("Granted: bench."), "{text}");
    }

    #[test]
    fn the_protocol_handshakes_both_ways() {
        let mut s = server(Powers::default());
        let init = s.answer(&json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}})).unwrap();
        assert_eq!(init["result"]["protocolVersion"], "2025-06-18");
        assert!(
            s.answer(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}))
                .is_none()
        );
        let modern = s
            .answer(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list",
                                      "params": {"_meta": {VERSION_KEY: "2026-07-28"}}}))
            .unwrap();
        assert_eq!(modern["result"]["resultType"], "complete");
        let wrong = s
            .answer(&json!({"jsonrpc": "2.0", "id": 3, "method": "tools/list",
                                     "params": {"_meta": {VERSION_KEY: "1999-01-01"}}}))
            .unwrap();
        assert_eq!(wrong["error"]["code"], UNSUPPORTED_VERSION);
    }

    #[test]
    fn an_added_preset_is_shown() {
        let mut s = server(Powers::default());
        let saved = s
            .call("add_preset", &json!({"label": "kv4", "set": {"QW_KV": "k8v4"}}))
            .unwrap();
        let shown = s.call("show_preset", &json!({"preset": "kv4"})).unwrap();
        assert_eq!(shown["preset_id"], saved["preset_id"]);
        assert!(shown["text"].as_str().unwrap().contains("QW_KV = k8v4"));
    }
}

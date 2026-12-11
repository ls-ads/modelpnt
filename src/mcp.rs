//! `modelpnt mcp`: the Model Context Protocol on standard input and output,
//! for the agent harness a person runs. (MCP-001)
//!
//! Newline-delimited JSON-RPC 2.0, served as gridpnt and storypnt serve it:
//! the 2025 revisions with `initialize`, and the 2026 one where each
//! request names its version in `_meta`.
//!
//! What an agent may do is fixed when the server starts (D-005): reading,
//! the tunnel and the checks always; lifecycle, deploying and benchmarking
//! only with `--allow-lifecycle`, `--allow-deploy` and `--allow-bench`.
//! Every call goes through `ops` and is recorded with actor `mcp`, so the
//! viewer shows it. Nothing but replies is written to standard output.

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
    tunnel,
};

const LEGACY_VERSIONS: &[&str] = &["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
const MODERN_VERSIONS: &[&str] = &["2026-07-28"];
const VERSION_KEY: &str = "io.modelcontextprotocol/protocolVersion";
const SERVER_KEY: &str = "io.modelcontextprotocol/serverInfo";
const LIST_TTL_MS: u64 = 3_600_000;

const PARSE_ERROR: i64 = -32700;
const INVALID_REQUEST: i64 = -32600;
const NO_SUCH_METHOD: i64 = -32601;
const INVALID_PARAMS: i64 = -32602;
const UNSUPPORTED_VERSION: i64 = -32022;

const INSTRUCTIONS: &str = "modelpnt manages private model endpoints on rented GPUs. Deployments are named \
(default `qwen4`). To use an endpoint: open_tunnel, then wait_ready, then smoke. Configurations are \
content-addressed and hold no secrets; experiments try variants on one deployment and rank them. \
Actions that spend money or interrupt work are only listed when the person granted them.";

#[derive(Clone, Copy, Debug, Default)]
pub struct Powers {
    pub lifecycle: bool,
    pub deploy: bool,
    pub bench: bool,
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

fn tool(name: &str, description: &str, properties: Value, required: &[&str]) -> Value {
    json!({"name": name, "description": description, "inputSchema": {
        "type": "object", "properties": properties, "required": required, "additionalProperties": false
    }})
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
        let name = json!({"type": "string", "description": "Deployment name (default qwen4)."});
        let text = json!({"type": "string"});
        let limit = json!({"type": "integer", "minimum": 1, "maximum": 500});
        let n = || json!({"name": name.clone()});
        let mut tools = vec![
            tool(
                "list_recipes",
                "List the recipes: pinned checkpoints, runtimes and compute.",
                json!({}),
                &[],
            ),
            tool(
                "list_deployments",
                "List deployments recorded in the ledger.",
                json!({}),
                &[],
            ),
            tool(
                "deployment_status",
                "Ask the provider for a deployment's state and cost, and record it.",
                n(),
                &[],
            ),
            tool(
                "list_events",
                "Recent actions from the ledger, newest first.",
                json!({"name": name, "limit": limit}),
                &[],
            ),
            tool(
                "list_benchmarks",
                "Benchmark summaries, newest first, with cost per million output tokens.",
                json!({"limit": limit}),
                &[],
            ),
            tool("list_configs", "Saved configurations (content IDs).", json!({}), &[]),
            tool(
                "show_config",
                "A configuration's text, by ID, ID prefix or name.",
                json!({"config": text}),
                &["config"],
            ),
            tool(
                "save_config",
                "Save the configuration a deployment would use with some values changed. Holds no secrets.",
                json!({"name": name, "label": text, "runtime": text,
                       "set": {"type": "object", "additionalProperties": {"type": "string"},
                               "description": "Engine settings (QW_KV, QW_SPEC, ...), compute.KEY or PROVIDER.KEY."}}),
                &[],
            ),
            tool(
                "plan_experiment",
                "Parse an experiment file's text and list each variant's configuration without running it.",
                json!({"text": text}),
                &["text"],
            ),
            tool(
                "list_experiments",
                "Experiment runs and their rankings.",
                json!({"limit": limit}),
                &[],
            ),
            tool(
                "locations",
                "Data centers with stock for the recipe's GPU.",
                json!({}),
                &[],
            ),
            tool("volumes", "Network volumes on the provider.", json!({}), &[]),
            tool(
                "diagnose",
                "GPU, driver, memory and volume space inside the container.",
                n(),
                &[],
            ),
            tool(
                "logs",
                "The last lines of the engine log.",
                json!({"name": name, "lines": limit}),
                &[],
            ),
            tool(
                "install_snippet",
                "How to point a harness or datapnt tool at the deployment (no secrets in it).",
                json!({"name": name, "target": {"enum": install::TARGETS}}),
                &["target"],
            ),
            tool(
                "open_tunnel",
                "Open the SSH tunnel to the endpoint for as long as this server runs.",
                n(),
                &[],
            ),
            tool("close_tunnel", "Close a tunnel this server opened.", n(), &[]),
            tool(
                "wait_ready",
                "Wait until the endpoint lists the model (tunnel must be open).",
                json!({"name": name, "timeout_s": {"type": "integer", "minimum": 1, "maximum": 3600}}),
                &[],
            ),
            tool(
                "smoke",
                "Synthetic checks: auth, discovery, streaming, tool calls; images on vision runtimes.",
                n(),
                &[],
            ),
        ];
        if self.powers.lifecycle {
            for (verb, what) in [
                ("start", "Start a stopped Pod."),
                ("stop", "Stop the Pod, keeping its volume."),
                ("restart", "Restart the container."),
            ] {
                tools.push(tool(verb, what, n(), &[]));
            }
            tools.push(tool(
                "switch_runtime",
                "Replace the container with another runtime of the recipe; interrupts requests.",
                json!({"name": name, "runtime": text}),
                &["runtime"],
            ));
        }
        if self.powers.deploy {
            tools.push(tool("deploy", "Create a Pod for a recipe or a saved configuration. Billed from allocation.",
                json!({"name": name, "recipe": text, "runtime": text, "config": text, "data_center": text, "volume_id": text}), &[]));
            tools.push(tool(
                "terminate",
                "Delete the Pod (the volume stays). Needs confirm: true.",
                json!({"name": name, "confirm": {"type": "boolean"}}),
                &["confirm"],
            ));
            tools.push(tool("fanout", "Search locations concurrently for capacity and keep one Pod.",
                json!({"name": name, "regions": {"type": "array", "items": text}, "runtime": text, "interval_s": {"type": "integer", "minimum": 30}}), &["regions"]));
        }
        if self.powers.bench {
            tools.push(tool("run_benchmark", "Run a load benchmark profile over the open tunnel and record it.",
                json!({"name": name, "profile": {"enum": ["short", "coding", "document", "concurrency"]},
                       "seconds": {"type": "integer", "minimum": 1, "maximum": 900}, "input_tokens": {"type": "integer", "minimum": 1}}),
                &["profile"]));
            if self.powers.lifecycle {
                tools.push(tool(
                    "run_experiment",
                    "Run an experiment file's variants on its deployment and rank them.",
                    json!({"text": text}),
                    &["text"],
                ));
            }
        }
        tools
    }

    fn call(&mut self, tool: &str, args: &Value) -> Result<Value> {
        if !self.tools().iter().any(|t| t["name"] == tool) {
            bail!("modelpnt has no tool `{tool}` here; the person may not have granted it");
        }
        let s = |k: &str| args[k].as_str();
        let name = s("name").unwrap_or(DEFAULT_NAME).to_string();
        let ops = &self.ops;
        match tool {
            "list_recipes" => ops.recipes(),
            "list_deployments" => ops.deployments(),
            "deployment_status" => ops.status(&name),
            "list_events" => ops.events(s("name"), args["limit"].as_u64().unwrap_or(50) as u32),
            "list_benchmarks" => Ok(json!(
                ops.ledger.benchmarks(args["limit"].as_u64().unwrap_or(50) as u32)?
            )),
            "list_configs" => Ok(json!(ops.ledger.configs()?)),
            "show_config" => {
                let key = s("config").unwrap_or_default();
                let (id, label, text) = ops
                    .ledger
                    .config(key)?
                    .ok_or_else(|| anyhow!("there is no configuration `{key}`"))?;
                Ok(json!({"id": id, "name": label, "text": text}))
            }
            "save_config" => {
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
            "locations" => ops.locations(DEFAULT_RECIPE),
            "volumes" => ops.volumes(),
            "diagnose" => ops.diagnose(&name),
            "logs" => Ok(json!({"log": ops.logs(&name, args["lines"].as_u64().unwrap_or(200) as u32)?})),
            "install_snippet" => install::snippet(ops, &name, s("target").unwrap_or_default(), None),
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
                          "next": "wait_ready, then smoke"}),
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
            "wait_ready" => endpoint::wait(
                ops,
                &name,
                Duration::from_secs(args["timeout_s"].as_u64().unwrap_or(300)),
            ),
            "smoke" => endpoint::smoke(ops, &name),
            "start" => ops.act(&name, Action::Start),
            "stop" => ops.act(&name, Action::Stop),
            "restart" => ops.act(&name, Action::Restart),
            "switch_runtime" => ops.switch(&name, s("runtime").unwrap_or_default()),
            "deploy" => deploy(ops, &name, args),
            "terminate" => {
                if args["confirm"] != true {
                    bail!("terminate needs confirm: true");
                }
                ops.act(&name, Action::Terminate)
            }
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
            _ => unreachable!("listed tools are handled"),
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
                                                  "instructions": INSTRUCTIONS, "ttlMs": LIST_TTL_MS, "cacheScope": "public"}),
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
                                       "serverInfo": server_info(), "instructions": INSTRUCTIONS}),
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
                let (text, failed) = match self.call(name, &arguments) {
                    Ok(value) => (serde_json::to_string_pretty(&value).unwrap_or_default(), false),
                    Err(error) => (format!("{error:#}"), true),
                };
                Ok(json!({"content": [{"type": "text", "text": text}], "isError": failed}))
            }
            _ => Err((NO_SUCH_METHOD, format!("modelpnt does not answer {method}"))),
        }
    }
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
        ops.actor,
        None,
        "config-save",
        "ok",
        json!({"config": id, "label": label}),
    )?;
    Ok(json!({"id": id, "text": config.to_text()}))
}

fn deploy(ops: &Ops, name: &str, args: &Value) -> Result<Value> {
    let s = |k: &str| args[k].as_str().map(str::to_string);
    crate::cli_deploy(
        ops,
        name,
        s("recipe").as_deref(),
        s("config").as_deref(),
        DeployOptions {
            runtime: s("runtime"),
            data_center: s("data_center"),
            volume_id: s("volume_id"),
        },
    )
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
            actor: "mcp",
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

    #[test]
    fn powers_decide_which_tools_exist() {
        let plain = server(Powers::default());
        assert!(names(&plain).contains(&"smoke".to_string()));
        assert!(
            !names(&plain)
                .iter()
                .any(|n| ["deploy", "terminate", "stop", "run_benchmark", "fanout"].contains(&n.as_str()))
        );
        let all = server(Powers {
            lifecycle: true,
            deploy: true,
            bench: true,
        });
        for name in [
            "deploy",
            "terminate",
            "stop",
            "switch_runtime",
            "run_benchmark",
            "run_experiment",
        ] {
            assert!(names(&all).contains(&name.to_string()), "{name}");
        }
    }

    #[test]
    fn ungranted_tools_are_refused_and_recorded_calls_work() {
        let mut s = server(Powers::default());
        let reply = s
            .answer(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                     "params": {"name": "terminate", "arguments": {"confirm": true}}}))
            .unwrap();
        assert_eq!(reply["result"]["isError"], true);
        let reply = s
            .answer(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                                     "params": {"name": "list_recipes", "arguments": {}}}))
            .unwrap();
        assert_eq!(reply["result"]["isError"], false);
        assert!(
            reply["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("qwen4-35b-a3b")
        );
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
    fn a_saved_config_is_listed_and_shown() {
        let mut s = server(Powers::default());
        let saved = s
            .call("save_config", &json!({"label": "kv4", "set": {"QW_KV": "k8v4"}}))
            .unwrap();
        let shown = s.call("show_config", &json!({"config": "kv4"})).unwrap();
        assert_eq!(shown["id"], saved["id"]);
        assert!(shown["text"].as_str().unwrap().contains("QW_KV = k8v4"));
    }
}

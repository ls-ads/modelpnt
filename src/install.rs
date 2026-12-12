//! Put a deployment in the hands of a model harness or a datapnt tool.
//! (INST-001..003, OPS-001)
//!
//! Every snippet points at the tunnel's loopback address and names the key
//! by its variable, never its value, so a snippet can be pasted or
//! committed without leaking it. (SAFE-001)

use std::{
    path::{Path, PathBuf},
    process::Command,
};

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

use crate::{ops::Ops, settings::PROVIDER_SECRETS, table::Power};

pub const TARGETS: &[&str] = &[
    "opencode",
    "filepnt",
    "storypnt",
    "mcp-claude-code",
    "mcp-opencode",
    "openai",
];

struct Target {
    base_url: String,
    model: String,
    title: String,
    context: u32,
    vision: bool,
}

fn target(ops: &Ops, name: &str, runtime: Option<&str>) -> Result<Target> {
    let deployment = ops.ledger.require(name)?;
    let recipe = ops.recipe_for(&deployment)?;
    let runtime = recipe.runtime(runtime.unwrap_or(&deployment.runtime))?;
    Ok(Target {
        base_url: format!("http://127.0.0.1:{}/v1", ops.settings.local_port()?),
        model: recipe.model_id.clone(),
        title: if recipe.title.is_empty() {
            recipe.model_id.clone()
        } else {
            recipe.title.clone()
        },
        context: runtime.context_for(&ops.settings)?,
        vision: runtime.vision,
    })
}

/// An OpenCode profile for the private endpoint: this provider only,
/// sharing off, and shell, edit and web tools denied.
fn opencode_profile(t: &Target) -> Value {
    json!({
        "$schema": "https://opencode.ai/config.json",
        "enabled_providers": ["modelpnt"],
        "model": format!("modelpnt/{}", t.model),
        "small_model": format!("modelpnt/{}", t.model),
        "share": "disabled",
        "autoupdate": false,
        "permission": {"bash": "deny", "edit": "deny", "webfetch": "deny", "websearch": "deny"},
        "provider": {"modelpnt": {
            "npm": "@ai-sdk/openai-compatible", "name": "Private (modelpnt)",
            "options": {"baseURL": t.base_url, "apiKey": "{env:QW_API_KEY}"},
            "models": {t.model.clone(): {
                "name": t.title, "attachment": t.vision,
                "modalities": {"input": if t.vision { json!(["text", "image"]) } else { json!(["text"]) }, "output": ["text"]},
                "limit": {"context": t.context, "output": 4096},
            }},
        }},
    })
}

/// Who a snippet is for. A person gets the full command, paths included; an
/// agent gets only the operation's own product, so no file paths. (IFACE-012)
#[derive(Clone, Copy)]
pub enum For<'a> {
    Person { env_file: Option<&'a Path> },
    Agent,
}

fn modelpnt_command(ops: &Ops, reader: For) -> Vec<String> {
    let For::Person { env_file } = reader else {
        return vec!["modelpnt".into(), "mcp".into()];
    };
    let exe = std::env::current_exe()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "modelpnt".into());
    let mut command = vec![exe];
    if let Some(file) = env_file {
        command.extend(["--env-file".into(), file.to_string_lossy().into_owned()]);
    }
    command.extend(["--db".into(), ops.db_path.to_string_lossy().into_owned(), "mcp".into()]);
    command
}

/// The launch flags for the powers asked for, and the per-ledger allowance
/// that must also be given: an agent gets a power only with both, and only
/// a person at a terminal gives the allowance. (IFACE-009, IFACE-015)
fn grant(allow: &[Power]) -> (Vec<String>, Option<Value>) {
    if allow.is_empty() {
        return (Vec::new(), None);
    }
    let flags = allow.iter().map(|p| p.flag()).collect();
    let words: Vec<&str> = allow.iter().map(|p| p.word()).collect();
    let allowance = json!({
        "how": "also allow these powers for this ledger, once, in your own terminal (it asks you to type the ledger's \
                full path); --allow states the whole list, so add any power the ledger already allows",
        "command": ["modelpnt", "config", "set", "ledger", "--allow", words.join(",")],
    });
    (flags, Some(allowance))
}

/// What to add, and where, for one harness or tool. `allow` grants powers
/// to the MCP server the snippet starts.
pub fn snippet(ops: &Ops, name: &str, what: &str, reader: For, allow: &[Power]) -> Result<Value> {
    if !allow.is_empty() && !what.starts_with("mcp-") {
        bail!("powers are for the MCP server: install mcp-claude-code or mcp-opencode with them");
    }
    let (flags, allowance) = grant(allow);
    let server = || {
        let mut command = modelpnt_command(ops, reader);
        command.extend(flags.iter().cloned());
        command
    };
    let env_file = match reader {
        For::Person { env_file } => env_file,
        For::Agent => None,
    };
    let t = target(ops, name, None)?;
    Ok(match what {
        "opencode" => json!({
            "how": "save as opencode.json in a workspace, or run `modelpnt opencode`; open the tunnel first",
            "config": opencode_profile(&t),
        }),
        "filepnt" => {
            // filepnt's own setup command. (family convention 4, IFACE-015)
            let mut args = vec![
                "filepnt".to_string(),
                "config".into(),
                "set".into(),
                format!("modelpnt-{name}"),
                "--endpoint".into(),
                t.base_url.clone(),
                "--model".into(),
                t.model.clone(),
                "--key-env".into(),
                "QW_API_KEY".into(),
            ];
            if let Some(file) = env_file {
                args.extend(["--env-file".into(), file.to_string_lossy().into_owned()]);
            }
            json!({"how": format!("run this, or `modelpnt install filepnt --run`; re-running it updates the profile and keeps its privacy. \
                          modelpnt never grants --private: to let the profile read private folders, run the command \
                          yourself with --private in your own terminal, where filepnt asks you to confirm. Once a \
                          profile is private, filepnt also asks again when its endpoint changes, so a harness cannot \
                          re-run this for you. Then annotate in batches: `filepnt file annotate DIR --model modelpnt-{name}`"),
                   "command": args})
        }
        "storypnt" => json!({
            // storypnt's own setup command in the family form. (A9, INST-003)
            "how": "run this, with QW_API_KEY set in the environment storypnt runs in (storypnt reads the \
                            variable; it is never written down), while `modelpnt tunnel open` runs; then \
                            `storypnt config check`",
            "command": ["storypnt", "config", "set", format!("modelpnt-{name}"), "--api", "compatible",
                        "--model", t.model, "--endpoint", t.base_url, "--key-env", "QW_API_KEY"],
        }),
        "mcp-claude-code" => {
            let mut args = vec![
                "claude".to_string(),
                "mcp".into(),
                "add".into(),
                "modelpnt".into(),
                "--".into(),
            ];
            args.extend(server());
            json!({"how": "run this to let Claude Code manage deployments; install again with --allow to grant powers",
                   "command": args, "allowance": allowance})
        }
        "mcp-opencode" => json!({
            "how": "merge into opencode.json; install again with --allow to grant powers",
            "config": {"mcp": {"modelpnt": {"type": "local", "command": server(), "enabled": true}}},
            "allowance": allowance,
        }),
        "openai" => json!({
            "how": "any OpenAI-compatible client, while `modelpnt tunnel open` runs",
            "base_url": t.base_url, "model": t.model, "api_key_env": "QW_API_KEY",
            "context": t.context, "vision": t.vision,
        }),
        other => bail!("install targets: {} (not `{other}`)", TARGETS.join(", ")),
    })
}

/// Register the deployment with filepnt by running its own command.
pub fn run_filepnt(ops: &Ops, name: &str, env_file: Option<&Path>) -> Result<Value> {
    let plan = snippet(ops, name, "filepnt", For::Person { env_file }, &[])?;
    let args: Vec<String> = serde_json::from_value(plan["command"].clone())?;
    ops.logged(Some(name), "install-filepnt", json!({"profile": args[3]}), || {
        let status = Command::new(&args[0])
            .args(&args[1..])
            .status()
            .context("cannot run filepnt: is it on PATH?")?;
        if !status.success() {
            bail!(
                "filepnt config exited with {status}; if the profile is private, run the printed command yourself \
                 in a terminal: `modelpnt install filepnt`"
            );
        }
        Ok(json!({"registered": args[3]}))
    })
}

/// Start OpenCode against the private endpoint, from the folder the person
/// is in, with the provider key and HF token kept out of its environment.
pub fn launch_opencode(ops: &Ops, name: &str, runtime: Option<&str>, args: &[String]) -> Result<i32> {
    let t = target(ops, name, runtime)?;
    let key = ops.settings.endpoint_key()?.to_string();
    let mut command = opencode_command(opencode_program()?, &t, &key, args);
    ops.ledger
        .record(&ops.actor, Some(name), "opencode", "ok", json!({"vision": t.vision}))?;
    Ok(command.status().context("cannot run opencode")?.code().unwrap_or(1))
}

/// The OpenCode child: the endpoint key and profile in, every provider
/// secret out, whatever the parent's environment holds. (SAFE-003)
fn opencode_command(program: PathBuf, t: &Target, key: &str, args: &[String]) -> Command {
    let mut command = Command::new(program);
    command
        .args(args)
        .env("QW_API_KEY", key)
        .env("OPENCODE_CONFIG_CONTENT", opencode_profile(t).to_string())
        .env("NO_PROXY", "127.0.0.1,localhost")
        .env("no_proxy", "127.0.0.1,localhost");
    for secret in PROVIDER_SECRETS {
        command.env_remove(secret);
    }
    command
}

fn opencode_program() -> Result<PathBuf> {
    // On Windows npm installs a .cmd wrapper that needs cmd.exe: use the
    // native executable instead.
    let names: &[&str] = if cfg!(windows) {
        &["opencode.exe"]
    } else {
        &["opencode"]
    };
    let path = std::env::var_os("PATH").unwrap_or_default();
    for dir in std::env::split_paths(&path) {
        for name in names {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    bail!("install the OpenCode executable on PATH (on Windows the native opencode.exe, or run in WSL)")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_opencode_profile_names_the_key_but_never_holds_it() {
        let t = Target {
            base_url: "http://127.0.0.1:8004/v1".into(),
            model: "m".into(),
            title: "M".into(),
            context: 8192,
            vision: true,
        };
        let profile = opencode_profile(&t);
        assert_eq!(profile["provider"]["modelpnt"]["options"]["apiKey"], "{env:QW_API_KEY}");
        for tool in ["bash", "edit", "webfetch", "websearch"] {
            assert_eq!(profile["permission"][tool], "deny", "{tool}");
        }
        assert_eq!(profile["share"], "disabled");
        assert_eq!(
            profile["provider"]["modelpnt"]["models"]["m"]["modalities"]["input"],
            json!(["text", "image"])
        );
    }

    #[test]
    fn opencode_runs_without_the_provider_secrets() {
        let t = Target {
            base_url: "http://127.0.0.1:8004/v1".into(),
            model: "m".into(),
            title: "M".into(),
            context: 8192,
            vision: false,
        };
        let command = opencode_command(PathBuf::from("opencode"), &t, "test-key", &[]);
        let envs: Vec<(String, Option<String>)> = command
            .get_envs()
            .map(|(k, v)| {
                (
                    k.to_string_lossy().into_owned(),
                    v.map(|v| v.to_string_lossy().into_owned()),
                )
            })
            .collect();
        for secret in ["RUNPOD_API_KEY", "HF_TOKEN"] {
            assert!(
                envs.contains(&(secret.to_string(), None)),
                "{secret} is removed: {envs:?}"
            );
        }
        assert!(envs.contains(&("QW_API_KEY".to_string(), Some("test-key".to_string()))));
    }

    #[test]
    fn storypnt_is_registered_in_the_family_form_without_the_key() {
        let ops = Ops {
            settings: crate::settings::Settings::default(),
            ledger: crate::ledger::Ledger::in_memory().unwrap(),
            actor: "cli".into(),
            recipe: None,
            db_path: std::env::temp_dir().join("modelpnt-install-test.sqlite3"),
        };
        ops.ledger
            .save_deployment(&crate::ledger::Deployment {
                name: "qwen4".into(),
                provider: "runpod".into(),
                recipe: "qwen4-35b-a3b".into(),
                runtime: "qwengine".into(),
                resource_id: "pod1".into(),
                data_center: None,
                volume_id: None,
                status: None,
                image: None,
                cost_per_hr: None,
                requested_at: None,
                config_id: None,
            })
            .unwrap();
        let plan = snippet(&ops, "qwen4", "storypnt", For::Agent, &[]).unwrap();
        let command: Vec<&str> = plan["command"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(command[..4], ["storypnt", "config", "set", "modelpnt-qwen4"]);
        let flag = |f: &str| command[command.iter().position(|c| *c == f).unwrap() + 1];
        assert_eq!(flag("--api"), "compatible");
        assert!(
            flag("--endpoint").starts_with("http://127.0.0.1:"),
            "a loopback endpoint"
        );
        assert_eq!(flag("--key-env"), "QW_API_KEY", "the variable's name, never its value");
        assert!(!flag("--model").is_empty());
    }
}

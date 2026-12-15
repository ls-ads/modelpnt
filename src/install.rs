//! Put a deployment in the hands of a model harness or a datapnt tool.
//! (INST-001..003, OPS-001)
//!
//! Every snippet points at the tunnel's loopback address and names the key
//! by its variable, never its value, so a snippet can be pasted or
//! committed without leaking it. (SAFE-001)

use std::{
    ffi::OsString,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

use crate::{child::Command, ops::Ops, table::Power};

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
/// `db` is the ledger the person named with `--db`, which then pins the
/// MCP launch to it; without one the launch names no ledger. (IFACE-025)
#[derive(Clone, Copy)]
pub enum For<'a> {
    Person {
        env_file: Option<&'a Path>,
        db: Option<&'a Path>,
    },
    Agent,
}

/// Where an MCP registration applies. One registration for the person
/// serves every session and project; a project's own is there for those
/// who want it. (IFACE-025, A19)
pub const SCOPES: &[&str] = &["user", "project"];

fn modelpnt_command(reader: For) -> Vec<String> {
    let For::Person { env_file, db } = reader else {
        return vec!["modelpnt".into(), "mcp".into()];
    };
    // Named bare, as the line a person pastes: the host finds modelpnt on
    // PATH, as the person's own terminal does. (A21)
    let mut command = vec!["modelpnt".to_string()];
    if let Some(file) = env_file {
        command.extend(["--env-file".into(), file.to_string_lossy().into_owned()]);
    }
    if let Some(db) = db {
        command.extend(["--db".into(), db.to_string_lossy().into_owned()]);
    }
    command.push("mcp".into());
    command
}

/// Whether a person's MCP server, launched with no keys file, can find a
/// provider key: in the credential store, or from a key command or stored
/// key named in the per-user config.
fn key_without_env_file() -> bool {
    let stored = crate::secrets::enabled() && matches!(crate::secrets::get("RUNPOD_API_KEY"), Ok(Some(_)));
    let configured = crate::machine::load().is_ok_and(|entries| {
        ["runpod", "google"].iter().any(|name| {
            crate::machine::find(&entries, name)
                .is_some_and(|e| e.values.contains_key("key-command") || e.values.contains_key("key-store"))
        })
    });
    stored || configured
}

/// For a person's MCP snippet: what the launch relies on for keys. An
/// agent host's config is often readable by the agents in it, so the
/// keys file is named only when asked for, and then said so.
/// (SAFE-003, datapnt-convention ruling)
fn keys_note(reader: For) -> Option<String> {
    match reader {
        For::Agent => None,
        For::Person {
            env_file: Some(file), ..
        } => Some(format!(
            "--with-env-file puts the path of your keys file ({}) in the host's config, where agents in that host \
             may read it",
            file.display()
        )),
        For::Person { env_file: None, .. } if key_without_env_file() => None,
        For::Person { env_file: None, .. } => Some(
            "the server finds no provider key without a keys file: store one with `modelpnt secret set \
             RUNPOD_API_KEY`, or name a command that prints it with `modelpnt config set runpod --key-command ...`"
                .into(),
        ),
    }
}

/// The launch flags, spelled as `modelpnt mcp` spells them and passed
/// through unchanged, and the per-ledger allowance content also needs: only
/// a person at a terminal gives it, so install prints it and never runs it.
/// The other powers are on already; their `--allow-` flags change nothing.
/// (IFACE-009, IFACE-015, IFACE-026, IFACE-027)
fn grant(allow: &[Power], deny: &[&str]) -> (Vec<String>, Option<Value>) {
    let mut flags: Vec<String> = allow.iter().map(|p| p.flag()).collect();
    flags.extend(
        Power::DENY_WORDS
            .iter()
            .filter(|w| deny.contains(w))
            .map(|w| format!("--deny-{w}")),
    );
    let allow: Vec<Power> = allow.iter().copied().filter(|p| !p.on_by_default()).collect();
    if allow.is_empty() {
        return (flags, None);
    }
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
/// `scope` is `user` or `project`, and `deny` the denial words
/// (`Power::DENY_WORDS`), for the MCP targets.
pub fn snippet(
    ops: &Ops,
    name: &str,
    what: &str,
    reader: For,
    allow: &[Power],
    scope: &str,
    deny: &[&str],
) -> Result<Value> {
    if !(allow.is_empty() && deny.is_empty()) && !what.starts_with("mcp-") {
        bail!("launch flags are for the MCP server: install mcp-claude-code or mcp-opencode with them");
    }
    if let Some(word) = deny.iter().find(|w| !Power::DENY_WORDS.contains(w)) {
        bail!("deny takes {}, not `{word}`", Power::DENY_WORDS.join(", "));
    }
    if !SCOPES.contains(&scope) {
        bail!("scope is user or project, not `{scope}`");
    }
    let (flags, allowance) = grant(allow, deny);
    let server = || {
        let mut command = modelpnt_command(reader);
        command.extend(flags.iter().cloned());
        command
    };
    // Only the endpoint targets need the deployment: the MCP server's
    // launch line names none, so registering it needs no deployment,
    // recipe or ledger entry. (IFACE-025, IFACE-027)
    let target = || target(ops, name, None);
    Ok(match what {
        "opencode" => json!({
            "how": "save as opencode.json in a workspace, or run `modelpnt opencode`; open the tunnel first",
            "config": opencode_profile(&target()?),
        }),
        "filepnt" => {
            let t = target()?;
            // filepnt's own setup command. (family convention 4, IFACE-015)
            let args = vec![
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
            // By the variable's name only: never the file that holds the
            // provider keys, which filepnt has no business reading.
            // (SAFE-003, family rule)
            json!({"how": format!("run this with QW_API_KEY set in the environment filepnt runs in (filepnt reads the \
                          variable; it is never written down); re-running it updates the profile and keeps its privacy. \
                          modelpnt never grants --private: to let the profile read private folders, run the command \
                          yourself with --private in your own terminal, where filepnt asks you to confirm. Once a \
                          profile is private, filepnt also asks again when its endpoint changes, so a harness cannot \
                          re-run this for you. Then annotate in batches: `filepnt file annotate DIR --model modelpnt-{name}`"),
                   "command": args})
        }
        "storypnt" => {
            let t = target()?;
            json!({
            // storypnt's own setup command in the family form. (A9, INST-003)
            "how": "run this, with QW_API_KEY set in the environment storypnt runs in (storypnt reads the \
                            variable; it is never written down), while `modelpnt tunnel open` runs; then \
                            `storypnt config check`",
            "command": ["storypnt", "config", "set", format!("modelpnt-{name}"), "--api", "compatible",
                        "--model", t.model, "--endpoint", t.base_url, "--key-env", "QW_API_KEY"],
            })
        }
        "mcp-claude-code" => {
            let mut args = vec![
                "claude".to_string(),
                "mcp".into(),
                "add".into(),
                "--scope".into(),
                scope.into(),
                "modelpnt".into(),
                "--".into(),
            ];
            args.extend(server());
            let how = if scope == "user" {
                "the line `modelpnt install mcp-claude-code` runs, once, to let Claude Code manage deployments in \
                 every session and project"
            } else {
                "the line `modelpnt install mcp-claude-code --scope project` runs in the project, to let Claude Code \
                 manage deployments there"
            };
            // The family's one shape. (A21)
            json!({
                "target": what,
                "scope": scope,
                "line": shell_line(&args),
                "command": args,
                "allowance": allowance.as_ref().map(|a| shell_line(&words_of(&a["command"]))),
                "status": "printed",
                "existing": null,
                "said": null,
                "how": how,
                "allowance_how": allowance.as_ref().map(|a| a["how"].clone()),
                "keys": keys_note(reader),
            })
        }
        "mcp-opencode" => {
            // OpenCode reads the person's own config in every project, and
            // a project's opencode.json on top of it.
            let (file, how) = if scope == "user" {
                (
                    "~/.config/opencode/opencode.json",
                    "merge into your own OpenCode config, once, for every project; launch flags such as --deny-spend or --allow-content \
                     go on the install line",
                )
            } else {
                (
                    "opencode.json",
                    "merge into the project's opencode.json; launch flags such as --deny-spend or --allow-content go on the install line",
                )
            };
            json!({
                "how": how,
                "file": file,
                "config": {"mcp": {"modelpnt": {"type": "local", "command": server(), "enabled": true}}},
                "allowance": allowance,
                "keys": keys_note(reader),
            })
        }
        "openai" => {
            let t = target()?;
            json!({
                "how": "any OpenAI-compatible client, while `modelpnt tunnel open` runs",
                "base_url": t.base_url, "model": t.model, "api_key_env": "QW_API_KEY",
                "context": t.context, "vision": t.vision,
            })
        }
        other => bail!("install targets: {} (not `{other}`)", TARGETS.join(", ")),
    })
}

/// Claude Code's `claude` on PATH: the native executable, or npm's
/// wrapper on Windows. Unit tests look only in their sandbox.
fn claude_program() -> Option<PathBuf> {
    let names: &[&str] = if cfg!(windows) {
        &["claude.exe", "claude.cmd", "claude.bat"]
    } else {
        &["claude"]
    };
    let path = match crate::folders::sandbox() {
        Some(sandbox) => sandbox.join("bin").into_os_string(),
        None => std::env::var_os("PATH")?,
    };
    std::env::split_paths(&path)
        .flat_map(|dir| names.iter().map(move |name| dir.join(name)))
        .find(|candidate| candidate.is_file())
}

/// Claude Code's own config file, where user and local registrations
/// live: in $CLAUDE_CONFIG_DIR if set, else in the home folder.
fn claude_config() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("CLAUDE_CONFIG_DIR").filter(|d| !d.is_empty()) {
        return Some(PathBuf::from(dir).join(".claude.json"));
    }
    let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" })?;
    Some(PathBuf::from(home).join(".claude.json"))
}

fn read_json(path: &std::path::Path) -> Option<Value> {
    serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()
}

/// The `modelpnt` entry of an `mcpServers` object: its command and args.
fn entry(holder: &Value) -> Option<Vec<String>> {
    let server = holder.get("mcpServers")?.get("modelpnt")?;
    let mut line = vec![server.get("command")?.as_str()?.to_string()];
    line.extend(
        server
            .get("args")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str().map(String::from)),
    );
    Some(line)
}

/// What is registered as `modelpnt` at a scope (user, project or local),
/// read from the files Claude Code keeps, never by asking `claude`, which
/// would start the server to check it. Read only. (IFACE-027)
fn registered(scope: &str, folder: &std::path::Path) -> Option<Vec<String>> {
    match scope {
        "user" => entry(&read_json(&claude_config()?)?),
        "project" => entry(&read_json(&folder.join(".mcp.json"))?),
        _ => {
            let config = read_json(&claude_config()?)?;
            // Claude Code keys a folder by its path, spelled its own way: compare
            // by spelling and, where both exist, by what the paths resolve to
            // (a link such as macOS's /var, a short name on Windows).
            let here = folder.to_string_lossy().into_owned();
            let forms = [here.clone(), here.replace('\\', "/")];
            let real = std::fs::canonicalize(folder).ok();
            let (_, project) = config.get("projects")?.as_object()?.iter().find(|(k, _)| {
                forms.iter().any(|f| f.eq_ignore_ascii_case(k))
                    || real.is_some() && std::fs::canonicalize(k).ok() == real
            })?;
            entry(project)
        }
    }
}

/// A JSON array of words as a list of strings.
fn words_of(value: &Value) -> Vec<String> {
    value
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|w| w.as_str().map(String::from))
        .collect()
}

/// Words as one line to paste into a shell: a word with a space or a quote
/// in it is double-quoted.
pub fn shell_line(words: &[String]) -> String {
    words
        .iter()
        .map(|w| {
            if w.is_empty() || w.contains(|c: char| c.is_whitespace() || c == '"' || c == '\'') {
                format!("\"{}\"", w.replace('"', "\\\""))
            } else {
                w.clone()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// `install mcp-claude-code`: register modelpnt with Claude Code by exactly
/// the line it shows, at that scope, and nothing else: no allowance, no
/// confirmation, no config of modelpnt's own. With `print` it changes
/// nothing. What is registered already is read from Claude Code's own
/// files. The result is the family's one shape; `status` is `refused` when
/// a different registration is there and `replace` was not given.
/// (IFACE-027, A21)
#[allow(clippy::too_many_arguments)]
pub fn mcp_claude_code(
    ops: &Ops,
    name: &str,
    reader: For,
    allow: &[Power],
    deny: &[&str],
    scope: &str,
    replace: bool,
    print: bool,
) -> Result<Value> {
    let mut plan = snippet(ops, name, "mcp-claude-code", reader, allow, scope, deny)?;
    let line = words_of(&plan["command"]);
    // The launch line after `--`: the program and its arguments.
    let launch = &line[line.iter().position(|w| w == "--").map_or(line.len(), |i| i + 1)..];
    let folder = std::env::current_dir().context("cannot read the current folder")?;
    let found = registered(scope, &folder);
    let different = found.as_ref().filter(|f| f.as_slice() != launch).map(|f| shell_line(f));
    plan["existing"] = json!(different);
    // A narrower scope takes precedence in this folder: local over
    // project over user.
    let narrower: &[&str] = if scope == "user" {
        &["local", "project"]
    } else {
        &["local"]
    };
    let shadow = narrower
        .iter()
        .find(|s| registered(s, &folder).is_some())
        .map(|s| format!(" A modelpnt registration at {s} scope takes precedence in this folder and was left alone."))
        .unwrap_or_default();
    let mut say = |status: &str, sentence: String| {
        plan["status"] = json!(status);
        plan["said"] = json!(format!("{sentence}{shadow}").trim());
    };

    if print {
        if let Some(existing) = &different {
            say(
                "printed",
                format!(
                    "A different modelpnt is registered at {scope} scope (`{existing}`): installing would refuse \
                     unless --replace."
                ),
            );
        } else if found.is_some() {
            say(
                "printed",
                format!("modelpnt is already registered this way at {scope} scope."),
            );
        } else if !shadow.is_empty() {
            say("printed", String::new());
        }
        return Ok(plan);
    }
    if found.is_some() && different.is_none() {
        say(
            "unchanged",
            format!("modelpnt is already registered with Claude Code at {scope} scope; nothing changed."),
        );
        return Ok(plan);
    }
    if let Some(existing) = &different
        && !replace
    {
        say(
            "refused",
            format!(
                "A different modelpnt is registered at {scope} scope (`{existing}`); nothing changed: pass --replace \
                 to replace it with `{}`.",
                shell_line(launch)
            ),
        );
        return Ok(plan);
    }
    let shown = shell_line(&line);
    let Some(claude) = claude_program() else {
        bail!("Claude Code's `claude` is not on PATH, so nothing was registered; once it is, run: {shown}");
    };
    // Claude Code needs no provider key: the person's environment less
    // every one. (SAFE-003)
    let strip = crate::child::secret_variables(&ops.settings, std::env::vars_os());
    let claude_with = |args: &[String]| {
        crate::child::task(&claude, &strip)
            .args(args)
            .stdin(std::process::Stdio::null())
            .output()
            .with_context(|| format!("cannot run {}", claude.display()))
    };
    let replaced = different.is_some();
    if replaced {
        let remove = ["mcp", "remove", "modelpnt", "--scope", scope].map(String::from);
        let removed = claude_with(&remove)?;
        if !removed.status.success() {
            bail!(
                "`claude mcp remove` failed (exit {})",
                removed.status.code().unwrap_or(1)
            );
        }
    }
    let added = claude_with(&line[1..])?;
    if !added.status.success() {
        bail!(
            "`claude mcp add` failed (exit {}); the line was: {shown}",
            added.status.code().unwrap_or(1)
        );
    }
    let reach = if scope == "user" {
        "for every session and project"
    } else {
        "for this project"
    };
    let verb = if replaced { "Replaced" } else { "Registered" };
    say(
        if replaced { "replaced" } else { "registered" },
        format!("{verb} modelpnt with Claude Code at {scope} scope, {reach}."),
    );
    Ok(plan)
}

/// The install result as a person reads it: each line to paste, or that
/// install ran, alone on its own line; everything else after `#`. (A21)
pub fn as_text(result: &Value) -> String {
    let text = |key: &str| result[key].as_str().filter(|s| !s.is_empty());
    let mut out = String::new();
    if let Some(said) = text("said") {
        out.push_str(&format!("# {said}\n"));
    }
    if let Some(existing) = text("existing") {
        out.push_str(&format!("# Registered now: {existing}\n"));
    }
    if let Some(how) = text("how").filter(|_| result["status"] == "printed") {
        out.push_str(&format!("# {how}:\n"));
    }
    if let Some(line) = text("line") {
        out.push_str(&format!("{line}\n"));
    }
    if let Some(allowance) = text("allowance") {
        let how = text("allowance_how").unwrap_or("then allow content for the ledger, in your own terminal");
        out.push_str(&format!("# {how}:\n{allowance}\n"));
    }
    if let Some(keys) = text("keys") {
        out.push_str(&format!("# {keys}\n"));
    }
    out
}

/// `install filepnt --run` would have to hand filepnt the endpoint's key,
/// and the only file modelpnt has holds the provider keys too. Until there
/// is a file holding the endpoint key alone, it refuses. (SAFE-003,
/// INST-003, family rule)
pub fn run_filepnt(ops: &Ops, name: &str) -> Result<Value> {
    ops.ledger.require(name)?;
    bail!(
        "`install filepnt --run` needs a file holding only the endpoint key, which modelpnt does not make yet: \
         run the command `modelpnt install filepnt` prints yourself, with QW_API_KEY set"
    )
}

/// Start OpenCode against the private endpoint, from the folder the person
/// is in, with the provider key and HF token kept out of its environment.
pub fn launch_opencode(ops: &Ops, name: &str, runtime: Option<&str>, args: &[String]) -> Result<i32> {
    let t = target(ops, name, runtime)?;
    let key = ops.settings.endpoint_key()?.to_string();
    let strip = crate::child::secret_variables(&ops.settings, std::env::vars_os());
    let mut command = opencode_command(opencode_program()?, &t, &key, args, &strip);
    ops.ledger
        .record(&ops.actor, Some(name), "opencode", "ok", json!({"vision": t.vision}))?;
    Ok(command.status().context("cannot run opencode")?.code().unwrap_or(1))
}

/// The OpenCode child: the endpoint key and profile in, every provider
/// secret in `strip` out, whatever the parent's environment holds.
/// (SAFE-003)
fn opencode_command(program: PathBuf, t: &Target, key: &str, args: &[String], strip: &[OsString]) -> Command {
    let mut command = crate::child::task(program, strip);
    command
        .args(args)
        .env("QW_API_KEY", key)
        .env("OPENCODE_CONFIG_CONTENT", opencode_profile(t).to_string())
        .env("NO_PROXY", "127.0.0.1,localhost")
        .env("no_proxy", "127.0.0.1,localhost");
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
    let path = match crate::folders::sandbox() {
        Some(sandbox) => sandbox.join("bin").into_os_string(),
        None => std::env::var_os("PATH").unwrap_or_default(),
    };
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
    use crate::child::secret_variables;
    use crate::settings::Settings;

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
        let strip = secret_variables(&Settings::default(), []);
        let command = opencode_command(PathBuf::from("opencode"), &t, "test-key", &[], &strip);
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
        let plan = snippet(&ops, "qwen4", "storypnt", For::Agent, &[], "user", &[]).unwrap();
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

    /// The child's environment as the command will set it: a name with
    /// `None` is removed.
    fn child_env(command: &Command) -> Vec<(String, Option<String>)> {
        command
            .get_envs()
            .map(|(k, v)| {
                (
                    k.to_string_lossy().into_owned(),
                    v.map(|v| v.to_string_lossy().into_owned()),
                )
            })
            .collect()
    }

    #[test]
    fn a_provider_key_under_a_custom_variable_is_kept_from_opencode() {
        // `config set runpod --key-env MY_RUNPOD_KEY` reads the provider key
        // from that variable, so it sits in modelpnt's own environment under
        // a name the fixed list does not know; the child would inherit it.
        let settings = Settings::from_pairs(&[
            ("RUNPOD_API_KEY", "rpa_custom_variable_value"),
            ("GOOGLE_ACCESS_TOKEN", "ya29.custom-token"),
            ("HF_TOKEN", "hf_custom_variable_value"),
            ("QW_API_KEY", "endpoint-key-for-the-child"),
        ]);
        let parent = [
            ("MY_RUNPOD_KEY", "rpa_custom_variable_value"),
            ("WORK_GCLOUD_TOKEN", "ya29.custom-token"),
            ("MY_HF", "hf_custom_variable_value"),
            ("QW_API_KEY", "endpoint-key-for-the-child"),
            ("PATH", "/usr/bin"),
            ("EDITOR", "vi"),
        ]
        .map(|(k, v)| (OsString::from(k), OsString::from(v)));
        let strip = crate::child::secret_variables(&settings, parent);
        let t = Target {
            base_url: "http://127.0.0.1:8004/v1".into(),
            model: "m".into(),
            title: "M".into(),
            context: 8192,
            vision: false,
        };
        let envs = child_env(&opencode_command(
            PathBuf::from("opencode"),
            &t,
            "endpoint-key-for-the-child",
            &[],
            &strip,
        ));
        for secret in [
            "MY_RUNPOD_KEY",
            "WORK_GCLOUD_TOKEN",
            "MY_HF",
            "RUNPOD_API_KEY",
            "GOOGLE_ACCESS_TOKEN",
            "HF_TOKEN",
        ] {
            assert!(
                envs.contains(&(secret.to_string(), None)),
                "{secret} is removed: {envs:?}"
            );
        }
        assert!(
            envs.contains(&("QW_API_KEY".into(), Some("endpoint-key-for-the-child".into()))),
            "the endpoint key is the child's: {envs:?}"
        );
        // PATH is the test sandbox's in unit tests (child::confined), so
        // only EDITOR stands for what is inherited untouched.
        assert!(
            !envs.iter().any(|(k, _)| k == "EDITOR"),
            "EDITOR is inherited untouched: {envs:?}"
        );
    }

    /// Operations over a ledger holding the deployment `qwen4`.
    fn ops_with(settings: Settings) -> Ops {
        let ops = Ops {
            settings,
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
                ..Default::default()
            })
            .unwrap();
        ops
    }

    /// A key that would show if any snippet held it.
    const KEY: &str = "abcdefghijklmnopqrstuvwxyz0123456789-KEYVALUE";

    #[test]
    fn the_opencode_profile_points_at_the_tunnels_loopback_address() {
        // The tunnel forwards LOCAL_PORT on this machine; the profile must
        // reach the endpoint there and nowhere else.
        for (settings, url) in [
            (Settings::from_pairs(&[("QW_API_KEY", KEY)]), "http://127.0.0.1:8004/v1"),
            (
                Settings::from_pairs(&[("QW_API_KEY", KEY), ("LOCAL_PORT", "9123")]),
                "http://127.0.0.1:9123/v1",
            ),
        ] {
            let ops = ops_with(settings);
            let plan = snippet(&ops, "qwen4", "opencode", For::Agent, &[], "user", &[]).unwrap();
            let options = &plan["config"]["provider"]["modelpnt"]["options"];
            assert_eq!(options["baseURL"], url);
            assert_eq!(options["apiKey"], "{env:QW_API_KEY}");
            assert_eq!(
                plan["config"]["enabled_providers"],
                json!(["modelpnt"]),
                "this provider only"
            );
            assert!(!plan.to_string().contains(KEY), "never the key's value");

            // `modelpnt opencode` hands the child the same profile.
            let t = target(&ops, "qwen4", None).unwrap();
            let envs = child_env(&opencode_command(PathBuf::from("opencode"), &t, KEY, &[], &[]));
            let profile = envs
                .iter()
                .find(|(k, _)| k == "OPENCODE_CONFIG_CONTENT")
                .and_then(|(_, v)| v.clone())
                .unwrap();
            let profile: Value = serde_json::from_str(&profile).unwrap();
            assert_eq!(profile["provider"]["modelpnt"]["options"]["baseURL"], url);
            assert!(!profile.to_string().contains(KEY));
        }
    }

    #[test]
    fn the_openai_snippet_names_the_loopback_url_model_and_key_variable() {
        let ops = ops_with(Settings::from_pairs(&[("QW_API_KEY", KEY), ("LOCAL_PORT", "9124")]));
        let plan = snippet(&ops, "qwen4", "openai", For::Agent, &[], "user", &[]).unwrap();
        let recipe = crate::recipe::load("qwen4-35b-a3b").unwrap();
        let runtime = recipe.runtime("qwengine").unwrap();
        assert_eq!(plan["base_url"], "http://127.0.0.1:9124/v1");
        assert_eq!(plan["model"], recipe.model_id.as_str());
        assert_eq!(plan["api_key_env"], "QW_API_KEY");
        assert_eq!(plan["context"], runtime.context);
        assert_eq!(plan["vision"], runtime.vision);
        assert!(plan["how"].as_str().unwrap().contains("tunnel open"));
        assert!(!plan.to_string().contains(KEY), "never the key's value: {plan}");
        // A target that does not exist is named with the ones that do.
        let error = snippet(&ops, "qwen4", "emacs", For::Agent, &[], "user", &[])
            .unwrap_err()
            .to_string();
        assert!(error.contains("openai") && error.contains("opencode"), "{error}");
    }

    #[test]
    fn filepnt_is_registered_with_the_loopback_endpoint_and_the_key_variable() {
        let ops = ops_with(Settings::from_pairs(&[("QW_API_KEY", KEY)]));
        let env_file = std::env::temp_dir().join("modelpnt-install-filepnt.env");
        for reader in [
            For::Agent,
            For::Person {
                env_file: None,
                db: None,
            },
            For::Person {
                env_file: Some(&env_file),
                db: None,
            },
        ] {
            let plan = snippet(&ops, "qwen4", "filepnt", reader, &[], "user", &[]).unwrap();
            let command: Vec<&str> = plan["command"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap())
                .collect();
            assert_eq!(command[..4], ["filepnt", "config", "set", "modelpnt-qwen4"]);
            let flag = |f: &str| command.iter().position(|c| *c == f).map(|i| command[i + 1]);
            assert_eq!(flag("--endpoint"), Some("http://127.0.0.1:8004/v1"));
            assert_eq!(flag("--model"), Some("qwen4-35b-a3b"));
            assert_eq!(flag("--key-env"), Some("QW_API_KEY"), "the variable's name");
            assert!(!command.contains(&"--private"), "modelpnt never grants it");
            assert!(!plan.to_string().contains(KEY), "never the key's value");
            assert_eq!(flag("--env-file"), None, "filepnt is never pointed at the keys file");
        }
    }

    /// No program modelpnt sets up is pointed at the file holding the
    /// provider keys: a driven program gets the endpoint and the
    /// endpoint's key by name only. The MCP server's own launch is
    /// modelpnt itself. (SAFE-003, family rule)
    #[test]
    fn no_install_target_names_the_keys_file() {
        let ops = ops_with(Settings::from_pairs(&[("QW_API_KEY", KEY)]));
        let env_file = std::env::temp_dir().join("modelpnt-install-keys.env");
        for target in TARGETS.iter().filter(|t| !t.starts_with("mcp-")) {
            let plan = snippet(
                &ops,
                "qwen4",
                target,
                For::Person {
                    env_file: Some(&env_file),
                    db: None,
                },
                &[],
                "user",
                &[],
            )
            .unwrap();
            let text = plan.to_string();
            assert!(
                !text.contains("modelpnt-install-keys") && !text.contains("--env-file"),
                "{target} names the keys file: {text}"
            );
        }
    }

    #[test]
    fn mcp_opencode_gives_the_launch_flags_and_the_ledger_allowance_together() {
        let ops = ops_with(Settings::from_pairs(&[("QW_API_KEY", KEY)]));
        let server = |plan: &Value| -> Vec<String> {
            serde_json::from_value(plan["config"]["mcp"]["modelpnt"]["command"].clone()).unwrap()
        };

        // Without powers: the server starts with none, and no allowance is asked.
        let plain = snippet(&ops, "qwen4", "mcp-opencode", For::Agent, &[], "user", &[]).unwrap();
        assert_eq!(server(&plain), ["modelpnt", "mcp"]);
        assert_eq!(plain["config"]["mcp"]["modelpnt"]["type"], "local");
        assert!(plain["allowance"].is_null());

        // With powers: both halves, the launch flags and the allowance.
        // Launch flags pass through as `modelpnt mcp` spells them; powers on
        // already need no allowance, content gets both halves. (IFACE-027)
        let on = snippet(
            &ops,
            "qwen4",
            "mcp-opencode",
            For::Agent,
            &[Power::Lifecycle, Power::Bench],
            "user",
            &[],
        )
        .unwrap();
        assert_eq!(server(&on), ["modelpnt", "mcp", "--allow-lifecycle", "--allow-bench"]);
        assert!(on["allowance"].is_null());
        let denied = snippet(
            &ops,
            "qwen4",
            "mcp-opencode",
            For::Agent,
            &[],
            "user",
            &["spend", "deploy"],
        )
        .unwrap();
        assert_eq!(server(&denied), ["modelpnt", "mcp", "--deny-deploy", "--deny-spend"]);
        assert!(snippet(&ops, "qwen4", "mcp-opencode", For::Agent, &[], "user", &["content"]).is_err());
        let allow = [Power::Content];
        let granted = snippet(&ops, "qwen4", "mcp-opencode", For::Agent, &allow, "user", &[]).unwrap();
        assert_eq!(server(&granted), ["modelpnt", "mcp", "--allow-content"]);
        assert_eq!(
            granted["allowance"]["command"],
            json!(["modelpnt", "config", "set", "ledger", "--allow", "content"])
        );

        // A person's snippet starts this binary on the person's own ledger,
        // named nowhere, flags last; a ledger the person named pins it.
        // (IFACE-025)
        let person = snippet(
            &ops,
            "qwen4",
            "mcp-opencode",
            For::Person {
                env_file: None,
                db: None,
            },
            &allow,
            "user",
            &[],
        )
        .unwrap();
        let command = server(&person);
        assert_eq!(command[1..], ["mcp", "--allow-content"]);
        let pinned = For::Person {
            env_file: None,
            db: Some(&ops.db_path),
        };
        let command = server(&snippet(&ops, "qwen4", "mcp-opencode", pinned, &allow, "user", &[]).unwrap());
        let db = ops.db_path.to_string_lossy().into_owned();
        assert_eq!(command[1..], ["--db", db.as_str(), "mcp", "--allow-content"]);
        assert!(snippet(&ops, "qwen4", "mcp-opencode", For::Agent, &[], "team", &[]).is_err());
        assert_eq!(person["allowance"], granted["allowance"]);

        // Powers go only to a target that starts the MCP server.
        assert!(snippet(&ops, "qwen4", "opencode", For::Agent, &allow, "user", &[]).is_err());
        assert!(!granted.to_string().contains(KEY));
    }

    /// A person's MCP snippet names no keys file unless they ask for one,
    /// and says how to give the server a key without it; asked for, it
    /// says in one line what that puts in the host's config.
    /// (SAFE-003, datapnt-convention ruling)
    #[test]
    fn a_persons_mcp_snippet_names_the_keys_file_only_when_asked() {
        let ops = ops_with(Settings::from_pairs(&[("QW_API_KEY", KEY)]));
        let env_file = std::env::temp_dir().join("modelpnt-install-mcp-keys.env");
        let file = env_file.to_string_lossy().into_owned();
        for target in ["mcp-claude-code", "mcp-opencode"] {
            // Unit tests have no key command or stored key (the sandbox).
            let plain = snippet(
                &ops,
                "qwen4",
                target,
                For::Person {
                    env_file: None,
                    db: None,
                },
                &[],
                "user",
                &[],
            )
            .unwrap();
            let text = plain.to_string();
            assert!(
                !text.contains("--env-file") && !text.contains(&file),
                "{target}: {text}"
            );
            let keys = plain["keys"].as_str().unwrap_or_else(|| panic!("{target}: {plain}"));
            assert!(
                keys.contains("modelpnt secret set RUNPOD_API_KEY") && keys.contains("--key-command"),
                "{keys}"
            );

            let asked = snippet(
                &ops,
                "qwen4",
                target,
                For::Person {
                    env_file: Some(&env_file),
                    db: None,
                },
                &[],
                "user",
                &[],
            )
            .unwrap();
            assert!(asked.to_string().contains("--env-file"), "{target}: {asked}");
            let note = asked["keys"].as_str().unwrap();
            assert!(note.contains("puts the path of your keys file"), "{note}");
        }
    }
}

//! The private way in: SSH local forwarding to the engine's loopback port.
//! (TUN-001, SAFE-002)
//!
//! The Pod's host key is read through the provider's authenticated exec
//! API and pinned in a known_hosts file of its own, so the first connection
//! is already verified.

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
};

use anyhow::{Context, Result, anyhow, bail};
use serde_json::json;

use crate::ops::Ops;

pub struct Plan {
    pub args: Vec<String>,
    pub local_port: u16,
    pub known_hosts: PathBuf,
}

/// Read and pin the host key, and build the `ssh` arguments.
/// Wait for the Pod's SSH address, then plan the tunnel: a Pod still
/// starting has none yet, and a tunnel opened then would quit at once,
/// leaving `wait` with nothing to reach.
pub fn plan_when_ready(ops: &Ops, name: &str, timeout: std::time::Duration) -> Result<Plan> {
    let deployment = ops.ledger.require(name)?;
    let provider = ops.provider(&deployment.provider)?;
    let start = std::time::Instant::now();
    let mut told = false;
    while provider.instance(&deployment.resource_id)?.ssh.is_none() {
        if start.elapsed() >= timeout {
            bail!(
                "Pod {} had no SSH address within {} s: check `modelpnt deployment show {name}` and the Pod's startup logs",
                deployment.resource_id,
                timeout.as_secs()
            );
        }
        if !told {
            eprintln!("Waiting for Pod {}'s SSH address…", deployment.resource_id);
            told = true;
        }
        crate::interrupt::sleep(std::time::Duration::from_secs(2).min(timeout))?;
    }
    plan(ops, name)
}

pub fn plan(ops: &Ops, name: &str) -> Result<Plan> {
    let deployment = ops.ledger.require(name)?;
    let recipe = ops.recipe_for(&deployment)?;
    let provider = ops.provider(&deployment.provider)?;
    let instance = provider.instance(&deployment.resource_id)?;
    let Some(ssh) = instance.ssh else {
        bail!("direct SSH is not available yet: wait for the Pod to start, or check its TCP port mapping");
    };
    let public_key = provider.host_key(&deployment.resource_id)?;
    let key = pinned_key(&public_key)?;
    // A Google ID is ZONE/NAME; the alias names a file, so no slash.
    let alias = format!("{}-{}", provider.name(), instance.id.replace('/', "-"));
    let dir = ops
        .db_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_default()
        .join("known_hosts");
    fs::create_dir_all(&dir).with_context(|| format!("cannot create {}", dir.display()))?;
    let known_hosts = dir.join(format!("{alias}_known_hosts"));
    fs::write(&known_hosts, format!("{alias} {key}\n"))
        .with_context(|| format!("cannot write {}", known_hosts.display()))?;

    let local_port = ops.settings.local_port()?;
    let identity = expand_home(ops.settings.get_or("SSH_KEY_PATH", "~/.ssh/id_ed25519"));
    let args = vec![
        "-N".into(),
        "-L".into(),
        format!("127.0.0.1:{local_port}:127.0.0.1:{}", recipe.port),
        "-o".into(),
        "ExitOnForwardFailure=yes".into(),
        "-o".into(),
        "ServerAliveInterval=30".into(),
        "-o".into(),
        "StrictHostKeyChecking=yes".into(),
        "-o".into(),
        format!("HostKeyAlias={alias}"),
        "-o".into(),
        known_hosts_option(&known_hosts),
        "-o".into(),
        "IdentitiesOnly=yes".into(),
        "-i".into(),
        identity.to_string_lossy().into_owned(),
        "-p".into(),
        ssh.port.to_string(),
        format!("{}@{}", ssh.user, ssh.host),
    ];
    ops.ledger.record(
        &ops.actor,
        Some(name),
        "host-key-pinned",
        "ok",
        json!({"local_port": local_port, "host_key_alias": alias}),
    )?;
    Ok(Plan {
        args,
        local_port,
        known_hosts,
    })
}

/// `UserKnownHostsFile=PATH`, forward slashes, quoted only when the path
/// has a space: some ssh builds (MSYS's, under Git Bash) refuse quotes
/// they do not need.
fn known_hosts_option(path: &Path) -> String {
    let path = path.to_string_lossy().replace('\\', "/");
    if path.contains(char::is_whitespace) {
        format!("UserKnownHostsFile=\"{path}\"")
    } else {
        format!("UserKnownHostsFile={path}")
    }
}

/// The OpenSSH client: Windows' own when it is there, since a shell's PATH
/// may put another build first; `ssh` from PATH otherwise.
fn ssh_program() -> PathBuf {
    if cfg!(windows)
        && let Some(root) = std::env::var_os("SystemRoot")
    {
        let system = PathBuf::from(root).join("System32").join("OpenSSH").join("ssh.exe");
        if system.is_file() {
            return system;
        }
    }
    PathBuf::from("ssh")
}

/// The key type and body of an Ed25519 public key line, comment dropped.
pub fn pinned_key(line: &str) -> Result<String> {
    let mut parts = line.split_whitespace();
    match (parts.next(), parts.next()) {
        (Some("ssh-ed25519"), Some(body))
            if !body.is_empty() && body.chars().all(|c| c.is_ascii_alphanumeric() || "+/=".contains(c)) =>
        {
            Ok(format!("ssh-ed25519 {body}"))
        }
        _ => Err(anyhow!("the Pod did not return an Ed25519 SSH host key")),
    }
}

pub fn expand_home(path: &str) -> PathBuf {
    match path.strip_prefix("~/").or_else(|| path.strip_prefix("~\\")) {
        Some(rest) => std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .map_or_else(|| PathBuf::from(path), |home| PathBuf::from(home).join(rest)),
        None => PathBuf::from(path),
    }
}

/// Hold the tunnel open in this terminal until SSH exits, and record how
/// it ended.
pub fn run(ops: &Ops, name: &str, plan: &Plan) -> Result<i32> {
    eprintln!("Forwarding http://127.0.0.1:{}/v1 while SSH is open.", plan.local_port);
    let status = Command::new(ssh_program())
        .args(&plan.args)
        .status()
        .context("cannot run ssh: install OpenSSH")?;
    let code = status.code().unwrap_or(1);
    // 255 is ssh's own failure; other codes come from a closed session.
    let outcome = if code == 255 { "error" } else { "ok" };
    ops.ledger.record(
        &ops.actor,
        Some(name),
        "tunnel",
        outcome,
        json!({"local_port": plan.local_port, "exit": code}),
    )?;
    Ok(code)
}

/// Open the tunnel as a child of this process, for the MCP server.
pub fn spawn(plan: &Plan) -> Result<Child> {
    Command::new(ssh_program())
        .args(&plan.args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .context("cannot run ssh: install OpenSSH")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_known_hosts_path_is_quoted_only_when_it_must_be() {
        assert_eq!(
            known_hosts_option(Path::new("C:\\data\\kh")),
            "UserKnownHostsFile=C:/data/kh"
        );
        assert_eq!(
            known_hosts_option(Path::new("/home/a b/kh")),
            "UserKnownHostsFile=\"/home/a b/kh\""
        );
    }

    #[test]
    fn only_ed25519_host_keys_are_pinned() {
        assert_eq!(
            pinned_key("ssh-ed25519 AAAAC3Nza+/= root@pod").unwrap(),
            "ssh-ed25519 AAAAC3Nza+/="
        );
        assert!(pinned_key("ssh-rsa AAAA").is_err());
        assert!(pinned_key("ssh-ed25519 bad;chars").is_err());
        assert!(pinned_key("").is_err());
    }
}

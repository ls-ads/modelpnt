//! The private way in: SSH local forwarding to the engine's loopback port.
//! (TUN-001, SAFE-002)
//!
//! The Pod's host key is read through the provider's authenticated exec
//! API and pinned in a known_hosts file of its own, so the first connection
//! is already verified.

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Child, Stdio},
};

use anyhow::{Context, Result, anyhow, bail, ensure};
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
    // The SSH address is listed before the container can run commands, and
    // the host key is read by one: the provider answers 409 until it can.
    let left = timeout.saturating_sub(start.elapsed());
    while_starting(left, || provider.host_key(&deployment.resource_id))?;
    plan(ops, name)
}

/// Repeat `read` while the provider answers 409 (the Pod is still
/// starting), for at most `timeout`; any other answer is returned at once.
fn while_starting<T>(timeout: std::time::Duration, mut read: impl FnMut() -> Result<T>) -> Result<T> {
    let pause = if cfg!(test) {
        std::time::Duration::ZERO
    } else {
        std::time::Duration::from_secs(3)
    };
    let start = std::time::Instant::now();
    loop {
        match read() {
            Err(error) if crate::provider::status_of(&error) == Some(409) && start.elapsed() < timeout => {
                crate::interrupt::sleep(pause)?;
            }
            Err(error) if crate::provider::status_of(&error) == Some(409) => {
                return Err(error.context(format!(
                    "the Pod could not run commands within {} s of having an SSH address; try `modelpnt tunnel open` again in a minute",
                    timeout.as_secs()
                )));
            }
            other => return other,
        }
    }
}

pub fn plan(ops: &Ops, name: &str) -> Result<Plan> {
    let deployment = ops.ledger.require(name)?;
    let recipe = ops.recipe_for(&deployment)?;
    let provider = ops.provider(&deployment.provider)?;
    let instance = provider.instance(&deployment.resource_id)?;
    let (pinned, known_hosts, alias) = pinned(ops, provider.as_ref(), &instance)?;
    let local_port = ops.settings.local_port()?;
    let mut args = vec![
        "-N".into(),
        "-L".into(),
        format!("127.0.0.1:{local_port}:127.0.0.1:{}", recipe.port),
        "-o".into(),
        "ExitOnForwardFailure=yes".into(),
        "-o".into(),
        "ServerAliveInterval=30".into(),
    ];
    args.extend(pinned);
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

/// The `ssh` arguments that reach one Pod and nothing else: its host key,
/// read through the provider and written to a known_hosts file of its own,
/// the person's identity, the port and the address last. Also that file
/// and the alias the key is pinned under.
pub(crate) fn pinned(
    ops: &Ops,
    provider: &dyn crate::provider::Provider,
    instance: &crate::provider::Instance,
) -> Result<(Vec<String>, PathBuf, String)> {
    let Some(ssh) = &instance.ssh else {
        bail!("direct SSH is not available yet: wait for the Pod to start, or check its TCP port mapping");
    };
    let public_key = provider.host_key(&instance.id)?;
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
    let identity = expand_home(ops.settings.get_or("SSH_KEY_PATH", "~/.ssh/id_ed25519"));
    let args = vec![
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
    Ok((args, known_hosts, alias))
}

/// The public half of the key modelpnt connects with, as `TYPE BASE64`,
/// after checking that both halves are there and are what they should be.
/// A Pod that is paid for and then cannot be reached is the cost of a
/// wrong path here, so a run asks before it creates one. Nothing of the
/// private file is read beyond its first line, and none of it is shown.
pub fn public_key(ops: &Ops) -> Result<String> {
    public_key_at(&expand_home(ops.settings.get_or("SSH_KEY_PATH", "~/.ssh/id_ed25519")))
}

fn public_key_at(path: &Path) -> Result<String> {
    use std::io::{BufRead, Read};
    let fix = "set SSH_KEY_PATH, or ssh-key in the runpod entry of `modelpnt config`, to an SSH private key \
               whose public half is beside it as .pub";
    let mut first = String::new();
    let opened = fs::File::open(path).and_then(|file| std::io::BufReader::new(file).take(120).read_line(&mut first));
    ensure!(
        opened.is_ok() && first.starts_with("-----BEGIN ") && first.contains("PRIVATE KEY"),
        "{} is not an SSH private key: {fix}",
        path.display()
    );
    let public = fs::read_to_string(format!("{}.pub", path.display())).unwrap_or_default();
    let mut parts = public.split_whitespace();
    match (parts.next(), parts.next()) {
        (Some(kind), Some(body))
            if (kind.starts_with("ssh-") || kind.starts_with("ecdsa-") || kind.starts_with("sk-"))
                && body.len() >= 40
                && body.chars().all(|c| c.is_ascii_alphanumeric() || "+/=".contains(c)) =>
        {
            Ok(format!("{kind} {body}"))
        }
        _ => bail!("{}.pub is not an SSH public key: {fix}", path.display()),
    }
}

/// Run one command on a Pod over SSH, its host key pinned as for a tunnel,
/// and return what it printed. `input` is written to the command's standard
/// input and nowhere else: it is how a short-lived token reaches a Pod
/// without entering the Pod's environment, a command line or the provider's
/// API. The command itself must therefore hold no secret. What ssh or the
/// command wrote to standard error is dropped, never relayed.
pub fn run_on(
    ops: &Ops,
    provider: &dyn crate::provider::Provider,
    instance: &crate::provider::Instance,
    command: &str,
    input: &str,
    timeout: std::time::Duration,
) -> Result<String> {
    stream_on(
        ops,
        provider,
        instance,
        command,
        std::io::Cursor::new(input.as_bytes().to_vec()),
        timeout,
    )
}

/// Feed binary data directly to a fixed command on the pinned SSH host.
pub(crate) fn stream_on(
    ops: &Ops,
    provider: &dyn crate::provider::Provider,
    instance: &crate::provider::Instance,
    command: &str,
    mut input: impl std::io::Read + Send + 'static,
    timeout: std::time::Duration,
) -> Result<String> {
    use std::io::Read;
    let (pinned, _, _) = pinned(ops, provider, instance)?;
    let mut child = crate::child::ssh(ssh_program())
        .args(["-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20"])
        .args(&pinned)
        .arg(command)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("cannot run ssh: install OpenSSH")?;
    // Written and read on threads of their own, so a full pipe on either
    // side cannot hold the other up, and the wait below can give up.
    let mut stdin = child.stdin.take().context("ssh has no standard input")?;
    let mut stdout = child.stdout.take().context("ssh has no standard output")?;
    let mut stderr = child.stderr.take().context("ssh has no standard error")?;
    let complaints = std::thread::spawn(move || {
        let mut text = String::new();
        stderr.read_to_string(&mut text).ok();
        text
    });
    let writer = std::thread::spawn(move || std::io::copy(&mut input, &mut stdin).is_ok());
    let reader = std::thread::spawn(move || {
        let mut text = String::new();
        stdout.read_to_string(&mut text).map(|_| text)
    });
    let start = std::time::Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().context("cannot wait for ssh")? {
            break status;
        }
        if start.elapsed() >= timeout {
            child.kill().ok();
            child.wait().ok();
            bail!(
                "the command on Pod {} did not answer within {} s",
                instance.id,
                timeout.as_secs()
            );
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    };
    let sent = writer.join().unwrap_or(false);
    let printed = reader.join().ok().and_then(Result::ok);
    // 255 is ssh's own failure: no connection, or the host key did not match.
    if !status.success() || !sent {
        let said = complaints.join().unwrap_or_default();
        bail!(
            "the command on Pod {} failed over SSH (exit {}): {}",
            instance.id,
            status.code().unwrap_or(-1),
            ssh_complaint(status.code(), &said)
        );
    }
    printed.with_context(|| format!("Pod {} answered with something that is not text", instance.id))
}

/// Why ssh or the command failed, as one of a few fixed phrases. What ssh
/// and the Pod print is never relayed: only which phrase it matched.
fn ssh_complaint(exit: Option<i32>, said: &str) -> &'static str {
    let said = said.to_ascii_lowercase();
    let has = |words: &[&str]| words.iter().any(|word| said.contains(word));
    if exit != Some(255) {
        "the command itself failed on the Pod"
    } else if has(&[
        "bad permissions",
        "no such file",
        "invalid format",
        "error in libcrypto",
        "identity file",
    ]) {
        // Checked before the refusal it causes: ssh drops a key file it
        // cannot use and is then turned away for having offered none.
        "this machine's SSH key file could not be used (SSH_KEY_PATH, or ssh-key in the runpod entry)"
    } else if has(&["permission denied"]) {
        "the Pod refused this machine's SSH key"
    } else if has(&[
        "host key verification failed",
        "host key for",
        "remote host identification",
    ]) {
        "the Pod's host key is not the one RunPod reported"
    } else if has(&["connection refused"]) {
        "nothing is listening on the Pod's SSH port yet"
    } else if has(&["timed out", "timeout"]) {
        "the Pod's SSH port did not answer in time"
    } else if has(&[
        "connection reset",
        "connection closed",
        "kex_exchange_identification",
        "broken pipe",
    ]) {
        "the Pod closed the connection before SSH was set up"
    } else {
        "ssh could not connect"
    }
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
pub(crate) fn ssh_program() -> PathBuf {
    // Unit tests: the sandbox's (absent) ssh, never the person's.
    if let Some(sandbox) = crate::folders::sandbox() {
        return sandbox.join("bin").join("ssh");
    }
    // Tests name a stand-in, so no test can reach the person's real ssh and
    // its settings. Only a debug build reads this. (family test rule)
    #[cfg(debug_assertions)]
    if let Some(stand_in) = std::env::var_os("MODELPNT_TEST_SSH") {
        return PathBuf::from(stand_in);
    }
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
    let status = crate::child::ssh(ssh_program())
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
    crate::child::ssh(ssh_program())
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
    fn a_key_file_that_is_not_a_key_is_caught_before_a_pod_is_paid_for() {
        let dir = crate::folders::sandbox().unwrap().join("tunnel-keys");
        fs::create_dir_all(&dir).unwrap();
        let key = dir.join("id_test");
        // Some other file named as the key, as a mistyped setting does.
        fs::write(&key, "# A readme\nSENTINEL-private\n").unwrap();
        let error = public_key_at(&key).unwrap_err().to_string();
        assert!(
            error.contains("is not an SSH private key") && error.contains("SSH_KEY_PATH"),
            "{error}"
        );
        assert!(!error.contains("SENTINEL") && !error.contains("readme"));
        assert!(public_key_at(&dir.join("absent")).is_err());
        // A private key with no public half beside it.
        fs::write(&key, "-----BEGIN OPENSSH PRIVATE KEY-----\nSENTINEL-private\n").unwrap();
        let error = public_key_at(&key).unwrap_err().to_string();
        assert!(error.contains("id_test.pub is not an SSH public key"), "{error}");
        let body = "AAAAC3NzaC1lZDI1NTE5AAAAIStandInPublicKeyStandInPublicKey+/==";
        fs::write(dir.join("id_test.pub"), format!("ssh-ed25519 {body} me@host\n")).unwrap();
        assert_eq!(
            public_key_at(&key).unwrap(),
            format!("ssh-ed25519 {body}"),
            "the comment is left out"
        );
        fs::write(dir.join("id_test.pub"), "ssh-ed25519 not;a;key").unwrap();
        assert!(public_key_at(&key).is_err());
    }

    #[test]
    fn an_ssh_failure_is_named_by_kind_and_never_quoted() {
        let said = "Load key \"./x\": bad permissions\nroot@198.51.100.7: Permission denied (publickey).";
        assert!(ssh_complaint(Some(255), said).contains("key file could not be used"));
        assert_eq!(
            ssh_complaint(Some(255), "root@198.51.100.7: Permission denied (publickey)."),
            "the Pod refused this machine's SSH key"
        );
        assert!(ssh_complaint(Some(255), "connect to host x port 1: Connection refused").contains("listening"));
        assert!(ssh_complaint(Some(255), "Host key verification failed.").contains("host key"));
        assert!(ssh_complaint(Some(255), "Connection timed out").contains("in time"));
        assert_eq!(ssh_complaint(Some(255), "SENTINEL gibberish"), "ssh could not connect");
        assert_eq!(
            ssh_complaint(Some(1), "Permission denied"),
            "the command itself failed on the Pod"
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

    #[test]
    fn a_pod_still_starting_is_asked_again_and_only_for_a_while() {
        let conflict = || -> anyhow::Error {
            crate::provider::ProviderError {
                status: 409,
                code: "conflict".into(),
                capacity: false,
            }
            .into()
        };
        // Two 409s, then the key: returned.
        let mut tries = 0;
        let key = while_starting(std::time::Duration::from_secs(60), || {
            tries += 1;
            if tries < 3 { Err(conflict()) } else { Ok("key") }
        });
        assert_eq!((key.unwrap(), tries), ("key", 3));
        // Any other error ends it at once.
        let mut tries = 0;
        let other = while_starting(std::time::Duration::from_secs(60), || -> Result<()> {
            tries += 1;
            bail!("HTTP 401")
        });
        assert!(other.is_err() && tries == 1);
        // 409 for good: ends once the time is spent, and says what to do.
        let error = while_starting(std::time::Duration::ZERO, || -> Result<()> { Err(conflict()) }).unwrap_err();
        assert!(
            format!("{error:#}").contains("try `modelpnt tunnel open` again"),
            "{error:#}"
        );
    }
}

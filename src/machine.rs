//! Per-user machine setup: `modelpnt config`. (IFACE-004, D-022)
//!
//! One INI file, `config.ini`, in the OS's per-user config folder. It holds
//! how each key is named (never a key), the provider defaults, the local
//! port, and which agent powers each ledger allows:
//!
//! ```ini
//! [runpod]
//! key-store = RUNPOD_API_KEY
//! data-center = EUR-NO-1
//! volume-id = abc123
//! ssh-key = ~/.ssh/id_ed25519
//!
//! [endpoint]
//! key-env = QW_API_KEY
//! local-port = 8004
//!
//! [colab]
//! project = my-quota-project
//! session-max-life-seconds = 14400
//!
//! [batch]
//! bucket = my-art-bucket
//! prefix-root = art
//!
//! [ledger C:/Users/me/AppData/Local/modelpnt/modelpnt.sqlite3]
//! allow = lifecycle bench
//! ```
//!
//! The process environment and `--env-file` still override every value,
//! with the variable names the Python CLI used. The file is never read from
//! `MODELPNT_HOME`: a power allowance is trust, and trust is not taken from
//! an environment variable a project could set (family convention 8.9).

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail};

use crate::table::Power;

/// The entries modelpnt knows, and the settings each may hold.
pub const ENTRIES: &[(&str, &[&str])] = &[
    ("runpod", &["data-center", "volume-id", "ssh-key", "stop-at"]),
    // The key is an access token, best from `--key-command "gcloud auth
    // print-access-token"`; the data center is a zone, the volume a disk.
    (
        "google",
        &[
            "project",
            "data-center",
            "volume-id",
            "ssh-key",
            "machine-type",
            "accelerator",
            "max-run-seconds",
            "termination-action",
        ],
    ),
    // Defaults an agent would otherwise have to be told: the project whose
    // Colab API quota is used, and the limits a session starts with.
    (
        "colab",
        &[
            "project",
            "session-max-life-seconds",
            "session-idle-seconds",
            "session-slots",
        ],
    ),
    // Where batch runs and pipelines keep their files, and where the batch
    // recipes are on this machine. Names of the person's own
    // infrastructure, so they live here and in no repository.
    ("batch", &["bucket", "prefix-root", "recipes-dir"]),
    ("endpoint", &["local-port"]),
    ("huggingface", &[]),
    // The short-lived, bucket-scoped token a run is handed. Best from a
    // key command, so a long-lived server mints a fresh one for each call.
    ("storage", &[]),
];

/// Ways to name a key. Exactly one per entry.
pub const KEY_SOURCES: &[&str] = &["key-env", "key-command", "key-store"];

/// Which environment variable each setting stands in for, so the
/// environment and `--env-file` keep overriding it.
pub fn variable(entry: &str, setting: &str) -> Option<&'static str> {
    Some(match (entry, setting) {
        ("runpod", "key") => "RUNPOD_API_KEY",
        ("runpod", "data-center") => "RUNPOD_DATACENTER",
        ("runpod", "volume-id") => "RUNPOD_VOLUME_ID",
        ("runpod", "ssh-key") => "SSH_KEY_PATH",
        ("runpod", "stop-at") => "RUNPOD_STOP_AT",
        ("google", "key") => "GOOGLE_ACCESS_TOKEN",
        ("google", "project") => "GOOGLE_PROJECT",
        ("google", "data-center") => "GOOGLE_ZONE",
        ("google", "volume-id") => "GOOGLE_DISK",
        ("google", "ssh-key") => "SSH_KEY_PATH",
        ("google", "machine-type") => "GOOGLE_MACHINE_TYPE",
        ("google", "accelerator") => "GOOGLE_ACCELERATOR",
        ("google", "max-run-seconds") => "GOOGLE_MAX_RUN_SECONDS",
        ("google", "termination-action") => "GOOGLE_TERMINATION_ACTION",
        ("colab", "key") => "COLAB_ACCESS_TOKEN",
        ("colab", "project") => crate::defaults::PROJECT,
        ("colab", "session-max-life-seconds") => crate::defaults::MAX_LIFE_S,
        ("colab", "session-idle-seconds") => crate::defaults::IDLE_S,
        ("colab", "session-slots") => crate::defaults::SLOTS,
        ("batch", "bucket") => crate::defaults::BUCKET,
        ("batch", "prefix-root") => crate::defaults::PREFIX_ROOT,
        ("batch", "recipes-dir") => crate::defaults::RECIPES_DIR,
        ("storage", "key") => "MODELPNT_STORAGE_TOKEN",
        ("endpoint", "key") => "QW_API_KEY",
        ("endpoint", "local-port") => "LOCAL_PORT",
        ("huggingface", "key") => "HF_TOKEN",
        _ => return None,
    })
}

/// One `[section]`: a known entry, or `ledger PATH` with its allowances.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Entry {
    pub name: String,
    pub values: BTreeMap<String, String>,
}

impl Entry {
    pub fn ledger(&self) -> Option<&str> {
        self.name.strip_prefix("ledger ")
    }

    pub fn allowed(&self) -> Vec<&str> {
        self.words("allow")
    }

    /// The words of this ledger's denial, `spend` kept as written.
    pub fn denied(&self) -> Vec<&str> {
        self.words("deny")
    }

    fn words(&self, key: &str) -> Vec<&str> {
        self.values
            .get(key)
            .map(|a| a.split([' ', ',']).filter(|p| !p.is_empty()).collect())
            .unwrap_or_default()
    }
}

/// What an agent may do on a ledger with this entry (or none): every
/// default-on power it does not deny, and content if it allows it. A change
/// that adds to this widens trust and asks the person. (IFACE-026)
pub fn permits(entry: Option<&Entry>) -> Vec<&'static str> {
    let allowed = entry.map(Entry::allowed).unwrap_or_default();
    let denied = Power::denied_by(&entry.map(Entry::denied).unwrap_or_default());
    Power::ALL
        .into_iter()
        .filter(|p| {
            if p.on_by_default() {
                !denied.contains(p)
            } else {
                allowed.contains(&p.word())
            }
        })
        .map(Power::word)
        .collect()
}

/// The per-user config folder for modelpnt, asked of the operating system.
///
/// The file it holds grants agents powers and names the commands that
/// produce keys, so it is never found through an environment variable:
/// APPDATA, HOME, XDG_CONFIG_HOME and MODELPNT_HOME cannot move it. If the
/// OS cannot be asked, nothing in it is honoured. (family convention 8.9,
/// A12)
pub fn dir() -> Result<PathBuf> {
    // Unit tests run in the test's own process: its sandbox, never the
    // person's config.
    if let Some(sandbox) = crate::folders::sandbox() {
        return Ok(sandbox.join("os").join("modelpnt"));
    }
    // Debug builds alone take a test folder, so the tests never touch the
    // person's real config; a release binary compiles this out.
    #[cfg(debug_assertions)]
    if let Some(home) = std::env::var_os("MODELPNT_TEST_OS_HOME") {
        return Ok(PathBuf::from(home).join("modelpnt"));
    }
    let base = os_config_base().map_err(|why| {
        anyhow::anyhow!(
            "cannot ask the operating system for your config folder ({why}), so no allowance or key source is honoured"
        )
    })?;
    if !base.is_absolute() {
        bail!(
            "the operating system named a relative config folder `{}`; no allowance is honoured",
            base.display()
        );
    }
    Ok(base.join("modelpnt"))
}

/// Run an OS tool found at one of its fixed, absolute paths, and return
/// its output. Never a name looked up on PATH.
fn os_tool(candidates: &[&str], args: &[&str]) -> std::result::Result<String, String> {
    let program = candidates
        .iter()
        .find(|p| Path::new(p).is_file())
        .ok_or_else(|| format!("none of {} exists", candidates.join(", ")))?;
    let out = crate::child::system(program)
        .args(args)
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .map_err(|e| format!("{program} did not run: {e}"))?;
    if !out.status.success() {
        return Err(format!("{program} failed"));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

#[cfg(windows)]
fn os_config_base() -> std::result::Result<PathBuf, String> {
    // "Shell Folders" holds the expanded path Windows itself uses.
    let out = os_tool(
        &[r"C:\Windows\System32\reg.exe"],
        &[
            "query",
            r"HKCU\Software\Microsoft\Windows\CurrentVersion\Explorer\Shell Folders",
            "/v",
            "AppData",
        ],
    )?;
    reg_value(&out, "AppData")
        .map(PathBuf::from)
        .ok_or_else(|| "the registry has no AppData folder".into())
}

#[cfg(target_os = "macos")]
fn os_config_base() -> std::result::Result<PathBuf, String> {
    let user = os_tool(&["/usr/bin/id"], &["-un"])?;
    let user = user.trim();
    let out = os_tool(
        &["/usr/bin/dscl"],
        &[".", "-read", &format!("/Users/{user}"), "NFSHomeDirectory"],
    )?;
    let home = out
        .lines()
        .find_map(|l| l.strip_prefix("NFSHomeDirectory:"))
        .map(str::trim)
        .filter(|h| !h.is_empty())
        .ok_or("the directory service has no home folder for you")?;
    Ok(PathBuf::from(home).join("Library/Application Support"))
}

#[cfg(all(unix, not(target_os = "macos")))]
fn os_config_base() -> std::result::Result<PathBuf, String> {
    const ID: &[&str] = &["/usr/bin/id", "/bin/id", "/run/current-system/sw/bin/id"];
    const GETENT: &[&str] = &["/usr/bin/getent", "/bin/getent", "/run/current-system/sw/bin/getent"];
    let uid = os_tool(ID, &["-u"])?.trim().to_string();
    let entry = match os_tool(GETENT, &["passwd", &uid]) {
        Ok(line) => line,
        Err(_) => fs::read_to_string("/etc/passwd").map_err(|e| format!("cannot read /etc/passwd: {e}"))?,
    };
    passwd_home(&entry, &uid)
        .map(|home| PathBuf::from(home).join(".config"))
        .ok_or_else(|| format!("no home folder for user {uid}"))
}

/// A value from `reg query` output: `    NAME    REG_SZ    VALUE`.
#[cfg_attr(not(windows), allow(dead_code))]
fn reg_value(out: &str, name: &str) -> Option<String> {
    out.lines().find_map(|line| {
        let mut parts = line.trim().splitn(2, "REG_SZ");
        let key = parts.next()?.trim();
        let value = parts.next()?.trim();
        (key.eq_ignore_ascii_case(name) && !value.is_empty()).then(|| value.to_string())
    })
}

/// The home folder of `uid` in passwd lines: `name:x:uid:gid:gecos:home:shell`.
#[cfg_attr(not(all(unix, not(target_os = "macos"))), allow(dead_code))]
fn passwd_home(text: &str, uid: &str) -> Option<String> {
    text.lines().find_map(|line| {
        let fields: Vec<&str> = line.split(':').collect();
        (fields.len() >= 7 && fields[2] == uid && !fields[5].is_empty()).then(|| fields[5].to_string())
    })
}

pub fn path() -> Result<PathBuf> {
    Ok(dir()?.join("config.ini"))
}

/// A ledger as the file names it: absolute, forward slashes.
pub fn ledger_key(db: &Path) -> String {
    // A ledger not created yet cannot be canonicalized; its absolute path
    // is what it will canonicalize to once it exists.
    let full = fs::canonicalize(db)
        .or_else(|_| std::path::absolute(db))
        .unwrap_or_else(|_| db.to_path_buf());
    let text = full.to_string_lossy().replace('\\', "/");
    text.strip_prefix("//?/").unwrap_or(&text).to_string()
}

fn same(a: &str, b: &str) -> bool {
    if cfg!(windows) || cfg!(target_os = "macos") {
        a.eq_ignore_ascii_case(b)
    } else {
        a == b
    }
}

pub fn load() -> Result<Vec<Entry>> {
    let path = path()?;
    match fs::read_to_string(&path) {
        Ok(text) => parse(&text).with_context(|| format!("in {}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(e).with_context(|| format!("cannot read {}", path.display())),
    }
}

pub fn parse(text: &str) -> Result<Vec<Entry>> {
    let mut entries: Vec<Entry> = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let n = n + 1;
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        if let Some(name) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            let name = name.trim();
            if entries.iter().any(|e| same(&e.name, name)) {
                bail!("line {n}: [{name}] appears twice");
            }
            if !name.starts_with("ledger ") && !ENTRIES.iter().any(|(e, _)| *e == name) {
                bail!("line {n}: [{name}] is not an entry: {}", entry_names());
            }
            entries.push(Entry {
                name: name.to_string(),
                values: BTreeMap::new(),
            });
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            bail!("line {n}: expected `name = value` or `[entry]`");
        };
        let (key, value) = (key.trim(), value.trim());
        let Some(entry) = entries.last_mut() else {
            bail!("line {n}: `{key}` comes before any [entry]");
        };
        check_value(entry, key, value).map_err(|e| anyhow::anyhow!("line {n}: {e}"))?;
        entry.values.insert(key.to_string(), value.to_string());
    }
    for entry in &entries {
        let sources = KEY_SOURCES.iter().filter(|k| entry.values.contains_key(**k)).count();
        if sources > 1 {
            bail!(
                "[{}] names its key more than one way: keep one of {}",
                entry.name,
                KEY_SOURCES.join(", ")
            );
        }
    }
    Ok(entries)
}

/// Refuse anything that is not a known setting, and anything that looks
/// like a secret: the file names keys, it never holds them. (family
/// convention 5.1)
fn check_value(entry: &Entry, key: &str, value: &str) -> Result<()> {
    if let Some(_ledger) = entry.ledger() {
        if key != "allow" && key != "deny" {
            bail!("a ledger entry holds only `allow` and `deny`");
        }
        let powers: Vec<&str> = value.split([' ', ',']).filter(|p| !p.is_empty()).collect();
        if powers.contains(&"none") && powers.len() > 1 {
            bail!("`none` stands alone: it names no power");
        }
        for power in powers.into_iter().filter(|p| *p != "none") {
            if key == "deny" && !Power::DENY_WORDS.contains(&power) {
                bail!("`deny` takes {}, not `{power}`", Power::DENY_WORDS.join(", "));
            }
            if !Power::ALL.iter().any(|p| p.word() == power) && power != "spend" {
                bail!("`{power}` is not a power: {}", power_words());
            }
        }
        return Ok(());
    }
    let Some((_, settings)) = ENTRIES.iter().find(|(name, _)| *name == entry.name) else {
        bail!("[{}] is not an entry: {}", entry.name, entry_names());
    };
    if !KEY_SOURCES.contains(&key) && !settings.contains(&key) {
        let mut valid: Vec<&str> = KEY_SOURCES.to_vec();
        valid.extend_from_slice(settings);
        bail!("[{}] has no setting `{key}`; valid: {}", entry.name, valid.join(", "));
    }
    match key {
        "key-env" | "key-store" if !is_variable_name(value) => {
            bail!("{key} names a variable such as RUNPOD_API_KEY, not `{value}`")
        }
        "key-store" if !crate::secrets::NAMES.contains(&value) => {
            bail!("key-store is one of {}", crate::secrets::NAMES.join(", "))
        }
        "local-port" if !value.parse::<u16>().is_ok_and(|p| p >= 1024) => {
            bail!("local-port is 1024-65535")
        }
        "bucket" if !crate::storage::bucket_name(value) => {
            bail!("bucket is a Cloud Storage bucket name, without gs://")
        }
        "prefix-root" if !crate::storage::prefix_name(value) => {
            bail!("prefix-root is a path of plain names inside the bucket, such as art")
        }
        "session-max-life-seconds" | "session-idle-seconds" | "session-slots" => {
            let (least, most) = crate::defaults::session_limits(key);
            if !value.parse::<i64>().is_ok_and(|n| (least..=most).contains(&n)) {
                bail!("{key} is {least} to {most}");
            }
        }
        _ => {}
    }
    if looks_secret(value) {
        bail!("`{key}` looks like a secret; name the key with key-env, key-command or key-store instead");
    }
    Ok(())
}

fn is_variable_name(text: &str) -> bool {
    let mut chars = text.chars();
    chars.next().is_some_and(|c| c.is_ascii_uppercase() || c == '_')
        && chars.all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
}

/// A known key prefix, or a run of 24 or more letters and digits mixed
/// together, is taken for a secret. Hyphens split runs: a folder such as
/// `my-keys-backup-2024-laptop` is a name, not a key, and was refused when
/// they did not.
pub fn looks_secret(value: &str) -> bool {
    let prefixed = value
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '-'))
        .any(|word| ["rpa_", "hf_", "sk-", "ghp_"].iter().any(|p| word.starts_with(p)) && word.len() >= 16);
    let random = value
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .any(|word| {
            word.len() >= 24
                && word.chars().any(|c| c.is_ascii_digit())
                && word.chars().any(|c| c.is_ascii_alphabetic())
        });
    prefixed || random
}

fn entry_names() -> String {
    let names: Vec<&str> = ENTRIES.iter().map(|(n, _)| *n).collect();
    format!("{} or `ledger PATH`", names.join(", "))
}

fn power_words() -> String {
    Power::ALL.iter().map(|p| p.word()).collect::<Vec<_>>().join(", ")
}

pub fn write(entries: &[Entry]) -> Result<()> {
    let path = path()?;
    fs::create_dir_all(path.parent().context("no folder")?)?;
    fs::write(&path, render(entries)).with_context(|| format!("cannot write {}", path.display()))
}

pub fn render(entries: &[Entry]) -> String {
    let mut text = String::from(
        "; modelpnt per-user setup: how keys are named (never the keys), defaults,\n\
         ; and the agent powers each ledger allows. The environment and --env-file\n\
         ; override these values. Changed with `modelpnt config set|remove|edit`.\n",
    );
    for e in entries {
        text.push_str(&format!("\n[{}]\n", e.name));
        for (k, v) in &e.values {
            text.push_str(&format!("{k} = {v}\n"));
        }
    }
    text
}

/// Merge settings into an entry, creating it; returns the entry. A key
/// source replaces any other way of naming the key.
pub fn set(entries: &mut Vec<Entry>, name: &str, values: &[(String, String)]) -> Result<Entry> {
    let index = match entries.iter().position(|e| same(&e.name, name)) {
        Some(i) => i,
        None => {
            entries.push(Entry {
                name: name.to_string(),
                values: BTreeMap::new(),
            });
            entries.len() - 1
        }
    };
    let mut entry = entries[index].clone();
    for (key, value) in values {
        check_value(&entry, key, value)?;
        if KEY_SOURCES.contains(&key.as_str()) {
            entry.values.retain(|k, _| !KEY_SOURCES.contains(&k.as_str()));
        }
        if key == "allow" || key == "deny" {
            // `--allow` and `--deny` state the whole list; `none` clears it. (A4)
            let allowed: Vec<&str> = value
                .split([' ', ','])
                .filter(|p| !p.is_empty() && *p != "none")
                .collect();
            if allowed.is_empty() {
                entry.values.remove(key);
            } else {
                entry.values.insert(key.clone(), allowed.join(" "));
            }
        } else {
            entry.values.insert(key.clone(), value.clone());
        }
    }
    entries[index] = entry.clone();
    Ok(entry)
}

pub fn find<'a>(entries: &'a [Entry], name: &str) -> Option<&'a Entry> {
    entries.iter().find(|e| same(&e.name, name))
}

/// The powers this ledger allows.
pub fn allowed(entries: &[Entry], db: &Path) -> Vec<String> {
    find(entries, &format!("ledger {}", ledger_key(db)))
        .map(|e| e.allowed().into_iter().map(str::to_string).collect())
        .unwrap_or_default()
}

/// The words of this ledger's denial, as the person wrote them.
pub fn denied(entries: &[Entry], db: &Path) -> Vec<String> {
    find(entries, &format!("ledger {}", ledger_key(db)))
        .map(|e| e.denied().into_iter().map(str::to_string).collect())
        .unwrap_or_default()
}

/// The values this file contributes to settings, by variable name, below
/// the environment and `--env-file`. Keys are resolved from their named
/// source; a source that fails leaves the key unset with the reason.
/// The key command each key variable comes from, for a key that must be
/// fetched fresh rather than read once, such as a short-lived token.
pub fn key_commands(entries: &[Entry]) -> BTreeMap<String, String> {
    entries
        .iter()
        .filter(|e| e.ledger().is_none())
        .filter_map(|e| {
            Some((
                variable(&e.name, "key")?.to_string(),
                e.values.get("key-command")?.clone(),
            ))
        })
        .collect()
}

/// Keys whose users read them only through `key_commands`, each time they
/// need one, because they expire within the hour.
const FETCHED_FRESH: &[&str] = &["GOOGLE_ACCESS_TOKEN", "COLAB_ACCESS_TOKEN"];

pub fn settings_values(entries: &[Entry]) -> (BTreeMap<String, String>, Vec<String>) {
    let mut values = BTreeMap::new();
    let mut problems = Vec::new();
    for entry in entries.iter().filter(|e| e.ledger().is_none()) {
        for (key, value) in &entry.values {
            if let Some(variable) = variable(&entry.name, key) {
                values.insert(variable.to_string(), value.clone());
            }
        }
        let Some(variable) = variable(&entry.name, "key") else {
            continue;
        };
        // A short-lived token is fetched fresh, through its key command, by
        // the code that uses it, never from this value. Running the command
        // here only made every start wait for it: `gcloud` takes 10 to 25
        // seconds on Windows, long enough for an MCP client to give up on
        // the server before it reads its first message.
        if FETCHED_FRESH.contains(&variable) && entry.values.contains_key("key-command") {
            continue;
        }
        match resolve_key(entry) {
            Ok(Some(key)) => {
                values.insert(variable.to_string(), key);
            }
            Ok(None) => {}
            Err(e) => problems.push(format!("[{}] {e:#}", entry.name)),
        }
    }
    (values, problems)
}

/// The key an entry names, if it names one.
pub fn resolve_key(entry: &Entry) -> Result<Option<String>> {
    if let Some(var) = entry.values.get("key-env") {
        return Ok(std::env::var(var).ok().filter(|v| !v.is_empty()));
    }
    if let Some(name) = entry.values.get("key-store") {
        if !crate::secrets::enabled() {
            return Ok(None);
        }
        return crate::secrets::get(name);
    }
    if let Some(command) = entry.values.get("key-command") {
        return run_key_command(command).map(Some);
    }
    Ok(None)
}

/// The shell a key command runs in, by its literal path as `reg.exe` is,
/// never one found first on PATH or through a variable such as
/// SystemRoot, which whoever starts modelpnt can set. (A12)
pub const KEY_COMMAND_SHELL: (&str, &str) = if cfg!(windows) {
    (r"C:\Windows\System32\cmd.exe", "/C")
} else {
    ("/bin/sh", "-c")
};

/// Run a key command through the shell and take its first line. Neither
/// its output nor its error text is ever shown: only the exit code.
pub fn run_key_command(command: &str) -> Result<String> {
    let output = crate::child::persons(KEY_COMMAND_SHELL.0)
        .args([KEY_COMMAND_SHELL.1, command])
        .output()
        .context("cannot run key-command")?;
    if !output.status.success() {
        bail!(
            "key-command exited with code {}",
            output.status.code().map_or("none".into(), |c| c.to_string())
        );
    }
    let text =
        String::from_utf8(output.stdout).map_err(|_| anyhow::anyhow!("key-command printed something not UTF-8"))?;
    let key = text.lines().next().unwrap_or_default().trim().to_string();
    if key.is_empty() {
        bail!("key-command printed nothing");
    }
    Ok(key)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hyphenated_path_is_not_taken_for_a_secret() {
        for path in [
            "/home/me/my-keys-backup-2024-laptop/id_ed25519",
            "C:/Users/me/modelpnt-cli-12345-config-applies/keys/id_config",
        ] {
            assert!(!looks_secret(path), "{path}");
            let runpod = Entry {
                name: "runpod".into(),
                values: BTreeMap::new(),
            };
            assert!(check_value(&runpod, "ssh-key", path).is_ok(), "{path}");
        }
        // Keys are still refused, hyphenated prefixes included.
        for key in [
            "rpa_ABCDEFGHIJKLMNOP1234",
            "sk-abcdefghijklmnop1234",
            "a1b2c3d4e5f6g7h8i9j0k1l2m3",
        ] {
            assert!(looks_secret(key), "{key}");
        }
    }

    #[test]
    fn the_os_answers_are_read_exactly() {
        let reg = "\r\nHKEY_CURRENT_USER\\Software\\Shell Folders\r\n    AppData    REG_SZ    C:\\Users\\a b\\AppData\\Roaming\r\n";
        assert_eq!(
            reg_value(reg, "AppData").as_deref(),
            Some("C:\\Users\\a b\\AppData\\Roaming")
        );
        assert_eq!(reg_value(reg, "Local AppData"), None);
        let passwd = "root:x:0:0:root:/root:/bin/sh\nann:x:1000:1000:Ann:/home/ann:/bin/bash\n";
        assert_eq!(passwd_home(passwd, "1000").as_deref(), Some("/home/ann"));
        assert_eq!(passwd_home(passwd, "100"), None);
    }

    #[test]
    fn the_file_names_keys_and_never_holds_them() {
        let entries = parse(
            "[runpod]\nkey-store = RUNPOD_API_KEY\ndata-center = EUR-NO-1\n\n[ledger C:/x/m.sqlite3]\nallow = lifecycle bench\n",
        )
        .unwrap();
        assert_eq!(entries[1].allowed(), vec!["lifecycle", "bench"]);
        assert!(parse("[runpod]\napi-key = rpa_ABCDEFGHIJKLMNOPQRSTUV0123\n").is_err());
        assert!(parse("[runpod]\ndata-center = rpa_ABCDEFGHIJKLMNOPQRSTUV0123\n").is_err());
        assert!(parse("[runpod]\nkey-command = echo k8Hq2Lw9Zp3Xc7Vb1Nm4Ty6Ru0Se5\n").is_err());
        assert!(parse("[runpod]\nkey-command = op read op://vault/runpod/key\n").is_ok());
        assert!(parse("[runpod]\nkey-env = RUNPOD_API_KEY\nkey-store = RUNPOD_API_KEY\n").is_err());
        assert!(parse("[ledger x]\nallow = everything\n").is_err());
        assert!(parse("[mystery]\n").is_err());
        assert!(parse("[endpoint]\nlocal-port = 80\n").is_err());
    }

    #[test]
    fn setting_states_the_whole_allowance_and_replaces_the_key_source() {
        let mut entries = Vec::new();
        set(&mut entries, "ledger /x", &[("allow".into(), "bench".into())]).unwrap();
        set(&mut entries, "ledger /x", &[("allow".into(), "content,bench".into())]).unwrap();
        assert_eq!(entries[0].allowed(), vec!["content", "bench"]);
        set(&mut entries, "ledger /x", &[("allow".into(), "content".into())]).unwrap();
        assert_eq!(
            entries[0].allowed(),
            vec!["content"],
            "the list given is the whole list"
        );
        set(&mut entries, "ledger /x", &[("allow".into(), "none".into())]).unwrap();
        assert!(entries[0].allowed().is_empty());
        assert!(set(&mut entries, "ledger /x", &[("allow".into(), "none bench".into())]).is_err());
        set(&mut entries, "runpod", &[("key-env".into(), "MY_RUNPOD".into())]).unwrap();
        let e = set(&mut entries, "runpod", &[("key-store".into(), "RUNPOD_API_KEY".into())]).unwrap();
        assert_eq!(e.values.get("key-env"), None);
        assert_eq!(parse(&render(&entries)).unwrap(), entries);
    }

    #[test]
    fn settings_come_from_named_sources() {
        let entries = parse("[runpod]\ndata-center = EUR-NO-1\nkey-command = echo from-command\n").unwrap();
        let (values, problems) = settings_values(&entries);
        assert_eq!(values["RUNPOD_DATACENTER"], "EUR-NO-1");
        assert_eq!(values["RUNPOD_API_KEY"], "from-command");
        assert!(problems.is_empty());
        let failing = parse("[endpoint]\nkey-command = exit 3\n").unwrap();
        let (values, problems) = settings_values(&failing);
        assert!(!values.contains_key("QW_API_KEY"));
        assert!(problems[0].contains("code 3"), "{problems:?}");
    }

    /// The key command's shell is pinned, on both platforms: no variable
    /// or PATH entry chooses it. (A12, review)
    #[test]
    fn colab_and_compute_have_independent_token_commands() {
        let entries =
            parse("[google]\nkey-command = echo compute-test\n[colab]\nkey-command = echo colab-test\n").unwrap();
        let commands = key_commands(&entries);
        assert_eq!(commands["GOOGLE_ACCESS_TOKEN"], "echo compute-test");
        assert_eq!(commands["COLAB_ACCESS_TOKEN"], "echo colab-test");
        assert_ne!(commands["GOOGLE_ACCESS_TOKEN"], commands["COLAB_ACCESS_TOKEN"]);
    }

    /// Loading settings never runs a token command that its users run
    /// themselves: a command that would fail is not even tried.
    #[test]
    fn short_lived_tokens_are_not_fetched_when_settings_load() {
        let entries = parse("[google]\nkey-command = exit 7\n[colab]\nkey-command = exit 7\n").unwrap();
        let (values, problems) = settings_values(&entries);
        assert!(!values.contains_key("GOOGLE_ACCESS_TOKEN"));
        assert!(!values.contains_key("COLAB_ACCESS_TOKEN"));
        assert!(problems.is_empty(), "{problems:?}");
        assert_eq!(key_commands(&entries)["GOOGLE_ACCESS_TOKEN"], "exit 7");
    }

    #[test]
    fn the_key_command_shell_is_pinned() {
        assert_eq!(
            KEY_COMMAND_SHELL.0,
            if cfg!(windows) {
                r"C:\Windows\System32\cmd.exe"
            } else {
                "/bin/sh"
            }
        );
        let source = include_str!("machine.rs").replace("\r\n", "\n");
        let body = &source[source.find("pub fn run_key_command").unwrap()..];
        let body = &body[..body.find("\n}\n").unwrap()];
        for word in ["SystemRoot", "var_os", "env::var", "\"cmd\"", "\"sh\""] {
            assert!(!body.contains(word), "the shell is chosen by `{word}`");
        }
    }
}

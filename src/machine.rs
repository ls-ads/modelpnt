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
    process::Command,
};

use anyhow::{Context, Result, bail};

use crate::table::Power;

/// The entries modelpnt knows, and the settings each may hold.
pub const ENTRIES: &[(&str, &[&str])] = &[
    ("runpod", &["data-center", "volume-id", "ssh-key", "stop-at"]),
    ("endpoint", &["local-port"]),
    ("huggingface", &[]),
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
        self.values
            .get("allow")
            .map(|a| a.split([' ', ',']).filter(|p| !p.is_empty()).collect())
            .unwrap_or_default()
    }
}

/// The OS's per-user config folder for modelpnt, ignoring `MODELPNT_HOME`.
pub fn dir() -> Option<PathBuf> {
    let base = if cfg!(windows) {
        std::env::var_os("APPDATA").map(PathBuf::from)
    } else if cfg!(target_os = "macos") {
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Library/Application Support"))
    } else {
        std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
    };
    base.map(|b| b.join("modelpnt"))
}

pub fn path() -> Result<PathBuf> {
    dir()
        .map(|d| d.join("config.ini"))
        .context("cannot find the per-user config folder")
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
        if key != "allow" {
            bail!("a ledger entry holds only `allow`");
        }
        for power in value.split([' ', ',']).filter(|p| !p.is_empty()) {
            if !Power::ALL.iter().any(|p| p.word() == power) {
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

/// A word of 24 or more token characters mixing letters and digits, or a
/// known key prefix, is taken for a secret.
pub fn looks_secret(value: &str) -> bool {
    value
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '-'))
        .any(|word| {
            let prefixed = ["rpa_", "hf_", "sk-", "ghp_"].iter().any(|p| word.starts_with(p)) && word.len() >= 16;
            let random = word.len() >= 24
                && word.chars().any(|c| c.is_ascii_digit())
                && word.chars().any(|c| c.is_ascii_alphabetic());
            prefixed || random
        })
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
        if key == "allow" {
            // Allowances merge: setting more never takes one away.
            let mut allowed: Vec<String> = entry.allowed().into_iter().map(str::to_string).collect();
            for power in value.split([' ', ',']).filter(|p| !p.is_empty()) {
                if !allowed.iter().any(|a| a == power) {
                    allowed.push(power.to_string());
                }
            }
            entry.values.insert(key.clone(), allowed.join(" "));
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

/// The values this file contributes to settings, by variable name, below
/// the environment and `--env-file`. Keys are resolved from their named
/// source; a source that fails leaves the key unset with the reason.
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

/// Run a key command through the shell and take its first line. Neither
/// its output nor its error text is ever shown: only the exit code.
fn run_key_command(command: &str) -> Result<String> {
    let output = if cfg!(windows) {
        Command::new("cmd").args(["/C", command]).output()
    } else {
        Command::new("sh").args(["-c", command]).output()
    }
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
    fn setting_merges_allowances_and_replaces_the_key_source() {
        let mut entries = Vec::new();
        set(&mut entries, "ledger /x", &[("allow".into(), "bench".into())]).unwrap();
        set(&mut entries, "ledger /x", &[("allow".into(), "content,bench".into())]).unwrap();
        assert_eq!(entries[0].allowed(), vec!["bench", "content"]);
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
}

//! `modelpnt config`: per-user machine setup, for a person at a terminal.
//! Never on MCP. (IFACE-004, family convention 4, 8.7, 9)
//!
//! Allowing an agent power on a ledger is trust, so it is only ever done
//! with the ledger's full path typed on a terminal, through `set` or `edit`.

use std::{
    fs,
    io::{self, BufRead, IsTerminal, Write},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail};
use clap::Subcommand;
use serde_json::{Value, json};

use modelpnt::machine::{self, Entry};

#[derive(Subcommand)]
pub enum ConfigCommand {
    /// The folder the per-user config file is in.
    Path,
    /// Every entry.
    List,
    /// One entry: runpod, google, colab, batch, endpoint, huggingface or ledger (this ledger's allowances).
    Show {
        /// runpod, google, colab, batch, endpoint, huggingface or ledger.
        name: String,
    },
    /// Merge settings into an entry. With no flags on a terminal it asks for each.
    Set {
        /// runpod, google, colab, batch, endpoint, huggingface or ledger.
        name: String,
        #[command(flatten)]
        flags: Box<SetFlags>,
    },
    /// Remove an entry. Asks on a terminal, or takes --yes.
    Remove {
        /// runpod, google, colab, batch, endpoint, huggingface or ledger.
        name: String,
        /// Remove it without asking.
        #[arg(long)]
        yes: bool,
    },
    /// Check every entry (or one): keys readable, files present. Exit 1 on errors.
    Check {
        /// One entry instead of all.
        name: Option<String>,
    },
    /// Edit the file in $VISUAL or $EDITOR; it is checked before it is saved.
    Edit,
}

#[derive(clap::Args, Default)]
pub struct SetFlags {
    /// The key is in this environment variable.
    #[arg(long)]
    key_env: Option<String>,
    /// The key is the first line this command prints (a password manager, say).
    #[arg(long)]
    key_command: Option<String>,
    /// The key is in the OS credential store under this name (`modelpnt secret set`).
    #[arg(long)]
    key_store: Option<String>,
    /// runpod: the data center for deploy and volume add; google: the zone.
    #[arg(long)]
    data_center: Option<String>,
    /// google: the project ID; colab: the project whose Colab API quota is used when a call names none.
    #[arg(long)]
    project: Option<String>,
    /// colab: the lifetime a session gets when a call gives no max_life_s, in seconds.
    #[arg(long)]
    session_max_life_seconds: Option<i64>,
    /// colab: the idle window a session gets when a call gives no idle_s, in seconds.
    #[arg(long)]
    session_idle_seconds: Option<i64>,
    /// colab: how many runs share a session's card when a call gives no slots.
    #[arg(long)]
    session_slots: Option<i64>,
    /// batch: the Cloud Storage bucket runs and pipelines use when a call names none, without gs://.
    #[arg(long)]
    bucket: Option<String>,
    /// batch: the folder of the bucket a run's files go under when a call gives no prefix.
    #[arg(long)]
    prefix_root: Option<String>,
    /// batch: the folder that holds the batch recipes, so a call can name a recipe or pipeline instead of a path.
    #[arg(long)]
    recipes_dir: Option<String>,
    /// google: the VM's machine type, such as g2-standard-8.
    #[arg(long)]
    machine_type: Option<String>,
    /// google: the GPU, such as nvidia-l4.
    #[arg(long)]
    accelerator: Option<String>,
    /// google: limit each start to 30 through 604800 seconds.
    #[arg(long, value_parser = clap::value_parser!(u64).range(30..=604800))]
    max_run_seconds: Option<u64>,
    /// google: action at the duration limit (default STOP). DELETE removes the VM and boot disk.
    #[arg(long, value_parser = ["STOP", "DELETE"])]
    termination_action: Option<String>,
    /// runpod: the model cache volume; google: its persistent disk, ZONE/NAME.
    #[arg(long)]
    volume_id: Option<String>,
    /// runpod: the SSH private key whose public half the provider holds.
    #[arg(long)]
    ssh_key: Option<String>,
    /// runpod: a UTC shutdown deadline applied on create, start and restart.
    #[arg(long)]
    stop_at: Option<String>,
    /// endpoint: the local end of the SSH tunnel.
    #[arg(long)]
    local_port: Option<u16>,
    /// ledger: content to let agents read it (lifecycle, deploy and bench are on already), or none.
    #[arg(long, value_delimiter = ',', value_parser = ["lifecycle", "deploy", "bench", "content", "none"])]
    allow: Vec<String>,
    /// ledger: every default-on power agents may not use here (lifecycle, deploy, bench, or spend for all
    /// three), or none.
    #[arg(long, value_delimiter = ',', value_parser = ["lifecycle", "deploy", "bench", "spend", "none"])]
    deny: Vec<String>,
}

impl SetFlags {
    fn pairs(&self) -> Vec<(String, String)> {
        let mut pairs = Vec::new();
        let mut add = |k: &str, v: &Option<String>| {
            if let Some(v) = v {
                pairs.push((k.to_string(), v.clone()));
            }
        };
        add("key-env", &self.key_env);
        add("key-command", &self.key_command);
        add("key-store", &self.key_store);
        add("data-center", &self.data_center);
        add("project", &self.project);
        add(
            "session-max-life-seconds",
            &self.session_max_life_seconds.map(|n| n.to_string()),
        );
        add(
            "session-idle-seconds",
            &self.session_idle_seconds.map(|n| n.to_string()),
        );
        add("session-slots", &self.session_slots.map(|n| n.to_string()));
        add("bucket", &self.bucket);
        add("prefix-root", &self.prefix_root);
        add("recipes-dir", &self.recipes_dir);
        add("machine-type", &self.machine_type);
        add("accelerator", &self.accelerator);
        add("max-run-seconds", &self.max_run_seconds.map(|n| n.to_string()));
        add("termination-action", &self.termination_action);
        add("volume-id", &self.volume_id);
        add("ssh-key", &self.ssh_key);
        add("stop-at", &self.stop_at);
        add("local-port", &self.local_port.map(|p| p.to_string()));
        if !self.allow.is_empty() {
            pairs.push(("allow".into(), self.allow.join(" ")));
        }
        if !self.deny.is_empty() {
            pairs.push(("deny".into(), self.deny.join(" ")));
        }
        pairs
    }
}

/// `ledger` means the ledger this command would use.
fn entry_name(name: &str, db: &Path) -> Result<String> {
    match name {
        "ledger" => Ok(format!("ledger {}", machine::ledger_key(db))),
        n if machine::ENTRIES.iter().any(|(e, _)| *e == n) => Ok(n.to_string()),
        n => bail!("`{n}` is not an entry: runpod, google, colab, batch, endpoint, huggingface or ledger"),
    }
}

fn as_json(entry: &Entry) -> Value {
    let mut value = json!({"name": entry.name});
    for (k, v) in &entry.values {
        value[k.replace('-', "_")] = json!(v);
    }
    value
}

pub fn run(command: ConfigCommand, db: &Path, print: impl Fn(&Value)) -> Result<u8> {
    match command {
        ConfigCommand::Path => {
            let dir = machine::dir()?;
            print(&json!({"path": dir.display().to_string()}));
        }
        ConfigCommand::List => {
            let entries = machine::load()?;
            print(&json!({"items": entries.iter().map(as_json).collect::<Vec<_>>()}));
        }
        ConfigCommand::Show { name } => {
            let name = entry_name(&name, db)?;
            let entries = machine::load()?;
            let found = machine::find(&entries, &name).cloned().unwrap_or(Entry {
                name,
                values: Default::default(),
            });
            print(&as_json(&found));
        }
        ConfigCommand::Set { name, flags } => {
            let name = entry_name(&name, db)?;
            let mut pairs = flags.pairs();
            if pairs.is_empty() {
                pairs = ask_for_settings(&name)?;
            }
            let powers_key = |k: &str| k == "allow" || k == "deny";
            if name.starts_with("ledger ") && pairs.iter().any(|(k, _)| !powers_key(k)) {
                bail!("a ledger entry takes only --allow and --deny");
            }
            if !name.starts_with("ledger ") && pairs.iter().any(|(k, _)| powers_key(k)) {
                bail!("--allow and --deny go on the ledger entry: `modelpnt config set ledger --deny ...`");
            }
            // A key command is run by modelpnt later, the MCP server's start
            // included, outside any sandbox the setter had: setting or
            // changing one is the person's act at a terminal. Reading or
            // removing one is not. (A16, datapnt-convention ruling)
            if pairs.iter().any(|(k, _)| k == "key-command") && !io::stdin().is_terminal() {
                bail!(
                    "setting a key command needs the person at a terminal: modelpnt runs it later, so a script may not \
                     choose it; run this at a terminal"
                );
            }
            let mut entries = machine::load()?;
            // Only a widening grants trust and asks for the typed path: an
            // allowance added, or a denial lifted. Narrowing needs no one.
            // (IFACE-026)
            if name.starts_with("ledger ") {
                let before = machine::permits(machine::find(&entries, &name));
                let mut after = entries.clone();
                machine::set(&mut after, &name, &pairs)?;
                let added: Vec<&str> = machine::permits(machine::find(&after, &name))
                    .into_iter()
                    .filter(|p| !before.contains(p))
                    .collect();
                if !added.is_empty() {
                    confirm_allowance(db, &added)?;
                }
            }
            let entry = machine::set(&mut entries, &name, &pairs)?;
            machine::write(&entries)?;
            print(&as_json(&entry));
        }
        ConfigCommand::Remove { name, yes } => {
            let name = entry_name(&name, db)?;
            if !yes {
                ask_yes(&format!("Remove [{name}] from the per-user config?"))?;
            }
            let mut entries = machine::load()?;
            let before = entries.len();
            entries.retain(|e| !e.name.eq_ignore_ascii_case(&name));
            machine::write(&entries)?;
            print(&json!({"removed": entries.len() != before, "name": name}));
        }
        ConfigCommand::Check { name } => {
            let only = name.map(|n| entry_name(&n, db)).transpose()?;
            let errors = problems(only.as_deref())?;
            let failed = !errors.is_empty();
            print(&json!({"errors": errors.len(), "problems": errors,
                          "note": if failed { Value::Null } else { json!("every entry checks out") }}));
            return Ok(u8::from(failed));
        }
        ConfigCommand::Edit => edit(&print)?,
    }
    Ok(0)
}

/// Every entry's problems (or one entry's), each named by its section.
pub fn problems(only: Option<&str>) -> Result<Vec<String>> {
    let entries = machine::load()?;
    Ok(entries
        .iter()
        .filter(|e| only.is_none_or(|o| e.name.eq_ignore_ascii_case(o)))
        .flat_map(|entry| check(entry).into_iter().map(|e| format!("[{}] {e}", entry.name)))
        .collect())
}

/// What could stop an entry from working. Never shows a key.
fn check(entry: &Entry) -> Vec<String> {
    let mut problems = Vec::new();
    if let Some(ledger) = entry.ledger() {
        if !Path::new(ledger).exists() {
            problems.push(format!("the ledger {ledger} is not there; `modelpnt config remove` it"));
        }
        return problems;
    }
    match machine::resolve_key(entry) {
        Ok(Some(_)) => {}
        Ok(None) if KEYED.iter().any(|k| entry.values.contains_key(*k)) => {
            problems.push("its key is not set where it is named".into())
        }
        Ok(None) => {}
        Err(e) => problems.push(format!("{e:#}")),
    }
    if let Some(path) = entry.values.get("ssh-key") {
        let path = expand_home(path);
        if !path.exists() {
            problems.push(format!("ssh-key {} is not there", path.display()));
        }
    }
    problems
}

const KEYED: &[&str] = &["key-env", "key-command", "key-store"];

fn expand_home(path: &str) -> PathBuf {
    match path.strip_prefix("~/").or_else(|| path.strip_prefix("~\\")) {
        Some(rest) => std::env::var_os("USERPROFILE")
            .or_else(|| std::env::var_os("HOME"))
            .map(|h| PathBuf::from(h).join(rest))
            .unwrap_or_else(|| PathBuf::from(path)),
        None => PathBuf::from(path),
    }
}

/// The typed confirmation that grants trust: the ledger's full path, on a
/// terminal. Never `--yes`, never MCP. (family convention 8.7)
fn confirm_allowance(db: &Path, powers: &[&str]) -> Result<()> {
    let effects: Vec<&str> = powers
        .iter()
        .map(|p| match *p {
            "lifecycle" => "start, stop, restart and switch deployments",
            "deploy" => "create and terminate Pods, which spends money",
            "bench" => "run benchmarks and experiments",
            _ => "read engine logs, which can echo prompts",
        })
        .collect();
    eprintln!(
        "Agents on the ledger {} will be able to {}.",
        db.display(),
        effects.join("; ")
    );
    typed(&machine::ledger_key(db), "allow it")
}

/// The typed confirmation for trust. The ledger's name is its full path, as
/// its section names it: every default ledger's file is `modelpnt`, so the
/// file name alone would not say which ledger is being trusted. (8.7, A4)
fn typed(name: &str, what: &str) -> Result<()> {
    if !io::stdin().is_terminal() {
        bail!("allowing agent powers needs a person at a terminal to type the ledger's name");
    }
    eprint!("Type the ledger's full path ({name}) to {what}: ");
    io::stderr().flush().ok();
    let mut answer = String::new();
    io::stdin().lock().read_line(&mut answer)?;
    if !same_ledger(answer.trim(), name) {
        bail!("left as it was");
    }
    Ok(())
}

/// A typed ledger path matches its section's key: case and slash direction
/// aside, as Windows paths are.
fn same_ledger(typed: &str, key: &str) -> bool {
    let typed = typed.replace('\\', "/");
    if cfg!(windows) {
        typed.eq_ignore_ascii_case(key)
    } else {
        typed == key
    }
}

fn ask_yes(question: &str) -> Result<()> {
    if !io::stdin().is_terminal() {
        bail!("say --yes, or run it in a terminal to be asked");
    }
    eprint!("{question} [y/N] ");
    io::stderr().flush().ok();
    let mut answer = String::new();
    io::stdin().lock().read_line(&mut answer)?;
    if !answer.trim().eq_ignore_ascii_case("y") {
        bail!("left as it was");
    }
    Ok(())
}

/// With no flags on a terminal, ask for each setting; a blank answer skips it.
fn ask_for_settings(name: &str) -> Result<Vec<(String, String)>> {
    if !io::stdin().is_terminal() {
        bail!("say what to set: `modelpnt config set {name} --help` lists the flags");
    }
    let settings: Vec<&str> = if name.starts_with("ledger ") {
        vec!["allow"]
    } else {
        let own = machine::ENTRIES
            .iter()
            .find(|(e, _)| *e == name)
            .map(|(_, s)| s.to_vec())
            .unwrap_or_default();
        KEYED.iter().copied().chain(own).collect()
    };
    let mut pairs = Vec::new();
    for setting in settings {
        if setting.starts_with("key-") && pairs.iter().any(|(k, _): &(String, String)| k.starts_with("key-")) {
            continue;
        }
        eprint!("{setting} (blank to skip): ");
        io::stderr().flush().ok();
        let mut answer = String::new();
        io::stdin().lock().read_line(&mut answer)?;
        let answer = answer.trim();
        if !answer.is_empty() {
            pairs.push((setting.to_string(), answer.to_string()));
        }
    }
    if pairs.is_empty() {
        bail!("nothing to set");
    }
    Ok(pairs)
}

/// Edit a private copy, check it, and save it only if the file did not
/// change meanwhile. A wider allowance asks for the typed confirmation.
fn edit(print: &impl Fn(&Value)) -> Result<()> {
    if !io::stdin().is_terminal() {
        bail!("config edit needs a terminal");
    }
    let path = machine::path()?;
    let before = fs::read_to_string(&path).unwrap_or_default();
    let old = machine::parse(&before).unwrap_or_default();
    let copy = std::env::temp_dir().join(format!("modelpnt-config-{}.ini", std::process::id()));
    fs::write(
        &copy,
        if before.is_empty() {
            machine::render(&[])
        } else {
            before.clone()
        },
    )?;
    let editor = std::env::var("VISUAL")
        .or_else(|_| std::env::var("EDITOR"))
        .unwrap_or_else(|_| if cfg!(windows) { "notepad".into() } else { "vi".into() });
    let mut words = editor.split_whitespace();
    // The person's own editor, with their environment.
    let status = modelpnt::child::persons(words.next().context("$EDITOR is empty")?)
        .args(words)
        .arg(&copy)
        .status()
        .with_context(|| format!("cannot start {editor}"))?;
    let edited = fs::read_to_string(&copy);
    fs::remove_file(&copy).ok();
    if !status.success() {
        bail!(
            "{editor} exited with code {}; nothing saved",
            status.code().unwrap_or(1)
        );
    }
    let edited = edited?;
    let entries = machine::parse(&edited).context("nothing saved")?;
    if fs::read_to_string(&path).unwrap_or_default() != before {
        bail!("the config changed while you edited it; nothing saved, edit again");
    }
    // A widening: an allowance added or a denial lifted. (IFACE-026)
    let widened: Vec<(String, String)> = entries
        .iter()
        .filter_map(|e| e.ledger().map(|l| (l, machine::permits(Some(e)))))
        .flat_map(|(ledger, permits)| {
            let was = machine::permits(
                old.iter()
                    .find(|o| o.ledger().is_some_and(|ol| ol.eq_ignore_ascii_case(ledger))),
            );
            permits
                .into_iter()
                .filter(move |p| !was.contains(p))
                .map(move |p| (ledger.to_string(), p.to_string()))
        })
        .collect();
    // One confirmation per ledger being widened, naming that ledger, not
    // the one this command happens to use.
    let mut ledgers: Vec<&str> = widened.iter().map(|(ledger, _)| ledger.as_str()).collect();
    ledgers.dedup();
    for ledger in ledgers {
        let powers: Vec<&str> = widened
            .iter()
            .filter(|(l, _)| l == ledger)
            .map(|(_, p)| p.as_str())
            .collect();
        eprintln!("This edit allows agents {} on the ledger {ledger}.", powers.join(", "));
        typed(ledger, "save it")?;
    }
    machine::write(&entries)?;
    print(&json!({"saved": path.display().to_string(), "entries": entries.len()}));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_typed_ledger_path_must_name_that_ledger() {
        modelpnt::folders::sandbox_this_process();
        let key = "C:/Users/ann/AppData/Local/modelpnt/modelpnt.sqlite3";
        assert!(same_ledger(key, key));
        assert!(
            !same_ledger("modelpnt", key),
            "the file name alone does not say which ledger"
        );
        assert!(!same_ledger("C:/other/modelpnt.sqlite3", key));
        if cfg!(windows) {
            assert!(same_ledger(
                r"c:\Users\ann\AppData\Local\modelpnt\modelpnt.sqlite3",
                key
            ));
        }
    }
}

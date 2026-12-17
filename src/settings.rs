//! Settings: the process environment, over an optional dotenv file, over
//! the per-user `config` (IFACE-004), over the OS credential store for the
//! secrets kept there (SAFE-004).
//!
//! The variable names are the ones the Runpod Qwen4 Python CLI used, so an
//! existing `.env` works as it is: point `--env-file` at it. (MIG-002)
//!
//! Values are secrets more often than not. Nothing here prints one, and
//! `Debug` shows names only. (SAFE-001)

use std::{collections::BTreeMap, fmt, fs, path::Path};

use anyhow::{Context, Result, bail};

/// A missing or malformed key. The CLI shows the person which variable;
/// an agent is told only that a key needs the person, since even a key's
/// name is machine setup it does not get. (A14, IFACE-012)
#[derive(Debug)]
pub struct KeyProblem(pub String);

impl fmt::Display for KeyProblem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for KeyProblem {}

/// What an agent is told instead of a [`KeyProblem`].
pub const KEY_PROBLEM_FOR_AGENT: &str =
    "a key this needs is missing or not valid: the person running modelpnt can see which with `modelpnt config check`";

#[derive(Clone, Default)]
pub struct Settings {
    values: BTreeMap<String, String>,
    /// Where each secret came from, for `modelpnt secrets`.
    origins: BTreeMap<String, &'static str>,
    /// Why a key the config names could not be read, by entry.
    problems: Vec<String>,
    /// The config's key command per key variable. Never printed.
    key_commands: BTreeMap<String, String>,
}

impl fmt::Debug for Settings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Settings")
            .field("names", &self.values.keys().collect::<Vec<_>>())
            .finish()
    }
}

/// Names whose values are never handed to child processes other than the
/// one that needs them. (SAFE-003)
pub const PROVIDER_SECRETS: &[&str] = &[
    "RUNPOD_API_KEY",
    "GOOGLE_ACCESS_TOKEN",
    "COLAB_ACCESS_TOKEN",
    "HF_TOKEN",
];

impl Settings {
    /// What kept a setting the config names from being read, by entry.
    pub fn problems(&self) -> &[String] {
        &self.problems
    }

    /// The dotenv file, if any, with the process environment on top: a
    /// variable set in the shell wins, as it did in the Python CLI.
    /// A secret not set either way is read from the credential store.
    pub fn load(env_file: Option<&Path>) -> Result<Settings> {
        let store = |name: &str| {
            // A store that is missing or locked only means the secret is
            // unset here; `modelpnt secrets` reports why.
            crate::secrets::enabled()
                .then(|| crate::secrets::get(name).ok().flatten())
                .flatten()
        };
        // Without the OS's answer the config file is not read at all; the
        // environment and --env-file still work. (A12)
        let (entries, unreadable) = match crate::machine::path() {
            Ok(_) => (
                crate::machine::load()
                    .context("the per-user config is not usable: fix it with `modelpnt config edit`")?,
                None,
            ),
            Err(why) => (Vec::new(), Some(format!("{why:#}"))),
        };
        let (base, mut problems) = crate::machine::settings_values(&entries);
        problems.extend(unreadable);
        let mut settings = Settings::load_with(env_file, base, std::env::vars().collect(), store)?;
        settings.problems = problems;
        settings.key_commands = crate::machine::key_commands(&entries);
        Ok(settings)
    }

    /// The config's key command for a key variable, if it names one.
    pub fn key_command(&self, name: &str) -> Option<&str> {
        self.key_commands.get(name).map(String::as_str)
    }

    fn load_with(
        env_file: Option<&Path>,
        config: BTreeMap<String, String>,
        environment: BTreeMap<String, String>,
        store: impl Fn(&str) -> Option<String>,
    ) -> Result<Settings> {
        let mut settings = Settings {
            values: config,
            ..Settings::default()
        };
        settings.mark("config");
        // Each layer overrides the one below, but an empty value counts as
        // unset, so a blank line in a dotenv file does not hide the config.
        if let Some(path) = env_file {
            let text = fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))?;
            let file = parse_dotenv(&text).with_context(|| format!("in {}", path.display()))?;
            settings.layer(file, "env file");
        }
        settings.layer(environment, "environment");
        for name in crate::secrets::NAMES {
            if settings.get(name).is_none()
                && let Some(value) = store(name)
            {
                settings.values.insert(name.to_string(), value);
                settings.origins.insert(name.to_string(), "credential store");
            }
        }
        Ok(settings)
    }

    /// Only the dotenv file, for importing its secrets.
    pub fn load_file(path: &Path) -> Result<Settings> {
        Settings::load_with(Some(path), BTreeMap::new(), BTreeMap::new(), |_| None)
    }

    fn layer(&mut self, values: BTreeMap<String, String>, origin: &'static str) {
        for (name, value) in values {
            if value.is_empty() {
                continue;
            }
            if crate::secrets::NAMES.contains(&name.as_str()) {
                self.origins.insert(name.clone(), origin);
            }
            self.values.insert(name, value);
        }
    }

    fn mark(&mut self, origin: &'static str) {
        for name in crate::secrets::NAMES {
            if self.get(name).is_some() {
                self.origins.insert(name.to_string(), origin);
            }
        }
    }

    /// Where a secret came from: environment, env file, config or credential
    /// store.
    pub fn origin(&self, name: &str) -> Option<&'static str> {
        self.origins.get(name).copied()
    }

    pub fn from_pairs(pairs: &[(&str, &str)]) -> Settings {
        Settings {
            values: pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
            ..Settings::default()
        }
    }

    /// Every value that is a key, token or secret, to strip from text
    /// that came from elsewhere, such as a Pod's output. (SAFE-001)
    pub fn secret_values(&self) -> Vec<&str> {
        self.values
            .iter()
            .filter(|(name, value)| {
                !value.is_empty()
                    && (PROVIDER_SECRETS.contains(&name.as_str())
                        || [
                            "_KEY",
                            "_TOKEN",
                            "_SECRET",
                            "_PASSWORD",
                            "_PASS",
                            "_PASSWD",
                            "_CREDENTIALS",
                            "_AUTH",
                        ]
                        .iter()
                        .any(|end| name.ends_with(end)))
            })
            .map(|(_, value)| value.as_str())
            .collect()
    }

    /// A value, treating an empty one as unset.
    pub fn get(&self, name: &str) -> Option<&str> {
        self.values.get(name).map(String::as_str).filter(|v| !v.is_empty())
    }

    pub fn get_or<'a>(&'a self, name: &str, default: &'a str) -> &'a str {
        self.get(name).unwrap_or(default)
    }

    pub fn required(&self, name: &str) -> Result<&str> {
        match self.get(name) {
            Some(value) => Ok(value),
            None => {
                let entry = crate::machine::ENTRIES
                    .iter()
                    .find(|(e, _)| crate::machine::variable(e, "key") == Some(name))
                    .map(|(e, _)| *e);
                if let Some(problem) =
                    entry.and_then(|e| self.problems.iter().find(|p| p.starts_with(&format!("[{e}]"))))
                {
                    return Err(KeyProblem(format!(
                        "{name} is not set: {problem}; check it with `modelpnt config check`"
                    ))
                    .into());
                }
                Err(KeyProblem(format!(
                    "set {name} with `modelpnt secret set {name}`, in the environment, or in the --env-file"
                ))
                .into())
            }
        }
    }

    pub fn number<T: std::str::FromStr>(&self, name: &str, default: T) -> Result<T> {
        match self.get(name) {
            None => Ok(default),
            Some(text) => text
                .trim()
                .parse()
                .map_err(|_| anyhow::anyhow!("{name} must be a number")),
        }
    }

    pub fn pairs(&self) -> impl Iterator<Item = (&str, &str)> {
        self.values.iter().map(|(k, v)| (k.as_str(), v.as_str()))
    }

    pub fn set(&mut self, name: &str, value: impl Into<String>) {
        self.values.insert(name.to_string(), value.into());
    }

    /// The local port the tunnel forwards to.
    pub fn local_port(&self) -> Result<u16> {
        let port: u32 = self.number("LOCAL_PORT", 8004)?;
        if !(1024..=65535).contains(&port) {
            bail!("LOCAL_PORT must be 1024–65535");
        }
        Ok(port as u16)
    }

    /// The key the inference endpoint checks, validated the way the Pod's
    /// start script expects it.
    pub fn endpoint_key(&self) -> Result<&str> {
        let key = self.required("QW_API_KEY")?;
        if key.len() < 32 || !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-') {
            return Err(KeyProblem("QW_API_KEY must be a URL-safe token of at least 32 characters".into()).into());
        }
        Ok(key)
    }
}

/// `NAME=value` lines; blank lines and `#` comments skipped; one pair of
/// matching quotes stripped. A line that is not a pair is an error, but the
/// error never quotes the line, which may hold a secret.
pub fn parse_dotenv(text: &str) -> Result<BTreeMap<String, String>> {
    let mut values = BTreeMap::new();
    for (number, line) in text.trim_start_matches('\u{feff}').lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let trimmed = trimmed.strip_prefix("export ").unwrap_or(trimmed);
        let Some((key, value)) = trimmed.split_once('=') else {
            bail!("line {} is not NAME=value", number + 1);
        };
        let key = key.trim();
        let valid = key.chars().next().is_some_and(|c| c.is_ascii_uppercase())
            && key
                .chars()
                .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_');
        if !valid {
            bail!("line {} does not start with an upper-case NAME", number + 1);
        }
        let mut value = value.trim();
        if value.len() >= 2 {
            let (first, last) = (value.as_bytes()[0], value.as_bytes()[value.len() - 1]);
            if first == last && (first == b'"' || first == b'\'') {
                value = &value[1..value.len() - 1];
            }
        }
        values.insert(key.to_string(), value.to_string());
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_environment_beats_the_file_and_the_file_beats_the_store() {
        let dir = std::env::temp_dir().join(format!("modelpnt-settings-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("test.env");
        fs::write(&file, "RUNPOD_API_KEY=from-file\nQW_API_KEY=from-file\n").unwrap();
        let environment = BTreeMap::from([("QW_API_KEY".to_string(), "from-env".to_string())]);
        let store = |name: &str| Some(format!("{name}-from-store"));
        let s = Settings::load_with(Some(&file), BTreeMap::new(), environment, store).unwrap();
        fs::remove_dir_all(&dir).ok();
        assert_eq!(s.get("QW_API_KEY"), Some("from-env"));
        assert_eq!(s.origin("QW_API_KEY"), Some("environment"));
        assert_eq!(s.get("RUNPOD_API_KEY"), Some("from-file"));
        assert_eq!(s.origin("RUNPOD_API_KEY"), Some("env file"));
        assert_eq!(s.get("HF_TOKEN"), Some("HF_TOKEN-from-store"));
        assert_eq!(s.origin("HF_TOKEN"), Some("credential store"));
    }

    #[test]
    fn the_config_sits_under_the_file_and_over_the_store() {
        let dir = std::env::temp_dir().join(format!("modelpnt-settings-config-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("test.env");
        fs::write(&file, "RUNPOD_DATACENTER=\nRUNPOD_VOLUME_ID=from-file\n").unwrap();
        let config = BTreeMap::from([
            ("RUNPOD_DATACENTER".to_string(), "EUR-NO-1".to_string()),
            ("RUNPOD_VOLUME_ID".to_string(), "from-config".to_string()),
            ("RUNPOD_API_KEY".to_string(), "from-config".to_string()),
        ]);
        let s = Settings::load_with(Some(&file), config, BTreeMap::new(), |_| Some("stored".into())).unwrap();
        fs::remove_dir_all(&dir).ok();
        // A blank line in the file leaves the config's value.
        assert_eq!(s.get("RUNPOD_DATACENTER"), Some("EUR-NO-1"));
        assert_eq!(s.get("RUNPOD_VOLUME_ID"), Some("from-file"));
        assert_eq!(s.get("RUNPOD_API_KEY"), Some("from-config"));
        assert_eq!(s.origin("RUNPOD_API_KEY"), Some("config"));
        assert_eq!(s.origin("QW_API_KEY"), Some("credential store"));
    }

    #[test]
    fn every_kept_secret_round_trips_through_the_store_and_yields_to_overrides() {
        // A stand-in for the OS store: what is set is what is read back,
        // without touching the person's real credential store.
        let store = std::cell::RefCell::new(BTreeMap::<String, String>::new());
        let values = [
            ("RUNPOD_API_KEY", "rpa_stored_provider_key"),
            ("QW_API_KEY", "stored-endpoint-key-abcdefghijklmnopqrstuvwxyz"),
            ("HF_TOKEN", "hf_stored_token"),
        ];
        for (name, value) in values {
            store.borrow_mut().insert(name.to_string(), value.to_string());
        }
        let read = |name: &str| store.borrow().get(name).cloned();
        let s = Settings::load_with(None, BTreeMap::new(), BTreeMap::new(), read).unwrap();
        assert_eq!(
            crate::secrets::NAMES,
            ["RUNPOD_API_KEY", "QW_API_KEY", "HF_TOKEN"],
            "the store keeps these three"
        );
        for (name, value) in values {
            assert_eq!(s.get(name), Some(value), "{name}");
            assert_eq!(s.origin(name), Some("credential store"), "{name}");
        }
        assert_eq!(
            s.endpoint_key().unwrap(),
            values[1].1,
            "a stored endpoint key is used as one"
        );

        // The environment and the --env-file each override every one of them.
        let dir = std::env::temp_dir().join(format!("modelpnt-settings-store-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("test.env");
        fs::write(
            &file,
            "RUNPOD_API_KEY=rpa_from_file\nQW_API_KEY=file-endpoint-key-abcdefghijklmnopqrstuvwxyz\n",
        )
        .unwrap();
        let environment = BTreeMap::from([("HF_TOKEN".to_string(), "hf_from_env".to_string())]);
        let s = Settings::load_with(Some(&file), BTreeMap::new(), environment, read).unwrap();
        assert_eq!(s.get("RUNPOD_API_KEY"), Some("rpa_from_file"));
        assert_eq!(s.origin("RUNPOD_API_KEY"), Some("env file"));
        assert_eq!(
            s.get("QW_API_KEY"),
            Some("file-endpoint-key-abcdefghijklmnopqrstuvwxyz")
        );
        assert_eq!(s.origin("QW_API_KEY"), Some("env file"));
        assert_eq!(s.get("HF_TOKEN"), Some("hf_from_env"));
        assert_eq!(s.origin("HF_TOKEN"), Some("environment"));
        let environment = BTreeMap::from([
            ("RUNPOD_API_KEY".to_string(), "rpa_from_env".to_string()),
            (
                "QW_API_KEY".to_string(),
                "env-endpoint-key-abcdefghijklmnopqrstuvwxyz".to_string(),
            ),
        ]);
        let s = Settings::load_with(Some(&file), BTreeMap::new(), environment, read).unwrap();
        fs::remove_dir_all(&dir).ok();
        assert_eq!(s.get("RUNPOD_API_KEY"), Some("rpa_from_env"));
        assert_eq!(s.get("QW_API_KEY"), Some("env-endpoint-key-abcdefghijklmnopqrstuvwxyz"));
        assert_eq!(s.origin("QW_API_KEY"), Some("environment"));

        // Deleted from the store, a secret is unset again.
        store.borrow_mut().remove("RUNPOD_API_KEY");
        let s = Settings::load_with(None, BTreeMap::new(), BTreeMap::new(), read).unwrap();
        assert_eq!(s.get("RUNPOD_API_KEY"), None);
        assert_eq!(s.origin("RUNPOD_API_KEY"), None);
        assert!(s.required("RUNPOD_API_KEY").is_err());
    }

    #[test]
    fn an_empty_value_falls_through_to_the_store() {
        let environment = BTreeMap::from([("HF_TOKEN".to_string(), String::new())]);
        let s = Settings::load_with(None, BTreeMap::new(), environment, |_| Some("stored".into())).unwrap();
        assert_eq!(s.get("HF_TOKEN"), Some("stored"));
        assert_eq!(s.origin("RUNPOD_API_KEY"), Some("credential store"));
    }

    #[test]
    fn dotenv_reads_pairs_quotes_and_comments() {
        let parsed = parse_dotenv("\u{feff}# note\nA=1\n\nexport B = 'two words'\nC=\"x\"\nEMPTY=\n").unwrap();
        assert_eq!(parsed["A"], "1");
        assert_eq!(parsed["B"], "two words");
        assert_eq!(parsed["C"], "x");
        assert_eq!(parsed["EMPTY"], "");
    }

    #[test]
    fn dotenv_errors_never_quote_the_line() {
        let error = parse_dotenv("A=1\nsecret-value-here\n").unwrap_err().to_string();
        assert!(error.contains("line 2"));
        assert!(!error.contains("secret"));
        assert!(parse_dotenv("lower=1").is_err());
    }

    #[test]
    fn debug_shows_names_only() {
        let settings = Settings::from_pairs(&[("RUNPOD_API_KEY", "rpa_secret")]);
        let shown = format!("{settings:?}");
        assert!(shown.contains("RUNPOD_API_KEY"));
        assert!(!shown.contains("rpa_secret"));
    }

    #[test]
    fn empty_values_count_as_unset_and_keys_are_checked() {
        let settings = Settings::from_pairs(&[("QW_API_KEY", ""), ("LOCAL_PORT", "80")]);
        assert!(settings.get("QW_API_KEY").is_none());
        assert!(settings.local_port().is_err());
        let short = Settings::from_pairs(&[("QW_API_KEY", "short")]);
        assert!(short.endpoint_key().is_err());
        let good = Settings::from_pairs(&[("QW_API_KEY", "abcdefghijklmnopqrstuvwxyz0123456789_-")]);
        assert!(good.endpoint_key().is_ok());
    }
}

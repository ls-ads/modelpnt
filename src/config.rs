//! Configurations: one serving setup, written down so it can be shared,
//! moved between providers and reproduced. (CONF-001..004)
//!
//! A configuration names the recipe and its pinned checkpoint, the runtime
//! and its digest-pinned image, the engine settings and the compute shape.
//! Provider-specific choices sit in `[provider.NAME]` sections, so the
//! same file deploys on another provider with that provider's section.
//!
//! Its ID is the SHA-256 of its canonical text: change any value and it is
//! a new version, and the same text always has the same ID. It holds no
//! secret, never the endpoint key or a provider key, so it is safe to put
//! in a repository or send to someone. (SAFE-001)

use std::collections::BTreeMap;

use anyhow::{Result, anyhow, bail};
use sha2::{Digest, Sha256};

use crate::{recipe::Recipe, settings::Settings};

/// Engine settings a configuration may carry. Anything else, a secret
/// above all, is refused.
pub const ENGINE_KEYS: &[&str] = &[
    "QW_CONTEXT",
    "QW_KV",
    "QW_PREFILL_CHUNK",
    "QW_SPEC",
    "QW_THINKING",
    "VLLM_CONTEXT",
];

/// The values a `[config]` section holds.
const HEAD_KEYS: &[&str] = &["recipe", "checkpoint", "revision", "runtime", "image"];

/// Parts of a setting's name that mark it as a secret.
const SECRET_WORDS: &[&str] = &["KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL"];

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub recipe: String,
    pub checkpoint: String,
    pub revision: String,
    pub runtime: String,
    pub image: String,
    pub engine: BTreeMap<String, String>,
    pub compute: BTreeMap<String, String>,
    /// Provider name to its settings.
    pub providers: BTreeMap<String, BTreeMap<String, String>>,
}

impl Config {
    /// The configuration that settings and a recipe give now.
    pub fn from_settings(recipe: &Recipe, runtime: &str, settings: &Settings) -> Result<Config> {
        let r = recipe.runtime(runtime)?;
        let mut engine = BTreeMap::new();
        let env = recipe.pod_env(&settings.overlay(&Settings::from_pairs(&[("QW_API_KEY", &"x".repeat(32))])))?;
        for key in ENGINE_KEYS {
            if let Some(value) = env.get(*key) {
                engine.insert(key.to_string(), value.clone());
            }
        }
        if let Some(name) = &r.context_env {
            engine.insert(name.clone(), r.context_for(settings)?.to_string());
        }
        let c = &recipe.compute;
        let compute = BTreeMap::from([
            ("gpu".to_string(), c.gpu.clone()),
            ("gpu_count".to_string(), c.gpu_count.to_string()),
            (
                "min_ram_gb".to_string(),
                settings
                    .get_or("RUNPOD_MIN_RAM_GB", &c.min_ram_gb.to_string())
                    .to_string(),
            ),
            (
                "volume_gb".to_string(),
                settings
                    .get_or("RUNPOD_VOLUME_GB", &c.volume_gb.to_string())
                    .to_string(),
            ),
            (
                "volume_type".to_string(),
                settings.get_or("RUNPOD_VOLUME_TYPE", &c.volume_type).to_string(),
            ),
        ]);
        let mut runpod = BTreeMap::from([("cloud".to_string(), c.cloud.clone())]);
        if let Some(dc) = settings.get("RUNPOD_DATACENTER") {
            runpod.insert("data_center".into(), dc.to_string());
        }
        Ok(Config {
            recipe: recipe.name.clone(),
            checkpoint: recipe.checkpoint.clone(),
            revision: recipe.revision.clone(),
            runtime: runtime.to_string(),
            image: r.image_for(settings)?,
            engine,
            compute,
            providers: BTreeMap::from([("runpod".to_string(), runpod)]),
        })
    }

    /// The same configuration with some values changed: `runtime`, `image`,
    /// an engine key, `compute.KEY` or `PROVIDER.KEY`.
    pub fn with(&self, changes: &BTreeMap<String, String>, recipe: &Recipe, settings: &Settings) -> Result<Config> {
        let mut next = self.clone();
        for (key, value) in changes {
            match key.as_str() {
                "runtime" => {
                    next.runtime = value.clone();
                    // A new runtime brings its own image unless one is given.
                    if !changes.contains_key("image") {
                        next.image = recipe.runtime(value)?.image_for(settings)?;
                    }
                }
                "image" => next.image = value.clone(),
                k if ENGINE_KEYS.contains(&k) => {
                    next.engine.insert(k.to_string(), value.clone());
                }
                k => match k.split_once('.') {
                    Some(("compute", field)) => {
                        next.compute.insert(field.to_string(), value.clone());
                    }
                    Some((provider, field)) => {
                        next.providers
                            .entry(provider.to_string())
                            .or_default()
                            .insert(field.to_string(), value.clone());
                    }
                    None => bail!(
                        "`{k}` is not a configuration value: use runtime, image, {}, compute.KEY or PROVIDER.KEY",
                        ENGINE_KEYS.join(", ")
                    ),
                },
            }
        }
        next.check(recipe)?;
        Ok(next)
    }

    /// Refuse what could not be deployed or would leak a secret.
    pub fn check(&self, recipe: &Recipe) -> Result<()> {
        if self.recipe != recipe.name || self.revision != recipe.revision {
            bail!(
                "this configuration is for {}@{}, not {}@{}",
                self.recipe,
                self.revision,
                recipe.name,
                recipe.revision
            );
        }
        self.refuse_secrets()?;
        recipe.runtime(&self.runtime)?;
        crate::recipe::check_digest(&self.image)?;
        let mut probe = vec![("QW_API_KEY".to_string(), "x".repeat(32))];
        probe.extend(self.engine.iter().map(|(k, v)| (k.clone(), v.clone())));
        let pairs: Vec<(&str, &str)> = probe.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        recipe.pod_env(&Settings::from_pairs(&pairs))?;
        Ok(())
    }

    /// Refuse a setting named like a secret, or a value that looks like
    /// one, in any section: a configuration is shared, so it never holds a
    /// key under any name. Errors name the setting, never its value.
    /// (CONF-004, SAFE-001)
    fn refuse_secrets(&self) -> Result<()> {
        let mut sections = vec![
            ("engine".to_string(), &self.engine),
            ("compute".to_string(), &self.compute),
        ];
        sections.extend(
            self.providers
                .iter()
                .map(|(name, values)| (format!("provider.{name}"), values)),
        );
        for (section, values) in sections {
            for (key, value) in values {
                let upper = key.to_ascii_uppercase();
                if SECRET_WORDS.iter().any(|word| upper.contains(word)) || crate::machine::looks_secret(value) {
                    bail!("[{section}] `{key}` looks like a secret; configurations never hold secrets");
                }
            }
        }
        Ok(())
    }

    /// The canonical text: sorted, one value to a line, no comments. The ID
    /// is the hash of exactly this.
    pub fn to_text(&self) -> String {
        let mut out = String::from("[config]\n");
        for (k, v) in [
            ("recipe", &self.recipe),
            ("checkpoint", &self.checkpoint),
            ("revision", &self.revision),
            ("runtime", &self.runtime),
            ("image", &self.image),
        ] {
            out += &format!("{k} = {v}\n");
        }
        let mut section = |name: &str, values: &BTreeMap<String, String>| {
            out += &format!("\n[{name}]\n");
            for (k, v) in values {
                out += &format!("{k} = {v}\n");
            }
        };
        section("engine", &self.engine);
        section("compute", &self.compute);
        for (provider, values) in &self.providers {
            section(&format!("provider.{provider}"), values);
        }
        out
    }

    pub fn id(&self) -> String {
        let digest = Sha256::digest(self.to_text().as_bytes());
        digest.iter().take(6).map(|b| format!("{b:02x}")).collect()
    }

    pub fn parse(text: &str) -> Result<Config> {
        let mut sections: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
        let mut current = String::new();
        for (number, line) in text.lines().enumerate() {
            let line = line.trim().trim_start_matches('\u{feff}');
            if line.is_empty() || line.starts_with([';', '#']) {
                continue;
            }
            if let Some(name) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
                current = name.trim().to_string();
                continue;
            }
            let (k, v) = line
                .split_once('=')
                .ok_or_else(|| anyhow!("line {} is not `key = value`", number + 1))?;
            sections
                .entry(current.clone())
                .or_default()
                .insert(k.trim().to_string(), v.trim().to_string());
        }
        let head = sections
            .remove("config")
            .ok_or_else(|| anyhow!("a configuration starts with [config]"))?;
        // Anything else in [config] would be dropped from the canonical
        // text without a word; a secret put there is refused instead.
        if let Some(bad) = head.keys().find(|k| !HEAD_KEYS.contains(&k.as_str())) {
            bail!("[config] `{bad}` is not a configuration value; configurations never hold secrets");
        }
        let take = |k: &str| head.get(k).cloned().ok_or_else(|| anyhow!("[config] needs `{k}`"));
        let engine = sections.remove("engine").unwrap_or_default();
        if let Some(bad) = engine.keys().find(|k| !ENGINE_KEYS.contains(&k.as_str())) {
            bail!("[engine] `{bad}` is not an engine setting; configurations never hold secrets");
        }
        let compute = sections.remove("compute").unwrap_or_default();
        let mut providers = BTreeMap::new();
        for (name, values) in sections {
            match name.strip_prefix("provider.") {
                Some(provider) => {
                    providers.insert(provider.to_string(), values);
                }
                None if name.is_empty() => bail!("values must sit under a [section]"),
                None => bail!("unknown section [{name}]"),
            }
        }
        let config = Config {
            recipe: take("recipe")?,
            checkpoint: take("checkpoint")?,
            revision: take("revision")?,
            runtime: take("runtime")?,
            image: take("image")?,
            engine,
            compute,
            providers,
        };
        config.refuse_secrets()?;
        Ok(config)
    }

    /// The settings a deployment from this configuration uses: the
    /// person's own (keys, SSH), with this configuration's values on top.
    pub fn apply(&self, recipe: &Recipe, settings: &Settings) -> Result<Settings> {
        let mut out = settings.clone();
        for (k, v) in &self.engine {
            out.set(k, v.clone());
        }
        if let Some(name) = &recipe.runtime(&self.runtime)?.image_env {
            out.set(name, self.image.clone());
        }
        for (key, name) in [
            ("volume_gb", "RUNPOD_VOLUME_GB"),
            ("volume_type", "RUNPOD_VOLUME_TYPE"),
            ("min_ram_gb", "RUNPOD_MIN_RAM_GB"),
        ] {
            if let Some(v) = self.compute.get(key) {
                out.set(name, v.clone());
            }
        }
        if let Some(dc) = self.providers.get("runpod").and_then(|p| p.get("data_center"))
            && settings.get("RUNPOD_DATACENTER").is_none()
        {
            out.set("RUNPOD_DATACENTER", dc.clone());
        }
        Ok(out)
    }
}

impl Settings {
    /// These settings with `other`'s on top.
    pub fn overlay(&self, other: &Settings) -> Settings {
        let mut out = self.clone();
        for (k, v) in other.pairs() {
            out.set(k, v.to_string());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn recipe() -> Recipe {
        crate::recipe::load("qwen4-35b-a3b").unwrap()
    }

    #[test]
    fn text_round_trips_and_the_id_follows_the_content() {
        let config = Config::from_settings(&recipe(), "qwengine", &Settings::default()).unwrap();
        let again = Config::parse(&config.to_text()).unwrap();
        assert_eq!(again, config);
        assert_eq!(again.id(), config.id());
        let changed = config
            .with(
                &BTreeMap::from([("QW_KV".into(), "k8v4".into())]),
                &recipe(),
                &Settings::default(),
            )
            .unwrap();
        assert_ne!(changed.id(), config.id());
        assert_eq!(changed.engine["QW_KV"], "k8v4");
    }

    #[test]
    fn configurations_hold_no_secrets() {
        let settings = Settings::from_pairs(&[
            ("QW_API_KEY", &"s".repeat(40)),
            ("HF_TOKEN", "hf_secret"),
            ("RUNPOD_API_KEY", "rpa"),
        ]);
        let text = Config::from_settings(&recipe(), "qwengine", &settings)
            .unwrap()
            .to_text();
        assert!(!text.contains("QW_API_KEY") && !text.contains("hf_secret") && !text.contains("rpa"));
        let leaked = text.replace("[engine]\n", "[engine]\nQW_API_KEY = abc\n");
        assert!(
            Config::parse(&leaked)
                .unwrap_err()
                .to_string()
                .contains("never hold secrets")
        );
    }

    #[test]
    fn switching_runtime_brings_its_image_and_bad_values_are_refused() {
        let r = recipe();
        let base = Config::from_settings(&r, "qwengine", &Settings::default()).unwrap();
        let vllm = base
            .with(
                &BTreeMap::from([("runtime".into(), "vllm".into())]),
                &r,
                &Settings::default(),
            )
            .unwrap();
        assert_eq!(vllm.image, r.runtime("vllm").unwrap().image);
        assert!(
            base.with(
                &BTreeMap::from([("QW_KV".into(), "fp2".into())]),
                &r,
                &Settings::default()
            )
            .is_err()
        );
        assert!(
            base.with(
                &BTreeMap::from([("nonsense".into(), "1".into())]),
                &r,
                &Settings::default()
            )
            .is_err()
        );
        let moved = base
            .with(
                &BTreeMap::from([("azure.vm_size".into(), "Standard_NC".into())]),
                &r,
                &Settings::default(),
            )
            .unwrap();
        assert_eq!(moved.providers["azure"]["vm_size"], "Standard_NC");
    }

    #[test]
    fn applying_sets_engine_and_image_but_keeps_secrets_where_they_were() {
        let r = recipe();
        let config = Config::from_settings(&r, "vllm", &Settings::default()).unwrap();
        let settings = Settings::from_pairs(&[("QW_API_KEY", "keep")]);
        let applied = config.apply(&r, &settings).unwrap();
        assert_eq!(applied.get("RUNPOD_VLLM_IMAGE"), Some(config.image.as_str()));
        assert_eq!(applied.get("QW_API_KEY"), Some("keep"));
    }

    #[test]
    fn a_secret_is_refused_in_every_section_and_never_shown() {
        let text = Config::from_settings(&recipe(), "qwengine", &Settings::default())
            .unwrap()
            .to_text();
        assert!(Config::parse(&text).is_ok());
        let value = "rpa_ABCDEFGHIJKLMNOPQRSTUV0123";
        let put =
            |section: &str, line: &str| text.replace(&format!("[{section}]\n"), &format!("[{section}]\n{line}\n"));
        let leaks = [
            // Secret names, in every section a configuration has.
            put("config", &format!("QW_API_KEY = {value}")),
            put("engine", &format!("HF_TOKEN = {value}")),
            put("compute", &format!("api_key = {value}")),
            put("provider.runpod", &format!("RUNPOD_API_KEY = {value}")),
            put("provider.runpod", "password = hunter2"),
            format!("{text}\n[provider.google]\naccess_token = ya29.abc\n"),
            // A secret-looking value under an innocent name.
            put("compute", &format!("note = {value}")),
            put("provider.runpod", "registry = k8Hq2Lw9Zp3Xc7Vb1Nm4Ty6Ru0Se5"),
            put("provider.runpod", "data_center = hf_abcdefghijklmnopqrstuv"),
        ];
        for leaked in &leaks {
            let error = format!("{:#}", Config::parse(leaked).unwrap_err());
            assert!(error.contains("never hold secrets"), "{error}");
            for shown in [value, "hunter2", "ya29.abc", "k8Hq2Lw9", "hf_abcdefghij"] {
                assert!(!error.contains(shown), "the error shows a value: {error}");
            }
        }

        // Changing a saved configuration refuses them the same way.
        let r = recipe();
        let base = Config::parse(&text).unwrap();
        for (key, v) in [
            ("runpod.api_key", "x"),
            ("compute.hf_token", "x"),
            ("google.secret", "x"),
            ("runpod.data_center", value),
            ("compute.gpu", value),
        ] {
            let error = base
                .with(
                    &BTreeMap::from([(key.to_string(), v.to_string())]),
                    &r,
                    &Settings::default(),
                )
                .unwrap_err()
                .to_string();
            assert!(error.contains("never hold secrets"), "{key}: {error}");
            assert!(!error.contains(value), "{error}");
        }
        // What a configuration does hold is still accepted.
        let moved = base
            .with(
                &BTreeMap::from([
                    ("runpod.data_center".into(), "EU-RO-1".into()),
                    ("compute.volume_gb".into(), "100".into()),
                ]),
                &r,
                &Settings::default(),
            )
            .unwrap();
        assert_eq!(moved.providers["runpod"]["data_center"], "EU-RO-1");
    }

    #[test]
    fn compute_is_provider_neutral_and_provider_choices_sit_in_their_sections() {
        let settings = Settings::from_pairs(&[("RUNPOD_DATACENTER", "EUR-NO-1")]);
        let config = Config::from_settings(&recipe(), "qwengine", &settings).unwrap();
        // Compute names the hardware and storage, in no provider's terms.
        assert_eq!(
            config.compute.keys().map(String::as_str).collect::<Vec<_>>(),
            ["gpu", "gpu_count", "min_ram_gb", "volume_gb", "volume_type"]
        );
        for (key, value) in &config.compute {
            let both = format!("{key} {value}").to_ascii_lowercase();
            for provider in crate::provider::NAMES {
                assert!(!both.contains(provider), "{key} = {value} names {provider}");
            }
        }
        // Runpod's own choices (its cloud and data center) sit in its section.
        assert_eq!(config.providers.keys().collect::<Vec<_>>(), ["runpod"]);
        assert_eq!(config.providers["runpod"]["cloud"], "SECURE");
        assert_eq!(config.providers["runpod"]["data_center"], "EUR-NO-1");
        let text = config.to_text();
        let compute = text.split("[compute]").nth(1).unwrap().split("\n[").next().unwrap();
        assert!(
            !compute.contains("SECURE") && !compute.contains("EUR-NO-1"),
            "{compute}"
        );
    }

    #[test]
    fn one_preset_serves_two_providers() {
        let r = recipe();
        // One preset with a section for each provider.
        let config = Config::from_settings(&r, "qwengine", &Settings::default())
            .unwrap()
            .with(
                &BTreeMap::from([
                    ("runpod.data_center".into(), "EU-RO-1".into()),
                    ("google.zone".into(), "europe-west4-a".into()),
                ]),
                &r,
                &Settings::default(),
            )
            .unwrap();
        let again = Config::parse(&config.to_text()).unwrap();
        assert_eq!(again, config);
        assert_eq!(again.providers["google"]["zone"], "europe-west4-a");

        // The same preset plans a deployment on each, with the same image,
        // engine settings and GPU: nothing in it belongs to one provider.
        let ops = crate::ops::Ops {
            settings: Settings::from_pairs(&[("QW_API_KEY", &"k".repeat(40))]),
            ledger: crate::ledger::Ledger::in_memory().unwrap(),
            actor: "cli".into(),
            recipe: None,
            db_path: std::env::temp_dir().join("modelpnt-config-two-providers.sqlite3"),
        };
        let plan = |provider: &str, place: &str| {
            ops.plan_deploy(
                "qwen4",
                &config,
                crate::ops::DeployOptions {
                    provider: Some(provider.into()),
                    runtime: None,
                    data_center: Some(place.into()),
                    volume_id: Some("vol1".into()),
                },
            )
            .unwrap()
        };
        let (runpod, google) = (plan("runpod", "EU-RO-1"), plan("google", "europe-west4-a"));
        assert_eq!(
            (runpod["provider"].as_str(), google["provider"].as_str()),
            (Some("runpod"), Some("google"))
        );
        for field in [
            "preset_id",
            "preset_text",
            "image",
            "runtime",
            "gpu",
            "gpu_count",
            "recipe",
        ] {
            assert_eq!(runpod[field], google[field], "{field}");
        }
        assert_eq!(runpod["preset_id"], config.id().as_str());
        // Applied for either, the engine settings and image are the preset's.
        let applied = config.apply(&r, &ops.settings).unwrap();
        assert_eq!(applied.get("QW_KV"), Some(config.engine["QW_KV"].as_str()));
        assert_eq!(applied.get("RUNPOD_IMAGE"), Some(config.image.as_str()));
    }
}

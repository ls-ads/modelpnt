//! Recipes: what to deploy, pinned. (REC-001)
//!
//! A recipe is an INI file: the checkpoint and its revision, the runtimes
//! that can serve it (each a container image pinned by digest), the
//! compute and storage it needs, and the tokenizer files it was published
//! with, pinned as provenance. The built-in recipes are compiled in so the binary works on its
//! own; `--recipe PATH` loads another.

use std::{collections::BTreeMap, fs, path::Path};

use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};

use crate::settings::Settings;

const BUILT_IN: &[(&str, &str)] = &[
    ("qwen4-35b-a3b", include_str!("../recipes/qwen4-35b-a3b/recipe.ini")),
    ("gemma4-26b-a4b", include_str!("../recipes/gemma4-26b-a4b/recipe.ini")),
];

#[derive(Clone, Debug)]
pub struct Recipe {
    pub name: String,
    pub title: String,
    pub model_id: String,
    pub checkpoint: String,
    pub revision: String,
    /// The port the engine listens on inside the container, on loopback.
    pub port: u16,
    pub default_runtime: String,
    pub runtimes: Vec<Runtime>,
    pub compute: Compute,
    pub tokenizer: Tokenizer,
    /// How to fill a model cache without a GPU, when the recipe says.
    pub cache: Option<CacheFill>,
}

/// A recipe's way to fill a model cache on a CPU Pod. (COLD-003)
#[derive(Clone, Debug)]
pub struct CacheFill {
    /// The runtime whose image does the download.
    pub runtime: String,
    /// A shell command that fills the volume and exits 0 when it is done.
    pub fill: String,
    pub vcpus: u32,
    /// About how long a fill takes, for the plan's estimate.
    pub minutes: u32,
}

#[derive(Clone, Debug)]
pub struct Runtime {
    pub name: String,
    pub image: String,
    /// A setting that overrides the image, kept from the Python CLI.
    pub image_env: Option<String>,
    pub context: u32,
    pub context_env: Option<String>,
    pub vision: bool,
    pub max_images: u32,
    pub engine: String,
}

#[derive(Clone, Debug)]
pub struct Compute {
    pub gpu: String,
    pub gpu_count: u32,
    pub min_ram_gb: u32,
    pub min_cuda: String,
    pub cloud: String,
    pub container_disk_gb: u32,
    pub volume_gb: u32,
    pub volume_type: String,
    pub volume_path: String,
}

#[derive(Clone, Debug)]
pub struct Tokenizer {
    pub path: String,
    /// File name to SHA-256, hex.
    pub files: BTreeMap<String, String>,
}

pub fn built_in_names() -> Vec<&'static str> {
    BUILT_IN.iter().map(|(name, _)| *name).collect()
}

/// A built-in recipe by name, or a recipe file by path.
pub fn load(name_or_path: &str) -> Result<Recipe> {
    if let Some((_, text)) = BUILT_IN.iter().find(|(name, _)| *name == name_or_path) {
        return parse(text);
    }
    let path = Path::new(name_or_path);
    if path.is_file() {
        let text = fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))?;
        return parse(&text).with_context(|| format!("in {}", path.display()));
    }
    bail!(
        "there is no recipe `{name_or_path}`: the built-in ones are {}",
        built_in_names().join(", ")
    )
}

type Sections = BTreeMap<String, BTreeMap<String, String>>;

fn sections(text: &str) -> Result<Sections> {
    let mut sections = Sections::new();
    let mut current = String::new();
    for (number, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with([';', '#']) {
            continue;
        }
        if let Some(name) = line.strip_prefix('[').and_then(|rest| rest.strip_suffix(']')) {
            current = name.trim().to_string();
            sections.entry(current.clone()).or_default();
            continue;
        }
        let (key, value) = line
            .split_once('=')
            .ok_or_else(|| anyhow!("line {} is not `key = value`", number + 1))?;
        sections
            .entry(current.clone())
            .or_default()
            .insert(key.trim().to_string(), value.trim().to_string());
    }
    Ok(sections)
}

pub fn parse(text: &str) -> Result<Recipe> {
    let all = sections(text)?;
    let section = |name: &str| {
        all.get(name)
            .ok_or_else(|| anyhow!("the recipe has no [{name}] section"))
    };
    let field = |section: &BTreeMap<String, String>, key: &str, where_: &str| {
        section
            .get(key)
            .cloned()
            .ok_or_else(|| anyhow!("[{where_}] needs `{key}`"))
    };
    let number = |section: &BTreeMap<String, String>, key: &str, where_: &str| -> Result<u32> {
        field(section, key, where_)?
            .parse()
            .map_err(|_| anyhow!("[{where_}] `{key}` must be a number"))
    };

    let head = section("recipe")?;
    let mut runtimes = Vec::new();
    for (name, body) in all
        .iter()
        .filter_map(|(k, v)| k.strip_prefix("runtime.").map(|n| (n, v)))
    {
        let where_ = format!("runtime.{name}");
        let image = field(body, "image", &where_)?;
        check_digest(&image)?;
        runtimes.push(Runtime {
            name: name.to_string(),
            image,
            image_env: body.get("image_env").cloned(),
            context: number(body, "context", &where_)?,
            context_env: body.get("context_env").cloned(),
            vision: body.get("vision").is_some_and(|v| v == "true"),
            max_images: body
                .get("max_images")
                .map_or(Ok(0), |v| v.parse())
                .map_err(|_| anyhow!("bad max_images"))?,
            engine: body.get("engine").cloned().unwrap_or_else(|| name.to_string()),
        });
    }
    if runtimes.is_empty() {
        bail!("the recipe has no [runtime.NAME] sections");
    }
    let compute = section("compute")?;
    let tokenizer = section("tokenizer")?;
    let cache = match all.get("cache") {
        Some(body) => Some(CacheFill {
            runtime: field(body, "runtime", "cache")?,
            fill: field(body, "fill", "cache")?,
            vcpus: number(body, "vcpus", "cache")?,
            minutes: number(body, "minutes", "cache")?,
        }),
        None => None,
    };
    let recipe = Recipe {
        name: field(head, "name", "recipe")?,
        title: head.get("title").cloned().unwrap_or_default(),
        model_id: field(head, "model_id", "recipe")?,
        checkpoint: field(head, "checkpoint", "recipe")?,
        revision: field(head, "revision", "recipe")?,
        port: number(head, "port", "recipe")?
            .try_into()
            .map_err(|_| anyhow!("port out of range"))?,
        default_runtime: head
            .get("default_runtime")
            .cloned()
            .unwrap_or_else(|| runtimes[0].name.clone()),
        compute: Compute {
            gpu: field(compute, "gpu", "compute")?,
            gpu_count: number(compute, "gpu_count", "compute")?,
            min_ram_gb: number(compute, "min_ram_gb", "compute")?,
            min_cuda: field(compute, "min_cuda", "compute")?,
            cloud: compute.get("cloud").cloned().unwrap_or_else(|| "SECURE".into()),
            container_disk_gb: number(compute, "container_disk_gb", "compute")?,
            volume_gb: number(compute, "volume_gb", "compute")?,
            volume_type: field(compute, "volume_type", "compute")?,
            volume_path: field(compute, "volume_path", "compute")?,
        },
        tokenizer: Tokenizer {
            path: tokenizer.get("path").cloned().unwrap_or_default(),
            files: tokenizer
                .iter()
                .filter(|(k, _)| k.as_str() != "path")
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
        },
        runtimes,
        cache,
    };
    recipe.runtime(&recipe.default_runtime)?;
    if let Some(cache) = &recipe.cache {
        recipe.runtime(&cache.runtime)?;
    }
    Ok(recipe)
}

/// Images are pinned by digest so a deployment is repeatable.
pub fn check_digest(image: &str) -> Result<()> {
    let Some((repo, digest)) = image.split_once("@sha256:") else {
        bail!("pin the image to a sha256 digest (`repo@sha256:...`)");
    };
    let repo_ok = !repo.is_empty()
        && repo
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || "./_-:".contains(c));
    if !repo_ok || digest.len() != 64 || !digest.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()) {
        bail!("pin the image to a sha256 digest (`repo@sha256:` and 64 lower-case hex digits)");
    }
    Ok(())
}

impl Recipe {
    pub fn runtime(&self, name: &str) -> Result<&Runtime> {
        self.runtimes.iter().find(|r| r.name == name).ok_or_else(|| {
            let names: Vec<_> = self.runtimes.iter().map(|r| r.name.as_str()).collect();
            anyhow!(
                "recipe {} has no runtime `{name}`: it has {}",
                self.name,
                names.join(", ")
            )
        })
    }

    pub fn runtime_names(&self) -> Vec<String> {
        self.runtimes.iter().map(|r| r.name.clone()).collect()
    }

    /// The runtime serving an image, when it is one of this recipe's.
    pub fn runtime_for_image(&self, image: &str, settings: &Settings) -> Option<&Runtime> {
        self.runtimes
            .iter()
            .find(|r| r.image_for(settings).is_ok_and(|i| i == image))
    }

    pub fn summary(&self) -> Value {
        json!({
            "name": self.name, "title": self.title, "model_id": self.model_id,
            "checkpoint": self.checkpoint, "revision": self.revision,
            "default_runtime": self.default_runtime,
            "runtimes": self.runtimes.iter().map(|r| json!({
                "name": r.name, "image": r.image, "context": r.context,
                "vision": r.vision, "max_images": r.max_images, "engine": r.engine,
            })).collect::<Vec<_>>(),
            "gpu": self.compute.gpu, "gpu_count": self.compute.gpu_count,
            "volume_gb": self.compute.volume_gb, "volume_type": self.compute.volume_type,
        })
    }

    /// The environment the container starts with. The engine settings are
    /// validated here so a bad value fails before anything is billed.
    pub fn pod_env(&self, settings: &Settings) -> Result<BTreeMap<String, String>> {
        let mut env = BTreeMap::new();
        env.insert("QW_API_KEY".to_string(), settings.endpoint_key()?.to_string());
        let context: u32 = settings.number("QW_CONTEXT", 32768)?;
        let chunk: u32 = settings.number("QW_PREFILL_CHUNK", 4096)?;
        if !(8192..=262_144).contains(&context) || !(8..=context).contains(&chunk) || !chunk.is_multiple_of(8) {
            bail!("use QW_CONTEXT 8192–262144 and a QW_PREFILL_CHUNK divisible by 8");
        }
        env.insert("QW_CONTEXT".into(), context.to_string());
        env.insert("QW_PREFILL_CHUNK".into(), chunk.to_string());
        for (name, default, allowed) in [
            ("QW_KV", "k8v8", &["k8v8", "k8v4", "k4v4", "bf16"][..]),
            ("QW_SPEC", "auto", &["auto", "mtp", "dflash", "lookup", "none"][..]),
            ("QW_THINKING", "on", &["on", "off"][..]),
        ] {
            let value = settings.get_or(name, default);
            if !allowed.contains(&value) {
                bail!("{name} must be one of {}", allowed.join(", "));
            }
            env.insert(name.to_string(), value.to_string());
        }
        if let Some(token) = settings.get("HF_TOKEN") {
            env.insert("HF_TOKEN".into(), token.to_string());
        }
        Ok(env)
    }
}

impl Runtime {
    pub fn image_for(&self, settings: &Settings) -> Result<String> {
        let image = self
            .image_env
            .as_deref()
            .and_then(|name| settings.get(name))
            .unwrap_or(&self.image);
        check_digest(image)?;
        Ok(image.to_string())
    }

    pub fn context_for(&self, settings: &Settings) -> Result<u32> {
        match self.context_env.as_deref() {
            Some(name) => settings.number(name, self.context),
            None => Ok(self.context),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemma_launcher_matches_the_recipe() {
        let r = load("gemma4-26b-a4b").unwrap();
        let script = include_str!("../recipes/gemma4-26b-a4b/start.sh");
        assert!(script.contains(r.checkpoint.as_str()));
        assert!(script.contains(r.revision.as_str()));
        assert!(!r.runtime("vllm").unwrap().vision);
        assert!(script.contains("VLLM_CONTEXT:-96000"));
    }

    #[test]
    fn the_built_in_recipe_parses() {
        let recipe = load("qwen4-35b-a3b").unwrap();
        assert_eq!(recipe.model_id, "qwen4-35b-a3b");
        assert_eq!(recipe.runtime_names(), ["qwengine", "vllm"]);
        assert!(recipe.runtime("vllm").unwrap().vision);
        assert_eq!(recipe.runtime("vllm").unwrap().max_images, 2);
        assert_eq!(recipe.tokenizer.files.len(), 3);
        assert_eq!(recipe.compute.gpu, "NVIDIA GeForce RTX 5090");
        assert!(load("nope").is_err());
    }

    #[test]
    fn every_built_in_recipe_pins_its_checkpoint_images_and_storage() {
        for name in built_in_names() {
            let recipe = load(name).unwrap();
            // The checkpoint is a Hugging Face repository, pinned to one
            // full commit, so a deployment always serves the same weights.
            assert!(
                recipe
                    .checkpoint
                    .split_once('/')
                    .is_some_and(|(o, r)| !o.is_empty() && !r.is_empty()),
                "{name}: {}",
                recipe.checkpoint
            );
            assert_eq!(recipe.revision.len(), 40, "{name}: a full commit");
            assert!(
                recipe
                    .revision
                    .chars()
                    .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
                "{name}: {}",
                recipe.revision
            );
            // Every runtime's own image is pinned by digest, not only the
            // overrides a setting may give.
            for runtime in &recipe.runtimes {
                check_digest(&runtime.image).unwrap_or_else(|e| panic!("{name}/{}: {e}", runtime.name));
                assert_eq!(
                    runtime.image_for(&Settings::default()).unwrap(),
                    runtime.image,
                    "with no override the recipe's own image is used"
                );
            }
            // The GPU and the storage the model needs are stated.
            let c = &recipe.compute;
            assert!(!c.gpu.is_empty() && c.gpu_count >= 1, "{name}");
            assert!(c.volume_gb > 0 && c.container_disk_gb > 0, "{name}");
            assert!(!c.volume_type.is_empty(), "{name}");
            assert!(c.volume_path.starts_with('/'), "{name}: {}", c.volume_path);
        }
        // The built-in recipe's own values, as the summary shows them.
        let recipe = load("qwen4-35b-a3b").unwrap();
        assert_eq!(recipe.checkpoint, "satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated");
        assert_eq!(recipe.revision, "e0eb70d36f6607602cb8c8c709c8edb9ef282dc3");
        let summary = recipe.summary();
        assert_eq!(summary["checkpoint"], recipe.checkpoint.as_str());
        assert_eq!(summary["revision"], recipe.revision.as_str());
        assert_eq!(summary["volume_gb"], 75);
        assert_eq!(summary["volume_type"], "STANDARD");
        assert_eq!(recipe.compute.container_disk_gb, 15);
        assert_eq!(recipe.compute.volume_path, "/runpod-volume");
    }

    #[test]
    fn a_recipe_without_its_checkpoint_revision_storage_or_a_pinned_image_is_refused() {
        let text = include_str!("../recipes/qwen4-35b-a3b/recipe.ini");
        assert!(parse(text).is_ok());
        let without = |line_start: &str| -> String {
            text.lines()
                .filter(|l| !l.starts_with(line_start))
                .collect::<Vec<_>>()
                .join("\n")
        };
        for key in [
            "checkpoint =",
            "revision =",
            "volume_gb =",
            "volume_type =",
            "volume_path =",
            "gpu =",
        ] {
            let error = parse(&without(key)).unwrap_err().to_string();
            assert!(
                error.contains(&format!("`{}`", key.trim_end_matches(" ="))),
                "{key}: {error}"
            );
        }
        // A runtime image by tag, even one the recipe ships, is refused.
        let tagged = text.replace(
            "@sha256:73bf5e873bea1e50f6cef2199c8963c6cc284c978325b0128478d7f1010fa02d",
            ":latest",
        );
        assert!(parse(&tagged).unwrap_err().to_string().contains("sha256"));
    }

    #[test]
    fn images_must_be_pinned() {
        assert!(check_digest("ghcr.io/a/b:latest").is_err());
        assert!(check_digest(&format!("ghcr.io/a/b@sha256:{}", "a".repeat(64))).is_ok());
        assert!(check_digest(&format!("ghcr.io/a/b@sha256:{}", "A".repeat(64))).is_err());
    }

    #[test]
    fn settings_override_images_and_engine_values_are_checked() {
        let recipe = load("qwen4-35b-a3b").unwrap();
        let other = format!("ghcr.io/x/y@sha256:{}", "b".repeat(64));
        let settings = Settings::from_pairs(&[("RUNPOD_VLLM_IMAGE", &other), ("VLLM_CONTEXT", "4096")]);
        let vllm = recipe.runtime("vllm").unwrap();
        assert_eq!(vllm.image_for(&settings).unwrap(), other);
        assert_eq!(vllm.context_for(&settings).unwrap(), 4096);
        assert_eq!(recipe.runtime_for_image(&other, &settings).unwrap().name, "vllm");

        let key = "k".repeat(40);
        let good = Settings::from_pairs(&[("QW_API_KEY", &key)]);
        let env = recipe.pod_env(&good).unwrap();
        assert_eq!(env["QW_KV"], "k8v8");
        assert!(!env.contains_key("HF_TOKEN"));
        let bad = Settings::from_pairs(&[("QW_API_KEY", &key), ("QW_PREFILL_CHUNK", "4097")]);
        assert!(recipe.pod_env(&bad).is_err());
        let bad = Settings::from_pairs(&[("QW_API_KEY", &key), ("QW_SPEC", "fast")]);
        assert!(recipe.pod_env(&bad).is_err());
    }
}

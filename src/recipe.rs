//! Recipes: what to deploy, pinned. (REC-001)
//!
//! A recipe is an INI file: the checkpoint and its revision, the runtimes
//! that can serve it (each a container image pinned by digest), the
//! compute and storage it needs, and the tokenizer files it was published
//! with, pinned as provenance. The built-in recipes are compiled in so the binary works on its
//! own; `--recipe PATH` loads another.
//!
//! A recipe is one of two kinds. The default serves a model on a port. A
//! `kind = batch` recipe runs a script to completion on a rented GPU and
//! leaves files: it has no port, context or tokenizer, and states instead
//! what it reads and writes, the memory it needs, and what its licences
//! let the outputs be used for. Each kind's operations refuse the other.

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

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

pub(crate) fn sections(text: &str) -> Result<Sections> {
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

/// Whether the recipe says `kind = batch`. Anything else but the default
/// is refused, so a misspelt kind is not quietly served as an endpoint.
fn is_batch(all: &Sections) -> Result<bool> {
    let head = all.get("recipe");
    match head.and_then(|h| h.get("kind")).map(String::as_str) {
        None | Some("endpoint") => Ok(false),
        Some("batch") => Ok(true),
        Some(other) => bail!("[recipe] `kind` is endpoint or batch, not `{other}`"),
    }
}

fn recipe_name(all: &Sections) -> &str {
    all.get("recipe")
        .and_then(|h| h.get("name"))
        .map_or("?", String::as_str)
}

pub fn parse(text: &str) -> Result<Recipe> {
    let all = sections(text)?;
    if is_batch(&all)? {
        bail!(
            "recipe `{}` is a batch recipe: run it with `colab run --recipe`, it serves no endpoint",
            recipe_name(&all)
        );
    }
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

/// What a batch recipe's licences let its outputs be used for:
/// `releasable` has no restriction; `owner-accepted` has one the owner has
/// knowingly taken on for this recipe; `private-study` has one that keeps
/// every output quarantined under the mark below.
pub const OUTPUT_USES: &[&str] = &["releasable", "owner-accepted", "private-study"];
/// What a batch recipe makes, so a pipeline can tell a mesh from a splat.
/// `retopology` is a low-poly mesh rebuilt from a dense one: it takes
/// another recipe's mesh, where `refiner` takes a mesh and its image.
/// `playtest` runs the caller's own program and reports on the run: it has
/// no model, so its `checkpoint` and `revision` are `none`. `video` is a
/// clip, which a step that follows a video takes as its `video` input.
/// `audio` is a sound file, a song or a stinger: no step takes one yet, so
/// it is a product kind and not one of `TAKES`.
pub const PRODUCES: &[&str] = &[
    "object-mesh",
    "refiner",
    "retopology",
    "splat",
    "scene",
    "hair",
    "hands",
    "rig",
    "motion",
    "playtest",
    "video",
    "audio",
];
/// What one of a batch recipe's input files is to it, so a pipeline can hand
/// it an earlier step's product without reading the script. `frames` is an
/// archive of ordered stills; the weights a recipe is staged are no role.
/// `rig` is a mesh with a skeleton and skin weights, which a step that
/// animates one takes. `app` is an archive of a program and the files it
/// reads; `config` is a small file that says how to run it.
pub const TAKES: &[&str] = &["image", "mesh", "rig", "prompt", "video", "frames", "app", "config"];
/// The kinds of primary output file. A product fills a later step's input
/// of the same word only: a `mesh` a `mesh`, a `rig` a `rig`.
/// A `report` is measurements of a run, which no later step takes.
pub const PRODUCT_KINDS: &[&str] = &[
    "mesh", "rig", "motion", "splat", "scene", "hair", "hands", "report", "video", "audio",
];

/// The product kind that goes with each of `PRODUCES`: the three mesh-making
/// sorts of recipe all hand on a mesh, and the rest are named alike.
pub fn product_kind(produces: &str) -> &str {
    match produces {
        "object-mesh" | "refiner" | "retopology" => "mesh",
        "playtest" => "report",
        other => other,
    }
}

/// One file of a batch recipe with what it is: an input and its role in
/// `takes`, or the primary output and its kind in `product`.
#[derive(Clone, Debug, PartialEq)]
pub struct Port {
    /// One of `TAKES` for an input, one of `PRODUCT_KINDS` for the product.
    pub kind: String,
    /// The exact file name, as `inputs` or `outputs` lists it.
    pub file: String,
}

impl Port {
    pub fn summary(&self) -> Value {
        json!({"kind": self.kind, "file": self.file})
    }
}

/// A recipe's many-items form: one archive of named files staged in place
/// of one input, worked through in a single run, and one archive of the
/// products (recipes/batch_common/many.py). Which form a run is follows
/// from which input is staged; the launcher refuses a prefix with both.
#[derive(Clone, Debug, PartialEq)]
pub struct Many {
    /// `[batch] many_takes`: the archive, with the kind of what it holds.
    pub takes: Port,
    /// The single input the archive is staged in place of: the one
    /// `takes` of that kind.
    pub replaces: String,
    /// `[batch] many_product`: the archive of products, with their kind.
    pub product: Port,
    /// The single product the archive holds one of for each item.
    pub of: String,
}

impl Many {
    pub fn summary(&self) -> Value {
        json!({
            "takes": {"kind": self.takes.kind, "file": self.takes.file, "replaces": self.replaces},
            "product": {"kind": self.product.kind, "file": self.product.file, "of": self.of},
        })
    }
}

/// `[batch] many_takes` and `many_product`, checked against the single
/// form they stand in for. Both or neither.
fn parse_many(
    body: &BTreeMap<String, String>,
    takes: &[Port],
    product: Option<&Port>,
    inputs: &[String],
    outputs: &[String],
) -> Result<Option<Many>> {
    let (archive, made) = match (body.get("many_takes"), body.get("many_product")) {
        (None, None) => return Ok(None),
        (Some(archive), Some(made)) => (archive, made),
        _ => bail!("[batch] a many-items form states both `many_takes` and `many_product`"),
    };
    let port = |text: &str, key: &str| -> Result<Port> {
        let parts: Vec<&str> = text.split_whitespace().collect();
        let [kind, file] = parts[..] else {
            bail!("[batch] `{key}` is written `kind file.tar`");
        };
        if !file.ends_with(".tar") || file.contains('/') || !inside(file) {
            bail!("[batch] `{key}` names one archive of plain name, ending in .tar");
        }
        if inputs.iter().chain(outputs).any(|name| name == file) {
            bail!("[batch] `{key}` names `{file}`, which the single form already reads or writes");
        }
        Ok(Port {
            kind: kind.to_string(),
            file: file.to_string(),
        })
    };
    let (archive, made) = (port(archive, "many_takes")?, port(made, "many_product")?);
    let of_kind: Vec<&Port> = takes.iter().filter(|port| port.kind == archive.kind).collect();
    let [replaces] = of_kind[..] else {
        bail!(
            "[batch] `many_takes` holds {}s, and the recipe's `takes` must name exactly one input of that kind",
            archive.kind
        );
    };
    let single = product
        .filter(|port| port.kind == made.kind)
        .ok_or_else(|| anyhow!("[batch] `many_product` is of the kind the recipe's `product` is"))?;
    if archive.file == made.file {
        bail!("[batch] `many_takes` and `many_product` are two archives");
    }
    Ok(Some(Many {
        takes: archive,
        replaces: replaces.file.clone(),
        product: made,
        of: single.file.clone(),
    }))
}

/// Every file a `private-study` recipe writes carries this in its name, so
/// one that strays into a release is recognised on sight.
pub const PRIVATE_MARK: &str = "PRIVATE-study";
/// The value a recipe gives for something nobody has measured or checked.
pub const UNVERIFIED: &str = "UNVERIFIED";
/// The `checkpoint` and `revision` of a recipe that runs no model.
pub const NO_MODEL: &str = "none";

/// A recipe that runs a script to completion instead of serving. (REC-001)
#[derive(Clone, Debug)]
pub struct BatchRecipe {
    pub name: String,
    pub title: String,
    pub model_id: String,
    /// The main weights: a Hugging Face repository and one full commit.
    pub checkpoint: String,
    pub revision: String,
    /// The Python script the run starts, beside the recipe file.
    pub entry: String,
    /// Other files the entry imports, copied next to it by base name.
    pub support: Vec<String>,
    /// Files the script reads, relative to the run's input folder.
    pub inputs: Vec<String>,
    /// Files the script promises to write, before any quarantine prefix.
    pub outputs: Vec<String>,
    pub min_vram_gb: u32,
    /// Accelerators to try, best first.
    pub accelerators: Vec<String>,
    pub highmem: bool,
    /// Never run beside another job on one card: its memory use is not
    /// known well enough to share by.
    pub exclusive: bool,
    pub licence: String,
    pub licence_url: String,
    /// One of `OUTPUT_USES`.
    pub output_use: String,
    /// One plain sentence naming the licence restriction. Stated whenever
    /// the outputs are not releasable, and carried into every result.
    pub restriction: String,
    /// One of `PRODUCES`; `object-mesh` unless the recipe says.
    pub produces: String,
    /// `[batch] takes`: the inputs a caller supplies for each run, each with
    /// its role. Staged weights are inputs too but are not listed here.
    /// Empty when the recipe does not say.
    pub takes: Vec<Port>,
    /// `[batch] product`: the one output a later step would consume, with
    /// its kind. None when the recipe does not say.
    pub product: Option<Port>,
    /// Hugging Face repositories the person must have been granted.
    pub gated: Vec<String>,
    /// Every other pinned commit or version the script uses, by name.
    pub pins: BTreeMap<String, String>,
    /// Inputs modelpnt may download from Hugging Face on the person's own
    /// machine and put in the bucket, each pinned. (`[fetch]`)
    pub fetch: Vec<Fetch>,
    /// Choices the script reads, such as which background model to use.
    pub params: BTreeMap<String, String>,
    /// `[batch] runpod_gpus`: the RunPod GPU types a `batch run` may choose
    /// among, by the catalog's id. Empty when the recipe does not say: any
    /// type with `min_vram_gb` will do.
    pub runpod_gpus: Vec<String>,
    /// `[batch] max_cuda_capability`: the newest CUDA compute capability the
    /// recipe's pinned build has kernels for, as tenths (9.0 is 90). A run
    /// is never placed on a newer generation of card. None when the recipe
    /// does not say: any card will do.
    pub max_cuda_capability: Option<crate::cuda_capability::Capability>,
    /// `[batch] runpod_disk_gb`: the container disk a RunPod Pod needs for
    /// this recipe. None when the recipe does not say.
    pub runpod_disk_gb: Option<u32>,
    /// `[batch] runpod_image`: an image that already holds this recipe's
    /// built environment, which a RunPod Pod starts from in place of the
    /// shared base image. Always pinned by digest. None when the recipe
    /// does not say, and then the install stage builds as it always has.
    pub runpod_image: Option<String>,
    /// `[batch] graphics = true`: the container is given the NVIDIA driver's
    /// graphics libraries (Vulkan, OpenGL) as well as its compute ones, for
    /// a program that draws. False when the recipe does not say.
    pub graphics: bool,
    /// `[batch] shared_from`: the one JSON input whose `shared` object may
    /// name further inputs staged under other prefixes of the same bucket,
    /// each with its SHA-256, so a large file is uploaded once and read by
    /// many runs (`fetch_shared` in colab_launcher.py). None when the
    /// recipe does not say, and then a run reads its own prefix only.
    pub shared_from: Option<String>,
    /// `[batch] many_takes` and `many_product`: the recipe's many-items
    /// form. None for a recipe that takes one item a run and no more.
    pub many: Option<Many>,
}

/// One file a batch recipe lets modelpnt download for the person: where it
/// is on Hugging Face, the input it becomes, and what its bytes must hash
/// to. A `[fetch]` line is `input = repository revision path pin [pin]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Fetch {
    /// The name under the run's input folder, one of `[batch] inputs`.
    pub input: String,
    pub repo: String,
    /// One full commit, so the file cannot change under the pin.
    pub revision: String,
    /// The file's path inside the repository.
    pub path: String,
    /// The file's SHA-256: what Hugging Face lists for a large (LFS) file.
    pub sha256: Option<String>,
    /// The file's Git blob id: what Hugging Face lists for a small file.
    pub blob: Option<String>,
}

impl Fetch {
    pub fn summary(&self) -> Value {
        json!({"input": self.input, "repo": self.repo, "revision": self.revision, "path": self.path,
               "sha256": self.sha256, "blob": self.blob})
    }
}

fn lower_hex(value: &str, len: usize) -> bool {
    value.len() == len && value.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// A Hugging Face repository id as a download may name it: `owner/name`,
/// each starting with a letter or digit, so neither can be `.` or `..`.
fn fetch_repository(value: &str) -> bool {
    let part = |part: &str| {
        part.as_bytes().first().is_some_and(u8::is_ascii_alphanumeric)
            && part.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
    };
    value.len() <= 200
        && value
            .split_once('/')
            .is_some_and(|(owner, name)| part(owner) && part(name))
}

/// The `[fetch]` section. Every line is checked before anything is asked
/// of the network: nothing here is a guess the download would settle.
fn parse_fetch(section: Option<&BTreeMap<String, String>>, inputs: &[String]) -> Result<Vec<Fetch>> {
    let mut files = Vec::new();
    for (input, value) in section.into_iter().flatten() {
        if value.split_whitespace().any(|word| word.starts_with(UNVERIFIED)) {
            bail!(
                "[fetch] `{input}` is {UNVERIFIED}: a file is downloaded only once its repository, revision and pin are verified"
            );
        }
        if !inputs.contains(input) {
            bail!("[fetch] `{input}` is not one of [batch] `inputs`");
        }
        let words: Vec<&str> = value.split_whitespace().collect();
        let [repo, revision, path, pins @ ..] = words.as_slice() else {
            bail!(
                "[fetch] `{input}` is `repository revision path pin`, such as `owner/name <40 hex> model.safetensors sha256:<64 hex>`"
            );
        };
        if !fetch_repository(repo) {
            bail!("[fetch] `{input}`: the repository is a Hugging Face id, `owner/name`");
        }
        if !full_commit(revision) {
            bail!("[fetch] `{input}`: the revision is one full commit, 40 lower-case hex digits");
        }
        if path.starts_with('/') || path.contains('\\') || !inside(path) {
            bail!(
                "[fetch] `{input}`: the path is relative, of plain names, without `..`, a leading `/` or a backslash"
            );
        }
        let (mut sha256, mut blob) = (None, None);
        for pin in pins {
            let slot = match pin.split_once(':') {
                Some(("sha256", hex)) if lower_hex(hex, 64) => &mut sha256,
                Some(("blob", hex)) if lower_hex(hex, 40) => &mut blob,
                _ => bail!("[fetch] `{input}`: a pin is `sha256:` with 64 hex digits or `blob:` with 40"),
            };
            if slot
                .replace(pin.split_once(':').expect("matched above").1.to_string())
                .is_some()
            {
                bail!("[fetch] `{input}` states the same kind of pin twice");
            }
        }
        if sha256.is_none() && blob.is_none() {
            bail!("[fetch] `{input}` has no pin: add `sha256:<64 hex>` or `blob:<40 hex>`");
        }
        files.push(Fetch {
            input: input.clone(),
            repo: repo.to_string(),
            revision: revision.to_string(),
            path: path.to_string(),
            sha256,
            blob,
        });
    }
    Ok(files)
}

/// A path inside a folder: plain segments only, so a recipe cannot name a
/// file outside its own folder or the run's.
fn inside(path: &str) -> bool {
    !path.is_empty()
        && path.split('/').all(|part| {
            !part.is_empty()
                && part != "."
                && part != ".."
                && part.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
        })
}

fn words(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

fn full_commit(value: &str) -> bool {
    value.len() == 40 && value.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn repository(value: &str) -> bool {
    value.split_once('/').is_some_and(|(owner, repo)| {
        [owner, repo]
            .iter()
            .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b)))
    })
}

/// A container image named by registry path and SHA-256 digest. A tag may
/// sit before the digest for the reader's sake; a tag alone is refused.
fn pinned_image(value: &str) -> bool {
    value.split_once("@sha256:").is_some_and(|(name, digest)| {
        let plain = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit() || b"._-/:".contains(&b);
        name.contains('/')
            && name.bytes().all(plain)
            && name.bytes().next().is_some_and(|b| b.is_ascii_alphanumeric())
            && digest.len() == 64
            && digest.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    })
}

pub fn parse_batch(text: &str) -> Result<BatchRecipe> {
    let all = sections(text)?;
    if !is_batch(&all)? {
        bail!(
            "recipe `{}` serves an endpoint: deploy it, it is not a batch recipe",
            recipe_name(&all)
        );
    }
    // A batch recipe has no container to pin and nothing listening, so the
    // endpoint's sections would only say something untrue.
    if let Some(extra) = all
        .keys()
        .find(|name| !["recipe", "batch", "pins", "params", "fetch"].contains(&name.as_str()))
    {
        bail!("a batch recipe has [recipe], [batch], [pins], [params] and [fetch], not [{extra}]");
    }
    let head = &all["recipe"];
    if let Some(key) = ["port", "default_runtime"].iter().find(|key| head.contains_key(**key)) {
        bail!("a batch recipe serves nothing: remove `{key}` from [recipe]");
    }
    let body = all
        .get("batch")
        .ok_or_else(|| anyhow!("the recipe has no [batch] section"))?;
    let field = |section: &BTreeMap<String, String>, key: &str, where_: &str| {
        section
            .get(key)
            .filter(|value| !value.is_empty())
            .cloned()
            .ok_or_else(|| anyhow!("[{where_}] needs `{key}`"))
    };
    // A list the recipe must state even when it is empty, so "none" is a
    // decision somebody made and not a line left out.
    let stated = |key: &str| -> Result<Vec<String>> {
        body.get(key)
            .map(|value| words(value))
            .ok_or_else(|| anyhow!("[batch] needs `{key}`"))
    };
    let checkpoint = field(head, "checkpoint", "recipe")?;
    let revision = field(head, "revision", "recipe")?;
    // A playtest runs the caller's program: there is no model to pin, and
    // saying `none` is a decision, where a missing line would be a gap.
    if body.get("produces").is_some_and(|p| p == "playtest") {
        if checkpoint != NO_MODEL || revision != NO_MODEL {
            bail!("[recipe] a playtest has no model: `checkpoint` and `revision` are `{NO_MODEL}`");
        }
    } else if !repository(&checkpoint) {
        bail!("[recipe] `checkpoint` is a Hugging Face repository, `owner/name`");
    } else if !full_commit(&revision) {
        bail!("[recipe] `revision` is one full commit, 40 lower-case hex digits");
    }
    let entry = field(body, "entry", "batch")?;
    let support = body.get("support").map(|v| words(v)).unwrap_or_default();
    let inputs = stated("inputs")?;
    let outputs = stated("outputs")?;
    if outputs.is_empty() {
        bail!("[batch] `outputs` names at least one file");
    }
    // A support file may sit one folder up, shared between recipes.
    let support_ok = support
        .iter()
        .all(|path| inside(path.strip_prefix("../").unwrap_or(path)));
    if !inside(&entry) || !support_ok || !inputs.iter().chain(&outputs).all(|path| inside(path)) {
        bail!("[batch] files are relative paths of plain names, without `..`");
    }
    let min_vram_gb: u32 = field(body, "min_vram_gb", "batch")?
        .parse()
        .ok()
        .filter(|gb| *gb >= 1)
        .ok_or_else(|| anyhow!("[batch] `min_vram_gb` must be a number"))?;
    let accelerators = stated("accelerators")?;
    if accelerators.is_empty()
        || !accelerators
            .iter()
            .all(|a| crate::table::COLAB_ACCELERATORS.contains(&a.as_str()))
    {
        bail!(
            "[batch] `accelerators` lists, best first, any of {}",
            crate::table::COLAB_ACCELERATORS.join(", ")
        );
    }
    let licence_url = field(body, "licence_url", "batch")?;
    if !licence_url.starts_with("https://") {
        bail!("[batch] `licence_url` is an https address");
    }
    let output_use = field(body, "output_use", "batch")?;
    if !OUTPUT_USES.contains(&output_use.as_str()) {
        bail!("[batch] `output_use` is one of {}", OUTPUT_USES.join(", "));
    }
    let restriction = body.get("restriction").cloned().unwrap_or_default();
    if output_use == "releasable" && !restriction.is_empty() {
        bail!("[batch] a releasable recipe has no `restriction`: state the output_use the restriction calls for");
    }
    if output_use != "releasable" && restriction.is_empty() {
        bail!("[batch] needs `restriction`: one sentence naming what the licence restricts");
    }
    let produces = body.get("produces").cloned().unwrap_or_else(|| PRODUCES[0].to_string());
    if !PRODUCES.contains(&produces.as_str()) {
        bail!("[batch] `produces` is one of {}", PRODUCES.join(", "));
    }
    let takes = match body.get("takes") {
        None => Vec::new(),
        Some(text) => parse_ports(text, "takes", TAKES, "inputs", &inputs)?,
    };
    if body.contains_key("takes") && takes.is_empty() {
        bail!("[batch] `takes` names at least one input, as `role file`");
    }
    let product = match body.get("product") {
        None => None,
        Some(text) => {
            let mut ports = parse_ports(text, "product", PRODUCT_KINDS, "outputs", &outputs)?;
            if ports.len() != 1 {
                bail!("[batch] `product` names one output, as `kind file`");
            }
            ports.pop()
        }
    };
    // The kind is written out so a pipeline need not know this pairing,
    // and checked so the two statements cannot drift apart.
    if let Some(port) = product.as_ref().filter(|port| port.kind != product_kind(&produces)) {
        bail!(
            "[batch] a recipe that produces {produces} has a `product` of kind {}, not {}",
            product_kind(&produces),
            port.kind
        );
    }
    let gated = stated("gated")?;
    if !gated.iter().all(|repo| repository(repo)) {
        bail!("[batch] `gated` lists Hugging Face repositories, `owner/name`");
    }
    let fetch = parse_fetch(all.get("fetch"), &inputs)?;
    let max_cuda_capability = match body.get("max_cuda_capability") {
        None => None,
        Some(text) => Some(
            crate::cuda_capability::parse(text)
                .ok_or_else(|| anyhow!("[batch] `max_cuda_capability` is a CUDA compute capability such as 9.0"))?,
        ),
    };
    let runpod_disk_gb = match body.get("runpod_disk_gb") {
        None => None,
        Some(text) => Some(
            text.parse::<u32>()
                .ok()
                .filter(|gb| (10..=2000).contains(gb))
                .ok_or_else(|| anyhow!("[batch] `runpod_disk_gb` is a number of GB, 10 to 2000"))?,
        ),
    };
    let runpod_image = body.get("runpod_image").cloned();
    if let Some(image) = &runpod_image
        && !pinned_image(image)
    {
        bail!(
            "[batch] `runpod_image` is an image pinned by digest, `registry/name@sha256:` and 64 hex digits: \
             a tag can be moved to another image, a digest cannot"
        );
    }
    let shared_from = body.get("shared_from").cloned();
    if let Some(name) = &shared_from
        && !(inputs.contains(name) && name.ends_with(".json"))
    {
        bail!("[batch] `shared_from` is one of `inputs`, a .json file");
    }
    let many = parse_many(body, &takes, product.as_ref(), &inputs, &outputs)?;
    // The marked names of private study are not carried into an item's folder.
    if many.is_some() && output_use == "private-study" {
        bail!("[batch] a private-study recipe has no many-items form");
    }
    Ok(BatchRecipe {
        name: field(head, "name", "recipe")?,
        title: head.get("title").cloned().unwrap_or_default(),
        model_id: field(head, "model_id", "recipe")?,
        checkpoint,
        revision,
        entry,
        support,
        inputs,
        outputs,
        min_vram_gb,
        accelerators,
        highmem: body.get("highmem").is_some_and(|v| v == "true"),
        exclusive: body.get("exclusive").is_some_and(|v| v == "true"),
        licence: field(body, "licence", "batch")?,
        licence_url,
        output_use,
        restriction,
        produces,
        takes,
        product,
        gated,
        pins: all.get("pins").cloned().unwrap_or_default(),
        fetch,
        params: all.get("params").cloned().unwrap_or_default(),
        runpod_gpus: body.get("runpod_gpus").map(|value| words(value)).unwrap_or_default(),
        max_cuda_capability,
        runpod_disk_gb,
        runpod_image,
        graphics: body.get("graphics").is_some_and(|v| v == "true"),
        shared_from,
        many,
    })
}

/// The `kind file` pairs of `[batch] takes` or `product`, separated by
/// commas. Each kind is one of `kinds` and each file one of `listed`, the
/// recipe's own `inputs` or `outputs`, and no file is named twice.
fn parse_ports(text: &str, key: &str, kinds: &[&str], list: &str, listed: &[String]) -> Result<Vec<Port>> {
    let mut ports: Vec<Port> = Vec::new();
    for item in text.split(',').map(str::trim).filter(|item| !item.is_empty()) {
        let parts: Vec<&str> = item.split_whitespace().collect();
        let [kind, file] = parts[..] else {
            bail!(
                "[batch] `{key}` is written `kind file`, such as `{} {}`; `{item}` is not",
                kinds[0],
                listed.first().map_or("name", |name| name.as_str())
            );
        };
        if !kinds.contains(&kind) {
            bail!("[batch] `{key}` has `{kind}`, which is not one of {}", kinds.join(", "));
        }
        if !listed.iter().any(|name| name == file) {
            bail!("[batch] `{key}` names `{file}`, which is not one of the recipe's `{list}`");
        }
        if ports.iter().any(|port| port.file == file) {
            bail!("[batch] `{key}` names `{file}` twice");
        }
        ports.push(Port {
            kind: kind.to_string(),
            file: file.to_string(),
        });
    }
    Ok(ports)
}

/// A batch recipe file, with the scripts it names: the entry first, each
/// under the base name it is copied to. Batch recipes are loaded by path
/// only; none is compiled in until it has run for real.
pub fn load_batch(path: &str) -> Result<(BatchRecipe, Vec<(String, String)>)> {
    let file = PathBuf::from(path);
    if !file.is_file() {
        bail!("there is no batch recipe file `{path}`: give the path to its recipe.ini");
    }
    let text = fs::read_to_string(&file).with_context(|| format!("cannot read {}", file.display()))?;
    let recipe = parse_batch(&text).with_context(|| format!("in {}", file.display()))?;
    let folder = file.parent().unwrap_or(Path::new("."));
    let mut scripts = Vec::new();
    for relative in std::iter::once(&recipe.entry).chain(&recipe.support) {
        let source = folder.join(relative);
        let name = relative.rsplit('/').next().unwrap_or(relative).to_string();
        if scripts.iter().any(|(taken, _)| *taken == name) {
            bail!("recipe {} names two scripts called `{name}`", recipe.name);
        }
        let text = fs::read_to_string(&source).with_context(|| format!("cannot read {}", source.display()))?;
        scripts.push((name, text));
    }
    Ok((recipe, scripts))
}

impl BatchRecipe {
    pub fn private(&self) -> bool {
        self.output_use == "private-study"
    }

    /// The folder, in the run and in the bucket, that every output goes
    /// under. A private-study recipe's carries the mark, and nothing in
    /// the run can choose another. An owner-accepted recipe's outputs are
    /// not renamed: its restriction travels in result.json instead.
    pub fn output_folder(&self) -> &'static str {
        if self.private() { PRIVATE_MARK } else { "out" }
    }

    /// What the recipe itself says nobody has verified, by field.
    pub fn unverified(&self) -> Vec<String> {
        let mut fields: Vec<String> = [("licence", &self.licence), ("licence_url", &self.licence_url)]
            .into_iter()
            .chain(self.pins.iter().map(|(k, v)| (k.as_str(), v)))
            .chain(self.params.iter().map(|(k, v)| (k.as_str(), v)))
            .filter(|(_, value)| value.contains(UNVERIFIED))
            .map(|(key, _)| key.to_string())
            .collect();
        fields.sort();
        fields
    }

    pub fn summary(&self) -> Value {
        json!({
            "name": self.name, "kind": "batch", "title": self.title, "model_id": self.model_id,
            "checkpoint": self.checkpoint, "revision": self.revision,
            "entry": self.entry, "inputs": self.inputs, "outputs": self.outputs,
            "min_vram_gb": self.min_vram_gb,
            "max_cuda_capability": self.max_cuda_capability.map(crate::cuda_capability::text),
            "exclusive": self.exclusive, "graphics": self.graphics, "accelerators": self.accelerators,
            "licence": self.licence, "licence_url": self.licence_url,
            "output_use": self.output_use, "restriction": self.restriction,
            "produces": self.produces, "output_folder": self.output_folder(),
            "takes": self.takes.iter().map(Port::summary).collect::<Vec<_>>(),
            "product": self.product.as_ref().map(Port::summary),
            "gated": self.gated, "pins": self.pins, "params": self.params,
            "fetch": self.fetch.iter().map(Fetch::summary).collect::<Vec<_>>(),
            "unverified": self.unverified(),
            "shared_from": self.shared_from,
            "runpod_image": self.runpod_image,
            "many": self.many.as_ref().map(Many::summary),
        })
    }

    /// This recipe as a chain sees its many-items form: it takes the
    /// archive where it took the single input, and its product is the
    /// archive of products. Nothing else differs, so everything that
    /// links, checks and feeds steps works on it unchanged. The run itself
    /// is still started from the recipe's file.
    pub fn many_form(&self) -> Result<BatchRecipe> {
        let many = self.many.as_ref().with_context(|| {
            format!(
                "recipe {} has no many-items form: it states no `many_takes` and `many_product`",
                self.name
            )
        })?;
        let mut form = self.clone();
        for name in form.inputs.iter_mut().filter(|name| **name == many.replaces) {
            *name = many.takes.file.clone();
        }
        for port in form.takes.iter_mut().filter(|port| port.file == many.replaces) {
            port.file = many.takes.file.clone();
        }
        form.outputs.push(many.product.file.clone());
        form.product = Some(many.product.clone());
        Ok(form)
    }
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

    const TRELLIS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/recipes/trellis2-512/recipe.ini");
    const HUNYUAN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/recipes/hunyuan3d-21/recipe.ini");

    const BATCH: &str = "[recipe]\nkind = batch\nname = demo\nmodel_id = demo\ncheckpoint = owner/model\n\
        revision = 0123456789abcdef0123456789abcdef01234567\n[batch]\nentry = run.py\ninputs = source.png\n\
        outputs = candidate.glb, result.json\nmin_vram_gb = 16\naccelerators = L4, T4\nlicence = MIT\n\
        licence_url = https://example.test/licence\noutput_use = releasable\ngated =\n";

    #[test]
    fn a_batch_recipe_states_what_it_takes_and_its_one_product() {
        let stated = |takes: &str, product: &str| {
            let mut text = BATCH.replace("inputs = source.png", "inputs = source.png, coarse.glb, weights.tar");
            for (key, value) in [("takes", takes), ("product", product)] {
                if !value.is_empty() {
                    text = text.replace("gated =", &format!("{key} = {value}\ngated ="));
                }
            }
            parse_batch(&text)
        };
        // Neither is required: a recipe that says nothing has no ports.
        let silent = stated("", "").unwrap();
        assert!(silent.takes.is_empty() && silent.product.is_none());
        assert_eq!(silent.summary()["takes"], json!([]));
        assert_eq!(silent.summary()["product"], Value::Null);

        let recipe = stated("image source.png, mesh coarse.glb", "mesh candidate.glb").unwrap();
        let summary = recipe.summary();
        assert_eq!(
            summary["takes"],
            json!([{"kind": "image", "file": "source.png"}, {"kind": "mesh", "file": "coarse.glb"}])
        );
        assert_eq!(summary["product"], json!({"kind": "mesh", "file": "candidate.glb"}));

        for (takes, product, expected) in [
            ("picture source.png", "", "not one of image, mesh"),
            ("image other.png", "", "not one of the recipe's `inputs`"),
            ("image", "", "written `kind file`"),
            ("image source.png extra", "", "written `kind file`"),
            ("image source.png, image source.png", "", "twice"),
            (" ", "", "at least one input"),
            ("", "mesh other.glb", "not one of the recipe's `outputs`"),
            ("", "model candidate.glb", "not one of mesh, rig"),
            ("", "mesh candidate.glb, mesh result.json", "names one output"),
            ("", " ", "names one output"),
            // The BATCH recipe produces an object-mesh, whose product is a mesh.
            ("", "splat candidate.glb", "produces object-mesh"),
        ] {
            let error = stated(takes, product).unwrap_err().to_string();
            assert!(error.contains(expected), "{takes} / {product}: {error}");
        }
        for produces in PRODUCES {
            assert!(PRODUCT_KINDS.contains(&product_kind(produces)), "{produces}");
        }
    }

    #[test]
    fn every_shipped_batch_recipe_states_its_inputs_and_product_for_chaining() {
        let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("recipes");
        let mut ports = BTreeMap::new();
        for entry in fs::read_dir(&folder).unwrap() {
            let file = entry.unwrap().path().join("recipe.ini");
            let Ok(text) = fs::read_to_string(&file) else { continue };
            if !text.contains("kind = batch") {
                continue;
            }
            let recipe = parse_batch(&text).unwrap_or_else(|error| panic!("{}: {error:#}", file.display()));
            assert!(!recipe.takes.is_empty(), "{} states no `takes`", recipe.name);
            let product = recipe
                .product
                .clone()
                .unwrap_or_else(|| panic!("{} states no `product`", recipe.name));
            let takes: Vec<String> = recipe
                .takes
                .iter()
                .map(|port| format!("{} {}", port.kind, port.file))
                .collect();
            ports.insert(
                recipe.name.clone(),
                format!("{} -> {} {}", takes.join(", "), product.kind, product.file),
            );
        }
        // The chain the retopology and rigging recipes were written for:
        // each step's input is the kind of thing the step before hands on.
        assert_eq!(ports["trellis2-512"], "image source.png -> mesh candidate.glb");
        assert_eq!(ports["meshanything"], "mesh mesh.glb -> mesh retopo.glb");
        assert_eq!(ports["unirig"], "mesh mesh.glb -> rig rigged.glb");
        assert_eq!(
            ports["hi3d-refine"],
            "image source.png, mesh coarse.glb -> mesh refined.glb"
        );
        assert_eq!(ports["momask"], "prompt prompt.txt -> motion motion.bvh");
        assert_eq!(ports["gvhmr"], "video video.mp4 -> motion motion.pt");
    }

    #[test]
    fn a_batch_recipe_needs_no_port_context_or_tokenizer() {
        let recipe = parse_batch(BATCH).unwrap();
        assert_eq!(recipe.entry, "run.py");
        assert_eq!(recipe.inputs, ["source.png"]);
        assert_eq!(recipe.outputs, ["candidate.glb", "result.json"]);
        assert_eq!(recipe.min_vram_gb, 16);
        assert_eq!(recipe.accelerators, ["L4", "T4"]);
        assert_eq!(
            (recipe.licence.as_str(), recipe.output_use.as_str()),
            ("MIT", "releasable")
        );
        assert!(recipe.gated.is_empty() && !recipe.private() && !recipe.highmem);
        assert_eq!(recipe.output_folder(), "out");
        let summary = recipe.summary();
        assert_eq!(summary["kind"], "batch");
        assert_eq!(summary["licence_url"], "https://example.test/licence");
        assert_eq!(summary["unverified"], json!([]));
        assert_eq!(summary["produces"], "object-mesh");
        assert_eq!(summary["restriction"], "");
    }

    /// RunPod hints are optional: none means any GPU with the memory, and
    /// the default disk.
    #[test]
    fn a_batch_recipe_may_name_its_runpod_gpus_and_disk() {
        let recipe = parse_batch(BATCH).unwrap();
        assert!(recipe.runpod_gpus.is_empty() && recipe.runpod_disk_gb.is_none());
        let hints = "runpod_gpus = NVIDIA RTX A5000, NVIDIA L4\nrunpod_disk_gb = 120\n";
        let hinted = parse_batch(&(BATCH.to_string() + hints)).unwrap();
        assert_eq!(hinted.runpod_gpus, ["NVIDIA RTX A5000", "NVIDIA L4"]);
        assert_eq!(hinted.runpod_disk_gb, Some(120));
        // And where its pinned build's list of GPU architectures ends.
        assert!(recipe.max_cuda_capability.is_none() && recipe.summary()["max_cuda_capability"].is_null());
        let limited = parse_batch(&(BATCH.to_string() + "max_cuda_capability = 9.0\n")).unwrap();
        assert_eq!(limited.max_cuda_capability, Some(90));
        assert_eq!(limited.summary()["max_cuda_capability"], "9.0");
        let error = parse_batch(&(BATCH.to_string() + "max_cuda_capability = cu124\n")).unwrap_err();
        assert!(error.to_string().contains("such as 9.0"), "{error}");
        assert!(!hinted.graphics);
        assert!(
            parse_batch(&(BATCH.to_string() + "graphics = true\n"))
                .unwrap()
                .graphics
        );
        assert!(parse_batch(&(BATCH.to_string() + "runpod_disk_gb = 5\n")).is_err());
        // A prebuilt image is stated by digest, and by nothing less.
        assert!(recipe.runpod_image.is_none() && recipe.summary()["runpod_image"].is_null());
        let image = format!("ghcr.io/example/env-trellis@sha256:{}", "a".repeat(64));
        let stated = parse_batch(&format!("{BATCH}runpod_image = {image}\n")).unwrap();
        assert_eq!(stated.runpod_image.as_deref(), Some(image.as_str()));
        assert_eq!(stated.summary()["runpod_image"], image.as_str());
        let tagged = format!("ghcr.io/example/env:abc1234@sha256:{}", "0".repeat(64));
        assert!(parse_batch(&format!("{BATCH}runpod_image = {tagged}\n")).is_ok());
        for floating in [
            "ghcr.io/example/env:latest".to_string(),
            "ghcr.io/example/env".to_string(),
            format!("ghcr.io/example/env@sha256:{}", "a".repeat(63)),
            format!("ghcr.io/example/env@sha256:{}", "A".repeat(64)),
            format!("env@sha256:{}", "a".repeat(64)),
            format!("ghcr.io/example/env @sha256:{}", "a".repeat(64)),
        ] {
            let error = parse_batch(&format!("{BATCH}runpod_image = {floating}\n")).unwrap_err();
            assert!(error.to_string().contains("pinned by digest"), "{floating}: {error}");
        }
    }

    /// Only a JSON file the recipe already takes may name inputs kept
    /// under other prefixes, and the launcher is told which one.
    #[test]
    fn a_batch_recipe_may_name_the_input_that_lists_shared_files() {
        let plain = parse_batch(BATCH).unwrap();
        assert!(plain.shared_from.is_none() && plain.summary()["shared_from"].is_null());
        let two = BATCH.replace("inputs = source.png", "inputs = source.png, run.json");
        let shared = parse_batch(&(two.clone() + "shared_from = run.json\n")).unwrap();
        assert_eq!(shared.summary()["shared_from"], "run.json");
        for bad in ["other.json", "source.png"] {
            let error = parse_batch(&format!("{two}shared_from = {bad}\n")).unwrap_err();
            assert!(
                error.to_string().contains("`shared_from` is one of `inputs`"),
                "{error}"
            );
        }
    }

    /// The many-items form stands in for the single one: the archive for
    /// the one input of its kind, the archive of products for the product.
    #[test]
    fn a_batch_recipe_may_state_a_many_items_form() {
        let single = BATCH.replace(
            "gated =",
            "takes = image source.png\nproduct = mesh candidate.glb\ngated =",
        );
        let plain = parse_batch(&single).unwrap();
        assert!(plain.many.is_none() && plain.summary()["many"].is_null());
        assert!(
            plain
                .many_form()
                .unwrap_err()
                .to_string()
                .contains("no many-items form")
        );
        let with = |takes: &str, product: &str| {
            let mut text = single.clone();
            for (key, value) in [("many_takes", takes), ("many_product", product)] {
                if !value.is_empty() {
                    text += &format!("{key} = {value}\n");
                }
            }
            parse_batch(&text)
        };
        let recipe = with("image items.tar", "mesh meshes.tar").unwrap();
        assert_eq!(
            recipe.summary()["many"],
            json!({"takes": {"kind": "image", "file": "items.tar", "replaces": "source.png"},
                   "product": {"kind": "mesh", "file": "meshes.tar", "of": "candidate.glb"}})
        );
        // The single form is what it was.
        assert_eq!(recipe.inputs, ["source.png"]);
        assert_eq!(recipe.product.as_ref().unwrap().file, "candidate.glb");
        let form = recipe.many_form().unwrap();
        assert_eq!(form.inputs, ["items.tar"]);
        assert_eq!(form.takes[0].summary(), json!({"kind": "image", "file": "items.tar"}));
        assert_eq!(
            form.product.as_ref().unwrap().summary(),
            json!({"kind": "mesh", "file": "meshes.tar"})
        );
        for (takes, product, expected) in [
            ("image items.tar", "", "states both"),
            ("", "mesh meshes.tar", "states both"),
            ("image items.zip", "mesh meshes.tar", "ending in .tar"),
            ("image ../items.tar", "mesh meshes.tar", "ending in .tar"),
            ("image in/items.tar", "mesh meshes.tar", "ending in .tar"),
            ("image", "mesh meshes.tar", "written `kind file.tar`"),
            ("mesh items.tar", "mesh meshes.tar", "exactly one input of that kind"),
            (
                "image items.tar",
                "rig rigs.tar",
                "of the kind the recipe's `product` is",
            ),
            ("image items.tar", "mesh items.tar", "two archives"),
        ] {
            let error = with(takes, product).unwrap_err().to_string();
            assert!(error.contains(expected), "{takes} / {product}: {error}");
        }
        let taken = single.replace("inputs = source.png", "inputs = source.png, items.tar");
        let error =
            parse_batch(&(taken + "many_takes = image items.tar\nmany_product = mesh meshes.tar\n")).unwrap_err();
        assert!(error.to_string().contains("already reads or writes"), "{error}");
        let private = single.replace(
            "output_use = releasable",
            "output_use = private-study\nrestriction = Study only.",
        );
        let error =
            parse_batch(&(private + "many_takes = image items.tar\nmany_product = mesh meshes.tar\n")).unwrap_err();
        assert!(error.to_string().contains("private-study"), "{error}");
    }

    #[test]
    fn a_restricted_recipe_names_its_restriction_and_only_private_study_is_quarantined() {
        let restricted = |output_use: &str, restriction: &str| {
            let mut text = BATCH.replace("output_use = releasable", &format!("output_use = {output_use}"));
            if !restriction.is_empty() {
                text += &format!("restriction = {restriction}\n");
            }
            parse_batch(&text)
        };
        let accepted = restricted("owner-accepted", "A dependency is non-commercial.").unwrap();
        assert_eq!(accepted.restriction, "A dependency is non-commercial.");
        assert!(!accepted.private());
        assert_eq!(accepted.output_folder(), "out");
        let summary = accepted.summary();
        assert_eq!(summary["output_use"], "owner-accepted");
        assert_eq!(summary["restriction"], "A dependency is non-commercial.");
        let private = restricted("private-study", "Outputs may not leave the study.").unwrap();
        assert!(private.private());
        assert_eq!(private.output_folder(), PRIVATE_MARK);
        // Accepting a restriction means saying which one.
        for output_use in ["owner-accepted", "private-study"] {
            let error = restricted(output_use, "").unwrap_err().to_string();
            assert!(error.contains("`restriction`"), "{output_use}: {error}");
        }
        let error = restricted("releasable", "Something.").unwrap_err().to_string();
        assert!(error.contains("releasable recipe has no `restriction`"), "{error}");
        // What a recipe makes is one of a known few, a mesh unless said.
        let splat = parse_batch(&(BATCH.to_string() + "produces = splat\n")).unwrap();
        assert_eq!(splat.produces, "splat");
        let retopology = parse_batch(&(BATCH.to_string() + "produces = retopology\n")).unwrap();
        assert_eq!(retopology.summary()["produces"], "retopology");
        let error = parse_batch(&(BATCH.to_string() + "produces = sculpture\n"))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("object-mesh, refiner, retopology, splat, scene, hair, hands, rig, motion"),
            "{error}"
        );
    }

    #[test]
    fn a_batch_recipe_states_its_script_files_memory_licence_and_use() {
        let without = |line_start: &str| -> String {
            BATCH
                .lines()
                .filter(|l| !l.starts_with(line_start))
                .collect::<Vec<_>>()
                .join("\n")
        };
        for key in [
            "entry",
            "inputs",
            "outputs",
            "min_vram_gb",
            "accelerators",
            "licence",
            "licence_url",
            "output_use",
            "gated",
            "checkpoint",
            "revision",
        ] {
            let error = parse_batch(&without(&format!("{key} ="))).unwrap_err().to_string();
            assert!(error.contains(&format!("`{key}`")), "{key}: {error}");
        }
        for (from, to, says) in [
            (
                "output_use = releasable",
                "output_use = commercial",
                "releasable, owner-accepted, private-study",
            ),
            ("accelerators = L4, T4", "accelerators = L4, unknown", "A100, L4, T4"),
            ("accelerators = L4, T4", "accelerators =", "A100, L4, T4"),
            ("entry = run.py", "entry = ../run.py", "plain names"),
            ("inputs = source.png", "inputs = /etc/passwd", "plain names"),
            ("outputs = candidate.glb, result.json", "outputs =", "at least one"),
            ("min_vram_gb = 16", "min_vram_gb = lots", "number"),
            ("licence_url = https://", "licence_url = ftp://", "https"),
            ("gated =", "gated = not-a-repository", "owner/name"),
            (
                "revision = 0123456789abcdef0123456789abcdef01234567",
                "revision = main",
                "full commit",
            ),
            ("checkpoint = owner/model", "checkpoint = model", "owner/name"),
            ("kind = batch", "kind = batch\nport = 8000", "serves nothing"),
            ("[batch]", "[tokenizer]\n[batch]", "not [tokenizer]"),
        ] {
            assert!(BATCH.contains(from), "{from}");
            let error = parse_batch(&BATCH.replace(from, to)).unwrap_err().to_string();
            assert!(error.contains(says), "{to}: {error}");
        }
        // One folder up is allowed for a script shared between recipes.
        assert!(parse_batch(&BATCH.replace("entry = run.py", "entry = run.py\nsupport = ../common/lib.py")).is_ok());
        assert!(parse_batch(&BATCH.replace("entry = run.py", "entry = run.py\nsupport = ../../lib.py")).is_err());
    }

    #[test]
    fn a_fetch_line_names_a_pinned_file_and_anything_looser_is_refused() {
        const REVISION: &str = "0123456789abcdef0123456789abcdef01234567";
        let sha = "a".repeat(64);
        let blob = "b".repeat(40);
        let batch = BATCH.replace("inputs = source.png", "inputs = source.png, w/model.bin, w/config.json");
        let with = |lines: &str| parse_batch(&format!("{batch}[fetch]\n{lines}\n"));
        let recipe = with(&format!(
            "w/model.bin = owner/model.v2 {REVISION} sub/model.bin sha256:{sha}\n\
             w/config.json = Owner-1/m_x {REVISION} config.json blob:{blob} sha256:{sha}"
        ))
        .unwrap();
        assert_eq!(
            recipe.fetch,
            [
                Fetch {
                    input: "w/config.json".into(),
                    repo: "Owner-1/m_x".into(),
                    revision: REVISION.into(),
                    path: "config.json".into(),
                    sha256: Some(sha.clone()),
                    blob: Some(blob.clone()),
                },
                Fetch {
                    input: "w/model.bin".into(),
                    repo: "owner/model.v2".into(),
                    revision: REVISION.into(),
                    path: "sub/model.bin".into(),
                    sha256: Some(sha.clone()),
                    blob: None,
                },
            ]
        );
        let summary = recipe.summary();
        assert_eq!(summary["fetch"][1]["path"], "sub/model.bin");
        assert_eq!(summary["fetch"][1]["sha256"], sha.as_str());
        assert!(summary["fetch"][1]["blob"].is_null());
        // No section, or an empty one, is a recipe whose inputs are staged by hand.
        assert!(parse_batch(BATCH).unwrap().fetch.is_empty());
        assert!(with("").unwrap().fetch.is_empty());
        let pin = format!("sha256:{sha}");
        for (line, why) in [
            (format!("w/model.bin = owner/model main model.bin {pin}"), "full commit"),
            (
                format!("w/model.bin = owner/model {} model.bin {pin}", &REVISION[..39]),
                "full commit",
            ),
            (
                format!("w/model.bin = owner/model {} model.bin {pin}", REVISION.to_uppercase()),
                "full commit",
            ),
            (
                format!("w/model.bin = owner/model {REVISION} ../model.bin {pin}"),
                "without `..`",
            ),
            (
                format!("w/model.bin = owner/model {REVISION} a/../model.bin {pin}"),
                "without `..`",
            ),
            (
                format!("w/model.bin = owner/model {REVISION} /model.bin {pin}"),
                "leading `/`",
            ),
            (
                format!("w/model.bin = owner/model {REVISION} a\\model.bin {pin}"),
                "backslash",
            ),
            (format!("w/model.bin = owner/model {REVISION} model.bin"), "has no pin"),
            (
                format!("w/model.bin = owner/model {REVISION} model.bin sha256:{}", &sha[..63]),
                "a pin is",
            ),
            (
                format!("w/model.bin = owner/model {REVISION} model.bin md5:{blob}"),
                "a pin is",
            ),
            (
                format!("w/model.bin = owner/model {REVISION} model.bin {pin} {pin}"),
                "twice",
            ),
            (
                format!("w/model.bin = owner/model {REVISION}"),
                "repository revision path pin",
            ),
            (
                format!("other.bin = owner/model {REVISION} model.bin {pin}"),
                "not one of [batch] `inputs`",
            ),
            (format!("w/model.bin = model {REVISION} model.bin {pin}"), "owner/name"),
            (
                format!("w/model.bin = owner/model/extra {REVISION} model.bin {pin}"),
                "owner/name",
            ),
            (
                format!("w/model.bin = ../model {REVISION} model.bin {pin}"),
                "owner/name",
            ),
            (
                format!("w/model.bin = owner/.model {REVISION} model.bin {pin}"),
                "owner/name",
            ),
            (
                format!("w/model.bin = owner/mo?del {REVISION} model.bin {pin}"),
                "owner/name",
            ),
            (
                format!("w/model.bin = https://huggingface.co/owner/model {REVISION} model.bin {pin}"),
                "owner/name",
            ),
            (
                "w/model.bin = UNVERIFIED: nobody has pinned this snapshot".to_string(),
                "UNVERIFIED",
            ),
            (
                format!("w/model.bin = owner/model UNVERIFIED model.bin {pin}"),
                "UNVERIFIED",
            ),
            (
                format!("w/model.bin = owner/model {REVISION} model.bin UNVERIFIED:sha"),
                "UNVERIFIED",
            ),
        ] {
            let error = with(&line).unwrap_err().to_string();
            assert!(error.contains(why), "{line}: {error}");
            assert!(error.starts_with("[fetch] `") && !error.contains('\n'), "{error}");
        }
    }

    /// The recipes whose gated files are all pinned declare them; the rest
    /// still leave their gated snapshots to the person. The retopology
    /// recipes declare public weights the same way, and have their own test.
    #[test]
    fn only_recipes_with_every_pin_verified_declare_files_to_fetch() {
        let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("recipes");
        let mut declaring = Vec::new();
        for entry in fs::read_dir(&folder).unwrap() {
            let file = entry.unwrap().path().join("recipe.ini");
            let Ok((recipe, _)) = load_batch(file.to_str().unwrap()) else {
                continue;
            };
            if recipe.fetch.is_empty() {
                continue;
            }
            declaring.push(recipe.name.clone());
            if recipe.produces == "retopology" {
                continue;
            }
            // A gated video model is its own files, every one from the
            // repository and commit the recipe names as its checkpoint.
            if recipe.produces == "video" {
                for file in &recipe.fetch {
                    assert_eq!(file.repo, recipe.checkpoint, "{}", recipe.name);
                    assert_eq!(file.revision, recipe.revision, "{}", recipe.name);
                    assert!(recipe.gated.contains(&file.repo), "{}", recipe.name);
                    assert!(file.sha256.is_some(), "{}", recipe.name);
                }
                continue;
            }
            // Stable Audio's gated weights are its own checkpoint, pinned
            // the same way; the recipe's own tests hold each file.
            if recipe.name == "stable-audio-3" {
                assert!(
                    recipe
                        .fetch
                        .iter()
                        .all(|f| f.repo == recipe.checkpoint && f.revision == recipe.revision)
                );
                assert!(recipe.gated.contains(&recipe.checkpoint) && recipe.gated.len() == 1);
                continue;
            }
            // The three DINOv3 files, from the repository and commit the
            // recipe already pins by name.
            let inputs: Vec<&str> = recipe.fetch.iter().map(|f| f.input.as_str()).collect();
            assert_eq!(
                inputs,
                [
                    "dino/config.json",
                    "dino/model.safetensors",
                    "dino/preprocessor_config.json"
                ],
                "{}",
                recipe.name
            );
            for file in &recipe.fetch {
                assert_eq!(file.repo, recipe.pins["dino_repo"], "{}", recipe.name);
                assert_eq!(file.revision, recipe.pins["dino"], "{}", recipe.name);
                assert!(recipe.gated.contains(&file.repo), "{}", recipe.name);
                assert_eq!(file.input, format!("dino/{}", file.path));
                // Large files by SHA-256, small ones by Git blob id.
                assert_eq!(file.sha256.is_some(), file.path == "model.safetensors");
                assert_eq!(file.blob.is_some(), file.path != "model.safetensors");
            }
        }
        declaring.sort();
        assert_eq!(
            declaring,
            [
                "bpt",
                "ltx25-i2v",
                "meshanything",
                "meshanything-v2",
                "pixal3d",
                "stable-audio-3",
                "trellis2-512"
            ]
        );
    }

    #[test]
    fn each_kind_of_recipe_is_refused_by_the_other_kinds_operations() {
        // Whatever loads a recipe to serve it refuses a batch one, in a line.
        for path in [TRELLIS, HUNYUAN] {
            let error = format!("{:#}", load(path).unwrap_err());
            assert!(
                error.contains("is a batch recipe") && error.contains("serves no endpoint"),
                "{error}"
            );
            assert!(!error.contains('\n'), "{error}");
        }
        assert!(
            parse(BATCH)
                .unwrap_err()
                .to_string()
                .contains("recipe `demo` is a batch recipe")
        );
        // And a batch run refuses a recipe that serves.
        let endpoint = include_str!("../recipes/qwen4-35b-a3b/recipe.ini");
        let error = parse_batch(endpoint).unwrap_err().to_string();
        assert_eq!(
            error,
            "recipe `qwen4-35b-a3b` serves an endpoint: deploy it, it is not a batch recipe"
        );
        assert!(parse(&endpoint.replace("[recipe]", "[recipe]\nkind = endpoint")).is_ok());
        let error = parse(&endpoint.replace("[recipe]", "[recipe]\nkind = job"))
            .unwrap_err()
            .to_string();
        assert!(error.contains("endpoint or batch"), "{error}");
        assert!(
            load_batch("no-such-recipe")
                .unwrap_err()
                .to_string()
                .contains("recipe.ini")
        );
    }

    #[test]
    fn the_shipped_batch_recipes_are_pinned_restricted_and_not_built_in() {
        for (path, name, gated) in [
            (
                TRELLIS,
                "trellis2-512",
                &["facebook/dinov3-vitl16-pretrain-lvd1689m", "briaai/RMBG-2.0"][..],
            ),
            (HUNYUAN, "hunyuan3d-21", &[][..]),
        ] {
            let (recipe, scripts) = load_batch(path).unwrap();
            assert_eq!(recipe.name, name);
            // Neither has run for real, so neither is compiled in.
            assert!(!built_in_names().contains(&name));
            assert!(load(name).is_err());
            // Both carry a restriction the owner accepted: said in a
            // sentence, not enforced by renaming.
            assert_eq!(recipe.output_use, "owner-accepted", "{name}");
            assert!(!recipe.private() && recipe.output_folder() == "out", "{name}");
            assert!(
                recipe.restriction.len() > 40 && recipe.restriction.ends_with('.'),
                "{name}"
            );
            assert_eq!(recipe.produces, "object-mesh", "{name}");
            assert_eq!(recipe.gated, gated, "{name}");
            assert!(recipe.licence_url.starts_with("https://github.com/"), "{name}");
            assert!(
                full_commit(&recipe.revision) && full_commit(&recipe.pins["code"]),
                "{name}"
            );
            assert!(recipe.outputs.iter().any(|o| o == "result.json"), "{name}");
            // What nobody has measured is said, not guessed.
            let unverified = recipe.unverified();
            assert!(unverified.iter().any(|k| k == "runtime"), "{name}: {unverified:?}");
            assert!(recipe.pins.values().all(|v| !v.is_empty()), "{name}");
            let names: Vec<&str> = scripts.iter().map(|(n, _)| n.as_str()).collect();
            // Each also carries the helpers that build its own Python environment.
            let expected: &[&str] = if name == "trellis2-512" {
                &[
                    "run.py",
                    "stages.py",
                    "pinned_env.py",
                    "trellis_env.py",
                    "many.py",
                    "prebuilt.py",
                    "mesh_pieces.py",
                ]
            } else {
                &["run.py", "stages.py", "batch.py", "py_env.py", "hunyuan_shape.py"]
            };
            assert_eq!(names, expected, "{name}");
            assert!(scripts[1].1.contains(PRIVATE_MARK), "the shared stages know the mark");
        }
        let (trellis, _) = load_batch(TRELLIS).unwrap();
        for word in ["RMBG-2.0", "CC BY-NC", "nvdiffrast", "nvdiffrec", "non-commercial"] {
            assert!(trellis.restriction.contains(word), "{word}");
        }
        assert_eq!(trellis.checkpoint, "microsoft/TRELLIS.2-4B");
        assert_eq!(trellis.revision, "af44b45f2e35a493886929c6d786e563ec68364d");
        assert_eq!(trellis.min_vram_gb, 24);
        assert_eq!(trellis.accelerators, ["A100", "L4"]);
        assert_eq!(trellis.params["background"], "alpha-only");
        let (hunyuan, _) = load_batch(HUNYUAN).unwrap();
        for word in ["European Union", "United Kingdom", "South Korea", "improve"] {
            assert!(hunyuan.restriction.contains(word), "{word}");
        }
        assert_eq!(hunyuan.revision, "0b94677654c57bb9a6b6845cd7b704ccf551d327");
        assert_eq!(hunyuan.params["eligible_territory"], "unconfirmed");
    }

    /// The mesh-retopology recipes take another recipe's GLB. Their code
    /// commits and weights were read upstream, so each names the files
    /// modelpnt stages for it; the one without released weights names none.
    #[test]
    fn the_retopology_recipes_take_a_mesh_and_pin_their_code_and_weights() {
        let shared = [
            "run.py",
            "stages.py",
            "batch.py",
            "pinned_env.py",
            "retopo.py",
            "mesh_tidy.py",
        ];
        for (name, weights, word) in [
            ("meshanything", 1, "S-Lab License 1.0"),
            ("meshanything-v2", 2, "S-Lab License 1.0"),
            ("bpt", 1, "Tencent Hunyuan 3D 2.0 Community License"),
            ("edgerunner", 0, "NVIDIA Source Code License"),
        ] {
            let path = format!("{}/recipes/{name}/recipe.ini", env!("CARGO_MANIFEST_DIR"));
            let (recipe, scripts) = load_batch(&path).unwrap_or_else(|e| panic!("{name}: {e:#}"));
            assert_eq!(recipe.produces, "retopology", "{name}");
            assert_eq!(recipe.inputs[0], "mesh.glb", "{name}");
            assert_eq!(recipe.output_use, "owner-accepted", "{name}");
            assert!(recipe.restriction.contains(word), "{name}: {word}");
            assert!(recipe.gated.is_empty(), "{name}");
            assert!(full_commit(&recipe.pins["code"]), "{name}: code");
            assert!(
                recipe.licence_url.contains(&recipe.pins["code"]),
                "{name}: the licence was read at the pinned commit"
            );
            // The weights come from the recipe's own repository at its revision.
            let own: Vec<&Fetch> = recipe.fetch.iter().filter(|f| f.repo == recipe.checkpoint).collect();
            assert_eq!(own.len(), weights, "{name}");
            assert!(own.iter().all(|f| f.revision == recipe.revision), "{name}");
            assert_eq!(own.iter().any(|f| f.sha256.is_some()), weights > 0, "{name}");
            let names: Vec<&str> = scripts.iter().map(|(n, _)| n.as_str()).collect();
            let expected = if weights > 0 { &shared[..] } else { &shared[..3] };
            assert_eq!(names, expected, "{name}");
        }
    }

    /// Every batch recipe in the repository, by folder name. A recipe that
    /// stops parsing fails here, not on a rented GPU.
    #[test]
    fn every_shipped_batch_recipe_parses_and_states_its_pin_licence_use_and_product() {
        let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("recipes");
        let mut seen = Vec::new();
        for entry in fs::read_dir(&folder).unwrap() {
            let file = entry.unwrap().path().join("recipe.ini");
            let Ok(text) = fs::read_to_string(&file) else {
                continue;
            };
            if !is_batch(&sections(&text).unwrap()).unwrap() {
                continue;
            }
            let name = file
                .parent()
                .unwrap()
                .file_name()
                .unwrap()
                .to_string_lossy()
                .to_string();
            // load_batch also reads the entry and support scripts it names.
            let (recipe, scripts) = load_batch(file.to_str().unwrap()).unwrap_or_else(|e| panic!("{name}: {e:#}"));
            assert_eq!(recipe.name, name, "a batch recipe is named after its folder");
            // A torch wheel built for CUDA older than 12.8 has no kernels for
            // the cards after Hopper (CUDA 12.8 is the first that can build
            // for them): a recipe that pins one must say where its build
            // stops, or a run of it lands on a card it fails on.
            let index = recipe.pins.get("torch_index").map(String::as_str).unwrap_or_default();
            let cuda = index
                .rsplit_once("/cu")
                .and_then(|(_, digits)| digits.parse::<u32>().ok());
            if cuda.is_some_and(|cuda| cuda < 128) {
                let limit = recipe.max_cuda_capability;
                assert!(
                    limit.is_some_and(|limit| limit <= 90),
                    "{name} pins {index}: say `[batch] max_cuda_capability = 9.0` (or lower)"
                );
            }
            if recipe.produces == "playtest" {
                assert_eq!(
                    (recipe.checkpoint.as_str(), recipe.revision.as_str()),
                    (NO_MODEL, NO_MODEL),
                    "{name}"
                );
            } else {
                assert!(full_commit(&recipe.revision), "{name}: revision");
                assert!(repository(&recipe.checkpoint), "{name}: checkpoint");
            }
            assert!(
                !recipe.licence.is_empty() && !recipe.licence.contains(UNVERIFIED),
                "{name}: licence"
            );
            assert!(recipe.licence_url.starts_with("https://"), "{name}: licence_url");
            assert!(OUTPUT_USES.contains(&recipe.output_use.as_str()), "{name}: output_use");
            if recipe.output_use == "releasable" {
                assert!(
                    recipe.restriction.is_empty(),
                    "{name}: a releasable recipe has no restriction"
                );
            } else {
                assert!(
                    recipe.restriction.len() > 40 && recipe.restriction.ends_with('.'),
                    "{name}: restriction is a sentence"
                );
            }
            assert!(PRODUCES.contains(&recipe.produces.as_str()), "{name}: produces");
            assert!(recipe.outputs.iter().any(|o| o == "result.json"), "{name}: result.json");
            assert!(
                scripts.iter().any(|(script, _)| script == "stages.py"),
                "{name}: stages.py"
            );
            // None has run for real: none is compiled in, and each says
            // what nobody has measured.
            assert!(!built_in_names().contains(&name.as_str()), "{name}");
            assert!(recipe.unverified().iter().any(|k| k == "runtime"), "{name}: runtime");
            assert!(recipe.pins.values().all(|v| !v.is_empty()), "{name}: an empty pin");
            // A code pin is a full commit or says plainly that it is not one yet.
            let code = &recipe.pins["code"];
            assert!(full_commit(code) || code.starts_with(UNVERIFIED), "{name}: code");
            seen.push(name);
        }
        seen.sort();
        assert_eq!(
            seen,
            [
                "ace-music-v1-flash",
                "anytop",
                "blip-3d",
                "bpt",
                "direct3d-v3",
                "dust-research",
                "edgerunner",
                "flito",
                "grog3d",
                "gvhmr",
                "h3-image-to-splat",
                "hairdeck",
                "headless-app",
                "hi3d-refine",
                "hunyuan3d-2",
                "hunyuan3d-21",
                "hunyuanvideo-15-i2v",
                "hy-motion-1",
                "idol",
                "lingbot-map",
                "ltx2-i2v",
                "ltx25-i2v",
                "mdm",
                "meshanything",
                "meshanything-v2",
                "minimax-h3-i2v",
                "mirohand",
                "momask",
                "moss-soundeffect-v2",
                "obs-splat",
                "pixal3d",
                "puppeteer",
                "puppeteer-anim",
                "skintokens",
                "stable-audio-3",
                "stable-fast-3d",
                "stable-point-aware-3d",
                "trellis2-512",
                "unirig",
                "vggt",
                "wan22-i2v-a14b",
                "wan22-ti2v-5b",
                "wham",
            ]
        );
    }

    /// A playtest runs the caller's program, so it pins no model and says
    /// so; any other recipe that leaves its model out is refused.
    #[test]
    fn a_playtest_takes_an_app_and_states_it_has_no_model() {
        let playtest = BATCH
            .replace("checkpoint = owner/model", "checkpoint = none")
            .replace("revision = 0123456789abcdef0123456789abcdef01234567", "revision = none")
            .replace("inputs = source.png", "inputs = app.tar.gz, run.json")
            .replace("outputs = candidate.glb", "outputs = report.json")
            .replace(
                "gated =",
                "produces = playtest\ntakes = app app.tar.gz, config run.json\nproduct = report report.json\ngated =",
            );
        let recipe = parse_batch(&playtest).unwrap();
        assert_eq!((recipe.checkpoint.as_str(), recipe.revision.as_str()), ("none", "none"));
        assert_eq!(recipe.takes[0].kind, "app");
        assert_eq!(recipe.product.unwrap().kind, "report");
        // A model half-named, or a model recipe without one, is still refused.
        let half = playtest.replace("revision = none", "revision = 0123456789abcdef0123456789abcdef01234567");
        assert!(parse_batch(&half).unwrap_err().to_string().contains("has no model"));
        let unpinned = BATCH.replace("checkpoint = owner/model", "checkpoint = none");
        assert!(
            parse_batch(&unpinned)
                .unwrap_err()
                .to_string()
                .contains("Hugging Face repository")
        );
        // A report is no mesh: an object-mesh recipe cannot claim one.
        let wrong = BATCH.replace("gated =", "product = report result.json\ngated =");
        assert!(
            parse_batch(&wrong)
                .unwrap_err()
                .to_string()
                .contains("produces object-mesh")
        );
    }

    /// A rig and a motion are not meshes: a pipeline that chains recipes
    /// has to be able to tell them apart from the recipe alone.
    #[test]
    fn rigging_and_motion_recipes_say_what_they_make() {
        for produces in ["rig", "motion"] {
            let recipe = parse_batch(&format!("{BATCH}produces = {produces}\n")).unwrap();
            assert_eq!(recipe.produces, produces);
            assert_eq!(recipe.summary()["produces"], produces);
        }
        let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("recipes");
        for (name, produces) in [
            ("unirig", "rig"),
            ("skintokens", "rig"),
            ("puppeteer", "rig"),
            ("hy-motion-1", "motion"),
            ("momask", "motion"),
            ("mdm", "motion"),
            ("gvhmr", "motion"),
            ("wham", "motion"),
            ("puppeteer-anim", "motion"),
        ] {
            let file = folder.join(name).join("recipe.ini");
            let (recipe, _) = load_batch(file.to_str().unwrap()).unwrap();
            assert_eq!(recipe.produces, produces, "{name}");
            // Public or caller-staged weights only: nothing gated, nothing fetched with a key.
            assert!(recipe.gated.is_empty() && recipe.fetch.is_empty(), "{name}");
            // A body model is the caller's own input, never an output.
            assert!(
                recipe.outputs.iter().all(|o| !o.to_lowercase().contains("smpl")),
                "{name}"
            );
        }
    }

    /// A song is no clip: `audio` is its own kind, made by a recipe that
    /// says so, and nothing takes one as an input yet.
    #[test]
    fn an_audio_recipe_hands_on_a_sound_file_and_nothing_takes_one() {
        let song = BATCH
            .replace("inputs = source.png", "inputs = prompt.txt")
            .replace("outputs = candidate.glb", "outputs = song.flac")
            .replace(
                "gated =",
                "produces = audio\ntakes = prompt prompt.txt\nproduct = audio song.flac\ngated =",
            );
        let recipe = parse_batch(&song).unwrap();
        assert_eq!(recipe.produces, "audio");
        assert_eq!(product_kind("audio"), "audio");
        assert_eq!(
            recipe.summary()["product"],
            json!({"kind": "audio", "file": "song.flac"})
        );
        // The two statements still have to agree, in both directions.
        let clip = song.replace("product = audio song.flac", "product = video song.flac");
        assert!(parse_batch(&clip).unwrap_err().to_string().contains("produces audio"));
        let mesh = BATCH.replace("gated =", "product = audio candidate.glb\ngated =");
        assert!(
            parse_batch(&mesh)
                .unwrap_err()
                .to_string()
                .contains("produces object-mesh")
        );
        // No recipe takes a sound file as an input.
        assert!(!TAKES.contains(&"audio"));
        let fed = song.replace("takes = prompt prompt.txt", "takes = audio prompt.txt");
        assert!(parse_batch(&fed).unwrap_err().to_string().contains("not one of image"));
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

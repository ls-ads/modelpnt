//! Batch recipes on a RunPod Pod that ends itself.
//!
//! The same recipes, launcher and bucket layout as a detached Colab run
//! (`colab_jobs`), on the cheapest RunPod GPU with the memory the recipe
//! asks for. What differs is the lifetime: a Colab runtime waits for
//! `stop_colab`, a batch Pod is gone by its delete-by time whatever happens.
//!
//! `max_run_s` counts from the request and is a hard limit, held three ways:
//!
//! 1. The Pod's own command (its PID 1) waits for the launcher's release
//!    file or the delete-by time, then exits; the Pod was created to be
//!    terminated when that command exits. No credential is involved. The
//!    same command gives up when no run was started on the Pod by its
//!    start-by time, so a Pod nobody came back to does not idle to the limit.
//! 2. RunPod stops the Pod at the same time by its own clock (`stopAt`).
//! 3. Every later `batch` command terminates a Pod that is past its time.
//!
//! The launcher stops the workload a little earlier, so the last upload
//! fits inside the limit, and writes the release file once the outputs are
//! in the bucket. A storage token reaches the Pod on the standard input of
//! one SSH command: never in the Pod's environment, its command, the
//! provider's API, the ledger, a result or an error.
//!
//! That is why a Pod cannot start its own run: the token has to be handed
//! over by a call from this machine once the Pod answers. `run_batch` does
//! it when the Pod boots within the call's time; otherwise the run is
//! `booting` and the next `show_batch` does it. Ending needs no call: the
//! Pod ends itself, and a read only brings the ledger up to date.

use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::{
    colab_jobs::{self, LAUNCHER, REPORTED, STORAGE_TOKEN},
    cuda_capability, inputs, interrupt,
    ledger::{WorkingPod, now, rfc3339},
    ops::Ops,
    provider::{
        self, Instance, Provider,
        runpod::{BatchPod, GpuType, Runpod},
    },
    recipe::{self, BatchRecipe},
    storage, territory,
};

/// RunPod's own PyTorch image: public, with CUDA, Python, git, a compiler
/// and an SSH server. The tag and digest are the ones Docker Hub listed for
/// `runpod/pytorch` on 2026-12-18
/// (hub.docker.com/v2/repositories/runpod/pytorch/tags/1.0.2-cu1281-torch280-ubuntu2404);
/// the tag is the one RunPod's API reference uses in its own example.
pub const IMAGE: &str = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404@sha256:0a360022e8de4375af99430f84e8b38951acc397252163a37ceac7204d01be35";
/// What about that image nobody has seen work yet.
const IMAGE_NOTE: &str = "UNVERIFIED: no batch run has started on this image yet. That RunPod accepts a tag with a \
                          digest, that the image's /start.sh brings SSH up under the Pod's own command, and that the \
                          recipes build on it, are all unseen.";
/// Said of an image a recipe states for itself (`[batch] runpod_image`).
const PREBUILT_NOTE: &str = "the recipe's own prebuilt image, pinned by digest. Its install stage is skipped only \
                             when the image's marker names this recipe and exactly its current pins and the \
                             environment passes its check; otherwise the stage builds as on the base image. \
                             result.json says which happened under `image`. No weights are in the image.";
/// Where a prebuilt image keeps each recipe's built environment, by recipe
/// name. A run on such an image works in that folder, where the paths
/// inside the environment are the ones it was built with. The recipe's
/// image/Dockerfile builds there.
const PREBUILT_ROOT: &str = "/opt/modelpnt/prebuilt";
/// The shortest and longest a run may be given. (table: `max_run_s`)
pub const MIN_RUN_S: i64 = 600;
pub const MAX_RUN_S: i64 = 43_200;
/// Where runs live on the Pod's container disk, which ends with the Pod.
const RUN_ROOT: &str = "/root/modelpnt";
/// The container disk when the recipe gives no `runpod_disk_gb`.
const DEFAULT_DISK_GB: u32 = 80;
/// How long after the request a Pod may wait for its run to be started:
/// an image of this size is pulled in a few minutes. The Pod's own command
/// holds this, so it is the most a Pod nobody came back to can idle.
const START_LIMIT_S: i64 = 1200;
/// How long a Pod may take to answer over SSH before this machine gives it
/// up: the same time. Short in tests.
const BOOT_LIMIT_S: f64 = if cfg!(test) { 2.0 } else { START_LIMIT_S as f64 };
/// Why a run that was never started has no Pod any more.
const NEVER_STARTED: &str = "the Pod ended before the run was started on it: nothing called show_batch in time to \
     start the run, so the Pod ended itself at its start-by time, or RunPod took it back";
/// Said in a plan, so the wait is no surprise.
const BOOT_NOTE: &str = "a host that does not hold the image pulls several GB before the container starts, \
     which can take many minutes on Community Cloud; boot counts against max_run_s, and a Pod that has not \
     answered over SSH 20 minutes after the request is terminated";
/// What a Pod runs to take a program on standard input: the first line is
/// the storage token, or empty, and the rest is Python. Nothing secret is
/// in the command itself.
const STUB: &str = "python3 -c 'import sys;_mp_token=sys.stdin.readline().strip();exec(sys.stdin.read())'";

/// What a run needs from outside that is neither the ledger nor RunPod's
/// Pod API: the account's balance, and a way to hand a Pod a program.
/// Tests stand in for both.
pub(crate) trait Outside {
    fn balance_usd(&self) -> Result<f64>;
    /// The public half of the SSH key the Pod must admit, or why this
    /// machine has no usable key.
    fn public_key(&self) -> Result<String>;
    /// Run Python on the Pod over SSH and return what it printed. `token`
    /// travels on standard input, ahead of the program.
    fn python(&self, pod: &Instance, token: &str, program: &str) -> Result<String>;
    fn send(
        &self,
        pod: &Instance,
        path: &std::path::Path,
        remote: &str,
        size: u64,
        sha: &str,
        timeout: Duration,
    ) -> Result<()>;
}

struct Live<'a> {
    ops: &'a Ops,
    runpod: &'a Runpod,
}

impl Outside for Live<'_> {
    fn send(
        &self,
        pod: &Instance,
        path: &std::path::Path,
        remote: &str,
        size: u64,
        sha: &str,
        timeout: Duration,
    ) -> Result<()> {
        let command = local::receive(remote, size, sha)?;
        let ack = crate::tunnel::stream_on(
            self.ops,
            self.runpod,
            pod,
            &command,
            std::fs::File::open(path)?,
            timeout,
        )?;
        ensure!(ack.trim() == sha, "SSH file transfer was not verified");
        Ok(())
    }
    fn balance_usd(&self) -> Result<f64> {
        crate::runpod_balance::check(&self.ops.settings)?["balance_usd"]
            .as_f64()
            .context("RunPod did not report a balance")
    }

    fn public_key(&self) -> Result<String> {
        crate::tunnel::public_key(self.ops)
    }

    fn python(&self, pod: &Instance, token: &str, program: &str) -> Result<String> {
        let input = format!("{token}\n{program}");
        crate::tunnel::run_on(self.ops, self.runpod, pod, STUB, &input, Duration::from_secs(300))
    }
}

/// One run, worked out from the arguments before anything is asked of
/// RunPod.
struct Job {
    local: Option<local::Transfer>,
    expect_hourly: Option<f64>,
    recipe: BatchRecipe,
    /// The recipe file as it was named, so a later call can start the run.
    recipe_path: String,
    /// The scripts to copy, the entry first, each under its file name.
    scripts: Vec<(String, String)>,
    bucket: String,
    prefix: String,
    max_run_s: i64,
    /// A GPU type the caller chose, instead of the cheapest.
    gpu: Option<String>,
    secure: bool,
    /// The only countries the Pod may be placed in, when the caller named
    /// any. A recipe under a territorial licence is constrained without it.
    countries: Vec<String>,
    /// Countries the recipe's own licence excludes beyond the shared list.
    also_excluded: Vec<String>,
}

fn job(args: &Value) -> Result<Job> {
    let text = |name: &str| args[name].as_str().filter(|s| !s.is_empty());
    let recipe_path = text("recipe").context("a batch run needs a batch recipe: give its recipe.ini")?;
    let (recipe, scripts) = recipe::load_batch(recipe_path)?;
    let (bucket, prefix) = (text("bucket").unwrap_or_default(), text("prefix").unwrap_or_default());
    let local = args
        .get("local_dir")
        .filter(|v| !v.is_null())
        .map(|dir| {
            ensure!(
                bucket.is_empty() && prefix.is_empty(),
                "local transfer cannot use a bucket or prefix"
            );
            local::Transfer::read(dir.as_str().context("expected local directory")?, &recipe)
        })
        .transpose()?;
    if let Some(pin) = recipe.pins.get("native_pack") {
        ensure!(
            (pin == "build") == local.is_some(),
            "build a native pack via local batch and restore it via SSH session"
        );
        if pin == "build" {
            ensure!(
                recipe.params.get("stop_after").is_some_and(|v| v == "install")
                    && recipe.runpod_image.is_none()
                    && recipe.outputs == ["install-check.json", "native-pack.zip"]
                    && scripts.iter().any(|(name, _)| name == "trellis_pack.py"),
                "expected an install-only native pack build on the stock image"
            );
        }
    }
    let expect_hourly = text("expect_hourly").map(str::parse::<f64>).transpose()?;
    ensure!(
        expect_hourly.is_none_or(|p| p.is_finite() && p > 0.),
        "expected a positive hourly price"
    );
    ensure!(
        local.is_some() || storage::bucket_name(bucket),
        "bucket is a Cloud Storage bucket name, without gs://"
    );
    ensure!(
        local.is_some() || storage::prefix_name(prefix),
        "prefix is a path of plain names, such as art/stump-01"
    );
    let max_run_s = args["max_run_s"]
        .as_i64()
        .context("a batch run needs max_run_s, its hard limit")?;
    ensure!(
        (MIN_RUN_S..=MAX_RUN_S).contains(&max_run_s),
        "max_run_s is {MIN_RUN_S} to {MAX_RUN_S}"
    );
    let bytes: usize = scripts.iter().map(|(_, text)| text.len()).sum();
    ensure!(bytes <= 4_194_304, "expected at most 4194304 bytes of Python");
    ensure!(
        scripts
            .iter()
            .all(|(name, _)| name != "launcher.py" && name.ends_with(".py")),
        "a run's scripts are .py files, none named launcher.py"
    );
    let countries = territory::countries(text("countries").unwrap_or_default())?;
    let also_excluded = territory::also_excluded(&recipe.params)?;
    if let Some(barred) = countries
        .iter()
        .find(|country| territory::excluded(country) || also_excluded.contains(country))
        && recipe.params.contains_key(territory::GATE)
    {
        bail!(
            "recipe {}'s licence grants nothing in {barred}: a run of it is never placed there",
            recipe.name
        );
    }
    Ok(Job {
        local,
        expect_hourly,
        recipe,
        recipe_path: recipe_path.to_string(),
        scripts,
        bucket: bucket.to_string(),
        prefix: prefix.to_string(),
        max_run_s,
        gpu: text("gpu").map(str::to_string),
        secure: args["secure"] == true,
        countries,
        also_excluded,
    })
}

impl Job {
    /// What identifies the scripts, so a later call can tell they changed.
    fn digest(&self) -> String {
        let mut hash = Sha256::new();
        if let Some(local) = &self.local {
            hash.update(local.manifest.to_string());
            hash.update(self.recipe.summary().to_string());
        }
        for (name, text) in &self.scripts {
            hash.update(name.as_bytes());
            hash.update([0]);
            hash.update(text.as_bytes());
            hash.update([0]);
        }
        format!("{:x}", hash.finalize())
    }

    /// Whether the recipe's licence excludes territories.
    fn gated(&self) -> bool {
        self.recipe.params.contains_key(territory::GATE)
    }

    /// Whether where the Pod lands is restricted at all.
    fn constrained(&self) -> bool {
        self.gated() || !self.countries.is_empty()
    }

    /// Whether the recipe's licence excludes this country: the shared
    /// list, and whatever the recipe adds to it.
    fn excludes(&self, country: &str) -> bool {
        self.gated() && (territory::excluded(country) || self.also_excluded.iter().any(|c| c == country))
    }

    /// Every country the recipe's licence excludes.
    fn excluded_countries(&self) -> Vec<&str> {
        let more = self.also_excluded.iter().map(String::as_str);
        territory::EXCLUDED.iter().copied().chain(more).collect()
    }

    /// Whether a run may be placed in this country.
    fn admits(&self, country: &str) -> bool {
        (self.countries.is_empty() || self.countries.iter().any(|c| c == country)) && !self.excludes(country)
    }

    /// Why placement is restricted, for a plan and the ledger.
    fn placement_reason(&self) -> String {
        let mut why = Vec::new();
        if self.gated() {
            let more = match self.also_excluded.as_slice() {
                [] => String::new(),
                list => format!(", nor in {}", list.join(", ")),
            };
            why.push(format!(
                "recipe {} is under a licence that grants nothing in the European Union, the United Kingdom or \
                 South Korea{more}, so those are ruled out",
                self.recipe.name
            ));
        }
        if !self.countries.is_empty() {
            why.push(format!("the caller asked for {}", self.countries.join(", ")));
        }
        why.push(
            "RunPod offers no way to choose where a Community Cloud host is, so the Pod goes to named Secure Cloud \
             data centers"
                .into(),
        );
        why.join("; ")
    }

    /// The image the Pod starts from: the recipe's own prebuilt one when it
    /// states one, else the base image every recipe installs onto.
    fn image(&self) -> &str {
        self.recipe.runpod_image.as_deref().unwrap_or(IMAGE)
    }

    fn prebuilt(&self) -> bool {
        self.recipe.runpod_image.is_some()
    }

    /// What a plan says of the image: for the base image, what it always
    /// said; for a recipe's own, how its install stage is decided.
    fn image_note(&self) -> &'static str {
        if self.prebuilt() { PREBUILT_NOTE } else { IMAGE_NOTE }
    }

    fn disk_gb(&self) -> u32 {
        self.recipe.runpod_disk_gb.unwrap_or(DEFAULT_DISK_GB)
    }

    /// What the bucket holds of the recipe's declared files. Refuses when
    /// one still has to be downloaded and there is no Hugging Face key.
    fn survey(&self, ops: &Ops) -> Result<Option<inputs::Survey>> {
        if self.recipe.fetch.is_empty() {
            return Ok(None);
        }
        inputs::survey(&ops.settings, &self.recipe, &self.bucket, &self.prefix).map(Some)
    }

    /// For a plan: which declared files a confirmed run would stage first.
    fn staging_plan(&self, ops: &Ops) -> Option<Value> {
        if self.recipe.fetch.is_empty() {
            return None;
        }
        Some(
            inputs::plan_for(&ops.settings, &self.recipe, &self.bucket, &self.prefix).unwrap_or_else(|_| {
                json!({
                    "files": self.recipe.fetch.iter().map(recipe::Fetch::summary).collect::<Vec<_>>(),
                    "state": "unknown: the bucket could not be read, so what is already staged is not known",
                })
            }),
        )
    }
}

/// The GPU a run would use, and the next best.
struct Choice {
    chosen: GpuType,
    runner_up: Option<GpuType>,
    /// How many offers had the memory and stock to be chosen.
    candidates: usize,
}

// BATCH-050. Keep the exact build target unless a restore opts into one tested family.
fn native_target(job: &Job) -> Result<&str> {
    let params = &job.recipe.params;
    match params.get("native_gpu").map(String::as_str) {
        None => Ok("NVIDIA GeForce RTX 4090"),
        Some(gpu @ ("NVIDIA L40S" | "NVIDIA L40" | "NVIDIA RTX 6000 Ada Generation"))
            if params.get("native_driver_policy").is_some_and(|p| p == "cuda124")
                && job.recipe.pins.get("native_pack").is_some_and(|p| p.len() == 64) =>
        {
            Ok(gpu)
        }
        _ => bail!("unsupported native GPU restore target"),
    }
}

/// The cheapest offer with the recipe's memory, among the types the recipe
/// allows if it names any. Community cloud is preferred: Secure is taken
/// only when asked for, or when Community has nothing that fits. An offer
/// with no stock is never chosen. A GPU the caller names replaces the
/// search but not the memory check, nor the check that the recipe's pinned
/// build runs on that generation of card (`max_cuda_capability`): a card
/// newer than the build, or one whose generation is not known, is never
/// chosen and is refused when named.
fn choose(job: &Job, offers: &[GpuType]) -> Result<Choice> {
    if job.recipe.pins.contains_key("native_pack") {
        let target = native_target(job)?;
        ensure!(
            job.recipe.name == "trellis2-512"
                && job.recipe.runpod_gpus == [target]
                && job.gpu.as_deref().is_none_or(|gpu| gpu == target),
            "native packs require the exact TRELLIS recipe target"
        );
    }
    let need = job.recipe.min_vram_gb;
    let limit = job.recipe.max_cuda_capability;
    let allowed = &job.recipe.runpod_gpus;
    let named = |g: &GpuType, word: &str| g.id.eq_ignore_ascii_case(word) || g.name.eq_ignore_ascii_case(word);
    let mut fit: Vec<&GpuType> = offers
        .iter()
        .filter(|g| !job.secure || g.cloud == "SECURE")
        .filter(|g| g.stock != "NONE")
        .filter(|g| match &job.gpu {
            Some(asked) => named(g, asked),
            None => allowed.is_empty() || allowed.iter().any(|word| named(g, word)),
        })
        .collect();
    if let Some(asked) = &job.gpu {
        ensure!(
            !fit.is_empty(),
            "RunPod offers no `{asked}` with stock now{}: see `modelpnt location list` or leave --gpu out",
            if job.secure { " on Secure Cloud" } else { "" }
        );
        ensure!(
            fit.iter().all(|g| g.vram_gb >= need),
            "{asked} has {} GB and recipe {} needs {need} GB",
            fit[0].vram_gb,
            job.recipe.name
        );
        if let Some(limit) = limit.filter(|limit| !runs_on(*limit, fit[0])) {
            bail!(
                "{asked} is {}, and recipe {}'s pinned build runs on cards up to CUDA compute capability {}: \
                 a run of it is never placed there",
                match cuda_capability::of(&fit[0].id) {
                    Some(card) => format!("a CUDA compute capability {} card", cuda_capability::text(card)),
                    None => "a card whose generation modelpnt does not know".to_string(),
                },
                job.recipe.name,
                cuda_capability::text(limit)
            );
        }
    }
    fit.retain(|g| g.vram_gb >= need && limit.is_none_or(|limit| runs_on(limit, g)));
    let rank = |g: &GpuType| u8::from(g.cloud != "COMMUNITY");
    fit.sort_by(|a, b| {
        rank(a)
            .cmp(&rank(b))
            .then(a.usd_per_hour.total_cmp(&b.usd_per_hour))
            .then(b.vram_gb.cmp(&a.vram_gb))
            .then(a.id.cmp(&b.id))
    });
    let chosen = fit.first().copied().cloned().with_context(|| {
        format!(
            "RunPod offers no GPU with {need} GB and stock now{}{}{}",
            if job.constrained() {
                " in a Secure Cloud data center where this run may be placed"
            } else {
                ""
            },
            if job.secure { " on Secure Cloud" } else { "" },
            match (allowed.is_empty(), limit) {
                (false, _) => format!(" among the recipe's runpod_gpus ({})", allowed.join(", ")),
                (true, Some(limit)) => format!(
                    " that the recipe's pinned build runs on (CUDA compute capability up to {})",
                    cuda_capability::text(limit)
                ),
                (true, None) => String::new(),
            }
        )
    })?;
    Ok(Choice {
        chosen,
        runner_up: fit.get(1).copied().cloned(),
        candidates: fit.len(),
    })
}

/// Whether a build whose list of GPU architectures ends at `limit` runs on
/// this offer's card.
fn runs_on(limit: cuda_capability::Capability, gpu: &GpuType) -> bool {
    cuda_capability::admits(limit, &gpu.id)
}

/// For a plan: the cards with the memory and the stock that were passed
/// over because the recipe's pinned build does not run on them, by id, each
/// with its CUDA compute capability or `not known`: the two reasons a card
/// is passed over (too new, or a generation nobody has entered) read apart.
fn ruled_out_by_build(job: &Job, offers: &[GpuType]) -> std::collections::BTreeMap<String, String> {
    let Some(limit) = job.recipe.max_cuda_capability else {
        return Default::default();
    };
    offers
        .iter()
        .filter(|g| g.stock != "NONE" && g.vram_gb >= job.recipe.min_vram_gb && !runs_on(limit, g))
        .map(|g| {
            let card = cuda_capability::of(&g.id).map_or_else(|| "not known".to_string(), cuda_capability::text);
            (g.id.clone(), card)
        })
        .collect()
}

/// The offers a constrained run may use: Secure Cloud only, each cut down
/// to the data centers whose country the run admits. A data center counts
/// only if two things agree: its id names an admitted country, and RunPod's
/// own listing for those countries (`confirmed`) has it for that GPU. A GPU
/// left with no data center is dropped.
fn placed(job: &Job, secure: &[GpuType], confirmed: &[GpuType]) -> Vec<GpuType> {
    secure
        .iter()
        .filter_map(|gpu| {
            let also = confirmed.iter().find(|other| other.id == gpu.id)?;
            let mut gpu = gpu.clone();
            gpu.data_centers.retain(|(id, _)| {
                territory::runpod_country(id).is_some_and(|country| job.admits(&country))
                    && also.data_centers.iter().any(|(other, _)| other == id)
            });
            (!gpu.data_centers.is_empty()).then_some(gpu)
        })
        .collect()
}

/// The countries of the data centers a constrained run could use at all.
fn admitted_countries(job: &Job, secure: &[GpuType]) -> Vec<String> {
    let mut countries: Vec<String> = secure
        .iter()
        .flat_map(|gpu| &gpu.data_centers)
        .filter_map(|(id, _)| territory::runpod_country(id))
        .filter(|country| job.admits(country))
        .collect();
    countries.sort();
    countries.dedup();
    countries
}

/// What a run may choose among now. Unconstrained: both clouds, or Secure
/// alone when that was asked for. Constrained: see `placed`.
fn offers(runpod: &Runpod, job: &Job) -> Result<Vec<GpuType>> {
    if job.constrained() {
        let secure = runpod
            .gpu_types("SECURE")
            .context("cannot read RunPod's GPU types for SECURE")?;
        let countries = admitted_countries(job, &secure);
        ensure!(
            !countries.is_empty(),
            "RunPod has no Secure Cloud data center with a GPU in stock where this run may be placed ({}): \
             no Pod was created",
            job.placement_reason()
        );
        let confirmed = runpod
            .gpu_types_in("SECURE", &countries)
            .context("cannot read RunPod's GPU types for those countries")?;
        return Ok(placed(job, &secure, &confirmed));
    }
    anywhere(runpod, job.secure)
}

/// What both clouds offer now, or Secure alone when that was asked for.
fn anywhere(runpod: &Runpod, secure: bool) -> Result<Vec<GpuType>> {
    let mut all = Vec::new();
    for cloud in if secure {
        &["SECURE"][..]
    } else {
        &["COMMUNITY", "SECURE"][..]
    } {
        all.extend(
            runpod
                .gpu_types(cloud)
                .with_context(|| format!("cannot read RunPod's GPU types for {cloud}"))?,
        );
    }
    Ok(all)
}

/// The most a run can cost: its price for every second it may exist.
fn max_cost_usd(usd_per_hour: f64, max_run_s: i64) -> f64 {
    usd_per_hour * max_run_s as f64 / 3600.0
}

/// Dollars rounded up to the cent, for showing.
fn cents_up(usd: f64) -> f64 {
    (usd * 100.0 - 1e-9).ceil() / 100.0
}

fn offer(gpu: &GpuType) -> Value {
    json!({"gpu": gpu.id, "name": gpu.name, "vram_gb": gpu.vram_gb, "cloud": gpu.cloud,
           "usd_per_hour": gpu.usd_per_hour, "stock": gpu.stock})
}

/// The data centers a constrained run names in its create, with countries.
fn sites(job: &Job, gpu: &GpuType) -> (Vec<String>, Vec<String>) {
    if !job.constrained() {
        return (Vec::new(), Vec::new());
    }
    let ids: Vec<String> = gpu.data_centers.iter().map(|(id, _)| id.clone()).collect();
    let mut countries: Vec<String> = ids.iter().filter_map(|id| territory::runpod_country(id)).collect();
    countries.sort();
    countries.dedup();
    (ids, countries)
}

/// Where a Pod is, as far as RunPod says: its data center and the country
/// that names. A Community Cloud host often has neither.
fn location(job: &Job, data_center: Option<&str>) -> Value {
    let country = data_center.and_then(territory::runpod_country);
    json!({
        "provider": "runpod",
        "data_center": data_center,
        "country": country.clone().unwrap_or_else(|| "unknown".into()),
        "excluded": country.as_deref().map(|country| job.excludes(country)),
        "constrained": job.constrained(),
    })
}

/// A plan's account of placement: where, why, and what it costs over the
/// cheapest GPU anywhere.
fn placement(job: &Job, gpu: &GpuType, unconstrained: Option<&GpuType>) -> Value {
    if !job.constrained() {
        return json!({
            "constrained": false,
            "where": "anywhere RunPod has the GPU: a Community Cloud host's country cannot be chosen and is \
                      often not reported; give countries to place the Pod in named Secure Cloud data centers",
        });
    }
    let (data_centers, countries) = sites(job, gpu);
    let extra = unconstrained.map(|free| gpu.usd_per_hour - free.usd_per_hour);
    json!({
        "constrained": true, "why": job.placement_reason(),
        "cloud": gpu.cloud, "data_centers": data_centers, "countries": countries,
        "excluded_countries": if job.gated() { json!(job.excluded_countries()) } else { Value::Null },
        "unconstrained": unconstrained.map(offer),
        "extra_usd_per_hour": extra.map(cents_near),
        "extra_max_cost_usd": extra.map(|extra| cents_near(max_cost_usd(extra, job.max_run_s))),
    })
}

/// Dollars to the nearest cent, for a difference that may be negative.
fn cents_near(usd: f64) -> f64 {
    (usd * 100.0).round() / 100.0
}

/// Refuse a run the account cannot pay for. RunPod itself asks for an
/// hour's worth of credit before it starts a Pod. Nothing here adds credit.
fn check_balance(choice: &GpuType, max_run_s: i64, balance: f64) -> Result<()> {
    let most = max_cost_usd(choice.usd_per_hour, max_run_s);
    // A cent's fraction of slack: prices are decimal and floats are not.
    ensure!(
        most <= balance + 1e-9,
        "this run can cost up to ${:.2} ({} at ${}/h for {max_run_s} s) and the RunPod balance is ${balance:.2}: \
         shorten max_run_s or add credit yourself; modelpnt never does",
        cents_up(most),
        choice.id,
        choice.usd_per_hour
    );
    ensure!(
        choice.usd_per_hour <= balance + 1e-9,
        "RunPod starts a Pod only with an hour's credit: {} is ${}/h and the balance is ${balance:.2}",
        choice.id,
        choice.usd_per_hour
    );
    Ok(())
}

/// The seconds kept back from the workload for the last upload, so the
/// Pod can be gone by `max_run_s` with its outputs stored.
fn upload_grace_s(max_run_s: i64) -> i64 {
    (max_run_s / 10).clamp(120, 600)
}

fn run_dir(batch_id: &str) -> String {
    format!("{RUN_ROOT}/{batch_id}")
}

fn release_file(batch_id: &str) -> String {
    format!("{}/release", run_dir(batch_id))
}

/// The name a Pod is listed under: whose it is, the recipe, the run and
/// when it is to be deleted by, all readable from `instance list`.
fn pod_name(recipe: &str, batch_id: &str, stop_at: f64) -> String {
    named("batch", recipe, batch_id, stop_at)
}

/// A Pod's name for a kind of use (`batch`, `session`), so `instance list`
/// tells them apart.
fn named(kind: &str, recipe: &str, id: &str, stop_at: f64) -> String {
    let short: String = recipe.chars().take(24).collect();
    let until: String = rfc3339(stop_at)
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .collect::<String>()
        .to_ascii_lowercase();
    format!("modelpnt-{kind}-{short}-{id}-until-{until}")
}

/// The Pod's command, its PID 1. It starts the image's own services (SSH
/// among them), then waits for the launcher's release file or the delete-by
/// time, whichever comes first, and exits: RunPod terminates the Pod then.
/// It also exits at the start-by time if the run's folder is not there yet:
/// the folder is the first thing a start makes, so its absence means no
/// call came back to start the run, and the Pod would only idle.
/// It holds the times and two paths, and no secret.
fn pod_command(batch_id: &str, start_by: f64, stop_at: f64) -> Vec<String> {
    vec![
        "/bin/bash".into(),
        "-c".into(),
        format!(
            "if [ -x /start.sh ]; then /start.sh & fi; \
             until [ -e '{release}' ] || [ \"$(date +%s)\" -ge {stop} ] || \
             {{ [ \"$(date +%s)\" -ge {start} ] && [ ! -d '{dir}' ]; }}; do sleep 5; done; exit 0",
            release = release_file(batch_id),
            dir = run_dir(batch_id),
            start = start_by as i64,
            stop = stop_at as i64
        ),
    ]
}

/// job.json: everything the launcher and the workload are told. No secret.
fn job_file(detail: &Value, recipe: &BatchRecipe, entry: &str) -> Value {
    let batch_id = detail["batch_id"].as_str().unwrap_or_default();
    let mut file = json!({
        "run_id": batch_id,
        // The recipes' own scripts read the run's id under this name.
        "colab_id": batch_id,
        "entry": entry,
        // The workload's stop, ahead of the Pod's, leaves time to upload.
        "stop_at_unix": detail["work_stop_at_unix"],
        "max_run_s": detail["max_run_s"],
        "out_name": recipe.output_folder(),
        "bucket": detail["bucket"], "prefix": detail["prefix"],
        "inputs": recipe.inputs, "output_use": recipe.output_use,
        "recipe": recipe.summary(),
        "release_file": release_file(batch_id),
        // Where modelpnt saw the Pod placed: the launcher records it, and
        // refuses a territorial recipe on a machine in an excluded place.
        "runtime_location": detail["location"],
    });
    // From the run's record, not the recipe file as it reads today: what
    // the workload is told is the image its Pod was really created from.
    if detail["prebuilt_image"] == true {
        file["prebuilt_image"] = detail["image"].clone();
        file["work_dir"] = json!(format!("{PREBUILT_ROOT}/{}", recipe.name));
    }
    if detail["local_dir"].is_string() {
        file["local_transfer"] = json!(true);
        file["release_file"] = Value::Null;
    }
    file
}

pub mod controller;
mod direct;
mod local;
mod worker;

/// One run as the ledger knows it: what its latest record says.
struct Run {
    detail: Value,
    outcome: String,
    time: f64,
}

impl Run {
    fn text(&self, key: &str) -> &str {
        self.detail[key].as_str().unwrap_or_default()
    }

    fn state(&self) -> &str {
        match self.outcome.as_str() {
            "started" => "running",
            "ok" => "finished",
            other => other,
        }
    }

    /// No end was recorded yet.
    fn open(&self) -> bool {
        ["requested", "booting", "started"].contains(&self.outcome.as_str())
    }

    /// Its Pod is known to be gone, so nothing of it can bill.
    fn pod_gone(&self) -> bool {
        self.detail["pod"] == "gone"
    }

    fn stop_at(&self) -> f64 {
        self.detail["stop_at_unix"].as_f64().unwrap_or(0.0)
    }

    /// Past its delete-by time with a Pod that may still exist.
    fn overdue(&self) -> bool {
        !self.pod_gone() && now() > self.stop_at()
    }

    fn summary(&self) -> Value {
        json!({
            "batch_id": self.text("batch_id"), "state": self.state(), "pod_id": self.detail["pod_id"],
            "pod_name": self.detail["pod_name"], "pod": self.detail["pod"],
            "started": rfc3339(self.time), "stop_at": self.detail["stop_at"], "overdue": self.overdue(),
            "gpu": self.detail["gpu"], "cloud": self.detail["cloud"],
            "usd_per_hour": self.detail["usd_per_hour"], "max_cost_usd": self.detail["max_cost_usd"],
            "recipe": self.detail["recipe"], "output_use": self.detail["output_use"],
            "local_dir": self.detail["local_dir"], "results": self.detail["results"],
            "bucket": self.detail["bucket"], "prefix": self.detail["prefix"],
            "output_folder": self.detail["output_folder"], "reason": self.detail["reason"],
            "location": self.detail["location"],
            "image": self.detail["image"], "prebuilt_image": self.detail["prebuilt_image"],
        })
    }

    /// Record a change to the run: a new outcome, new facts, or both.
    fn note(&mut self, ops: &Ops, outcome: Option<&str>, facts: Value) -> Result<()> {
        if let Some(facts) = facts.as_object() {
            for (key, value) in facts {
                self.detail[key] = value.clone();
            }
        }
        if let Some(outcome) = outcome {
            self.outcome = outcome.to_string();
        }
        ops.ledger
            .record(&ops.actor, None, "run_batch", &self.outcome, self.detail.clone())?;
        Ok(())
    }
}

fn ledger_runs(ops: &Ops) -> Result<Vec<Run>> {
    let mut runs: Vec<Run> = Vec::new();
    for (time, outcome, detail) in ops.ledger.batch_events()? {
        match runs.iter_mut().find(|run| run.detail["batch_id"] == detail["batch_id"]) {
            Some(run) => {
                run.outcome = outcome;
                run.detail = detail;
            }
            None => runs.push(Run { detail, outcome, time }),
        }
    }
    Ok(runs)
}

fn find_run(ops: &Ops, batch_id: &str) -> Result<Run> {
    ledger_runs(ops)?
        .into_iter()
        .find(|run| run.text("batch_id") == batch_id)
        .with_context(|| format!("there is no batch run `{batch_id}` in this ledger: see batch list"))
}

/// The Pods a run may have: the one recorded, or, when the create's answer
/// was lost, whatever is listed under the run's own unique name.
fn pods_of(runpod: &Runpod, run: &Run) -> Result<Vec<String>> {
    if let Some(id) = run.detail["pod_id"].as_str() {
        return Ok(vec![id.to_string()]);
    }
    let name = run.text("pod_name");
    Ok(runpod
        .instances()?
        .into_iter()
        .filter(|pod| !name.is_empty() && pod.name == name)
        .map(|pod| pod.id)
        .collect())
}

/// Whether RunPod refused a request about a Pod as a conflict (HTTP 409).
/// It does that while the Pod is between running and gone: a batch Pod
/// ends itself, so a read often arrives just then. Nothing has failed, and
/// the same request succeeds moments later.
fn ending(error: &anyhow::Error) -> bool {
    provider::status_of(error) == Some(409)
}

/// Terminate every Pod of a run and record that none is left.
fn remove_pods(ops: &Ops, runpod: &Runpod, run: &mut Run) -> Result<Vec<String>> {
    let ids = pods_of(runpod, run)?;
    for id in &ids {
        if let Err(error) = provider::terminate(runpod, id) {
            // Already on its way out: not a teardown that failed, so
            // `status` is not told the Pod is stuck. The caller decides.
            if ending(&error) {
                return Err(error);
            }
            ops.ledger.teardown_failed(id, "terminate failed")?;
            return Err(error.context(format!(
                "Pod {id} of batch {} could not be terminated and may still bill: \
                 `modelpnt instance terminate {id} --yes`",
                run.text("batch_id")
            )));
        }
        ops.ledger.forget_working_pod(id)?;
    }
    Ok(ids)
}

/// How a run ended, as its launcher wrote it to the bucket with its last
/// upload. Only what the launcher is known to report is kept. None when
/// the bucket cannot be read or holds no such file.
fn stored_end(ops: &Ops, run: &Run) -> Option<Value> {
    if run.detail["local_dir"].is_string() {
        return None;
    }
    let bucket = storage::Bucket::new(&ops.settings, run.text("bucket"), run.text("prefix")).ok()?;
    let status = bucket.run_status(run.text("output_folder")).ok()??;
    // An earlier run of the same prefix leaves its own status behind.
    if status["run_id"] != run.detail["batch_id"] {
        return None;
    }
    let mut kept = json!({});
    for key in ["state", "stage", "exit_code", "reason"] {
        if !status[key].is_null() {
            kept[key] = status[key].clone();
        }
    }
    Some(kept)
}

/// The ledger outcome for a launcher's final state.
fn outcome_of(state: &str) -> Option<&'static str> {
    match state {
        "finished" => Some("ok"),
        "failed" => Some("failed"),
        "deadline" => Some("deadline"),
        "interrupted" => Some("interrupted"),
        _ => None,
    }
}

/// Close a run whose Pod is gone: with what its launcher left in the
/// bucket if that can be read, otherwise as `fallback`.
fn close(ops: &Ops, run: &mut Run, fallback: &str) -> Result<Value> {
    let stored = if run.open() { stored_end(ops, run) } else { None };
    let outcome = match &stored {
        Some(end) => outcome_of(end["state"].as_str().unwrap_or_default()).unwrap_or(fallback),
        None => fallback,
    };
    let outcome = run.open().then_some(outcome);
    run.note(ops, outcome, json!({"pod": "gone"}))?;
    Ok(stored.unwrap_or(Value::Null))
}

/// End every run that is past its delete-by time and may still have a Pod.
/// Called by every batch operation, so a Pod that outlived both of its own
/// ways out is removed the next time anyone looks. Returns what it ended.
fn sweep(ops: &Ops, runpod: &Runpod) -> Result<Vec<Value>> {
    let mut ended = Vec::new();
    for mut run in ledger_runs(ops)?.into_iter().filter(Run::overdue) {
        let ids = match remove_pods(ops, runpod, &mut run) {
            // Ending by itself right now: the next command sees it gone.
            Err(error) if ending(&error) => continue,
            removed => removed?,
        };
        close(ops, &mut run, "deadline")?;
        ended.push(json!({"batch_id": run.text("batch_id"), "pods_terminated": ids, "state": run.state()}));
    }
    Ok(ended)
}

/// `sweep`, when there is anything to sweep: no key and no provider call
/// are needed otherwise. A failure is reported, never hidden: the Pod may
/// still be billing.
fn sweep_if_due(ops: &Ops) -> Result<Vec<Value>> {
    if !ledger_runs(ops)?.iter().any(Run::overdue) {
        return Ok(Vec::new());
    }
    sweep(ops, &Runpod::new(&ops.settings)?)
        .context("a batch run is past its delete-by time and its Pod could not be removed")
}

/// Every batch run in the ledger, newest first. Asks RunPod nothing unless
/// a run is past its delete-by time, which it then ends.
pub fn runs(ops: &Ops) -> Result<Vec<Value>> {
    sweep_if_due(ops)?;
    Ok(ledger_runs(ops)?.iter().rev().map(Run::summary).collect())
}

/// Every batch run as the ledger last saw it, newest first. Asks RunPod
/// nothing at all, so a run may have ended since: for `status`, and for a
/// pipeline, which reads a step's state before deciding what to ask.
pub(crate) fn recorded(ops: &Ops) -> Result<Vec<Value>> {
    Ok(ledger_runs(ops)?.iter().rev().map(Run::summary).collect())
}

/// What a confirmed run would create and cost. Spends and changes nothing.
fn plan(ops: &Ops, runpod: &Runpod, outside: &dyn Outside, job: &Job) -> Result<Value> {
    ensure!(
        !job.recipe.pins.contains_key("native_pack") || job.local.is_some(),
        "a native pack restore requires an SSH session"
    );
    let offered = offers(runpod, job)?;
    let choice = choose(job, &offered)?;
    let gpu = &choice.chosen;
    // What the same run would use with no restriction, for the difference.
    let free = match job.constrained() {
        true => anywhere(runpod, job.secure).ok().and_then(|all| choose(job, &all).ok()),
        false => None,
    };
    let most = max_cost_usd(gpu.usd_per_hour, job.max_run_s);
    // A balance that cannot be read is said to be unknown; `run` refuses.
    let balance = outside.balance_usd().ok();
    let budget = ops.ledger.budget()?;
    let stop_at = now() + job.max_run_s as f64;
    Ok(json!({
        "recipe": job.recipe.summary(),
        "gpu": offer(gpu),
        "runner_up": choice.runner_up.as_ref().map(offer),
        "candidates": choice.candidates,
        "placement": placement(job, gpu, free.as_ref().map(|free| &free.chosen)),
        "min_vram_gb": job.recipe.min_vram_gb,
        // Where the recipe's pinned build stops, and what that ruled out.
        "max_cuda_capability": job.recipe.max_cuda_capability.map(cuda_capability::text),
        "gpus_ruled_out_by_build": ruled_out_by_build(job, &offered),
        "max_run_s": job.max_run_s,
        "work_s": job.max_run_s - upload_grace_s(job.max_run_s),
        "max_cost_usd": cents_up(most),
        "balance_usd": balance,
        "affordable": balance.map(|balance| check_balance(gpu, job.max_run_s, balance).is_ok()),
        "mcp_compute_budget": budget,
        "ssh_key": outside.public_key().map_or_else(|error| error.to_string(), |_| "ok".into()),
        "boot": BOOT_NOTE,
        "image": job.image(),
        "image_note": job.image_note(),
        "prebuilt_image": job.prebuilt(),
        "disk_gb": job.disk_gb(),
        "volume": "none: container disk only, gone with the Pod",
        "pod_name": pod_name(&job.recipe.name, "b-RUN", stop_at),
        "bucket": job.bucket, "prefix": job.prefix,
        "output_folder": job.recipe.output_folder(),
        "local_dir": job.local.as_ref().map(|l| &l.root),
        "inputs": job.staging_plan(ops),
        "sha256": job.digest(),
        "lifetime": if job.local.is_some() { local::NEXT } else { "the Pod is terminated when the run ends and its outputs are stored, and at max_run_s from the \
                     request at the latest: by its own command, by RunPod's stop time, and by the next batch command" },
    }))
}

fn pause() -> Duration {
    Duration::from_millis(if cfg!(test) { 20 } else { 5000 })
}

/// Start the launcher on a Pod that answers, unless it is already there.
/// Ok(Some(why)) means the Pod does not answer over SSH yet, and how far
/// it has come: no address, no container, or an SSH refusal by its kind.
fn start_on(outside: &dyn Outside, run: &Run, pod: &Instance, token: &str, job: &Job) -> Result<Option<String>> {
    if pod.ssh.is_none() {
        return Ok(Some(format!(
            "RunPod shows the Pod {} with no SSH address yet: its image is still being pulled or its container              has not started",
            pod.status
        )));
    }
    let dir = run_dir(run.text("batch_id"));
    // Asked first: a start whose answer was lost must not be made twice.
    let seen = match outside.python(pod, "", &colab_jobs::ask(&dir, "--status", &["0".into()], false)) {
        Ok(seen) => seen,
        // These errors are modelpnt's own fixed phrases, never ssh's text.
        Err(error) => return Ok(Some(format!("the container is up but not reachable: {error:#}"))),
    };
    if colab_jobs::launcher_line(&seen).is_ok_and(|status| status["state"] != "missing") {
        return Ok(None);
    }
    let mut files = vec![
        ("launcher.py".to_string(), LAUNCHER.to_string()),
        (
            "job.json".to_string(),
            job_file(&run.detail, &job.recipe, &job.scripts[0].0).to_string(),
        ),
    ];
    if let Some(local) = &job.local {
        ensure!(token.is_empty(), "local transfer never sends storage credentials");
        for name in &job.recipe.inputs {
            let info = &local.manifest[name];
            outside.send(
                pod,
                &local.root.join(name),
                &format!("{dir}.inputs/{name}"),
                info["size"].as_u64().context("missing input size")?,
                info["sha"].as_str().context("missing input digest")?,
                Duration::from_secs(900),
            )?;
        }
    }
    files.extend(job.scripts.iter().cloned());
    let printed = outside
        .python(pod, token, &colab_jobs::bootstrap(&dir, &files))
        .context("the run's files could not be copied to the Pod")?;
    ensure!(
        colab_jobs::launcher_line(&printed)?["launcher_pid"].is_number(),
        "the run's launcher did not start"
    );
    Ok(None)
}

/// The storage token a run cannot do without.
fn required_token(ops: &Ops) -> Result<String> {
    colab_jobs::storage_token(ops)?.with_context(|| {
        format!("configure {STORAGE_TOKEN}, a short-lived token for this bucket, in the environment or the --env-file")
    })
}

/// Wait for the Pod to answer and start the launcher on it, for at most
/// `time`. Ok(false) when the time ran out first: the Pod is left to boot.
fn boot(
    ops: &Ops,
    runpod: &Runpod,
    outside: &dyn Outside,
    run: &mut Run,
    token: &str,
    job: &Job,
    time: Duration,
) -> Result<Option<String>> {
    let until = Instant::now() + time.min(Duration::from_secs_f64(BOOT_LIMIT_S));
    let pod_id = run.text("pod_id").to_string();
    loop {
        interrupt::check()?;
        let pod = runpod.instance(&pod_id)?;
        let Some(waiting) = start_on(outside, run, &pod, token, job)? else {
            run.note(ops, Some("started"), json!({}))?;
            return Ok(None);
        };
        if Instant::now() >= until {
            return Ok(Some(waiting));
        }
        interrupt::sleep(pause())?;
    }
}

fn run(ops: &Ops, runpod: &Runpod, outside: &dyn Outside, job: &Job, time: Duration) -> Result<Value> {
    let asked = Instant::now();
    ensure!(
        !job.recipe.pins.contains_key("native_pack") || job.local.is_some(),
        "a native pack restore requires an SSH session"
    );
    // Everything that can be refused before a Pod exists is refused first.
    let survey = job.survey(ops)?;
    let token = if job.local.is_some() {
        String::new()
    } else {
        required_token(ops)?
    };
    // A Pod that cannot be reached over SSH bills until it is given up.
    let public_key = outside.public_key()?;
    if let Some(busy) = ledger_runs(ops)?.iter().find(|run| {
        run.open()
            && !run.pod_gone()
            && run.detail["local_dir"] == json!(job.local.as_ref().map(|l| &l.root))
            && run.text("bucket") == job.bucket
            && run.text("prefix") == job.prefix
    }) {
        bail!(
            "batch {} is already running for gs://{}/{}: see batch show, or batch stop it first",
            busy.text("batch_id"),
            job.bucket,
            job.prefix
        );
    }
    let choice = choose(job, &offers(runpod, job)?)?;
    let gpu = choice.chosen;
    if let Some(price) = job.expect_hourly {
        ensure!(
            gpu.usd_per_hour == price,
            "GPU price changed to {} USD/hour; re-plan before running",
            gpu.usd_per_hour
        );
    }
    let (data_centers, countries) = sites(job, &gpu);
    let balance = outside
        .balance_usd()
        .context("the RunPod balance could not be read, so the run's cost cannot be checked against it")?;
    check_balance(&gpu, job.max_run_s, balance)?;
    // Stage what is not verified in the bucket yet, on this machine, before
    // a Pod is paid for. Out of time: say so, create nothing, and let the
    // next call resume.
    let mut staged = Value::Null;
    if let Some(survey) = survey.as_ref().filter(|survey| survey.pending()) {
        staged = inputs::stage(ops, survey, &inputs::Budget::time(time))?;
        if staged["done"] != true {
            return Ok(json!({
                "staged": false, "state": "staging", "inputs": staged,
                "next": "no Pod was created: call run_batch again with the same arguments; staging resumes and \
                         the run starts once every input is verified",
            }));
        }
    }
    let batch_id = format!("b-{}", &colab_jobs::request_id().replace('-', "")[..12]);
    // The limit counts from here, so creation and boot come out of the
    // run's allowance and never extend it.
    let stop_at = (now() + job.max_run_s as f64).floor();
    let stop_text = rfc3339(stop_at);
    // A Pod whose run nobody starts gives up here, well before the limit.
    let start_by = stop_at.min((now() + START_LIMIT_S as f64).floor());
    let name = pod_name(&job.recipe.name, &batch_id, stop_at);
    let most = max_cost_usd(gpu.usd_per_hour, job.max_run_s);
    let mut run = Run {
        outcome: "requested".into(),
        time: now(),
        detail: json!({
            "batch_id": batch_id, "pod_name": name, "recipe": job.recipe.name, "recipe_path": job.recipe_path,
            "local_dir": job.local.as_ref().map(|l| &l.root), "local_outputs": job.recipe.outputs,
            "sha256": job.digest(), "output_use": job.recipe.output_use,
            "bucket": job.bucket, "prefix": job.prefix, "output_folder": job.recipe.output_folder(),
            "max_run_s": job.max_run_s, "stop_at_unix": stop_at, "stop_at": stop_text,
            "start_by_unix": start_by, "start_by": rfc3339(start_by),
            "work_stop_at_unix": stop_at - upload_grace_s(job.max_run_s) as f64,
            "gpu": gpu.id, "cloud": gpu.cloud, "usd_per_hour": gpu.usd_per_hour,
            "max_cost_usd": cents_up(most), "image": job.image(), "prebuilt_image": job.prebuilt(),
            "disk_gb": job.disk_gb(),
            "placement": if job.constrained() {
                json!({"why": job.placement_reason(), "data_centers": data_centers, "countries": countries})
            } else {
                Value::Null
            },
        }),
    };
    interrupt::check()?;
    // An agent's spend is set against the ledger's allowance before the
    // Pod exists: its price for every second up to the stop time.
    let lease = if ops.actor.starts_with("mcp") {
        Some(
            ops.ledger
                .reserve_priced(&ops.actor, &name, &stop_text, gpu.usd_per_hour)?,
        )
    } else {
        None
    };
    run.note(ops, None, json!({}))?;
    let spec = BatchPod {
        name: name.clone(),
        image: job.image().into(),
        gpu: gpu.id.clone(),
        cloud: gpu.cloud.clone(),
        disk_gb: job.disk_gb(),
        stop_at: stop_text.clone(),
        command: pod_command(&batch_id, start_by, stop_at),
        public_key,
        data_centers: data_centers.clone(),
        graphics: job.recipe.graphics,
    };
    let pod = match runpod.create_batch_pod(&spec) {
        Ok(pod) => pod,
        Err(error) if provider::made_nothing(&error) => {
            run.note(
                ops,
                Some("failed"),
                json!({"pod": "gone", "reason": "RunPod refused the Pod"}),
            )?;
            let hint = match &choice.runner_up {
                Some(next) if provider::is_capacity(&error) => format!(": try --gpu \"{}\"", next.id),
                _ => String::new(),
            };
            return Err(error.context(format!("RunPod created no Pod for batch {batch_id}{hint}")));
        }
        // The answer was lost: the Pod may exist. It is looked for under
        // its own name, and never created a second time.
        Err(error) => match provider::find_lost(runpod, &name) {
            Ok(mut found) if !found.is_empty() => found.remove(0),
            _ => {
                run.note(ops, Some("unconfirmed"), json!({}))?;
                return Err(error.context(format!(
                    "the create's answer was lost: a Pod named {name} may be billing until {stop_text}; \
                     `modelpnt batch stop --batch-id {batch_id} --yes` removes it if it exists"
                )));
            }
        },
    };
    // In the ledger at once, so `status` shows it and a later call ends it.
    let recorded = ops
        .ledger
        .save_working_pod(&WorkingPod {
            pod_id: pod.id.clone(),
            provider: runpod.name().into(),
            data_center: pod.data_center.clone().unwrap_or_default(),
            purpose: format!("batch {batch_id}"),
            cost_per_hr: pod.cost_per_hr,
            teardown_error: None,
        })
        .and_then(|()| {
            run.note(
                ops,
                Some("booting"),
                json!({
                    "pod_id": pod.id, "data_center": pod.data_center, "cost_per_hr": pod.cost_per_hr,
                    "location": location(job, pod.data_center.as_deref()),
                }),
            )
        })
        // A constrained Pod must be where it was asked to be. RunPod's
        // word for the list is "preferred", so its answer is checked, and
        // a Pod anywhere else, or nowhere it will name, is terminated.
        .and_then(|()| {
            if let Some(price) = job.expect_hourly {
                ensure!(
                    pod.cost_per_hr == Some(price),
                    "created Pod did not confirm the expected hourly price"
                );
            }
            let landed = pod.data_center.as_deref().unwrap_or_default();
            ensure!(
                !job.constrained() || data_centers.iter().any(|id| id == landed),
                "RunPod placed the Pod in `{landed}`, which is not one of the data centers asked for ({})",
                data_centers.join(", ")
            );
            Ok(())
        })
        // The Pod RunPod made must be the one reserved: its stop time and
        // a price no higher than the one the cost was worked out from.
        .and_then(|()| match &lease {
            Some(lease) => lease.check(&ops.ledger, &pod),
            None => Ok(()),
        });
    let started = recorded.and_then(|()| {
        boot(
            ops,
            runpod,
            outside,
            &mut run,
            &token,
            job,
            time.saturating_sub(asked.elapsed()),
        )
    });
    match started {
        Ok(None) => Ok(json!({
            "batch_id": batch_id, "pod_id": pod.id, "pod_name": name, "state": "running",
            "gpu": offer(&gpu), "max_cost_usd": cents_up(most), "stop_at": stop_text,
            "max_run_s": job.max_run_s, "output_folder": job.recipe.output_folder(), "inputs": staged,
            "next": if job.local.is_some() {local::NEXT} else { "nothing more is needed for the run to finish: the Pod ends itself once the run has ended and \
                     its outputs are stored, and at stop_at at the latest. show_batch reads progress; the ledger \
                     says running until a show_batch sees the end" },
        })),
        // An agent's call is short and a Pod takes minutes to pull its
        // image: the next show_batch starts the run on it.
        Ok(Some(waiting)) if time.as_secs_f64() < BOOT_LIMIT_S => Ok(json!({
            "batch_id": batch_id, "pod_id": pod.id, "pod_name": name, "state": "booting", "boot": waiting,
            "gpu": offer(&gpu), "max_cost_usd": cents_up(most), "stop_at": stop_text,
            "start_by": rfc3339(start_by),
            "max_run_s": job.max_run_s, "inputs": staged,
            "next": booting_next(&run),
        })),
        // Not started and not going to be: the Pod is removed, like any
        // run that failed to start.
        other => {
            let reason = match &other {
                Ok(waiting) => format!(
                    "the Pod did not answer over SSH in time: {}",
                    waiting.as_deref().unwrap_or_default()
                ),
                Err(_) => "the run could not be started on the Pod".to_string(),
            };
            let removed = remove_pods(ops, runpod, &mut run);
            let facts = match &removed {
                Ok(_) => json!({"pod": "gone", "reason": reason}),
                Err(_) => json!({"reason": reason}),
            };
            run.note(ops, Some("failed"), facts)?;
            removed?;
            match other {
                Err(error) => Err(error.context(format!("batch {batch_id} did not start; its Pod was terminated"))),
                Ok(_) => bail!("batch {batch_id} did not start: {reason}; its Pod was terminated"),
            }
        }
    }
}

/// What a caller must do about a run that is `booting`, and what happens
/// if it does nothing. Said in full because the run does not start itself.
fn booting_next(run: &Run) -> String {
    format!(
        "NOT STARTED YET: the Pod exists and bills, and no work runs on it until you call show_batch with this \
         batch_id. Call it about once a minute until state is running; the call that finds the Pod answering \
         starts the run (the storage token can only be handed over from this machine). If nothing calls \
         show_batch, the Pod ends itself at {} with no work done, having billed until then; the run is then \
         recorded as failed by the next show_batch",
        run.text("start_by")
    )
}

/// The recipe a booting run was started from, unchanged since.
fn reload(run: &Run) -> Result<Job> {
    let job = job(&json!({
        "recipe": run.text("recipe_path"), "bucket": run.text("bucket"), "prefix": run.text("prefix"),
        "max_run_s": run.detail["max_run_s"], "local_dir": run.detail["local_dir"],
    }))?;
    ensure!(
        job.digest() == run.text("sha256"),
        "the recipe's scripts changed since batch {} was requested: stop it and run again",
        run.text("batch_id")
    );
    Ok(job)
}

fn show(ops: &Ops, runpod: &Runpod, outside: &dyn Outside, args: &Value) -> Result<Value> {
    let mut run = find_run(ops, args["batch_id"].as_str().unwrap_or_default())?;
    let local = run.detail["local_dir"].is_string();
    if local {
        ensure!(!ops.actor.starts_with("mcp"), "local transfers require the CLI");
        ensure!(args["upload"] != true, "local transfers do not use bucket uploads");
    }
    let output = args["output"].as_str().unwrap_or_default().to_string();
    ensure!(
        output.is_empty() || colab_jobs::plain_path(&output),
        "output is a file name in the run"
    );
    let batch_id = run.text("batch_id").to_string();
    if run.pod_gone() {
        return Ok(run.summary());
    }
    let Some(pod_id) = run.detail["pod_id"].as_str().map(str::to_string) else {
        // The create was never confirmed: look for the Pod by its name.
        if pods_of(runpod, &run)?.is_empty() {
            run.note(ops, None, json!({"pod": "gone"}))?;
        }
        let mut result = run.summary();
        result["next"] = json!("the Pod's creation was never confirmed: batch stop removes it if it exists");
        return Ok(result);
    };
    // The Pod as RunPod has it now. One that is gone, or no longer
    // running, has ended: what it stored says how.
    let pod = match runpod.instance(&pod_id) {
        Ok(pod) if !["TERMINATED", "EXITED", "ERROR"].contains(&pod.status.as_str()) => Some(pod),
        Ok(_) => None,
        Err(error) if provider::status_of(&error) == Some(404) => None,
        Err(error) => return Err(error.context(format!("cannot read Pod {pod_id} of batch {batch_id}"))),
    };
    let Some(pod) = pod else {
        // A run that was never started left nothing in the bucket to say
        // how it ended, so the reason is said here.
        let never_started = run.outcome == "booting";
        remove_pods(ops, runpod, &mut run)?;
        let stored = close(ops, &mut run, if never_started { "failed" } else { "interrupted" })?;
        if never_started && stored.is_null() {
            run.note(ops, None, json!({"reason": NEVER_STARTED}))?;
        }
        let mut result = run.summary();
        for key in ["stage", "exit_code", "reason"] {
            if !stored[key].is_null() {
                result[key] = stored[key].clone();
            }
        }
        if local {
            return Ok(result);
        }
        result["results"] = json!(format!(
            "gs://{}/{}/{}/",
            run.text("bucket"),
            run.text("prefix"),
            run.text("output_folder")
        ));
        return Ok(result);
    };
    // A long run outlives the token it started with, so an upload asked
    // for here is made with a token minted now; so is a late start.
    let fresh = |needed: bool| -> Result<String> {
        if needed && !local {
            required_token(ops)
        } else {
            Ok(String::new())
        }
    };
    if run.outcome == "booting" {
        let job = reload(&run)?;
        if let Some(waiting) = start_on(outside, &run, &pod, &fresh(true)?, &job)? {
            let mut result = run.summary();
            if now() - run.time > BOOT_LIMIT_S {
                remove_pods(ops, runpod, &mut run)?;
                let reason = format!("the Pod did not answer over SSH in time: {waiting}");
                run.note(ops, Some("failed"), json!({"pod": "gone", "reason": reason}))?;
                result = run.summary();
            } else {
                result["pod_status"] = json!(pod.status);
                result["boot"] = json!(waiting);
                result["boot_s"] = json!((now() - run.time).round());
                result["next"] = json!(booting_next(&run));
            }
            return Ok(result);
        }
        run.note(ops, Some("started"), json!({}))?;
    }
    let dir = run_dir(&batch_id);
    if args["upload"] == true {
        let printed = outside.python(&pod, &fresh(true)?, &colab_jobs::ask(&dir, "--upload", &[], true))?;
        colab_jobs::launcher_line(&printed)?;
    }
    let words = [args["log_bytes"].as_i64().unwrap_or(2000).to_string(), output];
    let read = || {
        outside
            .python(&pod, "", &colab_jobs::ask(&dir, "--status", &words, false))
            .and_then(|printed| colab_jobs::launcher_line(&printed))
            .with_context(|| format!("cannot read batch {batch_id} on Pod {pod_id}"))
    };
    let mut seen = read()?;
    if local {
        let mut result = run.summary();
        if let Some(outcome) = outcome_of(seen["state"].as_str().unwrap_or_default()) {
            let path = local::collect(outside, &pod, &run, outcome == "ok")?;
            run.note(ops, Some(outcome), json!({"results":path}))?;
            remove_pods(ops, runpod, &mut run)?;
            run.note(ops, None, json!({"pod":"gone"}))?;
            result = run.summary();
        } else {
            result["next"] = json!(local::NEXT);
        }
        for key in REPORTED {
            if !seen[*key].is_null() {
                result[*key] = seen[*key].clone();
            }
        }
        return Ok(result);
    }
    let unstored = |seen: &Value| {
        outcome_of(seen["state"].as_str().unwrap_or_default()).is_some() && seen["storage"]["state"] != "ok"
    };
    // Ended with outputs still on the Pod: the usual cause is a run that
    // outlived its token, and until they are stored the Pod waits, billing,
    // for its delete-by time. So this read sends a fresh token unasked,
    // once. If that cannot be done, the result says what is left to do.
    if unstored(&seen)
        && args["upload"] != true
        && let Ok(token) = fresh(true)
        && outside
            .python(&pod, &token, &colab_jobs::ask(&dir, "--upload", &[], true))
            .is_ok()
    {
        seen = read()?;
    }
    let state = seen["state"].as_str().unwrap_or_default().to_string();
    let stored = seen["storage"]["state"] == "ok";
    if let Some(outcome) = outcome_of(&state)
        && run.open()
    {
        run.note(ops, Some(outcome), json!({}))?;
    }
    // Ended with its outputs in the bucket: nothing is left to wait for.
    // The Pod is ending itself; it is terminated here as well, so its end
    // does not rest on that alone.
    let ended = outcome_of(&state).is_some();
    if ended && stored {
        remove_pods(ops, runpod, &mut run)?;
        run.note(ops, None, json!({"pod": "gone"}))?;
    }
    let mut result = run.summary();
    for key in REPORTED {
        if !seen[*key].is_null() {
            result[*key] = seen[*key].clone();
        }
    }
    if ended && !stored {
        result["next"] = json!(format!(
            "the outputs are not all in the bucket, and sending a fresh token did not store them: check the \
             storage token and call show_batch with upload; the Pod bills until then, and it and its disk are \
             removed at {} whether or not the outputs are stored",
            run.text("stop_at")
        ));
    }
    Ok(result)
}

/// What a read or a stop answers when RunPod said the run's Pod is in the
/// middle of ending: the run as the ledger has it, and what to do. An error
/// that is anything else is passed on.
fn or_ending(ops: &Ops, args: &Value, answer: Result<Value>) -> Result<Value> {
    let error = match answer {
        Err(error) if ending(&error) => error,
        other => return other,
    };
    let Ok(run) = find_run(ops, args["batch_id"].as_str().unwrap_or_default()) else {
        return Err(error);
    };
    let mut result = run.summary();
    // A run whose end was already read keeps that state; one still open
    // is on its way to an end the next read will name.
    if run.open() {
        result["state"] = json!("ending");
    }
    result["pod"] = json!("ending");
    result["next"] = json!(format!(
        "the Pod is ending: RunPod answered a conflict (HTTP 409), which it does while a Pod shuts down. Nothing \
         failed. Call show_batch again in a few seconds to record how the run ended; the Pod is gone by {} at the \
         latest",
        run.text("stop_at")
    ));
    Ok(result)
}

fn stop(ops: &Ops, runpod: &Runpod, args: &Value) -> Result<Value> {
    let mut run = find_run(ops, args["batch_id"].as_str().unwrap_or_default())?;
    if run.pod_gone() {
        return Ok(json!({"batch_id": run.text("batch_id"), "terminated": [], "state": run.state()}));
    }
    let ids = remove_pods(ops, runpod, &mut run)?;
    let outcome = run.open().then_some("stopped");
    run.note(ops, outcome, json!({"pod": "gone"}))?;
    Ok(json!({"batch_id": run.text("batch_id"), "terminated": ids, "state": run.state()}))
}

/// `time` is how long this call may spend staging inputs and waiting for
/// the Pod before it must answer: short for an agent, long for a person.
pub fn call(ops: &Ops, tool: &str, args: &Value, time: Duration) -> Result<Value> {
    // Everything that can be refused without the network is refused first.
    ensure!(
        !ops.actor.starts_with("mcp") || args.get("local_dir").is_none(),
        "local transfers require the CLI"
    );
    let work = match tool {
        "plan_batch" | "run_batch" => Some(job(args)?),
        "show_batch" | "stop_batch" => {
            find_run(ops, args["batch_id"].as_str().unwrap_or_default())?;
            None
        }
        _ => bail!("unknown batch operation"),
    };
    let runpod = Runpod::new(&ops.settings)?;
    let outside = Live { ops, runpod: &runpod };
    // Whatever is asked, a run past its time is ended first.
    let swept = sweep(ops, &runpod)?;
    let mut result = match (tool, &work) {
        ("plan_batch", Some(job)) => plan(ops, &runpod, &outside, job),
        ("run_batch", Some(job)) => run(ops, &runpod, &outside, job, time),
        ("show_batch", _) => or_ending(ops, args, show(ops, &runpod, &outside, args)),
        ("stop_batch", _) => or_ending(ops, args, stop(ops, &runpod, args)),
        _ => Err(anyhow!("unknown batch operation")),
    }?;
    if !swept.is_empty() {
        result["ended_overdue"] = json!(swept);
    }
    Ok(result)
}

pub mod sessions;

#[cfg(test)]
mod tests;

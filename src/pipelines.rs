//! A pipeline: batch recipes run as one chain, where each step's product
//! becomes the next step's input. An image becomes a mesh, the mesh a
//! low-poly mesh, that a rig; nobody carries a file from one to the next.
//!
//! What may feed what is read from the recipes and nothing else: a step's
//! `product` (a kind and a file) feeds the next step only through a `takes`
//! of exactly that kind. A mesh feeds a step that takes a mesh. A rig feeds
//! only a step that takes a rig (one that animates it), not one that takes
//! a mesh, though the file is a GLB too. Whatever else a step takes, the
//! caller stages.
//!
//! Each step is an ordinary run with a folder of its own,
//! `PREFIX/N-RECIPE/`, so everything that reads a run reads a step. The
//! pipeline's own record is `PREFIX/pipeline.json`, and the ledger.
//!
//! On a Colab session the whole chain is queued at once. Each later step
//! names the run it `needs`; the session's supervisor starts it when that
//! run finishes and ends it unstarted when that run fails
//! (colab_session.py), and its launcher takes the product as its input
//! (colab_launcher.py). No client call is needed in between.
//!
//! With `many` the chain is of the recipes' many-items forms: the caller
//! stages one archive of named files, each step works through every item
//! in one run, and the archive of one step's products is the next step's
//! input (`BatchRecipe::many_form`). The steps, their folders and their
//! runs are the same; only the files that pass between them differ.
//!
//! On RunPod each step is a Pod of its own, and a Pod costs money, so one
//! is only ever created by `run_pipeline`, which asks for the powers and
//! the confirmation a spend needs. `show_pipeline` says when the next step
//! is due; `run_pipeline` again, with the same arguments, starts it.

use std::{path::Path, time::Duration};

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::{
    batches,
    colab::{Client, Colab},
    colab_jobs, colab_sessions, defaults,
    ledger::{now, rfc3339},
    ops::Ops,
    recipe::{self, BatchRecipe, OUTPUT_USES},
    storage::{self, Store},
    verified,
};

/// The fewest and the most seconds one step may be given: what both a
/// Colab run and a RunPod batch run accept. (table: `max_run_s`)
pub const MIN_STEP_S: i64 = 600;
pub const MAX_STEP_S: i64 = colab_jobs::MAX_RUN_S;
pub const STEP_S: i64 = 3600;
pub const TARGETS: &[&str] = &["colab", "runpod"];
/// A chain longer than this is a mistake, not an asset.
const MOST_STEPS: usize = 8;

/// The product of the step before, as this step's input.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Feed {
    /// The file the step before writes, in its output folder.
    pub file: String,
    pub folder: String,
    /// The input file this step reads it as.
    pub name: String,
}

pub(crate) struct Step {
    /// Its place in the chain, from 1.
    pub n: usize,
    pub recipe: BatchRecipe,
    /// The recipe.ini it was loaded from.
    pub path: String,
    pub feed: Option<Feed>,
}

impl Step {
    /// The step's own folder under the pipeline's.
    fn folder(&self) -> String {
        format!("{}-{}", self.n, self.recipe.name)
    }

    /// The inputs nothing in the chain supplies: the caller's own.
    fn caller_inputs(&self) -> Vec<&recipe::Port> {
        let fed = self.feed.as_ref().map(|feed| feed.name.as_str());
        self.recipe
            .takes
            .iter()
            .filter(|port| Some(port.file.as_str()) != fed)
            .collect()
    }
}

fn extension(file: &str) -> &str {
    file.rsplit_once('.').map_or("", |(_, ext)| ext)
}

/// How a step is fed by the one before, or why it cannot be. Strict: the
/// kinds must be the same word, and the files the same format.
fn link(before: &BatchRecipe, after: &BatchRecipe, n: usize) -> Result<Feed> {
    let takes = || {
        let ports: Vec<String> = after
            .takes
            .iter()
            .map(|port| format!("{} ({})", port.kind, port.file))
            .collect();
        match ports.is_empty() {
            true => "declares nothing it takes".to_string(),
            false => format!("takes {}", ports.join(", ")),
        }
    };
    let Some(product) = &before.product else {
        bail!(
            "step {} ({}) declares no product, so nothing can follow it: step {n} ({}) {}",
            n - 1,
            before.name,
            after.name,
            takes()
        );
    };
    let matching: Vec<&recipe::Port> = after.takes.iter().filter(|port| port.kind == product.kind).collect();
    let [port] = matching[..] else {
        bail!(
            "step {} ({}) produces a {} ({}), and step {n} ({}) {}: a step is fed only by a product of the kind it \
             takes",
            n - 1,
            before.name,
            product.kind,
            product.file,
            after.name,
            takes()
        );
    };
    ensure!(
        extension(&product.file).eq_ignore_ascii_case(extension(&port.file)),
        "step {} ({}) writes {} and step {n} ({}) reads {}: the same kind, in different formats",
        n - 1,
        before.name,
        product.file,
        after.name,
        port.file
    );
    // What may not leave private study is not fed to a step whose outputs
    // carry plain names.
    ensure!(
        before.output_use != "private-study" || after.output_use == "private-study",
        "step {} ({}) is private-study: its product may not feed step {n} ({}), whose outputs are {}",
        n - 1,
        before.name,
        after.name,
        after.output_use
    );
    Ok(Feed {
        file: product.file.clone(),
        folder: before.output_folder().to_string(),
        name: port.file.clone(),
    })
}

/// Recipes, in order, as a checked chain.
pub(crate) fn chain(recipes: Vec<(BatchRecipe, String)>) -> Result<Vec<Step>> {
    ensure!(!recipes.is_empty(), "a pipeline has at least one step");
    ensure!(recipes.len() <= MOST_STEPS, "a pipeline has at most {MOST_STEPS} steps");
    let mut steps: Vec<Step> = Vec::new();
    for (index, (recipe, path)) in recipes.into_iter().enumerate() {
        let feed = match steps.last() {
            Some(before) => Some(link(&before.recipe, &recipe, index + 1)?),
            None => None,
        };
        steps.push(Step {
            n: index + 1,
            recipe,
            path,
            feed,
        });
    }
    Ok(steps)
}

/// How restricted a use is: later in `OUTPUT_USES` is more so.
fn rank(output_use: &str) -> usize {
    OUTPUT_USES
        .iter()
        .position(|known| *known == output_use)
        .unwrap_or(OUTPUT_USES.len())
}

/// What the whole chain's result may be used for: the most restrictive
/// use of any step, and every step's restriction, since a product carries
/// the terms of everything it was made from.
pub(crate) fn roll_up(steps: &[Step]) -> Value {
    let most = steps
        .iter()
        .map(|step| step.recipe.output_use.as_str())
        .max_by_key(|output_use| rank(output_use))
        .unwrap_or("private-study");
    let restrictions: Vec<Value> = steps
        .iter()
        .filter(|step| !step.recipe.restriction.is_empty())
        .map(|step| json!({"step": step.n, "recipe": step.recipe.name, "restriction": step.recipe.restriction}))
        .collect();
    json!({
        "output_use": most,
        "set_by": steps.iter().filter(|step| step.recipe.output_use == most).map(|step| step.recipe.name.as_str())
            .collect::<Vec<_>>(),
        "restrictions": restrictions,
        "meaning": match most {
            "releasable" => "every step's licence allows release; keep each licence's notices",
            "owner-accepted" => "development and prototyping: at least one step is under terms the owner has \
                                 accepted for that use only. Not for a shipping asset pipeline unless the owner \
                                 decides so",
            _ => "private study only: the outputs are marked and must not enter any asset pipeline",
        },
    })
}

/// A named definition: `[pipeline]` with `name`, `title` and `steps`.
struct Definition {
    name: String,
    title: String,
    steps: Vec<String>,
}

fn definition(path: &Path) -> Result<Definition> {
    let text = std::fs::read_to_string(path).map_err(|_| anyhow!("cannot read the pipeline's file"))?;
    let all = recipe::sections(&text)?;
    let head = all
        .get("pipeline")
        .context("a pipeline's file has a [pipeline] section")?;
    if let Some(extra) = head
        .keys()
        .find(|key| !["name", "title", "steps"].contains(&key.as_str()))
    {
        bail!("[pipeline] has no setting `{extra}`: name, title and steps");
    }
    let steps: Vec<String> = head
        .get("steps")
        .map(|steps| {
            steps
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default();
    let name = head.get("name").cloned().unwrap_or_default();
    ensure!(defaults::is_name(&name), "[pipeline] `name` is a plain name");
    ensure!(
        !steps.is_empty() && steps.iter().all(|step| defaults::is_name(step)),
        "[pipeline] `steps` names batch recipes, in order, separated by commas"
    );
    Ok(Definition {
        name,
        title: head.get("title").cloned().unwrap_or_default(),
        steps,
    })
}

/// The pipelines defined beside the recipes, by name.
fn defined(ops: &Ops) -> Vec<Value> {
    let Some(dir) = defaults::recipes_dir(&ops.settings) else {
        return Vec::new();
    };
    let mut found: Vec<Value> = std::fs::read_dir(dir.join("pipelines"))
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "ini"))
        .filter_map(|entry| definition(&entry.path()).ok())
        .map(|d| json!({"pipeline": d.name, "title": d.title, "steps": d.steps}))
        .collect();
    found.sort_by_key(|d| d["pipeline"].as_str().unwrap_or_default().to_string());
    found
}

/// The chain a call asks for: a defined pipeline, by name or by its file,
/// or the recipes listed in `steps`. Its name, and the checked steps.
fn asked(ops: &Ops, args: &Value) -> Result<(String, Vec<Step>)> {
    let listed: Vec<&str> = args["steps"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    let many = args["many"] == true;
    let load = |path: String| -> Result<(BatchRecipe, String)> {
        let (recipe, _) = recipe::load_batch(&path).with_context(|| format!("step `{path}`"))?;
        // The chain is checked and fed as the form it will run in.
        let recipe = if many { recipe.many_form()? } else { recipe };
        Ok((recipe, path))
    };
    let (name, recipes) = match (args["pipeline"].as_str().filter(|s| !s.is_empty()), listed.is_empty()) {
        (Some(_), false) => bail!("give `pipeline`, a defined chain, or `steps`, your own: not both"),
        (None, true) => bail!("give `pipeline`, a defined chain (list_pipelines names them), or `steps`"),
        (Some(word), true) => {
            let file = match defaults::is_name(word) {
                true => {
                    let dir = defaults::recipes_dir(&ops.settings).with_context(|| {
                        format!(
                            "`{word}` names a pipeline, and no recipes folder is configured: give the path to its \
                             file, or set the folder once with `modelpnt config set batch --recipes-dir FOLDER`"
                        )
                    })?;
                    let file = dir.join("pipelines").join(format!("{word}.ini"));
                    ensure!(
                        file.is_file(),
                        "there is no pipeline `{word}`: list_pipelines names them"
                    );
                    file
                }
                false => Path::new(word).to_path_buf(),
            };
            let found = definition(&file)?;
            // Its steps are the recipes beside it: recipes/pipelines/X.ini
            // names recipes/STEP/recipe.ini.
            let root = file
                .parent()
                .and_then(Path::parent)
                .context("a pipeline's file is in the recipes folder's `pipelines`")?;
            let recipes = found
                .steps
                .iter()
                .map(|step| load(defaults::path_text(&root.join(step).join("recipe.ini"))))
                .collect::<Result<Vec<_>>>()?;
            (found.name, recipes)
        }
        (None, false) => {
            let recipes = listed
                .iter()
                .map(|step| load(defaults::recipe_path(&ops.settings, step)?))
                .collect::<Result<Vec<_>>>()?;
            ("adhoc".to_string(), recipes)
        }
    };
    Ok((name, chain(recipes)?))
}

/// Where a pipeline's files go, checked.
struct Place {
    bucket: String,
    prefix: String,
}

impl Place {
    fn of(args: &Value, steps: &[Step]) -> Result<Place> {
        let text = |name: &str| args[name].as_str().unwrap_or_default().to_string();
        let place = Place {
            bucket: text("bucket"),
            prefix: text("prefix"),
        };
        ensure!(
            storage::bucket_name(&place.bucket),
            "bucket is a Cloud Storage bucket name, without gs://"
        );
        ensure!(
            storage::prefix_name(&place.prefix) && steps.iter().all(|step| storage::prefix_name(&place.step(step))),
            "prefix is a short path of plain names, such as art/stump-01"
        );
        Ok(place)
    }

    fn step(&self, step: &Step) -> String {
        format!("{}/{}", self.prefix, step.folder())
    }

    /// The pipeline's id follows from where its files are, so the same
    /// folder is the same pipeline however often it is run.
    fn id(&self) -> String {
        let hash = Sha256::digest(format!("gs://{}/{}", self.bucket, self.prefix));
        format!("p-{}", &format!("{hash:x}")[..12])
    }

    fn product(&self, steps: &[Step]) -> Value {
        let last = steps.last().expect("a chain has a step");
        match &last.recipe.product {
            Some(port) => json!({
                "kind": port.kind, "file": port.file,
                "path": format!("gs://{}/{}/{}/{}", self.bucket, self.step(last), last.recipe.output_folder(),
                    port.file),
            }),
            None => json!({"folder": format!("gs://{}/{}/{}/", self.bucket, self.step(last),
                last.recipe.output_folder())}),
        }
    }
}

fn target(args: &Value) -> &str {
    args["target"].as_str().unwrap_or("colab")
}

fn step_time(args: &Value) -> i64 {
    args["max_run_s"].as_i64().unwrap_or(STEP_S)
}

/// What the caller must put in the bucket before the chain can start, with
/// the call that puts it there.
fn caller_inputs(place: &Place, steps: &[Step]) -> Vec<Value> {
    let mut wanted = Vec::new();
    for step in steps {
        for port in step.caller_inputs() {
            wanted.push(json!({
                "step": step.n, "kind": port.kind, "file": port.file,
                "to": format!("gs://{}/{}/inputs/{}", place.bucket, place.step(step), port.file),
                "send_with": {"tool": "send_input", "args": {
                    "prefix": place.step(step), "name": port.file,
                    if port.kind == "prompt" { "text" } else { "path" }:
                        if port.kind == "prompt" { "THE PROMPT" } else { "A PATH ON THE MACHINE MODELPNT RUNS ON" },
                    "confirm": true,
                }},
            }));
        }
    }
    wanted
}

/// What a run of this chain would do. Reads the recipes, the capability
/// record and the ledger; asks no provider and no bucket anything.
fn plan(ops: &Ops, args: &Value) -> Result<Value> {
    let (name, steps) = asked(ops, args)?;
    let place = Place::of(args, &steps)?;
    let target = target(args);
    let record = verified::record();
    let mut problems: Vec<String> = Vec::new();
    let mut measured_s = 0;
    let mut unmeasured = Vec::new();
    let shown: Vec<Value> = steps
        .iter()
        .map(|step| {
            let recipe = &step.recipe;
            match record.total_s(&recipe.name) {
                Some(seconds) => measured_s += seconds,
                None => unmeasured.push(recipe.name.clone()),
            }
            if target == "colab" && !recipe.accelerators.iter().any(|gpu| gpu == colab_sessions::ACCELERATOR) {
                problems.push(format!(
                    "step {} ({}) does not run on a session's {}",
                    step.n,
                    recipe.name,
                    colab_sessions::ACCELERATOR
                ));
            }
            if !record.passed(&recipe.name, target) {
                problems.push(format!(
                    "step {} ({}) has no finished live run on {target}: {}",
                    step.n,
                    recipe.name,
                    record.of(&recipe.name)[target]["result"].as_str().unwrap_or("not run")
                ));
            }
            json!({
                "step": step.n, "recipe": recipe.name, "prefix": place.step(step),
                "takes": recipe.takes.iter().map(recipe::Port::summary).collect::<Vec<_>>(),
                "fed_by": step.feed.as_ref().map(|feed| json!({"step": step.n - 1, "file": feed.file,
                    "as": feed.name})),
                "product": recipe.product.as_ref().map(recipe::Port::summary),
                "licence": recipe.licence, "output_use": recipe.output_use,
                "min_vram_gb": recipe.min_vram_gb, "exclusive": recipe.exclusive,
                "staged_for_you": recipe.fetch.iter().map(|fetch| fetch.input.as_str()).collect::<Vec<_>>(),
                "verified": record.of(&recipe.name),
            })
        })
        .collect();
    let on = match target {
        "colab" => {
            let live = colab_sessions::live_sessions(ops)?;
            match live.first() {
                Some(session) => json!({
                    "target": "colab", "session": session,
                    "how": "every step is queued on this session at once; each starts by itself when the step \
                            before it finishes, with no call in between",
                    "note": "per the ledger: show_session asks Colab whether it is still there",
                }),
                None => json!({
                    "target": "colab", "session": null,
                    "how": "run_pipeline never allocates a runtime: start one first",
                    "first": {"tool": "start_session", "args": {"confirm": true}},
                }),
            }
        }
        _ => json!({
            "target": "runpod",
            "how": "each step is a Pod of its own. run_pipeline starts the first; when show_pipeline says the next \
                    is due, run_pipeline again with the same arguments starts it, because creating a Pod spends",
            "calls": steps.len(),
            // What the caller asked of every step's Pod, said back. The GPU
            // is checked against each step's recipe when its Pod is made.
            "secure": args["secure"] == true, "gpu": args["gpu"],
        }),
    };
    Ok(json!({
        "dry_run": true,
        "plan": {
            "pipeline": name, "pipeline_id": place.id(), "bucket": place.bucket, "prefix": place.prefix,
            "many": args["many"] == true,
            "steps": shown,
            "use": roll_up(&steps),
            "you_stage": caller_inputs(&place, &steps),
            "runs": on,
            "max_run_s": step_time(args),
            "expected": {
                "measured_s": measured_s, "unmeasured": unmeasured,
                "note": "whole runs as measured on a fresh machine, install included; a step whose recipe already \
                         ran on the same session skips its install. A step with no measured run is not counted",
            },
            "final_product": place.product(&steps),
            "record": format!("gs://{}/{}/{}", place.bucket, place.prefix, storage::PIPELINE_RECORD),
            "problems": problems,
        },
        "defaults": defaults::summary(&ops.settings),
        "next": "send what you_stage lists, then run_pipeline with the same arguments and confirm",
    }))
}

/// A pipeline as the ledger last recorded it.
struct Record {
    detail: Value,
    outcome: String,
    time: f64,
}

impl Record {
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

    fn steps(&self) -> Vec<Value> {
        self.detail["steps"].as_array().cloned().unwrap_or_default()
    }

    fn summary(&self) -> Value {
        json!({
            "pipeline_id": self.text("pipeline_id"), "pipeline": self.detail["pipeline"], "state": self.state(),
            "target": self.detail["target"], "started": rfc3339(self.time),
            "bucket": self.detail["bucket"], "prefix": self.detail["prefix"],
            "steps": self.steps().iter().map(|step| json!({"step": step["step"], "recipe": step["recipe"],
                "state": step["state"], "run_id": step["run_id"]})).collect::<Vec<_>>(),
            "output_use": self.detail["output_use"], "final_product": self.detail["final_product"],
        })
    }
}

fn records(ops: &Ops) -> Result<Vec<Record>> {
    let mut records: Vec<Record> = Vec::new();
    for (time, outcome, detail) in ops.ledger.pipeline_events()? {
        match records
            .iter_mut()
            .find(|record| record.detail["pipeline_id"] == detail["pipeline_id"])
        {
            // Each event carries the whole record: the last is the pipeline now.
            Some(record) => {
                record.outcome = outcome;
                record.detail = detail;
            }
            None => records.push(Record { detail, outcome, time }),
        }
    }
    Ok(records)
}

fn find(ops: &Ops, pipeline_id: &str) -> Result<Record> {
    records(ops)?
        .into_iter()
        .find(|record| record.text("pipeline_id") == pipeline_id)
        .with_context(|| format!("there is no pipeline `{pipeline_id}` in this ledger: see list_pipelines"))
}

/// Every pipeline in the ledger, newest first. No provider call.
pub fn runs(ops: &Ops) -> Result<Vec<Value>> {
    Ok(records(ops)?.iter().rev().map(Record::summary).collect())
}

/// The few newest, for `status`.
pub(crate) fn recent(ops: &Ops, most: usize) -> Result<Vec<Value>> {
    Ok(runs(ops)?.into_iter().take(most).collect())
}

/// The pipelines defined beside the recipes, for `list_pipelines`.
pub fn definitions(ops: &Ops) -> Vec<Value> {
    defined(ops)
}

/// Whether a step's state means its run has not ended.
fn open(state: &str) -> bool {
    matches!(
        state,
        "queued" | "running" | "requested" | "booting" | "starting" | "unknown"
    )
}

fn ended_badly(state: &str) -> bool {
    !open(state) && !matches!(state, "finished" | "not started" | "")
}

/// A step's state as the ledger last saw its run. Asks no provider.
fn recorded_state(ops: &Ops, target: &str, run_id: &str) -> Result<String> {
    Ok(match target {
        "colab" => colab_jobs::ledger_runs(ops)?
            .iter()
            .find(|run| run.text("colab_id") == run_id)
            .map(|run| run.state().to_string()),
        _ => batches::recorded(ops)?
            .iter()
            .find(|run| run["batch_id"] == run_id)
            .and_then(|run| run["state"].as_str().map(str::to_string)),
    }
    .unwrap_or_else(|| "not started".to_string()))
}

/// The pipeline's state, from its steps'.
fn overall(steps: &[Value]) -> &'static str {
    let state = |step: &Value| step["state"].as_str().unwrap_or_default().to_string();
    if steps.iter().all(|step| state(step) == "finished") {
        "finished"
    } else if steps.iter().any(|step| ended_badly(&state(step))) {
        "failed"
    } else if steps.iter().any(|step| open(&state(step))) {
        "running"
    } else {
        // Some finished, the next not started: a RunPod chain between
        // Pods, or a chain whose inputs are still being staged.
        "waiting"
    }
}

/// The ledger's outcome for a pipeline's state.
fn outcome_of(state: &str) -> &str {
    match state {
        "finished" => "ok",
        "failed" => "failed",
        "stopped" => "stopped",
        _ => "started",
    }
}

/// Record the pipeline as it now stands, in the ledger and, as far as the
/// bucket can be written, in `pipeline.json`. Returns whether the bucket
/// took it: the ledger is the record either way.
fn save(ops: &Ops, detail: &mut Value, state: &str) -> Result<bool> {
    detail["state"] = json!(state);
    detail["updated"] = json!(rfc3339(now()));
    ops.ledger
        .record(&ops.actor, None, "run_pipeline", outcome_of(state), detail.clone())?;
    let (bucket, prefix) = (
        detail["bucket"].as_str().unwrap_or_default(),
        detail["prefix"].as_str().unwrap_or_default(),
    );
    Ok(storage::Bucket::new(&ops.settings, bucket, prefix)
        .and_then(|bucket| bucket.put_record(detail))
        .is_ok())
}

/// What is outside this process: Colab, and RunPod's batch runs.
pub(crate) struct Outside<'a> {
    pub colab: Option<&'a dyn Colab>,
    pub batch: &'a dyn Fn(&str, &Value) -> Result<Value>,
}

impl Outside<'_> {
    fn colab(&self) -> Result<&dyn Colab> {
        self.colab.context(
            "a Colab pipeline needs `project`, the quota project: give it, or set a default once at a terminal \
             with `modelpnt config set colab --project PROJECT`",
        )
    }
}

/// Refuse a start while the caller's own inputs are not in the bucket: a
/// step would otherwise be queued, or a Pod paid for, only to fail.
fn check_inputs(ops: &Ops, place: &Place, steps: &[&Step]) -> Result<()> {
    for step in steps {
        let bucket = storage::Bucket::new(&ops.settings, &place.bucket, &place.step(step))?;
        for port in step.caller_inputs() {
            ensure!(
                bucket.exists(&format!("inputs/{}", port.file))?,
                "step {} ({}) reads {}, which is not in the bucket: nothing was started. Put it there with \
                 send_input (prefix {}, name {}), then call run_pipeline again",
                step.n,
                step.recipe.name,
                port.file,
                place.step(step),
                port.file
            );
        }
    }
    Ok(())
}

/// The record a run begins from: the chain, with each step's last run
/// carried over from an earlier run of the same folder, unless `fresh`.
fn begin(ops: &Ops, args: &Value, name: &str, place: &Place, steps: &[Step]) -> Result<Value> {
    let target = target(args);
    let before = records(ops)?
        .into_iter()
        .find(|record| record.text("pipeline_id") == place.id());
    let mut shown = Vec::new();
    for step in steps {
        let mut entry = json!({
            "step": step.n, "recipe": step.recipe.name, "prefix": place.step(step),
            "output_folder": step.recipe.output_folder(), "run_id": null, "state": "not started",
        });
        // The same recipe at the same place, on the same platform: its
        // run is this step's. Anything else is a different chain.
        let earlier = before.as_ref().filter(|_| args["fresh"] != true).and_then(|record| {
            record
                .steps()
                .into_iter()
                .find(|old| old["step"] == entry["step"] && old["recipe"] == entry["recipe"])
                .filter(|_| record.detail["target"] == target)
        });
        if let Some(run_id) = earlier.as_ref().and_then(|old| old["run_id"].as_str()) {
            let state = recorded_state(ops, target, run_id)?;
            if state == "finished" || open(&state) {
                entry["run_id"] = json!(run_id);
                entry["state"] = json!(state);
                entry["kept"] = json!(true);
            }
        }
        shown.push(entry);
    }
    // A step after one that must run again runs again too: its input changes.
    let mut rerun = false;
    for entry in &mut shown {
        if rerun {
            entry["run_id"] = Value::Null;
            entry["state"] = json!("not started");
            entry.as_object_mut().expect("an object").remove("kept");
        }
        rerun |= entry["run_id"].is_null();
    }
    let call = json!({
        "pipeline": args["pipeline"], "steps": args["steps"], "bucket": place.bucket, "prefix": place.prefix,
        "target": target, "max_run_s": step_time(args), "confirm": true,
        "many": if args["many"] == true { json!(true) } else { Value::Null },
        "secure": if args["secure"] == true { json!(true) } else { Value::Null },
        "gpu": args["gpu"],
    });
    Ok(json!({
        "pipeline_id": place.id(), "pipeline": name, "target": target,
        "bucket": place.bucket, "prefix": place.prefix, "max_run_s": step_time(args),
        "many": args["many"] == true,
        "steps": shown, "output_use": roll_up(steps)["output_use"],
        "restrictions": roll_up(steps)["restrictions"],
        "final_product": place.product(steps),
        "again": {"tool": "run_pipeline", "args": crate::table::compact(call)},
    }))
}

/// Queue every step that has no run yet on a Colab session, each needing
/// the one before it. Nothing is allocated.
fn run_on_colab(
    ops: &Ops,
    client: &dyn Colab,
    args: &Value,
    place: &Place,
    steps: &[Step],
    detail: &mut Value,
    time: Duration,
) -> Result<Value> {
    let mut live = client.runtimes()?;
    let swept = colab_sessions::sweep(ops, client, &mut live)?;
    let mut session_id = match args["session_id"].as_str() {
        Some(id) => id.to_string(),
        None => {
            let sessions = colab_sessions::live_sessions(ops)?;
            let present: Vec<&Value> = sessions
                .iter()
                .filter(|session| live.iter().any(|r| r["name"] == session["runtime"]))
                .collect();
            match (&present[..], args["renew"] == true) {
                ([one], _) => one["session_id"].as_str().unwrap_or_default().to_string(),
                ([], true) => colab_sessions::sessions(ops)?
                    .first()
                    .and_then(|s| s["session_id"].as_str().map(str::to_string))
                    .context(
                        "no session has ever been started to renew: call start_session with confirm, then \
                         run_pipeline again",
                    )?,
                ([], false) => bail!(
                    "no Colab session is up, and run_pipeline never allocates one: nothing was queued. Call \
                     start_session with confirm (plan_session shows the limits it would get), then run_pipeline \
                     again with the same arguments; or pass renew to start a new session like the last one; or \
                     pass target runpod"
                ),
                _ => bail!("more than one Colab session is up: say which with session_id (list_sessions)"),
            }
        }
    };
    let todo: Vec<&Step> = steps
        .iter()
        .filter(|step| detail["steps"][step.n - 1]["run_id"].is_null())
        .collect();
    check_inputs(ops, place, &todo)?;
    let mut answer = json!({});
    let mut renewed = Value::Null;
    for step in &todo {
        let index = step.n - 1;
        let job_args = json!({
            "recipe": step.path, "detach": true, "max_run_s": step_time(args),
            "bucket": place.bucket, "prefix": place.step(step), "session_id": session_id,
            // Only the first submission may start a session; the rest
            // join the one it left.
            "renew": args["renew"] == true && renewed.is_null(),
        });
        let mut job = colab_jobs::job(&job_args)?;
        if let Some(feed) = &step.feed {
            let before = &detail["steps"][index - 1];
            // Wait for the step before only while it has not finished:
            // one that has, perhaps on an earlier runtime, left its
            // product in the bucket.
            if open(before["state"].as_str().unwrap_or_default()) {
                job.needs = before["run_id"].as_str().map(str::to_string);
            }
            job.input_from = Some(json!({
                "run": before["run_id"], "prefix": before["prefix"], "out_name": feed.folder,
                "file": feed.file, "as": feed.name,
            }));
        }
        let survey = job.survey(ops)?;
        let queued = colab_sessions::submit(ops, client, job, survey, time, &live)?;
        if queued["staged"] == false {
            answer = json!({
                "staged": false, "inputs": queued["inputs"], "at_step": step.n,
                "next": "pinned files are still being staged for this step; the steps before it are queued. \
                         Call run_pipeline again with the same arguments: it goes on from here",
            });
            break;
        }
        if !queued["renewed_from"].is_null() {
            renewed = queued["renewed_from"].clone();
            session_id = queued["session_id"].as_str().unwrap_or_default().to_string();
            live = client.runtimes()?;
        }
        detail["steps"][index]["run_id"] = queued["colab_id"].clone();
        detail["steps"][index]["state"] = json!("queued");
        detail["session_id"] = json!(session_id);
    }
    answer["renewed_from"] = renewed;
    swept.note(&mut answer);
    Ok(answer)
}

/// Start the next step that has no run, on a Pod of its own, after
/// copying the product of the step before into its inputs. One Pod a call.
fn run_on_runpod(
    ops: &Ops,
    outside: &Outside,
    args: &Value,
    place: &Place,
    steps: &[Step],
    detail: &mut Value,
) -> Result<Value> {
    let state = |detail: &Value, index: usize| detail["steps"][index]["state"].as_str().unwrap_or_default().to_string();
    for step in steps {
        let index = step.n - 1;
        // The ledger may be behind a Pod that has since ended: ask.
        if open(&state(detail, index))
            && let Some(batch_id) = detail["steps"][index]["run_id"].as_str()
        {
            let seen = (outside.batch)("show_batch", &json!({"batch_id": batch_id, "log_bytes": 0}))?;
            detail["steps"][index]["state"] = seen["state"].clone();
        }
        let now_state = state(detail, index);
        if now_state == "finished" {
            continue;
        }
        if open(&now_state) {
            return Ok(json!({"at_step": step.n, "started": false,
                "next": "this step's Pod is still at work: show_pipeline reads it"}));
        }
        check_inputs(ops, place, &[step])?;
        if let Some(feed) = &step.feed {
            let before = storage::Bucket::new(&ops.settings, &place.bucket, &place.step(&steps[index - 1]))?;
            ensure!(
                before.feed(&feed.folder, &feed.file, &place.step(step), &feed.name)?,
                "step {} left no {} in the bucket for step {} to work on: nothing was started",
                step.n - 1,
                feed.file,
                step.n
            );
        }
        let started = (outside.batch)(
            "run_batch",
            &json!({"recipe": step.path, "bucket": place.bucket, "prefix": place.step(step),
                "max_run_s": step_time(args), "secure": args["secure"] == true, "gpu": args["gpu"],
                "confirm": true}),
        )?;
        if started["staged"] == false {
            return Ok(
                json!({"staged": false, "inputs": started["inputs"], "at_step": step.n, "started": false,
                "next": "pinned files are still being staged and no Pod was created: call run_pipeline again \
                         with the same arguments"}),
            );
        }
        detail["steps"][index]["run_id"] = started["batch_id"].clone();
        detail["steps"][index]["state"] = started["state"].clone();
        let mut answer = json!({"at_step": step.n, "started": true, "max_cost_usd": started["max_cost_usd"]});
        // The Pod exists but did not answer inside this call, so its run
        // was not started: only a later read can start it, and the Pod
        // gives up by itself if none comes. The caller words what to do.
        if started["state"] == "booting" {
            answer["step_state"] = json!("booting");
            answer["start_by"] = started["start_by"].clone();
        }
        return Ok(answer);
    }
    Ok(json!({"started": false}))
}

fn run(ops: &Ops, outside: &Outside, args: &Value, time: Duration) -> Result<Value> {
    let (name, steps) = asked(ops, args)?;
    let place = Place::of(args, &steps)?;
    let target = target(args).to_string();
    if target == "colab" {
        for step in &steps {
            ensure!(
                step.recipe
                    .accelerators
                    .iter()
                    .any(|gpu| gpu == colab_sessions::ACCELERATOR),
                "step {} ({}) does not run on a session's {}: nothing was queued",
                step.n,
                step.recipe.name,
                colab_sessions::ACCELERATOR
            );
        }
    }
    let mut detail = begin(ops, args, &name, &place, &steps)?;
    let skipped: Vec<Value> = detail["steps"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|step| step["kept"] == true && step["state"] == "finished")
        .map(|step| step["step"].clone())
        .collect();
    let done = match target.as_str() {
        "colab" => run_on_colab(ops, outside.colab()?, args, &place, &steps, &mut detail, time),
        _ => run_on_runpod(ops, outside, args, &place, &steps, &mut detail),
    };
    // Whatever was queued or started is recorded, also when a later step
    // was refused: its run exists.
    let touched = detail["steps"]
        .as_array()
        .is_some_and(|steps| steps.iter().any(|step| !step["run_id"].is_null()));
    let state = overall(detail["steps"].as_array().map_or(&[], Vec::as_slice));
    let written = if touched { save(ops, &mut detail, state)? } else { false };
    let mut answer = done?;
    let next = match (target.as_str(), state) {
        (_, "finished") => "every step has finished: the final product is in the bucket",
        ("colab", _) if answer["staged"] == false => "call run_pipeline again with the same arguments",
        ("colab", _) => {
            "nothing more to call for the chain to complete. show_pipeline reads it, and hands the session a \
             fresh storage token, which a chain longer than about an hour needs"
        }
        _ if answer["step_state"] == "booting" => {
            "NOT STARTED YET: this step's Pod exists and bills, and no work runs on it until you call \
             show_pipeline. Call it about once a minute until the step is running; the call that finds the Pod \
             answering starts the run. If nothing calls, the Pod ends itself unused at start_by"
        }
        _ => {
            "show_pipeline reads the step that is running. When it says the next step is due, call run_pipeline \
             again with the same arguments: each step is a Pod of its own, and only this call creates one"
        }
    };
    for key in [
        "pipeline_id",
        "pipeline",
        "target",
        "session_id",
        "steps",
        "output_use",
        "final_product",
    ] {
        answer[key] = detail[key].clone();
    }
    answer["state"] = json!(state);
    answer["skipped_finished_steps"] = json!(skipped);
    answer["record_written"] = json!(written);
    answer["next"] = json!(next);
    Ok(answer)
}

/// Hand a session a fresh storage token, so the steps still to come can
/// reach the bucket: a chain can outlast the token it was queued with.
fn refresh_token(ops: &Ops, client: &dyn Colab, colab_id: &str) -> bool {
    let give = || -> Result<()> {
        let runs = colab_jobs::ledger_runs(ops)?;
        let run = runs
            .iter()
            .find(|run| run.text("colab_id") == colab_id)
            .context("no run")?;
        let token = colab_jobs::storage_token(ops)?.context("no token")?;
        let kernel = client.create_session(run.text("runtime"), "")?;
        colab_jobs::give_token(client, &kernel, &token)?;
        client.execute(&kernel, &colab_sessions::ask(run.text("session_id"), "--token", true))?;
        Ok(())
    };
    give().is_ok()
}

fn show(ops: &Ops, outside: &Outside, args: &Value) -> Result<Value> {
    let record = find(ops, args["pipeline_id"].as_str().unwrap_or_default())?;
    let mut detail = record.detail.clone();
    let target = record.text("target").to_string();
    let mut steps = record.steps();
    let mut token_refreshed = Value::Null;
    let mut swept = None;
    for step in &mut steps {
        let Some(run_id) = step["run_id"].as_str().map(str::to_string) else {
            continue;
        };
        // A run whose end the ledger has is not asked about again.
        let recorded = recorded_state(ops, &target, &run_id)?;
        if !open(&recorded) {
            step["state"] = json!(recorded);
            continue;
        }
        let seen = match target.as_str() {
            "colab" => {
                let client = outside.colab()?;
                if swept.is_none() {
                    // As every Colab operation does first: a runtime past
                    // its time is released, whatever was asked.
                    let mut live = client.runtimes()?;
                    swept = Some(colab_sessions::sweep(ops, client, &mut live)?);
                    token_refreshed = json!(refresh_token(ops, client, &run_id));
                }
                colab_jobs::show(ops, client, &json!({"colab_id": run_id, "log_bytes": 0}))?
            }
            _ => (outside.batch)(
                "show_batch",
                &json!({"batch_id": run_id, "log_bytes": 0, "upload": args["upload"] == true}),
            )?,
        };
        for key in ["state", "stage", "elapsed_s", "reason", "queue_position"] {
            if !seen[key].is_null() {
                step[key] = seen[key].clone();
            }
        }
    }
    let mut state = overall(&steps).to_string();
    if record.outcome == "stopped" && state != "finished" {
        state = "stopped".to_string();
    }
    detail["steps"] = json!(steps);
    // Only a change is recorded: reading twice leaves one record.
    let written = if detail["steps"] != record.detail["steps"] || outcome_of(&state) != record.outcome {
        Some(save(ops, &mut detail, &state)?)
    } else {
        None
    };
    let failed = steps
        .iter()
        .find(|step| ended_badly(step["state"].as_str().unwrap_or_default()));
    let due = steps.iter().find(|step| step["run_id"].is_null());
    let next = match (state.as_str(), failed, due) {
        ("finished", _, _) => json!("done: final_product is in the bucket"),
        ("stopped", _, _) => json!("stopped. run_pipeline with the same arguments starts the unfinished steps again"),
        (_, Some(step), _) => json!({
            "why": "a step ended without finishing, and the steps after it cannot run",
            "read_its_log": match target.as_str() {
                "colab" => json!({"tool": "show_colab", "args": {"colab_id": step["run_id"], "log_bytes": 4000}}),
                _ => json!({"tool": "show_batch", "args": {"batch_id": step["run_id"], "log_bytes": 4000}}),
            },
            "then_retry": detail["again"],
            "note": "the retry skips the steps that finished and reruns from the one that failed",
        }),
        ("waiting", _, Some(step)) => json!({
            "why": format!("step {} is due and has no run yet", step["step"]),
            "start_it": detail["again"],
            "note": if target == "runpod" {
                "a step on RunPod is a new Pod, which spends: only run_pipeline creates one"
            } else {
                "its pinned files were still being staged"
            },
        }),
        _ => json!("still running: call show_pipeline again later; nothing else is needed"),
    };
    let mut result = json!({
        "pipeline_id": record.text("pipeline_id"), "pipeline": detail["pipeline"], "target": target,
        "state": state, "steps": steps, "session_id": detail["session_id"],
        "output_use": detail["output_use"], "restrictions": detail["restrictions"],
        "final_product": detail["final_product"],
        "record": format!("gs://{}/{}/{}", record.text("bucket"), record.text("prefix"), storage::PIPELINE_RECORD),
        "record_written": written, "token_refreshed": token_refreshed,
        "next": next,
    });
    if let Some(swept) = swept {
        swept.note(&mut result);
    }
    Ok(result)
}

/// End the steps that have not ended. Finished steps keep their outputs.
fn stop(ops: &Ops, outside: &Outside, args: &Value) -> Result<Value> {
    let record = find(ops, args["pipeline_id"].as_str().unwrap_or_default())?;
    let target = record.text("target").to_string();
    let mut detail = record.detail.clone();
    let mut stopped = Vec::new();
    let mut steps = record.steps();
    // Last first, so no step is started by the end of the one before it.
    for step in steps.iter_mut().rev() {
        let Some(run_id) = step["run_id"].as_str().map(str::to_string) else {
            continue;
        };
        if !open(&recorded_state(ops, &target, &run_id)?) {
            continue;
        }
        match target.as_str() {
            "colab" => {
                let client = outside.colab()?;
                let runs = colab_jobs::ledger_runs(ops)?;
                let run = runs
                    .iter()
                    .find(|run| run.text("colab_id") == run_id)
                    .context("the step's run is not in this ledger")?;
                if client.runtimes()?.iter().all(|r| r["name"] != run.text("runtime")) {
                    // Its runtime is gone, and the run with it.
                    colab_jobs::close_gone(ops, run, "interrupted")?;
                } else {
                    let kernel = client.create_session(run.text("runtime"), "")?;
                    let cell = colab_sessions::cancel_cell(run.text("session_id"), &run_id);
                    colab_jobs::launcher_reply(&client.execute(&kernel, &cell)?)
                        .with_context(|| format!("the session did not confirm cancelling run {run_id}"))?;
                }
            }
            _ => {
                (outside.batch)("stop_batch", &json!({"batch_id": run_id, "confirm": true}))?;
            }
        }
        step["state"] = json!("stopped");
        stopped.push(step["step"].clone());
    }
    stopped.reverse();
    detail["steps"] = json!(steps);
    let state = match overall(&steps) {
        "finished" => "finished",
        _ => "stopped",
    };
    let written = save(ops, &mut detail, state)?;
    Ok(json!({
        "pipeline_id": record.text("pipeline_id"), "state": state, "stopped_steps": stopped,
        "steps": steps, "record_written": written,
        "next": match target.as_str() {
            "colab" => "the session and its runtime are still up and still use compute units: queue other work, \
                        or stop_session. run_pipeline with the same arguments starts the unfinished steps again",
            _ => "each stopped step's Pod is terminated. run_pipeline with the same arguments starts the \
                  unfinished steps again",
        },
    }))
}

pub(crate) fn call_with(ops: &Ops, outside: &Outside, tool: &str, args: &Value, time: Duration) -> Result<Value> {
    match tool {
        "plan_pipeline" => plan(ops, args),
        "run_pipeline" => run(ops, outside, args, time),
        "show_pipeline" => show(ops, outside, args),
        "stop_pipeline" => stop(ops, outside, args),
        _ => bail!("unknown pipeline operation"),
    }
}

/// `time` is how long this call may spend staging a step's pinned files
/// before it must answer: short for an agent, long for a person.
pub fn call(ops: &Ops, tool: &str, args: &Value, time: Duration) -> Result<Value> {
    let batch = |tool: &str, args: &Value| batches::call(ops, tool, args, time);
    // Everything that can be refused without the network is refused first.
    let on_colab = match tool {
        "plan_pipeline" => return plan(ops, args),
        "run_pipeline" => {
            let (_, steps) = asked(ops, args)?;
            Place::of(args, &steps)?;
            target(args) == "colab"
        }
        _ => find(ops, args["pipeline_id"].as_str().unwrap_or_default())?.text("target") == "colab",
    };
    let project = args["project"].as_str().filter(|project| !project.is_empty());
    let client = match (on_colab, project) {
        (true, Some(project)) => {
            let command = ops
                .settings
                .key_command("COLAB_ACCESS_TOKEN")
                .context("configure a Colab key command first")?;
            Some(Client::from_command(command, project)?)
        }
        _ => None,
    };
    let outside = Outside {
        colab: client.as_ref().map(|client| client as &dyn Colab),
        batch: &batch,
    };
    call_with(ops, &outside, tool, args, time)
}

/// Put one of the caller's own inputs where a run reads it:
/// `PREFIX/inputs/NAME`. A file on this machine, or text given in the call.
pub fn send_input(ops: &Ops, args: &Value) -> Result<Value> {
    let text = |name: &str| args[name].as_str().filter(|s| !s.is_empty());
    let (bucket, prefix) = (text("bucket").unwrap_or_default(), text("prefix").unwrap_or_default());
    let name = text("name").context("name the input, as the recipe reads it: source.png, prompt.txt")?;
    ensure!(
        storage::bucket_name(bucket) && storage::prefix_name(prefix),
        "bucket is a Cloud Storage bucket name and prefix a short path of plain names"
    );
    ensure!(
        colab_jobs::plain_path(name) && name.split('/').count() <= 3,
        "name is a plain file name"
    );
    let body = match (text("path"), args["text"].as_str()) {
        (Some(_), Some(_)) => bail!("give path or text, not both"),
        (None, None) => bail!("give path, a file on the machine modelpnt runs on, or text"),
        (None, Some(text)) => text.as_bytes().to_vec(),
        (Some(path), None) => {
            let size = std::fs::metadata(path)
                .map_err(|_| anyhow!("cannot read that file"))?
                .len();
            ensure!(
                size <= MOST_INPUT,
                "an input sent this way is at most {} MiB",
                MOST_INPUT >> 20
            );
            std::fs::read(path).map_err(|_| anyhow!("cannot read that file"))?
        }
    };
    ensure!(!body.is_empty(), "the input is empty");
    let store = storage::Bucket::new(&ops.settings, bucket, prefix)?;
    store.put(&format!("inputs/{name}"), &body, false)?;
    // What was sent is the caller's own: only where it went is recorded.
    let result = json!({"bucket": bucket, "prefix": prefix, "name": name, "bytes": body.len()});
    ops.ledger
        .record(&ops.actor, None, "send_input", "ok", result.clone())?;
    Ok(json!({
        "sent": true, "to": format!("gs://{bucket}/{prefix}/inputs/{name}"), "bytes": body.len(),
        "next": "run_pipeline, or run_colab or run_batch with this prefix",
    }))
}

/// The largest input `send_input` carries: an image, a prompt, a mesh.
const MOST_INPUT: u64 = 64 << 20;

#[cfg(test)]
mod tests;

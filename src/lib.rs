//! modelpnt: private model endpoints on rented GPUs, for a person and for
//! the agent they work with.
//!
//! Layout, from the outside in:
//!
//! - `main` — reads the command line; `text` renders a result for people.
//! - `tui` — the viewer. A face: it reads the ledger and nothing else.
//! - `table` — every operation an agent can call, defined once: schema,
//!   powers and hints. MCP and `modelpnt tools` read it.
//! - `dispatch` — runs any operation in the table, for both faces, so CLI
//!   `--json` and the MCP result are one thing.
//! - `mcp` — `modelpnt mcp`, the face an agent harness talks to. Its powers
//!   are fixed at launch.
//! - `ops` — every operation on a deployment, recorded in the ledger with
//!   who asked. Both faces call it.
//! - `experiment` — variants of a configuration tried on one deployment,
//!   benchmarked alike and ranked.
//! - `config` — portable, content-addressed configurations with no secrets.
//! - `bench` — benchmark profiles, reports, and imports of old GuideLLM
//!   reports.
//! - `load` — the built-in load generator `bench` drives.
//! - `tooluse` — the fixed tool-use task set and its score, recorded
//!   beside throughput.
//! - `endpoint` — readiness and smoke checks through the tunnel.
//! - `tunnel` — SSH forwarding with a host key pinned through the provider.
//! - `fanout` — concurrent capacity search across locations.
//! - `cache` — model caches filled in advance on a CPU Pod, so a Pod starts
//!   warm; each volume bills monthly until removed.
//! - `install` — snippets and launchers for harnesses and datapnt tools.
//! - `child` — every program modelpnt starts, and what each inherits:
//!   a task's program loses every provider secret, a system utility starts
//!   from an empty environment, the person's own program keeps theirs.
//! - `interrupt` — Ctrl-C raises a flag the wait loops obey, so a command
//!   tears down what it made instead of dying with it billing.
//! - `tasks` — durable tasks on a persistent worker VM: workspaces, workers,
//!   tasks and their artifacts, exchanged through a bucket. `snapshot` builds
//!   the deterministic source archive; `storage` is the bucket.
//!   `exec_host` is the worker profile for heavy commands an agent on this
//!   machine sends: provisioning, a content-addressed sync of the working
//!   tree, and output folders back. The agent and its keys stay here.
//! - `colab_jobs` — code and batch recipes on a personal Colab runtime;
//!   `colab_sessions` keeps one A100 runtime for a bounded time with a
//!   queue of detached runs, and releases any runtime past its time.
//! - `batches` — batch recipes on a RunPod Pod that ends itself: the GPU is
//!   the cheapest with the recipe's memory, and `max_run_s` is a hard limit.
//!   `batches::sessions` keeps one such Pod for one recipe, prepared once
//!   (staged files fetched, environment installed, model loaded where the
//!   recipe can keep it), and runs queued jobs on it until it is idle.
//! - `cuda_capability` — which CUDA compute capability a rented GPU has, by
//!   its name, so a recipe whose pinned build ends at one generation is
//!   never placed on a newer card or on one that is not known.
//! - `territory` — the countries some licences exclude, and the country a
//!   RunPod data center is in; a run under such a licence is placed outside
//!   them
//! - `inputs` — the pinned files a batch recipe declares, downloaded on this
//!   machine with the person's Hugging Face key (`huggingface`), checked
//!   against their pins and put in the run's bucket.
//! - `defaults` — the per-user names a call may leave out (quota project,
//!   bucket, prefix root, recipes folder, a session's limits), filled in for
//!   both faces and reported in the result.
//! - `verified` — the capability record: which batch recipe has run on
//!   which platform and what was measured, from `recipes/verified.ini`.
//! - `pipelines` — batch recipes run as one chain, each step's product
//!   the next step's input: checked from the recipes' declarations, queued
//!   whole on a Colab session, or one RunPod Pod a step. Definitions are
//!   `recipes/pipelines/*.ini`.
//! - `provider` — the provider interface, and Runpod and Google Cloud behind it.
//! - `recipe` — what to deploy, pinned.
//! - `ledger` — SQLite: deployments, events, configs, benchmarks, experiments,
//!   caches.
//! - `machine` — the per-user `config`: how keys are named, defaults, and
//!   the agent powers each ledger allows.
//! - `settings` — environment, dotenv, config and credential store, never
//!   printed.
//! - `secrets` — the OS credential store: get, set, delete, read hidden.

pub mod batches;
pub mod bench;
mod builds;
pub mod cache;
pub mod child;
mod cloud_build;
mod cloud_run;
pub mod colab;
pub mod colab_jobs;
pub mod colab_sessions;
pub mod config;
pub mod cuda_capability;
pub mod defaults;
pub mod dispatch;
pub mod endpoint;
pub mod exec_host;
pub mod experiment;
pub mod fanout;
pub mod folders;
pub mod http;
mod huggingface;
pub mod inputs;
pub mod install;
pub mod interrupt;
mod jobs;
pub mod ledger;
pub mod load;
pub mod machine;
pub mod mcp;
pub mod ops;
pub mod pipelines;
pub mod provider;
pub mod recipe;
mod runpod_balance;
pub mod secrets;
pub mod settings;
mod snapshot;
#[cfg(test)]
mod standin;
mod storage;
pub mod table;
pub mod tasks;
pub mod territory;
pub mod text;
pub mod tooluse;
pub mod tui;
pub mod tunnel;
pub mod verified;

use std::path::Path;

use anyhow::{Context, Result, anyhow};
use serde_json::Value;

use crate::{
    config::Config,
    ops::{DeployOptions, Ops},
};

/// A configuration by ledger ID, prefix or name, or from a file.
pub fn load_config(ops: &Ops, key: &str) -> Result<Config> {
    if let Some((_, _, text)) = ops.ledger.config(key)? {
        return Config::parse(&text);
    }
    let path = Path::new(key);
    if path.is_file() {
        let text = std::fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))?;
        return Config::parse(&text).with_context(|| format!("in {}", path.display()));
    }
    Err(anyhow!("there is no configuration `{key}` in the ledger or on disk"))
}

/// Deploy from a recipe, or from a saved or shared configuration.
pub fn cli_deploy(
    ops: &Ops,
    name: &str,
    recipe: Option<&str>,
    config: Option<&str>,
    options: DeployOptions,
) -> Result<Value> {
    let config = deploy_config(ops, recipe, config, options.runtime.as_deref())?;
    ops.deploy_with(name, &config, options)
}

/// What `cli_deploy` would create, without spending. (IFACE-022)
pub fn plan_deploy(
    ops: &Ops,
    name: &str,
    recipe: Option<&str>,
    config: Option<&str>,
    options: DeployOptions,
) -> Result<Value> {
    let config = deploy_config(ops, recipe, config, options.runtime.as_deref())?;
    ops.plan_deploy(name, &config, options)
}

/// The preset a deploy uses: the one named, with a runtime swapped in, or
/// the recipe with the person's settings.
fn deploy_config(ops: &Ops, recipe: Option<&str>, preset: Option<&str>, runtime: Option<&str>) -> Result<Config> {
    match preset {
        Some(key) => {
            let mut config = load_config(ops, key)?;
            if let Some(runtime) = runtime {
                let recipe = ops.recipe_named(&config.recipe)?;
                config = config.with(
                    &[("runtime".to_string(), runtime.to_string())].into(),
                    &recipe,
                    &ops.settings,
                )?;
            }
            Ok(config)
        }
        None => ops.deploy_config(recipe.unwrap_or(ops::DEFAULT_RECIPE), runtime),
    }
}

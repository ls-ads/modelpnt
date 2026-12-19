//! Operations on deployments: the one place the CLI and the MCP server
//! both call. Every operation is recorded in the ledger with who asked for
//! it and how it went, so the viewer shows an agent's work as it happens.

use std::path::PathBuf;

use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};

use crate::{
    ledger::{self, Deployment, Ledger},
    provider::{self, Action, Instance, InstanceSpec, Provider},
    recipe::{self, Recipe},
    settings::Settings,
};

pub const DEFAULT_NAME: &str = "qwen4";
pub const DEFAULT_RECIPE: &str = "qwen4-35b-a3b";
const LOG_FILE: &str = "/var/log/modelpnt/engine.log";

pub struct Ops {
    pub settings: Settings,
    pub ledger: Ledger,
    /// `cli` or `mcp`: who is asking, for the ledger.
    /// Who asked: `cli`, `tui`, or `mcp` with the client's name. (IFACE-017)
    pub actor: String,
    /// `--recipe`, when given: a name or a path.
    pub recipe: Option<String>,
    pub db_path: PathBuf,
}

/// What a deploy should use, beyond the recipe's defaults.
#[derive(Default)]
pub struct DeployOptions {
    /// runpod unless given. (PROV-002)
    pub provider: Option<String>,
    pub runtime: Option<String>,
    pub data_center: Option<String>,
    pub volume_id: Option<String>,
}

/// The person at a terminal: the CLI with a keyboard on stdin. A script
/// running the CLI is `cli:script` and, like an agent, acts only on what
/// modelpnt made. (A16)
pub const PERSON: &str = "cli:terminal";

impl Ops {
    /// Whether the person at a terminal is acting, rather than an agent or
    /// a script, which may act only on what the ledger shows modelpnt made.
    pub fn is_person(&self) -> bool {
        self.actor == PERSON
    }

    /// Run `work` and record it, whether it worked or not.
    pub fn logged<T>(
        &self,
        deployment: Option<&str>,
        kind: &str,
        detail: Value,
        work: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        let result = work();
        let (outcome, detail) = match &result {
            Ok(_) => ("ok", detail),
            Err(error) => ("error", json!({"input": detail, "error": error.to_string()})),
        };
        self.ledger.record(&self.actor, deployment, kind, outcome, detail)?;
        result
    }

    pub fn recipe_named(&self, name: &str) -> Result<Recipe> {
        recipe::load(self.recipe.as_deref().unwrap_or(name))
    }

    pub fn recipe_for(&self, deployment: &Deployment) -> Result<Recipe> {
        self.recipe_named(&deployment.recipe)
    }

    pub fn provider(&self, name: &str) -> Result<Box<dyn Provider>> {
        provider::by_name(name, &self.settings)
    }

    fn runpod(&self) -> Result<Box<dyn Provider>> {
        self.provider("runpod")
    }

    // ---- reading

    pub fn recipes(&self) -> Result<Value> {
        let mut list = Vec::new();
        for name in recipe::built_in_names() {
            list.push(recipe::load(name)?.summary());
        }
        if let Some(path) = &self.recipe
            && !recipe::built_in_names().contains(&path.as_str())
        {
            list.push(recipe::load(path)?.summary());
        }
        Ok(json!(list))
    }

    /// The batch recipes in the recipes folder: what each takes and makes,
    /// what its output may be used for, and where it has run for real.
    pub fn batch_recipes(&self) -> Result<Vec<Value>> {
        let dir = crate::defaults::recipes_dir(&self.settings).context(
            "no recipes folder is configured: set it once at a terminal with `modelpnt config set batch \
             --recipes-dir FOLDER`",
        )?;
        let record = crate::verified::record();
        let mut list = Vec::new();
        for entry in std::fs::read_dir(&dir)
            .context("cannot read the recipes folder")?
            .flatten()
        {
            let file = entry.path().join("recipe.ini");
            // A folder with no batch recipe in it is not one.
            let Ok((recipe, _)) = recipe::load_batch(&file.to_string_lossy()) else {
                continue;
            };
            let known = record.of(&recipe.name);
            list.push(json!({
                "recipe": recipe.name, "produces": recipe.produces,
                "takes": recipe.takes.iter().map(recipe::Port::summary).collect::<Vec<_>>(),
                "product": recipe.product.as_ref().map(recipe::Port::summary),
                "output_use": recipe.output_use, "min_vram_gb": recipe.min_vram_gb,
                "verified": {"colab": known["colab"]["result"], "runpod": known["runpod"]["result"]},
            }));
        }
        list.sort_by_key(|recipe| recipe["recipe"].as_str().unwrap_or_default().to_string());
        Ok(list)
    }

    /// What an agent arriving cold needs for GPU work: what is configured,
    /// whether a session is up and what is on it, what ran lately, what
    /// has run for real, and what to call. From the ledger alone.
    fn gpu_work(&self) -> Result<Value> {
        let session = crate::colab_sessions::live_sessions(self)?.into_iter().next();
        let open: Vec<Value> = crate::colab_jobs::runs(self)?
            .into_iter()
            .filter(|run| run["state"] == "running" && !run["session_id"].is_null())
            .map(|run| json!({"colab_id": run["colab_id"], "recipe": run["recipe"], "prefix": run["prefix"]}))
            .collect();
        let brief = |rows: Vec<Value>, id: &str| -> Vec<Value> {
            rows.into_iter()
                .take(3)
                .map(|row| {
                    json!({id: row[id], "recipe": row["recipe"], "state": row["state"],
                    "started": row["started"], "prefix": row["prefix"]})
                })
                .collect()
        };
        let first = match &session {
            Some(_) => "a session is recorded as up: show_session checks it is still there",
            None => "no session is recorded as up: plan_session, then start_session with confirm",
        };
        Ok(json!({
            "defaults": crate::defaults::summary(&self.settings),
            "session": session,
            "session_runs_open": open,
            "pipelines": crate::pipelines::recent(self, 3)?,
            "batches": brief(crate::batches::recorded(self)?, "batch_id"),
            "verified": crate::verified::record().summary(),
            "next": {
                "first": first,
                "rigged_asset_from_image": "plan_pipeline pipeline=character asset=NAME; send_input what it lists; \
                                            run_pipeline; show_pipeline",
                "motion_from_prompt": "plan_pipeline pipeline=motion asset=NAME; send_input the prompt as text; \
                                       run_pipeline; show_pipeline",
                "own_python_on_the_gpu": "run_colab code=... detach=true max_run_s=... session_id=...; show_colab",
                "without_colab": "run_pipeline target=runpod, or plan_batch and run_batch for one recipe",
                "what_exists": "list_recipes kind=batch; list_pipelines",
                "guide": "docs/agents.md",
            },
        }))
    }

    pub fn deployments(&self) -> Result<Value> {
        Ok(json!(
            self.ledger
                .deployments()?
                .iter()
                .map(Deployment::summary)
                .collect::<Vec<_>>()
        ))
    }

    /// An overview from the ledger alone: no provider or endpoint is asked,
    /// so it is cheap and safe as an agent's first call. (IFACE-005)
    pub fn status(&self) -> Result<Value> {
        let latest = |rows: Vec<Value>| rows.into_iter().next();
        Ok(json!({
            "mcp_compute_budget": self.ledger.budget()?,
              "deployments": self.deployments()?,
            "presets": self.ledger.configs()?.len(),
            // Each bills every month until removed, so it is always shown,
            // from the ledger, without asking the provider.
            "working_pods": self.ledger.working_pods()?.iter().map(crate::ledger::WorkingPod::summary).collect::<Vec<_>>(),
            "volumes": self.ledger.owned_volumes()?.iter().map(crate::ledger::OwnedVolume::summary).collect::<Vec<_>>(),
            "caches": self.ledger.caches()?.iter().map(crate::ledger::Cache::summary).collect::<Vec<_>>(),
            "latest_benchmark": latest(self.ledger.benchmarks(1)?),
            "latest_experiment": latest(self.ledger.experiments(1)?),
            "latest_event": latest(self.ledger.events(None, 1)?),
            "gpu_work": self.gpu_work()?,
            // Plain about its limit: a Pod made outside the ledger, or one
            // whose record was lost, shows only in the provider's listing. (OPS-003)
            "note": "the ledger's view, as last recorded; to see what is billing now, ask the provider: `modelpnt instance list` and `modelpnt volume list` (MCP: list_instances, list_volumes)",
        }))
    }

    /// The provider's view of a deployment, saved to the ledger.
    pub fn show_deployment(&self, name: &str) -> Result<Value> {
        let mut deployment = self.ledger.require(name)?;
        self.logged(Some(name), "deployment-show", json!({}), || {
            let instance = self.provider(&deployment.provider)?.instance(&deployment.resource_id)?;
            self.refresh(&mut deployment, &instance)?;
            Ok(json!({"deployment": deployment.summary(), "instance": instance.summary()}))
        })
    }

    /// Save what the provider reported about the deployment's Pod. An
    /// answer about any other Pod is not about this deployment: nothing
    /// from it is written. (A17, datapnt-convention ruling)
    fn refresh(&self, deployment: &mut Deployment, instance: &Instance) -> Result<()> {
        provider::answered_for(&deployment.resource_id, instance.clone())?;
        deployment.status = Some(instance.status.clone());
        deployment.image = instance.image.clone().or(deployment.image.take());
        deployment.cost_per_hr = instance.cost_per_hr.or(deployment.cost_per_hr);
        deployment.data_center = instance.data_center.clone().or(deployment.data_center.take());
        if let Some(image) = &instance.image
            && let Some(runtime) = self.recipe_for(deployment)?.runtime_for_image(image, &self.settings)
        {
            deployment.runtime = runtime.name.clone();
        }
        self.ledger.save_deployment(deployment)
    }

    /// Every Pod the account has, so a teardown can be checked against the
    /// provider rather than the ledger alone.
    /// The providers whose accounts the lists cover: Runpod, and Google
    /// once a project is configured. A configured provider that cannot be
    /// listed is an error, never a quiet gap in what is billing.
    fn listed_providers(&self) -> Result<Vec<Box<dyn Provider>>> {
        let mut providers = vec![self.runpod()?];
        if self.settings.get("GOOGLE_PROJECT").is_some() {
            providers.push(self.provider("google")?);
        }
        Ok(providers)
    }

    pub fn instances(&self) -> Result<Value> {
        self.logged(None, "instances", json!({}), || {
            let mut rows = Vec::new();
            for provider in self.listed_providers()? {
                let listed = provider
                    .instances()
                    .with_context(|| format!("cannot list {}'s instances", provider.name()))?;
                for instance in listed {
                    let mut row = instance.summary();
                    row["provider"] = json!(provider.name());
                    if provider.name() == "google" && instance.cost_per_hr.is_some() {
                        row["price_source"] = json!(format!("your {}", crate::provider::google::PRICE_SETTING));
                    }
                    rows.push(row);
                }
            }
            Ok(json!(rows))
        })
    }

    pub fn volumes(&self) -> Result<Value> {
        self.logged(None, "volumes", json!({}), || {
            let mut rows = Vec::new();
            for provider in self.listed_providers()? {
                // Each volume bills monthly until deleted, so each shows what
                // it costs, at its data center's price where the provider
                // gives one (Runpod does; Google does not).
                let sites = if provider.name() == "runpod" {
                    provider.locations()?
                } else {
                    Vec::new()
                };
                let listed = provider
                    .volumes()
                    .with_context(|| format!("cannot list {}'s volumes", provider.name()))?;
                for v in listed {
                    let price = sites
                        .iter()
                        .find(|l| Some(&l.id) == v.data_center.as_ref())
                        .and_then(|l| l.volume_price(v.kind.as_deref().unwrap_or("STANDARD")));
                    let mut row = v.summary();
                    row["provider"] = json!(provider.name());
                    if let (Some(price), Some(size)) = (price, v.size_gb) {
                        row["monthly_usd"] = json!((price * size as f64 * 100.0).round() / 100.0);
                    }
                    row["bills"] = json!("every month until removed");
                    rows.push(row);
                }
            }
            Ok(json!(rows))
        })
    }

    pub fn locations(&self, recipe_name: &str) -> Result<Value> {
        let recipe = self.recipe_named(recipe_name)?;
        self.logged(None, "locations", json!({}), || {
            let mut sites = self.runpod()?.locations()?;
            sites.sort_by(|a, b| (&a.region, &a.id).cmp(&(&b.region, &b.id)));
            Ok(json!(
                sites
                    .iter()
                    .map(
                        |s| json!({"region": s.region, "data_center": s.id, "volume_types": s.volume_types,
                                "gpu": recipe.compute.gpu, "stock": s.stock(&recipe.compute.gpu)})
                    )
                    .collect::<Vec<_>>()
            ))
        })
    }

    pub fn diagnose(&self, name: &str) -> Result<Value> {
        let deployment = self.ledger.require(name)?;
        let recipe = self.recipe_for(&deployment)?;
        self.logged(Some(name), "diagnose", json!({}), || {
            let provider = self.provider(&deployment.provider)?;
            let id = &deployment.resource_id;
            Ok(json!({
                "gpu": provider.exec(id, &["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu", "--format=csv"])?,
                "memory": provider.exec(id, &["free", "-m"])?,
                "volume": provider.exec(id, &["df", "-h", &recipe.compute.volume_path])?,
            }))
        })
    }

    /// The last lines of the engine's log. (OBS-001)
    pub fn logs(&self, name: &str, lines: u32) -> Result<String> {
        let deployment = self.ledger.require(name)?;
        let lines = lines.clamp(1, 5000).to_string();
        self.logged(Some(name), "logs", json!({"lines": lines}), || {
            let provider = self.provider(&deployment.provider)?;
            provider
                .exec(&deployment.resource_id, &["tail", "-n", &lines, LOG_FILE])
                .map_err(|_| {
                    anyhow!(
                        "no engine log at {LOG_FILE}. Images built before modelpnt log only to the provider console: \
                     open the Pod's logs in the Runpod console, or rebuild the recipe image"
                    )
                })
        })
    }

    pub fn events(&self, name: Option<&str>, limit: u32) -> Result<Value> {
        Ok(json!(self.ledger.events(name, limit.clamp(1, 500))?))
    }

    // ---- changing

    pub fn volume_create(&self, recipe_name: &str, data_center: Option<&str>, provider: Option<&str>) -> Result<Value> {
        let recipe = self.recipe_named(recipe_name)?;
        let provider = provider_name(provider)?;
        let (dc_setting, volume_setting) = provider::defaults(&provider);
        let data_center = match data_center {
            Some(id) => id.to_string(),
            None => self.settings.required(dc_setting)?.to_string(),
        };
        let size: u32 = self.settings.number("RUNPOD_VOLUME_GB", recipe.compute.volume_gb)?;
        let kind = self
            .settings
            .get_or("RUNPOD_VOLUME_TYPE", &recipe.compute.volume_type)
            .to_string();
        // A name used nowhere else, so a volume found by it after a lost
        // answer is this one. (OPS-003)
        let name = crate::provider::unique_name(&format!("{}-model-cache", recipe.name));
        self.logged(
            None,
            "volume-create",
            json!({"provider": provider, "data_center": data_center, "size_gb": size, "type": kind}),
            || {
                let provider_api = self.provider(&provider)?;
                // The price is taken now, so `status` can show it later.
                let price = provider_api
                    .locations()
                    .ok()
                    .and_then(|sites| sites.into_iter().find(|l| l.id == data_center))
                    .and_then(|l| l.volume_price(&kind));
                let volume = crate::provider::create_volume_recorded(
                    provider_api.as_ref(),
                    &name,
                    &data_center,
                    size,
                    &kind,
                    |volume| {
                        self.ledger.save_volume(&crate::ledger::OwnedVolume {
                            volume_id: volume.id.clone(),
                            provider: provider.clone(),
                            data_center: data_center.clone(),
                            size_gb: size,
                            volume_type: kind.clone(),
                            price_gb_month: price,
                        })
                    },
                )?;
                Ok(json!({"volume": volume.summary(),
                      "next": format!("put this id in {volume_setting}, or pass --volume-id to deploy")}))
            },
        )
    }

    /// Delete a volume, which stops its monthly bill. Refused while a
    /// deployment uses it; a cache volume is removed with `cache remove`.
    pub fn volume_remove(&self, volume_id: &str, provider: Option<&str>) -> Result<Value> {
        let provider = provider_name(provider)?;
        if let Some(d) = self
            .ledger
            .deployments()?
            .into_iter()
            .find(|d| d.volume_id.as_deref() == Some(volume_id))
        {
            bail!("deployment `{}` uses this volume: terminate it first", d.name);
        }
        if self.ledger.caches()?.iter().any(|c| c.volume_id == volume_id) {
            bail!("this volume holds a cache: remove it with `cache remove`");
        }
        // An agent or a script removes only what modelpnt made; the person
        // at a terminal may name any volume. (OPS-002, A16)
        if !self.is_person() && !self.ledger.owned_volumes()?.iter().any(|v| v.volume_id == volume_id) {
            bail!(
                "only volumes modelpnt made can be removed by an agent or a script; the person can remove others with the CLI at a terminal"
            );
        }
        self.logged(None, "volume-remove", json!({"volume_id": volume_id}), || {
            match self.provider(&provider)?.delete_volume(volume_id) {
                Err(error) if provider::status_of(&error) != Some(404) => return Err(error),
                _ => {}
            }
            self.ledger.forget_volume(volume_id)?;
            Ok(json!({"removed": volume_id}))
        })
    }

    /// Terminate a Pod a command made for its own work, or over the CLI any
    /// Pod the account has that no deployment records. (OPS-002)
    pub fn instance_terminate(&self, pod_id: &str, provider: Option<&str>) -> Result<Value> {
        let provider = provider_name(provider)?;
        if let Some(d) = self.ledger.deployments()?.into_iter().find(|d| d.resource_id == pod_id) {
            bail!("this Pod is deployment `{}`: use `terminate {}`", d.name, d.name);
        }
        if !self.is_person() && !self.ledger.working_pods()?.iter().any(|p| p.pod_id == pod_id) {
            bail!(
                "only Pods modelpnt made can be terminated by an agent or a script; the person can terminate others with the CLI at a terminal"
            );
        }
        self.logged(None, "instance-terminate", json!({"pod_id": pod_id}), || {
            if let Err(error) = provider::terminate(self.provider(&provider)?.as_ref(), pod_id) {
                self.ledger.teardown_failed(pod_id, "terminate failed")?;
                return Err(error.context(format!("terminating Pod {pod_id} failed: it stays in `status`")));
            }
            self.ledger.forget_working_pod(pod_id)?;
            Ok(json!({"terminated": pod_id}))
        })
    }

    /// Create a Pod for a recipe. Refuses when the name is already in use,
    /// so a second deploy cannot double the bill. (LIFE-001)
    pub fn deploy(&self, name: &str, recipe_name: &str, options: DeployOptions) -> Result<Value> {
        let config = self.deploy_config(recipe_name, options.runtime.as_deref())?;
        self.deploy_with(name, &config, options)
    }

    /// The configuration a deploy without `--config` uses: the recipe and
    /// the person's settings, as now.
    pub fn deploy_config(&self, recipe_name: &str, runtime: Option<&str>) -> Result<crate::config::Config> {
        let recipe = self.recipe_named(recipe_name)?;
        let runtime = runtime.unwrap_or(&recipe.default_runtime).to_string();
        crate::config::Config::from_settings(&recipe, &runtime, &self.settings)
    }

    /// Deploy exactly this configuration, saved to the ledger first so the
    /// deployment names its version.
    pub fn deploy_with(&self, name: &str, config: &crate::config::Config, options: DeployOptions) -> Result<Value> {
        let Prepared {
            provider,
            recipe,
            runtime,
            data_center,
            volume,
            spec,
        } = self.prepare(name, config, options)?;
        let config_id = config.id();
        self.ledger
            .add_preset(&self.actor, &config_id, None, &config.to_text())?;
        let detail = json!({"provider": provider, "recipe": recipe.name, "runtime": runtime, "data_center": data_center,
                            "volume_id": volume, "image": spec.image, "preset_id": config_id});
        self.logged(Some(name), "deploy", detail, || {
            if crate::interrupt::requested() {
                bail!("interrupted before the Pod was asked for: nothing was created");
            }
            let requested = ledger::now();
            let mut deployment = None;
            let api = self.provider(&provider)?;
            let lease = if self.actor.starts_with("mcp") {
                Some(self.ledger.reserve(&self.actor, name, spec.stop_at.as_deref())?)
            } else {
                None
            };
            let instance = provider::create_recorded(api.as_ref(), &recipe, &spec, |instance| {
                let made = Deployment {
                    name: name.to_string(),
                    provider: provider.clone(),
                    recipe: recipe.name.clone(),
                    runtime: runtime.clone(),
                    resource_id: instance.id.clone(),
                    data_center: instance.data_center.clone().or(Some(data_center.clone())),
                    volume_id: Some(volume.clone()),
                    status: Some(instance.status.clone()),
                    image: instance.image.clone(),
                    cost_per_hr: instance.cost_per_hr,
                    requested_at: Some(requested),
                    config_id: Some(config_id.clone()),
                };
                self.ledger.save_deployment(&made)?;
                deployment = Some(made);
                Ok(())
            })?;
            let deployment = deployment.expect("recorded");
            if let Some(lease) = lease {
                let check = api
                    .instance(&instance.id)
                    .and_then(|fresh| lease.check(&self.ledger, &fresh));
                if let Err(error) = check {
                    provider::terminate(api.as_ref(), &instance.id).with_context(|| {
                        format!(
                            "deadline or rate unverified ({error}); termination failed for {}, check billing now",
                            instance.id
                        )
                    })?;
                    self.ledger.forget_deployment(name)?;
                    bail!("MCP deadline or rate unverified: {error}; terminated {}", instance.id);
                }
            }
            // Ctrl-C during the create cannot stop the request in flight;
            // it is honoured as soon as the answer is in: the Pod this
            // command made is terminated, not left billing. (OPS-004)
            if crate::interrupt::requested() {
                return Err(match provider::terminate(api.as_ref(), &instance.id) {
                    Ok(()) => {
                        self.ledger.forget_deployment(name)?;
                        anyhow::anyhow!("interrupted: Pod {} was terminated and `{name}` forgotten", instance.id)
                    }
                    Err(error) => error.context(format!(
                        "interrupted, but Pod {} could not be terminated: it bills and stays in `status`",
                        instance.id
                    )),
                });
            }
            Ok(json!({"deployment": deployment.summary(), "instance": instance.summary()}))
        })
    }

    /// Everything a deploy decides before it spends: shared by the deploy
    /// and its plan, so the plan shows what the deploy would create.
    fn prepare(&self, name: &str, config: &crate::config::Config, options: DeployOptions) -> Result<Prepared> {
        check_name(name)?;
        if self.ledger.deployment(name)?.is_some() {
            bail!("deployment `{name}` already exists: use status/start, or terminate it before deploying again");
        }
        let recipe = self.recipe_named(&config.recipe)?;
        config.check(&recipe)?;
        let settings = config.apply(&recipe, &self.settings)?;
        let runtime = config.runtime.clone();
        let provider = provider_name(options.provider.as_deref())?;
        let (dc_setting, volume_setting) = provider::defaults(&provider);
        let data_center = match options.data_center {
            Some(dc) => dc,
            None => settings.required(dc_setting)?.to_string(),
        };
        let volume = match options.volume_id {
            Some(v) => v,
            None => settings.required(volume_setting)?.to_string(),
        };
        let spec = instance_spec(&settings, &recipe, name, &runtime, &data_center, &volume)?;
        Ok(Prepared {
            provider,
            recipe,
            runtime,
            data_center,
            volume,
            spec,
        })
    }

    /// What a deploy would create, shown before the person confirms it:
    /// the preset's text and who added it, the recipe, the GPU and the
    /// price. Nothing is spent or saved. (IFACE-022)
    pub fn plan_deploy(&self, name: &str, config: &crate::config::Config, options: DeployOptions) -> Result<Value> {
        let Prepared {
            provider,
            recipe,
            runtime,
            data_center,
            volume,
            spec,
        } = self.prepare(name, config, options)?;
        let id = config.id();
        let added = match self.ledger.preset_added(&id)? {
            Some((actor, time)) => json!({"actor": actor, "time": time}),
            None if self.ledger.config(&id)?.is_some() => json!({"actor": "a deploy", "time": null}),
            None => json!({"actor": "this deploy, from the recipe and your settings", "time": null}),
        };
        // The provider names its price only at allocation; the ledger keeps
        // what it last charged for this recipe.
        let last_price = self
            .ledger
            .deployments()?
            .into_iter()
            .filter(|d| d.recipe == recipe.name && d.provider == provider)
            .find_map(|d| d.cost_per_hr);
        // Google names no price: the plan shows the person's own figure and
        // says it is theirs. (PROV-002)
        if provider == "google" {
            let figure = crate::provider::google::price(&self.settings)?;
            let setting = crate::provider::google::PRICE_SETTING;
            return Ok(json!({
                "deployment": name, "provider": provider, "preset_id": id, "preset_text": config.to_text(), "preset_added": added,
                "recipe": recipe.name, "runtime": runtime, "image": spec.image,
                "gpu": recipe.compute.gpu, "gpu_count": recipe.compute.gpu_count,
                "data_center": data_center, "volume_id": volume,
                "price_per_hr": figure,
                "price_note": match figure {
                    Some(_) => format!("your own figure ({setting} in your settings): Google Cloud names no price, so check it against Google's pricing; billing is the source of truth"),
                    None => format!("Google Cloud names no price: set {setting} in your settings to your hourly figure, so the ledger can record what this VM costs"),
                },
                "confirm": "deploy with --yes, or confirm: true over MCP, once the person agrees",
            }));
        }
        Ok(json!({
            "deployment": name, "provider": provider, "preset_id": id, "preset_text": config.to_text(), "preset_added": added,
            "recipe": recipe.name, "runtime": runtime, "image": spec.image,
            "gpu": recipe.compute.gpu, "gpu_count": recipe.compute.gpu_count,
            "data_center": data_center, "volume_id": volume,
            "price_per_hr": last_price,
            "price_note": if last_price.is_some() {
                "the last price the provider charged for this recipe; it names the price at allocation"
            } else {
                "the provider names the price at allocation"
            },
            "confirm": "deploy with --yes, or confirm: true over MCP, once the person agrees",
        }))
    }

    /// Record an existing Pod, such as the one the Python CLI made.
    pub fn adopt(&self, name: &str, resource_id: &str, recipe_name: &str) -> Result<Value> {
        check_name(name)?;
        if let Some(existing) = self.ledger.deployment(name)?
            && existing.resource_id != resource_id
        {
            bail!(
                "deployment `{name}` already points at {}: pick another --name",
                existing.resource_id
            );
        }
        let recipe = self.recipe_named(recipe_name)?;
        self.logged(
            Some(name),
            "adopt",
            json!({"resource_id": resource_id, "recipe": recipe.name}),
            || {
                let instance = self.runpod()?.instance(resource_id)?;
                let runtime = instance
                    .image
                    .as_deref()
                    .and_then(|image| recipe.runtime_for_image(image, &self.settings))
                    .map_or_else(|| recipe.default_runtime.clone(), |r| r.name.clone());
                let volume = instance
                    .mounts
                    .iter()
                    .find(|(_, path)| *path == recipe.compute.volume_path)
                    .map(|(v, _)| v.clone());
                let deployment = Deployment {
                    name: name.to_string(),
                    provider: "runpod".into(),
                    recipe: recipe.name.clone(),
                    runtime,
                    resource_id: instance.id.clone(),
                    data_center: instance.data_center.clone(),
                    volume_id: volume,
                    status: Some(instance.status.clone()),
                    image: instance.image.clone(),
                    cost_per_hr: instance.cost_per_hr,
                    requested_at: None,
                    config_id: None,
                };
                self.ledger.save_deployment(&deployment)?;
                Ok(json!({"deployment": deployment.summary(), "instance": instance.summary()}))
            },
        )
    }

    /// Start, stop, restart or terminate. Terminating forgets the
    /// deployment but leaves its volume, which is billed on its own.
    pub fn act(&self, name: &str, action: Action) -> Result<Value> {
        let mut deployment = self.ledger.require(name)?;
        self.logged(
            Some(name),
            action.word(),
            json!({"resource_id": deployment.resource_id}),
            || {
                let stop_at = self.settings.get("RUNPOD_STOP_AT");
                let requested = ledger::now();
                let provider = self.provider(&deployment.provider)?;
                let starts = matches!(action, Action::Start | Action::Restart);
                let lease = if starts && self.actor.starts_with("mcp") {
                    Some(self.ledger.reserve(&self.actor, name, stop_at)?)
                } else {
                    None
                };
                // What to record when a start or restart may have taken but
                // cannot be confirmed: the billing state and the time, the
                // conservative record. (OPS-003, datapnt-convention ruling)
                let unconfirmed = |deployment: &mut Deployment| -> Result<()> {
                    deployment.requested_at = Some(requested);
                    deployment.status = Some(format!("RUNNING ({} asked, unconfirmed)", action.word()));
                    self.ledger.save_deployment(deployment)
                };
                let result = match match action {
                    // Retried, and a Pod already gone counts as done. (OPS-003)
                    Action::Terminate => provider::terminate(provider.as_ref(), &deployment.resource_id).map(|()| None),
                    // The same path as every stop: retried, and a refused
                    // certificate says at once that the Pod still bills.
                    Action::Stop => provider::stop(provider.as_ref(), &deployment.resource_id),
                    _ => provider.act(&deployment.resource_id, action, stop_at),
                } {
                    // Already gone, deleted outside modelpnt or by its stop
                    // time: terminating it is done, so the record goes too.
                    Err(error) if action == Action::Terminate && provider::status_of(&error) == Some(404) => None,
                    // A start that may have reached the provider may be
                    // billing, whatever came back.
                    Err(error) if starts && !provider::made_nothing(&error) => {
                        if lease.is_some() {
                            provider::stop(provider.as_ref(), &deployment.resource_id)
                                .context("unconfirmed MCP start and failed stop: check billing now")?;
                        }
                        unconfirmed(&mut deployment)?;
                        return Err(error);
                    }
                    other => other?,
                };
                if action == Action::Terminate {
                    self.ledger.forget_deployment(name)?;
                    return Ok(
                        json!({"terminated": deployment.resource_id, "volume_kept": deployment.volume_id,
                                 "note": "the network volume is billed until you delete it"}),
                    );
                }
                if matches!(action, Action::Start | Action::Restart) {
                    deployment.requested_at = Some(requested);
                }
                let result = if let Some(lease) = lease {
                    let check = provider.instance(&deployment.resource_id).and_then(|fresh| {
                        lease.check(&self.ledger, &fresh)?;
                        Ok(fresh)
                    });
                    match check {
                        Ok(fresh) => Some(fresh),
                        Err(error) => {
                            let stopped = provider::stop(provider.as_ref(), &deployment.resource_id);
                            unconfirmed(&mut deployment)?;
                            stopped.with_context(|| {
                                format!("deadline or rate unverified ({error}); stop failed, check billing now")
                            })?;
                            bail!("MCP deadline or rate unverified: {error}; stop requested, verify provider status");
                        }
                    }
                } else {
                    result
                };
                // An answer without the Pod says nothing of how it stands
                // now: read it back. If that fails too, record what was
                // asked as unconfirmed, never the old status. (OPS-003)
                let result = match result {
                    Some(instance) => Some(instance),
                    None => provider.instance(&deployment.resource_id).ok(),
                };
                let confirmed = result
                    .as_ref()
                    .is_some_and(|instance| self.refresh(&mut deployment, instance).is_ok());
                if !confirmed {
                    if starts {
                        unconfirmed(&mut deployment)?;
                    } else {
                        deployment.status = Some(format!("EXITED ({} asked, unconfirmed)", action.word()));
                        self.ledger.save_deployment(&deployment)?;
                    }
                }
                let result = result.filter(|_| confirmed);
                Ok(json!({"action": action.word(), "instance": result.map(|i| i.summary())}))
            },
        )
    }

    /// Replace the container image with another runtime's, keeping the Pod,
    /// its volume and its environment. Interrupts active requests.
    pub fn switch(&self, name: &str, runtime: &str) -> Result<Value> {
        let mut deployment = self.ledger.require(name)?;
        let recipe = self.recipe_for(&deployment)?;
        let image = recipe.runtime(runtime)?.image_for(&self.settings)?;
        self.logged(
            Some(name),
            "switch",
            json!({"runtime": runtime, "image": image}),
            || {
                let provider = self.provider(&deployment.provider)?;
                let current = provider.instance(&deployment.resource_id)?;
                if current.image.as_deref() == Some(image.as_str()) {
                    return Ok(json!({"unchanged": true, "runtime": runtime}));
                }
                if current.status != "RUNNING" {
                    bail!("start the Pod before switching its image");
                }
                let volume = deployment
                    .volume_id
                    .clone()
                    .or_else(|| self.settings.get("RUNPOD_VOLUME_ID").map(str::to_string));
                let mounted = current
                    .mounts
                    .iter()
                    .any(|(v, p)| Some(v) == volume.as_ref() && *p == recipe.compute.volume_path);
                if !mounted {
                    bail!(
                        "the model volume is not mounted on this Pod at {}",
                        recipe.compute.volume_path
                    );
                }
                let requested = ledger::now();
                let updated = provider.set_image(&deployment.resource_id, &image)?;
                if updated.image.as_deref() != Some(image.as_str()) {
                    bail!("the Pod did not take the requested image");
                }
                deployment.requested_at = Some(requested);
                deployment.runtime = runtime.to_string();
                // The Pod no longer runs the recorded preset: forget it, so
                // an experiment variant matching that preset is applied
                // rather than skipped as already running.
                deployment.config_id = None;
                self.refresh(&mut deployment, &updated)?;
                Ok(json!({"previous_image": current.image, "instance": updated.summary(),
                      "next": "reopen the tunnel and wait for the new engine"}))
            },
        )
    }
}

/// The instance a recipe needs, with these settings.
struct Prepared {
    provider: String,
    recipe: Recipe,
    runtime: String,
    data_center: String,
    volume: String,
    spec: InstanceSpec,
}

/// A provider the person named, or runpod.
fn provider_name(given: Option<&str>) -> Result<String> {
    let name = given.unwrap_or("runpod");
    if !provider::NAMES.contains(&name) {
        bail!("providers: {}", provider::NAMES.join(", "));
    }
    Ok(name.to_string())
}

pub fn instance_spec(
    settings: &Settings,
    recipe: &Recipe,
    name: &str,
    runtime: &str,
    data_center: &str,
    volume: &str,
) -> Result<InstanceSpec> {
    let mut env = recipe.pod_env(settings)?;
    // The runtime's own context setting: `pod_env` sends only the engine's,
    // and the vLLM image reads its context from VLLM_CONTEXT, so without
    // this a deploy or fanout of vLLM ran at the image's default.
    let serving = recipe.runtime(runtime)?;
    if let Some(name) = &serving.context_env {
        env.insert(name.clone(), serving.context_for(settings)?.to_string());
    }
    Ok(InstanceSpec {
        // Unique per request, so a Pod found after a lost answer is this
        // request's own. (OPS-003)
        name: provider::unique_name(&format!("modelpnt-{name}")),
        image: recipe.runtime(runtime)?.image_for(settings)?,
        data_center: data_center.to_string(),
        volume_id: volume.to_string(),
        env,
        stop_at: settings.get("RUNPOD_STOP_AT").map(str::to_string),
        registry: settings.get("RUNPOD_REGISTRY_ID").map(str::to_string),
        cpu: None,
        command: None,
    })
}

/// Deployment names become Pod names and file names.
pub fn check_name(name: &str) -> Result<()> {
    if name.is_empty() || name.len() > 40 || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_') {
        bail!("a deployment name is 1–40 letters, digits, `-` or `_`");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_vllm_deploy_sends_its_own_context_setting() {
        let recipe = crate::recipe::load("qwen4-35b-a3b").unwrap();
        let vllm = recipe.runtime("vllm").unwrap();
        let name = vllm
            .context_env
            .clone()
            .expect("the vLLM runtime names its context setting");
        let key = "k".repeat(40);
        let set = Settings::from_pairs(&[("QW_API_KEY", key.as_str()), (name.as_str(), "16384")]);
        let spec = instance_spec(&set, &recipe, "qwen4", "vllm", "EU-RO-1", "vol1").unwrap();
        assert_eq!(spec.env.get(&name).map(String::as_str), Some("16384"));
        // Unset, the runtime's own default is sent, not left to the image.
        let unset = Settings::from_pairs(&[("QW_API_KEY", key.as_str())]);
        let spec = instance_spec(&unset, &recipe, "qwen4", "vllm", "EU-RO-1", "vol1").unwrap();
        assert_eq!(spec.env.get(&name), Some(&vllm.context.to_string()));
        // qwengine has no such setting and gains none.
        let spec = instance_spec(&set, &recipe, "qwen4", "qwengine", "EU-RO-1", "vol1").unwrap();
        assert!(!spec.env.contains_key(&name));
    }

    /// Adopting records the Pod that was asked for or nothing: an answer
    /// about another Pod is refused before any row is made. (A17, review)
    #[test]
    fn adopt_records_nothing_from_another_pods_answer() {
        let (api, _) = crate::fanout::stand_in::serve(move |method, path, _| match (method, path) {
            ("GET", "/pods/pod7") => (200, json!({"id": "other", "name": "someone-else", "status": "RUNNING"})),
            _ => (404, json!({"code": "not_found"})),
        });
        let ops = Ops {
            settings: Settings::from_pairs(&[("RUNPOD_API_KEY", "rpa_test"), ("MODELPNT_RUNPOD_API", api.as_str())]),
            ledger: Ledger::in_memory().unwrap(),
            actor: PERSON.into(),
            recipe: None,
            db_path: std::env::temp_dir().join("modelpnt-ops-adopt.sqlite3"),
        };
        let error = ops.adopt("qwen4", "pod7", "qwen4-35b-a3b").unwrap_err();
        assert!(format!("{error:#}").contains("answered for another"), "{error:#}");
        assert!(ops.ledger.deployments().unwrap().is_empty(), "no row was made");
    }

    /// A read over MCP may refresh what the provider reported, but never
    /// what modelpnt believes it made or owns: whatever the provider
    /// answers (an empty answer, an error, a gone Pod, another Pod), the
    /// deployment stays, with its id, provider, volume and configuration.
    /// (A17, datapnt-convention ruling)
    #[test]
    fn a_read_over_mcp_never_changes_what_a_deployment_is() {
        let answers = [
            (200, json!({})),
            (500, json!({"code": "internal"})),
            (404, json!({"code": "not_found"})),
            (
                200,
                json!({"id": "other", "name": "someone-else", "status": "EXITED", "dataCenterId": "US-KS-2"}),
            ),
        ];
        for (code, body) in answers {
            let answer = body.clone();
            let (api, _) = crate::fanout::stand_in::serve(move |method, path, _| match (method, path) {
                ("GET", "/pods/pod7") => (code, answer.clone()),
                _ => (404, json!({"code": "not_found"})),
            });
            let ops = Ops {
                settings: Settings::from_pairs(&[
                    ("RUNPOD_API_KEY", "rpa_test"),
                    ("MODELPNT_RUNPOD_API", api.as_str()),
                ]),
                ledger: Ledger::in_memory().unwrap(),
                actor: "mcp:agent".into(),
                recipe: None,
                db_path: std::env::temp_dir().join("modelpnt-ops-read.sqlite3"),
            };
            let made = crate::ledger::Deployment {
                name: "qwen4".into(),
                provider: "runpod".into(),
                recipe: "qwen4-35b-a3b".into(),
                runtime: "qwengine".into(),
                resource_id: "pod7".into(),
                data_center: Some("EU-RO-1".into()),
                volume_id: Some("vol1".into()),
                config_id: Some("cfg1".into()),
                ..Default::default()
            };
            ops.ledger.save_deployment(&made).unwrap();
            let _ = ops.show_deployment("qwen4");
            let kept = ops
                .ledger
                .require("qwen4")
                .unwrap_or_else(|e| panic!("{code} {body}: the row went: {e:#}"));
            let identity = |d: &crate::ledger::Deployment| {
                (
                    d.name.clone(),
                    d.provider.clone(),
                    d.resource_id.clone(),
                    d.volume_id.clone(),
                    d.config_id.clone(),
                )
            };
            assert_eq!(identity(&kept), identity(&made), "{code} {body}");
            assert_eq!(ops.ledger.deployments().unwrap().len(), 1, "{code} {body}: no row made");
        }
    }

    /// An action the provider took without confirming how the Pod now
    /// stands is read back. If that fails or answers for another Pod, the
    /// record is the conservative one: after a start or restart, which may
    /// be billing, RUNNING unconfirmed with the time it was asked; after a
    /// stop, EXITED unconfirmed. A start answered for another Pod is
    /// refused, and still recorded as maybe billing. (OPS-003, A17, review)
    #[test]
    fn an_action_not_confirmed_records_the_billing_state() {
        let other = json!({"id": "other", "name": "someone-else", "status": "EXITED"});
        let mine = |status: &str| json!({"id": "pod7", "name": "modelpnt-qwen4", "status": status});
        let unconfirmed = |word: &str, state: &str| format!("{state} ({word} asked, unconfirmed)");
        for action in [Action::Start, Action::Restart, Action::Stop] {
            let word = action.word();
            let after = if action == Action::Stop { "EXITED" } else { "RUNNING" };
            // (what the action answers, what a read answers, the status
            // recorded, whether the call fails)
            let cases = [
                ((200, json!({})), (200, mine(after)), after.to_string(), false),
                (
                    (200, json!({})),
                    (500, json!({"code": "internal"})),
                    unconfirmed(word, after),
                    false,
                ),
                ((200, json!({})), (200, other.clone()), unconfirmed(word, after), false),
                (
                    (200, other.clone()),
                    (200, mine(after)),
                    if action == Action::Stop {
                        "RUNNING".to_string()
                    } else {
                        unconfirmed(word, "RUNNING")
                    },
                    true,
                ),
            ];
            for (answer, read, recorded, fails) in cases {
                let (answer2, read2) = (answer.clone(), read.clone());
                let (api, _) = crate::fanout::stand_in::serve(move |method, path, _| match (method, path) {
                    ("POST", "/pods/pod7/action") => answer2.clone(),
                    ("GET", "/pods/pod7") => read2.clone(),
                    _ => (404, json!({"code": "not_found"})),
                });
                let ops = Ops {
                    settings: Settings::from_pairs(&[
                        ("RUNPOD_API_KEY", "rpa_test"),
                        ("MODELPNT_RUNPOD_API", api.as_str()),
                    ]),
                    ledger: Ledger::in_memory().unwrap(),
                    actor: PERSON.into(),
                    recipe: None,
                    db_path: std::env::temp_dir().join("modelpnt-ops-unconfirmed.sqlite3"),
                };
                let before = if action == Action::Start { "EXITED" } else { "RUNNING" };
                ops.ledger
                    .save_deployment(&crate::ledger::Deployment {
                        name: "qwen4".into(),
                        provider: "runpod".into(),
                        recipe: "qwen4-35b-a3b".into(),
                        runtime: "qwengine".into(),
                        resource_id: "pod7".into(),
                        status: Some(if action == Action::Stop {
                            "RUNNING".into()
                        } else {
                            before.into()
                        }),
                        ..Default::default()
                    })
                    .unwrap();
                let done = ops.act("qwen4", action);
                let case = format!("{word}: action {answer:?}, read {read:?}");
                assert_eq!(done.is_err(), fails, "{case}: {done:?}");
                let kept = ops.ledger.require("qwen4").unwrap();
                assert_eq!(kept.status.as_deref(), Some(recorded.as_str()), "{case}");
                assert_eq!(kept.resource_id, "pod7", "{case}");
                if action != Action::Stop {
                    assert!(kept.requested_at.is_some(), "{case}: the time it was asked is kept");
                }
            }
        }
    }

    /// `stop` on a deployment takes the shared stop path: a failing answer
    /// is tried again, as every stop is, and a refused certificate gets
    /// that path's sentence. (OPS-003, review 5)
    #[test]
    fn stopping_a_deployment_takes_the_shared_stop_path() {
        let refusals = std::sync::Arc::new(std::sync::Mutex::new(0));
        let count = refusals.clone();
        let (api, _) = crate::fanout::stand_in::serve(move |method, path, body| match (method, path) {
            ("POST", "/pods/pod7/action") if body["action"] == "stop" => {
                let mut n = count.lock().unwrap();
                *n += 1;
                if *n < 3 {
                    (500, json!({"code": "internal"}))
                } else {
                    (200, json!({}))
                }
            }
            _ => (404, json!({"code": "not_found"})),
        });
        let ops = Ops {
            settings: Settings::from_pairs(&[("RUNPOD_API_KEY", "rpa_test"), ("MODELPNT_RUNPOD_API", api.as_str())]),
            ledger: Ledger::in_memory().unwrap(),
            actor: PERSON.into(),
            recipe: None,
            db_path: std::env::temp_dir().join("modelpnt-ops-stop.sqlite3"),
        };
        ops.ledger
            .save_deployment(&crate::ledger::Deployment {
                name: "qwen4".into(),
                provider: "runpod".into(),
                recipe: "qwen4-35b-a3b".into(),
                runtime: "qwengine".into(),
                resource_id: "pod7".into(),
                ..Default::default()
            })
            .unwrap();
        ops.act("qwen4", Action::Stop).unwrap();
        assert_eq!(*refusals.lock().unwrap(), 3, "tried until it was taken");
    }

    #[test]
    fn an_interrupt_during_a_deploy_terminates_the_pod_it_made() {
        // The interrupt arrives while the create is in flight: the stand-in
        // raises it as it answers, as Ctrl-C would mid-request.
        let interrupt = crate::interrupt::watch();
        let raise = interrupt.clone();
        let (api, seen) = crate::fanout::stand_in::serve(move |method, path, body| match (method, path) {
            ("GET", "/pods") => (200, json!([])),
            ("POST", "/pods") => {
                raise.raise();
                (
                    200,
                    json!({"id": "pod9", "name": body["name"], "status": "RUNNING", "dataCenterId": "EU-RO-1"}),
                )
            }
            ("POST", "/pods/pod9/action") if body["action"] == "terminate" => (200, json!({})),
            _ => (404, json!({"code": "not_found"})),
        });
        let key = "k".repeat(40);
        let ops = Ops {
            settings: Settings::from_pairs(&[
                ("QW_API_KEY", key.as_str()),
                ("RUNPOD_API_KEY", "rpa_test"),
                ("MODELPNT_RUNPOD_API", api.as_str()),
            ]),
            ledger: Ledger::in_memory().unwrap(),
            actor: PERSON.into(),
            recipe: None,
            db_path: std::env::temp_dir().join("modelpnt-ops-interrupt.sqlite3"),
        };
        let recipe = crate::recipe::load("qwen4-35b-a3b").unwrap();
        let config = crate::config::Config::from_settings(&recipe, "qwengine", &ops.settings).unwrap();
        let options = DeployOptions {
            provider: None,
            runtime: None,
            data_center: Some("EU-RO-1".into()),
            volume_id: Some("vol1".into()),
        };
        let error = ops.deploy_with("qwen4", &config, options).unwrap_err();
        assert!(format!("{error:#}").contains("Pod pod9 was terminated"), "{error:#}");
        let requests: Vec<String> = seen
            .lock()
            .unwrap()
            .iter()
            .map(|(m, p, _)| format!("{m} {p}"))
            .collect();
        assert!(requests.contains(&"POST /pods/pod9/action".to_string()), "{requests:?}");
        assert!(
            ops.ledger.deployment("qwen4").unwrap().is_none(),
            "nothing left recorded"
        );

        // Interrupted before it asks: nothing is requested at all.
        let before = seen.lock().unwrap().len();
        let error = ops
            .deploy_with(
                "qwen5",
                &config,
                DeployOptions {
                    provider: None,
                    runtime: None,
                    data_center: Some("EU-RO-1".into()),
                    volume_id: Some("vol1".into()),
                },
            )
            .unwrap_err();
        assert!(format!("{error:#}").contains("nothing was created"), "{error:#}");
        assert_eq!(seen.lock().unwrap().len(), before);
        drop(interrupt);
    }

    fn ops(actor: &str) -> Ops {
        Ops {
            settings: Settings::default(),
            ledger: Ledger::in_memory().unwrap(),
            actor: actor.into(),
            recipe: None,
            db_path: std::env::temp_dir().join("modelpnt-ops-test.sqlite3"),
        }
    }

    #[test]
    fn only_the_person_at_a_terminal_acts_on_what_modelpnt_did_not_make() {
        for limited in ["cli:script", "mcp:claudecode", "mcp:unknown"] {
            let ops = ops(limited);
            assert!(!ops.is_person());
            let pod = ops.instance_terminate("someones-pod", None).unwrap_err();
            assert!(pod.to_string().contains("agent or a script"), "{limited}: {pod:#}");
            let volume = ops.volume_remove("someones-volume", None).unwrap_err();
            assert!(
                volume.to_string().contains("agent or a script"),
                "{limited}: {volume:#}"
            );
        }
        // The person passes the guard: what stops them here is the missing
        // provider key, not the guard.
        let person = ops(PERSON);
        assert!(person.is_person());
        let pod = person.instance_terminate("someones-pod", None).unwrap_err();
        assert!(!format!("{pod:#}").contains("agent or a script"), "{pod:#}");
    }
}

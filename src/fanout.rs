//! Search several locations at once for one Pod. (LIFE-002)
//!
//! Ported from the Python CLI's `fanout.py`. Each round tries one data
//! center from every selected group concurrently; the group order is the
//! preference when more than one succeeds. Locations other than the
//! configured volume's get temporary volumes, because a Pod and its volume
//! must share a data center. The winner is kept, extra Pods are terminated
//! and their temporary volumes deleted.
//!
//! Progress is saved after every request, so an interrupted search can be
//! resumed with the same arguments, or cleaned up with `--cleanup`.

use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
    sync::Mutex,
    thread,
    time::Duration,
};

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

use crate::{
    ledger::{self, Deployment},
    ops::{Ops, check_name},
    provider::{self, Location, Provider},
    recipe::Recipe,
};

const STOCK_ORDER: &[&str] = &["HIGH", "MEDIUM", "LOW", "UNKNOWN", "NONE"];

/// Groups of locations in preference order, each sorted best stock first.
/// A selector is a region (`EUROPE`), `US` (every `US-` ID), `ALL`, or an
/// exact data-center ID. A location appears in the first group that takes it.
pub fn candidate_groups(
    sites: &[Location],
    selectors: &[String],
    volume_type: &str,
    gpu: &str,
) -> Result<Vec<Vec<Location>>> {
    let regions: BTreeSet<&str> = sites.iter().map(|s| s.region.as_str()).collect();
    let ids: BTreeSet<&str> = sites.iter().map(|s| s.id.as_str()).collect();
    let mut expanded = Vec::new();
    for selector in selectors {
        let upper = selector.to_ascii_uppercase();
        let choice = if ids.contains(upper.as_str()) {
            upper
        } else {
            upper.replace('-', "_")
        };
        if choice == "ALL" {
            expanded.extend(regions.iter().map(|r| r.to_string()));
        } else if choice == "US" || regions.contains(choice.as_str()) || ids.contains(choice.as_str()) {
            expanded.push(choice);
        } else {
            bail!("unknown location `{selector}`: `modelpnt location list` lists the regions and data-center IDs");
        }
    }
    let mut seen = BTreeSet::new();
    let mut groups = Vec::new();
    for choice in expanded {
        let mut group: Vec<Location> = sites
            .iter()
            .filter(|s| s.id == choice || s.region == choice || (choice == "US" && s.id.starts_with("US-")))
            .filter(|s| s.volume_types.iter().any(|t| t == volume_type))
            .filter(|s| seen.insert(s.id.clone()))
            .cloned()
            .collect();
        group.sort_by_key(|s| {
            (
                STOCK_ORDER.iter().position(|o| *o == s.stock(gpu)).unwrap_or(3),
                s.id.clone(),
            )
        });
        if !group.is_empty() {
            groups.push(group);
        }
    }
    Ok(groups)
}

/// Within each group, data centers holding a filled cache come first, so
/// the search tries the warm ones before the cold. Group order, the
/// person's preference, is kept.
fn prefer_cached(groups: &mut [Vec<Location>], caches: &[crate::ledger::Cache]) {
    for group in groups {
        group.sort_by_key(|s| !caches.iter().any(|c| c.data_center == s.id));
    }
}

/// The saved state of one search.
struct Search<'a> {
    agent: bool,
    settings: &'a crate::settings::Settings,
    provider: &'a dyn Provider,
    /// Every Pod and volume the search makes is recorded here at creation,
    /// so `status` shows it whatever happens to this process. The search's
    /// own connection, since its workers record from their threads.
    ledger: Mutex<ledger::Ledger>,
    recipe: &'a Recipe,
    file: PathBuf,
    data: Mutex<Value>,
}

impl Search<'_> {
    fn persist(&self, data: &Value) -> Result<()> {
        let temporary = self.file.with_extension("tmp");
        fs::write(&temporary, serde_json::to_string_pretty(data)?)?;
        fs::rename(&temporary, &self.file)?;
        Ok(())
    }

    fn get(&self, pointer: &str) -> Value {
        self.data
            .lock()
            .expect("search state")
            .pointer(pointer)
            .cloned()
            .unwrap_or(Value::Null)
    }

    fn record(&self, dc: &str, values: Value) -> Result<()> {
        let mut data = self.data.lock().expect("search state");
        let entry = data["entries"]
            .as_object_mut()
            .expect("entries")
            .entry(dc)
            .or_insert_with(|| json!({}));
        for (key, value) in values.as_object().expect("an object") {
            entry[key] = value.clone();
        }
        self.persist(&data)
    }

    fn resource_name(&self, dc: &str) -> String {
        format!(
            "modelpnt-{}-{}",
            self.get("/search_id").as_str().unwrap_or("search"),
            dc.to_ascii_lowercase()
        )
    }

    /// Settle requests whose answer was lost: find the resource by name.
    fn reconcile(&self) -> Result<()> {
        let entries = self.get("/entries");
        let mut unsettled = Vec::new();
        for (dc, entry) in entries.as_object().into_iter().flatten() {
            let Some(pending) = entry["pending"].as_str() else {
                continue;
            };
            let name = self.provider.listed_name(&self.resource_name(dc));
            // One site that cannot be settled does not stop the others, and
            // is named so its resource can be found by hand. (OPS-003)
            if let Err(error) = self.settle_pending(dc, pending, &name) {
                unsettled.push(format!(
                    "{dc}: a {pending} named {name} may exist but could not be settled ({error:#}); check `modelpnt instance list` and `modelpnt volume list`"
                ));
            }
        }
        if !unsettled.is_empty() {
            bail!("{}", unsettled.join("; "));
        }
        Ok(())
    }

    /// Find a pending request's resource by name and record it, or clear
    /// the request once a minute of looking finds nothing.
    fn settle_pending(&self, dc: &str, pending: &str, name: &str) -> Result<()> {
        {
            let look = || -> Result<Vec<String>> {
                Ok(if pending == "volume" {
                    self.provider
                        .volumes()?
                        .into_iter()
                        .filter(|v| v.name == name)
                        .map(|v| v.id)
                        .collect()
                } else {
                    self.provider
                        .instances()?
                        .into_iter()
                        .filter(|i| i.name == name)
                        .map(|i| i.id)
                        .collect()
                })
            };
            // A provider may list a new resource well after making it, and
            // a listing can fail: look for about a minute, and decide the
            // request made nothing only if a listing worked and never
            // showed it.
            let (mut found, mut listed, mut last) = (Vec::new(), false, None);
            for attempt in 0..provider::LOOKUPS {
                if attempt > 0 {
                    thread::sleep(provider::lookup_pause());
                }
                match look() {
                    Ok(ids) => {
                        listed = true;
                        found = ids;
                        if !found.is_empty() {
                            break;
                        }
                    }
                    // Every listing would meet the same certificate.
                    Err(error) if provider::refused_certificate(&error) && !listed => return Err(error),
                    Err(error) => last = Some(error),
                }
            }
            if !listed && let Some(error) = last {
                return Err(error);
            }
            // Nothing by that name: the request made nothing, so the search
            // and its cleanup go on rather than stopping here for good.
            let Some((first, extra)) = found.split_first() else {
                eprintln!("{dc}: no {pending} named {name} was made.");
                return self.record(dc, json!({"pending": null}));
            };
            self.owned(dc, pending, first, None)?;
            self.record(dc, json!({pending: first, "pending": null}))?;
            // A retried request can make two: the extras go at once.
            for id in extra {
                self.owned(dc, pending, id, None)?;
                self.release(pending, id)?;
            }
        }
        Ok(())
    }

    /// Put a Pod or volume the search made in the ledger.
    fn owned(&self, dc: &str, kind: &str, id: &str, cost_per_hr: Option<f64>) -> Result<()> {
        if kind == "pod" {
            self.ledger
                .lock()
                .expect("ledger")
                .save_working_pod(&ledger::WorkingPod {
                    pod_id: id.to_string(),
                    provider: self.provider.name().into(),
                    data_center: dc.to_string(),
                    purpose: "capacity search".into(),
                    cost_per_hr,
                    teardown_error: None,
                })
        } else {
            let volume_type = self.get("/volume_type").as_str().unwrap_or("STANDARD").to_string();
            self.ledger.lock().expect("ledger").save_volume(&ledger::OwnedVolume {
                volume_id: id.to_string(),
                provider: self.provider.name().into(),
                data_center: dc.to_string(),
                size_gb: self.get("/volume_size").as_u64().unwrap_or(75) as u32,
                price_gb_month: self.get(&format!("/prices/{dc}")).as_f64(),
                volume_type,
            })
        }
    }

    /// Terminate a Pod or delete a volume the search made, and forget it
    /// once the provider confirms. A failure keeps it in `status`.
    fn release(&self, kind: &str, id: &str) -> Result<()> {
        if kind == "pod" {
            match provider::terminate(self.provider, id) {
                Err(error) => {
                    self.ledger
                        .lock()
                        .expect("ledger")
                        .teardown_failed(id, "terminate failed")?;
                    return Err(error.context(format!("terminating search Pod {id} failed")));
                }
                _ => self.ledger.lock().expect("ledger").forget_working_pod(id)?,
            };
            return Ok(());
        }
        for attempt in 0..6 {
            match self.provider.delete_volume(id) {
                Ok(()) => break,
                Err(error) => match provider::status_of(&error) {
                    Some(404) => break,
                    Some(409 | 429 | 500 | 502 | 503 | 504) if attempt < 5 => thread::sleep(Duration::from_secs(5)),
                    _ => return Err(error.context(format!("deleting search volume {id} failed"))),
                },
            }
        }
        self.ledger.lock().expect("ledger").forget_volume(id)?;
        Ok(())
    }

    /// Create a volume or a Pod; `None` when capacity or rate limits said no.
    fn create(&self, dc: &str, kind: &str, work: impl FnOnce() -> Result<String>) -> Result<Option<String>> {
        self.record(dc, json!({"pending": kind}))?;
        match work() {
            Ok(id) => {
                self.record(dc, json!({kind: id, "pending": null}))?;
                Ok(Some(id))
            }
            Err(error) => {
                // A clear refusal means nothing was made; a 5xx or timeout may have.
                if provider::made_nothing(&error) {
                    self.record(dc, json!({"pending": null}))?;
                }
                if provider::is_capacity(&error) {
                    eprintln!("{dc}: {kind} capacity or rate limit prevented allocation.");
                    return Ok(None);
                }
                Err(error)
            }
        }
    }

    fn try_site(&self, deployment: &str, runtime: &str, site: &Location) -> Result<Option<String>> {
        let dc = site.id.as_str();
        // Nothing new once an interrupt has come. (OPS-004)
        crate::interrupt::check()?;
        let volume = match self.get(&format!("/entries/{dc}/volume")).as_str() {
            Some(id) => id.to_string(),
            None => {
                let name = self.resource_name(dc);
                let (size, kind) = (
                    self.get("/volume_size").as_u64().unwrap_or(75) as u32,
                    self.get("/volume_type"),
                );
                let kind = kind.as_str().unwrap_or("STANDARD").to_string();
                if let Some(price) = site.volume_price(&kind) {
                    let mut data = self.data.lock().expect("search state");
                    data["prices"][dc] = json!(price);
                }
                // Through the shared create, as every create goes: the name
                // is checked unused first, and a lost answer is looked for
                // and recorded. (OPS-003)
                match self.create(dc, "volume", || {
                    let made = provider::create_volume_recorded(self.provider, &name, dc, size, &kind, |volume| {
                        self.owned(dc, "volume", &volume.id, None)
                    })?;
                    Ok(made.id)
                })? {
                    Some(id) => id,
                    None => return Ok(None),
                }
            }
        };
        // Nor a Pod, if the interrupt came while the volume was made.
        crate::interrupt::check()?;
        let mut spec = crate::ops::instance_spec(self.settings, self.recipe, deployment, runtime, dc, &volume)?;
        spec.name = self.resource_name(dc);
        eprintln!(
            "{dc}: trying {} × {}.",
            self.recipe.compute.gpu_count, self.recipe.compute.gpu
        );
        self.create(dc, "pod", || {
            let lease = if self.agent {
                Some(
                    self.ledger
                        .lock()
                        .expect("ledger")
                        .reserve("mcp:fanout", deployment, spec.stop_at.as_deref())?,
                )
            } else {
                None
            };
            let made = provider::create_recorded(self.provider, self.recipe, &spec, |pod| {
                self.owned(dc, "pod", &pod.id, pod.cost_per_hr)
            })?;
            if let Some(lease) = lease {
                let check = self
                    .provider
                    .instance(&made.id)
                    .and_then(|fresh| lease.check(&self.ledger.lock().expect("ledger"), &fresh));
                if let Err(error) = check {
                    provider::terminate(self.provider, &made.id)
                        .context("fanout deadline unverified and termination failed, check billing now")?;
                    bail!("fanout deadline unverified: {error}; terminated {}", made.id);
                }
            }
            Ok(made.id)
        })
    }

    /// Keep the winner as the deployment, then release the rest. If the
    /// winner cannot be kept, it is released with the rest, so nothing the
    /// search made is left out of both the deployments and the cleanup.
    fn keep(&self, ledger: &crate::ledger::Ledger, name: &str, dc: &str) -> Result<()> {
        if let Err(error) = self.select_winner(ledger, name, dc) {
            let pod = self.get(&format!("/entries/{dc}/pod"));
            if let Some(kept) = ledger.deployment(name).ok().flatten()
                && pod.as_str() == Some(kept.resource_id.as_str())
            {
                ledger.forget_deployment(name).ok();
            }
            {
                let mut data = self.data.lock().expect("search state");
                data["winner"] = Value::Null;
                self.persist(&data)?;
            }
            let mut error = error.context(format!("the winner at {dc} could not be kept, so it is released too"));
            if let Err(left) = self.cleanup() {
                error = error.context(format!("{left:#}"));
            }
            return Err(error);
        }
        self.cleanup()
    }

    fn select_winner(&self, ledger: &crate::ledger::Ledger, name: &str, dc: &str) -> Result<()> {
        {
            let mut data = self.data.lock().expect("search state");
            data["winner"] = json!(dc);
            self.persist(&data)?;
        }
        let pod = self
            .get(&format!("/entries/{dc}/pod"))
            .as_str()
            .unwrap_or_default()
            .to_string();
        let volume = self.get(&format!("/entries/{dc}/volume")).as_str().map(str::to_string);
        // One failed read should not lose the winner: try it a few times.
        let mut read = self.provider.instance(&pod);
        for _ in 1..3 {
            if read.as_ref().is_ok() || read.as_ref().is_err_and(provider::refused_certificate) {
                break;
            }
            thread::sleep(provider::retry_pause());
            read = self.provider.instance(&pod);
        }
        let instance = read.with_context(|| format!("cannot read the winning Pod {pod}"))?;
        ledger.save_deployment(&Deployment {
            name: name.to_string(),
            provider: self.provider.name().into(),
            recipe: self.recipe.name.clone(),
            runtime: self.get("/runtime").as_str().unwrap_or_default().to_string(),
            resource_id: pod.clone(),
            data_center: Some(dc.to_string()),
            volume_id: volume.clone(),
            status: Some(instance.status.clone()),
            image: instance.image.clone(),
            cost_per_hr: instance.cost_per_hr,
            requested_at: Some(ledger::now()),
            config_id: None,
        })?;
        // The winner is a deployment now; its volume stays recorded, since
        // it outlives the search and bills monthly until `volume remove`.
        self.ledger.lock().expect("ledger").forget_working_pod(&pod)?;
        eprintln!("Keeping {dc}: Pod {pod} with volume {}.", volume.unwrap_or_default());
        Ok(())
    }

    /// Act on one round's answers. Every site's answer is read before any
    /// error is acted on, so a failure at one never strands a Pod made at
    /// another: with a winner it is kept and the rest released; with only
    /// errors, everything the search made is released before reporting.
    fn settle(
        &self,
        deployments: &crate::ledger::Ledger,
        name: &str,
        sites: &[&Location],
        results: Vec<Result<Option<String>>>,
    ) -> Result<Option<String>> {
        let mut winner = None;
        let mut errors = Vec::new();
        // Interrupted during the round: keep nothing, release all. (OPS-004)
        let interrupted = crate::interrupt::requested();
        if interrupted {
            errors.push("interrupted".to_string());
        }
        for (site, result) in sites.iter().zip(results) {
            match result {
                Ok(Some(_)) if winner.is_none() && !interrupted => winner = Some(site.id.clone()),
                Ok(_) => {}
                Err(error) => errors.push(format!("{}: {error:#}", site.id)),
            }
        }
        if let Some(dc) = winner {
            for error in &errors {
                eprintln!("{error}");
            }
            self.keep(deployments, name, &dc)?;
            return Ok(Some(dc));
        }
        if errors.is_empty() {
            return Ok(None);
        }
        let released = self.cleanup();
        let mut error = anyhow::anyhow!("the search stopped: {}", errors.join("; "));
        if let Err(left) = released {
            error = error.context(format!("{left:#}"));
        }
        Err(error)
    }

    /// Wait between rounds. An interrupt releases everything the search
    /// made before the error goes up. (OPS-004)
    fn pause(&self, interval: Duration) -> Result<()> {
        self.or_release(crate::interrupt::sleep(interval))
    }

    /// Pass a result on, but on an error release everything the search
    /// made first, so no failure strands a Pod. (OPS-003)
    fn or_release<T>(&self, result: Result<T>) -> Result<T> {
        result.map_err(|error| match self.cleanup() {
            Ok(()) => error.context("everything the search made was released"),
            Err(left) => error.context(format!("{left:#}")),
        })
    }

    fn cleanup(&self) -> Result<()> {
        // What is known is released even when a pending request cannot be
        // settled; the unsettled one is reported by name. (OPS-003)
        let mut failed: Vec<String> = self.reconcile().err().map(|e| format!("{e:#}")).into_iter().collect();
        let winner = self.get("/winner");
        let entries = self.get("/entries");
        for (dc, entry) in entries.as_object().into_iter().flatten() {
            if winner.as_str() == Some(dc) {
                continue;
            }
            // Release everything, then report every failure with its ID.
            if let Some(pod) = entry["pod"].as_str() {
                match self.release("pod", pod) {
                    Ok(()) => self.record(dc, json!({"pod": null}))?,
                    Err(error) => failed.push(format!("{error:#}")),
                }
            }
            // A Pod request still unsettled may have a Pod on this volume:
            // keep the volume until it is settled.
            let unsettled = entry["pending"] == "pod";
            if let Some(volume) = entry["volume"]
                .as_str()
                .filter(|_| entry["created_volume"] != false && !unsettled)
            {
                match self.release("volume", volume) {
                    Ok(()) => {
                        eprintln!("{dc}: cleaned up temporary volume {volume}.");
                        self.record(dc, json!({"volume": null}))?;
                    }
                    Err(error) => failed.push(format!("{error:#}")),
                }
            }
        }
        if !failed.is_empty() {
            bail!(
                "cleanup left resources billing; they stay in `status`, and `fanout --cleanup` retries: {}",
                failed.join("; ")
            );
        }
        fs::remove_file(&self.file).ok();
        Ok(())
    }
}

/// Removes the lock file when the search ends, however it ends. The file
/// holds its owner's process ID, so a lock left by a search that died is
/// taken over rather than blocking resume and `--cleanup` for good.
struct Lock(PathBuf);

impl Lock {
    fn take(path: &Path) -> Result<Lock> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        for _ in 0..2 {
            if let Ok(mut file) = fs::OpenOptions::new().write(true).create_new(true).open(path) {
                use std::io::Write;
                write!(file, "{}", std::process::id())?;
                return Ok(Lock(path.to_path_buf()));
            }
            // A PID reused by another program reads as alive: that refuses,
            // which is the safe way to be wrong.
            let owner = fs::read_to_string(path).ok().and_then(|t| t.trim().parse::<u32>().ok());
            match owner {
                Some(pid) if !alive(pid) => {
                    eprintln!("Taking over the lock left by search process {pid}, which is gone.");
                    fs::remove_file(path).ok();
                }
                _ => break,
            }
        }
        bail!(
            "a fanout is already running (or its lock names no process): check `modelpnt instance list` before removing {}",
            path.display()
        )
    }
}

/// Whether a process is running, asked of the operating system.
fn alive(pid: u32) -> bool {
    if pid == std::process::id() {
        return true;
    }
    #[cfg(windows)]
    let output = crate::child::system("tasklist")
        .args(["/FI", &format!("PID eq {pid}"), "/NH", "/FO", "CSV"])
        .output();
    #[cfg(not(windows))]
    let output = crate::child::system("kill").args(["-0", &pid.to_string()]).output();
    match output {
        #[cfg(windows)]
        Ok(out) => String::from_utf8_lossy(&out.stdout).contains(&format!("\"{pid}\"")),
        #[cfg(not(windows))]
        Ok(out) => out.status.success(),
        // Cannot ask: assume it lives, and refuse.
        Err(_) => true,
    }
}

impl Drop for Lock {
    fn drop(&mut self) {
        fs::remove_file(&self.0).ok();
    }
}

pub struct Request<'a> {
    pub name: &'a str,
    pub recipe: &'a str,
    pub runtime: Option<&'a str>,
    pub selectors: Vec<String>,
    pub interval: Duration,
    pub cleanup: bool,
}

pub fn search(ops: &Ops, request: Request) -> Result<Value> {
    check_name(request.name)?;
    if request.interval < Duration::from_secs(30) {
        bail!("use a retry interval of at least 30 seconds");
    }
    let recipe = ops.recipe_named(request.recipe)?;
    let runtime = request.runtime.unwrap_or(&recipe.default_runtime).to_string();
    recipe.runtime(&runtime)?.image_for(&ops.settings)?;
    recipe.pod_env(&ops.settings)?;
    let dir = ops.db_path.parent().map(Path::to_path_buf).unwrap_or_default();
    let file = dir.join(format!("fanout-{}.json", request.name));
    let _lock = Lock::take(&file.with_extension("lock"))?;
    let provider = ops.provider("runpod")?;
    let volume_type = ops
        .settings
        .get_or("RUNPOD_VOLUME_TYPE", &recipe.compute.volume_type)
        .to_string();
    let volume_size: u32 = ops.settings.number("RUNPOD_VOLUME_GB", recipe.compute.volume_gb)?;

    let fresh = !file.exists();
    if request.cleanup && fresh {
        return Ok(json!({"cleaned": false, "note": "no fanout to clean up"}));
    }
    let data = if fresh {
        if ops.ledger.deployment(request.name)?.is_some() {
            bail!(
                "deployment `{}` exists: terminate it, or pick another --name for the search",
                request.name
            );
        }
        json!({
            "search_id": format!("{:x}", (ledger::now() * 1000.0) as u64 % 0xffff_ffff),
            "selectors": request.selectors, "runtime": runtime, "recipe": recipe.name,
            "volume_type": volume_type, "volume_size": volume_size, "entries": {},
        })
    } else {
        serde_json::from_str(&fs::read_to_string(&file)?).with_context(|| format!("cannot read {}", file.display()))?
    };
    if ops.actor.starts_with("mcp") && !request.cleanup {
        ops.ledger.check_deadline(ops.settings.get("RUNPOD_STOP_AT"))?;
    }
    let search = Search {
        agent: ops.actor.starts_with("mcp"),
        settings: &ops.settings,
        provider: provider.as_ref(),
        ledger: Mutex::new(ops.ledger.reopen()?),
        recipe: &recipe,
        file: file.clone(),
        data: Mutex::new(data),
    };
    search.persist(&search.data.lock().expect("search state"))?;
    search.reconcile()?;

    let detail = json!({"selectors": request.selectors, "runtime": runtime, "cleanup": request.cleanup});
    ops.logged(Some(request.name), "fanout", detail, || {
        if let Some(dc) = search.get("/winner").as_str().map(str::to_string) {
            if ops.ledger.deployment(request.name)?.is_none() {
                search.keep(&ops.ledger, request.name, &dc)?;
            } else {
                search.cleanup()?;
            }
            return Ok(json!({"winner": dc, "resumed": true}));
        }
        if request.cleanup {
            // With no winner chosen, every Pod the search made is released
            // too: a Pod nobody chose only bills.
            search.cleanup()?;
            return Ok(json!({"cleaned": true}));
        }
        let same = (
            search.get("/selectors"),
            search.get("/runtime"),
            search.get("/volume_type"),
            search.get("/volume_size"),
        ) == (
            json!(request.selectors),
            json!(runtime),
            json!(volume_type),
            json!(volume_size),
        );
        if !same {
            bail!("resume with the original locations, runtime and volume settings, or use --cleanup");
        }
        // Filled model caches for this recipe: a Pod there starts warm. (COLD-003)
        let caches: Vec<crate::ledger::Cache> = ops
            .ledger
            .caches()?
            .into_iter()
            .filter(|c| c.recipe == recipe.name && c.state == "filled" && c.volume_type == volume_type)
            .collect();
        // Any error from here on releases what the search made first: a
        // failed listing in a later round must not strand earlier Pods.
        let searched = (|| -> Result<Value> {
            loop {
                let mut groups = candidate_groups(
                    &provider.locations()?,
                    &request.selectors,
                    &volume_type,
                    &recipe.compute.gpu,
                )?;
                prefer_cached(&mut groups, &caches);
                if groups.is_empty() {
                    bail!("no matching data centers support {volume_type} network volumes");
                }
                // Reuse the configured cache volume where it fits.
                if let (Some(configured), Some(dc), true) = (
                    ops.settings.get("RUNPOD_VOLUME_ID"),
                    ops.settings.get("RUNPOD_DATACENTER"),
                    search.get("/entries").as_object().is_some_and(|e| e.is_empty()),
                ) && groups.iter().flatten().any(|s| s.id == dc)
                {
                    let volume = provider.volume(configured)?;
                    if volume.data_center.as_deref() == Some(dc)
                        && volume.kind.as_deref() == Some(volume_type.as_str())
                        && volume.size_gb.unwrap_or(0) >= u64::from(volume_size)
                    {
                        search.record(dc, json!({"volume": configured, "created_volume": false}))?;
                    }
                }
                for cache in &caches {
                    let tried = search.get(&format!("/entries/{}", cache.data_center));
                    if tried.is_null() && groups.iter().flatten().any(|s| s.id == cache.data_center) {
                        search.record(
                            &cache.data_center,
                            json!({"volume": cache.volume_id, "created_volume": false}),
                        )?;
                    }
                }
                let longest = groups.iter().map(Vec::len).max().unwrap_or(0);
                for round in 0..longest {
                    let sites: Vec<&Location> = groups
                        .iter()
                        .filter_map(|g| g.get(round))
                        .filter(|s| s.stock(&recipe.compute.gpu) != "NONE")
                        .collect();
                    let recovered = groups
                        .iter()
                        .flatten()
                        .find(|s| search.get(&format!("/entries/{}/pod", s.id)).is_string());
                    if let Some(site) = recovered {
                        search.keep(&ops.ledger, request.name, &site.id)?;
                        return Ok(json!({"winner": site.id}));
                    }
                    if sites.is_empty() {
                        continue;
                    }
                    let results: Vec<Result<Option<String>>> = thread::scope(|scope| {
                        let handles: Vec<_> = sites
                            .iter()
                            .map(|site| scope.spawn(|| search.try_site(request.name, &runtime, site)))
                            .collect();
                        handles
                            .into_iter()
                            .map(|h| h.join().unwrap_or_else(|_| Err(anyhow::anyhow!("a worker panicked"))))
                            .collect()
                    });
                    if let Some(dc) = search.settle(&ops.ledger, request.name, &sites, results)? {
                        return Ok(json!({"winner": dc}));
                    }
                }
                eprintln!(
                    "No allocation this round. Retrying in {} seconds.",
                    request.interval.as_secs()
                );
                search.pause(request.interval)?;
            }
        })();
        search.or_release(searched)
    })
}

/// Region and stock, for `modelpnt location list`.
pub fn stock_table(sites: &[Value]) -> String {
    let mut out = format!(
        "{:16} {:12} {:28} {}\n",
        "Region", "Data center", "Volume types", "GPU stock"
    );
    for s in sites {
        let types: Vec<&str> = s["volume_types"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        out += &format!(
            "{:16} {:12} {:28} {}\n",
            s["region"].as_str().unwrap_or_default(),
            s["data_center"].as_str().unwrap_or_default(),
            types.join(","),
            s["stock"].as_str().unwrap_or_default()
        );
    }
    out
}

/// A local stand-in for a provider's HTTP API, for tests that run a whole
/// command through the real Runpod client (`MODELPNT_RUNPOD_API`). Each
/// request is answered on its own thread, so concurrent requests stay
/// concurrent, and every request is kept in the order it arrived. Nothing
/// leaves this machine.
#[cfg(test)]
pub(crate) mod stand_in {
    use std::{
        io::{BufRead, BufReader, Read, Write},
        net::TcpListener,
        sync::{Arc, Mutex},
        thread,
    };

    use serde_json::Value;

    /// Method, path and body of each request, in arrival order.
    pub type Seen = Arc<Mutex<Vec<(String, String, Value)>>>;

    /// Serve `answer(method, path, body)` as `(status, body)` on a loopback
    /// port; the base URL and the requests seen.
    pub fn serve(answer: impl Fn(&str, &str, &Value) -> (u16, Value) + Send + Sync + 'static) -> (String, Seen) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let seen: Seen = Arc::new(Mutex::new(Vec::new()));
        let (log, answer) = (seen.clone(), Arc::new(answer));
        thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let (log, answer) = (log.clone(), answer.clone());
                thread::spawn(move || {
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut first = String::new();
                    reader.read_line(&mut first).unwrap_or(0);
                    let mut length = 0;
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).unwrap_or(0) == 0 || line.trim().is_empty() {
                            break;
                        }
                        if let Some(n) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                            length = n.trim().parse().unwrap_or(0);
                        }
                    }
                    let mut body = vec![0; length];
                    reader.read_exact(&mut body).ok();
                    let body: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                    let mut parts = first.split_whitespace();
                    let method = parts.next().unwrap_or_default().to_string();
                    let path = parts.next().unwrap_or_default().to_string();
                    log.lock().unwrap().push((method.clone(), path.clone(), body.clone()));
                    let (status, reply) = answer(&method, &path, &body);
                    let text = reply.to_string();
                    write!(
                        stream,
                        "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
                        text.len()
                    )
                    .ok();
                });
            }
        });
        (base, seen)
    }

    /// Whether a request with this method and path was seen.
    pub fn saw(seen: &Seen, method: &str, path: &str) -> bool {
        seen.lock().unwrap().iter().any(|(m, p, _)| m == method && p == path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn site(id: &str, region: &str, stock: &str) -> Location {
        Location {
            id: id.into(),
            region: region.into(),
            volume_types: vec!["STANDARD".into()],
            gpu_stock: vec![("GPU".into(), stock.into())],
            volume_price: Vec::new(),
        }
    }

    #[test]
    fn groups_follow_selector_order_and_stock() {
        let sites = [
            site("EUR-NO-1", "EUROPE", "LOW"),
            site("EUR-IS-1", "EUROPE", "HIGH"),
            site("US-KS-2", "NORTH_AMERICA", "MEDIUM"),
            site("CA-MTL-1", "NORTH_AMERICA", "HIGH"),
        ];
        let groups = candidate_groups(&sites, &["US".into(), "EUROPE".into()], "STANDARD", "GPU").unwrap();
        let ids: Vec<Vec<&str>> = groups
            .iter()
            .map(|g| g.iter().map(|s| s.id.as_str()).collect())
            .collect();
        assert_eq!(ids, [vec!["US-KS-2"], vec!["EUR-IS-1", "EUR-NO-1"]]);
        // ALL adds what is left; nothing appears twice.
        let all = candidate_groups(&sites, &["eur-no-1".into(), "ALL".into()], "STANDARD", "GPU").unwrap();
        assert_eq!(all.iter().map(Vec::len).sum::<usize>(), 4);
        assert_eq!(all[0][0].id, "EUR-NO-1");
        assert!(candidate_groups(&sites, &["MARS".into()], "STANDARD", "GPU").is_err());
        assert!(
            candidate_groups(&sites, &["US".into()], "HIGH_PERFORMANCE", "GPU")
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn cached_data_centers_are_tried_first_within_their_group() {
        let mut groups = vec![
            vec![site("US-KS-2", "NA", "HIGH")],
            vec![site("EUR-IS-1", "EU", "HIGH"), site("EUR-NO-1", "EU", "LOW")],
        ];
        let cache = crate::ledger::Cache {
            volume_id: "vol-cache".into(),
            recipe: "r".into(),
            data_center: "EUR-NO-1".into(),
            size_gb: 75,
            volume_type: "STANDARD".into(),
            price_gb_month: None,
            state: "filled".into(),
        };
        prefer_cached(&mut groups, &[cache]);
        assert_eq!(groups[0][0].id, "US-KS-2", "the person's group order stands");
        assert_eq!(groups[1][0].id, "EUR-NO-1", "warm before cold within a group");
    }

    /// A provider that remembers what it was asked to do. Pods fail for
    /// lack of capacity in the data centers listed in `full`.
    #[derive(Default)]
    struct Fake {
        full: Vec<&'static str>,
        calls: Mutex<Vec<String>>,
        instances: Mutex<Vec<provider::Instance>>,
        /// Reading one Pod fails, as a dropped connection would.
        instance_fails: bool,
        /// Every listing fails.
        listing_fails: bool,
        /// The listing leaves out new Pods this many times, as a provider
        /// slow to list them would.
        listed_late: std::sync::atomic::AtomicU32,
    }

    impl Fake {
        fn log(&self, call: String) {
            self.calls.lock().unwrap().push(call);
        }
        fn calls(&self) -> Vec<String> {
            self.calls.lock().unwrap().clone()
        }
    }

    impl Provider for Fake {
        fn name(&self) -> &'static str {
            "fake"
        }
        fn create_instance(&self, _: &Recipe, spec: &provider::InstanceSpec) -> Result<provider::Instance> {
            if self.full.contains(&spec.data_center.as_str()) {
                return Err(provider::ProviderError {
                    // A clear refusal; a 5xx may have made the Pod anyway.
                    status: 400,
                    code: "no_capacity".into(),
                    capacity: true,
                }
                .into());
            }
            self.log(format!("create pod {}", spec.data_center));
            let made = provider::Instance {
                id: format!("pod-{}", spec.data_center),
                name: spec.name.clone(),
                status: "RUNNING".into(),
                ..Default::default()
            };
            self.instances.lock().unwrap().push(made.clone());
            Ok(made)
        }
        fn instance(&self, id: &str) -> Result<provider::Instance> {
            if self.instance_fails {
                anyhow::bail!("connection reset");
            }
            Ok(provider::Instance {
                id: id.into(),
                status: "RUNNING".into(),
                ..Default::default()
            })
        }
        fn instances(&self) -> Result<Vec<provider::Instance>> {
            use std::sync::atomic::Ordering;
            if self.listing_fails {
                anyhow::bail!("HTTP 503");
            }
            if self.listed_late.load(Ordering::SeqCst) > 0 {
                self.listed_late.fetch_sub(1, Ordering::SeqCst);
                return Ok(Vec::new());
            }
            Ok(self.instances.lock().unwrap().clone())
        }
        fn act(&self, id: &str, action: provider::Action, _: Option<&str>) -> Result<Option<provider::Instance>> {
            self.log(format!("{action:?} {id}"));
            Ok(None)
        }
        fn set_image(&self, _: &str, _: &str) -> Result<provider::Instance> {
            unreachable!()
        }
        fn reconfigure(
            &self,
            _: &str,
            _: &str,
            _: &std::collections::BTreeMap<String, String>,
        ) -> Result<provider::Instance> {
            unreachable!()
        }
        fn exec(&self, _: &str, _: &[&str]) -> Result<String> {
            unreachable!()
        }
        fn volumes(&self) -> Result<Vec<provider::Volume>> {
            Ok(Vec::new())
        }
        fn volume(&self, _: &str) -> Result<provider::Volume> {
            unreachable!()
        }
        fn create_volume(&self, name: &str, dc: &str, _: u32, _: &str) -> Result<provider::Volume> {
            self.log(format!("create volume {dc}"));
            Ok(provider::Volume {
                id: format!("vol-{dc}"),
                name: name.into(),
                ..Default::default()
            })
        }
        fn delete_volume(&self, id: &str) -> Result<()> {
            self.log(format!("delete volume {id}"));
            Ok(())
        }
        fn locations(&self) -> Result<Vec<Location>> {
            unreachable!()
        }
        fn cpu_flavors(&self) -> Result<Vec<provider::CpuFlavor>> {
            unreachable!()
        }
    }

    fn search<'a>(
        provider: &'a Fake,
        ledger: crate::ledger::Ledger,
        settings: &'a crate::settings::Settings,
        recipe: &'a Recipe,
        file: &Path,
        entries: Value,
    ) -> Search<'a> {
        Search {
            agent: false,
            settings,
            provider,
            ledger: Mutex::new(ledger),
            recipe,
            file: file.to_path_buf(),
            data: Mutex::new(json!({"search_id": "t1", "runtime": "qwengine", "entries": entries})),
        }
    }

    fn state_file(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("modelpnt-fanout-{name}-{}.json", std::process::id()))
    }

    #[test]
    fn the_preferred_winner_is_kept_and_the_rest_released() {
        let fake = Fake {
            full: vec!["CA-MTL-1"],
            ..Default::default()
        };
        let settings = crate::settings::Settings::from_pairs(&[("QW_API_KEY", &"x".repeat(32))]);
        let recipe = crate::recipe::load("qwen4-35b-a3b").unwrap();
        let file = state_file("winner");
        let ledger = crate::ledger::Ledger::in_memory().unwrap();
        // The configured cache volume in EUR-NO-1 is not ours to delete.
        let s = search(
            &fake,
            crate::ledger::Ledger::in_memory().unwrap(),
            &settings,
            &recipe,
            &file,
            json!({"EUR-NO-1": {"volume": "vol-cache", "created_volume": false}}),
        );
        let site = |id: &str| Location {
            id: id.into(),
            region: "R".into(),
            volume_types: vec!["STANDARD".into()],
            gpu_stock: Vec::new(),
            volume_price: Vec::new(),
        };
        assert!(s.try_site("qwen4", "qwengine", &site("EUR-NO-1")).unwrap().is_some());
        assert!(s.try_site("qwen4", "qwengine", &site("US-KS-2")).unwrap().is_some());
        // No capacity: nothing is left pending, and no Pod was made there.
        assert!(s.try_site("qwen4", "qwengine", &site("CA-MTL-1")).unwrap().is_none());
        assert!(s.get("/entries/CA-MTL-1/pending").is_null());

        s.select_winner(&ledger, "qwen4", "EUR-NO-1").unwrap();
        s.cleanup().unwrap();
        let calls = fake.calls();
        assert!(calls.contains(&"Terminate pod-US-KS-2".to_string()), "{calls:?}");
        assert!(calls.contains(&"delete volume vol-US-KS-2".to_string()), "{calls:?}");
        assert!(
            calls.contains(&"delete volume vol-CA-MTL-1".to_string()),
            "temporary volumes go too: {calls:?}"
        );
        assert!(
            !calls
                .iter()
                .any(|c| c.contains("pod-EUR-NO-1") && !c.starts_with("create")),
            "the winner stays"
        );
        assert!(
            !calls.contains(&"delete volume vol-cache".to_string()),
            "the cache volume stays"
        );
        let kept = ledger.deployment("qwen4").unwrap().unwrap();
        assert_eq!(
            (kept.resource_id.as_str(), kept.volume_id.as_deref()),
            ("pod-EUR-NO-1", Some("vol-cache"))
        );
        assert!(!file.exists(), "a finished search leaves no state");
        let books = s.ledger.lock().unwrap();
        assert!(
            books.working_pods().unwrap().is_empty(),
            "the winner is a deployment now"
        );
        assert!(
            books.owned_volumes().unwrap().is_empty(),
            "deleted volumes are forgotten"
        );
    }

    #[test]
    fn an_interrupted_search_settles_what_it_left_pending() {
        let fake = Fake::default();
        let settings = crate::settings::Settings::from_pairs(&[("QW_API_KEY", &"x".repeat(32))]);
        let recipe = crate::recipe::load("qwen4-35b-a3b").unwrap();
        let file = state_file("resume");
        // The Pod request's answer was lost, but the Pod was made: it is
        // found by its name and recorded.
        let s = search(
            &fake,
            crate::ledger::Ledger::in_memory().unwrap(),
            &settings,
            &recipe,
            &file,
            json!({"US-KS-2": {"volume": "vol-US-KS-2", "pending": "pod"}}),
        );
        fake.instances.lock().unwrap().push(provider::Instance {
            id: "pod-found".into(),
            name: s.resource_name("US-KS-2"),
            ..Default::default()
        });
        s.reconcile().unwrap();
        assert_eq!(s.get("/entries/US-KS-2/pod"), "pod-found");
        assert!(s.get("/entries/US-KS-2/pending").is_null());
        // A pending volume that cannot be found is not guessed at.
        let lost = search(
            &fake,
            crate::ledger::Ledger::in_memory().unwrap(),
            &settings,
            &recipe,
            &file,
            json!({"EUR-IS-1": {"pending": "volume"}}),
        );
        lost.reconcile().unwrap();
        assert!(
            lost.get("/entries/EUR-IS-1/pending").is_null(),
            "a request that made nothing no longer stops the search or its cleanup"
        );
        // Cleaning up with no winner releases everything the search made.
        s.cleanup().unwrap();
        let calls = fake.calls();
        assert!(
            calls.contains(&"Terminate pod-found".to_string())
                && calls.contains(&"delete volume vol-US-KS-2".to_string())
        );
        let _ = fs::remove_file(&file);
    }

    #[test]
    fn a_failure_at_one_site_releases_a_pod_made_at_another() {
        let fake = Fake::default();
        let settings = crate::settings::Settings::from_pairs(&[("QW_API_KEY", &"x".repeat(32))]);
        let recipe = crate::recipe::load("qwen4-35b-a3b").unwrap();
        let file = state_file("broken");
        let s = search(
            &fake,
            crate::ledger::Ledger::in_memory().unwrap(),
            &settings,
            &recipe,
            &file,
            json!({}),
        );
        let site = |id: &str| Location {
            id: id.into(),
            region: "R".into(),
            volume_types: vec!["STANDARD".into()],
            gpu_stock: Vec::new(),
            volume_price: vec![("STANDARD".into(), 0.07)],
        };
        // US-KS-2 made a Pod; EUR-IS-1 failed with something other than
        // capacity, and is ranked first, so it would have been preferred.
        assert!(s.try_site("qwen4", "qwengine", &site("US-KS-2")).unwrap().is_some());
        {
            let books = s.ledger.lock().unwrap();
            assert_eq!(
                books.working_pods().unwrap()[0].pod_id,
                "pod-US-KS-2",
                "recorded at creation"
            );
            assert_eq!(books.owned_volumes().unwrap()[0].price_gb_month, Some(0.07));
        }
        let (broken, made) = (site("EUR-IS-1"), site("US-KS-2"));
        let error = s
            .settle(
                &crate::ledger::Ledger::in_memory().unwrap(),
                "qwen4",
                &[&broken, &made],
                vec![Err(anyhow::anyhow!("HTTP 400")), Ok(Some("pod-US-KS-2".into()))],
            )
            .unwrap();
        assert_eq!(
            error.as_deref(),
            Some("US-KS-2"),
            "a Pod that exists is kept, not stranded"
        );

        // With only errors, what the search made is released before it stops.
        let file = state_file("broken2");
        let fake = Fake::default();
        let s = search(
            &fake,
            crate::ledger::Ledger::in_memory().unwrap(),
            &settings,
            &recipe,
            &file,
            json!({}),
        );
        s.try_site("qwen4", "qwengine", &site("US-KS-2")).unwrap();
        let only = site("EUR-IS-1");
        let error = s
            .settle(
                &crate::ledger::Ledger::in_memory().unwrap(),
                "qwen4",
                &[&only],
                vec![Err(anyhow::anyhow!("HTTP 400"))],
            )
            .unwrap_err();
        assert!(format!("{error:#}").contains("HTTP 400"));
        assert!(
            fake.calls().contains(&"Terminate pod-US-KS-2".to_string()),
            "{:?}",
            fake.calls()
        );
        assert!(fake.calls().contains(&"delete volume vol-US-KS-2".to_string()));
        let books = s.ledger.lock().unwrap();
        assert!(books.working_pods().unwrap().is_empty() && books.owned_volumes().unwrap().is_empty());
        let _ = fs::remove_file(&file);
    }

    #[test]
    fn an_interrupt_between_rounds_releases_what_the_search_made() {
        let fake = Fake::default();
        let settings = crate::settings::Settings::from_pairs(&[("QW_API_KEY", &"x".repeat(32))]);
        let recipe = crate::recipe::load("qwen4-35b-a3b").unwrap();
        let file = state_file("interrupt");
        let s = search(
            &fake,
            crate::ledger::Ledger::in_memory().unwrap(),
            &settings,
            &recipe,
            &file,
            json!({}),
        );
        let site = Location {
            id: "US-KS-2".into(),
            region: "R".into(),
            volume_types: vec!["STANDARD".into()],
            gpu_stock: Vec::new(),
            volume_price: Vec::new(),
        };
        s.try_site("qwen4", "qwengine", &site).unwrap();
        crate::interrupt::raise_for_test();
        let error = s.pause(Duration::from_secs(60)).unwrap_err();
        assert!(format!("{error:#}").contains("interrupted"), "{error:#}");
        let calls = fake.calls();
        assert!(calls.contains(&"Terminate pod-US-KS-2".to_string()), "{calls:?}");
        assert!(calls.contains(&"delete volume vol-US-KS-2".to_string()), "{calls:?}");
        let books = s.ledger.lock().unwrap();
        assert!(books.working_pods().unwrap().is_empty() && books.owned_volumes().unwrap().is_empty());
        let _ = fs::remove_file(&file);
    }

    fn eu(id: &str) -> Location {
        Location {
            id: id.into(),
            region: "EUROPE".into(),
            volume_types: vec!["STANDARD".into()],
            gpu_stock: Vec::new(),
            volume_price: Vec::new(),
        }
    }

    fn settings() -> crate::settings::Settings {
        crate::settings::Settings::from_pairs(&[("QW_API_KEY", &"x".repeat(32))])
    }

    #[test]
    fn a_winner_that_cannot_be_read_is_released_with_the_rest() {
        let fake = Fake {
            instance_fails: true,
            ..Default::default()
        };
        let (settings, recipe, file) = (
            settings(),
            crate::recipe::load("qwen4-35b-a3b").unwrap(),
            state_file("unread"),
        );
        let s = search(
            &fake,
            crate::ledger::Ledger::in_memory().unwrap(),
            &settings,
            &recipe,
            &file,
            json!({}),
        );
        s.try_site("qwen4", "qwengine", &eu("EU-RO-1")).unwrap();
        let deployments = crate::ledger::Ledger::in_memory().unwrap();
        let site = eu("EU-RO-1");
        let error = s
            .settle(&deployments, "qwen4", &[&site], vec![Ok(Some("pod-EU-RO-1".into()))])
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("could not be kept, so it is released too"),
            "{error:#}"
        );
        assert!(
            fake.calls().contains(&"Terminate pod-EU-RO-1".to_string()),
            "{:?}",
            fake.calls()
        );
        assert!(deployments.deployment("qwen4").unwrap().is_none());
        assert!(s.ledger.lock().unwrap().working_pods().unwrap().is_empty());
        let _ = fs::remove_file(&file);
    }

    #[test]
    fn a_pod_listed_late_is_still_found() {
        let fake = Fake {
            listed_late: 1.into(),
            ..Default::default()
        };
        let (settings, recipe, file) = (
            settings(),
            crate::recipe::load("qwen4-35b-a3b").unwrap(),
            state_file("late"),
        );
        let s = search(
            &fake,
            crate::ledger::Ledger::in_memory().unwrap(),
            &settings,
            &recipe,
            &file,
            json!({"EU-RO-1": {"volume": "vol-EU-RO-1", "pending": "pod"}}),
        );
        // The Pod exists, but the first listing does not show it yet.
        fake.instances.lock().unwrap().push(provider::Instance {
            id: "pod-late".into(),
            name: s.resource_name("EU-RO-1"),
            status: "RUNNING".into(),
            ..Default::default()
        });
        s.reconcile().unwrap();
        assert_eq!(s.get("/entries/EU-RO-1/pod"), "pod-late", "not cleared as never made");
        assert_eq!(s.ledger.lock().unwrap().working_pods().unwrap()[0].pod_id, "pod-late");
        let _ = fs::remove_file(&file);
    }

    #[test]
    fn a_lock_left_by_a_dead_search_is_taken_over() {
        let path = std::env::temp_dir().join(format!("modelpnt-lock-{}.lock", std::process::id()));
        let _ = fs::remove_file(&path);
        // A lock held by a live process (this one) refuses.
        let held = Lock::take(&path).unwrap();
        assert!(Lock::take(&path).is_err());
        drop(held);
        assert!(!path.exists());
        // A lock naming a process that is gone is taken over.
        fs::write(&path, "4294967000").unwrap();
        let taken = Lock::take(&path).unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), std::process::id().to_string());
        drop(taken);
        // A lock naming nobody refuses: it may be an older modelpnt's.
        fs::write(&path, "").unwrap();
        assert!(Lock::take(&path).is_err());
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn a_later_failure_releases_what_earlier_rounds_made() {
        let fake = Fake::default();
        let (settings, recipe, file) = (
            settings(),
            crate::recipe::load("qwen4-35b-a3b").unwrap(),
            state_file("later"),
        );
        let s = search(
            &fake,
            crate::ledger::Ledger::in_memory().unwrap(),
            &settings,
            &recipe,
            &file,
            json!({}),
        );
        s.try_site("qwen4", "qwengine", &eu("EU-RO-1")).unwrap();
        let error = s
            .or_release::<()>(Err(anyhow::anyhow!("locations: HTTP 503")))
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("everything the search made was released"),
            "{error:#}"
        );
        assert!(fake.calls().contains(&"Terminate pod-EU-RO-1".to_string()));
        assert!(fake.calls().contains(&"delete volume vol-EU-RO-1".to_string()));
        let _ = fs::remove_file(&file);
    }

    #[test]
    fn an_interrupt_during_a_round_keeps_no_winner() {
        let fake = Fake::default();
        let (settings, recipe, file) = (
            settings(),
            crate::recipe::load("qwen4-35b-a3b").unwrap(),
            state_file("midround"),
        );
        let s = search(
            &fake,
            crate::ledger::Ledger::in_memory().unwrap(),
            &settings,
            &recipe,
            &file,
            json!({}),
        );
        s.try_site("qwen4", "qwengine", &eu("EU-RO-1")).unwrap();
        crate::interrupt::raise_for_test();
        // No new Pod once interrupted.
        assert!(s.try_site("qwen4", "qwengine", &eu("EU-SE-1")).is_err());
        assert!(
            fake.calls().iter().all(|c| !c.ends_with("EU-SE-1")),
            "{:?}",
            fake.calls()
        );
        let deployments = crate::ledger::Ledger::in_memory().unwrap();
        let site = eu("EU-RO-1");
        let error = s
            .settle(&deployments, "qwen4", &[&site], vec![Ok(Some("pod-EU-RO-1".into()))])
            .unwrap_err();
        assert!(format!("{error:#}").contains("interrupted"), "{error:#}");
        assert!(deployments.deployment("qwen4").unwrap().is_none(), "nothing kept");
        assert!(fake.calls().contains(&"Terminate pod-EU-RO-1".to_string()));
        let _ = fs::remove_file(&file);
    }

    #[test]
    fn a_failed_listing_still_releases_what_is_known() {
        let fake = Fake {
            listing_fails: true,
            ..Default::default()
        };
        let (settings, recipe, file) = (
            settings(),
            crate::recipe::load("qwen4-35b-a3b").unwrap(),
            state_file("nolist"),
        );
        let s = search(
            &fake,
            crate::ledger::Ledger::in_memory().unwrap(),
            &settings,
            &recipe,
            &file,
            json!({
                "EU-RO-1": {"pod": "pod-known", "volume": "vol-EU-RO-1"},
                "EU-SE-1": {"volume": "vol-EU-SE-1", "pending": "pod"},
            }),
        );
        let error = format!("{:#}", s.cleanup().unwrap_err());
        let calls = fake.calls();
        assert!(calls.contains(&"Terminate pod-known".to_string()), "{calls:?}");
        assert!(calls.contains(&"delete volume vol-EU-RO-1".to_string()), "{calls:?}");
        // The unsettled site is named, and its volume kept for its Pod.
        assert!(
            error.contains("EU-SE-1: a pod named modelpnt-t1-eu-se-1 may exist"),
            "{error}"
        );
        assert!(!calls.contains(&"delete volume vol-EU-SE-1".to_string()), "{calls:?}");
        assert!(file.exists(), "kept, so --cleanup can settle it later");
        let _ = fs::remove_file(&file);
    }

    /// Operations whose Runpod client talks to `api`, over a ledger file
    /// in a folder of its own, where the search keeps its state.
    fn ops_on(api: &str, label: &str) -> Ops {
        let dir = std::env::temp_dir().join(format!("modelpnt-fanout-{label}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("ledger.sqlite3");
        Ops {
            settings: crate::settings::Settings::from_pairs(&[
                ("QW_API_KEY", &"x".repeat(32)),
                ("RUNPOD_API_KEY", "rpa_test"),
                ("MODELPNT_RUNPOD_API", api),
            ]),
            ledger: crate::ledger::Ledger::open(&db_path).unwrap(),
            actor: "cli".into(),
            recipe: None,
            db_path,
        }
    }

    /// Two data centers in two regions, each with the recipe's GPU in stock.
    fn catalog() -> Value {
        let gpu = crate::recipe::load("qwen4-35b-a3b").unwrap().compute.gpu;
        let dc = |id: &str, region: &str| {
            json!({"id": id, "region": region, "networkVolumeTypes": ["STANDARD"],
                   "gpuAvailability": [{"id": gpu, "availability": "HIGH"}],
                   "networkVolumePrice": {"standardPerGbMonth": 0.07}})
        };
        json!({"dataCenters": [dc("EU-RO-1", "EUROPE"), dc("US-KS-2", "NORTH_AMERICA")]})
    }

    fn runpod_pod(id: &str, name: &str, dc: &str) -> Value {
        json!({"id": id, "name": name, "status": "RUNNING", "dataCenterId": dc, "cost": 0.89})
    }

    fn request(selectors: &[&str]) -> Request<'static> {
        Request {
            name: "qwen4",
            recipe: "qwen4-35b-a3b",
            runtime: None,
            selectors: selectors.iter().map(|s| s.to_string()).collect(),
            interval: Duration::from_secs(30),
            cleanup: false,
        }
    }

    /// A search records each volume it makes, and a volume whose create
    /// answer was lost is found by its name, recorded and used rather than
    /// made again or left billing unseen. (OPS-002, OPS-003, review 4)
    #[test]
    fn a_search_records_its_volume_and_recovers_one_whose_answer_was_lost() {
        let made: std::sync::Arc<Mutex<Option<Value>>> = std::sync::Arc::new(Mutex::new(None));
        let volume = made.clone();
        let (api, seen) = stand_in::serve(move |method, path, body| match (method, path) {
            ("GET", "/catalog/datacenters?include=GPU_AVAILABILITY") => (200, catalog()),
            ("POST", "/network-volumes") => {
                // Made, but the answer is lost on the way back.
                *volume.lock().unwrap() = Some(json!({"id": "vol-lost", "name": body["name"],
                    "dataCenterId": body["dataCenter"], "size": 75, "type": "STANDARD"}));
                (502, json!({"code": "bad_gateway"}))
            }
            ("GET", "/network-volumes") => (200, json!(volume.lock().unwrap().iter().cloned().collect::<Vec<_>>())),
            ("POST", "/pods") => {
                let dc = body["dataCenterIds"][0].as_str().unwrap().to_string();
                (
                    200,
                    runpod_pod(&format!("pod-{dc}"), body["name"].as_str().unwrap(), &dc),
                )
            }
            ("GET", p) if p.starts_with("/pods/pod-") => {
                let dc = p.trim_start_matches("/pods/pod-");
                (200, runpod_pod(&format!("pod-{dc}"), "w", dc))
            }
            ("GET", "/pods") => (200, json!([])),
            ("POST", p) if p.ends_with("/action") => (200, json!({})),
            ("DELETE", _) => (200, json!({})),
            _ => (404, json!({"code": "not_found"})),
        });
        let ops = ops_on(&api, "lost-volume");
        super::search(&ops, request(&["EUROPE"])).unwrap();
        let creates = seen
            .lock()
            .unwrap()
            .iter()
            .filter(|(m, p, _)| m == "POST" && p == "/network-volumes")
            .count();
        assert_eq!(creates, 1, "the lost volume was found, not made again");
        let kept = ops.ledger.deployment("qwen4").unwrap().unwrap();
        assert_eq!(
            kept.volume_id.as_deref(),
            Some("vol-lost"),
            "the found volume is the one used"
        );
        assert!(
            ops.ledger
                .owned_volumes()
                .unwrap()
                .iter()
                .any(|v| v.volume_id == "vol-lost"),
            "the found volume is recorded"
        );
        let _ = fs::remove_dir_all(ops.db_path.parent().unwrap());
    }

    /// A search creates as every create does: it lists the account first
    /// and makes nothing under a name already in use. (OPS-003, review 3)
    #[test]
    fn a_search_lists_the_account_before_it_creates_and_reuses_no_name() {
        let (api, seen) = stand_in::serve(|method, path, body| match (method, path) {
            ("GET", "/catalog/datacenters?include=GPU_AVAILABILITY") => (200, catalog()),
            ("POST", "/network-volumes") => {
                let dc = body["dataCenter"].as_str().unwrap();
                (
                    200,
                    json!({"id": format!("vol-{dc}"), "name": body["name"], "dataCenterId": dc,
                             "size": 75, "type": "STANDARD"}),
                )
            }
            ("POST", "/pods") => {
                let dc = body["dataCenterIds"][0].as_str().unwrap().to_string();
                (
                    200,
                    runpod_pod(&format!("pod-{dc}"), body["name"].as_str().unwrap(), &dc),
                )
            }
            ("GET", p) if p.starts_with("/pods/pod-") => {
                let dc = p.trim_start_matches("/pods/pod-");
                (200, runpod_pod(&format!("pod-{dc}"), "w", dc))
            }
            ("POST", p) if p.ends_with("/action") => (200, json!({})),
            ("DELETE", _) => (200, json!({})),
            ("GET", "/pods" | "/network-volumes") => (200, json!([])),
            _ => (404, json!({"code": "not_found"})),
        });
        let ops = ops_on(&api, "lists-first");
        super::search(&ops, request(&["EUROPE"])).unwrap();
        let requests: Vec<String> = seen
            .lock()
            .unwrap()
            .iter()
            .map(|(m, p, _)| format!("{m} {p}"))
            .collect();
        let first = |wanted: &str| requests.iter().position(|r| r == wanted);
        let (list_volumes, make_volume) = (first("GET /network-volumes"), first("POST /network-volumes"));
        let (list_pods, make_pod) = (first("GET /pods"), first("POST /pods"));
        assert!(make_volume.is_some() && make_pod.is_some(), "{requests:?}");
        assert!(
            list_volumes < make_volume && list_volumes.is_some(),
            "volumes listed first: {requests:?}"
        );
        assert!(
            list_pods < make_pod && list_pods.is_some(),
            "Pods listed first: {requests:?}"
        );
        let _ = fs::remove_dir_all(ops.db_path.parent().unwrap());
    }

    #[test]
    fn a_round_tries_its_sites_at_once_and_keeps_the_preferred_of_several_successes() {
        use std::sync::{Arc, Condvar};
        // Each Pod request waits until the other has arrived. Tried one
        // after another, the first would wait alone and be refused.
        let arrived = Arc::new((Mutex::new(0u32), Condvar::new()));
        let (api, seen) = stand_in::serve(move |method, path, body| match (method, path) {
            ("GET", "/catalog/datacenters?include=GPU_AVAILABILITY") => (200, catalog()),
            ("POST", "/network-volumes") => {
                let dc = body["dataCenter"].as_str().unwrap();
                (
                    200,
                    json!({"id": format!("vol-{dc}"), "name": body["name"], "dataCenterId": dc,
                             "size": 75, "type": "STANDARD"}),
                )
            }
            ("POST", "/pods") => {
                let dc = body["dataCenterIds"][0].as_str().unwrap().to_string();
                let (count, both) = &*arrived;
                let mut n = count.lock().unwrap();
                *n += 1;
                both.notify_all();
                let (n, _) = both.wait_timeout_while(n, Duration::from_secs(10), |n| *n < 2).unwrap();
                if *n < 2 {
                    return (400, json!({"code": "requests_came_one_at_a_time"}));
                }
                drop(n);
                // The preferred site answers last: order of preference, not
                // of answers, picks the winner.
                if dc == "EU-RO-1" {
                    thread::sleep(Duration::from_millis(300));
                }
                (
                    200,
                    runpod_pod(&format!("pod-{dc}"), body["name"].as_str().unwrap(), &dc),
                )
            }
            ("GET", "/pods/pod-EU-RO-1") => (200, runpod_pod("pod-EU-RO-1", "w", "EU-RO-1")),
            ("POST", p) if p.ends_with("/action") => (200, json!({})),
            ("DELETE", _) => (200, json!({})),
            ("GET", "/pods" | "/network-volumes") => (200, json!([])),
            _ => (404, json!({"code": "not_found"})),
        });
        let ops = ops_on(&api, "concurrent");
        let found = super::search(&ops, request(&["EUROPE", "US"])).unwrap();
        assert_eq!(found["winner"], "EU-RO-1", "the first group is preferred");

        let pods: Vec<String> = seen
            .lock()
            .unwrap()
            .iter()
            .filter(|(m, p, _)| m == "POST" && p == "/pods")
            .map(|(_, _, b)| b["dataCenterIds"][0].as_str().unwrap().to_string())
            .collect();
        assert_eq!(pods.len(), 2, "one Pod request per site, both in one round: {pods:?}");
        // The other success is released with its temporary volume.
        assert!(stand_in::saw(&seen, "POST", "/pods/pod-US-KS-2/action"));
        assert!(stand_in::saw(&seen, "DELETE", "/network-volumes/vol-US-KS-2"));
        assert!(
            !stand_in::saw(&seen, "POST", "/pods/pod-EU-RO-1/action"),
            "the winner stays"
        );
        assert!(!stand_in::saw(&seen, "DELETE", "/network-volumes/vol-EU-RO-1"));
        let kept = ops.ledger.deployment("qwen4").unwrap().unwrap();
        assert_eq!(
            (kept.resource_id.as_str(), kept.volume_id.as_deref()),
            ("pod-EU-RO-1", Some("vol-EU-RO-1"))
        );
        assert!(
            ops.ledger.working_pods().unwrap().is_empty(),
            "nothing left billing unseen"
        );
        assert!(
            !ops.db_path.with_file_name("fanout-qwen4.json").exists(),
            "no state left"
        );
        let _ = fs::remove_dir_all(ops.db_path.parent().unwrap());
    }

    #[test]
    fn an_interrupted_search_resumes_with_the_same_arguments() {
        let (api, seen) = stand_in::serve(|method, path, _| match (method, path) {
            ("GET", "/catalog/datacenters?include=GPU_AVAILABILITY") => (200, catalog()),
            // The Pod whose create answer was lost when the search stopped.
            ("GET", "/pods") => (200, json!([runpod_pod("pod-found", "modelpnt-t1-us-ks-2", "US-KS-2")])),
            ("GET", "/pods/pod-found") => (200, runpod_pod("pod-found", "modelpnt-t1-us-ks-2", "US-KS-2")),
            ("GET", "/network-volumes") => (200, json!([])),
            ("DELETE", _) => (200, json!({})),
            ("POST", p) if p.ends_with("/action") => (200, json!({})),
            _ => (404, json!({"code": "not_found"})),
        });
        let ops = ops_on(&api, "resume");
        // What the interrupted search saved: a temporary volume in EU-RO-1,
        // and a Pod request in US-KS-2 whose answer never came.
        let state = ops.db_path.with_file_name("fanout-qwen4.json");
        let saved = json!({
            "search_id": "t1", "selectors": ["EUROPE", "US"], "runtime": "qwengine", "recipe": "qwen4-35b-a3b",
            "volume_type": "STANDARD", "volume_size": 75,
            "entries": {"EU-RO-1": {"volume": "vol-EU-RO-1"},
                        "US-KS-2": {"volume": "vol-US-KS-2", "pending": "pod"}},
        });
        fs::write(&state, saved.to_string()).unwrap();

        // Other arguments are refused, and the saved search is kept.
        let error = format!("{:#}", super::search(&ops, request(&["US"])).unwrap_err());
        assert!(error.contains("resume with the original locations"), "{error}");
        assert!(state.exists());
        assert!(!stand_in::saw(&seen, "DELETE", "/network-volumes/vol-EU-RO-1"));

        // The same arguments resume it: the lost Pod is found by its name
        // and kept, nothing new is made, and the rest is released.
        let found = super::search(&ops, request(&["EUROPE", "US"])).unwrap();
        assert_eq!(found["winner"], "US-KS-2");
        let kept = ops.ledger.deployment("qwen4").unwrap().unwrap();
        assert_eq!(
            (kept.resource_id.as_str(), kept.volume_id.as_deref()),
            ("pod-found", Some("vol-US-KS-2"))
        );
        assert!(!stand_in::saw(&seen, "POST", "/pods"), "no new Pod");
        assert!(!stand_in::saw(&seen, "POST", "/network-volumes"), "no new volume");
        assert!(stand_in::saw(&seen, "DELETE", "/network-volumes/vol-EU-RO-1"));
        assert!(!stand_in::saw(&seen, "DELETE", "/network-volumes/vol-US-KS-2"));
        assert!(!state.exists(), "a finished search leaves no state");
        let _ = fs::remove_dir_all(ops.db_path.parent().unwrap());
    }
}

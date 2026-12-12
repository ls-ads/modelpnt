//! Providers of GPU compute, behind one interface. (PROV-001)
//!
//! Runpod is the first. The interface speaks of instances, volumes and
//! locations so a hyperscaler VM with a managed disk fits it as well as a
//! Runpod Pod with a network volume does.

pub mod google;
pub mod runpod;

use std::fmt;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

use crate::{recipe::Recipe, settings::Settings};

/// A running or stopped machine with the model on it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Instance {
    pub id: String,
    pub name: String,
    pub status: String,
    pub data_center: Option<String>,
    pub image: Option<String>,
    pub cost_per_hr: Option<f64>,
    pub ssh: Option<SshAddress>,
    /// Volume ID and mount path.
    pub mounts: Vec<(String, String)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SshAddress {
    pub host: String,
    pub port: u16,
    pub user: String,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Volume {
    pub id: String,
    pub name: String,
    pub data_center: Option<String>,
    pub size_gb: Option<u64>,
    pub kind: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Location {
    pub id: String,
    pub region: String,
    pub volume_types: Vec<String>,
    /// The provider's stock signal for a GPU type: HIGH, MEDIUM, LOW,
    /// NONE, or UNKNOWN where it gives none.
    pub gpu_stock: Vec<(String, String)>,
    /// Network volume storage in USD per GB per month, by volume type,
    /// where the provider gives it. It bills every month until deleted.
    pub volume_price: Vec<(String, f64)>,
}

/// A CPU-only machine type, for work that needs no GPU such as filling
/// a model cache. (COLD-003)
#[derive(Clone, Debug, PartialEq)]
pub struct CpuFlavor {
    pub id: String,
    pub min_vcpus: u32,
    pub max_vcpus: u32,
    /// USD per vCPU per hour on Secure Cloud, as the catalog gives it.
    pub price_per_vcpu: Option<f64>,
    /// Data centers where the flavor is available now.
    pub data_centers: Vec<String>,
}

/// What a new instance should be.
#[derive(Clone, Debug)]
pub struct InstanceSpec {
    pub name: String,
    pub image: String,
    pub data_center: String,
    pub volume_id: String,
    pub env: std::collections::BTreeMap<String, String>,
    pub stop_at: Option<String>,
    pub registry: Option<String>,
    /// A CPU flavor and vCPU count instead of the recipe's GPU.
    pub cpu: Option<(String, u32)>,
    /// The container's command in exec form, replacing the image's own.
    pub command: Option<Vec<String>>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Action {
    Start,
    Stop,
    Restart,
    Terminate,
}

impl Action {
    pub fn word(self) -> &'static str {
        match self {
            Action::Start => "start",
            Action::Stop => "stop",
            Action::Restart => "restart",
            Action::Terminate => "terminate",
        }
    }
}

/// A provider refused a request. Only the status and a short code are
/// kept: error bodies can echo the request, environment included. (SAFE-001)
#[derive(Debug)]
pub struct ProviderError {
    pub status: u16,
    pub code: String,
    /// The refusal was for lack of capacity, so another location may work.
    pub capacity: bool,
}

impl fmt::Display for ProviderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "provider HTTP {} ({})", self.status, self.code)
    }
}

impl std::error::Error for ProviderError {}

/// The status of a provider error, if that is what `error` is.
pub fn status_of(error: &anyhow::Error) -> Option<u16> {
    error.downcast_ref::<ProviderError>().map(|e| e.status)
}

pub fn is_capacity(error: &anyhow::Error) -> bool {
    error
        .downcast_ref::<ProviderError>()
        .is_some_and(|e| e.capacity || e.status == 429)
}

pub trait Provider: Sync {
    fn name(&self) -> &'static str;
    /// The name a resource requested as `name` is listed under: a
    /// provider may clean names up, and a lost resource is found by it.
    fn listed_name(&self, name: &str) -> String {
        name.to_string()
    }
    fn create_instance(&self, recipe: &Recipe, spec: &InstanceSpec) -> Result<Instance>;
    fn instance(&self, id: &str) -> Result<Instance>;
    fn instances(&self) -> Result<Vec<Instance>>;
    fn act(&self, id: &str, action: Action, stop_at: Option<&str>) -> Result<Option<Instance>>;
    fn set_image(&self, id: &str, image: &str) -> Result<Instance>;
    /// Replace the image and the environment together, keeping the
    /// instance and its volume: how an experiment moves between variants.
    fn reconfigure(&self, id: &str, image: &str, env: &std::collections::BTreeMap<String, String>) -> Result<Instance>;
    /// Run a command in the container and return its standard output.
    fn exec(&self, id: &str, command: &[&str]) -> Result<String>;
    /// The instance's SSH host key as `TYPE BASE64`, read through the
    /// provider rather than over the connection it is to verify. (TUN-001)
    fn host_key(&self, id: &str) -> Result<String> {
        self.exec(id, &["cat", "/etc/ssh/ssh_host_ed25519_key.pub"])
    }
    fn volumes(&self) -> Result<Vec<Volume>>;
    fn volume(&self, id: &str) -> Result<Volume>;
    fn create_volume(&self, name: &str, data_center: &str, size_gb: u32, kind: &str) -> Result<Volume>;
    fn delete_volume(&self, id: &str) -> Result<()>;
    fn locations(&self) -> Result<Vec<Location>>;
    /// CPU flavors, with where each is available. (COLD-003)
    fn cpu_flavors(&self) -> Result<Vec<CpuFlavor>>;
}

/// The providers modelpnt can deploy to.
pub const NAMES: &[&str] = &["runpod", "google"];

/// The settings naming a provider's default data center and volume.
pub fn defaults(provider: &str) -> (&'static str, &'static str) {
    match provider {
        "google" => ("GOOGLE_ZONE", "GOOGLE_DISK"),
        _ => ("RUNPOD_DATACENTER", "RUNPOD_VOLUME_ID"),
    }
}

/// The provider a deployment lives on.
pub fn by_name(name: &str, settings: &Settings) -> Result<Box<dyn Provider>> {
    match name {
        "runpod" => Ok(Box::new(runpod::Runpod::new(settings)?)),
        "google" => Ok(Box::new(google::Google::new(settings)?)),
        other => anyhow::bail!(
            "modelpnt does not support the provider `{other}`: it supports {}",
            NAMES.join(" and ")
        ),
    }
}

impl Instance {
    pub fn summary(&self) -> Value {
        json!({
            "resource_id": self.id, "name": self.name, "status": self.status, "data_center": self.data_center,
            "image": self.image, "cost_per_hr": self.cost_per_hr,
            "ssh": self.ssh.as_ref().map(|s| format!("{}@{}:{}", s.user, s.host, s.port)),
        })
    }
}

impl Volume {
    pub fn summary(&self) -> Value {
        json!({"volume_id": self.id, "name": self.name, "data_center": self.data_center,
               "size_gb": self.size_gb, "type": self.kind})
    }
}

impl Location {
    /// USD per GB per month for this volume type, if the provider says.
    pub fn volume_price(&self, kind: &str) -> Option<f64> {
        self.volume_price
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(kind))
            .map(|(_, p)| *p)
    }

    pub fn stock(&self, gpu: &str) -> &str {
        self.gpu_stock
            .iter()
            .find(|(id, _)| id == gpu)
            .map_or("UNKNOWN", |(_, s)| s.as_str())
    }
}

/// A name no earlier request used, so a Pod found by it after a lost
/// answer can only be the one this request made. (OPS-003)
pub fn unique_name(base: &str) -> String {
    use std::sync::atomic::{AtomicU32, Ordering};
    static COUNT: AtomicU32 = AtomicU32::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let mixed = nanos as u64 ^ (u64::from(std::process::id()) << 20) ^ u64::from(COUNT.fetch_add(1, Ordering::Relaxed));
    format!("{base}-{:06x}", mixed & 0xff_ffff)
}

/// Whether an error is a clear answer that nothing was made: a refusal
/// below 500 other than a timeout. A 5xx, a timeout or a lost connection
/// may have made the resource anyway.
pub fn made_nothing(error: &anyhow::Error) -> bool {
    // A refusal for capacity made nothing, whatever its status: Google
    // reports a finished, failed stockout as 503.
    status_of(error).is_some_and(|s| s < 500 && s != 408) || is_capacity(error)
}

/// Terminate a Pod, trying a few times: one failed request should not
/// leave it billing. A Pod already gone counts as terminated. The last
/// error names the Pod. (OPS-003)
pub fn terminate(provider: &dyn Provider, id: &str) -> Result<()> {
    let mut last = None;
    for attempt in 0..3 {
        if attempt > 0 {
            std::thread::sleep(retry_pause());
        }
        match provider.act(id, Action::Terminate, None) {
            Ok(_) => return Ok(()),
            // Already gone: terminating it is done.
            Err(error) if status_of(&error) == Some(404) => return Ok(()),
            Err(error) => last = Some(error),
        }
    }
    Err(last
        .expect("three attempts")
        .context(format!("terminating Pod {id} failed three times")))
}

/// Stop a Pod, trying a few times like `terminate`; the last error names
/// it. (OPS-004)
pub fn stop(provider: &dyn Provider, id: &str) -> Result<()> {
    let mut last = None;
    for attempt in 0..3 {
        if attempt > 0 {
            std::thread::sleep(retry_pause());
        }
        match provider.act(id, Action::Stop, None) {
            Ok(_) => return Ok(()),
            Err(error) => last = Some(error),
        }
    }
    Err(last
        .expect("three attempts")
        .context(format!("stopping Pod {id} failed three times")))
}

/// The pause between tries of a request worth repeating.
pub fn retry_pause() -> std::time::Duration {
    std::time::Duration::from_secs(if cfg!(test) { 0 } else { 5 })
}

/// Create a Pod so it can never bill unseen. `record` puts it in the
/// ledger; if that fails the Pod is terminated. If the create's answer is
/// lost, the Pod is looked up by its name, which the caller made unique:
/// one that exists is recorded and returned, and any extra is terminated.
/// Every error that may leave a Pod names it. (OPS-003)
pub fn create_recorded(
    provider: &dyn Provider,
    recipe: &Recipe,
    spec: &InstanceSpec,
    record: impl FnOnce(&Instance) -> Result<()>,
) -> Result<Instance> {
    // The name must be unused, so a Pod found by it later is this one.
    let taken = provider
        .instances()
        .context("cannot list the provider's Pods to check the new Pod's name is unused")?
        .into_iter()
        .any(|i| i.name == provider.listed_name(&spec.name));
    if taken {
        bail!(
            "a Pod named {} already exists: nothing was created; try again",
            spec.name
        );
    }
    let made = match provider.create_instance(recipe, spec) {
        Ok(made) => made,
        Err(error) if made_nothing(&error) => return Err(error),
        Err(error) => match find_lost(provider, &spec.name) {
            Ok(mut found) if !found.is_empty() => {
                let first = found.remove(0);
                eprintln!(
                    "The create's answer was lost, but Pod {} named {} exists: it is kept and recorded.",
                    first.id, spec.name
                );
                // Record the one kept first; then end any extras a retried
                // request made, naming each that will not end.
                let made = keep_recorded(provider, first, record)?;
                let left: Vec<String> = found
                    .iter()
                    .filter_map(|extra| terminate(provider, &extra.id).err().map(|e| format!("{e:#}")))
                    .collect();
                if !left.is_empty() {
                    bail!(
                        "Pod {} was kept and recorded, but extra Pods by the same name could not be ended: {}",
                        made.id,
                        left.join("; ")
                    );
                }
                return Ok(made);
            }
            Ok(_) => {
                return Err(error.context(format!(
                    "no Pod named {} was listed within a minute of the failed create; it may still appear: check `modelpnt instance list` in a few minutes before creating again",
                    spec.name
                )));
            }
            Err(lookup) => {
                return Err(error.context(format!(
                    "the create's answer was lost and the provider could not be listed for a minute ({lookup:#}): a Pod named {} may be billing; check `modelpnt instance list`",
                    spec.name
                )));
            }
        },
    };
    keep_recorded(provider, made, record)
}

/// Record a Pod, or terminate it if it cannot be recorded, naming it.
fn keep_recorded(
    provider: &dyn Provider,
    made: Instance,
    record: impl FnOnce(&Instance) -> Result<()>,
) -> Result<Instance> {
    if let Err(error) = record(&made) {
        return Err(match terminate(provider, &made.id) {
            Ok(()) => error.context(format!("Pod {} could not be recorded, so it was terminated", made.id)),
            Err(left) => error.context(format!(
                "Pod {} could not be recorded and {left:#}: terminate it with `modelpnt instance terminate {} --yes`",
                made.id, made.id
            )),
        });
    }
    Ok(made)
}

/// How many times a lost Pod is looked for, a pause apart: about a minute
/// in all, since a provider may list a new Pod well after making it.
pub const LOOKUPS: u32 = 7;

/// The pause between looks for a resource whose answer was lost.
pub fn lookup_pause() -> std::time::Duration {
    std::time::Duration::from_secs(if cfg!(test) { 0 } else { 10 })
}

/// Look for Pods by name after a lost answer, for about a minute. A failed
/// listing is tried again; it is an error only if every one failed.
fn find_lost(provider: &dyn Provider, name: &str) -> Result<Vec<Instance>> {
    let (mut listed, mut last) = (false, None);
    for attempt in 0..LOOKUPS {
        if attempt > 0 {
            std::thread::sleep(lookup_pause());
        }
        match provider.instances() {
            Ok(all) => {
                listed = true;
                let listed = provider.listed_name(name);
                let found: Vec<Instance> = all.into_iter().filter(|i| i.name == listed).collect();
                if !found.is_empty() {
                    return Ok(found);
                }
            }
            Err(error) => last = Some(error),
        }
    }
    match (listed, last) {
        (false, Some(error)) => Err(error),
        _ => Ok(Vec::new()),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use anyhow::bail;

    use super::*;

    /// A provider whose create can fail after making its Pod, and whose
    /// listing can fail, logging every terminate.
    #[derive(Default)]
    struct Lossy {
        /// What the create answers: Ok, a 502 after making the Pod, a
        /// 502 having made nothing, or a 400 refusal.
        answer: &'static str,
        /// Lists names in capitals, as a provider that cleans names may.
        shouting: bool,
        /// After the create, every listing fails.
        listing_fails: bool,
        /// After the create, this many listings fail, then they work.
        listings_failing: Mutex<u32>,
        /// After the create, this many listings leave the new Pod out.
        listed_late: Mutex<u32>,
        /// A second Pod by the same name, as a retried request may make.
        twin: bool,
        /// Terminating this Pod fails.
        stuck: Option<&'static str>,
        created: std::sync::atomic::AtomicBool,
        pods: Mutex<Vec<Instance>>,
        terminated: Mutex<Vec<String>>,
    }

    fn bad_gateway() -> anyhow::Error {
        ProviderError {
            status: 502,
            code: "bad_gateway".into(),
            capacity: false,
        }
        .into()
    }

    impl Provider for Lossy {
        fn name(&self) -> &'static str {
            "fake"
        }
        fn listed_name(&self, name: &str) -> String {
            if self.shouting {
                name.to_uppercase()
            } else {
                name.to_string()
            }
        }
        fn create_instance(&self, _: &Recipe, spec: &InstanceSpec) -> Result<Instance> {
            let made = Instance {
                id: "pod1".into(),
                name: self.listed_name(&spec.name),
                status: "RUNNING".into(),
                ..Default::default()
            };
            self.created.store(true, std::sync::atomic::Ordering::SeqCst);
            if self.twin {
                self.pods.lock().unwrap().push(Instance {
                    id: "pod2".into(),
                    ..made.clone()
                });
            }
            match self.answer {
                "ok" => {
                    self.pods.lock().unwrap().push(made.clone());
                    Ok(made)
                }
                "lost" => {
                    self.pods.lock().unwrap().push(made);
                    Err(bad_gateway())
                }
                "nothing" => Err(bad_gateway()),
                _ => Err(ProviderError {
                    status: 400,
                    code: "bad_request".into(),
                    capacity: false,
                }
                .into()),
            }
        }
        fn instance(&self, _: &str) -> Result<Instance> {
            unreachable!()
        }
        fn instances(&self) -> Result<Vec<Instance>> {
            use std::sync::atomic::Ordering;
            // Count one down; true while any were left.
            let take = |n: &Mutex<u32>| {
                let mut left = n.lock().unwrap();
                let any = *left > 0;
                *left = left.saturating_sub(1);
                any
            };
            if self.created.load(Ordering::SeqCst) {
                if self.listing_fails || take(&self.listings_failing) {
                    bail!("HTTP 503");
                }
                if take(&self.listed_late) {
                    return Ok(Vec::new());
                }
            }
            Ok(self.pods.lock().unwrap().clone())
        }
        fn act(&self, id: &str, action: Action, _: Option<&str>) -> Result<Option<Instance>> {
            assert_eq!(action, Action::Terminate);
            if self.stuck == Some(id) {
                bail!("HTTP 500");
            }
            self.terminated.lock().unwrap().push(id.to_string());
            Ok(None)
        }
        fn set_image(&self, _: &str, _: &str) -> Result<Instance> {
            unreachable!()
        }
        fn reconfigure(&self, _: &str, _: &str, _: &std::collections::BTreeMap<String, String>) -> Result<Instance> {
            unreachable!()
        }
        fn exec(&self, _: &str, _: &[&str]) -> Result<String> {
            unreachable!()
        }
        fn volumes(&self) -> Result<Vec<Volume>> {
            unreachable!()
        }
        fn volume(&self, _: &str) -> Result<Volume> {
            unreachable!()
        }
        fn create_volume(&self, _: &str, _: &str, _: u32, _: &str) -> Result<Volume> {
            unreachable!()
        }
        fn delete_volume(&self, _: &str) -> Result<()> {
            unreachable!()
        }
        fn locations(&self) -> Result<Vec<Location>> {
            unreachable!()
        }
        fn cpu_flavors(&self) -> Result<Vec<CpuFlavor>> {
            unreachable!()
        }
    }

    fn spec() -> InstanceSpec {
        InstanceSpec {
            name: unique_name("modelpnt-qwen4"),
            image: "image".into(),
            data_center: "EU-RO-1".into(),
            volume_id: "vol1".into(),
            env: Default::default(),
            stop_at: None,
            registry: None,
            cpu: None,
            command: None,
        }
    }

    #[test]
    fn names_are_never_reused() {
        let a = unique_name("modelpnt-qwen4");
        assert!(
            a.starts_with("modelpnt-qwen4-") && a.len() == "modelpnt-qwen4-".len() + 6,
            "{a}"
        );
        assert_ne!(a, unique_name("modelpnt-qwen4"));
    }

    #[test]
    fn a_pod_whose_answer_was_lost_is_found_and_recorded() {
        let recipe = crate::recipe::load("qwen4-35b-a3b").unwrap();
        let lossy = Lossy {
            answer: "lost",
            ..Default::default()
        };
        let mut recorded = Vec::new();
        let made = create_recorded(&lossy, &recipe, &spec(), |pod| {
            recorded.push(pod.id.clone());
            Ok(())
        })
        .unwrap();
        assert_eq!((made.id.as_str(), recorded), ("pod1", vec!["pod1".to_string()]));
        assert!(lossy.terminated.lock().unwrap().is_empty());
    }

    #[test]
    fn a_pod_that_cannot_be_recorded_is_terminated() {
        let recipe = crate::recipe::load("qwen4-35b-a3b").unwrap();
        let lossy = Lossy {
            answer: "ok",
            ..Default::default()
        };
        let error = create_recorded(&lossy, &recipe, &spec(), |_| bail!("the ledger is locked")).unwrap_err();
        assert!(
            format!("{error:#}").contains("Pod pod1 could not be recorded, so it was terminated"),
            "{error:#}"
        );
        assert_eq!(*lossy.terminated.lock().unwrap(), ["pod1"]);
    }

    #[test]
    fn a_failed_create_says_whether_a_pod_may_be_billing() {
        let recipe = crate::recipe::load("qwen4-35b-a3b").unwrap();
        let never = |_: &Instance| -> Result<()> { panic!("nothing to record") };

        // A 502 that made nothing: the listing shows so.
        let nothing = Lossy {
            answer: "nothing",
            ..Default::default()
        };
        let error = create_recorded(&nothing, &recipe, &spec(), never).unwrap_err();
        let text = format!("{error:#}");
        assert!(
            text.contains("no Pod named modelpnt-qwen4-") && text.contains("may still appear"),
            "{text}"
        );

        // A clear refusal is believed without a listing.
        let refused = Lossy {
            answer: "refused",
            listing_fails: true,
            ..Default::default()
        };
        assert_eq!(
            status_of(&create_recorded(&refused, &recipe, &spec(), never).unwrap_err()),
            Some(400)
        );

        // A lost answer and no listing: the error names the Pod to look for.
        let unknown = Lossy {
            answer: "lost",
            listing_fails: true,
            ..Default::default()
        };
        let spec = spec();
        let error = create_recorded(&unknown, &recipe, &spec, never).unwrap_err();
        let text = format!("{error:#}");
        assert!(
            text.contains(&format!("a Pod named {} may be billing", spec.name)) && text.contains("instance list"),
            "{text}"
        );
    }

    #[test]
    fn a_lost_pod_is_looked_for_through_slow_and_failed_listings() {
        let recipe = crate::recipe::load("qwen4-35b-a3b").unwrap();
        // Listed only on the fifth look: still found within the minute.
        let late = Lossy {
            answer: "lost",
            listed_late: Mutex::new(4),
            ..Default::default()
        };
        assert_eq!(create_recorded(&late, &recipe, &spec(), |_| Ok(())).unwrap().id, "pod1");
        // Two listings fail before one works: found, not given up on.
        let flaky = Lossy {
            answer: "lost",
            listings_failing: Mutex::new(2),
            ..Default::default()
        };
        assert_eq!(
            create_recorded(&flaky, &recipe, &spec(), |_| Ok(())).unwrap().id,
            "pod1"
        );
    }

    #[test]
    fn an_extra_that_will_not_end_does_not_lose_the_kept_pod() {
        let recipe = crate::recipe::load("qwen4-35b-a3b").unwrap();
        let twins = Lossy {
            answer: "lost",
            twin: true,
            stuck: Some("pod1"),
            ..Default::default()
        };
        let mut recorded = Vec::new();
        let error = create_recorded(&twins, &recipe, &spec(), |pod| {
            recorded.push(pod.id.clone());
            Ok(())
        })
        .unwrap_err();
        assert_eq!(recorded, ["pod2"], "the first listed is kept and recorded");
        let text = format!("{error:#}");
        assert!(
            text.contains("Pod pod2 was kept") && text.contains("Pod pod1"),
            "{text}"
        );
    }

    #[test]
    fn a_name_already_in_use_is_never_created_again() {
        let recipe = crate::recipe::load("qwen4-35b-a3b").unwrap();
        let spec = spec();
        let taken = Lossy {
            answer: "ok",
            ..Default::default()
        };
        taken.pods.lock().unwrap().push(Instance {
            id: "theirs".into(),
            name: spec.name.clone(),
            ..Default::default()
        });
        let error = create_recorded(&taken, &recipe, &spec, |_| Ok(())).unwrap_err();
        assert!(
            error.to_string().contains("already exists: nothing was created"),
            "{error:#}"
        );
        assert!(!taken.created.load(std::sync::atomic::Ordering::SeqCst));
        assert!(taken.terminated.lock().unwrap().is_empty(), "never theirs");
    }

    #[test]
    fn a_lost_pod_is_found_under_the_name_the_provider_lists() {
        let recipe = crate::recipe::load("qwen4-35b-a3b").unwrap();
        let shouting = Lossy {
            answer: "lost",
            shouting: true,
            ..Default::default()
        };
        let spec = spec();
        assert_eq!(
            create_recorded(&shouting, &recipe, &spec, |_| Ok(())).unwrap().id,
            "pod1"
        );
        // And a name taken under its listed form is refused.
        let error = create_recorded(&shouting, &recipe, &spec, |_| Ok(())).unwrap_err();
        assert!(error.to_string().contains("already exists"), "{error:#}");
    }

    #[test]
    fn a_refusal_for_capacity_made_nothing_whatever_its_status() {
        let stockout: anyhow::Error = ProviderError {
            status: 503,
            code: "ZONE_RESOURCE_POOL_EXHAUSTED".into(),
            capacity: true,
        }
        .into();
        assert!(made_nothing(&stockout));
        let outage: anyhow::Error = ProviderError {
            status: 503,
            code: "unavailable".into(),
            capacity: false,
        }
        .into();
        assert!(!made_nothing(&outage));
    }
}

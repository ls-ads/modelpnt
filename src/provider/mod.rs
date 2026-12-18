//! Providers of GPU compute, behind one interface. (PROV-001)
//!
//! Runpod is the first. The interface speaks of instances, volumes and
//! locations so a hyperscaler VM with a managed disk fits it as well as a
//! Runpod Pod with a network volume does.

pub mod google;
pub mod runpod;

pub use google::quota::check as google_quota;
pub(crate) use runpod::loopback_base;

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
    /// When the provider will stop it by itself, as the provider reports
    /// it (Runpod's stopAt, Compute Engine's terminationTime): `None` where
    /// the provider does not say, `Some(None)` where it says none is
    /// scheduled. A stop time sent with
    /// a create is shown as it took, never as it was asked for.
    pub stop_at: Option<Option<String>>,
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

/// Read every page of a listing. `fetch` gets the previous page's cursor
/// (None for the first) and returns the page; `cursor_of` reads the next
/// cursor from it. A name check or a lost-resource lookup must see the
/// whole account, not its first page. (OPS-003)
pub fn every_page(
    mut fetch: impl FnMut(Option<&str>) -> Result<serde_json::Value>,
    cursor_of: impl Fn(&serde_json::Value) -> Option<String>,
) -> Result<Vec<serde_json::Value>> {
    // Bounds, so a provider whose cursors cycle, at once or after several
    // pages, cannot loop forever.
    const MOST_PAGES: usize = 200;
    let mut pages = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut cursor: Option<String> = None;
    for _ in 0..MOST_PAGES {
        let page = fetch(cursor.as_deref())?;
        let next = cursor_of(&page).filter(|c| !c.is_empty());
        pages.push(page);
        match next {
            Some(next) if seen.insert(next.clone()) => cursor = Some(next),
            Some(_) => bail!("the provider's listing repeated a page cursor"),
            None => return Ok(pages),
        }
    }
    bail!("the provider's listing ran past {MOST_PAGES} pages")
}

/// A cursor or token for a query string: unreserved characters as they
/// are, every other byte percent-encoded.
pub fn query_value(text: &str) -> String {
    text.bytes()
        .map(|b| {
            if b.is_ascii_alphanumeric() || b"-._~".contains(&b) {
                (b as char).to_string()
            } else {
                format!("%{b:02X}")
            }
        })
        .collect()
}

/// Context saying the create was accepted, so the resource may exist
/// whatever a later call answered: "nothing was made" is concluded only
/// from the create's own refusal. (OPS-003)
#[derive(Debug)]
pub struct MayExist(pub String);

impl std::fmt::Display for MayExist {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} may have been made", self.0)
    }
}

/// The status of a provider error, if that is what `error` is.
pub fn status_of(error: &anyhow::Error) -> Option<u16> {
    error.downcast_ref::<ProviderError>().map(|e| e.status)
}

/// Whether the provider's certificate was refused. That happens in the
/// TLS handshake, before any request is written, so nothing was sent:
/// a create made nothing, and asking again meets the same certificate.
/// ureq hands it back as an I/O error wrapping rustls's error, not as its
/// own TLS error. (convention finding, from storypnt)
pub fn refused_certificate(error: &anyhow::Error) -> bool {
    let is_certificate = |e: &(dyn std::error::Error + 'static)| {
        matches!(
            e.downcast_ref::<rustls::Error>(),
            Some(rustls::Error::InvalidCertificate(_))
        )
    };
    error.chain().any(|cause| {
        if is_certificate(cause) {
            return true;
        }
        let io = match cause.downcast_ref::<ureq::Error>() {
            Some(ureq::Error::Rustls(rustls::Error::InvalidCertificate(_))) => return true,
            Some(ureq::Error::Io(io)) => io,
            _ => match cause.downcast_ref::<std::io::Error>() {
                Some(io) => io,
                None => return false,
            },
        };
        io.get_ref().is_some_and(|inner| is_certificate(inner))
    })
}

pub fn is_capacity(error: &anyhow::Error) -> bool {
    error.downcast_ref::<MayExist>().is_none()
        && error
            .downcast_ref::<ProviderError>()
            .is_some_and(|e| e.capacity || e.status == 429)
}

/// A resource a provider answers about by its id.
pub trait Named {
    fn id(&self) -> &str;
}

impl Named for Instance {
    fn id(&self) -> &str {
        &self.id
    }
}

impl Named for Volume {
    fn id(&self) -> &str {
        &self.id
    }
}

/// The one check every provider answer about a named resource passes: an
/// answer about any other resource is refused, so nothing is taken from it.
/// (A17, datapnt-convention ruling)
pub fn answered_for<T: Named>(asked: &str, answer: T) -> Result<T> {
    if answer.id() != asked {
        bail!(
            "the provider answered for another resource ({}) when asked about {asked}; nothing was taken from it",
            answer.id()
        );
    }
    Ok(answer)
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
        let mut row = json!({
            "resource_id": self.id, "name": self.name, "status": self.status, "data_center": self.data_center,
            "image": self.image, "cost_per_hr": self.cost_per_hr,
            "ssh": self.ssh.as_ref().map(|s| format!("{}@{}:{}", s.user, s.host, s.port)),
        });
        if let Some(stop_at) = &self.stop_at {
            row["stop_at"] = json!(stop_at);
        }
        row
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
/// below 500 other than a timeout, or a refused certificate (nothing was
/// sent). A 5xx, a timeout or a lost connection may have made the resource
/// anyway.
pub fn made_nothing(error: &anyhow::Error) -> bool {
    // A refusal for capacity made nothing, whatever its status: Google
    // reports a finished, failed stockout as 503.
    if error.downcast_ref::<MayExist>().is_some() {
        return false;
    }
    status_of(error).is_some_and(|s| s < 500 && s != 408) || is_capacity(error) || refused_certificate(error)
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
            // The same certificate would be refused again: say at once that
            // the Pod is real and billing, and how to end it. The caller
            // keeps it in `status`. (review item 4)
            Err(error) if refused_certificate(&error) => return Err(error.context(unreachable(id, "terminated"))),
            Err(error) => last = Some(error),
        }
    }
    Err(last
        .expect("three attempts")
        .context(format!("terminating Pod {id} failed three times")))
}

/// Stop a Pod, trying a few times like `terminate`; the last error names
/// it. (OPS-004)
pub fn stop(provider: &dyn Provider, id: &str) -> Result<Option<Instance>> {
    let mut last = None;
    for attempt in 0..3 {
        if attempt > 0 {
            std::thread::sleep(retry_pause());
        }
        match provider.act(id, Action::Stop, None) {
            // What the provider answered, so a caller can record it.
            Ok(answer) => return Ok(answer),
            Err(error) if refused_certificate(&error) => return Err(error.context(unreachable(id, "stopped"))),
            Err(error) => last = Some(error),
        }
    }
    Err(last
        .expect("three attempts")
        .context(format!("stopping Pod {id} failed three times")))
}

/// A teardown the provider could not be reached for securely: the Pod is
/// real and still billing.
fn unreachable(id: &str, done: &str) -> String {
    format!(
        "Pod {id} could not be {done}: the provider could not be reached securely (its certificate was refused), \
         so Pod {id} is still billing until its stop time, if it has one; once the connection is trusted, end it \
         with `modelpnt instance terminate {id} --yes`, or `modelpnt terminate NAME --yes` if it is a deployment's"
    )
}

/// The pause between tries of a request worth repeating, outside tests.
pub const RETRY_PAUSE: std::time::Duration = std::time::Duration::from_secs(5);

/// The pause between tries of a request worth repeating: none in tests,
/// which would otherwise wait for nothing.
pub fn retry_pause() -> std::time::Duration {
    if cfg!(test) {
        std::time::Duration::ZERO
    } else {
        RETRY_PAUSE
    }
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
    let taken = listed(|| provider.instances())
        .context("cannot list the provider's Pods to check the new Pod's name is unused: nothing was created")?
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
                    // The caller stops at this error, so the kept Pod is
                    // not used either: both bill until stopped.
                    let until = spec
                        .stop_at
                        .as_deref()
                        .map_or("until terminated".to_string(), |at| format!("until its stop time {at}"));
                    bail!(
                        "Pod {} was kept and recorded but is not used, and bills {until}: terminate it with `modelpnt instance terminate {} --yes`; extra Pods by the same name could not be ended and bill too: {}",
                        made.id,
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

/// A listing, tried three times like a terminate: one failed request
/// should not refuse a create or end a lookup. (OPS-003)
fn listed<T>(list: impl Fn() -> Result<Vec<T>>) -> Result<Vec<T>> {
    let mut last = None;
    for attempt in 0..3 {
        if attempt > 0 {
            std::thread::sleep(retry_pause());
        }
        match list() {
            Ok(all) => return Ok(all),
            Err(error) if refused_certificate(&error) => return Err(error),
            Err(error) => last = Some(error),
        }
    }
    Err(last.expect("three attempts"))
}

/// Look for Pods by name after a lost answer, for about a minute.
pub(crate) fn find_lost(provider: &dyn Provider, name: &str) -> Result<Vec<Instance>> {
    let listed = provider.listed_name(name);
    find_named(|| provider.instances(), |i: &Instance| i.name == listed)
}

/// Look for resources after a lost answer, for about a minute. A failed
/// listing is tried again; it is an error only if every one failed.
fn find_named<T>(list: impl Fn() -> Result<Vec<T>>, wanted: impl Fn(&T) -> bool) -> Result<Vec<T>> {
    let (mut listed, mut last) = (false, None);
    for attempt in 0..LOOKUPS {
        if attempt > 0 {
            std::thread::sleep(lookup_pause());
        }
        match list() {
            Ok(all) => {
                listed = true;
                let found: Vec<T> = all.into_iter().filter(|r| wanted(r)).collect();
                if !found.is_empty() {
                    return Ok(found);
                }
            }
            // Every listing would meet the same certificate.
            Err(error) if refused_certificate(&error) && !listed => return Err(error),
            Err(error) => last = Some(error),
        }
    }
    match (listed, last) {
        (false, Some(error)) => Err(error),
        _ => Ok(Vec::new()),
    }
}

/// Create a volume under a name used nowhere else, and record it. As for
/// Pods: if the answer is lost, the volume is looked for by name and
/// recorded, extras are deleted, and one that cannot be recorded is
/// deleted, so no volume bills unseen. (OPS-003)
pub fn create_volume_recorded(
    provider: &dyn Provider,
    name: &str,
    data_center: &str,
    size_gb: u32,
    kind: &str,
    record: impl FnOnce(&Volume) -> Result<()>,
) -> Result<Volume> {
    let wanted = provider.listed_name(name);
    let taken = listed(|| provider.volumes())
        .context("cannot list the provider's volumes to check the new volume's name is unused: nothing was created")?
        .iter()
        .any(|v| v.name == wanted);
    if taken {
        bail!("a volume named {name} already exists: nothing was created; try again");
    }
    let made = match provider.create_volume(name, data_center, size_gb, kind) {
        Ok(made) => made,
        Err(error) if made_nothing(&error) => return Err(error),
        Err(error) => match find_named(|| provider.volumes(), |v: &Volume| v.name == wanted) {
            Ok(mut found) if !found.is_empty() => {
                let first = found.remove(0);
                eprintln!(
                    "The create's answer was lost, but volume {} named {name} exists: it is kept and recorded.",
                    first.id
                );
                let made = keep_volume(provider, first, record)?;
                let left: Vec<String> = found
                    .iter()
                    .filter_map(|extra| {
                        provider
                            .delete_volume(&extra.id)
                            .err()
                            .map(|e| format!("volume {} ({e:#})", extra.id))
                    })
                    .collect();
                if !left.is_empty() {
                    bail!(
                        "volume {} was kept and recorded, but extra volumes by the same name could not be deleted and bill every month until removed: {}",
                        made.id,
                        left.join("; ")
                    );
                }
                return Ok(made);
            }
            Ok(_) => {
                return Err(error.context(format!(
                    "no volume named {name} was listed within a minute of the failed create; it may still appear: check `modelpnt volume list` in a few minutes before creating again"
                )));
            }
            Err(lookup) => {
                return Err(error.context(format!(
                    "the create's answer was lost and the provider could not be listed for a minute ({lookup:#}): a volume named {name} may be billing; check `modelpnt volume list`"
                )));
            }
        },
    };
    keep_volume(provider, made, record)
}

/// Record a volume, or delete it if it cannot be recorded, naming it.
fn keep_volume(provider: &dyn Provider, made: Volume, record: impl FnOnce(&Volume) -> Result<()>) -> Result<Volume> {
    if let Err(error) = record(&made) {
        return Err(match provider.delete_volume(&made.id) {
            Ok(()) => error.context(format!("volume {} could not be recorded, so it was deleted", made.id)),
            Err(left) => error.context(format!(
                "volume {} could not be recorded and deleting it failed ({left:#}): it bills every month; delete it with `modelpnt volume remove {} --yes`",
                made.id, made.id
            )),
        });
    }
    Ok(made)
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use anyhow::{anyhow, bail};

    use super::*;

    /// A provider whose create can fail after making its Pod, and whose
    /// listing can fail, logging every terminate.
    /// A real refusal: the remote agent, with the platform's verifier,
    /// meets a self-signed certificate on loopback. Says too whether the
    /// server received any request bytes. (convention finding, from storypnt)
    fn refused_certificate_from_a_real_handshake() -> (anyhow::Error, bool) {
        use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
        use std::io::Read;
        let cert = CertificateDer::from(include_bytes!("../../tests/fixtures/self-signed-cert.der").to_vec());
        let key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(
            include_bytes!("../../tests/fixtures/self-signed-key.der").to_vec(),
        ));
        let config = std::sync::Arc::new(
            rustls::ServerConfig::builder_with_provider(rustls::crypto::aws_lc_rs::default_provider().into())
                .with_safe_default_protocol_versions()
                .unwrap()
                .with_no_client_auth()
                .with_single_cert(vec![cert], key)
                .unwrap(),
        );
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let (tcp, _) = listener.accept().unwrap();
            let connection = rustls::ServerConnection::new(config).unwrap();
            let mut stream = rustls::StreamOwned::new(connection, tcp);
            let mut buf = [0u8; 64];
            // Any byte read here is request data the client sent.
            matches!(stream.read(&mut buf), Ok(n) if n > 0)
        });
        let agent = crate::http::remote(std::time::Duration::from_secs(10));
        let error = agent
            .post(&format!("https://localhost:{port}/v1/pods"))
            .send_json(json!({"name": "x"}))
            .map(|_| ())
            .context("cannot reach Runpod (POST /pods)")
            .unwrap_err();
        (error, server.join().unwrap())
    }

    #[test]
    fn a_refused_certificate_made_nothing_and_is_not_asked_again() {
        let (error, sent) = refused_certificate_from_a_real_handshake();
        assert!(!sent, "the request reached the server");
        assert!(refused_certificate(&error), "{error:#}");
        assert!(made_nothing(&error), "{error:#}");
        // Once a create was accepted, nothing later says it made nothing.
        let (later, _) = refused_certificate_from_a_real_handshake();
        assert!(!made_nothing(&later.context(MayExist("Pod x".into()))));
        // Not retried: one listing, not three.
        let tries = Mutex::new(0);
        let (refusal, _) = refused_certificate_from_a_real_handshake();
        let refusal = Mutex::new(Some(refusal));
        let listing: Result<Vec<()>> = listed(|| {
            *tries.lock().unwrap() += 1;
            Err(refusal.lock().unwrap().take().unwrap_or_else(|| anyhow!("HTTP 503")))
        });
        assert!(listing.is_err());
        assert_eq!(*tries.lock().unwrap(), 1);
        // Nor looked for, as a lost answer would be.
        let tries = Mutex::new(0);
        let (refusal, _) = refused_certificate_from_a_real_handshake();
        let refusal = Mutex::new(Some(refusal));
        let found: Result<Vec<()>> = find_named(
            || {
                *tries.lock().unwrap() += 1;
                Err(refusal.lock().unwrap().take().unwrap_or_else(|| anyhow!("HTTP 503")))
            },
            |_| true,
        );
        assert!(found.is_err());
        assert_eq!(*tries.lock().unwrap(), 1);
        // A plain lost connection still may have made something.
        assert!(!made_nothing(&anyhow!("connection reset")));
        assert!(!refused_certificate(&anyhow!("connection reset")));
    }

    /// A teardown that meets a refused certificate is reported at once:
    /// the Pod is real and billing, with the command that ends it. Asking
    /// again would meet the same certificate. (review item 4)
    #[test]
    fn a_teardown_refused_a_certificate_says_the_pod_still_bills() {
        for (name, teardown) in [
            ("terminated", terminate as fn(&dyn Provider, &str) -> Result<()>),
            ("stopped", |p: &dyn Provider, id: &str| stop(p, id).map(|_| ())),
        ] {
            let api = Lossy {
                refuses_certificate: true,
                ..Default::default()
            };
            let text = format!("{:#}", teardown(&api, "pod7").unwrap_err());
            assert!(text.contains(&format!("Pod pod7 could not be {name}")), "{text}");
            assert!(text.contains("could not be reached securely"), "{text}");
            assert!(text.contains("still billing until its stop time"), "{text}");
            assert!(text.contains("modelpnt instance terminate pod7 --yes"), "{text}");
            // A deployment's Pod is ended through its deployment. (a64d99d)
            assert!(
                text.contains("or `modelpnt terminate NAME --yes` if it is a deployment's"),
                "{text}"
            );
            assert_eq!(*api.acts.lock().unwrap(), 1, "asked once");
        }
    }

    #[derive(Default)]
    struct Lossy {
        /// What the create answers: Ok, a 502 after making the Pod, a
        /// 502 having made nothing, or a 400 refusal.
        answer: &'static str,
        /// Lists names in capitals, as a provider that cleans names may.
        shouting: bool,
        /// Before the create, this many listings fail, then they work.
        checks_failing: Mutex<u32>,
        /// Volumes the account holds.
        volumes: Mutex<Vec<Volume>>,
        /// Volume deletes asked for.
        deleted: Mutex<Vec<String>>,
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
        /// Every action meets a refused certificate.
        refuses_certificate: bool,
        /// Actions asked for.
        acts: Mutex<u32>,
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
            } else if take(&self.checks_failing) {
                bail!("HTTP 503");
            }
            Ok(self.pods.lock().unwrap().clone())
        }
        fn act(&self, id: &str, action: Action, _: Option<&str>) -> Result<Option<Instance>> {
            *self.acts.lock().unwrap() += 1;
            if self.refuses_certificate {
                return Err(refused_certificate_from_a_real_handshake().0);
            }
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
            let mut failing = self.checks_failing.lock().unwrap();
            if !self.created.load(std::sync::atomic::Ordering::SeqCst) && *failing > 0 {
                *failing -= 1;
                bail!("HTTP 503");
            }
            Ok(self.volumes.lock().unwrap().clone())
        }
        fn volume(&self, _: &str) -> Result<Volume> {
            unreachable!()
        }
        fn create_volume(&self, name: &str, _: &str, _: u32, _: &str) -> Result<Volume> {
            let made = Volume {
                id: "vol1".into(),
                name: name.into(),
                ..Default::default()
            };
            self.created.store(true, std::sync::atomic::Ordering::SeqCst);
            self.volumes.lock().unwrap().push(made.clone());
            if self.twin {
                self.volumes.lock().unwrap().push(Volume {
                    id: "vol2".into(),
                    ..made.clone()
                });
            }
            match self.answer {
                "ok" => Ok(made),
                // Made, then the answer lost.
                _ => Err(ProviderError {
                    status: 502,
                    code: "bad_gateway".into(),
                    capacity: false,
                }
                .into()),
            }
        }
        fn delete_volume(&self, id: &str) -> Result<()> {
            if self.stuck == Some(id) {
                bail!("HTTP 500");
            }
            self.deleted.lock().unwrap().push(id.into());
            Ok(())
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

    #[test]
    fn a_listing_is_read_to_its_last_page() {
        let pages = [
            serde_json::json!({"pods": [1, 2], "pagination": {"nextCursor": "a b/c"}}),
            serde_json::json!({"pods": [3], "pagination": {"nextCursor": "d"}}),
            serde_json::json!({"pods": [4], "pagination": {"nextCursor": null}}),
        ];
        let mut asked = Vec::new();
        let read = every_page(
            |cursor| {
                asked.push(cursor.map(str::to_string));
                Ok(pages[asked.len() - 1].clone())
            },
            |page| page["pagination"]["nextCursor"].as_str().map(str::to_string),
        )
        .unwrap();
        assert_eq!(read.len(), 3);
        assert_eq!(asked, [None, Some("a b/c".into()), Some("d".into())]);
        assert_eq!(query_value("a b/c"), "a%20b%2Fc");
        // A cursor that repeats is an error, never an endless loop.
        let stuck = every_page(
            |_| Ok(serde_json::json!({"pagination": {"nextCursor": "same"}})),
            |page| page["pagination"]["nextCursor"].as_str().map(str::to_string),
        );
        assert!(stuck.is_err());
        // A cycle over several pages is caught as well. (review item 7)
        let cycle = ["a", "b", "c", "a"];
        let mut asked = 0;
        let cycled = every_page(
            |_| {
                asked += 1;
                Ok(serde_json::json!({"next": cycle[(asked - 1) % cycle.len()]}))
            },
            |page| page["next"].as_str().map(str::to_string),
        );
        assert!(cycled.unwrap_err().to_string().contains("repeated a page cursor"));
        assert_eq!(asked, 4, "stopped at the first cursor seen before");
        // A listing that never ends stops at the bound, as an error.
        let mut asked = 0;
        let endless = every_page(
            |_| {
                asked += 1;
                Ok(serde_json::json!({"next": asked.to_string()}))
            },
            |page| page["next"].as_str().map(str::to_string),
        );
        assert!(endless.unwrap_err().to_string().contains("past 200 pages"));
        assert_eq!(asked, 200);
    }

    #[test]
    fn a_volume_whose_answer_was_lost_is_found_and_recorded() {
        let lost = Lossy {
            answer: "lost",
            ..Default::default()
        };
        let mut recorded = Vec::new();
        let volume = create_volume_recorded(
            &lost,
            &unique_name("modelpnt-cache-q"),
            "EU-RO-1",
            75,
            "STANDARD",
            |v| {
                recorded.push(v.id.clone());
                Ok(())
            },
        )
        .unwrap();
        assert_eq!((volume.id.as_str(), recorded), ("vol1", vec!["vol1".to_string()]));
        // Two made by a retried request: the first kept, the extra deleted.
        let twins = Lossy {
            answer: "lost",
            twin: true,
            ..Default::default()
        };
        create_volume_recorded(
            &twins,
            &unique_name("modelpnt-cache-q"),
            "EU-RO-1",
            75,
            "STANDARD",
            |_| Ok(()),
        )
        .unwrap();
        assert_eq!(*twins.deleted.lock().unwrap(), ["vol2"]);
        // One that cannot be recorded is deleted, not left billing.
        let unrecorded = Lossy {
            answer: "ok",
            ..Default::default()
        };
        let error = create_volume_recorded(
            &unrecorded,
            &unique_name("modelpnt-cache-q"),
            "EU-RO-1",
            75,
            "STANDARD",
            |_| bail!("ledger locked"),
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("so it was deleted"), "{error:#}");
        assert_eq!(*unrecorded.deleted.lock().unwrap(), ["vol1"]);
    }

    #[test]
    fn the_name_check_tries_its_listing_again_and_refuses_only_when_it_cannot_list() {
        let recipe = crate::recipe::load("qwen4-35b-a3b").unwrap();
        // Two failed listings, then one that works: the Pod is made.
        let flaky = Lossy {
            answer: "ok",
            checks_failing: Mutex::new(2),
            ..Default::default()
        };
        assert_eq!(
            create_recorded(&flaky, &recipe, &spec(), |_| Ok(())).unwrap().id,
            "pod1"
        );
        // Three failed listings: refused, and nothing was created.
        let down = Lossy {
            answer: "ok",
            checks_failing: Mutex::new(3),
            ..Default::default()
        };
        let error = create_recorded(&down, &recipe, &spec(), |_| Ok(())).unwrap_err();
        assert!(format!("{error:#}").contains("nothing was created"), "{error:#}");
        assert!(!down.created.load(std::sync::atomic::Ordering::SeqCst));
        let volumes_down = Lossy {
            answer: "ok",
            checks_failing: Mutex::new(3),
            ..Default::default()
        };
        assert!(create_volume_recorded(&volumes_down, "modelpnt-v-1", "EU-RO-1", 75, "STANDARD", |_| Ok(())).is_err());
        assert!(!volumes_down.created.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[test]
    fn an_extra_that_will_not_end_says_both_pods_bill_and_until_when() {
        let recipe = crate::recipe::load("qwen4-35b-a3b").unwrap();
        let twins = Lossy {
            answer: "lost",
            twin: true,
            stuck: Some("pod1"),
            ..Default::default()
        };
        let mut spec = spec();
        spec.stop_at = Some("2026-12-12T07:00:00Z".into());
        let text = format!("{:#}", create_recorded(&twins, &recipe, &spec, |_| Ok(())).unwrap_err());
        assert!(
            text.contains("Pod pod2 was kept and recorded but is not used")
                && text.contains("until its stop time 2026-12-12T07:00:00Z")
                && text.contains("instance terminate pod2")
                && text.contains("Pod pod1"),
            "{text}"
        );
    }
}

//! Providers of GPU compute, behind one interface. (PROV-001)
//!
//! Runpod is the first. The interface speaks of instances, volumes and
//! locations so a hyperscaler VM with a managed disk fits it as well as a
//! Runpod Pod with a network volume does.

pub mod google;
pub mod runpod;

use std::fmt;

use anyhow::Result;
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

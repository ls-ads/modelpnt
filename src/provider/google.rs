//! Google Cloud Compute Engine, over its REST API. (PROV-002)
//!
//! An instance is a GPU VM from a Deep Learning VM image, which brings the
//! NVIDIA driver and Docker; its startup script mounts a persistent disk
//! (the volume) and runs the recipe's image with the GPU and the host
//! network, so the SSH tunnel reaches the engine on the VM's loopback as
//! it does on a Runpod Pod. The image and its environment live in the
//! instance's metadata, which a restart re-reads.
//!
//! IDs are `ZONE/NAME`, for instances and disks alike: Compute Engine
//! names are unique only within a zone, and the zone is the data center.
//!
//! The access token comes only from `config set google --key-command
//! "gcloud auth print-access-token"`, run at the start and again before the
//! hour-long token expires, so a long run can still terminate what it made;
//! modelpnt never stores it. Like the Runpod key, it goes
//! only to Google, or to a stand-in on this machine.

use std::{collections::BTreeMap, time::Duration};

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::{Value, json};
use ureq::Agent;

use super::{
    Action, CpuFlavor, Instance, InstanceSpec, Location, Provider, ProviderError, SshAddress, Volume, answered_for,
};
use crate::{http, recipe::Recipe, settings::Settings};

#[path = "../google_quota.rs"]
pub(super) mod quota;

const API: &str = "https://compute.googleapis.com/compute/v1";
/// A Deep Learning VM family with the NVIDIA driver and Docker.
const IMAGE: &str = "projects/deeplearning-platform-release/global/images/family/common-cu124-debian-11-py310";
/// The label every resource modelpnt makes carries, so lists show only those.
const LABEL: &str = "modelpnt";
/// Where the startup script mounts the persistent disk on the VM.
const MOUNT: &str = "/mnt/model-cache";

pub struct Google {
    base: String,
    /// The access token and when it was fetched. A token lasts an hour, so
    /// it is fetched again from the key command before then.
    token: std::sync::Mutex<(String, std::time::Instant)>,
    /// Where the token comes from; None only for the local stand-in.
    key_command: Option<String>,
    agent: Agent,
    max_run_seconds: Option<String>,
    termination_action: Option<String>,
    machine_type: String,
    accelerator: String,
    ssh_user: String,
    ssh_public_key: Option<String>,
    image: String,
    /// The person's own hourly figure for a VM: Compute Engine's API names
    /// no price, and the ledger needs one to say what a VM costs.
    usd_per_hr: Option<f64>,
}

/// The setting that holds the person's hourly figure for a Google VM.
pub const PRICE_SETTING: &str = "GOOGLE_USD_PER_HR";

/// Whether two listings, `pause` apart, both worked and both lack the
/// resource. A listing that fails, or one that shows it, means it may
/// exist. (OPS-003)
fn absent_twice(listed: &impl Fn() -> Result<bool>, pause: Duration) -> bool {
    if !matches!(listed(), Ok(false)) {
        return false;
    }
    std::thread::sleep(pause);
    matches!(listed(), Ok(false))
}

impl Google {
    // Validate on spending operations only. A bad limit must never prevent
    // inspecting, stopping or deleting an already allocated resource.
    fn scheduling(&self, stop_at: Option<&str>) -> Result<Value> {
        let mut schedule = json!({"onHostMaintenance": "TERMINATE", "automaticRestart": false});
        if let Some(seconds) = &self.max_run_seconds {
            if stop_at.is_some() {
                bail!("GOOGLE_MAX_RUN_SECONDS conflicts with the fixed shutdown deadline (RUNPOD_STOP_AT)");
            }
            let seconds = seconds
                .parse::<u64>()
                .ok()
                .filter(|n| (30..=604800).contains(n))
                .context("GOOGLE_MAX_RUN_SECONDS must be 30 through 604800 seconds")?;
            let action = self.termination_action.as_deref().unwrap_or("STOP");
            if !matches!(action, "STOP" | "DELETE") {
                bail!("GOOGLE_TERMINATION_ACTION must be STOP or DELETE");
            }
            schedule["maxRunDuration"] = json!({"seconds": seconds.to_string()});
            schedule["instanceTerminationAction"] = json!(action);
        } else if self.termination_action.is_some() {
            bail!("GOOGLE_TERMINATION_ACTION requires GOOGLE_MAX_RUN_SECONDS");
        } else if let Some(time) = stop_at {
            schedule["terminationTime"] = json!(time);
            schedule["instanceTerminationAction"] = json!("STOP");
        }
        Ok(schedule)
    }

    pub fn new(settings: &Settings) -> Result<Google> {
        Google::in_project(settings, settings.required("GOOGLE_PROJECT")?)
    }

    /// The same client for a project named by the caller: a task worker's
    /// VM is in the project its ledger row says, whatever the default is.
    fn in_project(settings: &Settings, project: &str) -> Result<Google> {
        // Operations are waited on inside the request, up to two minutes.
        let timeout = Duration::from_secs(150);
        if !project
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
        {
            bail!("GOOGLE_PROJECT is a project ID: lower-case letters, digits and hyphens");
        }
        let (api, agent) = match settings.get("MODELPNT_GOOGLE_API") {
            None => (API.to_string(), http::remote(timeout)),
            // A stand-in for tests, on this machine only, as for Runpod.
            Some(url) => (
                super::runpod::loopback_base(url, "MODELPNT_GOOGLE_API")?,
                http::loopback(timeout),
            ),
        };
        let key_path = crate::tunnel::expand_home(settings.get_or("SSH_KEY_PATH", "~/.ssh/id_ed25519"));
        let ssh_public_key = std::fs::read_to_string(format!("{}.pub", key_path.display()))
            .ok()
            .map(|k| k.trim().to_string());
        // The token is short-lived, so it comes only from the config's key
        // command, run again before it expires: never from the environment
        // or an env file, where it would go stale mid-run and leave a VM
        // that cannot be terminated. The local stand-in takes any token.
        let stand_in = settings.get("MODELPNT_GOOGLE_API").is_some();
        let key_command = settings.key_command("GOOGLE_ACCESS_TOKEN").map(str::to_string);
        let token = match (&key_command, stand_in) {
            (Some(command), _) => crate::machine::run_key_command(command)?,
            (None, true) => settings.required("GOOGLE_ACCESS_TOKEN")?.to_string(),
            (None, false) => {
                return Err(crate::settings::KeyProblem(
                    "the Google Cloud token comes only from `modelpnt config set google --key-command \"gcloud auth \
                     print-access-token\"`, so it can be fetched again before it expires"
                        .into(),
                )
                .into());
            }
        };
        Ok(Google {
            base: format!("{api}/projects/{project}"),
            token: std::sync::Mutex::new((token, std::time::Instant::now())),
            key_command,
            agent,
            max_run_seconds: settings.get("GOOGLE_MAX_RUN_SECONDS").map(str::to_owned),
            termination_action: settings.get("GOOGLE_TERMINATION_ACTION").map(str::to_owned),
            machine_type: settings.get_or("GOOGLE_MACHINE_TYPE", "g2-standard-8").to_string(),
            accelerator: settings.get_or("GOOGLE_ACCELERATOR", "nvidia-l4").to_string(),
            ssh_user: settings.get_or("GOOGLE_SSH_USER", "modelpnt").to_string(),
            ssh_public_key,
            image: settings.get_or("GOOGLE_IMAGE", IMAGE).to_string(),
            usd_per_hr: price(settings)?,
        })
    }

    fn call(&self, method: &str, path: &str, body: Option<&Value>) -> Result<Value> {
        let url = format!("{}{}", self.base, path);
        let auth = format!("Bearer {}", self.fresh_token()?);
        let result = match (method, body) {
            ("GET", _) => self.agent.get(&url).header("Authorization", &auth).call(),
            ("DELETE", _) => self.agent.delete(&url).header("Authorization", &auth).call(),
            ("POST", Some(body)) => self.agent.post(&url).header("Authorization", &auth).send_json(body),
            ("POST", None) => self.agent.post(&url).header("Authorization", &auth).send_empty(),
            _ => unreachable!("unsupported request shape"),
        };
        let mut response = result.with_context(|| format!("cannot reach Google Cloud ({method} {path})"))?;
        let status = response.status().as_u16();
        let text = response.body_mut().read_to_string().unwrap_or_default();
        if !(200..300).contains(&status) {
            return Err(refusal(status, &serde_json::from_str(&text).unwrap_or(Value::Null)).into());
        }
        if text.trim().is_empty() {
            return Ok(json!({}));
        }
        serde_json::from_str(&text)
            .map_err(|_| anyhow!("Google Cloud returned something that is not JSON ({method} {path})"))
    }

    /// Send a request that starts an operation, and wait for it to end.
    /// A failed operation is refused like a failed request.
    /// The token, fetched again from the key command once it is 45
    /// minutes old, so a long run can still terminate what it made.
    fn fresh_token(&self) -> Result<String> {
        let mut held = self.token.lock().expect("token");
        if let Some(command) = &self.key_command
            && held.1.elapsed() > Duration::from_secs(45 * 60)
        {
            *held = (crate::machine::run_key_command(command)?, std::time::Instant::now());
        }
        Ok(held.0.clone())
    }

    /// Every page of an aggregated list, by its page token.
    fn every(&self, path: &str) -> Result<Vec<Value>> {
        super::every_page(
            |token| match token {
                None => self.call("GET", path, None),
                Some(t) => self.call("GET", &format!("{path}&pageToken={}", super::query_value(t)), None),
            },
            |page| page["nextPageToken"].as_str().map(str::to_string),
        )
    }

    /// `every` for a path that has no query of its own yet.
    fn every_listing(&self, path: &str) -> Result<Vec<Value>> {
        super::every_page(
            |token| match token {
                None => self.call("GET", path, None),
                Some(t) => self.call("GET", &format!("{path}?pageToken={}", super::query_value(t)), None),
            },
            |page| page["nextPageToken"].as_str().map(str::to_string),
        )
    }

    /// Settle an insert's answer. A refusal of the request itself made
    /// nothing. Once the insert is accepted, no later answer (the
    /// operation's wait, the read back) shows that nothing was made: the
    /// error is marked may-exist, so the caller looks for the resource by
    /// name and records or ends it rather than deleting it here behind its
    /// back. Even the operation's own finished failure counts as nothing
    /// made only once two listings, a few seconds apart, both lack it: a
    /// listing can lag the resource it should show. (OPS-003)
    fn inserted<T>(
        &self,
        what: &str,
        insert: Result<Value>,
        read: impl Fn() -> Result<T>,
        listed: impl Fn() -> Result<bool>,
    ) -> Result<T> {
        let may_exist = || super::MayExist(what.to_string());
        match insert {
            Err(error) if super::made_nothing(&error) => Err(error),
            Err(error) => Err(error.context(may_exist())),
            Ok(operation) => match self.finish(operation) {
                Ok(Ok(())) => read().map_err(|e| e.context(may_exist())),
                Ok(Err(failed)) => {
                    if absent_twice(&listed, super::retry_pause()) {
                        Err(failed.into())
                    } else {
                        Err(anyhow::Error::from(failed).context(may_exist()))
                    }
                }
                Err(error) => Err(error.context(may_exist())),
            },
        }
    }

    fn operate(&self, method: &str, path: &str, body: Option<&Value>) -> Result<()> {
        let operation = self.call(method, path, body)?;
        self.finish(operation)?.map_err(Into::into)
    }

    /// Wait on an operation. The outer error means its end is unknown; the
    /// inner one that it finished and failed, so it made nothing.
    fn finish(&self, mut operation: Value) -> Result<std::result::Result<(), ProviderError>> {
        for _ in 0..10 {
            if operation["status"] == "DONE" {
                break;
            }
            let zone = last(&operation["zone"]);
            let name = operation["name"]
                .as_str()
                .ok_or_else(|| anyhow!("Google Cloud returned an operation without a name"))?;
            let at = match zone {
                Some(zone) => format!("/zones/{}/operations/{}/wait", checked(zone)?, checked(name)?),
                None => format!("/global/operations/{}/wait", checked(name)?),
            };
            operation = self.call("POST", &at, None)?;
        }
        if operation["status"] != "DONE" {
            bail!("a Google Cloud operation did not finish: `status` shows where it stands");
        }
        if !operation["error"].is_null() {
            return Ok(Err(failed(&operation["error"])));
        }
        Ok(Ok(()))
    }

    fn metadata(&self, image: &str, env: &BTreeMap<String, String>, volume_path: &str) -> Vec<Value> {
        let mut items = vec![
            json!({"key": "modelpnt-image", "value": image}),
            json!({"key": "modelpnt-env", "value": env_lines(env)}),
            json!({"key": "startup-script", "value": startup_script(volume_path)}),
            json!({"key": "install-nvidia-driver", "value": "True"}),
            // The guest agent publishes the SSH host keys here, so the
            // tunnel pins them through the provider. (TUN-001)
            json!({"key": "enable-guest-attributes", "value": "TRUE"}),
        ];
        if let Some(key) = &self.ssh_public_key {
            items.push(json!({"key": "ssh-keys", "value": format!("{}:{key}", self.ssh_user)}));
        }
        items
    }

    /// Replace metadata items by key, keeping the rest, then reset so the
    /// startup script runs the new image.
    fn replace_metadata(&self, id: &str, items: &[(&str, String)]) -> Result<Instance> {
        let (zone, name) = split(id)?;
        let current = self.call("GET", &format!("/zones/{zone}/instances/{name}"), None)?;
        let mut kept: Vec<Value> = current["metadata"]["items"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter(|item| !items.iter().any(|(k, _)| item["key"] == *k))
            .collect();
        kept.extend(items.iter().map(|(k, v)| json!({"key": k, "value": v})));
        let body = json!({"fingerprint": current["metadata"]["fingerprint"], "items": kept});
        self.operate(
            "POST",
            &format!("/zones/{zone}/instances/{name}/setMetadata"),
            Some(&body),
        )?;
        self.operate("POST", &format!("/zones/{zone}/instances/{name}/reset"), None)?;
        self.instance(id)
    }
}

/// The instance payload for a new VM. (PROV-002)
pub fn instance_payload(google: &Google, recipe: &Recipe, spec: &InstanceSpec) -> Result<Value> {
    let zone = checked(&spec.data_center)?;
    let (_, disk) = split(&spec.volume_id)?;
    let scheduling = google.scheduling(spec.stop_at.as_deref())?;
    Ok(json!({
        "name": vm_name(&spec.name),
        "machineType": format!("zones/{zone}/machineTypes/{}", google.machine_type),
        "guestAccelerators": [{
            "acceleratorType": format!("zones/{zone}/acceleratorTypes/{}", google.accelerator),
            "acceleratorCount": recipe.compute.gpu_count.max(1),
        }],
        "scheduling": scheduling,
        "disks": [
            {"boot": true, "autoDelete": true, "initializeParams": {
                "sourceImage": google.image, "diskSizeGb": recipe.compute.container_disk_gb.max(50).to_string()}},
            // The model cache: kept when the VM is deleted, like a volume.
            {"boot": false, "autoDelete": false, "deviceName": "model-cache",
             "source": format!("zones/{zone}/disks/{disk}")},
        ],
        "networkInterfaces": [{"network": "global/networks/default",
                               "accessConfigs": [{"type": "ONE_TO_ONE_NAT", "name": "External NAT"}]}],
        "labels": {LABEL: "yes"},
        "metadata": {"items": google.metadata(&spec.image, &spec.env, &recipe.compute.volume_path)},
    }))
}

/// The script the VM runs on every boot: mount the cache disk, then run
/// the image from metadata with the GPU and the host network. The
/// environment is read from metadata into a file only root can read.
fn startup_script(volume_path: &str) -> String {
    format!(
        r#"#!/bin/bash
set -euo pipefail
meta() {{ curl -sf -H 'Metadata-Flavor: Google' "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1"; }}
dev=/dev/disk/by-id/google-model-cache
mkdir -p {MOUNT}
blkid "$dev" >/dev/null || mkfs.ext4 -q -F "$dev"
mountpoint -q {MOUNT} || mount -o discard,defaults "$dev" {MOUNT}
umask 077
meta modelpnt-env > /run/modelpnt.env
docker rm -f modelpnt >/dev/null 2>&1 || true
docker run -d --name modelpnt --restart unless-stopped --gpus all --network host \
  --env-file /run/modelpnt.env -v {MOUNT}:{volume_path} "$(meta modelpnt-image)"
"#
    )
}

/// Docker's env-file form. Values with a newline cannot be carried and are
/// refused where they are made, by the settings.
fn env_lines(env: &BTreeMap<String, String>) -> String {
    env.iter().map(|(k, v)| format!("{k}={v}\n")).collect()
}

/// A VM name from a deployment name: lower case, letters, digits, hyphens.
fn vm_name(name: &str) -> String {
    let cleaned: String = name
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    let cleaned = cleaned.trim_matches('-');
    if cleaned.starts_with("modelpnt-") {
        cleaned.to_string()
    } else {
        format!("modelpnt-{cleaned}")
    }
}

/// One VM a task worker's ledger row names. A VM the person made is only
/// ever read, started and stopped. An exec host modelpnt provisioned is
/// also created and, when the person asks, deleted here. (docs/exec-hosts.md)
pub struct NamedVm {
    google: Google,
    at: String,
    name: String,
    region: String,
}

impl NamedVm {
    pub fn new(settings: &Settings, project: &str, zone: &str, name: &str) -> Result<NamedVm> {
        let at = format!("/zones/{}/instances/{}", checked(zone)?, checked(name)?);
        Ok(NamedVm {
            google: Google::in_project(settings, project)?,
            at,
            name: name.to_string(),
            region: zone.rsplit_once('-').map(|(r, _)| r).unwrap_or(zone).to_string(),
        })
    }

    /// The vCPU and disk quotas of this VM's project and region.
    pub fn quota(&self) -> Result<Value> {
        quota::host(&self.google, &self.region)
    }

    /// Compute Engine's own status word, such as RUNNING or TERMINATED.
    pub fn status(&self) -> Result<String> {
        let vm = self.google.call("GET", &self.at, None)?;
        if vm["name"] != self.name.as_str() {
            bail!("Google Cloud answered about a different VM");
        }
        Ok(safe(vm["status"].as_str().unwrap_or("UNKNOWN")))
    }

    /// Ask for a start or a stop and return once it is accepted. The
    /// operation is not waited on: a stop can take minutes, and the
    /// status says where it stands.
    pub fn request(&self, action: Action) -> Result<()> {
        let verb = match action {
            Action::Start => "start",
            Action::Stop => "stop",
            Action::Restart | Action::Terminate => bail!("a worker VM is only started and stopped"),
        };
        let operation = self.google.call("POST", &format!("{}/{verb}", self.at), None)?;
        if !operation["error"].is_null() {
            return Err(failed(&operation["error"]).into());
        }
        Ok(())
    }
    /// Create this VM from an instance payload and wait for Compute Engine
    /// to accept it. The payload's name must be this VM's. Once the insert
    /// is sent, a failure may still have left a VM: the error says to look.
    pub fn create(&self, payload: &Value) -> Result<()> {
        ensure!(payload["name"] == self.name.as_str(), "the payload names another VM");
        let zone = self
            .at
            .rsplit_once("/instances/")
            .map(|(zone, _)| zone)
            .unwrap_or_default();
        let sent = self.google.call("POST", &format!("{zone}/instances"), Some(payload));
        match sent {
            Err(error) if super::made_nothing(&error) => Err(error),
            Err(error) => Err(error.context(super::MayExist(self.name.clone()))),
            Ok(operation) => match self.google.finish(operation) {
                Ok(Ok(())) => Ok(()),
                Ok(Err(refused)) => Err(anyhow::Error::from(refused).context(super::MayExist(self.name.clone()))),
                Err(error) => Err(error.context(super::MayExist(self.name.clone()))),
            },
        }
    }

    /// The VM's metadata, key by key, as read now.
    pub fn metadata(&self) -> Result<BTreeMap<String, String>> {
        let vm = self.google.call("GET", &self.at, None)?;
        if vm["name"] != self.name.as_str() {
            bail!("Google Cloud answered about a different VM");
        }
        Ok(vm["metadata"]["items"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|item| Some((item["key"].as_str()?.to_string(), item["value"].as_str()?.to_string())))
            .collect())
    }

    /// Set these metadata keys and keep every other, against the
    /// fingerprint just read, so a change made meanwhile is not lost: Compute
    /// Engine then refuses this one. The VM is not reset or restarted.
    pub fn set_metadata(&self, items: &[(&str, &str)]) -> Result<()> {
        let vm = self.google.call("GET", &self.at, None)?;
        if vm["name"] != self.name.as_str() {
            bail!("Google Cloud answered about a different VM");
        }
        let mut kept: Vec<Value> = vm["metadata"]["items"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter(|item| !items.iter().any(|(k, _)| item["key"] == *k))
            .collect();
        kept.extend(items.iter().map(|(k, v)| json!({"key": k, "value": v})));
        let body = json!({"fingerprint": vm["metadata"]["fingerprint"], "items": kept});
        self.google
            .operate("POST", &format!("{}/setMetadata", self.at), Some(&body))
    }

    /// Delete this VM, and with it every disk marked to go with it.
    pub fn delete(&self) -> Result<()> {
        let operation = self.google.call("DELETE", &self.at, None)?;
        match self.google.finish(operation)? {
            Ok(()) => Ok(()),
            Err(refused) => Err(refused.into()),
        }
    }
}

/// A zone or resource name, refused unless it is one, so it is safe in a path.
fn checked(part: &str) -> Result<&str> {
    if part.is_empty()
        || !part
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
    {
        bail!("`{part}` is not a Google Cloud zone or name");
    }
    Ok(part)
}

/// `ZONE/NAME`, each part checked.
fn split(id: &str) -> Result<(&str, &str)> {
    let (zone, name) = id
        .split_once('/')
        .ok_or_else(|| anyhow!("`{id}` is not a Google Cloud ID: they are ZONE/NAME"))?;
    Ok((checked(zone)?, checked(name)?))
}

/// The last segment of a resource URL.
fn last(value: &Value) -> Option<&str> {
    value.as_str().and_then(|s| s.rsplit('/').next())
}

/// The safe part of an error: Google's status word or reason, and whether
/// it was about capacity. Messages are dropped: they can echo the request.
fn refusal(status: u16, body: &Value) -> ProviderError {
    let error = &body["error"];
    let reason = error["errors"][0]["reason"].as_str();
    let code = error["status"].as_str().or(reason).unwrap_or("request rejected");
    ProviderError {
        status,
        code: safe(code),
        capacity: reason.is_some_and(is_stockout),
    }
}

/// A failed operation's first error, as a refusal.
fn failed(error: &Value) -> ProviderError {
    let code = error["errors"][0]["code"].as_str().unwrap_or("operation failed");
    let capacity = is_stockout(code);
    ProviderError {
        status: if capacity { 503 } else { 400 },
        code: safe(code),
        capacity,
    }
}

fn is_stockout(code: &str) -> bool {
    [
        "RESOURCE_POOL_EXHAUSTED",
        "STOCKOUT",
        "resourcePoolExhausted",
        "ZONE_RESOURCE_POOL_EXHAUSTED",
    ]
    .iter()
    .any(|c| code.contains(c))
}

fn safe(code: &str) -> String {
    if code.len() <= 100 && code.chars().all(|c| c.is_ascii_alphanumeric() || "._-".contains(c)) {
        code.to_string()
    } else {
        "request rejected".into()
    }
}

fn status_word(status: &str) -> String {
    match status {
        // The words the rest of modelpnt reads, as Runpod gives them.
        "RUNNING" => "RUNNING",
        "TERMINATED" | "STOPPED" | "SUSPENDED" => "EXITED",
        "PROVISIONING" | "STAGING" | "REPAIRING" => "CREATED",
        other => other,
    }
    .to_string()
}

/// The person's hourly figure, if set: a positive number of dollars.
pub fn price(settings: &Settings) -> Result<Option<f64>> {
    match settings.get(PRICE_SETTING) {
        None => Ok(None),
        Some(text) => match text.trim().parse::<f64>() {
            Ok(usd) if usd.is_finite() && usd > 0.0 => Ok(Some(usd)),
            _ => bail!("{PRICE_SETTING} is your hourly price for a Google VM in dollars, such as 1.20"),
        },
    }
}

fn instance(value: &Value, ssh_user: &str, usd_per_hr: Option<f64>) -> Result<Instance> {
    let name = value["name"]
        .as_str()
        .ok_or_else(|| anyhow!("Google Cloud returned an instance without a name"))?;
    let zone = last(&value["zone"]).ok_or_else(|| anyhow!("Google Cloud returned an instance without a zone"))?;
    let item = |key: &str| {
        value["metadata"]["items"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|i| i["key"] == key)
            .and_then(|i| i["value"].as_str())
            .map(str::to_string)
    };
    let ssh = value["networkInterfaces"][0]["accessConfigs"][0]["natIP"]
        .as_str()
        .map(|ip| SshAddress {
            host: ip.to_string(),
            port: 22,
            user: ssh_user.to_string(),
        });
    let mounts = value["disks"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|d| d["boot"] != true)
        .filter_map(|d| last(&d["source"]).map(|disk| (format!("{zone}/{disk}"), MOUNT.to_string())))
        .collect();
    Ok(Instance {
        id: format!("{zone}/{name}"),
        name: name.to_string(),
        status: status_word(value["status"].as_str().unwrap_or("UNKNOWN")),
        data_center: Some(zone.to_string()),
        image: item("modelpnt-image"),
        // Compute Engine's API does not price an instance: the person's
        // own figure, if they set one.
        cost_per_hr: usd_per_hr,
        ssh,
        mounts,
        // The automatic stop the VM holds, as Compute Engine reports it.
        stop_at: Some(
            value["terminationTimestamp"]
                .as_str()
                .or_else(|| value["scheduling"]["terminationTime"].as_str())
                .map(str::to_string),
        ),
    })
}

fn volume(value: &Value) -> Result<Volume> {
    let name = value["name"]
        .as_str()
        .ok_or_else(|| anyhow!("Google Cloud returned a disk without a name"))?;
    let zone = last(&value["zone"]).ok_or_else(|| anyhow!("Google Cloud returned a disk without a zone"))?;
    Ok(Volume {
        id: format!("{zone}/{name}"),
        name: name.to_string(),
        data_center: Some(zone.to_string()),
        size_gb: value["sizeGb"]
            .as_str()
            .and_then(|s| s.parse().ok())
            .or(value["sizeGb"].as_u64()),
        kind: last(&value["type"]).map(str::to_string),
    })
}

/// Every item of an aggregated list, whatever zone it is in.
fn aggregated<'a>(listing: &'a Value, field: &'a str) -> impl Iterator<Item = &'a Value> {
    listing["items"]
        .as_object()
        .into_iter()
        .flat_map(|zones| zones.values())
        .flat_map(move |zone| zone[field].as_array().into_iter().flatten())
}

impl Provider for Google {
    fn name(&self) -> &'static str {
        "google"
    }

    fn listed_name(&self, name: &str) -> String {
        vm_name(name)
    }

    fn create_instance(&self, recipe: &Recipe, spec: &InstanceSpec) -> Result<Instance> {
        if spec.cpu.is_some() || spec.command.is_some() {
            bail!("modelpnt fills caches on Runpod only: Google Cloud instances run the recipe's image");
        }
        let payload = instance_payload(self, recipe, spec)?;
        let zone = checked(&spec.data_center)?;
        let id = format!("{zone}/{}", vm_name(&spec.name));
        // A refused request or a finished operation that failed made
        // nothing. A request whose answer was lost, or an operation that
        // did not finish, may have made the VM: the caller looks for it by
        // name and records or ends it (`create_recorded`, fanout's pending
        // entries), so it is not deleted here behind their back. (OPS-003)
        // Once the insert is accepted, no later answer (the operation's
        // wait, the read back) can show that nothing was made. Even the
        // operation's own finished failure counts as nothing made only once
        // two listings, a pause apart, both work and both lack the VM
        // (`absent_twice`).
        let wanted = vm_name(&spec.name);
        self.inserted(
            &format!("VM {id}"),
            self.call("POST", &format!("/zones/{zone}/instances"), Some(&payload)),
            || self.instance(&id),
            || Ok(self.instances()?.iter().any(|vm| vm.name == wanted)),
        )
    }

    fn instance(&self, id: &str) -> Result<Instance> {
        let (zone, name) = split(id)?;
        answered_for(
            id,
            instance(
                &self.call("GET", &format!("/zones/{zone}/instances/{name}"), None)?,
                &self.ssh_user,
                self.usd_per_hr,
            )?,
        )
    }

    fn instances(&self) -> Result<Vec<Instance>> {
        self.every(&format!("/aggregated/instances?filter=labels.{LABEL}%3Dyes"))?
            .iter()
            .flat_map(|page| aggregated(page, "instances"))
            .map(|v| instance(v, &self.ssh_user, self.usd_per_hr))
            .collect()
    }

    fn act(&self, id: &str, action: Action, stop_at: Option<&str>) -> Result<Option<Instance>> {
        let (zone, name) = split(id)?;
        let at = format!("/zones/{zone}/instances/{name}");
        if matches!(action, Action::Start | Action::Restart) {
            let scheduling = self.scheduling(stop_at)?;
            if self.max_run_seconds.is_some() && matches!(action, Action::Restart) {
                // Reset keeps the original deadline. Refuse an unguarded VM
                // instead of extending its lifetime or attempting a live edit.
                let vm = self.call("GET", &at, None)?;
                let current = &vm["scheduling"];
                let seconds = &current["maxRunDuration"]["seconds"];
                let actual = seconds
                    .as_str()
                    .and_then(|s| s.parse::<u64>().ok())
                    .or_else(|| seconds.as_u64());
                let expected = scheduling["maxRunDuration"]["seconds"]
                    .as_str()
                    .and_then(|s| s.parse::<u64>().ok());
                if actual != expected
                    || current["instanceTerminationAction"] != scheduling["instanceTerminationAction"]
                    || vm["terminationTimestamp"].as_str().is_none_or(str::is_empty)
                {
                    bail!("VM runtime guard does not match. Stop the VM and start it with the configured limit");
                }
            } else if stop_at.is_some() || self.max_run_seconds.is_some() {
                self.operate("POST", &format!("{at}/setScheduling"), Some(&scheduling))?;
            }
        }
        match action {
            Action::Start => self.operate("POST", &format!("{at}/start"), None)?,
            Action::Stop => self.operate("POST", &format!("{at}/stop"), None)?,
            Action::Restart => self.operate("POST", &format!("{at}/reset"), None)?,
            Action::Terminate => {
                self.operate("DELETE", &at, None)?;
                return Ok(None);
            }
        }
        self.instance(id).map(Some)
    }

    fn set_image(&self, id: &str, image: &str) -> Result<Instance> {
        self.replace_metadata(id, &[("modelpnt-image", image.to_string())])
    }

    fn reconfigure(&self, id: &str, image: &str, env: &BTreeMap<String, String>) -> Result<Instance> {
        self.replace_metadata(
            id,
            &[("modelpnt-image", image.to_string()), ("modelpnt-env", env_lines(env))],
        )
    }

    fn exec(&self, _: &str, _: &[&str]) -> Result<String> {
        bail!("Google Cloud runs no command in a VM for modelpnt: use the tunnel, or SSH to the VM")
    }

    fn host_key(&self, id: &str) -> Result<String> {
        let (zone, name) = split(id)?;
        let attributes = self.call(
            "GET",
            &format!("/zones/{zone}/instances/{name}/getGuestAttributes?queryPath=hostkeys%2F"),
            None,
        )?;
        host_key(&attributes)
    }

    fn volumes(&self) -> Result<Vec<Volume>> {
        self.every(&format!("/aggregated/disks?filter=labels.{LABEL}%3Dyes"))?
            .iter()
            .flat_map(|page| aggregated(page, "disks"))
            .map(volume)
            .collect()
    }

    fn volume(&self, id: &str) -> Result<Volume> {
        let (zone, name) = split(id)?;
        answered_for(
            id,
            volume(&self.call("GET", &format!("/zones/{zone}/disks/{name}"), None)?)?,
        )
    }

    fn create_volume(&self, name: &str, data_center: &str, size_gb: u32, kind: &str) -> Result<Volume> {
        let zone = checked(data_center)?;
        let name = vm_name(name);
        let disk_type = if kind.eq_ignore_ascii_case("HIGH_PERFORMANCE") {
            "pd-ssd"
        } else {
            "pd-balanced"
        };
        let body = json!({"name": name, "sizeGb": size_gb.to_string(),
                          "type": format!("zones/{zone}/diskTypes/{disk_type}"), "labels": {LABEL: "yes"}});
        // A disk bills as a VM does: the same rules for what an answer
        // shows was made. (OPS-003)
        let id = format!("{zone}/{name}");
        self.inserted(
            &format!("disk {id}"),
            self.call("POST", &format!("/zones/{zone}/disks"), Some(&body)),
            || self.volume(&id),
            || Ok(self.volumes()?.iter().any(|disk| disk.id == id)),
        )
    }

    fn delete_volume(&self, id: &str) -> Result<()> {
        let (zone, name) = split(id)?;
        self.operate("DELETE", &format!("/zones/{zone}/disks/{name}"), None)
    }

    fn locations(&self) -> Result<Vec<Location>> {
        // Every page: a zone on a later page is a zone like any other.
        // (review item 7)
        let listing = self.every_listing("/aggregated/acceleratorTypes")?;
        let mut zones: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for accelerator in listing.iter().flat_map(|page| aggregated(page, "acceleratorTypes")) {
            if let (Some(zone), Some(name)) = (last(&accelerator["zone"]), accelerator["name"].as_str()) {
                zones.entry(zone.to_string()).or_default().push(name.to_string());
            }
        }
        Ok(zones
            .into_iter()
            .filter(|(_, accelerators)| accelerators.contains(&self.accelerator))
            .map(|(zone, accelerators)| Location {
                region: zone.rsplit_once('-').map_or(zone.clone(), |(r, _)| r.to_string()),
                id: zone,
                volume_types: vec!["STANDARD".into(), "HIGH_PERFORMANCE".into()],
                // Google gives no stock signal: an attempt is the only test.
                gpu_stock: accelerators.into_iter().map(|a| (a, "UNKNOWN".to_string())).collect(),
                volume_price: Vec::new(),
            })
            .collect())
    }

    fn cpu_flavors(&self) -> Result<Vec<CpuFlavor>> {
        // Caches are filled on Runpod only. (COLD-003)
        Ok(Vec::new())
    }
}

/// The ed25519 host key from the guest attributes the agent publishes.
fn host_key(attributes: &Value) -> Result<String> {
    attributes["queryValue"]["items"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|i| i["namespace"] == "hostkeys" && i["key"] == "ssh-ed25519")
        .and_then(|i| i["value"].as_str())
        .map(|key| format!("ssh-ed25519 {}", key.trim()))
        .ok_or_else(|| anyhow!("the VM has not published its SSH host key yet: wait for it to boot"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recipe;
    use std::{
        io::{BufRead, BufReader, Read, Write},
        net::TcpListener,
        sync::{Arc, Mutex},
        thread,
    };

    /// A stand-in for Compute Engine: answers from a table of routes and
    /// records each request's method, path, authorization and body.
    /// Each request seen: `METHOD PATH`, and its body.
    type Seen = Arc<Mutex<Vec<(String, String)>>>;

    pub(super) fn stand_in(routes: Vec<(&'static str, &'static str, Value)>) -> (String, Seen) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = seen.clone();
        thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut first = String::new();
                reader.read_line(&mut first).unwrap();
                let (mut length, mut auth) = (0, String::new());
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line.trim().is_empty() {
                        break;
                    }
                    let lower = line.to_ascii_lowercase();
                    if let Some(v) = lower.strip_prefix("content-length:") {
                        length = v.trim().parse().unwrap();
                    }
                    if lower.starts_with("authorization:") {
                        auth = line.trim().to_string();
                    }
                }
                let mut body = vec![0; length];
                reader.read_exact(&mut body).unwrap();
                let mut parts = first.split_whitespace();
                let (method, path) = (parts.next().unwrap().to_string(), parts.next().unwrap().to_string());
                assert_eq!(
                    auth.to_ascii_lowercase(),
                    "authorization: bearer token",
                    "every request is signed"
                );
                log.lock()
                    .unwrap()
                    .push((format!("{method} {path}"), String::from_utf8(body).unwrap()));
                let answer = routes
                    .iter()
                    .find(|(m, p, _)| *m == method && path.ends_with(p))
                    .map_or(json!({"error": {"status": "NOT_FOUND"}}), |r| r.2.clone());
                let status = if answer["error"]["status"] == "NOT_FOUND" {
                    "404 Not Found"
                } else {
                    "200 OK"
                };
                let text = answer.to_string();
                write!(
                    stream,
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
                    text.len()
                )
                .unwrap();
            }
        });
        (url, seen)
    }

    fn google(url: &str) -> Google {
        Google::new(&Settings::from_pairs(&[
            ("GOOGLE_PROJECT", "my-project"),
            ("GOOGLE_ACCESS_TOKEN", "token"),
            ("MODELPNT_GOOGLE_API", url),
            ("SSH_KEY_PATH", "/nonexistent/key"),
        ]))
        .unwrap()
    }

    fn vm() -> Value {
        json!({"name": "modelpnt-qwen4", "zone": "https://x/zones/us-central1-a", "status": "RUNNING",
               "networkInterfaces": [{"accessConfigs": [{"natIP": "203.0.113.9"}]}],
               "disks": [{"boot": true, "source": "zones/us-central1-a/disks/boot"},
                         {"boot": false, "source": "zones/us-central1-a/disks/modelpnt-cache"}],
               "metadata": {"fingerprint": "fp1", "items": [{"key": "modelpnt-image", "value": "img:1"},
                                                            {"key": "ssh-keys", "value": "modelpnt:k"}]}})
    }

    fn done() -> Value {
        json!({"name": "op1", "zone": "zones/us-central1-a", "status": "DONE"})
    }

    #[test]
    fn a_worker_vm_is_read_started_and_stopped_in_its_own_project_and_nothing_else() {
        let (url, seen) = stand_in(vec![
            (
                "GET",
                "/zones/us-east1-b/instances/build-1",
                json!({"name": "build-1", "status": "TERMINATED"}),
            ),
            (
                "POST",
                "/instances/build-1/start",
                json!({"name": "op1", "status": "RUNNING"}),
            ),
            (
                "POST",
                "/instances/build-1/stop",
                json!({"name": "op2", "status": "RUNNING"}),
            ),
        ]);
        let settings = Settings::from_pairs(&[
            ("GOOGLE_PROJECT", "default-project"),
            ("GOOGLE_ACCESS_TOKEN", "token"),
            ("MODELPNT_GOOGLE_API", &url),
            ("SSH_KEY_PATH", "/nonexistent/key"),
        ]);
        let vm = NamedVm::new(&settings, "worker-project", "us-east1-b", "build-1").unwrap();
        assert_eq!(vm.status().unwrap(), "TERMINATED");
        vm.request(Action::Start).unwrap();
        vm.request(Action::Stop).unwrap();
        assert!(vm.request(Action::Terminate).is_err());
        assert!(vm.request(Action::Restart).is_err());
        let asked: Vec<String> = seen.lock().unwrap().iter().map(|(what, _)| what.clone()).collect();
        // The worker's project, not the default one; no wait, no delete.
        assert_eq!(
            asked,
            vec![
                "GET /projects/worker-project/zones/us-east1-b/instances/build-1",
                "POST /projects/worker-project/zones/us-east1-b/instances/build-1/start",
                "POST /projects/worker-project/zones/us-east1-b/instances/build-1/stop",
            ]
        );
        for (project, zone, name) in [
            ("Bad Project", "us-east1-b", "vm"),
            ("p", "us-east1-b/../x", "vm"),
            ("p", "us-east1-b", "vm/start"),
            ("p", "", "vm"),
        ] {
            assert!(
                NamedVm::new(&settings, project, zone, name).is_err(),
                "{project} {zone} {name}"
            );
        }
        // An answer about another VM is refused.
        let (url, _) = stand_in(vec![(
            "GET",
            "/instances/mine",
            json!({"name": "other", "status": "RUNNING"}),
        )]);
        let settings = Settings::from_pairs(&[("GOOGLE_ACCESS_TOKEN", "token"), ("MODELPNT_GOOGLE_API", &url)]);
        assert!(NamedVm::new(&settings, "p", "z", "mine").unwrap().status().is_err());
    }

    #[test]
    fn runtime_guard_checks_bounds_action_and_deadline_conflicts() {
        let mut g = google("http://127.0.0.1:1");
        assert!(g.scheduling(None).unwrap().get("maxRunDuration").is_none());
        g.termination_action = Some("DELETE".into());
        assert!(g.scheduling(None).is_err());
        for invalid in ["0", "29", "604801", "1h", "-60"] {
            g.max_run_seconds = Some(invalid.into());
            assert!(g.scheduling(None).is_err());
        }
        g.max_run_seconds = Some("604800".into());
        assert_eq!(g.scheduling(None).unwrap()["instanceTerminationAction"], "DELETE");
        assert!(g.scheduling(Some("2030-01-01T00:00:00Z")).is_err());
        g.termination_action = Some("DELET".into());
        assert!(g.scheduling(None).is_err());
        g.termination_action = None;
        g.max_run_seconds = Some("30".into());
        assert_eq!(g.scheduling(None).unwrap()["instanceTerminationAction"], "STOP");
    }

    #[test]
    fn bounded_vm_schedules_before_start_and_refuses_unguarded_reset() {
        let (url, seen) = stand_in(vec![
            (
                "POST",
                "/zones/us-central1-a/instances/modelpnt-qwen4/setScheduling",
                done(),
            ),
            ("POST", "/zones/us-central1-a/instances/modelpnt-qwen4/start", done()),
            ("GET", "/zones/us-central1-a/instances/modelpnt-qwen4", vm()),
        ]);
        let g = Google::new(&Settings::from_pairs(&[
            ("GOOGLE_PROJECT", "my-project"),
            ("GOOGLE_ACCESS_TOKEN", "token"),
            ("MODELPNT_GOOGLE_API", &url),
            ("SSH_KEY_PATH", "/nonexistent/key"),
            ("GOOGLE_MAX_RUN_SECONDS", "900"),
            ("GOOGLE_TERMINATION_ACTION", "DELETE"),
        ]))
        .unwrap();
        let id = "us-central1-a/modelpnt-qwen4";
        g.act(id, Action::Start, None).unwrap();
        assert!(g.act(id, Action::Restart, None).is_err());
        let requests = seen.lock().unwrap();
        assert!(requests[0].0.ends_with("/setScheduling"));
        let body: Value = serde_json::from_str(&requests[0].1).unwrap();
        assert_eq!(body["maxRunDuration"]["seconds"], "900");
        assert_eq!(body["instanceTerminationAction"], "DELETE");
        assert!(body.get("terminationTime").is_none());
        assert!(requests[1].0.ends_with("/start"));
        assert!(!requests.iter().any(|r| r.0.ends_with("/reset")));
    }

    #[test]
    fn a_vm_is_created_with_its_gpu_disk_deadline_and_image() {
        let (url, seen) = stand_in(vec![
            ("POST", "/zones/us-central1-a/instances", done()),
            ("GET", "/zones/us-central1-a/instances/modelpnt-qwen4", vm()),
        ]);
        let g = google(&url);
        let recipe = recipe::load("qwen4-35b-a3b").unwrap();
        let spec = InstanceSpec {
            name: "qwen4".into(),
            image: "img:1".into(),
            data_center: "us-central1-a".into(),
            volume_id: "us-central1-a/modelpnt-cache".into(),
            env: BTreeMap::from([("QW_API_KEY".to_string(), "secret".to_string())]),
            stop_at: Some("2026-12-12T00:00:00Z".into()),
            registry: None,
            cpu: None,
            command: None,
        };
        let created = g.create_instance(&recipe, &spec).unwrap();
        assert_eq!(created.id, "us-central1-a/modelpnt-qwen4");
        assert_eq!(created.status, "RUNNING");
        assert_eq!(created.image.as_deref(), Some("img:1"));
        assert_eq!(created.ssh.as_ref().unwrap().host, "203.0.113.9");
        assert_eq!(
            created.mounts,
            [("us-central1-a/modelpnt-cache".to_string(), MOUNT.to_string())]
        );

        let requests = seen.lock().unwrap();
        assert_eq!(requests[0].0, "POST /projects/my-project/zones/us-central1-a/instances");
        let body: Value = serde_json::from_str(&requests[0].1).unwrap();
        assert_eq!(
            body["guestAccelerators"][0]["acceleratorType"],
            "zones/us-central1-a/acceleratorTypes/nvidia-l4"
        );
        assert_eq!(body["scheduling"]["terminationTime"], "2026-12-12T00:00:00Z");
        assert_eq!(body["disks"][0]["autoDelete"], true, "delete the boot disk with the VM");
        assert_eq!(body["disks"][1]["source"], "zones/us-central1-a/disks/modelpnt-cache");
        assert_eq!(body["disks"][1]["autoDelete"], false, "the cache outlives the VM");
        assert_eq!(body["labels"]["modelpnt"], "yes");
        let script = body["metadata"]["items"]
            .as_array()
            .unwrap()
            .iter()
            .find(|i| i["key"] == "startup-script")
            .unwrap()["value"]
            .as_str()
            .unwrap();
        assert!(script.contains("--gpus all --network host"));
        assert!(script.contains(&format!("-v {MOUNT}:{}", recipe.compute.volume_path)));
        assert!(!script.contains("secret"), "the key is not in the script");
    }

    #[test]
    fn a_stockout_is_a_capacity_refusal_so_fanout_moves_on() {
        let (url, seen) = stand_in(vec![
            (
                "POST",
                "/zones/us-east1-b/instances",
                json!({"name": "op2", "zone": "zones/us-east1-b", "status": "DONE",
                       "error": {"errors": [{"code": "ZONE_RESOURCE_POOL_EXHAUSTED",
                                             "message": "echoes QW_API_KEY=secret"}]}}),
            ),
            // Two lookups confirm the failed operation left no VM.
            (
                "GET",
                "/aggregated/instances?filter=labels.modelpnt%3Dyes",
                json!({"items": {}}),
            ),
        ]);
        let g = google(&url);
        let recipe = recipe::load("qwen4-35b-a3b").unwrap();
        let spec = InstanceSpec {
            name: "qwen4".into(),
            image: "img".into(),
            data_center: "us-east1-b".into(),
            volume_id: "us-east1-b/cache".into(),
            env: BTreeMap::new(),
            stop_at: None,
            registry: None,
            cpu: None,
            command: None,
        };
        let error = g.create_instance(&recipe, &spec).unwrap_err();
        assert!(super::super::is_capacity(&error), "{error:#}");
        assert!(!format!("{error:#}").contains("secret"), "the message is dropped");
        assert!(super::super::made_nothing(&error));
        let looked = seen
            .lock()
            .unwrap()
            .iter()
            .filter(|(r, _)| r.starts_with("GET "))
            .count();
        assert_eq!(looked, 2, "two lookups, then on to the next site");
    }

    #[test]
    fn a_vm_whose_creation_never_finishes_is_left_for_its_caller_to_find() {
        let running = json!({"name": "op3", "zone": "zones/us-east1-b", "status": "RUNNING"});
        let (url, seen) = stand_in(vec![
            ("POST", "/zones/us-east1-b/instances", running.clone()),
            ("POST", "/zones/us-east1-b/operations/op3/wait", running),
            (
                "DELETE",
                "/zones/us-east1-b/instances/modelpnt-qwen4",
                json!({"name": "op4", "zone": "zones/us-east1-b", "status": "DONE"}),
            ),
        ]);
        let g = google(&url);
        let recipe = recipe::load("qwen4-35b-a3b").unwrap();
        let spec = InstanceSpec {
            name: "modelpnt-qwen4".into(),
            image: "img".into(),
            data_center: "us-east1-b".into(),
            volume_id: "us-east1-b/cache".into(),
            env: BTreeMap::new(),
            stop_at: None,
            registry: None,
            cpu: None,
            command: None,
        };
        let error = g.create_instance(&recipe, &spec).unwrap_err();
        assert!(
            format!("{error:#}").contains("VM us-east1-b/modelpnt-qwen4 may have been made"),
            "{error:#}"
        );
        assert!(!super::super::made_nothing(&error), "so the caller looks for it");
        assert!(
            !seen.lock().unwrap().iter().any(|(r, _)| r.starts_with("DELETE")),
            "not deleted behind create_recorded's back: {:?}",
            seen.lock().unwrap()
        );
        // The name it is looked for under is the one Google lists.
        assert_eq!(g.listed_name("modelpnt-My_Qwen-1a2b3c"), "modelpnt-my-qwen-1a2b3c");
    }

    #[test]
    fn the_token_comes_only_from_a_key_command() {
        // Outside the stand-in, a token from the environment or a file is
        // refused: it would go stale within the hour.
        let error = Google::new(&Settings::from_pairs(&[
            ("GOOGLE_PROJECT", "my-project"),
            ("GOOGLE_ACCESS_TOKEN", "token"),
        ]))
        .err()
        .unwrap();
        assert!(format!("{error:#}").contains("--key-command"), "{error:#}");
        assert!(error.chain().any(|e| e.is::<crate::settings::KeyProblem>()));
    }

    #[test]
    fn lifecycle_disks_locations_and_the_host_key_go_through_the_api() {
        let (url, seen) = stand_in(vec![
            ("POST", "/instances/modelpnt-qwen4/stop", done()),
            ("POST", "/instances/modelpnt-qwen4/setMetadata", done()),
            ("POST", "/instances/modelpnt-qwen4/reset", done()),
            ("DELETE", "/zones/us-central1-a/instances/modelpnt-qwen4", done()),
            ("GET", "/zones/us-central1-a/instances/modelpnt-qwen4", vm()),
            (
                "GET",
                "getGuestAttributes?queryPath=hostkeys%2F",
                json!({"queryValue": {"items": [
                    {"namespace": "hostkeys", "key": "ssh-rsa", "value": "AAAArsa"},
                    {"namespace": "hostkeys", "key": "ssh-ed25519", "value": "AAAAC3Nza"}]}}),
            ),
            ("POST", "/zones/us-central1-a/disks", done()),
            (
                "GET",
                "/zones/us-central1-a/disks/modelpnt-qwen4-cache",
                json!({"name": "modelpnt-qwen4-cache", "zone": "zones/us-central1-a", "sizeGb": "75",
                       "type": "zones/us-central1-a/diskTypes/pd-balanced"}),
            ),
            ("DELETE", "/zones/us-central1-a/disks/modelpnt-qwen4-cache", done()),
            (
                "GET",
                "/aggregated/acceleratorTypes",
                json!({"items": {
                    "zones/us-central1-a": {"acceleratorTypes": [{"name": "nvidia-l4", "zone": "x/zones/us-central1-a"}]},
                    "zones/europe-west4-b": {"acceleratorTypes": [{"name": "nvidia-t4", "zone": "x/zones/europe-west4-b"}]},
                    "zones/asia-east1-a": {"warning": {"code": "NO_RESULTS_ON_PAGE"}}}}),
            ),
        ]);
        let g = google(&url);
        let id = "us-central1-a/modelpnt-qwen4";
        assert_eq!(g.act(id, Action::Stop, None).unwrap().unwrap().id, id);
        let moved = g.set_image(id, "img:2").unwrap();
        assert_eq!(moved.id, id);
        assert_eq!(g.act(id, Action::Terminate, None).unwrap(), None);
        assert_eq!(g.host_key(id).unwrap(), "ssh-ed25519 AAAAC3Nza");

        let disk = g.create_volume("qwen4-cache", "us-central1-a", 75, "STANDARD").unwrap();
        assert_eq!(disk.id, "us-central1-a/modelpnt-qwen4-cache");
        assert_eq!(disk.size_gb, Some(75));
        g.delete_volume(&disk.id).unwrap();

        let sites = g.locations().unwrap();
        assert_eq!(sites.len(), 1, "only zones with the configured accelerator");
        assert_eq!(
            (sites[0].id.as_str(), sites[0].region.as_str()),
            ("us-central1-a", "us-central1")
        );

        let requests = seen.lock().unwrap();
        let metadata = requests.iter().find(|r| r.0.ends_with("/setMetadata")).unwrap();
        let body: Value = serde_json::from_str(&metadata.1).unwrap();
        assert_eq!(
            body["fingerprint"], "fp1",
            "metadata is replaced against its fingerprint"
        );
        let items = body["items"].as_array().unwrap();
        assert!(items.contains(&json!({"key": "modelpnt-image", "value": "img:2"})));
        assert!(
            items.contains(&json!({"key": "ssh-keys", "value": "modelpnt:k"})),
            "other items are kept"
        );
        assert_eq!(items.len(), 2);
    }

    #[test]
    fn ids_are_checked_before_they_reach_a_path() {
        for bad in ["nozone", "us-central1-a/../x", "US/x", "a/b/c", "/x"] {
            assert!(split(bad).is_err(), "{bad}");
        }
        assert_eq!(vm_name("Qwen4_Big"), "modelpnt-qwen4-big");
        assert_eq!(
            vm_name("modelpnt-qwen4"),
            "modelpnt-qwen4",
            "the deploy's own prefix is not doubled"
        );
        let refused = refusal(
            403,
            &json!({"error": {"status": "PERMISSION_DENIED", "message": "token abc"}}),
        );
        assert_eq!(refused.code, "PERMISSION_DENIED");
        assert!(!refused.capacity);
        assert!(
            Google::new(&Settings::from_pairs(&[("GOOGLE_PROJECT", "p")])).is_err(),
            "a token is required"
        );
        assert!(
            Google::new(&Settings::from_pairs(&[
                ("GOOGLE_PROJECT", "p"),
                ("GOOGLE_ACCESS_TOKEN", "t"),
                ("MODELPNT_GOOGLE_API", "http://example.com")
            ]))
            .is_err(),
            "the token goes only to Google or this machine"
        );
    }

    #[test]
    fn a_failure_after_the_insert_was_accepted_never_means_nothing_was_made() {
        let recipe = recipe::load("qwen4-35b-a3b").unwrap();
        let spec = InstanceSpec {
            name: "modelpnt-qwen4".into(),
            image: "img".into(),
            data_center: "us-east1-b".into(),
            volume_id: "us-east1-b/cache".into(),
            env: BTreeMap::new(),
            stop_at: None,
            registry: None,
            cpu: None,
            command: None,
        };
        // The insert is accepted; waiting on its operation answers 404.
        let running = json!({"name": "op5", "zone": "zones/us-east1-b", "status": "RUNNING"});
        let (url, _) = stand_in(vec![("POST", "/zones/us-east1-b/instances", running)]);
        let error = google(&url).create_instance(&recipe, &spec).unwrap_err();
        assert!(
            !super::super::made_nothing(&error),
            "the wait failed, not the insert: {error:#}"
        );
        // The operation finished; reading the new VM back answers 404.
        let done = json!({"name": "op6", "zone": "zones/us-east1-b", "status": "DONE"});
        let (url, _) = stand_in(vec![("POST", "/zones/us-east1-b/instances", done)]);
        let error = google(&url).create_instance(&recipe, &spec).unwrap_err();
        assert!(!super::super::made_nothing(&error), "the VM was made: {error:#}");
        assert!(!super::super::is_capacity(&error));
    }

    #[test]
    fn a_failed_operation_that_left_a_vm_is_not_taken_as_nothing_made() {
        let recipe = recipe::load("qwen4-35b-a3b").unwrap();
        let spec = InstanceSpec {
            name: "modelpnt-qwen4".into(),
            image: "img".into(),
            data_center: "us-east1-b".into(),
            volume_id: "us-east1-b/cache".into(),
            env: BTreeMap::new(),
            stop_at: None,
            registry: None,
            cpu: None,
            command: None,
        };
        let failed = json!({"name": "op7", "zone": "zones/us-east1-b", "status": "DONE",
                            "error": {"errors": [{"code": "ZONE_RESOURCE_POOL_EXHAUSTED"}]}});
        let listed = json!({"items": {"zones/us-east1-b": {"instances": [
            {"name": "modelpnt-qwen4", "zone": "zones/us-east1-b", "status": "STOPPING"}]}}});
        let (url, _) = stand_in(vec![
            ("POST", "/zones/us-east1-b/instances", failed.clone()),
            ("GET", "/aggregated/instances?filter=labels.modelpnt%3Dyes", listed),
        ]);
        let error = google(&url).create_instance(&recipe, &spec).unwrap_err();
        assert!(!super::super::made_nothing(&error), "a VM is listed: {error:#}");
        assert!(!super::super::is_capacity(&error), "so fanout settles it, not skips it");
        // A lookup that cannot be read proves nothing either.
        let (url, _) = stand_in(vec![("POST", "/zones/us-east1-b/instances", failed)]);
        let error = google(&url).create_instance(&recipe, &spec).unwrap_err();
        assert!(!super::super::made_nothing(&error), "{error:#}");
    }

    /// A disk whose insert was accepted is never taken for nothing made by
    /// a later answer: a refused read back marks it may-exist, so the
    /// caller looks for it by name. A finished failure counts as nothing
    /// made only once two listings lack the disk. (OPS-003)
    #[test]
    fn a_disk_whose_insert_was_accepted_may_exist_whatever_follows() {
        let done = json!({"name": "op8", "zone": "zones/us-east1-b", "status": "DONE"});
        // Accepted and finished, then the read back is refused (404 here;
        // a 403 or 429 is the same class of answer).
        let (url, _) = stand_in(vec![("POST", "/zones/us-east1-b/disks", done)]);
        let error = google(&url)
            .create_volume("cache", "us-east1-b", 75, "STANDARD")
            .unwrap_err();
        assert!(!super::super::made_nothing(&error), "{error:#}");

        // The operation failed and a listing shows the disk: it may exist.
        let failed = json!({"name": "op9", "zone": "zones/us-east1-b", "status": "DONE",
                            "error": {"errors": [{"code": "QUOTA_EXCEEDED"}]}});
        let listed = json!({"items": {"zones/us-east1-b": {"disks": [
            {"name": "modelpnt-cache", "zone": "zones/us-east1-b", "sizeGb": "75"}]}}});
        let (url, _) = stand_in(vec![
            ("POST", "/zones/us-east1-b/disks", failed.clone()),
            ("GET", "/aggregated/disks?filter=labels.modelpnt%3Dyes", listed),
        ]);
        let error = google(&url)
            .create_volume("cache", "us-east1-b", 75, "STANDARD")
            .unwrap_err();
        assert!(!super::super::made_nothing(&error), "a disk is listed: {error:#}");

        // The operation failed and two listings lack the disk, naming only
        // another: nothing made. The route is the one the listed case
        // uses, so that case's answer was read, not a failed listing.
        let other = json!({"items": {"zones/us-east1-b": {"disks": [
            {"name": "modelpnt-other", "zone": "zones/us-east1-b", "sizeGb": "75"}]}}});
        let (url, seen) = stand_in(vec![
            ("POST", "/zones/us-east1-b/disks", failed),
            ("GET", "/aggregated/disks?filter=labels.modelpnt%3Dyes", other),
        ]);
        let error = google(&url)
            .create_volume("cache", "us-east1-b", 75, "STANDARD")
            .unwrap_err();
        assert!(super::super::made_nothing(&error), "{error:#}");
        let looked = seen
            .lock()
            .unwrap()
            .iter()
            .filter(|(r, _)| r.starts_with("GET "))
            .count();
        assert_eq!(looked, 2, "two listings before nothing made");
    }

    /// Zones on a later page of the accelerator listing are locations too.
    /// (review item 7)
    #[test]
    fn locations_are_read_from_every_page() {
        let (url, _) = stand_in(vec![
            (
                "GET",
                "/aggregated/acceleratorTypes",
                json!({"items": {"zones/us-central1-a": {"acceleratorTypes": [
                    {"name": "nvidia-l4", "zone": "x/zones/us-central1-a"}]}},
                       "nextPageToken": "t2"}),
            ),
            (
                "GET",
                "/aggregated/acceleratorTypes?pageToken=t2",
                json!({"items": {"zones/asia-east1-a": {"acceleratorTypes": [
                    {"name": "nvidia-l4", "zone": "x/zones/asia-east1-a"}]}}}),
            ),
        ]);
        let zones: Vec<String> = google(&url).locations().unwrap().into_iter().map(|l| l.id).collect();
        assert!(zones.contains(&"us-central1-a".to_string()), "{zones:?}");
        assert!(
            zones.contains(&"asia-east1-a".to_string()),
            "the second page: {zones:?}"
        );
    }

    /// The two listings are a pause apart, and absence needs both to have
    /// worked: a failed listing is never taken for an empty one. Outside
    /// tests the pause is five seconds. (OPS-003, review 6)
    #[test]
    fn absence_needs_two_working_listings_a_pause_apart() {
        use std::cell::{Cell, RefCell};
        let times = RefCell::new(Vec::new());
        let empty = || {
            times.borrow_mut().push(std::time::Instant::now());
            Ok(false)
        };
        assert!(absent_twice(&empty, Duration::from_millis(80)));
        let times = times.into_inner();
        assert_eq!(times.len(), 2);
        assert!(times[1] - times[0] >= Duration::from_millis(80), "a pause apart");
        assert_eq!(super::super::RETRY_PAUSE, Duration::from_secs(5));

        let failing = || -> Result<bool> { Err(anyhow::anyhow!("HTTP 403")) };
        assert!(
            !absent_twice(&failing, Duration::ZERO),
            "a failed listing is not an empty one"
        );
        let calls = Cell::new(0);
        let late = || {
            calls.set(calls.get() + 1);
            Ok(calls.get() == 2)
        };
        assert!(!absent_twice(&late, Duration::ZERO), "shown by the second listing");
        let flaky = || {
            calls.set(calls.get() + 1);
            if calls.get() == 4 {
                Err(anyhow::anyhow!("HTTP 503"))
            } else {
                Ok(false)
            }
        };
        assert!(!absent_twice(&flaky, Duration::ZERO), "the second listing failed");
    }

    /// A VM or disk read answered for another is refused, as on Runpod.
    /// (A17, review)
    #[test]
    fn an_answer_about_another_vm_or_disk_is_refused() {
        let (url, _) = stand_in(vec![
            (
                "GET",
                "/zones/us-east1-b/instances/modelpnt-qwen4",
                json!({"name": "modelpnt-other", "zone": "zones/us-east1-b", "status": "RUNNING"}),
            ),
            (
                "POST",
                "/zones/us-east1-b/instances/modelpnt-qwen4/start",
                json!({"name": "op9", "zone": "zones/us-east1-b", "status": "DONE"}),
            ),
            (
                "GET",
                "/zones/us-east1-b/disks/cache",
                json!({"name": "other-disk", "zone": "zones/us-east1-b", "sizeGb": "75"}),
            ),
        ]);
        let g = google(&url);
        for (what, result) in [
            ("instance", g.instance("us-east1-b/modelpnt-qwen4").map(|_| ())),
            (
                "act",
                g.act("us-east1-b/modelpnt-qwen4", Action::Start, None).map(|_| ()),
            ),
            ("volume", g.volume("us-east1-b/cache").map(|_| ())),
        ] {
            let error = format!("{:#}", result.expect_err(what));
            assert!(error.contains("answered for another resource"), "{what}: {error}");
        }
    }
}

//! Runpod Pods and network volumes, through the REST API at
//! `api.runpod.io/v2`. Ported from the Python CLI's `pod.py` and
//! `fanout.py`.

use std::time::Duration;

use anyhow::{Context, Result, anyhow, ensure};
use serde_json::{Value, json};
use ureq::Agent;

use super::{
    Action, CpuFlavor, Instance, InstanceSpec, Location, Provider, ProviderError, SshAddress, Volume, answered_for,
};
use crate::{http, recipe::Recipe, settings::Settings};

const API: &str = "https://api.runpod.io/v2";

pub struct Runpod {
    base: String,
    key: String,
    agent: Agent,
    /// The public half of the SSH key the tunnel uses, if it can be read.
    ssh_public_key: Option<String>,
}

impl Runpod {
    pub fn new(settings: &Settings) -> Result<Runpod> {
        let timeout = Duration::from_secs(30);
        let (base, agent) = match settings.get("MODELPNT_RUNPOD_API") {
            None => (API.to_string(), http::remote(timeout)),
            // A stand-in for tests: the key goes with every request, so only
            // this machine may receive it, and never through a proxy.
            Some(url) => (loopback_base(url, "MODELPNT_RUNPOD_API")?, http::loopback(timeout)),
        };
        let key_path = crate::tunnel::expand_home(settings.get_or("SSH_KEY_PATH", "~/.ssh/id_ed25519"));
        Ok(Runpod {
            base,
            key: settings.required("RUNPOD_API_KEY")?.to_string(),
            agent,
            ssh_public_key: std::fs::read_to_string(format!("{}.pub", key_path.display()))
                .ok()
                .map(|k| k.trim().to_string())
                .filter(|k| !k.is_empty()),
        })
    }

    fn call(&self, method: &str, path: &str, body: Option<&Value>) -> Result<Value> {
        let url = format!("{}{}", self.base, path);
        let auth = format!("Bearer {}", self.key);
        let result = match (method, body) {
            ("GET", _) => self.agent.get(&url).header("Authorization", &auth).call(),
            ("DELETE", _) => self.agent.delete(&url).header("Authorization", &auth).call(),
            ("PATCH", Some(body)) => self.agent.patch(&url).header("Authorization", &auth).send_json(body),
            ("POST", Some(body)) => self.agent.post(&url).header("Authorization", &auth).send_json(body),
            ("POST", None) => self.agent.post(&url).header("Authorization", &auth).send_empty(),
            _ => unreachable!("unsupported request shape"),
        };
        // A transport error's text names the URL and cause, not the key.
        let mut response = result.with_context(|| format!("cannot reach Runpod ({method} {path})"))?;
        let status = response.status().as_u16();
        let text = response.body_mut().read_to_string().unwrap_or_default();
        if !(200..300).contains(&status) {
            return Err(refusal(status, &text).into());
        }
        if text.trim().is_empty() {
            return Ok(json!({}));
        }
        serde_json::from_str(&text).map_err(|_| anyhow!("Runpod returned something that is not JSON ({method} {path})"))
    }
}

/// The safe part of an error body: a short code, and whether it was about
/// capacity. The detail is read for that and then dropped.
fn refusal(status: u16, body: &str) -> ProviderError {
    let problem: Value = serde_json::from_str(body).unwrap_or(Value::Null);
    let code = problem["code"]
        .as_str()
        .or(problem["title"].as_str())
        .unwrap_or("request rejected");
    let safe = code.len() <= 100 && code.chars().all(|c| c.is_ascii_alphanumeric() || " ._-".contains(c));
    let detail = problem["detail"]
        .as_str()
        .or(problem["error"].as_str())
        .unwrap_or(body)
        .to_ascii_lowercase();
    let capacity = [
        "no longer any instances available",
        "not enough free",
        "insufficient capacity",
        "out of stock",
        "no capacity",
        "no available capacity",
        "capacity unavailable",
        "capacity is unavailable",
        "capacity exhausted",
        "capacity is exhausted",
    ]
    .iter()
    .any(|phrase| detail.contains(phrase));
    ProviderError {
        status,
        code: if safe {
            code.to_string()
        } else {
            "request rejected".into()
        },
        capacity,
    }
}

/// The items of every page of a Runpod listing, by its cursor.
fn items_of(pages: Vec<Value>, field: &str) -> Vec<Value> {
    pages
        .iter()
        .flat_map(|page| page[field].as_array().or(page.as_array()).cloned().unwrap_or_default())
        .collect()
}

fn quote(id: &str) -> Result<&str> {
    if id.is_empty() || !id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_') {
        return Err(anyhow!("`{id}` is not a valid Runpod ID"));
    }
    Ok(id)
}

fn instance(value: &Value) -> Result<Instance> {
    let id = value["id"]
        .as_str()
        .ok_or_else(|| anyhow!("Runpod returned a Pod without an ID"))?;
    let direct = &value["ssh"]["direct"];
    let ssh = match (direct["host"].as_str(), direct["port"].as_u64()) {
        (Some(host), Some(port)) => Some(SshAddress {
            host: host.to_string(),
            port: u16::try_from(port).unwrap_or(22),
            user: direct["username"].as_str().unwrap_or("root").to_string(),
        }),
        _ => None,
    };
    let mounts = value["mounts"]["network"]
        .as_array()
        .map(|list| {
            list.iter()
                .filter_map(|m| Some((m["volumeId"].as_str()?.to_string(), m["path"].as_str()?.to_string())))
                .collect()
        })
        .unwrap_or_default();
    Ok(Instance {
        id: id.to_string(),
        name: value["name"].as_str().unwrap_or_default().to_string(),
        status: value["status"].as_str().unwrap_or("UNKNOWN").to_string(),
        data_center: value["dataCenterId"].as_str().map(str::to_string),
        image: value["image"].as_str().map(str::to_string),
        cost_per_hr: value["cost"].as_f64(),
        ssh,
        mounts,
        // Runpod reports the automatic stop it holds, null when none is
        // scheduled; every stop clears it, a restart keeps it.
        stop_at: Some(value["stopAt"].as_str().map(str::to_string)),
    })
}

fn volume(value: &Value) -> Result<Volume> {
    // Creation answers with the volume itself or wrapped in `networkVolume`.
    let value = if value["networkVolume"].is_object() {
        &value["networkVolume"]
    } else {
        value
    };
    Ok(Volume {
        id: value["id"]
            .as_str()
            .ok_or_else(|| anyhow!("Runpod returned a volume without an ID"))?
            .to_string(),
        name: value["name"].as_str().unwrap_or_default().to_string(),
        data_center: value["dataCenter"]
            .as_str()
            .or(value["dataCenterId"].as_str())
            .map(str::to_string),
        size_gb: value["size"].as_u64(),
        kind: value["type"].as_str().map(str::to_string),
    })
}

/// The create body for one Pod: one GPU type, SSH only, the model volume
/// mounted, the engine settings in its environment.
pub fn pod_payload(recipe: &Recipe, spec: &InstanceSpec) -> Value {
    let c = &recipe.compute;
    if let Some((flavor, vcpus)) = &spec.cpu {
        // A CPU Pod: no GPU, no SSH, only the volume and the command.
        // CPU Pods take network volumes but not a volume disk.
        let mut payload = json!({
            "name": spec.name, "cloud": c.cloud, "image": spec.image,
            "cpu": {"id": flavor, "vcpuCount": vcpus},
            "dataCenterIds": [spec.data_center], "disk": c.container_disk_gb,
            "mounts": {"network": [{"volumeId": spec.volume_id, "path": c.volume_path}]},
            "env": spec.env,
        });
        if let Some(command) = &spec.command {
            payload["entrypoint"] = json!(&command[..1]);
            payload["cmd"] = json!(&command[1..]);
        }
        if let Some(registry) = &spec.registry {
            payload["registry"] = json!(registry);
        }
        // The provider's own deadline: it holds even if modelpnt is gone.
        if let Some(stop_at) = &spec.stop_at {
            payload["stopAt"] = json!(stop_at);
        }
        return payload;
    }
    let mut payload = json!({
        "name": spec.name,
        "cloud": c.cloud,
        "image": spec.image,
        "gpu": {"id": c.gpu, "count": c.gpu_count, "minRamPerGpu": c.min_ram_gb, "minCudaVersion": c.min_cuda},
        "dataCenterIds": [spec.data_center],
        "disk": c.container_disk_gb,
        "mounts": {"network": [{"volumeId": spec.volume_id, "path": c.volume_path}]},
        "ports": ["22/tcp"],
        "startSsh": true,
        "env": spec.env,
    });
    if let Some(registry) = &spec.registry {
        payload["registry"] = json!(registry);
    }
    if let Some(stop_at) = &spec.stop_at {
        payload["stopAt"] = json!(stop_at);
    }
    payload
}

/// One GPU type from the catalog, as one cloud offers it for a Pod now.
/// (`GET /catalog/gpus`, https://docs.runpod.io/api-reference-v2/catalog/list-gpu-types)
#[derive(Clone, Debug, PartialEq)]
pub struct GpuType {
    /// What a create names, such as `NVIDIA GeForce RTX 4090`.
    pub id: String,
    pub name: String,
    pub vram_gb: u32,
    /// `SECURE` or `COMMUNITY`: the cloud the price and stock are for.
    pub cloud: String,
    /// USD per hour for one GPU on that cloud.
    pub usd_per_hour: f64,
    /// NONE, LOW, MEDIUM or HIGH on that cloud, or UNKNOWN.
    pub stock: String,
    /// The data centers that have it now, each with its own stock signal.
    /// The catalog names them for Secure Cloud; for Community it names none.
    pub data_centers: Vec<(String, String)>,
}

/// The catalog's NVIDIA GPU types a cloud offers, with that cloud's price.
/// A type the cloud does not have, or with no price, is left out: it could
/// not be chosen.
fn gpu_types(catalog: &Value, cloud: &str) -> Vec<GpuType> {
    let side = if cloud == "COMMUNITY" { "community" } else { "secure" };
    catalog["gpus"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|g| g[side] == true && g["manufacturer"].as_str().is_none_or(|m| m == "NVIDIA"))
        .filter_map(|g| {
            Some(GpuType {
                id: g["id"].as_str()?.to_string(),
                name: g["name"].as_str().unwrap_or_default().to_string(),
                vram_gb: u32::try_from(g["memory"].as_u64()?).ok()?,
                cloud: cloud.to_string(),
                usd_per_hour: g["price"][side].as_f64().filter(|p| p.is_finite() && *p > 0.0)?,
                stock: g["availability"].as_str().unwrap_or("UNKNOWN").to_string(),
                data_centers: g["dataCenters"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|site| {
                        let stock = site["availability"].as_str().unwrap_or("UNKNOWN");
                        let id = site["id"].as_str()?;
                        (stock != "NONE").then(|| (id.to_string(), stock.to_string()))
                    })
                    .collect(),
            })
        })
        .collect()
}

/// A Pod that runs one batch recipe and then ends itself: one GPU, SSH,
/// container disk only, no network volume and nothing in its environment.
#[derive(Clone, Debug)]
pub struct BatchPod {
    pub name: String,
    pub image: String,
    pub gpu: String,
    /// `SECURE` or `COMMUNITY`.
    pub cloud: String,
    pub disk_gb: u32,
    /// When Runpod stops the Pod by itself, whatever is running in it.
    pub stop_at: String,
    /// The container's command in exec form. When it exits, the Pod is
    /// terminated: see `batch_payload`.
    pub command: Vec<String>,
    /// The SSH public key the image's start script authorises. Public, so
    /// it may ride in the environment; it is the only thing that does.
    pub public_key: String,
    /// The only data centers the Pod may be placed in; any when empty.
    pub data_centers: Vec<String>,
    /// Ask the NVIDIA container toolkit for the driver's graphics libraries
    /// too: the image's own setting gives a container compute only, and a
    /// program that draws through Vulkan then finds no NVIDIA device.
    pub graphics: bool,
}

/// The create body for a batch Pod. `restarts` with policy NEVER and
/// `terminateOnExit` makes Runpod terminate the Pod when the command (the
/// container's PID 1) exits, so the Pod can end itself with no credential;
/// `stopAt` is Runpod's own clock for the case where the command hangs.
/// No `mounts`, and nothing in `env` but the SSH public key and, for a
/// program that draws, which driver libraries to mount: a create's
/// environment is readable in the provider's console and API, so no secret
/// may ride in it. The key is named here rather than left to the one the
/// account holds, so the Pod admits the key modelpnt will connect with.
/// (https://docs.runpod.io/pods/pod-lifecycle,
/// https://docs.runpod.io/api-reference-v2/pods/create-a-pod)
pub fn batch_payload(pod: &BatchPod) -> Value {
    let mut payload = json!({
        "name": pod.name,
        "cloud": pod.cloud,
        "image": pod.image,
        "gpu": {"id": pod.gpu, "count": 1},
        "disk": pod.disk_gb,
        "ports": ["22/tcp"],
        "startSsh": true,
        "entrypoint": &pod.command[..1],
        "cmd": &pod.command[1..],
        "env": {"PUBLIC_KEY": pod.public_key},
        "stopAt": pod.stop_at,
        "restarts": {"policy": "NEVER", "terminateOnExit": true},
    });
    // RunPod's reference calls these "preferred" in one place and what the
    // deploy "is limited to" in another, so the caller checks the answer.
    if !pod.data_centers.is_empty() {
        payload["dataCenterIds"] = json!(pod.data_centers);
    }
    if pod.graphics {
        payload["env"]["NVIDIA_DRIVER_CAPABILITIES"] = json!("all");
    }
    payload
}

impl Runpod {
    /// The GPU types one cloud offers for a single-GPU Pod, with price and
    /// stock as they are now.
    pub fn gpu_types(&self, cloud: &str) -> Result<Vec<GpuType>> {
        self.gpu_types_in(cloud, &[])
    }

    /// The same, as RunPod itself narrows it to hosts in the countries
    /// named (`countryCodes`, ISO codes); every country when none is.
    pub fn gpu_types_in(&self, cloud: &str, countries: &[String]) -> Result<Vec<GpuType>> {
        let mut path = format!("/catalog/gpus?include=AVAILABILITY&product=POD&count=1&cloud={cloud}");
        if !countries.is_empty() {
            ensure!(
                countries
                    .iter()
                    .all(|c| c.len() == 2 && c.bytes().all(|b| b.is_ascii_uppercase())),
                "country codes are two capital letters"
            );
            path.push_str(&format!("&countryCodes={}", countries.join(",")));
        }
        Ok(gpu_types(&self.call("GET", &path, None)?, cloud))
    }

    pub fn create_batch_pod(&self, pod: &BatchPod) -> Result<Instance> {
        instance(&self.call("POST", "/pods", Some(&batch_payload(pod)))?)
    }

    /// Every item of a listing, across its pages.
    fn every(&self, path: &str, field: &str) -> Result<Vec<Value>> {
        let pages = super::every_page(
            |cursor| match cursor {
                None => self.call("GET", path, None),
                Some(c) => self.call("GET", &format!("{path}?cursor={}", super::query_value(c)), None),
            },
            |page| page["pagination"]["nextCursor"].as_str().map(str::to_string),
        )?;
        Ok(items_of(pages, field))
    }
}

impl Provider for Runpod {
    fn name(&self) -> &'static str {
        "runpod"
    }

    fn create_instance(&self, recipe: &Recipe, spec: &InstanceSpec) -> Result<Instance> {
        instance(&self.call("POST", "/pods", Some(&pod_payload(recipe, spec)))?)
    }

    fn instance(&self, id: &str) -> Result<Instance> {
        answered_for(
            id,
            instance(&self.call("GET", &format!("/pods/{}", quote(id)?), None)?)?,
        )
    }

    fn instances(&self) -> Result<Vec<Instance>> {
        self.every("/pods", "pods")?.iter().map(instance).collect()
    }

    fn act(&self, id: &str, action: Action, stop_at: Option<&str>) -> Result<Option<Instance>> {
        let mut body = json!({"action": action.word()});
        if let (Some(stop_at), Action::Start | Action::Restart) = (stop_at, action) {
            body["stopAt"] = json!(stop_at);
        }
        let result = self.call("POST", &format!("/pods/{}/action", quote(id)?), Some(&body))?;
        Ok(if result["id"].is_string() {
            Some(answered_for(id, instance(&result)?)?)
        } else {
            None
        })
    }

    fn set_image(&self, id: &str, image: &str) -> Result<Instance> {
        answered_for(
            id,
            instance(&self.call(
                "PATCH",
                &format!("/pods/{}", quote(id)?),
                Some(&json!({"image": image})),
            )?)?,
        )
    }

    fn reconfigure(&self, id: &str, image: &str, env: &std::collections::BTreeMap<String, String>) -> Result<Instance> {
        let body = reconfigure_body(image, env, self.ssh_public_key.as_deref())?;
        answered_for(
            id,
            instance(&self.call("PATCH", &format!("/pods/{}", quote(id)?), Some(&body))?)?,
        )
    }

    fn exec(&self, id: &str, command: &[&str]) -> Result<String> {
        let result = self.call(
            "POST",
            &format!("/pods/{}/exec", quote(id)?),
            Some(&json!({"command": command})),
        )?;
        if result["exitCode"].as_i64() != Some(0) || result["timedOut"] == true || result["truncated"] == true {
            return Err(anyhow!(
                "the command in the Pod failed: check the Pod console and startup logs"
            ));
        }
        Ok(result["stdout"].as_str().unwrap_or_default().trim().to_string())
    }

    fn volumes(&self) -> Result<Vec<Volume>> {
        self.every("/network-volumes", "networkVolumes")?
            .iter()
            .map(volume)
            .collect()
    }

    fn volume(&self, id: &str) -> Result<Volume> {
        answered_for(
            id,
            volume(&self.call("GET", &format!("/network-volumes/{}", quote(id)?), None)?)?,
        )
    }

    fn create_volume(&self, name: &str, data_center: &str, size_gb: u32, kind: &str) -> Result<Volume> {
        let body = json!({"name": name, "dataCenter": data_center, "size": size_gb, "type": kind});
        volume(&self.call("POST", "/network-volumes", Some(&body))?)
    }

    fn delete_volume(&self, id: &str) -> Result<()> {
        self.call("DELETE", &format!("/network-volumes/{}", quote(id)?), None)
            .map(|_| ())
    }

    fn locations(&self) -> Result<Vec<Location>> {
        let catalog = self.call("GET", "/catalog/datacenters?include=GPU_AVAILABILITY", None)?;
        let sites = catalog["dataCenters"].as_array().cloned().unwrap_or_default();
        Ok(sites
            .iter()
            .filter_map(|site| {
                let strings = |v: &Value| -> Vec<String> {
                    v.as_array()
                        .map(|a| a.iter().filter_map(|s| s.as_str().map(str::to_string)).collect())
                        .unwrap_or_default()
                };
                Some(Location {
                    volume_price: ["standard", "highPerformance"]
                        .iter()
                        .filter_map(|k| {
                            let price = site["networkVolumePrice"][format!("{k}PerGbMonth")].as_f64()?;
                            let kind = if *k == "standard" {
                                "STANDARD"
                            } else {
                                "HIGH_PERFORMANCE"
                            };
                            Some((kind.to_string(), price))
                        })
                        .collect(),
                    id: site["id"].as_str()?.to_string(),
                    region: site["region"].as_str().unwrap_or("UNKNOWN").to_string(),
                    volume_types: strings(&site["networkVolumeTypes"]),
                    gpu_stock: site["gpuAvailability"]
                        .as_array()
                        .map(|a| {
                            a.iter()
                                .filter_map(|g| {
                                    Some((g["id"].as_str()?.to_string(), g["availability"].as_str()?.to_string()))
                                })
                                .collect()
                        })
                        .unwrap_or_default(),
                })
            })
            .collect())
    }

    fn cpu_flavors(&self) -> Result<Vec<CpuFlavor>> {
        let catalog = self.call("GET", "/catalog/cpus?include=AVAILABILITY&product=POD", None)?;
        Ok(cpu_flavors(&catalog))
    }
}

/// A PATCH that changes the image and environment. Runpod replaces the
/// whole environment with the one sent, and it adds PUBLIC_KEY only when it
/// creates a Pod; the recipe images stop at once without it, so the Pod
/// never comes back. It is sent again here, from the key the tunnel uses,
/// and the change is refused rather than sent without it.
fn reconfigure_body(
    image: &str,
    env: &std::collections::BTreeMap<String, String>,
    public_key: Option<&str>,
) -> Result<Value> {
    let mut env = env.clone();
    if !env.contains_key("PUBLIC_KEY") {
        let key = public_key.ok_or_else(|| {
            anyhow::Error::new(crate::settings::KeyProblem(
                "cannot change the Pod's settings without the SSH public key (SSH_KEY_PATH plus .pub): it would not restart"
                    .into(),
            ))
        })?;
        env.insert("PUBLIC_KEY".into(), key.to_string());
    }
    Ok(json!({"image": image, "env": env}))
}

/// CPU flavors from the catalog: the flavor ID, its vCPU range, the
/// Secure Cloud price per vCPU, and the data centers that have it now.
fn cpu_flavors(catalog: &Value) -> Vec<CpuFlavor> {
    catalog["cpus"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|c| {
            Some(CpuFlavor {
                id: c["id"].as_str()?.to_string(),
                min_vcpus: c["vcpu"]["min"].as_u64().unwrap_or(2) as u32,
                max_vcpus: c["vcpu"]["max"].as_u64().unwrap_or(2) as u32,
                price_per_vcpu: c["price"]["securePerVcpu"].as_f64(),
                data_centers: c["dataCenters"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter(|d| d["availability"].as_str().is_some_and(|a| a != "NONE"))
                    .filter_map(|d| d["id"].as_str().map(str::to_string))
                    .collect(),
            })
        })
        .collect()
}

/// The override URL, if it names this machine: `http(s)://` then
/// `127.0.0.1`, `localhost` or `[::1]`, an optional port and path, and no
/// user part that could hide another host. (IFACE-013, SAFE-001)
/// A stand-in API's base URL, refused unless it is this machine. `var`
/// names the setting, for the error.
pub(crate) fn loopback_base(url: &str, var: &str) -> Result<String> {
    let refuse = || {
        anyhow!(
            "{var} must name this machine (http://127.0.0.1:PORT, localhost or [::1]): \
             the provider key is sent with every request"
        )
    };
    let rest = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))
        .ok_or_else(refuse)?;
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    if authority.contains('@') {
        return Err(refuse());
    }
    // Split the host from what follows it, which must be nothing or `:PORT`.
    let (host, after) = match authority.strip_prefix('[') {
        Some(v6) => {
            let (inside, after) = v6.split_once(']').ok_or_else(refuse)?;
            (format!("[{inside}]"), after)
        }
        None => {
            let end = authority.find(':').unwrap_or(authority.len());
            (authority[..end].to_ascii_lowercase(), &authority[end..])
        }
    };
    let port_ok = after.is_empty() || after.strip_prefix(':').is_some_and(|p| p.parse::<u16>().is_ok());
    if !["127.0.0.1", "localhost", "[::1]"].contains(&host.as_str()) || !port_ok {
        return Err(refuse());
    }
    Ok(url.trim_end_matches('/').to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_api_override_must_name_this_machine() {
        for good in [
            "http://127.0.0.1:5000",
            "http://localhost:5000/",
            "https://[::1]:8443/v2",
        ] {
            assert!(loopback_base(good, "V").is_ok(), "{good}");
        }
        for bad in [
            "https://api.example.com/v2",
            "http://127.0.0.1@example.com/",
            "http://127.0.0.1.example.com:80",
            "http://localhost:80@example.com",
            "http://example.com/127.0.0.1",
            "ftp://127.0.0.1",
            "http://127.0.0.1:notaport",
            "http://[::1].example.com",
        ] {
            assert!(loopback_base(bad, "V").is_err(), "{bad}");
        }
    }

    #[test]
    fn refusals_keep_a_safe_code_and_spot_capacity() {
        let e = refusal(
            400,
            r#"{"code":"bad_request","detail":"There are no longer any instances available"}"#,
        );
        assert_eq!((e.status, e.code.as_str(), e.capacity), (400, "bad_request", true));
        let e = refusal(400, r#"{"code":"QW_API_KEY=supersecret!","detail":"x"}"#);
        assert_eq!(e.code, "request rejected");
        assert!(!e.to_string().contains("supersecret"));
        assert!(!refusal(500, "oops").capacity);
    }

    #[test]
    fn pods_and_volumes_are_read_from_either_shape() {
        let pod = instance(&json!({
            "id": "p1", "status": "RUNNING", "dataCenterId": "EUR-NO-1", "cost": 0.89,
            "ssh": {"direct": {"host": "1.2.3.4", "port": 40022, "username": "root"}},
            "mounts": {"network": [{"volumeId": "v1", "path": "/runpod-volume"}]}
        }))
        .unwrap();
        assert_eq!(pod.ssh.unwrap().port, 40022);
        assert_eq!(pod.mounts, [("v1".to_string(), "/runpod-volume".to_string())]);
        assert_eq!(
            volume(&json!({"networkVolume": {"id": "v2", "dataCenter": "US-KS-2"}}))
                .unwrap()
                .id,
            "v2"
        );
        assert_eq!(volume(&json!({"id": "v3"})).unwrap().id, "v3");
    }

    #[test]
    fn ids_are_checked_before_they_reach_a_url() {
        assert!(quote("abc-123").is_ok());
        assert!(quote("../pods").is_err());
        assert!(quote("").is_err());
    }

    #[test]
    fn the_pod_payload_matches_the_python_cli() {
        let recipe = crate::recipe::load("qwen4-35b-a3b").unwrap();
        let spec = InstanceSpec {
            name: "modelpnt-qwen4".into(),
            image: recipe.runtimes[0].image.clone(),
            data_center: "EUR-NO-1".into(),
            volume_id: "v1".into(),
            env: [("QW_KV".to_string(), "k8v8".to_string())].into(),
            stop_at: None,
            registry: None,
            cpu: None,
            command: None,
        };
        let payload = pod_payload(&recipe, &spec);
        assert_eq!(payload["cloud"], "SECURE");
        assert_eq!(payload["gpu"]["minCudaVersion"], "13.0");
        assert_eq!(payload["mounts"]["network"][0]["path"], "/runpod-volume");
        assert_eq!(payload["ports"], json!(["22/tcp"]));
        assert!(payload.get("stopAt").is_none());

        // A CPU Pod to fill a cache: no GPU, no SSH, the command replaced.
        let cpu = InstanceSpec {
            cpu: Some(("cpu3c".into(), 4)),
            command: Some(vec!["/bin/bash".into(), "-c".into(), "fill".into()]),
            stop_at: Some("2026-12-12T05:00:00Z".into()),
            ..spec
        };
        let payload = pod_payload(&recipe, &cpu);
        assert!(payload.get("gpu").is_none() && payload.get("ports").is_none());
        assert_eq!(payload["cpu"], json!({"id": "cpu3c", "vcpuCount": 4}));
        assert_eq!(payload["entrypoint"], json!(["/bin/bash"]));
        assert_eq!(payload["cmd"], json!(["-c", "fill"]));
        assert_eq!(payload["mounts"]["network"][0]["volumeId"], "v1");
        assert_eq!(
            payload["stopAt"], "2026-12-12T05:00:00Z",
            "the provider ends it even if modelpnt is gone"
        );
    }

    #[test]
    fn gpu_types_are_read_for_one_cloud_with_its_price_and_stock() {
        let catalog = json!({"gpus": [
            {"id": "NVIDIA GeForce RTX 4090", "name": "RTX 4090", "manufacturer": "NVIDIA", "memory": 24,
             "secure": true, "community": true, "price": {"secure": 0.44, "community": 0.31},
             "availability": "HIGH", "dataCenters": [
                {"id": "US-KS-2", "name": "US Kansas 2", "availability": "HIGH"},
                {"id": "EU-RO-1", "availability": "NONE"}, {"name": "no id"}]},
            {"id": "NVIDIA A40", "name": "A40", "manufacturer": "NVIDIA", "memory": 48,
             "secure": true, "community": false, "price": {"secure": 0.4, "community": 0.0}},
            {"id": "AMD X", "name": "X", "manufacturer": "AMD", "memory": 64,
             "secure": true, "community": true, "price": {"secure": 0.1, "community": 0.1}},
            {"name": "no id", "secure": true, "community": true}
        ]});
        let community = gpu_types(&catalog, "COMMUNITY");
        assert_eq!(community.len(), 1);
        assert_eq!(
            (
                community[0].id.as_str(),
                community[0].vram_gb,
                community[0].usd_per_hour
            ),
            ("NVIDIA GeForce RTX 4090", 24, 0.31)
        );
        assert_eq!(community[0].stock, "HIGH");
        assert_eq!(community[0].data_centers, [("US-KS-2".to_string(), "HIGH".to_string())]);
        let secure = gpu_types(&catalog, "SECURE");
        assert_eq!(secure.len(), 2);
        assert_eq!(
            (secure[1].id.as_str(), secure[1].stock.as_str()),
            ("NVIDIA A40", "UNKNOWN")
        );
        assert!(secure[1].data_centers.is_empty());
    }

    #[test]
    fn a_batch_pod_ends_itself_and_carries_only_a_public_key_and_no_volume() {
        let pod = BatchPod {
            name: "modelpnt-batch-demo".into(),
            image: "runpod/pytorch:tag".into(),
            gpu: "NVIDIA GeForce RTX 4090".into(),
            cloud: "COMMUNITY".into(),
            disk_gb: 80,
            stop_at: "2026-12-18T12:00:00Z".into(),
            command: vec!["/bin/bash".into(), "-c".into(), "wait".into()],
            public_key: "ssh-ed25519 AAAA".into(),
            data_centers: Vec::new(),
            graphics: false,
        };
        let payload = batch_payload(&pod);
        let drawing = batch_payload(&BatchPod {
            graphics: true,
            ..pod.clone()
        });
        assert_eq!(
            drawing["env"],
            json!({"PUBLIC_KEY": "ssh-ed25519 AAAA", "NVIDIA_DRIVER_CAPABILITIES": "all"})
        );
        let placed = batch_payload(&BatchPod {
            data_centers: vec!["US-TX-3".into(), "US-IL-1".into()],
            ..pod
        });
        assert_eq!(placed["dataCenterIds"], json!(["US-TX-3", "US-IL-1"]));
        assert_eq!(payload["env"], json!({"PUBLIC_KEY": "ssh-ed25519 AAAA"}));
        assert_eq!(payload["restarts"], json!({"policy": "NEVER", "terminateOnExit": true}));
        assert_eq!(payload["stopAt"], "2026-12-18T12:00:00Z");
        assert_eq!(payload["gpu"], json!({"id": "NVIDIA GeForce RTX 4090", "count": 1}));
        assert_eq!(payload["entrypoint"], json!(["/bin/bash"]));
        assert_eq!(payload["cmd"], json!(["-c", "wait"]));
        assert_eq!((&payload["disk"], &payload["cloud"]), (&json!(80), &json!("COMMUNITY")));
        for absent in ["mounts", "dataCenterIds", "registry"] {
            assert!(payload.get(absent).is_none(), "{absent}");
        }
    }

    #[test]
    fn a_settings_change_keeps_the_ssh_key_the_image_needs() {
        let env = std::collections::BTreeMap::from([("QW_KV".to_string(), "k8v4".to_string())]);
        let body = reconfigure_body("img", &env, Some("ssh-ed25519 AAAA me")).unwrap();
        assert_eq!(body["env"]["PUBLIC_KEY"], "ssh-ed25519 AAAA me");
        assert_eq!(body["env"]["QW_KV"], "k8v4");
        assert!(
            reconfigure_body("img", &env, None).is_err(),
            "without the key the change is refused, not sent"
        );
    }

    #[test]
    fn cpu_flavors_and_volume_prices_are_read_from_the_catalog() {
        let catalog = json!({"cpus": [
            {"id": "cpu3c", "vcpu": {"min": 2, "max": 32}, "price": {"securePerVcpu": 0.03},
             "dataCenters": [{"id": "EU-RO-1", "availability": "HIGH"}, {"id": "US-KS-2", "availability": "NONE"}]},
            {"name": "no id"}
        ]});
        let flavors = cpu_flavors(&catalog);
        assert_eq!(flavors.len(), 1);
        assert_eq!(flavors[0].data_centers, ["EU-RO-1"]);
        assert_eq!(flavors[0].price_per_vcpu, Some(0.03));
    }

    /// Every answer about a named Pod or volume passes the one check: an
    /// answer about another is refused, whichever call it came from.
    /// (A17, review)
    #[test]
    fn an_answer_about_another_resource_is_refused_from_every_call() {
        let other = json!({"id": "other", "name": "someone-else", "status": "RUNNING"});
        let other_volume = json!({"id": "vol-other", "name": "x", "dataCenterId": "EU-RO-1", "size": 75});
        let (api, _) = crate::fanout::stand_in::serve(move |method, path, _| match (method, path) {
            ("GET" | "PATCH", "/pods/pod7") | ("POST", "/pods/pod7/action") => (200, other.clone()),
            ("GET", "/network-volumes/vol7") => (200, other_volume.clone()),
            _ => (404, json!({"code": "not_found"})),
        });
        // A key of the test's own, never the person's ~/.ssh.
        let key = crate::folders::sandbox().unwrap().join("id_answer_test");
        std::fs::write(key.with_extension("pub"), "ssh-ed25519 AAAA test").unwrap();
        let runpod = Runpod::new(&Settings::from_pairs(&[
            ("RUNPOD_API_KEY", "rpa_test"),
            ("MODELPNT_RUNPOD_API", &api),
            ("SSH_KEY_PATH", &key.to_string_lossy()),
        ]))
        .unwrap();
        let refused = |what: &str, result: Result<()>| {
            let error = format!("{:#}", result.expect_err(what));
            assert!(error.contains("answered for another resource"), "{what}: {error}");
        };
        refused("instance", runpod.instance("pod7").map(|_| ()));
        refused("act", runpod.act("pod7", Action::Start, None).map(|_| ()));
        refused("set_image", runpod.set_image("pod7", "image").map(|_| ()));
        refused(
            "reconfigure",
            runpod.reconfigure("pod7", "image", &Default::default()).map(|_| ()),
        );
        refused("volume", runpod.volume("vol7").map(|_| ()));
    }
}

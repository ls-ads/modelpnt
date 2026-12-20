//! Exec hosts: a worker profile for heavy commands sent by an agent that
//! stays on the person's machine. (docs/exec-hosts.md)
//!
//! The agent and every credential it uses stay here. A host only ever
//! receives the working tree's files, a command line and its own bucket
//! access; it sends back a log, an exit code and named output folders.
//!
//! Files travel through the worker's bucket, content-addressed, so a small
//! edit costs one upload per changed file: `sync/files/<sha256>`, at the top
//! of the bucket, holds each file's bytes once for every exec host the
//! bucket serves, and `sync/trees/<sha256>.json`, under the host's own
//! prefix, lists a tree as path, hash, size and executable bit. A local
//! cache keyed by path, size and modification time spares hashing files
//! that did not change, and remembers which hashes the bucket holds. What
//! the bucket may lack is asked about in one listing (or a few parallel
//! questions) and sent `storage::PARALLEL` files at a time. The runner
//! applies only what differs from the last tree it applied, so build caches
//! on the host stay warm.
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::{
    ledger, snapshot,
    storage::{self, Store},
};

/// The profile's name in a worker's record and the VM's metadata.
pub const PROFILE: &str = "exec-host";
/// The one recipe that carries a command line, accepted only by a runner
/// on a VM provisioned with this profile.
pub const RECIPE: &str = "run-command";
/// 8 vCPUs and 32 GB, as a trial host had: a game's first debug build took
/// under ten minutes and a 300-frame lavapipe capture about 75 s. Eight
/// vCPUs also leave room in a small default quota beside other workers.
pub const DEFAULT_MACHINE_TYPE: &str = "c2d-standard-8";
/// c2d-standard-8 on demand, $0.363192 an hour on Compute Engine's
/// compute-optimized price page, rounded up to a cent. Other regions and
/// machine types need their own figure.
pub const DEFAULT_HOURLY_CENTS: i64 = 37;
/// The data disk at /work. With the 30 GB boot disk this is the 120 GB of
/// pd-balanced a trial used (a debug target folder of 9 GB, Blender, a
/// few GB of untracked data, with room), and it counts against a region's
/// SSD_TOTAL_GB quota, often 500 GB.
pub const DEFAULT_DISK_GB: i64 = 90;
pub const BOOT_DISK_GB: i64 = 30;
/// The network tag every exec host carries.
pub const NETWORK_TAG: &str = "modelpnt-exec-host";
pub const DEFAULT_LIFETIME_DAYS: i64 = 14;
pub const MOST_LIFETIME_DAYS: i64 = 90;
/// The one startup script every worker boots with; the profile's toolset
/// is a section of it, chosen by the `mp-profile` metadata attribute.
pub const STARTUP_SCRIPT: &str = include_str!("../recipes/rust-worker/startup.sh");
/// The runner and the scripts it pins, uploaded beside each other where
/// the startup script fetches them, so a new host runs this build's runner.
pub const RUNNER_FILES: [(&str, &str); 3] = [
    ("runner.py", include_str!("../recipes/rust-worker/runner.py")),
    ("render_glb.py", include_str!("../recipes/rust-worker/render_glb.py")),
    (
        "decimate_glb.py",
        include_str!("../recipes/rust-worker/decimate_glb.py"),
    ),
];
const IMAGE: &str = "projects/debian-cloud/global/images/family/debian-12";
/// What the VM's own account may do: read and write the bucket, nothing else.
const STORAGE_SCOPE: &str = "https://www.googleapis.com/auth/devstorage.read_write";
/// Arguments in one command, and the longest one.
const MOST_ARGS: usize = 64;
const MOST_ARG_CHARS: usize = 4096;
const MOST_OUTPUTS: usize = 16;
/// The most entries an outputs list may name, as the runner caps it.
const MOST_OUTPUT_FILES: usize = 20_000;
/// The manifest field, and its one value, that tells a runner the synced
/// files are in the bucket's shared `sync/files`, not under its prefix. A
/// runner from before the shared folder refuses a manifest that has it,
/// with `unknown manifest field 'files_at'`, so it never looks in the
/// wrong place. Its outputs listing says the same of the outputs.
pub const FILES_AT: &str = "files_at";
pub const FILES_AT_BUCKET: &str = "bucket";
/// How an old runner's refusal of the field begins.
pub const OLD_RUNNER: &str = "unknown manifest field 'files_at'";
/// Up to this many unknown hashes are asked about one by one, in
/// parallel; more are looked up in a listing of the shared folder, a
/// thousand names a request.
const MOST_ASKED: usize = 32;

// ---- the profile

/// A label value as Compute Engine allows it: lowercase letters, digits,
/// `-` and `_`, starting with a letter, at most 63.
fn label_value(s: &str) -> bool {
    (1..=63).contains(&s.len())
        && s.as_bytes()[0].is_ascii_lowercase()
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"-_".contains(&b))
}

/// What every exec host records, whether modelpnt made it or adopted it:
/// who it is for, what it is for, when it must be gone and who removes it.
pub fn profile(args: &Value, created: bool, now: f64) -> Result<Value> {
    let owner = args["owner"].as_str().unwrap_or_default();
    let purpose = args["purpose"].as_str().unwrap_or_default();
    ensure!(
        label_value(owner) && label_value(purpose),
        "an exec host records `owner` and `purpose`, each 1 to 63 lowercase letters, digits, - and _, \
         starting with a letter: they become the VM's labels"
    );
    let subnetwork = args["subnetwork"].as_str();
    ensure!(
        subnetwork.is_none_or(|s| {
            (1..=63).contains(&s.len())
                && s.as_bytes()[0].is_ascii_lowercase()
                && s.bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        }),
        "`subnetwork` is the name of a subnetwork in the zone's region"
    );
    let days = args["lifetime_days"].as_i64().unwrap_or(DEFAULT_LIFETIME_DAYS);
    ensure!(
        (1..=MOST_LIFETIME_DAYS).contains(&days),
        "`lifetime_days` is 1 to {MOST_LIFETIME_DAYS}"
    );
    let delete_at = ledger::rfc3339(now + days as f64 * 86_400.0);
    // A VM modelpnt made is deleted by Compute Engine itself at the date,
    // with its disks; one the person made is theirs to remove.
    let cleanup = if created { "deleted-at-date" } else { "person-removes" };
    Ok(
        json!({"kind": PROFILE, "owner": owner, "purpose": purpose, "lifetime_days": days,
              "delete_at": delete_at, "cleanup": cleanup, "created": created,
              "disk_gb": args["disk_gb"].as_i64().unwrap_or(DEFAULT_DISK_GB), "subnetwork": subnetwork}),
    )
}

/// The instance insert for a new exec host. Only bucket names, the
/// profile's words and the startup script go into its metadata: nothing
/// secret, and no SSH key, since nothing ever connects to it.
pub fn payload(worker: &ledger::Worker, service_account: &str, profile: &Value) -> Result<Value> {
    let zone = &worker.zone;
    let disk_gb = profile["disk_gb"].as_i64().unwrap_or(DEFAULT_DISK_GB);
    ensure!((50..=4000).contains(&disk_gb), "`disk_gb` is 50 to 4000");
    ensure!(
        service_account.ends_with(".iam.gserviceaccount.com")
            && service_account.len() <= 120
            && service_account
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"-.@".contains(&b)),
        "`service_account` is the email of the account the VM runs as, one that can read and write only \
         the bucket"
    );
    let delete_at = profile["delete_at"]
        .as_str()
        .context("the profile has no delete date")?;
    let day = &delete_at[..10];
    let item = |key: &str, value: String| json!({"key": key, "value": value});
    // An external address for apt, rustup, crates.io and Blender's download
    // host. No firewall rule is added and no port is opened: the host is
    // reached only through the bucket. A project without the default
    // network names a subnetwork of the zone's region.
    let nat = json!([{"type": "ONE_TO_ONE_NAT", "name": "External NAT"}]);
    let network = match profile["subnetwork"].as_str() {
        Some(name) => {
            let region = zone.rsplit_once('-').map(|(r, _)| r).unwrap_or(zone);
            json!({"subnetwork": format!("regions/{region}/subnetworks/{name}"), "accessConfigs": nat})
        }
        None => json!({"network": "global/networks/default", "accessConfigs": nat}),
    };
    Ok(json!({
        "name": worker.instance,
        "machineType": format!("zones/{zone}/machineTypes/{}", worker.machine_type),
        "scheduling": {
            // Compute Engine deletes the VM at the date even if modelpnt is
            // never run again; idle power-off keeps it cheap until then.
            "terminationTime": delete_at,
            "instanceTerminationAction": "DELETE",
            "automaticRestart": true,
            "onHostMaintenance": "MIGRATE",
        },
        "disks": [
            {"boot": true, "autoDelete": true, "initializeParams": {
                "sourceImage": IMAGE, "diskSizeGb": BOOT_DISK_GB.to_string(),
                "diskType": format!("zones/{zone}/diskTypes/pd-balanced")}},
            // Deleted with the VM: the cleanup policy leaves nothing billing.
            {"boot": false, "autoDelete": true, "deviceName": "mp-work", "initializeParams": {
                "diskName": format!("{}-work", worker.instance), "diskSizeGb": disk_gb.to_string(),
                "diskType": format!("zones/{zone}/diskTypes/pd-balanced")}},
        ],
        "networkInterfaces": [network],
        // Opens nothing: the host is reached only through the bucket. A
        // person who wants a shell for a look can aim an SSH-through-IAP
        // firewall rule at this tag alone. (docs/exec-hosts.md)
        "tags": {"items": [NETWORK_TAG]},
        "serviceAccounts": [{"email": service_account, "scopes": [STORAGE_SCOPE]}],
        "labels": {
            "managed-by": "modelpnt", "modelpnt-profile": PROFILE,
            "owner": profile["owner"], "purpose": profile["purpose"],
            "delete-after": day, "cleanup": profile["cleanup"].as_str().unwrap_or_default().replace('-', "_"),
        },
        "metadata": {"items": [
            item("mp-bucket", worker.bucket.clone()),
            item("mp-prefix", worker.prefix.clone()),
            item("mp-worker", worker.name.clone()),
            item("mp-idle-shutdown-s", worker.idle_shutdown_s.to_string()),
            item("mp-profile", PROFILE.to_string()),
            // The startup script refuses a fetched runner that is not this one.
            item("mp-runner-sha256", runner_sha256()),
            // Nothing logs in: no project-wide key is admitted either.
            item("block-project-ssh-keys", "TRUE".into()),
            item("startup-script", STARTUP_SCRIPT.to_string()),
        ]},
    }))
}

/// The vCPUs of a predefined or custom machine type: the number after
/// `standard`, `highcpu`, `highmem` or `custom`, as in `c2d-standard-8` or
/// `n2d-custom-8-32768`. None for a name that does not say.
pub fn vcpus(machine_type: &str) -> Option<i64> {
    let parts: Vec<&str> = machine_type.split('-').collect();
    let at = parts
        .iter()
        .position(|p| ["standard", "highcpu", "highmem", "custom"].contains(p))?;
    parts.get(at + 1)?.parse().ok().filter(|n| *n > 0)
}

/// The regional quota a machine type's vCPUs count against: a family with
/// its own (N2D_CPUS, C2D_CPUS, ...) when the region lists one, else CPUS.
fn cpu_metric(machine_type: &str, regional: &Value) -> String {
    let family = machine_type.split('-').next().unwrap_or_default().to_ascii_uppercase();
    let own = format!("{family}_CPUS");
    if regional.get(&own).is_some() {
        own
    } else {
        "CPUS".to_string()
    }
}

/// Whether a host fits in its project's quotas before it is created
/// (`disk_gb` > 0: its pd-balanced disks count against SSD_TOTAL_GB) or
/// started (`disk_gb` 0: its disks already exist). A refusal names the
/// quota, what is free, the recorded workers that use the same vCPUs and
/// what to do, so nothing is created or started only to fail half way.
/// A quota Google does not list is reported as unknown, not as room.
pub fn room(quota: &Value, machine_type: &str, disk_gb: i64, neighbours: &[ledger::Worker]) -> Result<Value> {
    let need = vcpus(machine_type)
        .with_context(|| format!("cannot tell how many vCPUs `{machine_type}` has, so its quota cannot be checked"))?;
    let region = quota["region"].as_str().unwrap_or("the region");
    let mut wanted = vec![
        ("global", "CPUS_ALL_REGIONS".to_string(), need),
        ("regional", cpu_metric(machine_type, &quota["regional"]), need),
    ];
    if disk_gb > 0 {
        wanted.push(("regional", "SSD_TOTAL_GB".to_string(), disk_gb + BOOT_DISK_GB));
    }
    let mut checked = serde_json::Map::new();
    let mut unknown = Vec::new();
    for (scope, metric, need) in wanted {
        let Some(free) = quota[scope][&metric]["remaining"].as_f64() else {
            unknown.push(metric);
            continue;
        };
        let limit = quota[scope][&metric]["limit"].as_f64().unwrap_or_default();
        if free < need as f64 {
            let what = if metric.ends_with("_GB") { "GB" } else { "vCPUs" };
            let others: Vec<String> = neighbours
                .iter()
                .map(|w| match vcpus(&w.machine_type) {
                    Some(n) => format!("{} ({}, {n} vCPUs)", w.name, w.machine_type),
                    None => format!("{} ({})", w.name, w.machine_type),
                })
                .collect();
            let using = if others.is_empty() {
                String::new()
            } else {
                format!(" Recorded workers in this project and region: {}.", others.join(", "))
            };
            let fix = if what == "GB" {
                format!(
                    "Choose a smaller `disk_gb`, delete a disk you no longer need, or ask for more {metric}                      in the console's Quotas page."
                )
            } else {
                format!(
                    "Stop a VM that uses them (`worker stop NAME --yes`), or ask for more {metric} in the                      console's Quotas page."
                )
            };
            bail!(
                "no room in {region}: this host needs {need} {what} of {metric}, and {free} of {limit} are free.                  {fix}{using}"
            );
        }
        checked.insert(metric, json!({"need": need, "free": free, "limit": limit}));
    }
    Ok(json!({"region": region, "checked": checked, "unknown": unknown}))
}

/// This build's runner's SHA-256: the pin a host's `mp-runner-sha256`
/// metadata holds, which its startup script checks the fetched runner by.
pub fn runner_sha256() -> String {
    format!("{:x}", Sha256::digest(RUNNER_FILES[0].1.as_bytes()))
}

/// Put this build's runner and its scripts where a new host fetches them.
/// The bucket is the person's: anything already there under these names
/// is replaced, as an update of the runner would.
pub fn upload_runner(store: &dyn Store) -> Result<()> {
    for (name, text) in RUNNER_FILES {
        store.put(&format!("runner/{name}"), text.as_bytes(), false)?;
    }
    Ok(())
}

/// Whether a host is past the date it should have been deleted by.
pub fn overdue(profile: &Value, now: f64) -> bool {
    profile["delete_at"]
        .as_str()
        .is_some_and(|at| at < ledger::rfc3339(now).as_str())
}

// ---- a command and its outputs

/// One argument of a command: printable, no line breaks, not too long.
fn argument(s: &str) -> bool {
    (1..=MOST_ARG_CHARS).contains(&s.chars().count()) && !s.chars().any(char::is_control)
}

/// A relative path under the tree: plain parts, no `..`, nothing hidden at
/// the top, the separators forward slashes.
pub fn relative_path(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 400
        && !s.starts_with('/')
        && !s.contains('\\')
        && s.split('/').all(|part| {
            !part.is_empty()
                && part != "."
                && part != ".."
                && !part.contains(':')
                && !part.chars().any(char::is_control)
        })
}

/// The platform every exec host is today: the runner reports its own, and refuses a
/// run that asks for another.
pub const PLATFORM: &str = "linux-x86_64";

/// The Blender versions this build's runner installs, each pinned there by
/// its archive's SHA-256, as (version, sha256). They are read from the
/// runner's own table (`BLENDER_VERSIONS` in runner.py, one entry a line),
/// so the list modelpnt checks a run against is the list the host has:
/// there is no second copy to fall out of step.
pub fn blender_pins() -> Vec<(&'static str, &'static str)> {
    RUNNER_FILES[0]
        .1
        .lines()
        .skip_while(|line| *line != "BLENDER_VERSIONS = {")
        .skip(1)
        .take_while(|line| line.trim() != "}")
        .filter_map(|line| {
            let mut quoted = line.split('"').skip(1).step_by(2);
            let (version, sha) = (quoted.next()?, quoted.next()?);
            (blender_version(version) && sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit()))
                .then_some((version, sha))
        })
        .collect()
}

/// The versions alone, in the runner's order.
pub fn blender_versions() -> Vec<&'static str> {
    blender_pins().into_iter().map(|(version, _)| version).collect()
}

/// The version a command gets when it names none: `BLENDER_DEFAULT` in runner.py.
pub fn blender_default() -> Option<&'static str> {
    let line = RUNNER_FILES[0]
        .1
        .lines()
        .find(|l| l.starts_with("BLENDER_DEFAULT = \""))?;
    line.split('"').nth(1).filter(|v| blender_version(v))
}

/// A release number such as 4.5.18: three whole numbers.
fn blender_version(s: &str) -> bool {
    let parts: Vec<&str> = s.split('.').collect();
    parts.len() == 3
        && parts
            .iter()
            .all(|p| (1..=4).contains(&p.len()) && p.bytes().all(|b| b.is_ascii_digit()))
}

/// `<system>-<machine>` in lowercase, as the runner names its own.
fn platform_name(s: &str) -> bool {
    s.len() <= 40
        && s.split_once('-').is_some_and(|(os, cpu)| {
            !os.is_empty()
                && !cpu.is_empty()
                && s.bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"-_".contains(&b))
        })
}

/// A run's params, as the runner checks them: the command as an argument
/// list (no shell) and the folders to bring back.
pub fn params(args: &Value) -> Result<Value> {
    let words: Vec<&str> = args["command"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    ensure!(
        !words.is_empty()
            && words.len() <= MOST_ARGS
            && args["command"].as_array().is_some_and(|a| a.len() == words.len()),
        "`command` is the program and its arguments, 1 to {MOST_ARGS} words"
    );
    ensure!(
        // The host starts it with `env -i`, where a first word holding `=`
        // would be read as a variable.
        words.iter().all(|w| argument(w)) && !words[0].starts_with('-') && !words[0].contains('='),
        "each word of `command` is printable text without line breaks, up to {MOST_ARG_CHARS} characters, \
         and the first is a program (no leading - and no =)"
    );
    let outputs: Vec<&str> = args["outputs"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    ensure!(
        outputs.len() <= MOST_OUTPUTS && outputs.iter().all(|o| relative_path(o)),
        "`outputs` are up to {MOST_OUTPUTS} folders relative to the workspace root, with forward slashes"
    );
    let mut params = json!({"command": words});
    if !outputs.is_empty() {
        params["outputs"] = json!(outputs);
    }
    if let Some(platform) = args["platform"].as_str() {
        ensure!(
            platform_name(platform),
            "`platform` is an operating system and a processor, such as linux-x86_64"
        );
        params["platform"] = json!(platform);
    }
    // A version the runner does not know would be refused on the host;
    // refusing it here keeps it from being queued at all.
    if !args["blender"].is_null() {
        let known = blender_versions();
        let version = args["blender"].as_str().filter(|v| known.contains(v));
        let Some(version) = version else {
            bail!(
                "`blender` is a Blender version the exec host's runner installs: {}",
                known.join(", ")
            );
        };
        params["blender"] = json!(version);
    }
    Ok(params)
}

// ---- the tree

/// One file of a tree as the host receives it.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
    pub exec: bool,
}

/// What is remembered between calls for one workspace: each file's hash by
/// its size and modification time, and which hashes are known to be in
/// the bucket already. Nothing here is secret: paths and hashes.
#[derive(Default)]
struct Cache {
    /// The bucket the `stored` hashes are in. Files are shared by every
    /// prefix of a bucket, so a second host there needs none sent again.
    place: String,
    files: BTreeMap<String, (u64, u128, String)>,
    stored: BTreeSet<String>,
}

fn cache_path(ops_dir: &Path, workspace: &str) -> PathBuf {
    ops_dir.join("sync").join(format!("{workspace}.json"))
}

fn read_cache(path: &Path, place: &str) -> Cache {
    let Ok(text) = fs::read_to_string(path) else {
        return Cache::default();
    };
    let value: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    let mut cache = Cache {
        place: place.to_string(),
        ..Cache::default()
    };
    for (name, item) in value["files"].as_object().into_iter().flatten() {
        if let (Some(bytes), Some(mtime), Some(sha)) = (
            item[0].as_u64(),
            item[1].as_str().and_then(|s| s.parse().ok()),
            item[2].as_str(),
        ) {
            cache.files.insert(name.clone(), (bytes, mtime, sha.to_string()));
        }
    }
    // Hashes stored in another bucket say nothing about this one.
    if value["place"] == place {
        cache.stored = value["stored"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
    }
    cache
}

fn write_cache(path: &Path, cache: &Cache) -> Result<()> {
    let files: serde_json::Map<String, Value> = cache
        .files
        .iter()
        .map(|(name, (bytes, mtime, sha))| (name.clone(), json!([bytes, mtime.to_string(), sha])))
        .collect();
    let value = json!({"place": cache.place, "files": files, "stored": cache.stored});
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
    }
    // Written aside and renamed, so a crash never leaves half a cache. The
    // side file is this writer's own: two syncs of one workspace at once
    // (two agents, or tests sharing a folder) must not rename each other's.
    static WRITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = WRITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let partial = path.with_extension(format!("json.{}-{n}.part", std::process::id()));
    fs::write(&partial, value.to_string()).with_context(|| format!("cannot write {}", partial.display()))?;
    fs::rename(&partial, path).map_err(|error| {
        let _ = fs::remove_file(&partial);
        anyhow!(error).context(format!("cannot write {}", path.display()))
    })
}

pub(crate) fn file_sha256(path: &Path) -> Result<String> {
    let mut file = fs::File::open(path).with_context(|| format!("cannot read {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            return Ok(format!("{:x}", hasher.finalize()));
        }
        hasher.update(&buffer[..n]);
    }
}

fn nanos(time: SystemTime) -> u128 {
    time.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos())
}

#[cfg(unix)]
fn executable(meta: &fs::Metadata) -> bool {
    use std::os::unix::fs::PermissionsExt;
    meta.permissions().mode() & 0o111 != 0
}

/// Windows keeps no executable bit: scripts that need one are run through
/// their interpreter in the command.
#[cfg(not(unix))]
fn executable(_: &fs::Metadata) -> bool {
    false
}

/// The tree the allow-list selects, each file hashed or taken from the
/// cache. A file changed within the last two seconds is hashed but not
/// cached: a second write in the same clock tick, at the same size, would
/// otherwise go unseen.
fn walk(root: &Path, patterns: &[String], cache: &mut Cache) -> Result<Vec<Entry>> {
    let now = nanos(SystemTime::now());
    let mut entries = Vec::new();
    let mut seen = BTreeMap::new();
    for (relative, path) in snapshot::collect(root, patterns)? {
        let meta = fs::metadata(&path).with_context(|| format!("cannot read {}", path.display()))?;
        let mtime = meta.modified().map(nanos).unwrap_or(0);
        let sha = match cache.files.get(&relative) {
            Some((bytes, when, sha)) if *bytes == meta.len() && *when == mtime => sha.clone(),
            _ => file_sha256(&path)?,
        };
        if now.saturating_sub(mtime) > 2_000_000_000 {
            seen.insert(relative.clone(), (meta.len(), mtime, sha.clone()));
        }
        entries.push(Entry {
            path: relative,
            sha256: sha,
            bytes: meta.len(),
            exec: executable(&meta),
        });
    }
    // Files gone from the tree leave the cache too.
    cache.files = seen;
    Ok(entries)
}

/// The tree's own description, sorted, so the same files give the same hash.
fn tree_json(entries: &[Entry]) -> Vec<u8> {
    let files: Vec<Value> = entries
        .iter()
        .map(|e| json!([e.path, e.sha256, e.bytes, e.exec]))
        .collect();
    json!({"protocol": 1, "files": files}).to_string().into_bytes()
}

/// What a sync did, for the result: counts, sizes and how long it took.
pub struct Synced {
    pub tree_sha256: String,
    pub summary: Value,
}

/// The tree's hash and what a sync would send, without sending anything.
pub fn survey(root: &Path, patterns: &[String], ops_dir: &Path, workspace: &str, bucket: &str) -> Result<Value> {
    let mut cache = read_cache(&cache_path(ops_dir, workspace), bucket);
    let entries = walk(root, patterns, &mut cache)?;
    let tree = tree_json(&entries);
    let unknown: BTreeMap<&str, u64> = entries
        .iter()
        .filter(|e| !cache.stored.contains(&e.sha256))
        .map(|e| (e.sha256.as_str(), e.bytes))
        .collect();
    Ok(
        json!({"tree_sha256": format!("{:x}", Sha256::digest(&tree)), "files": entries.len(),
              "bytes": entries.iter().map(|e| e.bytes).sum::<u64>(),
              "files_maybe_sent": unknown.len(), "bytes_maybe_sent": unknown.values().sum::<u64>()}),
    )
}

/// Which of these hashes the bucket's shared folder holds, and how many
/// requests it took to find out: a few are asked about in parallel, many
/// are looked up in one listing (falling back to asking if the folder is
/// too large to list).
fn held(hashes: &[String], files: &dyn Store) -> Result<(BTreeSet<String>, u64)> {
    let names: Vec<String> = hashes
        .iter()
        .map(|sha| format!("{}/{sha}", storage::SHARED_FILES))
        .collect();
    if hashes.len() > MOST_ASKED
        && let Ok(listed) = files.list(storage::SHARED_FILES)
    {
        let listed: BTreeSet<String> = listed.into_iter().collect();
        let found = hashes
            .iter()
            .zip(&names)
            .filter(|(_, name)| listed.contains(*name))
            .map(|(sha, _)| sha.clone())
            .collect();
        return Ok((found, listed.len().div_ceil(1000).max(1) as u64));
    }
    let there = files.exist_each(&names)?;
    let found = hashes
        .iter()
        .zip(there)
        .filter(|(_, there)| *there)
        .map(|(sha, _)| sha.clone())
        .collect();
    Ok((found, hashes.len() as u64))
}

/// Send what the bucket lacks of the tree, then the tree's description.
/// Only hashes not already known to be there are looked up, in the
/// bucket's shared `files`; only those it lacks are uploaded, in parallel.
/// The tree's description goes under the host's own prefix, in `store`.
pub fn push(
    root: &Path,
    patterns: &[String],
    ops_dir: &Path,
    workspace: &str,
    bucket: &str,
    store: &dyn Store,
    files: &dyn Store,
) -> Result<Synced> {
    let began = Instant::now();
    let path = cache_path(ops_dir, workspace);
    let mut cache = read_cache(&path, bucket);
    let entries = walk(root, patterns, &mut cache)?;
    // Each content once, in the tree's order, with the first path that has it.
    let mut unknown: BTreeMap<&str, &Entry> = BTreeMap::new();
    for entry in &entries {
        if !cache.stored.contains(&entry.sha256) {
            unknown.entry(entry.sha256.as_str()).or_insert(entry);
        }
    }
    let hashes: Vec<String> = unknown.keys().map(|sha| sha.to_string()).collect();
    let (present, lookups) = if hashes.is_empty() {
        (BTreeSet::new(), 0)
    } else {
        held(&hashes, files)?
    };
    let mut sending = Vec::new();
    let mut sent_bytes = 0u64;
    for (sha, entry) in &unknown {
        if present.contains(*sha) {
            continue;
        }
        let full = root.join(&entry.path);
        // The bytes sent must be the bytes hashed: a file edited since
        // is refused rather than stored under the wrong name.
        ensure!(
            file_sha256(&full)? == *sha,
            "{} changed while it was being sent; run again",
            entry.path
        );
        sending.push((format!("{}/{sha}", storage::SHARED_FILES), full));
        sent_bytes += entry.bytes;
    }
    files.put_files(&sending)?;
    let tree = tree_json(&entries);
    let tree_sha256 = format!("{:x}", Sha256::digest(&tree));
    store.put(&format!("sync/trees/{tree_sha256}.json"), &tree, true)?;
    // Only now is every hash of this tree known to be stored. What older
    // trees held is forgotten, so the cache stays the size of one tree.
    cache.place = bucket.to_string();
    cache.stored = entries.iter().map(|e| e.sha256.clone()).collect();
    write_cache(&path, &cache)?;
    Ok(Synced {
        summary: json!({"tree_sha256": tree_sha256, "files": entries.len(),
                        "bytes": entries.iter().map(|e| e.bytes).sum::<u64>(),
                        "hashes_checked": hashes.len(), "lookup_requests": lookups,
                        "sent_files": sending.len(), "sent_bytes": sent_bytes,
                        "seconds": (began.elapsed().as_secs_f64() * 100.0).round() / 100.0}),
        tree_sha256,
    })
}

/// How a runner's refusal begins when a synced file is not in the bucket.
pub const MISSING: &str = "a synced file is missing from the bucket";

/// Forget which hashes this machine believes are stored, so the next sync
/// asks about every file again. Called when the runner found one missing.
pub fn forget_stored(ops_dir: &Path, workspace: &str) {
    let path = cache_path(ops_dir, workspace);
    let mut cache = read_cache(&path, "");
    cache.stored.clear();
    let _ = write_cache(&path, &cache);
}

// ---- outputs back

/// Whether a path from the host can be a file on any of the three
/// platforms: no part Windows reserves or would silently rename.
fn local_path(path: &str) -> bool {
    relative_path(path)
        && path.split('/').all(|part| {
            let stem = part.split('.').next().unwrap_or_default().to_ascii_uppercase();
            let reserved = ["CON", "PRN", "AUX", "NUL"].contains(&stem.as_str())
                || (stem.len() == 4
                    && (stem.starts_with("COM") || stem.starts_with("LPT"))
                    && stem.as_bytes()[3].is_ascii_digit());
            !reserved && !part.ends_with(['.', ' ']) && !part.contains(['<', '>', '"', '|', '?', '*'])
        })
}

/// The output files a run listed, each checked: a path that is safe here,
/// a SHA-256 and a size. Two paths that differ only in case would be one
/// file on Windows or macOS, so the second is left out. Anything left out
/// is counted.
pub fn listed_outputs(listing: &Value) -> (Vec<Entry>, usize) {
    let all = listing["files"].as_array().cloned().unwrap_or_default();
    let mut folded = BTreeSet::new();
    let good: Vec<Entry> = all
        .iter()
        .take(MOST_OUTPUT_FILES)
        .filter_map(|item| {
            let path = item[0].as_str().filter(|p| local_path(p))?;
            if !folded.insert(path.to_lowercase()) {
                return None;
            }
            let sha = item[1]
                .as_str()
                .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)))?;
            Some(Entry {
                path: path.to_string(),
                sha256: sha.to_string(),
                bytes: item[2].as_u64()?,
                exec: false,
            })
        })
        .collect();
    let refused = all.len() - good.len();
    (good, refused)
}

/// Writes through to a file while hashing what passes.
struct Hashing {
    file: fs::File,
    hasher: Sha256,
    bytes: u64,
}

impl Write for Hashing {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        let n = self.file.write(data)?;
        self.hasher.update(&data[..n]);
        self.bytes += n as u64;
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.file.flush()
    }
}

/// Bring a run's output files into `dir`, by their paths under it. A file
/// already there with the right hash is left alone, so a second pull of
/// the same outputs moves nothing. The files are in the bucket's shared
/// folder (`shared`) when the listing says so, else under the prefix, as a
/// runner from before the shared folder left them.
pub fn pull_outputs(listing: &Value, dir: &Path, prefixed: &dyn Store, shared: &dyn Store) -> Result<Value> {
    let store = if listing[FILES_AT] == FILES_AT_BUCKET {
        shared
    } else {
        prefixed
    };
    let (files, refused) = listed_outputs(listing);
    let (mut pulled, mut present, mut bytes) = (0u64, 0u64, 0u64);
    for file in &files {
        let target = dir.join(&file.path);
        if target.is_file() && file_sha256(&target)? == file.sha256 {
            present += 1;
            continue;
        }
        let folder = target.parent().unwrap_or(dir);
        fs::create_dir_all(folder).with_context(|| format!("cannot create {}", folder.display()))?;
        let partial = folder.join(format!(
            ".{}.part",
            target.file_name().and_then(|n| n.to_str()).unwrap_or("output")
        ));
        let mut sink = Hashing {
            file: fs::File::create(&partial).with_context(|| format!("cannot write in {}", folder.display()))?,
            hasher: Sha256::new(),
            bytes: 0,
        };
        let fetched = store
            .download(&format!("sync/files/{}", file.sha256), file.bytes, &mut sink)
            .and_then(|found| {
                ensure!(found, "output `{}` is listed but is not in the bucket", file.path);
                sink.flush()?;
                let got = format!("{:x}", sink.hasher.clone().finalize());
                ensure!(
                    got == file.sha256 && sink.bytes == file.bytes,
                    "output `{}` does not match its recorded SHA-256; nothing was kept",
                    file.path
                );
                Ok(())
            });
        drop(sink);
        if let Err(error) = fetched {
            let _ = fs::remove_file(&partial);
            return Err(error);
        }
        fs::rename(&partial, &target).with_context(|| format!("cannot write {}", target.display()))?;
        pulled += 1;
        bytes += file.bytes;
    }
    Ok(
        json!({"files": files.len(), "platform": listing["platform"].as_str().filter(|p| platform_name(p)),
               "blender": listing["blender"].as_str().filter(|v| blender_version(v)),
               "pulled": pulled, "present": present, "bytes_pulled": bytes,
              "refused": refused}),
    )
}

/// The outputs listing a result names, read from the bucket.
pub fn outputs_listing(store: &dyn Store, task_id: &str) -> Result<Option<Value>> {
    let Some(bytes) = store.get(&format!("tasks/{task_id}/artifacts/outputs.json"), None)? else {
        return Ok(None);
    };
    let value: Value = serde_json::from_slice(&bytes).map_err(|_| anyhow!("the run's outputs.json is not JSON"))?;
    ensure!(
        value["protocol"] == 1 && value["task_id"] == task_id,
        "the run's outputs.json is for another task or protocol"
    );
    Ok(Some(value))
}

#[cfg(test)]
mod tests;

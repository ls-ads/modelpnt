//! Exec hosts: a worker profile for heavy commands sent by an agent that
//! stays on the person's machine. (docs/exec-hosts.md)
//!
//! The agent and every credential it uses stay here. A host only ever
//! receives the working tree's files, a command line and its own bucket
//! access; it sends back a log, an exit code and named output folders.
//!
//! Files travel through the worker's bucket, content-addressed, so a small
//! edit costs one upload per changed file: `sync/files/<sha256>` holds each
//! file's bytes once, `sync/trees/<sha256>.json` lists a tree as path, hash,
//! size and executable bit. A local cache keyed by path, size and
//! modification time spares hashing files that did not change. The runner
//! applies only what differs from the last tree it applied, so build caches
//! on the host stay warm.
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, anyhow, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::{ledger, snapshot, storage::Store};

/// The profile's name in a worker's record and the VM's metadata.
pub const PROFILE: &str = "exec-host";
/// The one recipe that carries a command line, accepted only by a runner
/// on a VM provisioned with this profile.
pub const RECIPE: &str = "run-command";
/// 16 vCPUs and 64 GB: a Rust game's release build links in that memory
/// with every core busy, and Blender's CPU renderer uses all the cores.
/// N2D is general purpose, widely stocked and cheaper per core than N2.
pub const DEFAULT_MACHINE_TYPE: &str = "n2d-standard-16";
/// n2d-standard-16 on demand in us-central1, rounded up to a cent: 16 vCPU
/// at $0.027489 and 64 GB at $0.003684 an hour, from Compute Engine's
/// published price list. Other regions and machine types need their own.
pub const DEFAULT_HOURLY_CENTS: i64 = 68;
/// The data disk at /work: a game's target folder in two profiles, the
/// cargo registry, Blender, and a few GB of untracked assets, with room.
pub const DEFAULT_DISK_GB: i64 = 200;
const BOOT_DISK_GB: i64 = 30;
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
              "disk_gb": args["disk_gb"].as_i64().unwrap_or(DEFAULT_DISK_GB)}),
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
        // An external address for apt, rustup, crates.io and Blender's
        // download host; no firewall rule is added and no port is opened.
        "networkInterfaces": [{"network": "global/networks/default",
                               "accessConfigs": [{"type": "ONE_TO_ONE_NAT", "name": "External NAT"}]}],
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
            item("mp-runner-sha256", format!("{:x}", Sha256::digest(RUNNER_FILES[0].1.as_bytes()))),
            // Nothing logs in: no project-wide key is admitted either.
            item("block-project-ssh-keys", "TRUE".into()),
            item("startup-script", STARTUP_SCRIPT.to_string()),
        ]},
    }))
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
        words.iter().all(|w| argument(w)) && !words[0].starts_with('-'),
        "each word of `command` is printable text without line breaks, up to {MOST_ARG_CHARS} characters, \
         and the first is a program"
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
    /// The bucket and prefix the `stored` hashes are in.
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
    // Written aside and renamed, so a crash never leaves half a cache.
    let partial = path.with_extension("json.part");
    fs::write(&partial, value.to_string()).with_context(|| format!("cannot write {}", partial.display()))?;
    fs::rename(&partial, path).with_context(|| format!("cannot write {}", path.display()))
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
pub fn survey(root: &Path, patterns: &[String], ops_dir: &Path, workspace: &str, place: &str) -> Result<Value> {
    let mut cache = read_cache(&cache_path(ops_dir, workspace), place);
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

/// Send what the bucket lacks of the tree, then the tree's description.
/// Only files whose hash is not already known to be there are asked
/// about; only those the bucket lacks are uploaded.
pub fn push(
    root: &Path,
    patterns: &[String],
    ops_dir: &Path,
    workspace: &str,
    place: &str,
    store: &dyn Store,
) -> Result<Synced> {
    let began = Instant::now();
    let path = cache_path(ops_dir, workspace);
    let mut cache = read_cache(&path, place);
    let entries = walk(root, patterns, &mut cache)?;
    let (mut sent_files, mut sent_bytes, mut checked) = (0u64, 0u64, 0u64);
    let mut done = BTreeSet::new();
    for entry in &entries {
        if cache.stored.contains(&entry.sha256) || !done.insert(entry.sha256.clone()) {
            continue;
        }
        checked += 1;
        let name = format!("sync/files/{}", entry.sha256);
        if !store.exists(&name)? {
            let full = root.join(&entry.path);
            // The bytes sent must be the bytes hashed: a file edited since
            // is refused rather than stored under the wrong name.
            ensure!(
                file_sha256(&full)? == entry.sha256,
                "{} changed while it was being sent; run again",
                entry.path
            );
            store.put_file(&name, &full)?;
            sent_files += 1;
            sent_bytes += entry.bytes;
        }
    }
    let tree = tree_json(&entries);
    let tree_sha256 = format!("{:x}", Sha256::digest(&tree));
    store.put(&format!("sync/trees/{tree_sha256}.json"), &tree, true)?;
    // Only now is every hash of this tree known to be stored. What older
    // trees held is forgotten, so the cache stays the size of one tree.
    cache.place = place.to_string();
    cache.stored = entries.iter().map(|e| e.sha256.clone()).collect();
    write_cache(&path, &cache)?;
    Ok(Synced {
        summary: json!({"tree_sha256": tree_sha256, "files": entries.len(),
                        "bytes": entries.iter().map(|e| e.bytes).sum::<u64>(),
                        "hashes_checked": checked, "sent_files": sent_files, "sent_bytes": sent_bytes,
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
/// the same outputs moves nothing.
pub fn pull_outputs(listing: &Value, dir: &Path, store: &dyn Store) -> Result<Value> {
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
        json!({"files": files.len(), "pulled": pulled, "present": present, "bytes_pulled": bytes,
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

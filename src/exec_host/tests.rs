//! The exec-host profile, the tree sync and outputs back, against a bucket
//! held in memory. Nothing here reaches a network.
use super::*;
use crate::{snapshot::tests::Tree, storage::memory::Memory};

const NOW: f64 = 1_797_624_900.0; // 2026-12-18T20:15:00Z

fn worker() -> ledger::Worker {
    ledger::Worker {
        name: "heavy-1".into(),
        project: "my-project".into(),
        zone: "us-central1-a".into(),
        instance: "heavy-1".into(),
        bucket: "my-bucket".into(),
        prefix: "mp".into(),
        machine_type: DEFAULT_MACHINE_TYPE.into(),
        hourly_cents: DEFAULT_HOURLY_CENTS,
        idle_shutdown_s: 900,
        profile: Value::Null,
    }
}

fn host_args() -> Value {
    json!({"owner": "someone", "purpose": "game-builds", "lifetime_days": 10})
}

const ACCOUNT: &str = "worker@my-project.iam.gserviceaccount.com";

#[test]
fn every_exec_host_records_owner_purpose_lifetime_and_cleanup() {
    let made = profile(&host_args(), true, NOW).unwrap();
    assert_eq!(made["kind"], PROFILE);
    assert_eq!(
        (made["owner"].as_str(), made["purpose"].as_str()),
        (Some("someone"), Some("game-builds"))
    );
    assert_eq!(made["delete_at"], "2026-12-28T20:15:00Z");
    assert_eq!(made["cleanup"], "deleted-at-date");
    let adopted = profile(&host_args(), false, NOW).unwrap();
    assert_eq!(adopted["cleanup"], "person-removes");
    // Without an owner or a purpose, or past the longest lifetime, no host.
    for bad in [
        json!({"purpose": "x"}),
        json!({"owner": "x"}),
        json!({"owner": "Some One", "purpose": "x"}),
        json!({"owner": "a", "purpose": "b", "lifetime_days": 91}),
        json!({"owner": "a", "purpose": "b", "lifetime_days": 0}),
    ] {
        assert!(profile(&bad, true, NOW).is_err(), "{bad}");
    }
    assert!(overdue(&made, NOW + 11.0 * 86_400.0) && !overdue(&made, NOW));
}

#[test]
fn a_new_host_is_deleted_at_its_date_and_holds_nothing_secret() {
    let mut w = worker();
    w.profile = profile(&host_args(), true, NOW).unwrap();
    let body = payload(&w, ACCOUNT, &w.profile).unwrap();
    assert_eq!(body["name"], "heavy-1");
    assert_eq!(body["machineType"], "zones/us-central1-a/machineTypes/c2d-standard-8");
    assert_eq!(body["scheduling"]["terminationTime"], "2026-12-28T20:15:00Z");
    assert_eq!(body["scheduling"]["instanceTerminationAction"], "DELETE");
    // Both disks go with the VM: nothing is left billing after the date.
    let disks = body["disks"].as_array().unwrap();
    assert!(disks.iter().all(|d| d["autoDelete"] == true));
    assert_eq!(disks[1]["deviceName"], "mp-work");
    assert_eq!(disks[1]["initializeParams"]["diskSizeGb"], "90");
    assert_eq!(body["networkInterfaces"][0]["network"], "global/networks/default");
    assert_eq!(body["tags"], json!({"items": ["modelpnt-exec-host"]}));
    assert_eq!(
        body["serviceAccounts"],
        json!([{"email": ACCOUNT, "scopes": [STORAGE_SCOPE]}])
    );
    assert_eq!(
        body["labels"],
        json!({"managed-by": "modelpnt", "modelpnt-profile": "exec-host", "owner": "someone",
               "purpose": "game-builds", "delete-after": "2026-12-28", "cleanup": "deleted_at_date"})
    );
    let items: BTreeMap<String, String> = body["metadata"]["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| (i["key"].as_str().unwrap().into(), i["value"].as_str().unwrap().into()))
        .collect();
    assert_eq!(
        items.keys().map(String::as_str).collect::<Vec<_>>(),
        [
            "block-project-ssh-keys",
            "mp-bucket",
            "mp-idle-shutdown-s",
            "mp-prefix",
            "mp-profile",
            "mp-runner-sha256",
            "mp-worker",
            "startup-script"
        ]
    );
    // Nothing connects to it: no SSH key, and project keys are refused.
    assert_eq!(items["block-project-ssh-keys"], "TRUE");
    assert_eq!(items["mp-profile"], "exec-host");
    assert_eq!(items["startup-script"], STARTUP_SCRIPT);
    assert_eq!(
        items["mp-runner-sha256"],
        format!("{:x}", Sha256::digest(RUNNER_FILES[0].1))
    );
    // The toolset is the startup script's, and it installs no agent CLI.
    let script = STARTUP_SCRIPT.to_ascii_lowercase();
    for tool in [
        "mesa-vulkan-drivers",
        "clang",
        "lld",
        "libudev-dev",
        "libasound2-dev",
        "rsync",
        "python3",
    ] {
        assert!(script.contains(tool), "{tool}");
    }
    for agent in ["opencode", "agy", "anthropic", "gemini", "claude"] {
        assert!(!script.contains(agent), "the startup script mentions {agent}");
    }
    assert!(payload(&w, "someone@gmail.com", &w.profile).is_err());
    let mut small = w.profile.clone();
    small["disk_gb"] = json!(10);
    assert!(payload(&w, ACCOUNT, &small).is_err());
}

#[test]
fn a_command_is_a_list_of_words_and_outputs_are_folders_under_the_root() {
    assert_eq!(
        params(&json!({"command": ["cargo", "build", "--release"], "outputs": ["captures"]})).unwrap(),
        json!({"command": ["cargo", "build", "--release"], "outputs": ["captures"]})
    );
    assert_eq!(
        params(&json!({"command": ["blender", "-b"]})).unwrap(),
        json!({"command": ["blender", "-b"]})
    );
    let long = "x".repeat(MOST_ARG_CHARS + 1);
    for bad in [
        json!({}),
        json!({"command": []}),
        json!({"command": "cargo build"}),
        json!({"command": ["-x"]}),
        json!({"command": ["FOO=bar", "x"]}),
        json!({"command": ["a\nb"]}),
        json!({"command": ["cargo", 3]}),
        json!({"command": [long]}),
        json!({"command": vec!["x"; MOST_ARGS + 1]}),
        json!({"command": ["x"], "outputs": ["../up"]}),
        json!({"command": ["x"], "outputs": ["/abs"]}),
        json!({"command": ["x"], "outputs": ["c:/x"]}),
        json!({"command": ["x"], "outputs": ["a\\b"]}),
    ] {
        assert!(params(&bad).is_err(), "{bad}");
    }
}

fn place() -> &'static str {
    "my-bucket"
}

fn uploads(store: &Memory, top: &str) -> usize {
    store.puts.borrow().iter().filter(|(n, _)| n.starts_with(top)).count()
}

#[test]
fn a_small_edit_sends_only_what_changed() {
    let tree = Tree::new("exec-sync");
    tree.file("Cargo.toml", "[workspace]\n")
        .file("src/main.rs", "fn main() {}\n")
        .file("assets/big.bin", "BIG ASSET")
        .file("assets/copy.bin", "BIG ASSET")
        .file(".env", "SECRET=sentinel-env-value")
        .file("target/debug/game", "built");
    let cache = Tree::new("exec-cache");
    let patterns = vec!["**".to_string(), "!target/**".to_string()];
    let store = Memory::default();
    let push = || push(&tree.0, &patterns, &cache.0, "my-game", place(), &store, &store).unwrap();

    let first = push();
    // Three distinct contents, the duplicate stored once; .env and target never.
    assert_eq!(first.summary["files"], 4);
    assert_eq!(first.summary["sent_files"], 3);
    assert_eq!(uploads(&store, "sync/files/"), 3);
    assert!(
        store
            .objects
            .borrow()
            .contains_key(&format!("sync/trees/{}.json", first.tree_sha256))
    );
    let listed: Value = store.json(&format!("sync/trees/{}.json", first.tree_sha256));
    let paths: Vec<&str> = listed["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f[0].as_str().unwrap())
        .collect();
    assert_eq!(
        paths,
        ["Cargo.toml", "assets/big.bin", "assets/copy.bin", "src/main.rs"]
    );

    // Nothing changed: no file is asked about or sent, and the tree is the same.
    let again = push();
    assert_eq!(
        (
            again.summary["hashes_checked"].as_u64(),
            again.summary["sent_files"].as_u64()
        ),
        (Some(0), Some(0))
    );
    assert_eq!(again.tree_sha256, first.tree_sha256);
    assert_eq!(uploads(&store, "sync/files/"), 3);

    // One edit: one file sent.
    tree.file("src/main.rs", "fn main() { run() }\n");
    let edited = push();
    assert_eq!(edited.summary["sent_files"], 1);
    assert_ne!(edited.tree_sha256, first.tree_sha256);
    assert_eq!(uploads(&store, "sync/files/"), 4);

    // The cache names files and hashes, and holds no content.
    let cached = fs::read_to_string(cache.0.join("sync").join("my-game.json")).unwrap();
    assert!(!cached.contains("BIG ASSET") && !cached.contains("sentinel-env-value"));
    for bytes in store.objects.borrow().values() {
        assert!(!String::from_utf8_lossy(bytes).contains("sentinel-env-value"));
    }

    // Another bucket knows none of it: every file is asked about there.
    let elsewhere = Memory::default();
    let moved = super::push(
        &tree.0,
        &patterns,
        &cache.0,
        "my-game",
        "other-bucket",
        &elsewhere,
        &elsewhere,
    )
    .unwrap();
    assert_eq!(moved.summary["sent_files"], 3);

    // The runner found a file missing: the next sync asks about every file.
    store
        .objects
        .borrow_mut()
        .retain(|name, _| !name.starts_with("sync/files/"));
    forget_stored(&cache.0, "my-game");
    let healed = push();
    assert_eq!(healed.summary["sent_files"], 3);
}

#[test]
fn a_survey_sends_nothing() {
    let tree = Tree::new("exec-survey");
    tree.file("a.txt", "a").file("b.txt", "bb");
    let cache = Tree::new("exec-survey-cache");
    let patterns = vec!["**".to_string()];
    let seen = survey(&tree.0, &patterns, &cache.0, "ws", place()).unwrap();
    assert_eq!(
        (&seen["files"], &seen["bytes"], &seen["files_maybe_sent"]),
        (&json!(2), &json!(3), &json!(2))
    );
    let store = Memory::default();
    let pushed = push(&tree.0, &patterns, &cache.0, "ws", place(), &store, &store).unwrap();
    assert_eq!(seen["tree_sha256"], pushed.tree_sha256.as_str());
    let after = survey(&tree.0, &patterns, &cache.0, "ws", place()).unwrap();
    assert_eq!(after["files_maybe_sent"], 0);
}

/// What one push asked of each store: requests that only ask, and writes.
fn requests(store: &Memory) -> (Vec<String>, usize) {
    (store.asked.borrow().clone(), store.puts.borrow().len())
}

#[test]
fn hosts_in_one_bucket_share_files_and_a_second_host_is_sent_only_the_tree_list() {
    // 874 files, as the tree a first real use sent one request at a time,
    // twice over, in about 245 s per host.
    let tree = Tree::new("exec-shared");
    for n in 0..874 {
        tree.file(&format!("src/m{n:03}.rs"), &format!("pub fn f{n}() {{}}\n"));
    }
    let cache = Tree::new("exec-shared-cache");
    let patterns = vec!["**".to_string()];
    let (files, one, two) = (Memory::default(), Memory::default(), Memory::default());

    // The first host: one listing finds the bucket holds none of them, and
    // each goes up once into the shared folder; the tree list under its prefix.
    let first = push(&tree.0, &patterns, &cache.0, "game", place(), &one, &files).unwrap();
    assert_eq!(requests(&files), (vec!["list sync/files".to_string()], 874));
    assert_eq!(requests(&one), (vec![], 1));
    assert_eq!(
        (&first.summary["sent_files"], &first.summary["lookup_requests"]),
        (&json!(874), &json!(1))
    );
    assert!(files.names().iter().all(|n| n.starts_with("sync/files/")));
    assert!(one.names() == [format!("sync/trees/{}.json", first.tree_sha256)]);

    // A second host with its own prefix, the same tree: the cache is the
    // bucket's, so nothing is asked about or sent but the tree list.
    let second = push(&tree.0, &patterns, &cache.0, "game", place(), &two, &files).unwrap();
    assert_eq!(requests(&files), (vec!["list sync/files".to_string()], 874));
    assert_eq!(requests(&two), (vec![], 1));
    assert_eq!(
        (&second.summary["sent_files"], &second.summary["hashes_checked"]),
        (&json!(0), &json!(0))
    );
    assert_eq!(second.tree_sha256, first.tree_sha256);

    // Another workspace on the same files, with no cache of its own: one
    // listing shows the bucket has them all, and nothing is sent.
    let three = Memory::default();
    let fresh = push(&tree.0, &patterns, &cache.0, "game-copy", place(), &three, &files).unwrap();
    assert_eq!(fresh.summary["sent_files"], 0);
    assert_eq!(files.asked.borrow().len(), 2);
    assert_eq!(files.puts.borrow().len(), 874);

    // A few unknown files are asked about one by one, not listed.
    tree.file("src/m000.rs", "pub fn changed() {}\n");
    let edited = push(&tree.0, &patterns, &cache.0, "game", place(), &one, &files).unwrap();
    assert_eq!(edited.summary["sent_files"], 1);
    assert_eq!(
        files.asked.borrow().last().unwrap(),
        &format!(
            "exists sync/files/{}",
            file_sha256(&tree.0.join("src/m000.rs")).unwrap()
        )
    );
}

#[test]
fn outputs_are_read_from_where_the_runner_says_it_put_them() {
    let (prefixed, shared) = (Memory::default(), Memory::default());
    let (old, new) = (b"old runner".to_vec(), b"new runner".to_vec());
    let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
    prefixed
        .objects
        .borrow_mut()
        .insert(format!("sync/files/{}", sha(&old)), old.clone());
    shared
        .objects
        .borrow_mut()
        .insert(format!("sync/files/{}", sha(&new)), new.clone());
    let dir = Tree::new("exec-pull-where");
    // A runner from before the shared folder: its listing has no files_at.
    let before = listing(json!([["a.bin", sha(&old), old.len()]]));
    assert_eq!(pull_outputs(&before, &dir.0, &prefixed, &shared).unwrap()["pulled"], 1);
    let mut after = listing(json!([["b.bin", sha(&new), new.len()]]));
    after[FILES_AT] = json!(FILES_AT_BUCKET);
    assert_eq!(pull_outputs(&after, &dir.0, &prefixed, &shared).unwrap()["pulled"], 1);
    assert_eq!(fs::read(dir.0.join("b.bin")).unwrap(), new);
    // Each is looked for only where its listing says.
    after[FILES_AT] = Value::Null;
    fs::remove_file(dir.0.join("b.bin")).unwrap();
    assert!(pull_outputs(&after, &dir.0, &prefixed, &shared).is_err());
}

fn listing(files: Value) -> Value {
    json!({"protocol": 1, "task_id": "t-20261218T201500Z-3f9c2a1b", "files": files, "truncated": false})
}

#[test]
fn outputs_come_back_by_path_and_only_when_they_differ() {
    let store = Memory::default();
    let shot = b"png bytes".to_vec();
    let digest = format!("{:x}", Sha256::digest(&shot));
    store
        .objects
        .borrow_mut()
        .insert(format!("sync/files/{digest}"), shot.clone());
    let list = listing(json!([
        ["captures/shot.png", digest, shot.len()],
        ["captures/../../escape", digest, shot.len()],
        ["captures/CON.txt", digest, shot.len()],
        ["captures/Shot.png", digest, shot.len()],
        ["captures/bad", "nothex", 1]
    ]));
    let dir = Tree::new("exec-pull");
    let first = pull_outputs(&list, &dir.0, &store, &store).unwrap();
    assert_eq!(
        (&first["pulled"], &first["present"], &first["refused"]),
        (&json!(1), &json!(0), &json!(4))
    );
    assert_eq!(fs::read(dir.0.join("captures").join("shot.png")).unwrap(), shot);
    let second = pull_outputs(&list, &dir.0, &store, &store).unwrap();
    assert_eq!((&second["pulled"], &second["present"]), (&json!(0), &json!(1)));
    // Bytes that do not match their hash are not kept, and nothing is left half written.
    store
        .objects
        .borrow_mut()
        .insert(format!("sync/files/{digest}"), b"tampered!".to_vec());
    fs::remove_file(dir.0.join("captures").join("shot.png")).unwrap();
    assert!(pull_outputs(&list, &dir.0, &store, &store).is_err());
    let left: Vec<_> = fs::read_dir(dir.0.join("captures")).unwrap().collect();
    assert!(left.is_empty(), "{left:?}");
}

#[test]
fn a_project_without_the_default_network_names_a_subnetwork() {
    let mut w = worker();
    let mut args = host_args();
    args["subnetwork"] = json!("workers-east");
    w.zone = "us-east1-b".into();
    w.profile = profile(&args, true, NOW).unwrap();
    let body = payload(&w, ACCOUNT, &w.profile).unwrap();
    assert_eq!(
        body["networkInterfaces"],
        json!([{"subnetwork": "regions/us-east1/subnetworks/workers-east",
                "accessConfigs": [{"type": "ONE_TO_ONE_NAT", "name": "External NAT"}]}])
    );
    for bad in ["Bad", "a/b", "../x", ""] {
        args["subnetwork"] = json!(bad);
        assert!(profile(&args, true, NOW).is_err(), "{bad}");
    }
}

#[test]
fn vcpus_are_read_from_the_machine_type() {
    assert_eq!(vcpus("c2d-standard-8"), Some(8));
    assert_eq!(vcpus("c2d-highcpu-16"), Some(16));
    assert_eq!(vcpus("n2d-custom-8-32768"), Some(8));
    assert_eq!(vcpus("e2-medium"), None);
}

fn quota(cpus_free: f64, family_free: Option<f64>, ssd_free: f64) -> Value {
    let mut regional = json!({"CPUS": {"limit": 24.0, "usage": 0.0, "remaining": 24.0},
                              "SSD_TOTAL_GB": {"limit": 500.0, "usage": 500.0 - ssd_free, "remaining": ssd_free}});
    if let Some(free) = family_free {
        regional["C2D_CPUS"] = json!({"limit": 32.0, "usage": 32.0 - free, "remaining": free});
    }
    json!({"region": "us-east1", "regional": regional,
           "global": {"CPUS_ALL_REGIONS": {"limit": 32.0, "usage": 32.0 - cpus_free, "remaining": cpus_free}}})
}

#[test]
fn a_host_fits_only_where_every_quota_it_uses_has_room() {
    let mut busy = worker();
    busy.name = "build-1".into();
    busy.machine_type = "c2d-highcpu-16".into();
    let fits = room(&quota(16.0, Some(16.0), 140.0), "c2d-standard-8", 90, &[]).unwrap();
    assert_eq!(fits["checked"]["C2D_CPUS"]["need"], 8);
    assert_eq!(fits["checked"]["SSD_TOTAL_GB"]["need"], 120);
    // The project-wide vCPUs are gone: two 16-vCPU workers hold all 32.
    let full = room(
        &quota(0.0, Some(16.0), 140.0),
        "c2d-standard-8",
        90,
        std::slice::from_ref(&busy),
    )
    .unwrap_err()
    .to_string();
    for part in [
        "no room in us-east1",
        "8 vCPUs of CPUS_ALL_REGIONS",
        "0 of 32",
        "worker stop",
        "build-1",
    ] {
        assert!(full.contains(part), "{part}: {full}");
    }
    // The family's own regional quota.
    assert!(
        room(&quota(16.0, Some(4.0), 140.0), "c2d-standard-8", 90, &[])
            .unwrap_err()
            .to_string()
            .contains("C2D_CPUS")
    );
    // Without a family quota listed, CPUS counts.
    let plain = room(&quota(16.0, None, 140.0), "c2d-standard-8", 90, &[]).unwrap();
    assert_eq!(plain["checked"]["CPUS"]["need"], 8);
    // The disks: 90 + 30 GB of SSD quota on create, none on a start.
    let disk = room(&quota(16.0, Some(16.0), 100.0), "c2d-standard-8", 90, &[])
        .unwrap_err()
        .to_string();
    assert!(
        disk.contains("120 GB of SSD_TOTAL_GB") && disk.contains("disk_gb"),
        "{disk}"
    );
    assert!(room(&quota(16.0, Some(16.0), 100.0), "c2d-standard-8", 0, &[]).is_ok());
    // A quota Google does not list is unknown, not room and not a refusal.
    let unknown = room(
        &json!({"region": "us-east1", "global": {}, "regional": {}}),
        "c2d-standard-8",
        90,
        &[],
    )
    .unwrap();
    assert_eq!(unknown["unknown"], json!(["CPUS_ALL_REGIONS", "CPUS", "SSD_TOTAL_GB"]));
    assert!(room(&quota(16.0, None, 140.0), "e2-medium", 0, &[]).is_err());
}

#[test]
fn a_run_names_its_platform_and_the_pull_reports_it() {
    assert_eq!(
        params(&json!({"command": ["blender"], "platform": "linux-x86_64"})).unwrap()["platform"],
        "linux-x86_64"
    );
    for bad in ["Linux-x86_64", "linux", "-x86", "linux-x86 64"] {
        assert!(
            params(&json!({"command": ["blender"], "platform": bad})).is_err(),
            "{bad}"
        );
    }
    let store = Memory::default();
    let mut list = listing(json!([]));
    list["platform"] = json!("linux-x86_64");
    let dir = Tree::new("exec-platform-pull");
    assert_eq!(
        pull_outputs(&list, &dir.0, &store, &store).unwrap()["platform"],
        "linux-x86_64"
    );
    list["platform"] = json!("BAD PLATFORM");
    assert!(pull_outputs(&list, &dir.0, &store, &store).unwrap()["platform"].is_null());
}

#[test]
fn the_blender_versions_are_the_runners_own_table() {
    // Read from the runner this build uploads, not kept twice: the pins are
    // the runner's, and the versions modelpnt accepts are exactly its keys.
    assert_eq!(
        blender_pins(),
        [
            (
                "4.5.18",
                "1109ac2261edee8d1074283ddefc6f150a7590e1d6c73ac00144ce64cc81ffad"
            ),
            (
                "5.3.0",
                "dacb8264197a3f7fda6001285a5a506fc97ee943881261c2c3bd63c882f22e05"
            ),
        ]
    );
    assert_eq!(blender_versions(), ["4.5.18", "5.3.0"]);
    assert_eq!(blender_default(), Some("4.5.18"));
    // Every `"version": "sha256",` line of the runner's table is read, so a
    // version added there is accepted here with nothing else to change.
    let runner = RUNNER_FILES[0].1;
    let table = &runner[runner.find("BLENDER_VERSIONS = {").unwrap()..];
    let table = &table[..table.find('}').unwrap()];
    assert_eq!(table.matches(": \"").count(), blender_pins().len());
    // The help text names the same default.
    let help = crate::table::find("run_task")
        .unwrap()
        .params
        .iter()
        .find(|p| p.name == "blender")
        .unwrap()
        .help;
    assert!(help.contains(blender_default().unwrap()), "{help}");
}

#[test]
fn a_run_may_name_a_blender_the_runner_knows_and_the_pull_reports_it() {
    let command = |blender: Value| params(&json!({"command": ["blender"], "blender": blender}));
    assert_eq!(command(json!("5.3.0")).unwrap()["blender"], "5.3.0");
    assert_eq!(command(json!("4.5.18")).unwrap()["blender"], "4.5.18");
    assert!(command(Value::Null).unwrap().get("blender").is_none());
    for bad in [json!("9.9.9"), json!("5.3"), json!("latest"), json!(5), json!("")] {
        let refused = command(bad.clone()).unwrap_err().to_string();
        assert!(refused.contains("4.5.18, 5.3.0"), "{bad}: {refused}");
    }
    let store = Memory::default();
    let mut list = listing(json!([]));
    list["blender"] = json!("5.3.0");
    let dir = Tree::new("exec-blender-pull");
    assert_eq!(pull_outputs(&list, &dir.0, &store, &store).unwrap()["blender"], "5.3.0");
    list["blender"] = json!("5.3.0; rm");
    assert!(pull_outputs(&list, &dir.0, &store, &store).unwrap()["blender"].is_null());
}

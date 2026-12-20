//! A RunPod batch run against stand-ins: RunPod's API is a loopback server
//! reached through the real client, and the balance and SSH are fakes.
//! Nothing here reaches RunPod, Google or a real ssh.

use std::{
    cell::{Cell, RefCell},
    sync::{Arc, Mutex},
};

use super::*;
use crate::fanout::stand_in::{self, Seen};

/// Planted wherever a storage token is configured: it may reach a Pod's
/// standard input and nothing else.
const TOKEN: &str = "ya29.SENTINEL-storage-token";
/// A recipe with no territorial licence, 11 GB and nothing to stage.
const PLAIN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/recipes/stable-point-aware-3d/recipe.ini");
/// One whose licence excludes territories: 10 GB.
const HUNYUAN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/recipes/hunyuan3d-21/recipe.ini");
/// One whose licence excludes the United States as well: 80 GB.
const US_EXCLUDED: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/recipes/minimax-h3-i2v/recipe.ini");
const PUBLIC_KEY: &str = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIStandInPublicKeyStandInPublicKeyStandIn";
const RTX4090: &str = "NVIDIA GeForce RTX 4090";

/// RunPod's account, as far as the stand-in keeps it.
#[derive(Default)]
struct Account {
    pods: Vec<Value>,
    /// How many Pods were ever made, so no id is used twice.
    made: usize,
    /// What a created Pod costs per hour; the catalog's price when None.
    cost: Option<f64>,
    /// Answer a create with this instead of making a Pod.
    refuse: Option<(u16, Value)>,
    /// Make the Pod but lose the answer.
    lose_answer: bool,
    /// Where a created Pod lands whatever was asked; else the first data
    /// center the create names, or Romania when it names none.
    land: Option<Value>,
    /// A data center RunPod's by-country listing leaves out.
    unlisted: Option<&'static str>,
    /// Answer this request about a Pod ("GET" or "POST") with 409 Conflict,
    /// as RunPod does while the Pod is shutting down.
    conflict: Option<&'static str>,
}

fn catalog() -> Value {
    let gpu = |id: &str, memory: u32, secure: f64, community: Option<f64>, stock: &str| {
        json!({"id": id, "name": id.trim_start_matches("NVIDIA ").trim_start_matches("GeForce "),
            "manufacturer": "NVIDIA", "memory": memory, "secure": true, "community": community.is_some(),
            "price": {"secure": secure, "community": community.unwrap_or(0.0)}, "availability": stock})
    };
    json!({"gpus": [
        gpu("NVIDIA RTX A2000", 6, 0.12, Some(0.08), "HIGH"),
        gpu(RTX4090, 24, 0.44, Some(0.31), "HIGH"),
        gpu("NVIDIA RTX A5000", 24, 0.36, Some(0.27), "NONE"),
        gpu("NVIDIA RTX A4000", 16, 0.32, Some(0.34), "LOW"),
        gpu("NVIDIA A40", 48, 0.40, None, "MEDIUM"),
    ]})
}

/// Where Secure Cloud has each GPU, as the catalog names it for that cloud
/// only. The A4000, the cheapest that fits, is in the Union alone.
fn secure_sites(gpu: &str) -> Vec<(&'static str, &'static str)> {
    match gpu {
        "NVIDIA RTX A2000" => vec![("US-KS-2", "HIGH")],
        RTX4090 => vec![
            ("EU-RO-1", "HIGH"),
            ("US-TX-3", "LOW"),
            ("US-IL-1", "NONE"),
            ("CA-MTL-1", "LOW"),
        ],
        "NVIDIA RTX A4000" => vec![("EU-RO-1", "LOW"), ("EU-SE-1", "LOW")],
        // Iceland is in Europe and not in the Union; the last has an id
        // that names no country.
        "NVIDIA A40" => vec![("EUR-IS-1", "LOW"), ("UK-LON-1", "HIGH")],
        _ => Vec::new(),
    }
}

/// The catalog as one request sees it: Secure Cloud names data centers,
/// and `countryCodes` narrows them, dropping a GPU left with none.
fn catalog_for(path: &str, unlisted: Option<&str>) -> Value {
    let mut catalog = catalog();
    if !path.contains("cloud=SECURE") {
        return catalog;
    }
    let countries: Option<Vec<&str>> = path
        .split('&')
        .find_map(|part| part.strip_prefix("countryCodes="))
        .map(|list| list.split(',').collect());
    let gpus = catalog["gpus"].as_array_mut().unwrap();
    for gpu in gpus.iter_mut() {
        let sites: Vec<Value> = secure_sites(gpu["id"].as_str().unwrap())
            .into_iter()
            .filter(|(id, _)| match &countries {
                Some(countries) => {
                    Some(*id) != unlisted
                        && crate::territory::runpod_country(id).is_some_and(|c| countries.contains(&c.as_str()))
                }
                None => true,
            })
            .map(|(id, stock)| json!({"id": id, "name": id, "availability": stock}))
            .collect();
        gpu["dataCenters"] = json!(sites);
    }
    if countries.is_some() {
        gpus.retain(|gpu| !gpu["dataCenters"].as_array().unwrap().is_empty());
    }
    catalog
}

fn serve(account: Arc<Mutex<Account>>) -> (String, Seen) {
    stand_in::serve(move |method, path, body| {
        let mut account = account.lock().unwrap();
        let pod_id = path
            .strip_prefix("/pods/")
            .map(|rest| rest.split('/').next().unwrap().to_string());
        if pod_id.is_some() && account.conflict == Some(method) {
            return (409, json!({"title": "Conflict", "detail": "pod is terminating"}));
        }
        match (method, path) {
            ("GET", path) if path.starts_with("/catalog/gpus?") => (200, catalog_for(path, account.unlisted)),
            ("GET", "/pods") => (200, json!({"pods": account.pods})),
            ("POST", "/pods") => {
                if let Some(refusal) = account.refuse.clone() {
                    return refusal;
                }
                let side = body["cloud"].as_str().unwrap().to_ascii_lowercase();
                let listed = catalog()["gpus"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|g| g["id"] == body["gpu"]["id"])
                    .map(|g| g["price"][&side].clone());
                account.made += 1;
                let pod = json!({
                    "id": format!("pod{}", account.made), "name": body["name"], "status": "RUNNING",
                    "image": body["image"], "stopAt": body["stopAt"],
                    "dataCenterId": account.land.clone().unwrap_or_else(|| match body["dataCenterIds"][0].is_string() {
                        true => body["dataCenterIds"][0].clone(),
                        false => json!("EU-RO-1"),
                    }),
                    "cost": account.cost.map_or(listed.unwrap_or(Value::Null), |cost| json!(cost)),
                    "ssh": {"direct": {"host": "203.0.113.7", "port": 40022, "username": "root"}},
                });
                account.pods.push(pod.clone());
                if account.lose_answer {
                    return (502, json!({"code": "bad_gateway"}));
                }
                (201, pod)
            }
            ("GET", _) if pod_id.is_some() => match account.pods.iter().find(|p| p["id"] == pod_id.as_deref().unwrap())
            {
                Some(pod) => (200, pod.clone()),
                None => (404, json!({"code": "not_found"})),
            },
            ("POST", path) if path.ends_with("/action") && body["action"] == "terminate" => {
                account.pods.retain(|p| p["id"] != pod_id.as_deref().unwrap());
                (204, Value::Null)
            }
            _ => (400, json!({"code": "unexpected"})),
        }
    })
}

/// The balance, and a Pod's SSH: a launcher that answers once started.
struct Fake {
    balance: Cell<f64>,
    ssh_up: Cell<bool>,
    /// Whether this machine has a usable SSH key.
    key: Cell<bool>,
    launched: Cell<bool>,
    status: RefCell<Value>,
    /// Every program handed to a Pod, with the token that rode ahead of it.
    calls: RefCell<Vec<(String, String)>>,
}

impl Fake {
    fn new() -> Fake {
        Fake {
            balance: Cell::new(25.0),
            ssh_up: Cell::new(true),
            key: Cell::new(true),
            launched: Cell::new(false),
            status: RefCell::new(
                json!({"state": "running", "stage": "install", "elapsed_s": 5, "remaining_s": 3000,
                "gpu": {"name": "NVIDIA GeForce RTX 4090", "memory_used_mib": 10, "memory_total_mib": 24564},
                "storage": {"state": "ok", "uploaded": 1}, "stdout": "log line", "hostname": "private"}),
            ),
            calls: RefCell::new(Vec::new()),
        }
    }

    fn programs(&self, word: &str) -> Vec<(String, String)> {
        let calls = self.calls.borrow();
        calls
            .iter()
            .filter(|(_, program)| program.contains(word))
            .cloned()
            .collect()
    }
}

impl Outside for Fake {
    fn balance_usd(&self) -> Result<f64> {
        Ok(self.balance.get())
    }

    fn public_key(&self) -> Result<String> {
        match self.key.get() {
            true => Ok(PUBLIC_KEY.into()),
            false => bail!("id_test is not an SSH private key"),
        }
    }

    fn send(
        &self,
        _: &Instance,
        path: &std::path::Path,
        remote: &str,
        size: u64,
        sha: &str,
        _: Duration,
    ) -> Result<()> {
        let bytes = std::fs::read(path)?;
        assert_eq!(size, bytes.len() as u64);
        assert_eq!(sha, format!("{:x}", Sha256::digest(bytes)));
        self.calls.borrow_mut().push((String::new(), remote.to_owned()));
        Ok(())
    }
    fn python(&self, _: &Instance, token: &str, program: &str) -> Result<String> {
        ensure!(self.ssh_up.get(), "ssh: connection refused");
        self.calls.borrow_mut().push((token.to_string(), program.to_string()));
        Ok(if program.contains("b64encode(block)") {
            json!({"data":"YWJj","size":3,"digest": if self.status.borrow()["corrupt"] == true {"bad".to_string()} else {format!("{:x}",Sha256::digest(b"abc"))}}).to_string()
        } else if program.contains("'--status'") {
            match self.launched.get() {
                true => self.status.borrow().to_string(),
                false => String::new(),
            }
        } else if program.contains("'--upload'") {
            json!({"state": "ok", "uploaded": 2}).to_string()
        } else {
            self.launched.set(true);
            json!({"launcher_pid": 77}).to_string()
        })
    }
}

struct World {
    ops: Ops,
    runpod: Runpod,
    account: Arc<Mutex<Account>>,
    seen: Seen,
    fake: Fake,
}

fn world_as(actor: &str, more: &[(&str, &str)]) -> World {
    let account = Arc::new(Mutex::new(Account::default()));
    let (api, seen) = serve(account.clone());
    let key = crate::folders::sandbox().unwrap().join("id_batch_test");
    let key = key.to_string_lossy().into_owned();
    let mut pairs = vec![
        ("RUNPOD_API_KEY", "rpa_test"),
        ("MODELPNT_RUNPOD_API", api.as_str()),
        ("SSH_KEY_PATH", key.as_str()),
        (STORAGE_TOKEN, TOKEN),
    ];
    pairs.extend_from_slice(more);
    let settings = crate::settings::Settings::from_pairs(&pairs);
    World {
        runpod: Runpod::new(&settings).unwrap(),
        ops: Ops {
            settings,
            ledger: crate::ledger::Ledger::in_memory().unwrap(),
            actor: actor.into(),
            recipe: None,
            db_path: "unused.sqlite3".into(),
        },
        account,
        seen,
        fake: Fake::new(),
    }
}

fn world() -> World {
    world_as("cli:script", &[])
}

fn args(extra: Value) -> Value {
    let mut args = json!({"recipe": PLAIN, "bucket": "art-bucket", "prefix": "art/stump-01", "max_run_s": 3600});
    args.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    args
}

impl World {
    /// An agent's short call: one look at the Pod, then an answer.
    fn run(&self, extra: Value) -> Result<Value> {
        run(&self.ops, &self.runpod, &self.fake, &job(&args(extra))?, Duration::ZERO)
    }

    fn show(&self, batch_id: &Value, extra: Value) -> Result<Value> {
        let mut args = json!({"batch_id": batch_id});
        args.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        show(&self.ops, &self.runpod, &self.fake, &args)
    }

    fn pods(&self) -> Vec<Value> {
        self.account.lock().unwrap().pods.clone()
    }

    fn asked_count(&self) -> usize {
        self.seen.lock().unwrap().len()
    }

    /// Every request RunPod's stand-in received, as text.
    fn asked(&self) -> String {
        format!("{:?}", self.seen.lock().unwrap())
    }

    fn created(&self) -> Vec<Value> {
        let seen = self.seen.lock().unwrap();
        seen.iter()
            .filter(|(method, path, _)| method == "POST" && path == "/pods")
            .map(|(_, _, body)| body.clone())
            .collect()
    }

    fn events(&self) -> String {
        format!("{:?}", self.ops.ledger.events(None, 200).unwrap())
    }

    /// Each run's state, newest first.
    fn states(&self) -> Vec<String> {
        let runs = runs(&self.ops).unwrap();
        runs.iter()
            .map(|run| run["state"].as_str().unwrap().to_string())
            .collect()
    }

    /// Move a run's delete-by time into the past.
    fn expire(&self, batch_id: &Value) {
        let mut run = find_run(&self.ops, batch_id.as_str().unwrap()).unwrap();
        run.note(&self.ops, None, json!({"stop_at_unix": now() - 5.0})).unwrap();
    }
}

fn offers_of(world: &World, secure: bool) -> Vec<GpuType> {
    anywhere(&world.runpod, secure).unwrap()
}

#[test]
fn the_cheapest_gpu_with_the_memory_is_chosen_preferring_community_cloud() {
    let world = world();
    let all = offers_of(&world, false);
    let pick = |extra: Value, offers: &[GpuType]| choose(&job(&args(extra)).unwrap(), offers);
    // The recipe needs 11 GB: the 6 GB card is too small, the A5000 is out of
    // stock, and the A40 is on Secure only. The 4090 beats the dearer A4000.
    let choice = pick(json!({}), &all).unwrap();
    let best = &choice.chosen;
    assert_eq!(
        (best.id.as_str(), best.cloud.as_str(), best.usd_per_hour),
        (RTX4090, "COMMUNITY", 0.31)
    );
    let next = choice.runner_up.unwrap();
    assert_eq!(
        (next.id.as_str(), next.cloud.as_str(), next.usd_per_hour),
        ("NVIDIA RTX A4000", "COMMUNITY", 0.34)
    );
    // Two on Community, and the 4090, A4000 and A40 on Secure.
    assert_eq!(choice.candidates, 5);
    // Secure only when asked: there the A4000 is the cheapest that fits.
    let secure = pick(json!({"secure": true}), &offers_of(&world, true)).unwrap();
    assert_eq!(
        (secure.chosen.id.as_str(), secure.chosen.cloud.as_str()),
        ("NVIDIA RTX A4000", "SECURE")
    );
    assert_eq!(secure.runner_up.unwrap().id, "NVIDIA A40");
    assert!(
        pick(json!({"secure": true}), &all).unwrap().chosen.cloud == "SECURE",
        "Community offers are passed over"
    );
    // Community has nothing that fits: Secure is the fallback.
    let no_community: Vec<GpuType> = all.iter().filter(|g| g.cloud == "SECURE").cloned().collect();
    assert_eq!(pick(json!({}), &no_community).unwrap().chosen.cloud, "SECURE");
    // A named GPU replaces the search, by id or by name, not the memory check.
    let named = pick(json!({"gpu": "rtx a4000"}), &all).unwrap();
    assert_eq!(
        (named.chosen.id.as_str(), named.chosen.usd_per_hour),
        ("NVIDIA RTX A4000", 0.34)
    );
    let refused = |extra: Value| pick(extra, &all).err().unwrap().to_string();
    assert!(
        refused(json!({"gpu": "NVIDIA RTX A2000"})).contains("has 6 GB and recipe stable-point-aware-3d needs 11 GB")
    );
    assert!(refused(json!({"gpu": "NVIDIA RTX A5000"})).contains("no `NVIDIA RTX A5000` with stock"));
    assert!(refused(json!({"gpu": "H900"})).contains("no `H900`"));
    // A recipe's own list narrows the search.
    let mut hinted = job(&args(json!({}))).unwrap();
    hinted.recipe.runpod_gpus = vec!["NVIDIA A40".into(), "NVIDIA RTX A2000".into()];
    assert_eq!(choose(&hinted, &all).unwrap().chosen.id, "NVIDIA A40");
    hinted.recipe.runpod_gpus = vec!["NVIDIA RTX A2000".into()];
    let error = choose(&hinted, &all).err().unwrap().to_string();
    assert!(
        error.contains("11 GB") && error.contains("runpod_gpus (NVIDIA RTX A2000)"),
        "{error}"
    );
    // More memory than anything offered: refused, not rounded down.
    hinted.recipe.runpod_gpus.clear();
    hinted.recipe.min_vram_gb = 80;
    assert!(choose(&hinted, &all).is_err());
}

#[test]
fn a_recipe_is_never_placed_on_a_card_newer_than_its_pinned_build_or_on_one_not_known() {
    let world = world();
    // TRELLIS.2 pins torch 2.6.0 from the cu124 index: 24 GB, cards up to 9.0.
    let trellis = concat!(env!("CARGO_MANIFEST_DIR"), "/recipes/trellis2-512/recipe.ini");
    let limited = job(&args(json!({"recipe": trellis}))).unwrap();
    assert_eq!(limited.recipe.max_cuda_capability, Some(90));
    // Secure Cloud's cheapest 24 GB card is a Blackwell one, and there is a
    // cheaper card still that nobody has entered in the table.
    let card = |id: &str, usd: f64| GpuType {
        id: id.into(),
        name: id.trim_start_matches("NVIDIA ").into(),
        vram_gb: 24,
        cloud: "SECURE".into(),
        usd_per_hour: usd,
        stock: "HIGH".into(),
        data_centers: Vec::new(),
    };
    let blackwell = "NVIDIA RTX PRO 4000 Blackwell";
    let offers = [
        card("NVIDIA Mystery 9000", 0.10),
        card(blackwell, 0.20),
        card("NVIDIA GeForce RTX 5090", 0.30),
        card("NVIDIA RTX A5000", 0.36),
    ];
    let choice = choose(&limited, &offers).unwrap();
    assert_eq!((choice.chosen.id.as_str(), choice.candidates), ("NVIDIA RTX A5000", 1));
    // The plan's list says why each was passed over: too new, or not known.
    assert_eq!(
        json!(ruled_out_by_build(&limited, &offers)),
        json!({"NVIDIA GeForce RTX 5090": "12.0", "NVIDIA Mystery 9000": "not known", blackwell: "12.0"})
    );
    // Naming the card does not get round it, by id or by name.
    for asked in [blackwell, "RTX PRO 4000 Blackwell"] {
        let named = job(&args(json!({"recipe": trellis, "gpu": asked}))).unwrap();
        let refused = choose(&named, &offers).err().unwrap().to_string();
        assert!(
            refused.contains("a CUDA compute capability 12.0 card")
                && refused.contains("up to CUDA compute capability 9.0"),
            "{refused}"
        );
    }
    let named = job(&args(json!({"recipe": trellis, "gpu": "NVIDIA Mystery 9000"}))).unwrap();
    let refused = choose(&named, &offers).err().unwrap().to_string();
    assert!(refused.contains("generation modelpnt does not know"), "{refused}");
    // With nothing older in stock the run is refused, and says why.
    let refused = choose(&limited, &offers[..3]).err().unwrap().to_string();
    assert!(
        refused.contains("pinned build runs on (CUDA compute capability up to 9.0)"),
        "{refused}"
    );
    // A recipe that states no limit takes the cheapest, as before.
    let free = job(&args(json!({}))).unwrap();
    assert_eq!(choose(&free, &offers).unwrap().chosen.id, "NVIDIA Mystery 9000");
    assert!(ruled_out_by_build(&free, &offers).is_empty());
    // The plan says where the build stops and what that ruled out.
    let planned = plan(&world.ops, &world.runpod, &world.fake, &limited).unwrap();
    assert_eq!(planned["max_cuda_capability"], "9.0");
    assert_eq!(planned["gpus_ruled_out_by_build"], json!({}));
    assert_eq!(planned["gpu"]["gpu"], RTX4090);
}

#[test]
fn the_most_a_run_can_cost_is_its_price_for_every_second_it_may_exist() {
    assert_eq!(cents_up(max_cost_usd(0.31, 3600)), 0.31);
    assert_eq!(cents_up(max_cost_usd(0.31, 7200)), 0.62);
    assert_eq!(cents_up(max_cost_usd(0.31, 600)), 0.06, "5.17 cents is shown as 6");
    assert_eq!(cents_up(max_cost_usd(1.99, MAX_RUN_S)), 23.88);
    // The workload stops ahead of the Pod, so the last upload fits inside.
    assert_eq!(
        (upload_grace_s(600), upload_grace_s(3600), upload_grace_s(MAX_RUN_S)),
        (120, 360, 600)
    );
    let gpu = offers_of(&world(), false)
        .into_iter()
        .find(|g| g.id == RTX4090)
        .unwrap();
    assert!(check_balance(&gpu, 3600, 0.31).is_ok());
    let error = check_balance(&gpu, 7200, 0.61).unwrap_err().to_string();
    assert!(
        error.contains("up to $0.62") && error.contains("balance is $0.61") && error.contains("never"),
        "{error}"
    );
    // RunPod wants an hour's credit even for a shorter run.
    let error = check_balance(&gpu, 600, 0.30).unwrap_err().to_string();
    assert!(error.contains("hour's credit"), "{error}");
    let refused = |extra: Value| job(&args(extra)).err().unwrap().to_string();
    assert!(refused(json!({"max_run_s": 599})).contains("600 to 43200"));
    assert!(refused(json!({"max_run_s": MAX_RUN_S + 1})).contains("600 to 43200"));
    assert!(refused(json!({"max_run_s": null})).contains("max_run_s"));
    assert!(refused(json!({"bucket": "gs://art"})).contains("bucket"));
    assert!(refused(json!({"prefix": "../p"})).contains("prefix"));
    let endpoint = concat!(env!("CARGO_MANIFEST_DIR"), "/recipes/qwen4-35b-a3b/recipe.ini");
    let error = format!("{:#}", job(&args(json!({"recipe": endpoint}))).err().unwrap());
    assert!(error.contains("serves an endpoint"), "{error}");
}

#[test]
fn a_plan_shows_the_gpu_its_price_the_runner_up_and_the_most_it_can_cost_and_creates_nothing() {
    let world = world();
    let work = job(&args(json!({"max_run_s": 7200}))).unwrap();
    let planned = plan(&world.ops, &world.runpod, &world.fake, &work).unwrap();
    assert_eq!(planned["gpu"]["gpu"], RTX4090);
    assert_eq!(planned["gpu"]["usd_per_hour"], 0.31);
    assert_eq!(planned["gpu"]["cloud"], "COMMUNITY");
    assert_eq!(planned["gpu"]["vram_gb"], 24);
    assert_eq!(planned["runner_up"]["gpu"], "NVIDIA RTX A4000");
    assert_eq!(planned["runner_up"]["usd_per_hour"], 0.34);
    assert_eq!(planned["max_cost_usd"], 0.62);
    assert_eq!(
        (&planned["balance_usd"], &planned["affordable"]),
        (&json!(25.0), &json!(true))
    );
    assert_eq!(
        (&planned["max_run_s"], &planned["work_s"]),
        (&json!(7200), &json!(6600))
    );
    assert_eq!((&planned["disk_gb"], &planned["image"]), (&json!(80), &json!(IMAGE)));
    assert!(IMAGE.starts_with("runpod/pytorch:") && IMAGE.contains("@sha256:"));
    assert!(planned["image_note"].as_str().unwrap().starts_with("UNVERIFIED"));
    assert_eq!(planned["recipe"]["output_use"], "owner-accepted");
    let name = planned["pod_name"].as_str().unwrap();
    assert!(
        name.starts_with("modelpnt-batch-stable-point-aware-3d-b-RUN-until-"),
        "{name}"
    );
    // The scripts are named by their digest, never copied into a plan.
    assert_eq!(planned["sha256"].as_str().unwrap().len(), 64);
    assert!(!planned.to_string().contains("import "));
    world.fake.balance.set(0.5);
    let poor = plan(&world.ops, &world.runpod, &world.fake, &work).unwrap();
    assert_eq!(poor["affordable"], false);
    // Only the catalog was read: no Pod, no ledger row, nothing on a Pod.
    assert!(world.created().is_empty() && world.pods().is_empty());
    assert!(world.ops.ledger.events(None, 10).unwrap().is_empty());
    assert!(world.fake.calls.borrow().is_empty());
}

#[test]
fn a_run_that_can_cost_more_than_the_balance_is_refused_before_anything_is_created() {
    let world = world();
    world.fake.balance.set(0.30);
    let error = world.run(json!({})).unwrap_err().to_string();
    assert!(
        error.contains("up to $0.31") && error.contains("balance is $0.30"),
        "{error}"
    );
    assert!(error.contains("modelpnt never does"), "it never adds credit: {error}");
    assert!(world.created().is_empty() && world.pods().is_empty());
    assert!(world.ops.ledger.events(None, 10).unwrap().is_empty());
    // Enough for the run as asked, to the cent.
    world.fake.balance.set(0.31);
    assert_eq!(world.run(json!({})).unwrap()["state"], "running");
    // Nothing about billing was ever asked of RunPod, let alone changed.
    let asked = world.asked();
    assert!(!asked.contains("billing") && !asked.contains("PATCH"), "{asked}");
}

#[test]
fn an_agents_run_reserves_its_whole_cost_and_is_refused_over_the_compute_budget() {
    // 20 cents left: a 31 cent run does not fit, and no Pod is made.
    let world = world_as("mcp:test", &[]);
    world.ops.ledger.set_budget(20, 100).unwrap();
    let error = world.run(json!({})).unwrap_err().to_string();
    assert!(error.contains("exceeds the remaining ledger budget"), "{error}");
    assert!(world.created().is_empty() && world.pods().is_empty());
    assert_eq!(world.ops.ledger.budget().unwrap()["reserved_cents"], 0);
    // A GPU dearer per hour than the allowance's rate is refused too.
    world.ops.ledger.set_budget(10_000, 30).unwrap();
    let error = world.run(json!({})).unwrap_err().to_string();
    assert!(error.contains("exceeds the ledger budget's hourly rate"), "{error}");
    assert!(world.created().is_empty());
    // Room for it: the price for every second up to the stop time is
    // reserved, not the allowance's whole hourly rate.
    world.ops.ledger.set_budget(100, 100).unwrap();
    let started = world.run(json!({})).unwrap();
    assert_eq!(started["state"], "running");
    assert_eq!(world.ops.ledger.budget().unwrap()["reserved_cents"], 31);
    assert!(world.events().contains("compute-reservation"));
    // The person at a terminal is not an agent: nothing is reserved.
    let person = world_as(crate::ops::PERSON, &[]);
    person.ops.ledger.set_budget(1, 1).unwrap();
    assert_eq!(person.run(json!({})).unwrap()["state"], "running");
    assert_eq!(person.ops.ledger.budget().unwrap()["reserved_cents"], 0);
}

#[test]
fn a_pod_dearer_than_the_price_reserved_is_terminated_at_once() {
    let world = world_as("mcp:test", &[]);
    world.ops.ledger.set_budget(1000, 100).unwrap();
    world.account.lock().unwrap().cost = Some(0.50);
    let error = format!("{:#}", world.run(json!({})).unwrap_err());
    assert!(error.contains("hourly price outside the reserved rate"), "{error}");
    assert!(error.contains("its Pod was terminated"), "{error}");
    assert_eq!(world.created().len(), 1);
    assert!(world.pods().is_empty(), "the Pod is gone");
    assert_eq!(world.states(), ["failed"]);
    assert!(world.ops.ledger.working_pods().unwrap().is_empty());
    assert!(world.fake.calls.borrow().is_empty(), "nothing was handed to it");
}

#[test]
fn the_storage_token_reaches_the_pod_on_standard_input_and_nothing_else() {
    let world = world_as("mcp:test", &[]);
    let started = world.run(json!({})).unwrap();
    let batch_id = &started["batch_id"];
    let shown = world
        .show(batch_id, json!({"upload": true, "output": "result.json"}))
        .unwrap();
    // RunPod's API saw no token: not in the Pod's environment, its
    // command, its name or any other request.
    let created = world.created();
    assert_eq!(created.len(), 1);
    assert_eq!(
        created[0]["env"],
        json!({"PUBLIC_KEY": PUBLIC_KEY}),
        "a public key and nothing else"
    );
    assert!(created[0].get("mounts").is_none());
    assert!(!world.asked().contains("SENTINEL"));
    // Nor did the ledger, a result, or the Pod's own command.
    for text in [
        world.events(),
        started.to_string(),
        shown.to_string(),
        format!("{:?}", runs(&world.ops).unwrap()),
        pod_command("b-0123456789ab", 0.0, 0.0).join(" "),
        STUB.to_string(),
    ] {
        assert!(!text.contains("SENTINEL"), "{text}");
    }
    // It rode ahead of exactly two programs, on standard input: the one
    // that starts the launcher, and the upload asked for later. It is in
    // no program's text, so in no file the program writes.
    let calls = world.fake.calls.borrow();
    assert!(calls.iter().all(|(_, program)| !program.contains("SENTINEL")));
    let with_token: Vec<&str> = calls
        .iter()
        .filter(|(token, _)| !token.is_empty())
        .map(|(token, program)| {
            assert_eq!(token, TOKEN);
            if program.contains("'--upload'") {
                "upload"
            } else {
                "start"
            }
        })
        .collect();
    assert_eq!(with_token, ["start", "upload"]);
    // The launcher takes it from the pipe the program opens.
    assert!(
        calls
            .iter()
            .any(|(_, p)| p.contains("stdin=subprocess.PIPE") && p.contains("_mp_token"))
    );
    assert!(STUB.contains("_mp_token=sys.stdin.readline()"));
    drop(calls);
    // No Hugging Face key and no RunPod key go anywhere near the Pod.
    let hf = world_as("cli:script", &[("HF_TOKEN", "hf_SENTINEL-hub-key")]);
    hf.run(json!({})).unwrap();
    for (token, program) in hf.fake.calls.borrow().iter() {
        assert!(!program.contains("hf_SENTINEL") && !program.contains("rpa_test") && !token.contains("hf_"));
    }
    assert!(!hf.asked().contains("hf_SENTINEL") && !hf.events().contains("SENTINEL"));
}

#[test]
fn a_run_is_refused_before_any_pod_when_this_machine_has_no_usable_ssh_key() {
    let world = world();
    world.fake.key.set(false);
    let error = world.run(json!({})).unwrap_err().to_string();
    assert!(error.contains("not an SSH private key"), "{error}");
    assert!(world.created().is_empty() && world.pods().is_empty());
    assert!(world.ops.ledger.events(None, 10).unwrap().is_empty());
    // The plan says so too, ahead of the spend.
    let work = job(&args(json!({}))).unwrap();
    let planned = plan(&world.ops, &world.runpod, &world.fake, &work).unwrap();
    assert!(planned["ssh_key"].as_str().unwrap().contains("not an SSH private key"));
    world.fake.key.set(true);
    let planned = plan(&world.ops, &world.runpod, &world.fake, &work).unwrap();
    assert_eq!(planned["ssh_key"], "ok");
    assert!(planned["boot"].as_str().unwrap().contains("20 minutes"));
}

#[test]
fn a_run_without_a_storage_token_or_with_a_malformed_one_is_refused_and_never_echoed() {
    let none = world_as("cli:script", &[(STORAGE_TOKEN, "")]);
    let error = none.run(json!({})).unwrap_err().to_string();
    assert!(error.contains(STORAGE_TOKEN), "{error}");
    assert!(none.created().is_empty());
    // The name Colab runs used still works.
    let old = world_as("cli:script", &[(STORAGE_TOKEN, ""), ("COLAB_STORAGE_TOKEN", TOKEN)]);
    assert_eq!(old.run(json!({})).unwrap()["state"], "running");
    assert_eq!(old.fake.programs("launcher_pid")[0].0, TOKEN);
    // A token that could break out of a line is refused without being shown.
    let bad = world_as("cli:script", &[(STORAGE_TOKEN, "SENTINEL'; import os")]);
    let error = format!("{:#}", bad.run(json!({})).unwrap_err());
    assert!(
        error.contains("invalid storage token") && !error.contains("SENTINEL"),
        "{error}"
    );
    assert!(bad.created().is_empty() && !bad.events().contains("SENTINEL"));
}

#[test]
fn the_pod_is_named_for_its_owner_run_and_delete_by_time_and_ends_itself() {
    let world = world();
    let before = now();
    let started = world.run(json!({})).unwrap();
    let batch_id = started["batch_id"].as_str().unwrap();
    assert!(batch_id.starts_with("b-") && batch_id.len() == 14, "{batch_id}");
    let pod = &world.created()[0];
    // Readable from `instance list`: modelpnt, the recipe, the run, and when.
    let name = pod["name"].as_str().unwrap();
    let stop_at = started["stop_at"].as_str().unwrap();
    let until: String = stop_at.chars().filter(char::is_ascii_alphanumeric).collect();
    assert_eq!(
        name,
        format!(
            "modelpnt-batch-stable-point-aware-3d-{batch_id}-until-{}",
            until.to_ascii_lowercase()
        )
    );
    assert_eq!(
        pod_name(
            "a-recipe-with-a-very-long-name-indeed",
            "b-0123456789ab",
            1_800_000_000.0
        ),
        "modelpnt-batch-a-recipe-with-a-very-lon-b-0123456789ab-until-20270115t080000z"
    );
    // RunPod's own clock, and the Pod's own command, both hold the limit.
    assert_eq!(pod["stopAt"], stop_at);
    assert_eq!(pod["restarts"], json!({"policy": "NEVER", "terminateOnExit": true}));
    let detail = &find_run(&world.ops, batch_id).unwrap().detail;
    let stop = detail["stop_at_unix"].as_f64().unwrap();
    assert!((before + 3599.0..=now() + 3600.0).contains(&stop), "{stop}");
    let command = pod["cmd"][1].as_str().unwrap();
    assert_eq!(pod["entrypoint"], json!(["/bin/bash"]));
    assert!(command.contains(&format!("-ge {}", stop as i64)), "{command}");
    assert!(
        command.contains(&format!("-e '/root/modelpnt/{batch_id}/release'")),
        "{command}"
    );
    assert!(command.ends_with("exit 0"));
    // Nor does it idle to the limit when nobody comes back to start the
    // run: with no run folder at the start-by time, it exits as well.
    let start_by = detail["start_by_unix"].as_f64().unwrap();
    assert!((before + 1199.0..=now() + 1200.0).contains(&start_by), "{start_by}");
    assert!(
        command.contains(&format!(
            "{{ [ \"$(date +%s)\" -ge {} ] && [ ! -d '/root/modelpnt/{batch_id}' ]; }}",
            start_by as i64
        )),
        "{command}"
    );
    // A run shorter than the start limit has only its own limit.
    let short = pod_command("b-x", 500.0_f64.min(1200.0), 500.0);
    assert!(short[2].contains("-ge 500 ] && [ ! -d"), "{short:?}");
    // One GPU, container disk only, the pinned image, nothing else.
    assert_eq!(pod["gpu"], json!({"id": RTX4090, "count": 1}));
    assert_eq!(
        (&pod["cloud"], &pod["disk"], &pod["image"]),
        (&json!("COMMUNITY"), &json!(80), &json!(IMAGE))
    );
    assert!(!world.asked().contains("network-volumes"));
    // The launcher is told the same release file, and to stop the work
    // early enough to upload inside the limit.
    let (_, program) = &world.fake.programs("launcher_pid")[0];
    assert!(program.contains(&format!("'/root/modelpnt/{batch_id}'")));
    let file = job_file(detail, &job(&args(json!({}))).unwrap().recipe, "run.py");
    assert_eq!(file["release_file"], format!("/root/modelpnt/{batch_id}/release"));
    assert_eq!(file["stop_at_unix"], stop - 360.0);
    assert_eq!(
        (&file["run_id"], &file["colab_id"]),
        (&json!(batch_id), &json!(batch_id))
    );
    assert_eq!(
        (&file["out_name"], &file["inputs"][0], &file["bucket"]),
        (&json!("out"), &json!("source.png"), &json!("art-bucket"))
    );
    assert!(LAUNCHER.contains("release_file"));
    // `status` shows the Pod while it may bill.
    let working = world.ops.ledger.working_pods().unwrap();
    assert_eq!(working[0].pod_id, "pod1");
    assert_eq!(working[0].purpose, format!("batch {batch_id}"));
    // The same bucket folder cannot be given to a second run meanwhile.
    let again = world.run(json!({})).unwrap_err().to_string();
    assert!(again.contains(batch_id) && again.contains("already running"), "{again}");
    assert_eq!(world.created().len(), 1);
}

#[test]
fn show_reads_a_run_and_terminates_the_pod_once_it_ended_with_its_outputs_stored() {
    let world = world();
    let started = world.run(json!({})).unwrap();
    let batch_id = &started["batch_id"];
    let shown = world.show(batch_id, json!({})).unwrap();
    assert_eq!(
        (&shown["state"], &shown["stage"]),
        (&json!("running"), &json!("install"))
    );
    assert_eq!(shown["gpu"]["memory_total_mib"], 24564);
    assert_eq!(shown["stdout"], "log line");
    // Only what the launcher is known to report is passed on.
    assert!(shown.get("hostname").is_none());
    assert_eq!(world.pods().len(), 1);
    // Ended, but an upload failed: the Pod stays for a fresh token.
    *world.fake.status.borrow_mut() =
        json!({"state": "finished", "exit_code": 0, "storage": {"state": "failed", "code": 401}});
    // The read sends a fresh token unasked, once; here that did not help.
    let shown = world.show(batch_id, json!({})).unwrap();
    assert_eq!(shown["state"], "finished");
    assert!(shown["next"].as_str().unwrap().contains("upload"));
    assert_eq!(world.pods().len(), 1);
    let uploads = world.fake.programs("'--upload'");
    assert_eq!((uploads.len(), uploads[0].0.as_str()), (1, TOKEN));
    // Stored: the Pod is terminated here too, not left to end itself.
    world.fake.status.borrow_mut()["storage"] = json!({"state": "ok", "uploaded": 4});
    let shown = world.show(batch_id, json!({"upload": true})).unwrap();
    assert_eq!((&shown["state"], &shown["pod"]), (&json!("finished"), &json!("gone")));
    assert!(shown.get("next").is_none());
    assert!(world.pods().is_empty());
    assert!(world.ops.ledger.working_pods().unwrap().is_empty());
    assert_eq!(world.states(), ["finished"]);
    // Afterwards the ledger answers, and RunPod is not asked again.
    let before = world.asked_count();
    assert_eq!(world.show(batch_id, json!({})).unwrap()["state"], "finished");
    assert_eq!(world.asked_count(), before);
    assert!(world.show(&json!("b-nope"), json!({})).is_err());
    assert!(world.show(batch_id, json!({"output": "../x"})).is_err());
}

#[test]
fn a_pod_that_ended_itself_is_closed_with_what_its_launcher_stored() {
    let (gcs, store) = crate::standin::bucket();
    let world = world_as(
        "cli:script",
        &[
            ("GOOGLE_ACCESS_TOKEN", "google-stand-in"),
            ("MODELPNT_GOOGLE_STORAGE_API", &gcs),
        ],
    );
    let started = world.run(json!({})).unwrap();
    let batch_id = started["batch_id"].as_str().unwrap();
    // The launcher finished, uploaded and released the Pod between looks.
    let status = json!({"run_id": batch_id, "state": "failed", "exit_code": 3, "stage": "generate",
        "storage": {"state": "ok"}, "pid": 9});
    store
        .lock()
        .unwrap()
        .stage("art/stump-01/out/status.json", status.to_string().as_bytes(), &[]);
    world.account.lock().unwrap().pods.clear();
    world.fake.calls.borrow_mut().clear();
    let shown = world.show(&json!(batch_id), json!({})).unwrap();
    assert_eq!(
        (&shown["state"], &shown["exit_code"], &shown["stage"]),
        (&json!("failed"), &json!(3), &json!("generate"))
    );
    assert_eq!(
        (&shown["pod"], &shown["results"]),
        (&json!("gone"), &json!("gs://art-bucket/art/stump-01/out/"))
    );
    assert!(shown.get("pid").is_none());
    assert!(
        world.fake.calls.borrow().is_empty(),
        "nothing is run on a Pod that is not there"
    );
    assert!(world.ops.ledger.working_pods().unwrap().is_empty());
    assert_eq!(world.states(), ["failed"]);
    // Another run's status in the same folder says nothing about this one,
    // and a Pod RunPod stopped is terminated, not left listed.
    let started = world.run(json!({})).unwrap();
    world.account.lock().unwrap().pods[0]["status"] = json!("EXITED");
    let shown = world.show(&started["batch_id"], json!({})).unwrap();
    assert_eq!(
        (&shown["state"], &shown["pod"]),
        (&json!("interrupted"), &json!("gone"))
    );
    assert!(world.pods().is_empty());
}

#[test]
fn a_pod_caught_in_the_middle_of_ending_is_reported_as_ending_not_as_an_error() {
    let world = world();
    let started = world.run(json!({})).unwrap();
    let batch_id = &started["batch_id"];
    let show = |world: &World| {
        let args = json!({"batch_id": batch_id});
        or_ending(&world.ops, &args, world.show(batch_id, json!({})))
    };
    // The run finished and released its Pod; RunPod is shutting it down
    // and refuses the terminate this read sends as well.
    *world.fake.status.borrow_mut() = json!({"state": "finished", "exit_code": 0, "storage": {"state": "ok"}});
    world.account.lock().unwrap().conflict = Some("POST");
    let shown = show(&world).unwrap();
    assert_eq!((&shown["state"], &shown["pod"]), (&json!("finished"), &json!("ending")));
    let next = shown["next"].as_str().unwrap();
    assert!(
        next.contains("Nothing failed") && next.contains("show_batch again"),
        "{next}"
    );
    // Nothing is marked as a teardown that failed, and the Pod stays in
    // `status` until it is seen gone.
    let working = world.ops.ledger.working_pods().unwrap();
    assert!(working.len() == 1 && working[0].teardown_error.is_none());
    // The next read finds it gone and closes the record.
    world.account.lock().unwrap().conflict = None;
    world.account.lock().unwrap().pods.clear();
    let shown = show(&world).unwrap();
    assert_eq!((&shown["state"], &shown["pod"]), (&json!("finished"), &json!("gone")));
    assert!(world.ops.ledger.working_pods().unwrap().is_empty());

    // The same when it is the read of the Pod that RunPod refuses, before
    // anything was learned of the run's end: the run is `ending`.
    let started = world.run(json!({})).unwrap();
    let batch_id = &started["batch_id"];
    let show = |world: &World| {
        let args = json!({"batch_id": batch_id});
        or_ending(&world.ops, &args, world.show(batch_id, json!({})))
    };
    world.account.lock().unwrap().conflict = Some("GET");
    let shown = show(&world).unwrap();
    assert_eq!((&shown["state"], &shown["pod"]), (&json!("ending"), &json!("ending")));
    // A stop meanwhile is not an error either, and claims nothing.
    world.account.lock().unwrap().conflict = Some("POST");
    let args = json!({"batch_id": batch_id});
    let stopped = or_ending(&world.ops, &args, stop(&world.ops, &world.runpod, &args)).unwrap();
    assert_eq!(
        (&stopped["state"], &stopped["pod"]),
        (&json!("ending"), &json!("ending"))
    );
    // Past its time and still refusing: the sweep leaves it for the next
    // command instead of failing this one.
    world.expire(batch_id);
    assert!(sweep(&world.ops, &world.runpod).unwrap().is_empty());
    world.account.lock().unwrap().conflict = None;
    assert_eq!(sweep(&world.ops, &world.runpod).unwrap().len(), 1);
    // Any other refusal is still an error.
    let other = anyhow!(provider::ProviderError {
        status: 500,
        code: "oops".into(),
        capacity: false
    });
    assert!(or_ending(&world.ops, &args, Err(other)).is_err());
}

#[test]
fn a_run_past_its_delete_by_time_is_terminated_by_the_next_command() {
    let world = world();
    let started = world.run(json!({})).unwrap();
    // In time: a list asks RunPod nothing and ends nothing.
    let before = world.asked_count();
    let listed = runs(&world.ops).unwrap();
    assert_eq!(
        (&listed[0]["state"], &listed[0]["overdue"]),
        (&json!("running"), &json!(false))
    );
    assert_eq!(world.asked_count(), before);
    // Both of the Pod's own ways out failed, and the time has passed.
    world.expire(&started["batch_id"]);
    assert_eq!(world.pods().len(), 1);
    let listed = runs(&world.ops).unwrap();
    assert!(world.pods().is_empty(), "the list terminated it");
    assert_eq!(
        (&listed[0]["state"], &listed[0]["pod"]),
        (&json!("deadline"), &json!("gone"))
    );
    assert_eq!(listed[0]["overdue"], false);
    assert!(world.ops.ledger.working_pods().unwrap().is_empty());
    assert!(stand_in::saw(&world.seen, "POST", "/pods/pod1/action"));
    // Once: the next list has nothing to end.
    let before = world.asked_count();
    runs(&world.ops).unwrap();
    assert_eq!(world.asked_count(), before);
    // A run that had ended, but whose Pod outlived it, keeps its own end.
    let started = world.run(json!({})).unwrap();
    *world.fake.status.borrow_mut() = json!({"state": "failed", "exit_code": 1, "storage": {"state": "failed"}});
    world.show(&started["batch_id"], json!({})).unwrap();
    assert_eq!(world.pods().len(), 1);
    world.expire(&started["batch_id"]);
    let swept = sweep(&world.ops, &world.runpod).unwrap();
    assert_eq!(swept[0]["pods_terminated"], json!(["pod2"]));
    assert!(world.pods().is_empty());
    assert_eq!(world.states(), ["failed", "deadline"]);
}

#[test]
fn a_pod_still_booting_is_left_to_boot_and_started_by_a_later_show() {
    let world = world();
    world.fake.ssh_up.set(false);
    let started = world.run(json!({})).unwrap();
    assert_eq!(started["state"], "booting");
    // What to do, and what happens otherwise, in so many words.
    let next = started["next"].as_str().unwrap();
    let start_by = started["start_by"].as_str().unwrap();
    assert!(
        next.starts_with("NOT STARTED YET") && next.contains("call show_batch"),
        "{next}"
    );
    assert!(next.contains(&format!("the Pod ends itself at {start_by}")), "{next}");
    assert_eq!(world.pods().len(), 1);
    let batch_id = &started["batch_id"];
    let shown = world.show(batch_id, json!({})).unwrap();
    assert_eq!(
        (&shown["state"], &shown["pod_status"]),
        (&json!("booting"), &json!("RUNNING"))
    );
    // How far it has come is said, in modelpnt's words and not ssh's.
    let boot = shown["boot"].as_str().unwrap();
    assert!(boot.starts_with("the container is up but not reachable"), "{boot}");
    assert!(started["boot"].is_string() && shown["boot_s"].is_number());
    assert!(world.fake.calls.borrow().is_empty());
    // Before RunPod has mapped the port, that is what is said instead.
    let address = world.account.lock().unwrap().pods[0]["ssh"].take();
    let boot = world.show(batch_id, json!({})).unwrap()["boot"].clone();
    assert!(boot.as_str().unwrap().contains("no SSH address yet"), "{boot}");
    world.account.lock().unwrap().pods[0]["ssh"] = address;
    // It answers: this show starts the run, with a token minted now.
    world.fake.ssh_up.set(true);
    let shown = world.show(batch_id, json!({})).unwrap();
    assert_eq!(shown["state"], "running");
    assert_eq!(world.fake.programs("launcher_pid").len(), 1);
    assert_eq!(world.fake.programs("launcher_pid")[0].0, TOKEN);
    // A start whose answer was lost is not made twice.
    let mut run = find_run(&world.ops, batch_id.as_str().unwrap()).unwrap();
    run.note(&world.ops, Some("booting"), json!({})).unwrap();
    assert_eq!(world.show(batch_id, json!({})).unwrap()["state"], "running");
    assert_eq!(world.fake.programs("launcher_pid").len(), 1);
    // A Pod that never answers is given up and terminated.
    let silent = self::world();
    silent.fake.ssh_up.set(false);
    let started = silent.run(json!({})).unwrap();
    std::thread::sleep(Duration::from_secs_f64(BOOT_LIMIT_S + 0.2));
    let shown = silent.show(&started["batch_id"], json!({})).unwrap();
    assert_eq!((&shown["state"], &shown["pod"]), (&json!("failed"), &json!("gone")));
    assert!(silent.pods().is_empty());
    // Nobody came back in time and the Pod ended itself: the next read
    // says so, and the run is a failure, not an interruption of work.
    let left = self::world();
    left.fake.ssh_up.set(false);
    let started = left.run(json!({})).unwrap();
    left.account.lock().unwrap().pods.clear();
    let shown = left.show(&started["batch_id"], json!({})).unwrap();
    assert_eq!((&shown["state"], &shown["pod"]), (&json!("failed"), &json!("gone")));
    assert!(
        shown["reason"]
            .as_str()
            .unwrap()
            .contains("ended before the run was started")
    );
    assert!(left.fake.calls.borrow().is_empty());
}

#[test]
fn a_persons_run_that_cannot_start_costs_no_pod() {
    // The person's call waits for the Pod; one that never answers is removed.
    let world = world();
    world.fake.ssh_up.set(false);
    let work = job(&args(json!({}))).unwrap();
    let error = run(&world.ops, &world.runpod, &world.fake, &work, inputs::PERSON_TIME)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("did not start") && error.contains("terminated"),
        "{error}"
    );
    assert!(world.pods().is_empty());
    assert_eq!(world.states(), ["failed"]);
    assert!(world.ops.ledger.working_pods().unwrap().is_empty());
    // RunPod has none of that GPU: nothing was made, and the next best is named.
    let world = self::world();
    world.account.lock().unwrap().refuse = Some((
        400,
        json!({"code": "bad_request", "detail": "There are no longer any instances available"}),
    ));
    let error = format!("{:#}", world.run(json!({})).unwrap_err());
    assert!(
        error.contains("created no Pod") && error.contains("--gpu \"NVIDIA RTX A4000\""),
        "{error}"
    );
    assert_eq!(world.states(), ["failed"]);
    assert_eq!(runs(&world.ops).unwrap()[0]["pod"], "gone");
}

#[test]
fn a_create_whose_answer_was_lost_is_found_by_name_or_left_for_stop_to_remove() {
    // The Pod exists: it is found under its own name and used.
    let world = world();
    world.account.lock().unwrap().lose_answer = true;
    let started = world.run(json!({})).unwrap();
    assert_eq!(
        (&started["state"], &started["pod_id"]),
        (&json!("running"), &json!("pod1"))
    );
    assert_eq!(world.created().len(), 1, "never created a second time");
    // It cannot be listed either: the run is unconfirmed, and says how to
    // remove what may exist.
    let world = self::world();
    world.account.lock().unwrap().refuse = Some((502, json!({"code": "bad_gateway"})));
    let error = format!("{:#}", world.run(json!({})).unwrap_err());
    assert!(
        error.contains("may be billing until") && error.contains("batch stop --batch-id b-"),
        "{error}"
    );
    assert_eq!(world.states(), ["unconfirmed"]);
    // It did exist after all: stop finds it by the run's name, and ends
    // nothing else on the account.
    let listed = runs(&world.ops).unwrap();
    {
        let mut account = world.account.lock().unwrap();
        account
            .pods
            .push(json!({"id": "late", "name": listed[0]["pod_name"], "status": "RUNNING"}));
        account
            .pods
            .push(json!({"id": "other", "name": "someone-else", "status": "RUNNING"}));
    }
    let stopped = stop(&world.ops, &world.runpod, &json!({"batch_id": listed[0]["batch_id"]})).unwrap();
    assert_eq!(stopped["terminated"], json!(["late"]));
    let left = world.pods();
    assert_eq!((left.len(), &left[0]["id"]), (1, &json!("other")));
}

#[test]
fn stop_terminates_a_runs_pod_and_closes_its_record() {
    let world = world();
    let started = world.run(json!({})).unwrap();
    let args = json!({"batch_id": started["batch_id"]});
    let stopped = stop(&world.ops, &world.runpod, &args).unwrap();
    assert_eq!(
        (&stopped["terminated"], &stopped["state"]),
        (&json!(["pod1"]), &json!("stopped"))
    );
    assert!(world.pods().is_empty());
    assert!(world.ops.ledger.working_pods().unwrap().is_empty());
    // Again: nothing left to stop, and RunPod is not asked.
    let before = world.asked_count();
    let again = stop(&world.ops, &world.runpod, &args).unwrap();
    assert_eq!((&again["terminated"], &again["state"]), (&json!([]), &json!("stopped")));
    assert_eq!(world.asked_count(), before);
    // The folder is free for the next run.
    assert_eq!(world.run(json!({})).unwrap()["state"], "running");
    assert!(stop(&world.ops, &world.runpod, &json!({"batch_id": "b-nope"})).is_err());
}

#[test]
fn a_recipes_pinned_inputs_are_staged_before_any_pod_is_paid_for() {
    let account = Arc::new(Mutex::new(Account::default()));
    let (api, seen) = serve(account.clone());
    let staging = inputs::tests::world_with(
        "batch-stage",
        None,
        true,
        &[
            ("RUNPOD_API_KEY", "rpa_test"),
            ("MODELPNT_RUNPOD_API", &api),
            (STORAGE_TOKEN, TOKEN),
        ],
    );
    let runpod = Runpod::new(&staging.ops.settings).unwrap();
    let fake = Fake::new();
    let asked =
        |path: &str| json!({"recipe": path, "bucket": "art-bucket", "prefix": "art/stump-01", "max_run_s": 3600});
    let work = job(&asked(&staging.path)).unwrap();
    // Out of time: it says so, and no Pod exists.
    let waiting = run(&staging.ops, &runpod, &fake, &work, Duration::ZERO).unwrap();
    assert_eq!(
        (&waiting["staged"], &waiting["state"]),
        (&json!(false), &json!("staging"))
    );
    assert!(waiting["next"].as_str().unwrap().contains("no Pod was created"));
    assert!(account.lock().unwrap().pods.is_empty());
    assert!(!stand_in::saw(&seen, "POST", "/pods"));
    assert!(runs(&staging.ops).unwrap().is_empty());
    // No Hugging Face key and files still to stage: refused before RunPod
    // is asked anything at all.
    let bare = inputs::tests::world_with("batch-nokey", None, false, &[(STORAGE_TOKEN, TOKEN)]);
    let work = job(&asked(&bare.path)).unwrap();
    let before = seen.lock().unwrap().len();
    let error = run(&bare.ops, &runpod, &fake, &work, Duration::ZERO).unwrap_err();
    assert!(error.is::<crate::settings::KeyProblem>());
    assert_eq!(seen.lock().unwrap().len(), before);
}

#[test]
fn a_run_with_countries_goes_to_named_secure_data_centers_in_them() {
    let world = world();
    // Asked for North America: Community Cloud cannot be placed, so the
    // 4090 on Secure in Texas or Montreal it is; Illinois has no stock.
    let work = job(&args(json!({"countries": "us, ca"}))).unwrap();
    let planned = plan(&world.ops, &world.runpod, &world.fake, &work).unwrap();
    assert_eq!(
        (&planned["gpu"]["gpu"], &planned["gpu"]["cloud"]),
        (&json!(RTX4090), &json!("SECURE"))
    );
    assert_eq!(planned["gpu"]["usd_per_hour"], 0.44);
    let placement = &planned["placement"];
    assert_eq!(placement["constrained"], true);
    assert_eq!(placement["data_centers"], json!(["US-TX-3", "CA-MTL-1"]));
    assert_eq!(placement["countries"], json!(["CA", "US"]));
    assert!(
        placement["why"]
            .as_str()
            .unwrap()
            .contains("the caller asked for CA, US")
    );
    assert!(placement["excluded_countries"].is_null());
    // What it costs over the cheapest anywhere: the 4090 on Community.
    assert_eq!(placement["unconstrained"]["usd_per_hour"], 0.31);
    assert_eq!(
        (&placement["extra_usd_per_hour"], &placement["extra_max_cost_usd"]),
        (&json!(0.13), &json!(0.13))
    );
    assert_eq!(planned["max_cost_usd"], 0.44);
    assert!(
        world.asked().contains("cloud=SECURE&countryCodes=CA,US"),
        "RunPod's own listing is asked too"
    );
    // The run names exactly those data centers, and records where it landed.
    let started = world.run(json!({"countries": "US,CA"})).unwrap();
    let created = &world.created()[0];
    assert_eq!(
        (&created["cloud"], &created["dataCenterIds"]),
        (&json!("SECURE"), &json!(["US-TX-3", "CA-MTL-1"]))
    );
    let listed = &runs(&world.ops).unwrap()[0];
    assert_eq!(listed["location"]["data_center"], "US-TX-3");
    assert_eq!(
        (&listed["location"]["country"], &listed["location"]["constrained"]),
        (&json!("US"), &json!(true))
    );
    let events = world.events();
    assert!(events.contains("US-TX-3") && events.contains("CA-MTL-1"), "{events}");
    // The launcher is told, so the run's own status carries it.
    let detail = &find_run(&world.ops, started["batch_id"].as_str().unwrap())
        .unwrap()
        .detail;
    let file = job_file(detail, &work.recipe, "run.py");
    assert_eq!(file["runtime_location"]["country"], "US");
    // A country RunPod has nothing in is refused, with no Pod.
    let nowhere = self::world();
    let error = format!("{:#}", nowhere.run(json!({"countries": "JP"})).unwrap_err());
    assert!(
        error.contains("no Secure Cloud data center") && error.contains("no Pod was created"),
        "{error}"
    );
    assert!(nowhere.created().is_empty());
    assert!(job(&args(json!({"countries": "USA"}))).is_err());
}

#[test]
fn an_unconstrained_run_says_its_place_is_not_chosen_and_records_what_runpod_reports() {
    let world = world();
    let planned = plan(&world.ops, &world.runpod, &world.fake, &job(&args(json!({}))).unwrap()).unwrap();
    assert_eq!(planned["placement"]["constrained"], false);
    assert!(
        planned["placement"]["where"]
            .as_str()
            .unwrap()
            .contains("cannot be chosen")
    );
    world.run(json!({})).unwrap();
    assert!(world.created()[0].get("dataCenterIds").is_none());
    let location = runs(&world.ops).unwrap()[0]["location"].clone();
    assert_eq!(
        (&location["data_center"], &location["country"]),
        (&json!("EU-RO-1"), &json!("RO"))
    );
    assert_eq!(
        (&location["constrained"], &location["excluded"]),
        (&json!(false), &json!(false))
    );
    // A Community host RunPod names no data center for: unknown, said so.
    let vague = self::world();
    vague.account.lock().unwrap().land = Some(Value::Null);
    vague.run(json!({})).unwrap();
    let location = runs(&vague.ops).unwrap()[0]["location"].clone();
    assert_eq!(
        (&location["data_center"], &location["country"]),
        (&Value::Null, &json!("unknown"))
    );
    assert!(location["excluded"].is_null());
}

/// A licence may exclude more than the shared list: this recipe's adds the
/// United States, so the owner's own country is as barred as the Union.
#[test]
fn a_recipe_may_rule_out_further_countries_of_its_own() {
    let wider = |extra: Value| {
        let mut args = args(extra);
        args["recipe"] = json!(US_EXCLUDED);
        job(&args)
    };
    let work = wider(json!({})).unwrap();
    assert_eq!(work.also_excluded, ["US"]);
    for country in ["US", "FR", "GB", "KR"] {
        assert!(work.excludes(country) && !work.admits(country), "{country}");
    }
    for country in ["CA", "JP", "IS"] {
        assert!(!work.excludes(country) && work.admits(country), "{country}");
    }
    assert!(work.excluded_countries().contains(&"US") && work.excluded_countries().len() == 30);
    assert!(work.placement_reason().contains("South Korea, nor in US"));
    // A Pod found in Texas is recorded as in an excluded country, which
    // is what stops the launcher before the entry script.
    assert_eq!(location(&work, Some("US-TX-3"))["excluded"], true);
    assert_eq!(location(&work, Some("CA-MTL-1"))["excluded"], false);
    // Asking for the United States outright is refused before RunPod is asked.
    let error = wider(json!({"countries": "US"})).err().unwrap().to_string();
    assert!(error.contains("grants nothing in US"), "{error}");
    // The shared list alone leaves the United States open, as before.
    let mut tencent = args(json!({"countries": "US"}));
    tencent["recipe"] = json!(HUNYUAN);
    let tencent = job(&tencent).unwrap();
    assert!(tencent.also_excluded.is_empty() && tencent.admits("US"));
}

#[test]
fn a_recipe_under_a_territorial_licence_is_kept_out_of_the_excluded_countries_unasked() {
    let world = world();
    let gated = |extra: Value| {
        let mut args = args(extra);
        args["recipe"] = json!(HUNYUAN);
        job(&args)
    };
    // Unconstrained, this 10 GB recipe would take the 4090 on Community at
    // 0.31, anywhere. Its licence rules out the Union, the Kingdom and
    // Korea, so: Secure Cloud, and of the 4090's data centers only Texas
    // and Montreal. The cheaper A4000 is in the Union alone and is out.
    let work = gated(json!({})).unwrap();
    let planned = plan(&world.ops, &world.runpod, &world.fake, &work).unwrap();
    assert_eq!(
        (&planned["gpu"]["gpu"], &planned["gpu"]["usd_per_hour"]),
        (&json!("NVIDIA A40"), &json!(0.40))
    );
    // Iceland is not in the Union, so the A40 there is the cheapest left;
    // its other data center has an id that names no country and is unused.
    assert_eq!(planned["placement"]["data_centers"], json!(["EUR-IS-1"]));
    assert_eq!(planned["placement"]["countries"], json!(["IS"]));
    assert_eq!(planned["runner_up"]["gpu"], RTX4090);
    let why = planned["placement"]["why"].as_str().unwrap();
    assert!(
        why.contains("hunyuan3d-21") && why.contains("United Kingdom") && why.contains("Secure Cloud"),
        "{why}"
    );
    let excluded = planned["placement"]["excluded_countries"].as_array().unwrap();
    assert!(excluded.contains(&json!("RO")) && excluded.contains(&json!("GB")) && excluded.contains(&json!("KR")));
    assert_eq!(planned["placement"]["unconstrained"]["cloud"], "COMMUNITY");
    assert_eq!(planned["placement"]["extra_usd_per_hour"], 0.09);
    // With the owner's country as well: the 4090 in Texas.
    let home = gated(json!({"countries": "US"})).unwrap();
    let planned = plan(&world.ops, &world.runpod, &world.fake, &home).unwrap();
    assert_eq!(planned["placement"]["data_centers"], json!(["US-TX-3"]));
    assert!(
        planned["placement"]["why"]
            .as_str()
            .unwrap()
            .contains("the caller asked for US")
    );
    // Asking for an excluded country outright is refused before RunPod is asked.
    let before = world.asked_count();
    let error = gated(json!({"countries": "US,FR"})).err().unwrap().to_string();
    assert!(error.contains("grants nothing in FR"), "{error}");
    assert_eq!(world.asked_count(), before);
    // The run: placed, checked and recorded.
    run(&world.ops, &world.runpod, &world.fake, &home, Duration::ZERO).unwrap();
    assert_eq!(world.created()[0]["dataCenterIds"], json!(["US-TX-3"]));
    let location = runs(&world.ops).unwrap()[0]["location"].clone();
    assert_eq!(
        (&location["country"], &location["excluded"]),
        (&json!("US"), &json!(false))
    );
    // A data center whose id says Iceland but that RunPod's own listing
    // for Iceland does not have is not trusted on the id alone.
    let doubt = self::world();
    doubt.account.lock().unwrap().unlisted = Some("EUR-IS-1");
    let planned = plan(&doubt.ops, &doubt.runpod, &doubt.fake, &work).unwrap();
    assert_eq!(planned["gpu"]["gpu"], RTX4090);
    assert_eq!(planned["placement"]["data_centers"], json!(["US-TX-3", "CA-MTL-1"]));
}

#[test]
fn a_constrained_pod_that_lands_elsewhere_is_terminated_at_once() {
    for landed in [json!("EU-RO-1"), Value::Null] {
        let world = world();
        world.account.lock().unwrap().land = Some(landed);
        let mut args = args(json!({"countries": "US"}));
        args["recipe"] = json!(HUNYUAN);
        let error = run(
            &world.ops,
            &world.runpod,
            &world.fake,
            &job(&args).unwrap(),
            Duration::ZERO,
        )
        .unwrap_err();
        let error = format!("{error:#}");
        assert!(
            error.contains("not one of the data centers asked for (US-TX-3)"),
            "{error}"
        );
        assert!(error.contains("its Pod was terminated"), "{error}");
        assert_eq!(world.created().len(), 1);
        assert!(world.pods().is_empty(), "nothing is left billing");
        assert_eq!(world.states(), ["failed"]);
        assert!(world.fake.calls.borrow().is_empty(), "nothing was handed to it");
    }
}

/// A recipe that states a prebuilt image, as `[batch] runpod_image` would.
fn prebuilt_job(image: &str) -> Job {
    let mut work = job(&args(json!({}))).unwrap();
    work.recipe.runpod_image = Some(image.to_string());
    work
}

#[test]
fn a_recipe_that_states_a_prebuilt_image_is_planned_and_run_on_it_and_one_that_does_not_is_unchanged() {
    let image = format!("ghcr.io/example/env-spa3d@sha256:{}", "c".repeat(64));
    let world = world();
    // Without the statement: the base image, and nothing said of another.
    let plain = job(&args(json!({}))).unwrap();
    let planned = plan(&world.ops, &world.runpod, &world.fake, &plain).unwrap();
    assert_eq!(
        (&planned["image"], &planned["prebuilt_image"]),
        (&json!(IMAGE), &json!(false))
    );
    assert_eq!(planned["image_note"], IMAGE_NOTE);
    // With it: the plan names the image and says when install is skipped.
    let work = prebuilt_job(&image);
    let planned = plan(&world.ops, &world.runpod, &world.fake, &work).unwrap();
    assert_eq!(
        (&planned["image"], &planned["prebuilt_image"]),
        (&json!(image), &json!(true))
    );
    let note = planned["image_note"].as_str().unwrap();
    assert!(note.contains("marker") && note.contains("No weights"), "{note}");
    assert_eq!(planned["recipe"]["runpod_image"], image.as_str());
    assert!(world.created().is_empty());

    let started = run(&world.ops, &world.runpod, &world.fake, &work, Duration::ZERO).unwrap();
    assert_eq!(world.created()[0]["image"], image.as_str());
    let found = find_run(&world.ops, started["batch_id"].as_str().unwrap()).unwrap();
    assert_eq!(
        (&found.summary()["image"], &found.summary()["prebuilt_image"]),
        (&json!(image), &json!(true))
    );
    // The workload is told which image it is on, and works in the folder
    // the image built its environment in.
    let file = job_file(&found.detail, &work.recipe, "run.py");
    assert_eq!(file["prebuilt_image"], image.as_str());
    assert_eq!(file["work_dir"], "/opt/modelpnt/prebuilt/stable-point-aware-3d");
    // A run on the base image is told neither, as before.
    let mut base = found.detail.clone();
    base["prebuilt_image"] = json!(false);
    let file = job_file(&base, &plain.recipe, "run.py");
    assert!(file.get("prebuilt_image").is_none() && file.get("work_dir").is_none());
}

/// The image a recipe ships is built from the base image the runs it
/// replaces start on, in the folder a run on it works in.
#[test]
fn the_trellis_image_is_built_on_the_base_image_in_the_folder_a_run_works_in() {
    let dockerfile = include_str!("../../recipes/trellis2-512/image/Dockerfile");
    let from: Vec<&str> = dockerfile.lines().filter(|line| line.starts_with("FROM ")).collect();
    assert_eq!(from, [format!("FROM {IMAGE}")]);
    assert!(dockerfile.contains("ARG RECIPE=trellis2-512"));
    assert!(dockerfile.contains(&format!("{PREBUILT_ROOT}/${{RECIPE}}")));
    // Nothing the build is given may be a secret, and no weights are fetched.
    for word in ["HF_TOKEN", "--secret", "huggingface-cli", "hf_hub_download"] {
        assert!(!dockerfile.contains(word), "{word}");
    }
}

/// One workflow builds every recipe image, and only when a person starts
/// it: a batch recipe's environment is another `dockerfile` choice of the
/// workflow that builds the deployment images, not a second workflow.
#[test]
fn recipe_environment_images_are_built_by_hand_by_the_one_recipe_images_workflow() {
    let workflows = concat!(env!("CARGO_MANIFEST_DIR"), "/.github/workflows");
    let names: Vec<String> = std::fs::read_dir(workflows)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| name.contains("image"))
        .collect();
    assert_eq!(names, ["recipe-images.yml"]);
    let workflow = include_str!("../../.github/workflows/recipe-images.yml");
    let triggers = workflow
        .split("\non:\n")
        .nth(1)
        .unwrap()
        .split("\npermissions:")
        .next()
        .unwrap();
    assert!(triggers.contains("workflow_dispatch:"));
    for word in ["push:", "pull_request", "schedule:", "workflow_run:"] {
        assert!(!triggers.contains(word), "{word}");
    }
    assert!(workflow.contains("permissions:\n  contents: read\n  packages: write\n"));
    // The image is pushed straight from the builder, never loaded, and
    // named and labelled from the workflow's own context.
    for word in [
        "image/Dockerfile",
        "push: true",
        "${GITHUB_REPOSITORY,,}",
        "prebuilt.py labels",
        "org.opencontainers.image.source=",
        "cache-to: type=registry",
        "GITHUB_STEP_SUMMARY",
    ] {
        assert!(workflow.contains(word), "{word}");
    }
    assert!(!workflow.contains("load: true"));
}

/// RunPod sessions, on the same stand-ins.
mod sessions;

#[test]
fn local_launch_and_collection_use_no_bucket_or_token_even_after_boot() {
    let world = world_as("cli:script", &[(STORAGE_TOKEN, "")]);
    let dir = crate::folders::sandbox().unwrap().join(colab_jobs::request_id());
    std::fs::create_dir_all(&dir).unwrap();
    let args = json!({"local_dir":dir,"recipe":concat!(env!("CARGO_MANIFEST_DIR"),"/recipes/grog3d/recipe.ini"),
        "gpu":"NVIDIA A40","bucket":null,"prefix":null,"expect_hourly":"0.40"});
    assert!(world.run(args.clone()).is_err());
    for name in ["view-0.png", "view-1.png"] {
        std::fs::write(dir.join(name), [0, 255]).unwrap();
    }
    let mut changed = args.clone();
    changed["expect_hourly"] = json!("0.41");
    assert!(world.run(changed).unwrap_err().to_string().contains("price changed"));
    assert!(world.created().is_empty());
    world.fake.ssh_up.set(false);
    let start = world.run(args).unwrap();
    assert_eq!(start["state"], "booting");
    let id = &start["batch_id"];
    world.fake.ssh_up.set(true);
    assert_eq!(world.show(id, json!({})).unwrap()["state"], "running");
    assert!(world.show(id, json!({"upload":true})).is_err());
    *world.fake.status.borrow_mut() = json!({"state":"finished","storage":{"state":"local"},"corrupt":true});
    assert!(world.show(id, json!({})).unwrap_err().to_string().contains("SHA-256"));
    assert!(!dir.join(id.as_str().unwrap()).exists());
    assert_eq!(world.pods().len(), 1);
    world.fake.status.borrow_mut()["corrupt"] = json!(false);
    let end = world.show(id, json!({})).unwrap();
    assert_eq!(end["state"], "finished");
    assert!(world.pods().is_empty());
    assert_eq!(
        std::fs::read(dir.join(id.as_str().unwrap()).join("scene.tar")).unwrap(),
        b"abc"
    );
    assert!(
        world
            .fake
            .calls
            .borrow()
            .iter()
            .all(|(token, p)| token.is_empty() && !p.contains(TOKEN) && !p.contains("'--upload'"))
    );
}

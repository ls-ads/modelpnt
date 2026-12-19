//! Pipelines against stand-ins: Colab is `colab_jobs::tests::Fake`, the
//! bucket a loopback server, and RunPod's batch runs a closure. Nothing
//! here reaches Colab, RunPod or Google.

use std::{
    cell::RefCell,
    sync::{Arc, Mutex},
};

use base64::{Engine, engine::general_purpose::STANDARD};

use super::*;
use crate::{
    colab_jobs::tests::{Fake, TOKEN, ops},
    inputs,
    standin::BucketState,
};

const RECIPES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/recipes");
const BUCKET: &str = "bucket-placeholder";
const PREFIX: &str = "art/stump-01";

fn loaded(names: &[&str]) -> Vec<(BatchRecipe, String)> {
    names
        .iter()
        .map(|name| {
            let path = format!("{RECIPES}/{name}/recipe.ini");
            (recipe::load_batch(&path).unwrap().0, path)
        })
        .collect()
}

fn refusal(names: &[&str]) -> String {
    chain(loaded(names)).err().expect("the chain is refused").to_string()
}

#[test]
fn a_chain_is_accepted_only_where_each_product_is_what_the_next_step_takes() {
    // The defined character chain: image, mesh, mesh, rig.
    let steps = chain(loaded(&["trellis2-512", "meshanything-v2", "unirig"])).unwrap();
    assert!(steps[0].feed.is_none());
    assert_eq!(
        steps[1].feed,
        Some(Feed {
            file: "candidate.glb".into(),
            folder: "out".into(),
            name: "mesh.glb".into()
        })
    );
    assert_eq!(steps[2].feed.as_ref().unwrap().file, "retopo.glb");
    assert_eq!(steps[2].feed.as_ref().unwrap().name, "mesh.glb");
    // Other meshes and rigs chain the same way, and a mesh may be rigged
    // without being retopologised.
    for good in [
        &["trellis2-512", "bpt", "skintokens"][..],
        &["trellis2-512", "meshanything", "unirig"],
        &["trellis2-512", "unirig"],
        &["meshanything-v2", "skintokens"],
        &["momask"],
    ] {
        assert!(chain(loaded(good)).is_ok(), "{good:?}");
    }
    // The first step's own input is the caller's; a fed step's is not.
    let wanted: Vec<&str> = steps[0].caller_inputs().iter().map(|p| p.file.as_str()).collect();
    assert_eq!(wanted, ["source.png"]);
    assert!(steps[1].caller_inputs().is_empty() && steps[2].caller_inputs().is_empty());
}

#[test]
fn a_chain_whose_kinds_do_not_meet_is_refused_and_says_which_step() {
    // A rig is a GLB too, but a step that takes a mesh does not take a rig.
    let rig_to_mesh = refusal(&["unirig", "meshanything-v2"]);
    assert!(
        rig_to_mesh.contains("step 1 (unirig) produces a rig (rigged.glb)")
            && rig_to_mesh.contains("step 2 (meshanything-v2) takes mesh (mesh.glb)"),
        "{rig_to_mesh}"
    );
    assert!(refusal(&["unirig", "skintokens"]).contains("produces a rig"));
    // A motion feeds nothing that takes a mesh; a mesh nothing that takes a prompt.
    assert!(refusal(&["momask", "unirig"]).contains("produces a motion (motion.bvh)"));
    assert!(refusal(&["trellis2-512", "momask"]).contains("takes prompt (prompt.txt)"));
    // The order matters: the rig cannot come before the mesh it is made from.
    assert!(refusal(&["trellis2-512", "unirig", "meshanything-v2"]).contains("step 2 (unirig) produces a rig"));
    assert!(chain(Vec::new()).is_err());
    let many: Vec<&str> = std::iter::repeat_n("meshanything-v2", MOST_STEPS + 1).collect();
    assert!(refusal(&many).contains("at most"));
}

/// Two made-up recipes, changed from a real one, to reach the rules no
/// shipped pair breaks.
fn altered(change: impl Fn(&mut BatchRecipe, &mut BatchRecipe)) -> Result<Vec<Step>> {
    let mut pair = loaded(&["meshanything-v2", "unirig"]);
    let (first, second) = pair.split_at_mut(1);
    change(&mut first[0].0, &mut second[0].0);
    chain(pair)
}

#[test]
fn formats_private_study_and_ambiguity_are_checked_from_the_declarations() {
    let said = |result: Result<Vec<Step>>| result.err().expect("refused").to_string();
    // The same kind in another format is not the same input.
    let formats = said(altered(|_, rig| rig.takes[0].file = "mesh.obj".into()));
    assert!(formats.contains("different formats"), "{formats}");
    // Nothing declared: nothing can be assumed.
    assert!(said(altered(|mesh, _| mesh.product = None)).contains("declares no product"));
    assert!(said(altered(|_, rig| rig.takes.clear())).contains("declares nothing it takes"));
    // Two inputs of the kind: which one is fed is not guessed.
    let twice = said(altered(|_, rig| {
        let mut other = rig.takes[0].clone();
        other.file = "second.glb".into();
        rig.takes.push(other);
    }));
    assert!(twice.contains("takes mesh (mesh.glb), mesh (second.glb)"), "{twice}");
    // Private study does not flow into outputs with plain names.
    let private = said(altered(|mesh, _| mesh.output_use = "private-study".into()));
    assert!(private.contains("private-study: its product may not feed"), "{private}");
    let both = altered(|mesh, rig| {
        mesh.output_use = "private-study".into();
        rig.output_use = "private-study".into();
    })
    .unwrap();
    // A private step's product is read from its marked folder.
    assert_eq!(both[1].feed.as_ref().unwrap().folder, recipe::PRIVATE_MARK);
}

#[test]
fn the_chain_is_as_restricted_as_its_most_restricted_step_and_carries_every_restriction() {
    let character = chain(loaded(&["trellis2-512", "meshanything-v2", "unirig"])).unwrap();
    let rolled = roll_up(&character);
    // unirig alone is releasable; the mesh it was made from is not.
    assert_eq!(rolled["output_use"], "owner-accepted");
    assert_eq!(rolled["set_by"], json!(["trellis2-512", "meshanything-v2"]));
    let restricted: Vec<&str> = rolled["restrictions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["recipe"].as_str().unwrap())
        .collect();
    assert_eq!(restricted, ["trellis2-512", "meshanything-v2"]);
    assert!(
        rolled["meaning"]
            .as_str()
            .unwrap()
            .contains("Not for a shipping asset pipeline")
    );
    let alone = roll_up(&chain(loaded(&["unirig"])).unwrap());
    assert_eq!(alone["output_use"], "releasable");
    assert_eq!(alone["restrictions"], json!([]));
    let private = altered(|mesh, rig| {
        mesh.output_use = "private-study".into();
        rig.output_use = "private-study".into();
    })
    .unwrap();
    assert_eq!(roll_up(&private)["output_use"], "private-study");
    // One private step among others is the whole chain's use.
    let last = altered(|_, rig| rig.output_use = "private-study".into()).unwrap();
    assert_eq!(roll_up(&last)["output_use"], "private-study");
    assert_eq!(roll_up(&last)["set_by"], json!(["unirig"]));
}

/// A ledger, a stand-in bucket holding every pinned file of the character
/// chain as verified, and the settings that reach both.
struct World {
    ops: Ops,
    store: Arc<Mutex<BucketState>>,
    fake: Fake,
    /// Every batch call made, and what the next `show_batch` says.
    batch_calls: RefCell<Vec<(String, Value)>>,
    batch_state: RefCell<&'static str>,
}

const CHARACTER: [&str; 3] = ["trellis2-512", "meshanything-v2", "unirig"];

impl World {
    fn new() -> World {
        let (gcs, store) = crate::standin::bucket();
        for (n, name) in CHARACTER.iter().enumerate() {
            for file in &loaded(&[name])[0].0.fetch {
                let prefix = format!("{PREFIX}/{}-{name}", n + 1);
                inputs::tests::mark_verified(&store, &prefix, file, b"staged earlier");
            }
        }
        let ops = ops(&[
            ("COLAB_STORAGE_TOKEN", TOKEN),
            ("GOOGLE_ACCESS_TOKEN", "google-stand-in"),
            ("MODELPNT_GOOGLE_STORAGE_API", &gcs),
            (defaults::RECIPES_DIR, RECIPES),
        ]);
        World {
            ops,
            store,
            fake: Fake::new(),
            batch_calls: RefCell::new(Vec::new()),
            batch_state: RefCell::new("running"),
        }
    }

    fn with_image(self) -> World {
        self.put(&format!("{PREFIX}/1-trellis2-512/inputs/source.png"), b"png");
        self
    }

    fn put(&self, name: &str, bytes: &[u8]) {
        self.store.lock().unwrap().stage(name, bytes, &[]);
    }

    fn holds(&self, name: &str) -> Option<Vec<u8>> {
        self.store
            .lock()
            .unwrap()
            .objects
            .get(name)
            .map(|(bytes, _)| bytes.clone())
    }

    fn call(&self, tool: &str, args: Value) -> Result<Value> {
        let batch = |tool: &str, args: &Value| -> Result<Value> {
            let made = self
                .batch_calls
                .borrow()
                .iter()
                .filter(|(t, _)| t == "run_batch")
                .count();
            self.batch_calls.borrow_mut().push((tool.to_string(), args.clone()));
            Ok(match tool {
                "run_batch" => {
                    let batch_id = format!("b-{:012x}", made + 1);
                    let detail = json!({"batch_id": batch_id, "recipe": args["recipe"], "prefix": args["prefix"]});
                    self.ops
                        .ledger
                        .record("mcp:test", None, "run_batch", "started", detail)
                        .unwrap();
                    // A Pod that did not answer inside the call is `booting`.
                    match *self.batch_state.borrow() {
                        "booting" => json!({"batch_id": batch_id, "state": "booting", "max_cost_usd": 0.5,
                            "start_by": "2026-12-19T10:20:00Z"}),
                        _ => json!({"batch_id": batch_id, "state": "running", "max_cost_usd": 0.5}),
                    }
                }
                "show_batch" => {
                    let state = *self.batch_state.borrow();
                    if state != "running" {
                        let outcome = if state == "finished" { "ok" } else { state };
                        self.ops
                            .ledger
                            .record(
                                "mcp:test",
                                None,
                                "run_batch",
                                outcome,
                                json!({"batch_id": args["batch_id"]}),
                            )
                            .unwrap();
                    }
                    json!({"batch_id": args["batch_id"], "state": state, "stage": "generate"})
                }
                _ => json!({"batch_id": args["batch_id"], "state": "stopped"}),
            })
        };
        let outside = Outside {
            colab: Some(&self.fake),
            batch: &batch,
        };
        call_with(&self.ops, &outside, tool, &args, inputs::PERSON_TIME)
    }

    fn session(&self) -> String {
        let args = json!({"max_life_s": 7200, "highmem": true, "confirm": true});
        let started =
            colab_jobs::call_with(&self.ops, &self.fake, "start_session", &args, None, inputs::PERSON_TIME).unwrap();
        started["session_id"].as_str().unwrap().to_string()
    }

    /// The job.json of every run uploaded to the stand-in runtime, in order.
    fn jobs(&self) -> Vec<Value> {
        self.fake
            .sources
            .borrow()
            .iter()
            .filter(|source| source.contains("'--enqueue'"))
            .map(|source| {
                let packed = source.split("b64decode('").nth(1).unwrap().split('\'').next().unwrap();
                let files: Value = serde_json::from_slice(&STANDARD.decode(packed).unwrap()).unwrap();
                serde_json::from_str(files["job.json"].as_str().unwrap()).unwrap()
            })
            .collect()
    }

    fn events(&self) -> Vec<(String, Value)> {
        let events = self.ops.ledger.pipeline_events().unwrap();
        events
            .into_iter()
            .map(|(_, outcome, detail)| (outcome, detail))
            .collect()
    }

    /// Record how a step's Colab run ended, as `show_colab` would.
    fn end_colab(&self, colab_id: &Value, outcome: &str) {
        let runs = colab_jobs::ledger_runs(&self.ops).unwrap();
        let run = runs.iter().find(|run| run.detail["colab_id"] == *colab_id).unwrap();
        colab_jobs::end_run(&self.ops, run, outcome).unwrap();
    }
}

fn character() -> Value {
    json!({"pipeline": "character", "bucket": BUCKET, "prefix": PREFIX, "confirm": true})
}

fn run_ids(answer: &Value) -> Vec<Value> {
    let steps = answer["steps"].as_array().unwrap();
    steps.iter().map(|step| step["run_id"].clone()).collect()
}

fn states(answer: &Value) -> Vec<&str> {
    let steps = answer["steps"].as_array().unwrap();
    steps.iter().map(|step| step["state"].as_str().unwrap()).collect()
}

#[test]
fn a_plan_shows_the_chain_its_use_what_to_send_and_asks_nobody_anything() {
    // No bucket, no key, no Colab: a plan reads recipes and the ledger.
    let bare = ops(&[(defaults::RECIPES_DIR, RECIPES)]);
    let nobody = |_: &str, _: &Value| -> Result<Value> { panic!("a plan asked RunPod something") };
    let outside = Outside {
        colab: None,
        batch: &nobody,
    };
    let args = json!({"pipeline": "character", "bucket": BUCKET, "prefix": PREFIX});
    let plan = call_with(&bare, &outside, "plan_pipeline", &args, inputs::AGENT_TIME).unwrap()["plan"].clone();
    assert_eq!(plan["pipeline"], "character");
    let steps = plan["steps"].as_array().unwrap();
    assert_eq!(steps.len(), 3);
    assert_eq!(steps[0]["prefix"], "art/stump-01/1-trellis2-512");
    assert_eq!(
        steps[1]["fed_by"],
        json!({"step": 1, "file": "candidate.glb", "as": "mesh.glb"})
    );
    assert_eq!(steps[2]["product"], json!({"kind": "rig", "file": "rigged.glb"}));
    assert_eq!(steps[0]["verified"]["colab"]["result"], "passed");
    assert!(steps[0]["staged_for_you"].as_array().unwrap().len() >= 3);
    assert_eq!(plan["use"]["output_use"], "owner-accepted");
    // The caller's one input, where it goes, and the call that sends it.
    assert_eq!(plan["you_stage"].as_array().unwrap().len(), 1);
    let send = &plan["you_stage"][0];
    assert_eq!(
        send["to"],
        "gs://bucket-placeholder/art/stump-01/1-trellis2-512/inputs/source.png"
    );
    assert_eq!(send["send_with"]["tool"], "send_input");
    assert_eq!(send["send_with"]["args"]["prefix"], "art/stump-01/1-trellis2-512");
    assert_eq!(
        plan["final_product"]["path"],
        "gs://bucket-placeholder/art/stump-01/3-unirig/out/rigged.glb"
    );
    // Only what was measured is counted, and what was not is named.
    assert_eq!(plan["expected"]["measured_s"], 29 * 60);
    assert_eq!(plan["expected"]["unmeasured"], json!(["meshanything-v2", "unirig"]));
    // No session is recorded: the plan says what to call, and allocates nothing.
    assert_eq!(plan["runs"]["first"]["tool"], "start_session");
    assert_eq!(plan["problems"], json!([]));
    // On RunPod every step has a finished run too, so nothing is flagged.
    let mut on_runpod = args.clone();
    on_runpod["target"] = json!("runpod");
    let plan = call_with(&bare, &outside, "plan_pipeline", &on_runpod, inputs::AGENT_TIME).unwrap()["plan"].clone();
    assert_eq!(plan["runs"]["calls"], 3);
    assert_eq!(plan["problems"], json!([]));
    // A motion's input is text, sent as text.
    let motion = json!({"pipeline": "motion", "bucket": BUCKET, "prefix": "art/walk"});
    let plan = call_with(&bare, &outside, "plan_pipeline", &motion, inputs::AGENT_TIME).unwrap()["plan"].clone();
    assert_eq!(plan["you_stage"][0]["send_with"]["args"]["name"], "prompt.txt");
    assert!(plan["you_stage"][0]["send_with"]["args"]["text"].is_string());
    // An ad hoc chain is checked the same way.
    let adhoc = json!({"steps": ["unirig", "meshanything-v2"], "bucket": BUCKET, "prefix": PREFIX});
    let refused = call_with(&bare, &outside, "plan_pipeline", &adhoc, inputs::AGENT_TIME).unwrap_err();
    assert!(refused.to_string().contains("produces a rig"), "{refused}");
    let both = json!({"pipeline": "motion", "steps": ["momask"], "bucket": BUCKET, "prefix": PREFIX});
    assert!(call_with(&bare, &outside, "plan_pipeline", &both, inputs::AGENT_TIME).is_err());
    assert!(bare.ledger.pipeline_events().unwrap().is_empty());
}

#[test]
fn the_shipped_definitions_are_valid_chains() {
    let bare = ops(&[(defaults::RECIPES_DIR, RECIPES)]);
    let names: Vec<Value> = definitions(&bare).iter().map(|d| d["pipeline"].clone()).collect();
    assert_eq!(names, [json!("character"), json!("creature"), json!("motion")]);
    for name in ["character", "creature", "motion"] {
        let (found, steps) = asked(&bare, &json!({"pipeline": name})).unwrap();
        assert_eq!(found, name);
        assert!(!steps.is_empty());
    }
    let unknown = asked(&bare, &json!({"pipeline": "nonesuch"}))
        .err()
        .unwrap()
        .to_string();
    assert!(unknown.contains("there is no pipeline `nonesuch`"), "{unknown}");
}

#[test]
fn with_no_session_up_a_colab_run_refuses_names_the_next_call_and_allocates_nothing() {
    let world = World::new().with_image();
    let refused = world.call("run_pipeline", character()).unwrap_err().to_string();
    assert!(
        refused.contains("never allocates")
            && refused.contains("start_session")
            && refused.contains("nothing was queued"),
        "{refused}"
    );
    assert!(world.fake.live.borrow().is_empty());
    assert!(world.jobs().is_empty() && world.events().is_empty());
}

#[test]
fn a_colab_run_queues_the_whole_chain_at_once_each_step_needing_the_one_before() {
    let world = World::new().with_image();
    let session = world.session();
    let answer = world.call("run_pipeline", character()).unwrap();
    assert_eq!(answer["state"], "running");
    assert_eq!(answer["session_id"], session.as_str());
    assert_eq!(states(&answer), ["queued", "queued", "queued"]);
    let ids = run_ids(&answer);
    // Still the one runtime the session started with.
    assert_eq!(world.fake.live.borrow().len(), 1);
    // What the runtime was given: three runs, each in its own folder of
    // the bucket, the later two waiting on and fed by the one before.
    let jobs = world.jobs();
    assert_eq!(jobs.len(), 3);
    assert_eq!(jobs[0]["prefix"], "art/stump-01/1-trellis2-512");
    assert!(jobs[0].get("needs").is_none() && jobs[0].get("input_from").is_none());
    assert_eq!(jobs[1]["needs"], ids[0]);
    assert_eq!(
        jobs[1]["input_from"],
        json!({"run": ids[0], "prefix": "art/stump-01/1-trellis2-512", "out_name": "out",
            "file": "candidate.glb", "as": "mesh.glb"})
    );
    assert_eq!(jobs[2]["needs"], ids[1]);
    assert_eq!(jobs[2]["input_from"]["file"], "retopo.glb");
    assert_eq!(jobs[2]["input_from"]["prefix"], "art/stump-01/2-meshanything-v2");
    assert!(jobs.iter().all(|job| job["session_id"] == session.as_str()));
    // The supervisor admits by these, as for any session run.
    assert_eq!(jobs[0]["exclusive"], true);
    assert_eq!(jobs[1]["vram_gb"], 8);
    // One record, in the ledger and at the top of the chain's folder.
    let events = world.events();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].0, "started");
    assert_eq!(answer["record_written"], true);
    let record: Value = serde_json::from_slice(&world.holds("art/stump-01/pipeline.json").unwrap()).unwrap();
    assert_eq!(record["pipeline_id"], answer["pipeline_id"]);
    assert_eq!(run_ids(&record), ids);
    assert_eq!(
        record["final_product"]["path"],
        "gs://bucket-placeholder/art/stump-01/3-unirig/out/rigged.glb"
    );
    assert_eq!(record["output_use"], "owner-accepted");
    // The storage token is in no record.
    assert!(!record.to_string().contains(TOKEN) && !events[0].1.to_string().contains(TOKEN));
    // Asked again while it runs, nothing is queued twice.
    let again = world.call("run_pipeline", character()).unwrap();
    assert_eq!(run_ids(&again), ids);
    assert_eq!(world.jobs().len(), 3);
}

#[test]
fn a_run_is_refused_before_anything_is_queued_when_the_callers_input_is_missing() {
    let world = World::new();
    world.session();
    let refused = world.call("run_pipeline", character()).unwrap_err().to_string();
    assert!(
        refused.contains("source.png") && refused.contains("send_input") && refused.contains("nothing was started"),
        "{refused}"
    );
    assert!(world.jobs().is_empty() && world.events().is_empty());
}

#[test]
fn showing_a_colab_chain_reads_each_step_refreshes_the_token_and_records_the_end_once() {
    let world = World::new().with_image();
    world.session();
    let started = world.call("run_pipeline", character()).unwrap();
    let id = json!({"pipeline_id": started["pipeline_id"]});
    world.fake.cells.borrow_mut().clear();
    // The stand-in runtime says every run is still at its install stage.
    let running = world.call("show_pipeline", id.clone()).unwrap();
    assert_eq!(running["state"], "running");
    assert_eq!(running["steps"][0]["stage"], "install");
    assert_eq!(running["token_refreshed"], true);
    // The token went to the supervisor in one cell, and into no result.
    let with_token = world.fake.cells.borrow().iter().filter(|c| c.contains(TOKEN)).count();
    assert_eq!(with_token, 1);
    assert!(!running.to_string().contains(TOKEN));
    assert!(running["next"].as_str().unwrap().contains("still running"));
    // Every run finished.
    *world.fake.status.borrow_mut() = json!({"state": "finished", "stage": "export", "elapsed_s": 700});
    let done = world.call("show_pipeline", id.clone()).unwrap();
    assert_eq!(done["state"], "finished");
    assert_eq!(states(&done), ["finished", "finished", "finished"]);
    assert_eq!(
        done["final_product"]["path"],
        "gs://bucket-placeholder/art/stump-01/3-unirig/out/rigged.glb"
    );
    assert_eq!(world.events().last().unwrap().0, "ok");
    let record: Value = serde_json::from_slice(&world.holds("art/stump-01/pipeline.json").unwrap()).unwrap();
    assert_eq!(record["state"], "finished");
    assert_eq!(record["steps"][0]["elapsed_s"], 700);
    // Read again: nothing new is recorded, and no runtime is asked.
    let count = world.events().len();
    world.fake.cells.borrow_mut().clear();
    assert_eq!(world.call("show_pipeline", id).unwrap()["state"], "finished");
    assert_eq!(world.events().len(), count);
    assert!(world.fake.cells.borrow().is_empty());
    assert_eq!(runs(&world.ops).unwrap()[0]["state"], "finished");
}

#[test]
fn a_rerun_of_the_same_folder_skips_finished_steps_and_reruns_from_the_one_that_failed() {
    let world = World::new().with_image();
    world.session();
    let first = world.call("run_pipeline", character()).unwrap();
    let ids = run_ids(&first);
    // Step 1 finished; step 2 failed, which ended step 3 unstarted.
    world.end_colab(&ids[0], "ok");
    world.end_colab(&ids[1], "failed");
    world.end_colab(&ids[2], "interrupted");
    let shown = world
        .call("show_pipeline", json!({"pipeline_id": first["pipeline_id"]}))
        .unwrap();
    assert_eq!(shown["state"], "failed");
    assert_eq!(states(&shown), ["finished", "failed", "interrupted"]);
    // What to do next is spelt out: read the failed step's log, then retry.
    assert_eq!(shown["next"]["read_its_log"]["tool"], "show_colab");
    assert_eq!(shown["next"]["read_its_log"]["args"]["colab_id"], ids[1]);
    assert_eq!(shown["next"]["then_retry"]["tool"], "run_pipeline");
    assert_eq!(shown["next"]["then_retry"]["args"]["prefix"], PREFIX);
    assert_eq!(world.events().last().unwrap().0, "failed");
    // The retry: step 1 is kept, steps 2 and 3 are queued anew.
    let retry = world.call("run_pipeline", character()).unwrap();
    assert_eq!(retry["pipeline_id"], first["pipeline_id"]);
    assert_eq!(retry["skipped_finished_steps"], json!([1]));
    let new = run_ids(&retry);
    assert_eq!(new[0], ids[0]);
    assert!(new[1] != ids[1] && new[2] != ids[2]);
    let jobs = world.jobs();
    assert_eq!(jobs.len(), 5);
    // Step 2 does not wait for a run that has ended: it takes step 1's
    // product, from the disk if that run was on this runtime, else the bucket.
    assert!(jobs[3].get("needs").is_none());
    assert_eq!(jobs[3]["input_from"]["run"], ids[0]);
    assert_eq!(jobs[3]["input_from"]["prefix"], "art/stump-01/1-trellis2-512");
    assert_eq!(jobs[4]["needs"], new[1]);
    // Everything finished: a further call queues nothing at all.
    world.end_colab(&new[1], "ok");
    world.end_colab(&new[2], "ok");
    let done = world.call("run_pipeline", character()).unwrap();
    assert_eq!(done["state"], "finished");
    assert_eq!(done["skipped_finished_steps"], json!([1, 2, 3]));
    assert_eq!(world.jobs().len(), 5);
    // Unless every step is asked for again.
    let mut fresh = character();
    fresh["fresh"] = json!(true);
    let again = world.call("run_pipeline", fresh).unwrap();
    assert_eq!(again["skipped_finished_steps"], json!([]));
    assert_eq!(world.jobs().len(), 8);
}

#[test]
fn a_finished_first_step_is_not_kept_when_the_chain_at_that_folder_changed() {
    let world = World::new().with_image();
    world.session();
    let first = world.call("run_pipeline", character()).unwrap();
    for id in run_ids(&first) {
        world.end_colab(&id, "ok");
    }
    // Another retopology at step 2: step 1 is the same and kept, steps 2
    // and 3 are not what ran.
    for file in &loaded(&["meshanything"])[0].0.fetch {
        inputs::tests::mark_verified(&world.store, "art/stump-01/2-meshanything", file, b"staged earlier");
    }
    let other = json!({"steps": ["trellis2-512", "meshanything", "unirig"], "bucket": BUCKET, "prefix": PREFIX,
        "confirm": true});
    let changed = world.call("run_pipeline", other).unwrap();
    assert_eq!(changed["skipped_finished_steps"], json!([1]));
    assert_eq!(states(&changed), ["finished", "queued", "queued"]);
}

#[test]
fn stopping_a_colab_chain_cancels_its_open_steps_last_first_and_leaves_the_session() {
    let world = World::new().with_image();
    world.session();
    let started = world.call("run_pipeline", character()).unwrap();
    let ids = run_ids(&started);
    world.end_colab(&ids[0], "ok");
    world.fake.cells.borrow_mut().clear();
    let stopped = world
        .call(
            "stop_pipeline",
            json!({"pipeline_id": started["pipeline_id"], "confirm": true}),
        )
        .unwrap();
    assert_eq!(stopped["state"], "stopped");
    assert_eq!(stopped["stopped_steps"], json!([2, 3]));
    let cancels: Vec<String> = world
        .fake
        .cells
        .borrow()
        .iter()
        .filter(|cell| cell.contains("'--cancel'"))
        .cloned()
        .collect();
    assert_eq!(cancels.len(), 2);
    // The last step first, so the end of one never starts the next.
    assert!(cancels[0].contains(ids[2].as_str().unwrap()) && cancels[1].contains(ids[1].as_str().unwrap()));
    // The runtime is the session's, and stays.
    assert_eq!(world.fake.live.borrow().len(), 1);
    assert_eq!(world.events().last().unwrap().0, "stopped");
    assert!(stopped["next"].as_str().unwrap().contains("stop_session"));
}

#[test]
fn a_step_whose_pod_is_still_booting_says_that_only_a_read_starts_it() {
    let world = World::new().with_image();
    let mut args = character();
    args["target"] = json!("runpod");
    *world.batch_state.borrow_mut() = "booting";
    let first = world.call("run_pipeline", args).unwrap();
    assert_eq!(
        (&first["started"], &first["step_state"]),
        (&json!(true), &json!("booting"))
    );
    let next = first["next"].as_str().unwrap();
    assert!(
        next.starts_with("NOT STARTED YET") && next.contains("show_pipeline"),
        "{next}"
    );
    assert_eq!(first["start_by"], "2026-12-19T10:20:00Z");
    assert_eq!(states(&first)[0], "booting");
}

#[test]
fn on_runpod_each_call_starts_one_step_and_showing_never_creates_a_pod() {
    let world = World::new().with_image();
    let mut args = character();
    args["target"] = json!("runpod");
    let first = world.call("run_pipeline", args.clone()).unwrap();
    assert_eq!((&first["at_step"], &first["started"]), (&json!(1), &json!(true)));
    assert_eq!(states(&first), ["running", "not started", "not started"]);
    let made = || {
        let calls = world.batch_calls.borrow();
        calls.iter().filter(|(tool, _)| tool == "run_batch").count()
    };
    assert_eq!(made(), 1);
    // No Colab was involved.
    assert!(world.fake.cells.borrow().is_empty() && world.fake.live.borrow().is_empty());
    // While its Pod works, another call starts nothing.
    let waiting = world.call("run_pipeline", args.clone()).unwrap();
    assert_eq!(waiting["started"], false);
    assert_eq!(made(), 1);
    // Step 1 ends. Showing says the next is due, and starts nothing.
    *world.batch_state.borrow_mut() = "finished";
    let id = json!({"pipeline_id": first["pipeline_id"]});
    let shown = world.call("show_pipeline", id.clone()).unwrap();
    assert_eq!(shown["state"], "waiting");
    assert_eq!(shown["next"]["start_it"]["tool"], "run_pipeline");
    assert_eq!(shown["next"]["start_it"]["args"]["target"], "runpod");
    assert_eq!(made(), 1);
    assert!(shown["token_refreshed"].is_null());
    // The product is not yet step 2's input: the next run copies it,
    // inside the bucket, and then starts the Pod.
    world.put("art/stump-01/1-trellis2-512/out/candidate.glb", b"mesh from step 1");
    *world.batch_state.borrow_mut() = "running";
    let second = world.call("run_pipeline", args.clone()).unwrap();
    assert_eq!((&second["at_step"], &second["started"]), (&json!(2), &json!(true)));
    assert_eq!(second["skipped_finished_steps"], json!([1]));
    assert_eq!(
        world.holds("art/stump-01/2-meshanything-v2/inputs/mesh.glb").unwrap(),
        b"mesh from step 1"
    );
    let (_, sent) = world.batch_calls.borrow().last().cloned().unwrap();
    assert_eq!(sent["prefix"], "art/stump-01/2-meshanything-v2");
    assert_eq!(sent["confirm"], true);
    // Community Cloud unless the caller asked for Secure, and the
    // cheapest GPU that fits unless the caller named one.
    assert_eq!(sent["secure"], false);
    assert!(sent["gpu"].is_null());
    assert_eq!(made(), 2);
    // Step 2 fails: the chain has failed and step 3 is never started.
    *world.batch_state.borrow_mut() = "failed";
    let failed = world.call("show_pipeline", id).unwrap();
    assert_eq!(failed["state"], "failed");
    assert_eq!(failed["next"]["read_its_log"]["tool"], "show_batch");
    assert_eq!(made(), 2);
}

fn creatures() -> Value {
    json!({"pipeline": "creature", "bucket": BUCKET, "prefix": PREFIX, "many": true, "confirm": true})
}

#[test]
fn a_many_items_chain_is_fed_by_archives_and_only_recipes_with_that_form_join_it() {
    let world = World::new();
    let plan = world.call("plan_pipeline", creatures()).unwrap();
    let plan = &plan["plan"];
    assert_eq!(plan["many"], true);
    // The caller sends one archive where a single run takes one picture.
    assert_eq!(plan["you_stage"].as_array().unwrap().len(), 1);
    assert_eq!(plan["you_stage"][0]["file"], "items.tar");
    assert_eq!(
        plan["you_stage"][0]["to"],
        "gs://bucket-placeholder/art/stump-01/1-trellis2-512/inputs/items.tar"
    );
    // One archive of meshes passes between the steps, and the product is
    // an archive of rigs. The folders and the recipes are the single form's.
    assert_eq!(
        plan["steps"][1]["fed_by"],
        json!({"step": 1, "file": "meshes.tar", "as": "meshes.tar"})
    );
    assert_eq!(
        plan["final_product"]["path"],
        "gs://bucket-placeholder/art/stump-01/2-unirig/out/rigs.tar"
    );
    assert_eq!(plan["use"]["output_use"], "owner-accepted");
    // Without `many` the same chain is the single one, as it was.
    let mut single = creatures();
    single.as_object_mut().unwrap().remove("many");
    let plan = world.call("plan_pipeline", single).unwrap();
    assert_eq!(plan["plan"]["many"], false);
    assert_eq!(plan["plan"]["you_stage"][0]["file"], "source.png");
    assert_eq!(plan["plan"]["steps"][1]["fed_by"]["file"], "candidate.glb");
    // A recipe that takes one item a run cannot be a step of it.
    let mut mixed = creatures();
    mixed["pipeline"] = json!("character");
    let refused = format!("{:#}", world.call("plan_pipeline", mixed).unwrap_err());
    assert!(
        refused.contains("meshanything-v2") && refused.contains("no many-items form"),
        "{refused}"
    );
}

#[test]
fn a_many_items_chain_on_runpod_wants_the_archive_and_copies_the_archive_on() {
    // The single picture is not what this chain reads.
    let world = World::new().with_image();
    let mut args = creatures();
    args["target"] = json!("runpod");
    args["secure"] = json!(true);
    args["gpu"] = json!("NVIDIA RTX A5000");
    // The plan says back what every step's Pod was asked to be.
    let planned = world.call("plan_pipeline", args.clone()).unwrap();
    assert_eq!(
        (&planned["plan"]["runs"]["secure"], &planned["plan"]["runs"]["gpu"]),
        (&json!(true), &json!("NVIDIA RTX A5000"))
    );
    let refused = world.call("run_pipeline", args.clone()).unwrap_err().to_string();
    assert!(
        refused.contains("items.tar") && refused.contains("nothing was started"),
        "{refused}"
    );
    world.put(&format!("{PREFIX}/1-trellis2-512/inputs/items.tar"), b"pictures");
    let first = world.call("run_pipeline", args.clone()).unwrap();
    assert_eq!((&first["at_step"], &first["started"]), (&json!(1), &json!(true)));
    // The run is the recipe's own file: its form follows from what is staged.
    let (_, sent) = world.batch_calls.borrow().last().cloned().unwrap();
    assert!(sent["recipe"].as_str().unwrap().ends_with("trellis2-512/recipe.ini"));
    // Asked for Secure Cloud, each step's Pod is, and so is the next call's.
    assert_eq!(sent["secure"], true);
    // Likewise the GPU the caller named, as run_batch takes it.
    assert_eq!(sent["gpu"], "NVIDIA RTX A5000");
    *world.batch_state.borrow_mut() = "finished";
    let shown = world
        .call("show_pipeline", json!({"pipeline_id": first["pipeline_id"]}))
        .unwrap();
    // The call that starts the next step is still a many-items one.
    assert_eq!(shown["next"]["start_it"]["args"]["many"], true);
    assert_eq!(shown["next"]["start_it"]["args"]["secure"], true);
    assert_eq!(shown["next"]["start_it"]["args"]["gpu"], "NVIDIA RTX A5000");
    world.put("art/stump-01/1-trellis2-512/out/meshes.tar", b"meshes from step 1");
    *world.batch_state.borrow_mut() = "running";
    let second = world.call("run_pipeline", args).unwrap();
    assert_eq!((&second["at_step"], &second["started"]), (&json!(2), &json!(true)));
    assert_eq!(
        world.holds("art/stump-01/2-unirig/inputs/meshes.tar").unwrap(),
        b"meshes from step 1"
    );
    assert!(world.holds("art/stump-01/2-unirig/inputs/mesh.glb").is_none());
}

#[test]
fn a_many_items_chain_on_colab_hands_the_next_step_the_archive() {
    let world = World::new();
    world.put(&format!("{PREFIX}/1-trellis2-512/inputs/items.tar"), b"pictures");
    world.session();
    let answer = world.call("run_pipeline", creatures()).unwrap();
    assert_eq!(states(&answer), ["queued", "queued"]);
    let jobs = world.jobs();
    assert_eq!(
        jobs[1]["input_from"],
        json!({"run": run_ids(&answer)[0], "prefix": "art/stump-01/1-trellis2-512", "out_name": "out",
            "file": "meshes.tar", "as": "meshes.tar"})
    );
    // The launcher is told the form by the recipe, and picks by what it finds.
    assert_eq!(jobs[0]["recipe"]["many"]["takes"]["file"], "items.tar");
    assert_eq!(jobs[0]["inputs"][0], "source.png");
    assert_eq!(jobs[1]["recipe"]["many"]["takes"]["replaces"], "mesh.glb");
}

#[test]
fn a_runpod_step_is_not_started_when_the_step_before_left_no_product() {
    let world = World::new().with_image();
    let mut args = character();
    args["target"] = json!("runpod");
    world.call("run_pipeline", args.clone()).unwrap();
    *world.batch_state.borrow_mut() = "finished";
    let refused = world.call("run_pipeline", args).unwrap_err().to_string();
    assert!(
        refused.contains("left no candidate.glb") && refused.contains("nothing was started"),
        "{refused}"
    );
    let calls = world.batch_calls.borrow();
    assert_eq!(calls.iter().filter(|(tool, _)| tool == "run_batch").count(), 1);
}

#[test]
fn a_pipeline_that_needs_colab_says_how_to_give_the_project() {
    let world = World::new().with_image();
    let nobody = |_: &str, _: &Value| -> Result<Value> { panic!("no RunPod here") };
    let outside = Outside {
        colab: None,
        batch: &nobody,
    };
    let refused = call_with(&world.ops, &outside, "run_pipeline", &character(), inputs::AGENT_TIME).unwrap_err();
    assert!(
        refused
            .to_string()
            .contains("modelpnt config set colab --project PROJECT"),
        "{refused}"
    );
}

#[test]
fn sending_an_input_puts_a_file_or_text_under_the_runs_inputs_and_records_only_where() {
    let world = World::new();
    let prompt = "a tired figure shuffles forward, dragging one leg";
    let sent = send_input(
        &world.ops,
        &json!({"bucket": BUCKET, "prefix": "art/walk/1-momask", "name": "prompt.txt", "text": prompt}),
    )
    .unwrap();
    assert_eq!(
        sent["to"],
        "gs://bucket-placeholder/art/walk/1-momask/inputs/prompt.txt"
    );
    assert_eq!(
        world.holds("art/walk/1-momask/inputs/prompt.txt").unwrap(),
        prompt.as_bytes()
    );
    // The prompt is the caller's own text: it is in no record.
    let events = world.ops.ledger.events(None, 10).unwrap();
    assert!(!json!(events).to_string().contains("shuffles"));
    assert!(json!(events).to_string().contains("send_input"));
    // A file on this machine.
    let file = std::env::temp_dir().join(format!("modelpnt-send-{}.png", std::process::id()));
    std::fs::write(&file, b"png bytes").unwrap();
    let args = json!({"bucket": BUCKET, "prefix": "art/stump-01/1-trellis2-512", "name": "source.png",
        "path": file.to_string_lossy()});
    assert_eq!(send_input(&world.ops, &args).unwrap()["bytes"], 9);
    std::fs::remove_file(&file).ok();
    assert_eq!(
        world.holds("art/stump-01/1-trellis2-512/inputs/source.png").unwrap(),
        b"png bytes"
    );
    for (bad, why) in [
        (json!({"bucket": BUCKET, "prefix": "a/b", "name": "x.txt"}), "give path"),
        (
            json!({"bucket": BUCKET, "prefix": "a/b", "name": "x.txt", "text": "t", "path": "f"}),
            "not both",
        ),
        (
            json!({"bucket": BUCKET, "prefix": "a/b", "name": "../x.txt", "text": "t"}),
            "plain file name",
        ),
        (
            json!({"bucket": BUCKET, "prefix": "a/b", "name": "x.txt", "text": ""}),
            "empty",
        ),
        (
            json!({"bucket": "gs://x", "prefix": "a/b", "name": "x.txt", "text": "t"}),
            "bucket",
        ),
        (
            json!({"bucket": BUCKET, "prefix": "a/b", "name": "x.txt", "path": "/no/such/file"}),
            "cannot read",
        ),
    ] {
        let error = send_input(&world.ops, &bad).unwrap_err().to_string();
        assert!(error.contains(why), "{bad}: {error}");
    }
}

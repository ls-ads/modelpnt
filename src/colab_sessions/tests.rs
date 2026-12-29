//! Sessions against the stand-in Colab of `colab_jobs::tests`: no test
//! reaches Colab or Google.
use super::*;
use crate::colab_jobs::tests::{Fake, TOKEN, TRELLIS, ops, outcomes, overdue_run, run};
use crate::colab_jobs::{call_with, runs};
use crate::ledger::Ledger;

fn op(ops: &Ops, fake: &dyn Colab, tool: &str, args: Value) -> Result<Value> {
    call_with(ops, fake, tool, &args, None, inputs::PERSON_TIME)
}

fn started(ops: &Ops, fake: &Fake) -> Value {
    let args = json!({"max_life_s":3600,"idle_s":300,"purpose":"stump batch","confirm":true});
    op(ops, fake, "start_session", args).unwrap()
}

fn work(session: &Value, code: &str) -> Value {
    json!({"code":code,"detach":true,"max_run_s":900,"session_id":session["session_id"],"confirm":true})
}

fn session_outcomes(ops: &Ops) -> Vec<String> {
    let events = ops.ledger.session_events().unwrap();
    events.into_iter().map(|(_, outcome, _)| outcome).collect()
}

/// A second ledger holding the same session and runs, with the session's
/// stop time moved to `stop_at`: the same session, seen later.
fn at_another_time(ops: &Ops, stop_at: f64) -> Ops {
    let later = crate::colab_jobs::tests::ops(&[]);
    let (_, _, mut detail) = ops.ledger.session_events().unwrap().pop().unwrap();
    detail["stop_at_unix"] = json!(stop_at);
    later
        .ledger
        .record("mcp:test", None, "start_session", "started", detail)
        .unwrap();
    for (_, outcome, mut run) in ops.ledger.colab_events().unwrap() {
        run["stop_at_unix"] = json!(stop_at);
        later
            .ledger
            .record("mcp:test", None, "run_colab", &outcome, run)
            .unwrap();
    }
    later
}

/// Colab as `Fake` has it, but for one answer a test changes.
struct Altered<'a> {
    fake: &'a Fake,
    placement: Option<(&'static str, &'static str)>,
    /// The account may have no A100.
    no_a100: bool,
    /// The kernel runs nothing that is uploaded to it.
    silent: bool,
    /// How many uploaded cells run, but whose answer never arrives.
    lost: std::cell::Cell<usize>,
}

impl<'a> Altered<'a> {
    fn of(fake: &'a Fake) -> Self {
        Altered {
            fake,
            placement: None,
            no_a100: false,
            silent: false,
            lost: std::cell::Cell::new(0),
        }
    }
}

impl Colab for Altered<'_> {
    fn subscription(&self) -> Result<Value> {
        self.fake.subscription()
    }
    fn runtimes(&self) -> Result<Vec<Value>> {
        self.fake.runtimes()
    }
    fn eligible_specs(&self) -> Result<Vec<Value>> {
        let mut specs = self.fake.eligible_specs()?;
        if let Some((gpu, _)) = self.placement {
            specs.push(json!({"variant":"VARIANT_GPU","shape":"SHAPE_STANDARD","accelerator":gpu}));
        }
        specs.retain(|spec| !(self.no_a100 && spec["accelerator"] == "A100"));
        Ok(specs)
    }
    fn create_runtime(&self, runtime_id: &str, key: &Value, request_id: &str) -> Result<Value> {
        self.fake.create_runtime(runtime_id, key, request_id)
    }
    fn create_session(&self, runtime: &str, session_id: &str) -> Result<String> {
        self.fake.create_session(runtime, session_id)
    }
    fn execute(&self, session: &str, code: &str) -> Result<Value> {
        let mut reply = self.fake.execute(session, code)?;
        if let Some((_, model)) = self.placement.filter(|_| code.contains("--query-gpu=name")) {
            reply["stdout"] = json!(model);
        }
        if self.silent && code.contains("exec(compile(") {
            reply["stdout"] = json!("");
        }
        if self.lost.get() > 0 && code.contains("exec(compile(") {
            self.lost.set(self.lost.get() - 1);
            bail!("Colab tool failed");
        }
        Ok(reply)
    }
    fn delete(&self, runtime: &str) -> Result<()> {
        self.fake.delete(runtime)
    }
}

#[test]
fn the_plan_shows_the_a100_both_limits_and_that_idle_time_is_paid_for() {
    let plan = offline("plan_session", &json!({"max_life_s":7200})).unwrap().unwrap();
    let plan = &plan["plan"];
    assert_eq!(plan["runtimeSpec"]["accelerator"], "A100");
    assert_eq!((&plan["max_life_s"], &plan["idle_s"]), (&json!(7200), &json!(IDLE_S)));
    let billing = plan["billing"].as_str().unwrap();
    assert!(
        billing.contains("idle time included") && billing.contains("7200"),
        "{billing}"
    );
    let release = plan["release"].to_string();
    assert!(release.contains("600 s") && release.contains("7200 s") && release.contains("stop_session"));
    assert!(plan["keep_alive"].as_str().unwrap().starts_with("none"));
    assert!(plan["unverified"][0].as_str().unwrap().contains("UNVERIFIED"));
    // Both limits are bounded, and the lifetime is not optional.
    let refused = |args: Value| offline("plan_session", &args).unwrap_err().to_string();
    assert!(refused(json!({})).contains("max_life_s"));
    assert!(refused(json!({"max_life_s":MAX_LIFE_S + 1})).contains("600 to 43200"));
    assert!(refused(json!({"max_life_s":599})).contains("600 to 43200"));
    assert!(refused(json!({"max_life_s":3600,"idle_s":59})).contains("60 to 3600"));
    assert!(refused(json!({"max_life_s":3600,"idle_s":3601})).contains("60 to 3600"));
    assert!(refused(json!({"max_life_s":3600,"purpose":"it's"})).contains("purpose"));
    assert!(offline("show_session", &json!({})).unwrap().is_none());
}

#[test]
fn selected_session_gpu_is_checked_and_inherited() {
    for (gpu, model) in [
        ("H100", "NVIDIA H100 80GB HBM3"),
        ("G4", "NVIDIA RTX PRO 6000 Blackwell Server Edition"),
    ] {
        let (ops, fake) = (ops(&[]), Fake::new());
        let mut service = Altered::of(&fake);
        service.placement = Some((gpu, model));
        let args = json!({"max_life_s":3600,"accelerator":gpu,"confirm":true});
        assert_eq!(spec(&args).unwrap().runtime()["accelerator"], gpu);
        assert!(spec(&json!({"max_life_s":3600,"accelerator":gpu,"highmem":true})).is_err());
        let session = op(&ops, &service, "start_session", args).unwrap();
        assert_eq!(session["accelerator"], gpu);
        let mut job = colab_jobs::job(&work(&session, "print(1)")).unwrap();
        assert!(bind_job(&ops, &mut job, true).is_err());
        bind_job(&ops, &mut job, false).unwrap();
        assert_eq!(job.plan_for_test()["runtimeSpec"]["accelerator"], gpu);
        assert_eq!(fake.live.borrow().len(), 1);
        job.highmem = true;
        assert!(bind_job(&ops, &mut job, false).is_err());
        // A requested renewal keeps both the old GPU choice and limits.
        fake.live.borrow_mut().clear();
        let mut args = work(&session, "print('renew')");
        args["renew"] = json!(true);
        let mut next = colab_jobs::job(&args).unwrap();
        bind_job(&ops, &mut next, false).unwrap();
        let queued = call_with(&ops, &service, "run_colab", &args, Some(next), inputs::PERSON_TIME).unwrap();
        assert_eq!(queued["renewed_from"], session["session_id"]);
        assert_eq!(fake.live.borrow()[0]["runtimeSpec"]["accelerator"], gpu);
        assert_eq!(sessions(&ops).unwrap()[0]["max_life_s"], 3600);
    }
}

#[test]
fn mismatched_session_gpu_is_released() {
    let (ops, fake) = (ops(&[]), Fake::new());
    let mut service = Altered::of(&fake);
    service.placement = Some(("G4", "NVIDIA RTX 6000 Ada Generation"));
    let args = json!({"max_life_s":3600,"accelerator":"G4","confirm":true});
    assert!(op(&ops, &service, "start_session", args).is_err());
    assert!(fake.live.borrow().is_empty());
    assert_eq!(session_outcomes(&ops), ["requested", "failed"]);
}

#[test]
fn a_session_is_one_a100_runtime_recorded_with_its_owner_purpose_and_stop_time() {
    let (ops, fake) = (ops(&[]), Fake::new());
    let before = now();
    let session = started(&ops, &fake);
    let id = session["session_id"].as_str().unwrap();
    assert!(session_name(id), "{id}");
    assert_eq!(session["state"], "running");
    assert_eq!(session["accelerator"], "A100");
    assert_eq!(
        (&session["max_life_s"], &session["idle_s"]),
        (&json!(3600), &json!(300))
    );
    assert_eq!(
        (&session["purpose"], &session["started_by"]),
        (&json!("stump batch"), &json!("mcp:test"))
    );
    assert!(session["billing"].as_str().unwrap().contains("idle time included"));
    assert_eq!(fake.live.borrow().len(), 1);
    assert_eq!(fake.live.borrow()[0]["runtimeSpec"]["accelerator"], "A100");
    assert_eq!(session_outcomes(&ops), ["requested", "started"]);
    let (_, _, detail) = ops.ledger.session_events().unwrap().pop().unwrap();
    let stop_at = detail["stop_at_unix"].as_f64().unwrap();
    assert!((before + 3599.0..=now() + 3600.0).contains(&stop_at), "{stop_at}");
    // The runtime was sent the launcher, the supervisor and who it is for.
    let sent = fake.sources.borrow().join("\n");
    assert!(sent.contains(&format!("'/content/modelpnt/sessions/{id}'")));
    assert!(sent.contains("start_new_session=True") && sent.contains("supervisor.log"));
    // No token is needed to start one, and none was sent.
    assert!(fake.cells.borrow().iter().all(|cell| !cell.contains("_mp_token =")));
    // One at a time: a second is refused and allocates nothing.
    let again = op(&ops, &fake, "start_session", json!({"max_life_s":3600,"confirm":true})).unwrap_err();
    assert!(again.to_string().contains(id), "{again}");
    assert_eq!(fake.live.borrow().len(), 1);
    assert_eq!(sessions(&ops).unwrap().len(), 1);
    let status = op(&ops, &fake, "status_colab", json!({})).unwrap();
    assert_eq!(status["sessions"][0]["session_id"], id);
    assert!(check(&ops, "start_session", &json!({"max_life_s":3600})).is_err());
}

#[test]
fn a_session_is_never_started_on_anything_but_an_a100_and_a_failed_start_costs_no_runtime() {
    let (ops, fake) = (ops(&[]), Fake::new());
    let args = json!({"max_life_s":3600,"confirm":true});
    let without = Altered {
        no_a100: true,
        ..Altered::of(&fake)
    };
    let refused = op(&ops, &without, "start_session", args.clone()).unwrap_err();
    assert!(refused.to_string().contains("A100"), "{refused}");
    assert!(fake.live.borrow().is_empty());
    assert!(session_outcomes(&ops).is_empty());
    // A supervisor that does not come up: the runtime is released again.
    let silent = Altered {
        silent: true,
        ..Altered::of(&fake)
    };
    let error = op(&ops, &silent, "start_session", args).unwrap_err();
    assert!(error.to_string().contains("did not answer"), "{error}");
    assert!(fake.live.borrow().is_empty());
    assert_eq!(session_outcomes(&ops), ["requested", "failed"]);
    assert!(sessions(&ops).unwrap().is_empty());
    // And the failed request does not hold the next one up.
    started(&ops, &fake);
}

#[test]
fn runs_are_queued_on_the_session_and_nothing_new_is_allocated() {
    let (ops, fake) = (ops(&[]), Fake::new());
    let session = started(&ops, &fake);
    let id = session["session_id"].as_str().unwrap();
    // The plan says so before anything is sent.
    let mut plan = work(&session, "print('one')");
    plan["confirm"] = json!(false);
    plan["project"] = json!("quota-project");
    let plan = crate::colab_jobs::call(&ops, "run_colab", &plan, inputs::PERSON_TIME).unwrap();
    assert_eq!(plan["dry_run"], true);
    assert!(plan["plan"]["billing"].as_str().unwrap().contains("no new runtime"));
    assert_eq!(plan["plan"]["session_id"], id);
    let first = run(&ops, &fake, work(&session, "print('one')")).unwrap();
    *fake.enqueue.borrow_mut() = json!({"queued":true,"queue_position":2,"state":"busy"});
    let second = run(&ops, &fake, work(&session, "print('two')")).unwrap();
    assert_eq!(
        (&first["state"], &first["queue_position"]),
        (&json!("queued"), &json!(1))
    );
    assert_eq!(second["queue_position"], 2);
    assert_ne!(first["colab_id"], second["colab_id"]);
    for queued in [&first, &second] {
        assert_eq!(queued["session_id"], id);
        assert_eq!(queued["runtime"], session["runtime"]);
        assert_eq!(queued["session_stop_at"], session["stop_at"]);
    }
    // Still the one runtime.
    assert_eq!(fake.live.borrow().len(), 1);
    // Each run's folder was laid out and handed to the supervisor's queue.
    let colab_id = second["colab_id"].as_str().unwrap();
    {
        let sources = fake.sources.borrow();
        let sent = sources.last().unwrap();
        assert!(sent.contains(&format!("_mp_run = '/content/modelpnt/{colab_id}'")));
        assert!(sent.contains(&format!("'/content/modelpnt/sessions/{id}', '--enqueue', _mp_run")));
        assert!(sent.contains("globals().pop('_mp_token', '')"));
    }
    // A kernel that is gone is replaced, and the run still queued once.
    let kernel = format!("{}/sessions/s1", session["runtime"].as_str().unwrap());
    fake.dead_kernels.borrow_mut().push(kernel);
    let before = fake.sources.borrow().len();
    let third = run(&ops, &fake, work(&session, "print('three')")).unwrap();
    assert_eq!(fake.sources.borrow().len(), before + 1);
    let (_, _, detail) = ops.ledger.colab_events().unwrap().pop().unwrap();
    assert_eq!(detail["colab_id"], third["colab_id"]);
    assert!(!detail["session"].as_str().unwrap().ends_with("/sessions/s1"));
    fake.dead_kernels.borrow_mut().clear();
    // Each is a run like any other: listed, and shown by its own id.
    let listed = runs(&ops).unwrap();
    assert_eq!(listed.len(), 3);
    assert!(
        listed
            .iter()
            .all(|run| run["session_id"] == id && run["state"] == "running")
    );
    *fake.status.borrow_mut() = json!({"state":"queued","queue_position":2,"stage":""});
    let shown = op(&ops, &fake, "show_colab", json!({"colab_id":colab_id})).unwrap();
    assert_eq!(
        (&shown["state"], &shown["queue_position"]),
        (&json!("queued"), &json!(2))
    );
    assert!(shown["release"].as_str().unwrap().contains("stop_session"));
    // The same work twice is refused while the first is not known to have ended.
    let twice = run(&ops, &fake, work(&session, "print('two')")).unwrap_err();
    assert!(twice.to_string().contains(colab_id), "{twice}");
    *fake.status.borrow_mut() = json!({"state":"finished"});
    op(&ops, &fake, "show_colab", json!({"colab_id":colab_id})).unwrap();
    run(&ops, &fake, work(&session, "print('two')")).unwrap();
    // The session's own view.
    *fake.supervisor.borrow_mut() = json!({"state":"busy","current":"c-1","queued":["c-2"],"done":[],
        "life_remaining_s":3000,"token_age_s":12,"connectionInfo":"private"});
    let shown = op(&ops, &fake, "show_session", json!({"session_id":id})).unwrap();
    assert_eq!(
        (&shown["state"], &shown["activity"]),
        (&json!("running"), &json!("busy"))
    );
    assert_eq!((&shown["current"], &shown["queued"]), (&json!("c-1"), &json!(["c-2"])));
    assert_eq!(shown["runs"].as_array().unwrap().len(), 4);
    assert!(shown.get("connectionInfo").is_none());
}

#[test]
fn a_session_that_has_ended_refuses_a_run_and_allocates_nothing_unless_asked_to_renew() {
    let (ops, fake) = (ops(&[]), Fake::new());
    let session = started(&ops, &fake);
    let id = session["session_id"].as_str().unwrap();
    // Colab took the runtime back, or its supervisor gave it back.
    fake.live.borrow_mut().clear();
    fake.sources.borrow_mut().clear();
    let refused = run(&ops, &fake, work(&session, "print('late')"))
        .unwrap_err()
        .to_string();
    assert!(
        refused.contains("has ended") && refused.contains("nothing was allocated"),
        "{refused}"
    );
    assert!(refused.contains("renew"));
    assert!(fake.live.borrow().is_empty() && fake.sources.borrow().is_empty());
    assert!(runs(&ops).unwrap().is_empty());
    assert_eq!(sessions(&ops).unwrap()[0]["state"], "released");
    // A session nobody started is not found.
    let unknown = json!({"code":"x","detach":true,"max_run_s":600,"session_id":"s-000000000000","confirm":true});
    let error = run(&ops, &fake, unknown).unwrap_err().to_string();
    assert!(error.contains("no Colab session"), "{error}");
    // Asked to renew: a new session with the limits the person gave the old one.
    let mut args = work(&session, "print('late')");
    args["renew"] = json!(true);
    let queued = run(&ops, &fake, args).unwrap();
    assert_eq!(queued["renewed_from"], id);
    assert_ne!(queued["session_id"], id);
    assert_eq!(fake.live.borrow().len(), 1);
    let listed = sessions(&ops).unwrap();
    assert_eq!(listed.len(), 2);
    assert_eq!(
        (&listed[0]["state"], &listed[0]["max_life_s"], &listed[0]["idle_s"]),
        (&json!("running"), &json!(3600), &json!(300))
    );
    assert_eq!(listed[0]["purpose"], "stump batch");
    // The supervisor itself saying the session is over refuses the run too.
    *fake.enqueue.borrow_mut() = json!({"queued":false,"state":"released","reason":"the session has ended"});
    let refused = run(&ops, &fake, work(&queued, "print('later')"))
        .unwrap_err()
        .to_string();
    assert!(refused.contains("nothing was queued"), "{refused}");
    assert_eq!(runs(&ops).unwrap().len(), 1);
}

#[test]
fn a_session_past_its_lifetime_is_released_by_whatever_operation_comes_next() {
    let (ops, fake) = (ops(&[]), Fake::new());
    let session = started(&ops, &fake);
    run(&ops, &fake, work(&session, "print('one')")).unwrap();
    // An hour and more later, the supervisor never having managed to give it back.
    let later = at_another_time(&ops, now() - 5.0);
    fake.cells.borrow_mut().clear();
    let status = op(&later, &fake, "status_colab", json!({})).unwrap();
    assert!(fake.live.borrow().is_empty());
    assert_eq!(status["released_overdue"][0]["runtime"], session["runtime"]);
    let why = status["released_overdue"][0]["why"].as_str().unwrap();
    assert!(why.contains("lifetime"), "{why}");
    assert_eq!(status["sessions"], json!([]));
    // Nothing was asked of the runtime first: past its time, it goes.
    assert!(fake.cells.borrow().is_empty());
    assert_eq!(sessions(&later).unwrap()[0]["state"], "expired");
    assert_eq!(runs(&later).unwrap()[0]["state"], "deadline");
    // And a run sent to it afterwards is refused.
    let refused = run(&later, &fake, work(&session, "print('two')"))
        .unwrap_err()
        .to_string();
    assert!(refused.contains("has ended (expired)"), "{refused}");
    assert!(fake.live.borrow().is_empty());
}

#[test]
fn a_session_whose_supervisor_ended_it_or_died_is_released_though_its_lifetime_is_not_over() {
    for (seen, why, state) in [
        (
            json!({"state":"released","reason":"idle","release":"unreachable"}),
            "idle window",
            "idle",
        ),
        (json!({"state":"released","reason":"lifetime"}), "lifetime", "expired"),
        (json!({"state":"interrupted"}), "supervisor is gone", "interrupted"),
    ] {
        let (ops, fake) = (ops(&[]), Fake::new());
        let session = started(&ops, &fake);
        *fake.supervisor.borrow_mut() = seen;
        let shown = op(&ops, &fake, "show_session", json!({"session_id":session["session_id"]})).unwrap();
        assert!(fake.live.borrow().is_empty(), "{why}");
        assert!(
            shown["released_overdue"][0]["why"].as_str().unwrap().contains(why),
            "{shown}"
        );
        assert_eq!(
            (&shown["state"], &shown["runtime_present"]),
            (&json!(state), &json!(false))
        );
        assert_eq!(session_outcomes(&ops), ["requested", "started", state]);
    }
    // Idle or busy inside its window: left alone, however often it is read.
    let (ops, fake) = (ops(&[]), Fake::new());
    let session = started(&ops, &fake);
    for _ in 0..3 {
        let shown = op(&ops, &fake, "show_session", json!({"session_id":session["session_id"]})).unwrap();
        assert_eq!(
            (&shown["activity"], &shown["idle_remaining_s"]),
            (&json!("idle"), &json!(500))
        );
        assert!(shown.get("released_overdue").is_none());
    }
    assert_eq!(fake.live.borrow().len(), 1);
    // A status that cannot be read releases nothing.
    *fake.supervisor.borrow_mut() = json!("not a status");
    let status = op(&ops, &fake, "status_colab", json!({})).unwrap();
    assert_eq!(status["sessions"].as_array().unwrap().len(), 1);
    assert_eq!(fake.live.borrow().len(), 1);
}

#[test]
fn an_overdue_run_and_an_ended_session_are_both_released_by_one_operation() {
    let (ops, fake) = (ops(&[]), Fake::new());
    let session = started(&ops, &fake);
    let run_runtime = overdue_run(&ops, &fake, "c-0123456789ab", json!({}));
    *fake.supervisor.borrow_mut() = json!({"state":"released","reason":"idle"});
    let listed = op(&ops, &fake, "status_colab", json!({})).unwrap();
    let released: Vec<&str> = listed["released_overdue"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["runtime"].as_str().unwrap())
        .collect();
    assert_eq!(released.len(), 2);
    assert!(released.contains(&run_runtime.as_str()));
    assert!(released.contains(&session["runtime"].as_str().unwrap()));
    assert!(fake.live.borrow().is_empty());
}

#[test]
fn stopping_a_session_releases_its_runtime_and_closes_its_runs() {
    let (ops, fake) = (ops(&[]), Fake::new());
    let session = started(&ops, &fake);
    let id = session["session_id"].clone();
    run(&ops, &fake, work(&session, "print('one')")).unwrap();
    assert!(check(&ops, "stop_session", &json!({"session_id":id})).is_err());
    assert!(
        check(
            &ops,
            "stop_session",
            &json!({"session_id":"s-000000000000","confirm":true})
        )
        .is_err()
    );
    let stopped = op(&ops, &fake, "stop_session", json!({"session_id":id,"confirm":true})).unwrap();
    assert_eq!(
        (&stopped["deleted"], &stopped["state"]),
        (&json!(true), &json!("stopped"))
    );
    assert!(fake.live.borrow().is_empty());
    assert_eq!(sessions(&ops).unwrap()[0]["state"], "stopped");
    assert_eq!(runs(&ops).unwrap()[0]["state"], "stopped");
    // Again: nothing to stop, and it says how it ended.
    let again = op(&ops, &fake, "stop_session", json!({"session_id":id,"confirm":true})).unwrap();
    assert_eq!((&again["deleted"], &again["state"]), (&json!(false), &json!("stopped")));
    // stop_colab on a session's runtime ends the session and every run on it.
    let session = started(&ops, &fake);
    run(&ops, &fake, work(&session, "print('a')")).unwrap();
    run(&ops, &fake, work(&session, "print('b')")).unwrap();
    let args = json!({"runtime":session["runtime"],"confirm":true});
    op(&ops, &fake, "stop_colab", args).unwrap();
    assert_eq!(sessions(&ops).unwrap()[0]["state"], "stopped");
    assert!(runs(&ops).unwrap().iter().all(|run| run["state"] == "stopped"));
    assert!(fake.live.borrow().is_empty());
}

#[test]
fn a_token_reaches_the_supervisor_in_a_call_body_and_no_record_ever() {
    let (gcs, store) = crate::standin::bucket();
    for file in &crate::recipe::load_batch(TRELLIS).unwrap().0.fetch {
        inputs::tests::mark_verified(&store, "art/stump-01", file, b"staged earlier");
        inputs::tests::mark_verified(&store, "art/stump-02", file, b"staged earlier");
    }
    let ops = ops(&[
        ("COLAB_STORAGE_TOKEN", TOKEN),
        ("GOOGLE_ACCESS_TOKEN", "google-stand-in"),
        ("MODELPNT_GOOGLE_STORAGE_API", &gcs),
    ]);
    let fake = Fake::new();
    let highmem = json!({"max_life_s":3600,"highmem":true,"confirm":true});
    let session = op(&ops, &fake, "start_session", highmem.clone()).unwrap();
    let id = session["session_id"].clone();
    let recipe = |prefix: &str, session_id: &Value| {
        json!({"recipe":TRELLIS,"detach":true,"max_run_s":1800,"bucket":"art-bucket","prefix":prefix,
            "cache_prefix":"env-cache","session_id":session_id,"confirm":true})
    };
    fake.cells.borrow_mut().clear();
    let first = run(&ops, &fake, recipe("art/stump-01", &id)).unwrap();
    let second = run(&ops, &fake, recipe("art/stump-02", &id)).unwrap();
    // One token per run queued, each in a cell of its own and nowhere else.
    let with_token: Vec<String> = fake
        .cells
        .borrow()
        .iter()
        .filter(|c| c.contains(TOKEN))
        .cloned()
        .collect();
    assert_eq!(with_token, vec![format!("_mp_token = '{TOKEN}'"); 2]);
    assert!(fake.sources.borrow().iter().all(|source| !source.contains(TOKEN)));
    // Both runs of the recipe build in the one folder, so the second finds
    // the first's environment; each has its own prefix for outputs.
    let job_of = |source: &str| -> Value {
        let packed = source.split("b64decode('").nth(1).unwrap().split('\'').next().unwrap();
        let files: Value = serde_json::from_slice(&STANDARD.decode(packed).unwrap()).unwrap();
        assert!(files["modelpnt_env_cache.py"].is_string() && files["launcher.py"].is_string());
        assert!(files["stages.py"].is_string() && files["run.py"].is_string());
        serde_json::from_str(files["job.json"].as_str().unwrap()).unwrap()
    };
    let (one, two) = {
        let sources = fake.sources.borrow();
        (job_of(&sources[sources.len() - 2]), job_of(&sources[sources.len() - 1]))
    };
    assert_eq!(one["work_dir"], "/content/modelpnt/work/trellis2-512");
    assert_eq!(one["work_dir"], two["work_dir"]);
    assert_eq!(
        (&one["prefix"], &two["prefix"]),
        (&json!("art/stump-01"), &json!("art/stump-02"))
    );
    assert_eq!((&one["cache_prefix"], &one["session_id"]), (&json!("env-cache"), &id));
    assert!(one.get("release_at_unix").is_none());
    // The run's allowance is its own; the latest it can run to is the session's end.
    assert_eq!(one["max_run_s"], 1800);
    let (_, _, detail) = ops.ledger.session_events().unwrap().pop().unwrap();
    assert_eq!(one["stop_at_unix"], detail["stop_at_unix"]);
    // A fresh token for a long queue, through show_session and through a run's upload.
    fake.cells.borrow_mut().clear();
    let shown = op(&ops, &fake, "show_session", json!({"session_id":id,"upload":true})).unwrap();
    assert_eq!(shown["token_delivered"], true);
    let uploaded = op(
        &ops,
        &fake,
        "show_colab",
        json!({"colab_id":second["colab_id"],"upload":true}),
    )
    .unwrap();
    {
        let cells = fake.cells.borrow();
        assert_eq!(cells.iter().filter(|c| c.contains(TOKEN)).count(), 3);
        let handed = |c: &&String| c.contains("'--token'") && c.contains("input=");
        assert_eq!(cells.iter().filter(handed).count(), 2);
    }
    // The sentinel is in no result, no ledger row and no error.
    for text in [
        session.to_string(),
        first.to_string(),
        second.to_string(),
        shown.to_string(),
        uploaded.to_string(),
        format!("{:?}", ops.ledger.events(None, 200).unwrap()),
        format!("{:?}", ops.ledger.session_events().unwrap()),
    ] {
        assert!(!text.contains(TOKEN), "{text}");
    }
    // No token configured: a bucket run is refused before anything is queued.
    let bare = crate::colab_jobs::tests::ops(&[
        ("GOOGLE_ACCESS_TOKEN", "google-stand-in"),
        ("MODELPNT_GOOGLE_STORAGE_API", &gcs),
    ]);
    let fake = Fake::new();
    let session = op(&bare, &fake, "start_session", highmem).unwrap();
    fake.sources.borrow_mut().clear();
    let refused = run(&bare, &fake, recipe("art/stump-01", &session["session_id"]))
        .unwrap_err()
        .to_string();
    assert!(refused.contains("COLAB_STORAGE_TOKEN"), "{refused}");
    assert!(fake.sources.borrow().is_empty() && runs(&bare).unwrap().is_empty());
    let args = json!({"session_id":session["session_id"],"upload":true});
    assert!(op(&bare, &fake, "show_session", args).is_err());
}

#[test]
fn a_recipe_that_needs_more_memory_than_the_session_has_is_refused() {
    let ops = ops(&[("COLAB_STORAGE_TOKEN", TOKEN)]);
    let fake = Fake::new();
    let session = started(&ops, &fake);
    let args = json!({"recipe":TRELLIS,"detach":true,"max_run_s":1800,"bucket":"art-bucket",
        "prefix":"art/stump-01","session_id":session["session_id"],"confirm":true});
    // Refused on the arguments alone, before the bucket is read.
    let work = crate::colab_jobs::job(&args).unwrap();
    let live = fake.live.borrow().clone();
    let refused = submit(&ops, &fake, work, None, inputs::PERSON_TIME, &live).unwrap_err();
    assert!(refused.to_string().contains("highmem"), "{refused}");
    assert!(runs(&ops).unwrap().is_empty());
}

#[test]
fn a_session_with_too_little_life_left_takes_no_run() {
    let (ops, fake) = (ops(&[]), Fake::new());
    let session = started(&ops, &fake);
    let late = at_another_time(&ops, now() + 60.0);
    fake.sources.borrow_mut().clear();
    let refused = run(&late, &fake, work(&session, "print('x')")).unwrap_err().to_string();
    assert!(refused.contains("too little"), "{refused}");
    assert!(runs(&late).unwrap().is_empty() && fake.sources.borrow().is_empty());
    assert!(outcomes(&late).is_empty());
}

#[test]
fn two_callers_cannot_start_a_session_at_once() {
    let ledger = Ledger::in_memory().unwrap();
    let first = json!({"session_id":"s-0123456789ab","request_id":"1"});
    let second = json!({"session_id":"s-ba9876543210","request_id":"2"});
    ledger.claim_session("mcp:first", &first).unwrap();
    assert!(ledger.claim_session("mcp:second", &second).is_err());
    // Answered, whichever way: the next request may go ahead.
    ledger
        .record("mcp:first", None, "start_session", "failed", first)
        .unwrap();
    ledger.claim_session("mcp:second", &second).unwrap();
}

#[test]
fn the_plan_and_the_session_carry_its_slots_and_the_grace_for_a_first_run() {
    let plan = offline("plan_session", &json!({"max_life_s":7200,"slots":3}))
        .unwrap()
        .unwrap();
    let plan = &plan["plan"];
    assert_eq!(
        (&plan["slots"], &plan["first_job_grace_s"]),
        (&json!(3), &json!(GRACE_S))
    );
    let sharing = plan["sharing"].as_str().unwrap();
    assert!(
        sharing.contains("up to 3 runs") && sharing.contains("40 GB or 80 GB"),
        "{sharing}"
    );
    assert!(sharing.contains("exclusive") && sharing.contains("passed over three times"));
    assert!(
        plan["release"][0]
            .as_str()
            .unwrap()
            .contains("300 s after the session did")
    );
    // One slot unless asked: a session is as it was.
    let one = offline("plan_session", &json!({"max_life_s":7200})).unwrap().unwrap();
    assert_eq!(
        (&one["plan"]["slots"], &one["plan"]["sharing"]),
        (&json!(1), &json!("one run at a time"))
    );
    let refused = |args: Value| offline("plan_session", &args).unwrap_err().to_string();
    assert!(refused(json!({"max_life_s":3600,"slots":0})).contains("1 to 8"));
    assert!(refused(json!({"max_life_s":3600,"slots":9})).contains("1 to 8"));
    assert!(refused(json!({"max_life_s":3600,"first_job_grace_s":1801})).contains("0 to 1800"));
    // The supervisor is told both, and the ledger keeps them for a renewal.
    let (ops, fake) = (ops(&[]), Fake::new());
    let args = json!({"max_life_s":3600,"slots":4,"first_job_grace_s":900,"confirm":true});
    let session = op(&ops, &fake, "start_session", args).unwrap();
    assert_eq!(session["slots"], 4);
    let sent = fake.sources.borrow().join("\n");
    let packed = sent.split("b64decode('").nth(1).unwrap().split('\'').next().unwrap();
    let files: Value = serde_json::from_slice(&STANDARD.decode(packed).unwrap()).unwrap();
    let info: Value = serde_json::from_str(files["session.json"].as_str().unwrap()).unwrap();
    assert_eq!(
        (&info["slots"], &info["first_job_grace_s"], &info["idle_s"]),
        (&json!(4), &json!(900), &json!(IDLE_S))
    );
    fake.live.borrow_mut().clear();
    let mut again = work(&session, "print('x')");
    again["renew"] = json!(true);
    run(&ops, &fake, again).unwrap();
    let (_, _, detail) = ops.ledger.session_events().unwrap().pop().unwrap();
    assert_eq!(
        (&detail["slots"], &detail["first_job_grace_s"]),
        (&json!(4), &json!(900))
    );
    // What the supervisor says of its slots and the card reaches the caller.
    *fake.supervisor.borrow_mut() = json!({"state":"busy","current":"c-1","queued":["c-3"],
        "slots":[{"slot":1,"state":"running","run_id":"c-1","vram_gb":8,"stage":"generate"},{"slot":2,"state":"free"}],
        "waiting":[{"run_id":"c-3","vram_gb":36,"exclusive":false,"passed_over":2}],
        "gpu":{"name":"NVIDIA A100-SXM4-40GB","memory_total_mib":40960,"memory_used_mib":5120},
        "vram_declared_gb":8,"vram_margin_gb":2,"pid":4242});
    let id = sessions(&ops).unwrap()[0]["session_id"].clone();
    let shown = op(&ops, &fake, "show_session", json!({"session_id":id})).unwrap();
    assert_eq!(shown["slots"][0]["vram_gb"], 8);
    assert_eq!(shown["slots"][1]["state"], "free");
    assert_eq!(shown["waiting"][0]["passed_over"], 2);
    assert_eq!(shown["gpu"]["memory_total_mib"], 40960);
    assert_eq!(
        (&shown["vram_declared_gb"], &shown["vram_margin_gb"]),
        (&json!(8), &json!(2))
    );
    assert!(shown.get("pid").is_none());
}

#[test]
fn a_run_tells_the_session_what_memory_it_needs_and_whether_it_must_run_alone() {
    let told = |args: Value| {
        let job = crate::colab_jobs::job(&args).unwrap();
        let files = job.files("c-0123456789ab", 0.0);
        let file: Value = serde_json::from_str(&files[1].1).unwrap();
        (file["vram_gb"].clone(), file["exclusive"].clone(), job.plan_for_test())
    };
    let code = |more: Value| {
        let mut args = json!({"code":"x","detach":true,"max_run_s":600,"session_id":"s-0123456789ab"});
        args.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        args
    };
    // A code job that says nothing has the card to itself.
    let (need, alone, plan) = told(code(json!({})));
    assert_eq!((need, alone), (Value::Null, json!(false)));
    assert!(
        plan["shares_card"]
            .as_str()
            .unwrap()
            .starts_with("no: it declares no vram_gb")
    );
    let (need, alone, plan) = told(code(json!({"vram_gb":6})));
    assert_eq!((need, alone), (json!(6), json!(false)));
    assert!(plan["shares_card"].as_str().unwrap().contains("6 GB fits"));
    let (need, alone, plan) = told(code(json!({"vram_gb":6,"exclusive":true})));
    assert_eq!((need, alone), (json!(6), json!(true)));
    assert!(plan["shares_card"].as_str().unwrap().starts_with("no: exclusive"));
    // A recipe declares its own: its minimum card, and whether it shares at all.
    let recipe = |name: &str| {
        let path = format!("{}/recipes/{name}/recipe.ini", env!("CARGO_MANIFEST_DIR"));
        told(
            json!({"recipe":path,"detach":true,"max_run_s":1800,"bucket":"art-bucket","prefix":"art/x",
            "session_id":"s-0123456789ab"}),
        )
    };
    for alone in ["trellis2-512", "pixal3d"] {
        let (need, exclusive, _) = recipe(alone);
        assert_eq!((need, exclusive), (json!(24), json!(true)), "{alone}");
    }
    let (need, exclusive, _) = recipe("unirig");
    assert_eq!((need, exclusive), (json!(8), json!(false)));
    // Neither belongs to a run with a runtime of its own, and a recipe's need is not the caller's to give.
    let refused = |args: Value| crate::colab_jobs::job(&args).err().unwrap().to_string();
    let plain = json!({"code":"x","detach":true,"max_run_s":600});
    let with = |more: Value| {
        let mut args = plain.clone();
        args.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        args
    };
    assert!(refused(with(json!({"vram_gb":6}))).contains("queued on a session"));
    assert!(refused(with(json!({"exclusive":true}))).contains("session_id"));
    assert!(refused(code(json!({"vram_gb":81}))).contains("1 to 80"));
    let path = format!("{}/recipes/unirig/recipe.ini", env!("CARGO_MANIFEST_DIR"));
    let own = json!({"recipe":path,"detach":true,"max_run_s":1800,"bucket":"art-bucket","prefix":"art/x",
        "session_id":"s-0123456789ab","vram_gb":4});
    assert!(refused(own).contains("a recipe declares its own"));
}

#[test]
fn each_run_is_queued_through_a_kernel_of_its_own_so_no_other_call_holds_it_up() {
    let (ops, fake) = (ops(&[]), Fake::new());
    let session = started(&ops, &fake);
    let own = session["runtime"].as_str().unwrap().to_string() + "/sessions/s1";
    let first = run(&ops, &fake, work(&session, "print('one')")).unwrap();
    let second = run(&ops, &fake, work(&session, "print('two')")).unwrap();
    let kernels: Vec<String> = ops
        .ledger
        .colab_events()
        .unwrap()
        .iter()
        .map(|(_, _, detail)| detail["session"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(kernels.len(), 2);
    assert!(kernels[0] != kernels[1] && !kernels.contains(&own), "{kernels:?}");
    assert_eq!(
        (&first["already_queued"], &second["already_queued"]),
        (&json!(false), &json!(false))
    );
    // The cell that queues waits for nothing: it writes the run's folder,
    // unless that is already queued, and runs the enqueue.
    let sources = fake.sources.borrow();
    let sent = sources.last().unwrap();
    assert!(sent.contains("if not os.path.exists(os.path.join(_mp_run, 'queued.json')):"));
    assert!(sent.contains("'--enqueue', _mp_run"));
}

#[test]
fn a_submission_that_is_not_confirmed_is_sent_again_and_queues_the_run_once() {
    let (ops, fake) = (ops(&[]), Fake::new());
    let session = started(&ops, &fake);
    let run_folder = |fake: &Fake| -> Vec<String> {
        let sources = fake.sources.borrow();
        sources
            .iter()
            .filter(|source| source.contains("'--enqueue'"))
            .map(|source| {
                let at = source.find("_mp_run = '").unwrap() + 11;
                source[at..at + 32].split('\'').next().unwrap().to_string()
            })
            .collect()
    };
    // The answer to the first sending is lost; the second is seen.
    let lossy = Altered::of(&fake);
    lossy.lost.set(1);
    let through = |args: Value| {
        let job = crate::colab_jobs::job(&args).unwrap();
        call_with(&ops, &lossy, "run_colab", &args, Some(job), inputs::PERSON_TIME)
    };
    let queued = through(work(&session, "print('one')")).unwrap();
    let folders = run_folder(&fake);
    assert_eq!(folders.len(), 2);
    // Both sendings name the one run, which is what makes the second harmless.
    assert_eq!(folders[0], folders[1]);
    assert!(folders[0].ends_with(queued["colab_id"].as_str().unwrap()));
    assert_eq!(runs(&ops).unwrap().len(), 1);
    // Never confirmed: an error, nothing recorded, and it says the call can be repeated.
    lossy.lost.set(2);
    let error = through(work(&session, "print('two')")).unwrap_err().to_string();
    assert!(
        error.contains("did not confirm") && error.contains("again is safe"),
        "{error}"
    );
    assert_eq!(runs(&ops).unwrap().len(), 1);
    // The same call again names the same run; the runtime says it was already queued.
    *fake.enqueue.borrow_mut() = json!({"queued":true,"already":true,"queue_position":2,"state":"busy"});
    let again = run(&ops, &fake, work(&session, "print('two')")).unwrap();
    assert_eq!(
        (&again["already_queued"], &again["queue_position"]),
        (&json!(true), &json!(2))
    );
    let folders = run_folder(&fake);
    assert_eq!(folders.len(), 5);
    assert!(folders[2] == folders[3] && folders[3] == folders[4]);
    assert_ne!(folders[0], folders[2]);
    assert!(folders[4].ends_with(again["colab_id"].as_str().unwrap()));
    assert_eq!(runs(&ops).unwrap().len(), 2);
    // The same work queued again on purpose, once the first has ended, is a new run.
    *fake.status.borrow_mut() = json!({"state":"finished"});
    op(&ops, &fake, "show_colab", json!({"colab_id":again["colab_id"]})).unwrap();
    *fake.enqueue.borrow_mut() = json!({"queued":true,"queue_position":1,"state":"idle"});
    let anew = run(&ops, &fake, work(&session, "print('two')")).unwrap();
    assert_ne!(anew["colab_id"], again["colab_id"]);
    assert_eq!(anew["already_queued"], false);
}

#[test]
fn a_renewed_session_is_not_started_until_the_runs_inputs_are_staged() {
    let world = inputs::tests::world_with("session-stage", None, true, &[("COLAB_STORAGE_TOKEN", TOKEN)]);
    let fake = Fake::new();
    let session = op(
        &world.ops,
        &fake,
        "start_session",
        json!({"max_life_s":3600,"highmem":true,"confirm":true}),
    )
    .unwrap();
    // That session is over; the next call is to stage, renew and queue in one.
    fake.live.borrow_mut().clear();
    let args = json!({"recipe":world.path,"detach":true,"max_run_s":1800,"bucket":"art-bucket",
        "prefix":"art/stump-01","session_id":session["session_id"],"renew":true,"confirm":true});
    let work = crate::colab_jobs::job(&args).unwrap();
    // Out of time while staging: no runtime was allocated to sit idle meanwhile.
    let waiting = call_with(&world.ops, &fake, "run_colab", &args, Some(work), Duration::ZERO).unwrap();
    assert_eq!(
        (&waiting["staged"], &waiting["state"]),
        (&json!(false), &json!("staging"))
    );
    assert!(fake.live.borrow().is_empty());
    assert_eq!(sessions(&world.ops).unwrap().len(), 1);
    // Given time: staged, then the session started, then the run queued.
    let queued = run(&world.ops, &fake, args).unwrap();
    assert_eq!(
        (&queued["state"], &queued["inputs"]["done"]),
        (&json!("queued"), &json!(true))
    );
    assert_eq!(fake.live.borrow().len(), 1);
    let mut kinds: Vec<String> = world
        .events()
        .iter()
        .map(|e| format!("{} {}", e["kind"].as_str().unwrap(), e["outcome"].as_str().unwrap()))
        .collect();
    kinds.reverse();
    let staged = kinds.iter().rposition(|kind| kind == "add_input ok").unwrap();
    let renewed = kinds.iter().rposition(|kind| kind == "start_session started").unwrap();
    assert!(staged < renewed, "{kinds:?}");
}

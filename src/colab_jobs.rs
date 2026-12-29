//! Short-lived Colab batch deployments. Never reuse someone else's kernel.
//!
//! A run is either held or detached. A held run keeps the call open while
//! the code executes and releases the runtime before it returns, so it must
//! finish inside the transport's limit. A detached run starts the workload
//! under a launcher inside the runtime, records the runtime and its hard
//! stop time in the ledger and returns; `show_colab` reads it afterwards in
//! short calls and `stop_colab` releases it.
//!
//! A detached run's runtime does not outlive its stop time. The launcher
//! asks Colab to take it back then, or sooner once the run has ended and
//! its outputs are stored; and every later Colab operation releases the
//! runtime of a run that is past its time (`colab_sessions::sweep`). A run
//! given a `session_id` is queued on a session's runtime instead of getting
//! its own: see `colab_sessions`.
use crate::{
    colab::{Client, Colab},
    colab_sessions, inputs, interrupt,
    ledger::{now, rfc3339},
    ops::Ops,
    recipe::{self, BatchRecipe},
};
use anyhow::{Context, Result, bail, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    hash::{BuildHasher, RandomState},
    time::Duration,
};

// Collision avoidance for RPC deduplication, never used for authentication.
pub(crate) fn request_id() -> String {
    let mut bytes = [0u8; 16];
    for part in bytes.chunks_mut(8) {
        part.copy_from_slice(&RandomState::new().hash_one(std::time::SystemTime::now()).to_be_bytes());
    }
    bytes[6] = (bytes[6] & 15) | 64;
    bytes[8] = (bytes[8] & 63) | 128;
    let s = format!("{:032x}", u128::from_be_bytes(bytes));
    format!("{}-{}-{}-{}-{}", &s[..8], &s[8..12], &s[12..16], &s[16..20], &s[20..])
}

/// The launcher copied into every detached run, here and on a RunPod batch
/// Pod. See its own header.
pub(crate) const LAUNCHER: &str = include_str!("colab_launcher.py");
/// The environment cache the launcher loads when a run names a
/// `cache_prefix`, under the name it has on the runtime.
const ENV_CACHE: (&str, &str) = ("modelpnt_env_cache.py", include_str!("colab_env_cache.py"));
/// Where detached runs live on the runtime's disk, which the runtime's
/// release erases.
pub(crate) const RUN_ROOT: &str = "/content/modelpnt";
/// How long a finished run whose outputs are in its bucket keeps its
/// runtime before the launcher gives it back.
const LINGER_S: i64 = 600;
/// The longest a detached run may be given. (table: `max_run_s`)
pub const MAX_RUN_S: i64 = 21_600;

/// One run, worked out from the arguments before anything is allocated.
pub(crate) struct Job {
    /// The scripts to copy, the one to start first, each under its file name.
    pub(crate) scripts: Vec<(String, String)>,
    /// Accelerators to try, best first.
    pub(crate) accelerators: Vec<String>,
    pub(crate) highmem: bool,
    /// Outlive the call: start, record, return.
    pub(crate) detach: bool,
    pub(crate) max_run_s: i64,
    /// Where inputs come from and outputs go, when the run has a bucket.
    pub(crate) bucket: Option<String>,
    pub(crate) prefix: Option<String>,
    pub(crate) recipe: Option<BatchRecipe>,
    /// For a code job with a bucket: the files under the prefix's inputs/
    /// to fetch before it starts. A recipe declares its own.
    pub(crate) inputs: Vec<String>,
    /// The session whose runtime this run is queued on, instead of its own.
    pub(crate) session_id: Option<String>,
    /// Start a new session like the named one if that one has ended.
    pub(crate) renew: bool,
    /// The folder of the bucket where a built environment is kept.
    pub(crate) cache_prefix: Option<String>,
    /// The GPU memory the work declares, by which a session decides what
    /// may run beside it: a recipe's minimum card, or what a code job was
    /// given. None is a job that says nothing, and runs alone.
    pub(crate) vram_gb: Option<i64>,
    /// Run alone on the card, whatever it declares.
    pub(crate) exclusive: bool,
    /// A pipeline step: the run on the same session that must finish
    /// before this one starts. The session's supervisor waits for it.
    pub(crate) needs: Option<String>,
    /// A pipeline step: the product of the step before, which the launcher
    /// makes this run's input (`link_input` in colab_launcher.py).
    pub(crate) input_from: Option<Value>,
}

/// Conservative upper bound for shared job declarations. (table: `vram_gb`)
pub const MAX_VRAM_GB: i64 = 80;

pub(crate) fn bucket_name(name: &str) -> bool {
    (3..=63).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"._-".contains(&b))
}

/// A path of plain names: a bucket prefix, or a file inside a run.
pub(crate) fn plain_path(path: &str) -> bool {
    path.len() <= 200
        && path.split('/').all(|part| {
            !part.is_empty()
                && part != "."
                && part != ".."
                && part.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
        })
}

pub(crate) fn job(args: &Value) -> Result<Job> {
    let text = |name: &str| args[name].as_str().filter(|s| !s.is_empty());
    let detach = args["detach"] == true;
    let recipe = text("recipe").map(recipe::load_batch).transpose()?;
    let (scripts, recipe) = match (recipe, args["code"].as_str()) {
        (Some(_), Some(_)) => bail!("give code or a batch recipe, not both"),
        (Some((recipe, scripts)), None) => {
            ensure!(detach, "a batch recipe runs detached: add detach and max_run_s");
            (scripts, Some(recipe))
        }
        (None, Some(code)) => (vec![("workload.py".to_string(), code.to_string())], None),
        (None, None) => bail!("Python code or a batch recipe required"),
    };
    let bytes: usize = scripts.iter().map(|(_, text)| text.len()).sum();
    ensure!(
        !scripts[0].1.trim().is_empty() && bytes <= 4_194_304,
        "expected 1 to 4194304 bytes of Python"
    );
    ensure!(
        scripts
            .iter()
            .all(|(name, _)| name != "launcher.py" && !name.starts_with("modelpnt_") && name.ends_with(".py")),
        "a run's scripts are .py files, none named launcher.py or modelpnt_*"
    );
    let asked = text("accelerator");
    if let Some(gpu) = asked {
        ensure!(
            crate::table::COLAB_ACCELERATORS.contains(&gpu),
            "unsupported accelerator"
        );
    }
    let accelerators = match (&recipe, asked) {
        (Some(recipe), Some(gpu)) => {
            ensure!(
                recipe.accelerators.iter().any(|a| a == gpu),
                "recipe {} runs on {}, not {gpu}",
                recipe.name,
                recipe.accelerators.join(", ")
            );
            vec![gpu.to_string()]
        }
        (Some(recipe), None) => recipe.accelerators.clone(),
        (None, gpu) => vec![gpu.unwrap_or("A100").to_string()],
    };
    let (bucket, prefix) = (text("bucket"), text("prefix"));
    let max_run_s = args["max_run_s"].as_i64();
    if !detach {
        ensure!(
            max_run_s.is_none() && bucket.is_none() && prefix.is_none(),
            "max_run_s, bucket and prefix belong to a detached run: add detach"
        );
    }
    let max_run_s = match (detach, max_run_s) {
        (true, None) => bail!("a detached run needs max_run_s, its hard stop time"),
        (true, Some(seconds)) => {
            ensure!((60..=MAX_RUN_S).contains(&seconds), "max_run_s is 60 to {MAX_RUN_S}");
            seconds
        }
        (false, _) => 0,
    };
    ensure!(bucket.is_some() == prefix.is_some(), "give bucket and prefix together");
    if let (Some(bucket), Some(prefix)) = (bucket, prefix) {
        ensure!(
            bucket_name(bucket),
            "bucket is a Cloud Storage bucket name, without gs://"
        );
        ensure!(
            plain_path(prefix),
            "prefix is a path of plain names, such as art/stump-01"
        );
    }
    if let Some(recipe) = &recipe {
        ensure!(
            bucket.is_some() || recipe.inputs.is_empty(),
            "recipe {} reads its inputs from a bucket: give bucket and prefix",
            recipe.name
        );
    }
    let inputs: Vec<String> = args["inputs"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|name| name.as_str().map(str::to_string))
        .collect();
    if !inputs.is_empty() {
        ensure!(
            recipe.is_none() && bucket.is_some(),
            "inputs names files for a code job to read from its bucket: give code, detach, bucket and prefix. A \
             recipe declares its own"
        );
        ensure!(
            inputs.len() <= 64
                && inputs
                    .iter()
                    .all(|name| plain_path(name) && name.split('/').count() <= 3),
            "inputs are plain file names under the prefix's inputs/"
        );
    }
    let session_id = text("session_id");
    if let Some(id) = session_id {
        ensure!(
            colab_sessions::session_name(id),
            "session_id is s- and twelve hex digits"
        );
        ensure!(
            detach,
            "a run in a session is queued, not held: add detach and max_run_s"
        );
        ensure!(
            accelerators
                .iter()
                .any(|gpu| crate::table::SESSION_ACCELERATORS.contains(&gpu.as_str())),
            "session GPUs are {}: this work asks for {}",
            crate::table::SESSION_ACCELERATORS.join(", "),
            accelerators.join(", ")
        );
    }
    ensure!(
        args["renew"] != true || session_id.is_some(),
        "renew belongs to a run in a session: give session_id"
    );
    let vram_gb = args["vram_gb"].as_i64();
    if let Some(need) = vram_gb {
        ensure!(
            session_id.is_some() && recipe.is_none(),
            "vram_gb says what a code job queued on a session needs: a recipe declares its own, and a run with \
             a runtime of its own has the whole card"
        );
        ensure!((1..=MAX_VRAM_GB).contains(&need), "vram_gb is 1 to {MAX_VRAM_GB}");
    }
    ensure!(
        args["exclusive"] != true || session_id.is_some(),
        "exclusive belongs to a run in a session: give session_id"
    );
    let cache_prefix = text("cache_prefix");
    if let Some(cache) = cache_prefix {
        ensure!(
            plain_path(cache),
            "cache_prefix is a path of plain names, such as env-cache"
        );
        ensure!(
            recipe.is_some() && bucket.is_some(),
            "cache_prefix keeps a batch recipe's built environment in its bucket: give recipe, bucket and prefix"
        );
    }
    Ok(Job {
        session_id: session_id.map(str::to_string),
        renew: args["renew"] == true,
        cache_prefix: cache_prefix.map(str::to_string),
        vram_gb: vram_gb.or(recipe.as_ref().map(|r| i64::from(r.min_vram_gb))),
        exclusive: args["exclusive"] == true || recipe.as_ref().is_some_and(|r| r.exclusive),
        highmem: args["highmem"] == true || recipe.as_ref().is_some_and(|r| r.highmem),
        scripts,
        accelerators,
        detach,
        max_run_s,
        bucket: bucket.map(str::to_string),
        prefix: prefix.map(str::to_string),
        recipe,
        inputs,
        needs: None,
        input_from: None,
    })
}

impl Job {
    fn spec(&self, gpu: &str) -> Value {
        let shape = if self.highmem {
            "SHAPE_HIGHMEM"
        } else {
            "SHAPE_STANDARD"
        };
        json!({"variant":"VARIANT_GPU","accelerator":gpu,"shape":shape})
    }

    /// What identifies this work: the scripts, and where their results go.
    /// Two sessions may not allocate for the same one at once.
    pub(crate) fn digest(&self) -> String {
        // A single script and no bucket hashes as the source alone did.
        if self.scripts.len() == 1 && self.bucket.is_none() {
            return format!("{:x}", Sha256::digest(&self.scripts[0].1));
        }
        let mut hash = Sha256::new();
        for (name, text) in &self.scripts {
            hash.update(name.as_bytes());
            hash.update([0]);
            hash.update(text.as_bytes());
            hash.update([0]);
        }
        if let (Some(bucket), Some(prefix)) = (&self.bucket, &self.prefix) {
            hash.update(format!("gs://{bucket}/{prefix}"));
        }
        format!("{:x}", hash.finalize())
    }

    /// Every output goes under this folder, in the run and in the bucket.
    pub(crate) fn output_folder(&self) -> &'static str {
        self.recipe.as_ref().map_or("out", BatchRecipe::output_folder)
    }

    /// The recipe's declared files, when it has any, and where they go.
    fn fetched(&self) -> Option<(&BatchRecipe, &str, &str)> {
        let recipe = self.recipe.as_ref().filter(|recipe| !recipe.fetch.is_empty())?;
        Some((recipe, self.bucket.as_deref()?, self.prefix.as_deref()?))
    }

    /// What the bucket holds of the recipe's declared files. Refuses when
    /// one still has to be downloaded and there is no Hugging Face key.
    pub(crate) fn survey(&self, ops: &Ops) -> Result<Option<inputs::Survey>> {
        self.fetched()
            .map(|(recipe, bucket, prefix)| inputs::survey(&ops.settings, recipe, bucket, prefix))
            .transpose()
    }

    /// For a plan: which declared files a confirmed run would stage first.
    /// A bucket that cannot be read leaves that unknown, and the plan says so.
    fn staging_plan(&self, ops: &Ops) -> Option<Value> {
        let (recipe, bucket, prefix) = self.fetched()?;
        Some(
            inputs::plan_for(&ops.settings, recipe, bucket, prefix).unwrap_or_else(|_| {
                json!({
                    "files": recipe.fetch.iter().map(recipe::Fetch::summary).collect::<Vec<_>>(),
                    "state": "unknown: the bucket could not be read, so what is already staged is not known",
                })
            }),
        )
    }

    #[cfg(test)]
    pub(crate) fn plan_for_test(&self) -> Value {
        self.plan()
    }

    /// What a confirmed call would do. Never the source itself.
    fn plan(&self) -> Value {
        let mut plan = json!({
            "runtimeSpec": self.spec(&self.accelerators[0]),
            "bytes": self.scripts.iter().map(|(_, text)| text.len()).sum::<usize>(),
            "sha256": self.digest(),
            "billing": "personal Colab compute units",
            "delete_after_run": !self.detach
        });
        if self.detach {
            plan["detach"] = json!(true);
            plan["max_run_s"] = json!(self.max_run_s);
            plan["accelerators"] = json!(self.accelerators);
            plan["output_folder"] = json!(self.output_folder());
            plan["bucket"] = json!(self.bucket);
            plan["prefix"] = json!(self.prefix);
            plan["release"] = json!(format!(
                "the runtime bills compute units until it is released: by stop_colab, by its launcher at the stop \
                 time or {LINGER_S} s after the run ended with its outputs in the bucket, or by the next Colab \
                 operation after the stop time. {}",
                colab_sessions::SELF_RELEASE_UNVERIFIED
            ));
        }
        if let Some(id) = &self.session_id {
            plan["session_id"] = json!(id);
            plan["renew"] = json!(self.renew);
            plan["billing"] = json!(
                "no new runtime: the session's runtime is already consuming personal Colab compute units, \
                 and this run restarts its idle window when it ends"
            );
            plan["release"] = json!("the session's, at its idle window or lifetime: see show_session");
            plan["queue"] = json!(
                "queued behind the session's other runs and started in order; max_run_s counts from its own \
                 start and never past the session's lifetime"
            );
            plan["vram_gb"] = json!(self.vram_gb);
            plan["shares_card"] = json!(match (self.exclusive, self.vram_gb) {
                (true, _) => "no: exclusive, it runs alone".to_string(),
                (false, None) => "no: it declares no vram_gb, so it runs alone".to_string(),
                (false, Some(need)) =>
                    format!("when the session has a free slot and {need} GB fits beside what the running jobs declared"),
            });
        }
        if let Some(cache) = &self.cache_prefix {
            plan["env_cache"] = json!({
                "bucket": self.bucket, "cache_prefix": cache,
                "note": "the install stage's folders are restored from here when an archive matches the \
                         recipe's pins and the runtime image, and stored here after a build; an archive is a \
                         few GB kept in the bucket until you delete it",
            });
        }
        if let Some(recipe) = &self.recipe {
            plan["recipe"] = recipe.summary();
        }
        plan
    }

    /// Where the workload builds. A recipe's is the same on every runtime,
    /// so a session's next run finds the environment the last one built,
    /// and an archive of it can be unpacked where its paths point.
    fn work_dir(&self) -> Option<String> {
        self.recipe
            .as_ref()
            .filter(|recipe| plain_path(&recipe.name) && !recipe.name.contains('/'))
            .map(|recipe| format!("{RUN_ROOT}/work/{}", recipe.name))
    }

    /// Everything copied into the run's folder: the launcher, the job and
    /// the scripts, and the environment cache when the run uses one.
    pub(crate) fn files(&self, colab_id: &str, stop_at: f64) -> Vec<(String, String)> {
        let mut files = vec![
            ("launcher.py".to_string(), LAUNCHER.to_string()),
            ("job.json".to_string(), job_file(self, colab_id, stop_at).to_string()),
        ];
        if self.cache_prefix.is_some() {
            files.push((ENV_CACHE.0.to_string(), ENV_CACHE.1.to_string()));
        }
        files.extend(self.scripts.iter().cloned());
        files
    }
}

pub(crate) fn owned(name: &str) -> bool {
    name.strip_prefix("runtimes/modelpnt-")
        .is_some_and(|id| id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit()))
}

pub(crate) fn release(client: &dyn Colab, name: &str) -> Result<()> {
    for delay in [0, 2, 5] {
        std::thread::sleep(Duration::from_secs(delay));
        let _ = client.delete(name);
        if client
            .runtimes()
            .is_ok_and(|list| list.iter().all(|r| r["name"] != name))
        {
            return Ok(());
        }
    }
    bail!("cannot confirm deletion of {name}, check colab status and retry colab stop")
}

pub(crate) struct Lease<'a> {
    pub(crate) client: &'a dyn Colab,
    pub(crate) name: &'a str,
    pub(crate) active: bool,
}
impl Drop for Lease<'_> {
    fn drop(&mut self) {
        if self.active {
            let _ = self.client.delete(self.name);
        }
    }
}

pub(crate) fn check_interrupt() -> Result<()> {
    ensure!(!interrupt::requested(), "Colab job interrupted");
    Ok(())
}

fn cells(source: &str) -> Vec<String> {
    let encoded = STANDARD.encode(source);
    let mut parts = Vec::new();
    for chunk in encoded.as_bytes().chunks(88000) {
        let op = if parts.is_empty() { "=" } else { "+=" };
        parts.push(format!("_mp_data{op}'{}'", std::str::from_utf8(chunk).unwrap()));
    }
    let digest = Sha256::digest(source);
    parts.last_mut().unwrap().push_str(&format!(
        "\nimport base64, hashlib\n\
         _mp_source = base64.b64decode(_mp_data)\n\
         if hashlib.sha256(_mp_source).hexdigest() != '{digest:x}': raise ValueError('upload mismatch')\n\
         exec(compile(_mp_source, '<modelpnt>', 'exec'))"
    ));
    parts
}

/// A fresh session on the runtime, once its GPU is seen to be the one asked for.
pub(crate) fn open(client: &dyn Colab, name: &str, gpu: &str) -> Result<(String, String)> {
    check_interrupt()?;
    let session = client.create_session(name, "")?;
    let probe = client.execute(
        &session,
        "import subprocess\n\
         cmd = ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader']\n\
         print(subprocess.check_output(cmd, text=True).splitlines()[0])",
    )?;
    let device = probe["stdout"].as_str().unwrap_or_default().trim().to_string();
    ensure!(
        if gpu == "G4" {
            device.contains("RTX PRO 6000") && device.contains("Blackwell")
        } else {
            device.split([' ', '-']).any(|s| s == gpu)
        },
        "allocated GPU does not match request"
    );
    Ok((session, device))
}

pub(crate) fn upload(client: &dyn Colab, session: &str, source: &str) -> Result<Value> {
    let mut output = Value::Null;
    for cell in cells(source) {
        check_interrupt()?;
        output = client.execute(session, &cell)?;
    }
    Ok(output)
}

fn execute(client: &dyn Colab, name: &str, code: &str, gpu: &str) -> Result<Value> {
    let (session, device) = open(client, name, gpu)?;
    let output = upload(client, &session, code)?;
    Ok(json!({"device":device,"stdout":output["stdout"]}))
}

/// A bearer token is put into one Python string literal, in the body of
/// one call. Anything that could end the literal is refused.
pub(crate) fn token_ok(token: &str) -> bool {
    !token.is_empty()
        && token
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-._~+/=".contains(&b))
}

/// The setting a run's short-lived, bucket-scoped Google token is read from,
/// and the name it had when only Colab runs used it, which still works.
pub(crate) const STORAGE_TOKEN: &str = "MODELPNT_STORAGE_TOKEN";
const OLD_STORAGE_TOKEN: &str = "COLAB_STORAGE_TOKEN";

/// The person's short-lived storage token, when one is configured. It goes
/// to the runtime in a call body, or to a Pod on standard input, and nowhere
/// else: not the ledger, not a result, not an error.
pub(crate) fn storage_token(ops: &Ops) -> Result<Option<String>> {
    let read = |name: &str| -> Result<Option<String>> {
        Ok(match ops.settings.key_command(name) {
            Some(command) => Some(crate::machine::run_key_command(command)?),
            None => ops.settings.get(name).map(str::to_string),
        })
    };
    let token = match read(STORAGE_TOKEN)? {
        Some(token) => Some(token),
        None => read(OLD_STORAGE_TOKEN)?,
    };
    ensure!(token.as_deref().is_none_or(token_ok), "invalid storage token");
    Ok(token)
}

pub(crate) fn run_dir(colab_id: &str) -> String {
    format!("{RUN_ROOT}/{colab_id}")
}

/// The Python that lays out a run folder and starts its launcher detached.
/// The token, if any, was set by the call before and is handed to the
/// launcher on its standard input, then forgotten by the kernel. `run` is
/// the run's folder on the machine.
pub(crate) fn bootstrap(run: &str, files: &[(String, String)]) -> String {
    let map: serde_json::Map<String, Value> = files.iter().map(|(name, text)| (name.clone(), json!(text))).collect();
    let packed = STANDARD.encode(Value::Object(map).to_string());
    format!(
        "import base64, json, os, subprocess, sys\n\
         _mp_run = '{run}'\n\
         os.makedirs(_mp_run)\n\
         for _mp_name, _mp_text in json.loads(base64.b64decode('{packed}')).items():\n\
         \x20   with open(os.path.join(_mp_run, _mp_name), 'w', encoding='utf-8', newline='') as _mp_file:\n\
         \x20       _mp_file.write(_mp_text)\n\
         _mp_child = subprocess.Popen(\n\
         \x20   [sys.executable, os.path.join(_mp_run, 'launcher.py'), _mp_run], stdin=subprocess.PIPE,\n\
         \x20   stdout=open(os.path.join(_mp_run, 'launcher.log'), 'ab'), stderr=subprocess.STDOUT,\n\
         \x20   start_new_session=True)\n\
         _mp_child.stdin.write((globals().pop('_mp_token', '') + '\\n').encode())\n\
         _mp_child.stdin.close()\n\
         print(json.dumps({{'launcher_pid': _mp_child.pid}}))\n"
    )
}

/// The Python that asks the launcher in the run folder `run` for its
/// status, or to upload.
pub(crate) fn ask(run: &str, mode: &str, extra: &[String], with_token: bool) -> String {
    let mut words = format!("sys.executable, '{run}/launcher.py', '{run}', '{mode}'");
    for word in extra {
        words += &format!(", '{word}'");
    }
    let input = if with_token {
        "input=globals().pop('_mp_token', '') + '\\n', "
    } else {
        ""
    };
    format!(
        "import subprocess, sys\n\
         print(subprocess.run([{words}], {input}capture_output=True, text=True, timeout=240).stdout)\n"
    )
}

pub(crate) fn give_token(client: &dyn Colab, session: &str, token: &str) -> Result<()> {
    client.execute(session, &format!("_mp_token = '{token}'"))?;
    Ok(())
}

/// job.json: everything the launcher and the workload are told. No secret.
fn job_file(job: &Job, colab_id: &str, stop_at: f64) -> Value {
    let mut file = json!({
        "colab_id": colab_id, "entry": job.scripts[0].0, "stop_at_unix": stop_at,
        "max_run_s": job.max_run_s, "out_name": job.output_folder(),
        "bucket": job.bucket, "prefix": job.prefix,
        "inputs": job.inputs, "output_use": "",
    });
    if let Some(recipe) = &job.recipe {
        file["inputs"] = json!(recipe.inputs);
        file["output_use"] = json!(recipe.output_use);
        file["recipe"] = recipe.summary();
    }
    if let Some(work) = job.work_dir() {
        file["work_dir"] = json!(work);
    }
    if let Some(cache) = &job.cache_prefix {
        file["cache_prefix"] = json!(cache);
    }
    if let Some(source) = &job.input_from {
        file["input_from"] = source.clone();
    }
    match &job.session_id {
        // The session's supervisor owns the runtime's release, and decides
        // by these what may run beside this job.
        Some(id) => {
            file["session_id"] = json!(id);
            file["vram_gb"] = json!(job.vram_gb);
            file["exclusive"] = json!(job.exclusive);
            if let Some(needs) = &job.needs {
                file["needs"] = json!(needs);
            }
        }
        // A run with a runtime of its own gives it back itself.
        None => {
            file["release_at_unix"] = json!(stop_at);
            file["linger_s"] = json!(LINGER_S);
        }
    }
    file
}

/// One detached run as the ledger knows it: its first record, and the
/// outcome of its last.
pub(crate) struct Run {
    pub(crate) detail: Value,
    pub(crate) outcome: String,
    time: f64,
}

impl Run {
    pub(crate) fn text(&self, key: &str) -> &str {
        self.detail[key].as_str().unwrap_or_default()
    }

    /// The last state the ledger saw. `running` means only that no end
    /// was recorded: `show_colab` asks the runtime.
    pub(crate) fn state(&self) -> &str {
        match self.outcome.as_str() {
            "started" => "running",
            "ok" => "finished",
            other => other,
        }
    }

    pub(crate) fn overdue(&self) -> bool {
        self.outcome == "started" && self.detail["stop_at_unix"].as_f64().is_some_and(|at| now() > at)
    }

    /// Whether the run is queued on a session's runtime, not its own.
    pub(crate) fn in_session(&self) -> bool {
        self.detail["session_id"].is_string()
    }

    fn summary(&self) -> Value {
        json!({
            "colab_id": self.text("colab_id"), "runtime": self.text("runtime"), "state": self.state(),
            "started": rfc3339(self.time), "stop_at": self.detail["stop_at"],
            "overdue": self.overdue(), "accelerator": self.detail["runtimeSpec"]["accelerator"],
            "recipe": self.detail["recipe"], "output_use": self.detail["output_use"],
            "bucket": self.detail["bucket"], "prefix": self.detail["prefix"],
            "output_folder": self.detail["output_folder"], "session_id": self.detail["session_id"],
        })
    }
}

pub(crate) fn ledger_runs(ops: &Ops) -> Result<Vec<Run>> {
    let mut runs: Vec<Run> = Vec::new();
    for (time, outcome, detail) in ops.ledger.colab_events()? {
        match runs.iter_mut().find(|run| run.detail["colab_id"] == detail["colab_id"]) {
            Some(run) => run.outcome = outcome,
            None if outcome == "started" => runs.push(Run { detail, outcome, time }),
            None => {}
        }
    }
    Ok(runs)
}

/// Every detached run in the ledger, newest first. No provider call.
pub fn runs(ops: &Ops) -> Result<Vec<Value>> {
    Ok(ledger_runs(ops)?.iter().rev().map(Run::summary).collect())
}

fn find_run(ops: &Ops, colab_id: &str) -> Result<Run> {
    ledger_runs(ops)?
        .into_iter()
        .find(|run| run.text("colab_id") == colab_id)
        .with_context(|| format!("there is no detached Colab run `{colab_id}` in this ledger: see colab list"))
}

/// Record how a run ended, once.
pub(crate) fn end_run(ops: &Ops, run: &Run, outcome: &str) -> Result<()> {
    if run.outcome == "started" {
        ops.ledger
            .record(&ops.actor, None, "run_colab", outcome, run.detail.clone())?;
    }
    Ok(())
}

/// The launcher's one line of JSON, from a call's printed output.
pub(crate) fn launcher_reply(output: &Value) -> Result<Value> {
    launcher_line(output["stdout"].as_str().unwrap_or_default())
}

/// The launcher's one line of JSON, from what a command printed.
pub(crate) fn launcher_line(printed: &str) -> Result<Value> {
    serde_json::from_str(printed.trim())
        .ok()
        .filter(Value::is_object)
        .context("the run's launcher did not answer")
}

/// What a launcher's `--status` is known to report: only these are passed
/// on to a caller, whatever else a machine printed.
pub(crate) const REPORTED: &[&str] = &[
    "state",
    "runtime_location",
    "stage",
    "stages_done",
    "elapsed_s",
    "remaining_s",
    "exit_code",
    "reason",
    "storage",
    "gpu",
    "outputs",
    "stdout",
    "file",
    "queue_position",
    "env_cache",
    "self_release",
];

/// The ledger's word for a state a launcher reports, when it is an end.
pub(crate) fn ended_as(state: &str) -> Option<&str> {
    match state {
        "finished" => Some("ok"),
        "failed" | "deadline" | "interrupted" => Some(state),
        _ => None,
    }
}

/// Close a run whose runtime is gone, and say how it ended. Its launcher
/// wrote that to the bucket with its last upload; without a bucket, or
/// without that file, it ended as `otherwise` says. A bucket that cannot be
/// read leaves the question open: nothing is recorded, and None is returned.
pub(crate) fn close_gone(ops: &Ops, run: &Run, otherwise: &str) -> Result<Option<String>> {
    if run.outcome != "started" {
        return Ok(Some(run.state().to_string()));
    }
    let outcome = match (run.detail["bucket"].as_str(), run.detail["prefix"].as_str()) {
        (Some(bucket), Some(prefix)) => {
            let folder = run.detail["output_folder"].as_str().unwrap_or("out");
            let read =
                crate::storage::Bucket::new(&ops.settings, bucket, prefix).and_then(|bucket| bucket.run_status(folder));
            let Ok(status) = read else { return Ok(None) };
            status
                .as_ref()
                .and_then(|status| status["state"].as_str())
                .and_then(ended_as)
                .unwrap_or(otherwise)
                .to_string()
        }
        _ => otherwise.to_string(),
    };
    end_run(ops, run, &outcome)?;
    Ok(Some(if outcome == "ok" {
        "finished".to_string()
    } else {
        outcome
    }))
}

pub(crate) fn show(ops: &Ops, client: &dyn Colab, args: &Value) -> Result<Value> {
    let run = find_run(ops, args["colab_id"].as_str().unwrap_or_default())?;
    let name = run.text("runtime");
    let mut result = run.summary();
    if client.runtimes()?.iter().all(|r| r["name"] != name) {
        // The runtime is gone: given back by its launcher or its session,
        // released by an earlier operation, or taken back by Colab. How
        // the run ended is what its launcher last wrote to the bucket.
        match close_gone(ops, &run, "interrupted")? {
            Some(state) => result["state"] = json!(state),
            None => {
                result["state"] = json!("unknown");
                result["reason"] = json!(
                    "the runtime is gone and the bucket could not be read: configure the Google key and ask again"
                );
            }
        }
        result["runtime_present"] = json!(false);
        result["overdue"] = json!(false);
        return Ok(result);
    }
    let colab_id = run.text("colab_id");
    // The session recorded at the start, or a new one if its kernel is
    // gone: the run's files are on the runtime's disk either way.
    let output = args["output"].as_str().unwrap_or_default().to_string();
    ensure!(
        output.is_empty() || plain_path(&output),
        "output is a file name in the run"
    );
    let log_bytes = args["log_bytes"].as_i64().unwrap_or(2000).to_string();
    // A long run outlives the token it started with, so the upload that
    // matters is this one, made with a token minted now.
    let token = if args["upload"] == true {
        ensure!(run.detail["bucket"].is_string(), "this run has no bucket");
        Some(storage_token(ops)?.context("configure COLAB_STORAGE_TOKEN to upload")?)
    } else {
        None
    };
    let status = |session: &str| -> Result<Value> {
        if let Some(token) = &token {
            if let Some(id) = run.detail["session_id"].as_str() {
                // The session's later runs need the fresh token too.
                give_token(client, session, token)?;
                client.execute(session, &colab_sessions::ask(id, "--token", true))?;
            }
            give_token(client, session, token)?;
            launcher_reply(&client.execute(session, &ask(&run_dir(colab_id), "--upload", &[], true))?)?;
        }
        let words = [log_bytes.clone(), output.clone()];
        launcher_reply(&client.execute(session, &ask(&run_dir(colab_id), "--status", &words, false))?)
    };
    let seen = status(run.text("session"))
        .or_else(|_| status(&client.create_session(name, "")?))
        .with_context(|| format!("cannot read run {colab_id} on {name}: check colab status"))?;
    // Only what the launcher is known to report is passed on.
    for key in REPORTED {
        if !seen[*key].is_null() {
            result[*key] = seen[*key].clone();
        }
    }
    let state = result["state"].as_str().unwrap_or_default().to_string();
    let ended = ended_as(&state);
    if let Some(outcome) = ended {
        end_run(ops, &run, outcome)?;
        result["overdue"] = json!(false);
    }
    result["runtime_present"] = json!(true);
    if run.in_session() {
        result["release"] = json!(
            "the session's runtime is given back at its idle window or lifetime: show_session, or stop_session to \
             end it now"
        );
    } else if ended.is_some() || run.overdue() {
        result["release"] = json!(format!(
            "the runtime still bills, until its launcher gives it back or the next Colab operation after the \
             stop time: colab stop --runtime {name} ends it now, once outputs are uploaded or fetched"
        ));
    }
    Ok(result)
}

/// `time` is how long this call may spend staging a recipe's declared
/// files before it must answer: short for an agent, long for a person.
pub fn call(ops: &Ops, tool: &str, args: &Value, time: Duration) -> Result<Value> {
    // A session's plan and list need no network and no project.
    if let Some(answer) = colab_sessions::offline(tool, args)? {
        return Ok(answer);
    }
    let project = args["project"].as_str().context("missing quota project")?;
    ensure!(!project.is_empty(), "missing quota project");
    // Everything that can be refused without the network is refused first.
    let mut work = None;
    match tool {
        "run_colab" => {
            let mut job = job(args)?;
            colab_sessions::bind_job(ops, &mut job, args["accelerator"].is_string())?;
            if args["confirm"] != true {
                let mut plan = job.plan();
                plan["inputs"] = json!(job.staging_plan(ops));
                return Ok(json!({"dry_run":true,"plan":plan}));
            }
            work = Some(job);
        }
        "stop_colab" => {
            ensure!(args["confirm"] == true, "confirm termination");
            ensure!(
                owned(args["runtime"].as_str().unwrap_or_default()),
                "only named modelpnt runtimes can be stopped"
            );
        }
        "show_colab" => {
            find_run(ops, args["colab_id"].as_str().unwrap_or_default())?;
        }
        "status_colab" => {}
        "start_session" | "show_session" | "stop_session" => colab_sessions::check(ops, tool, args)?,
        _ => bail!("unknown Colab operation"),
    }
    let command = ops
        .settings
        .key_command("COLAB_ACCESS_TOKEN")
        .context("configure a Colab key command first")?;
    let client = Client::from_command(command, project)?;
    call_with(ops, &client, tool, args, work, time)
}

pub(crate) fn call_with(
    ops: &Ops,
    client: &dyn Colab,
    tool: &str,
    args: &Value,
    work: Option<Job>,
    time: Duration,
) -> Result<Value> {
    // A recipe's declared files: what the bucket holds is read, and a
    // missing Hugging Face key refused, before anything is asked of Colab.
    let survey = match &work {
        Some(job) => job.survey(ops)?,
        None => None,
    };
    let mut live = client.runtimes()?;
    // Whatever is asked, a runtime past its time is released first. A
    // stop is carried out as asked instead, and records its own end.
    let swept = match tool {
        "stop_colab" | "stop_session" => colab_sessions::Swept::default(),
        _ => colab_sessions::sweep(ops, client, &mut live)?,
    };
    let mut result = answer(ops, client, tool, args, work, time, survey, live)?;
    swept.note(&mut result);
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
fn answer(
    ops: &Ops,
    client: &dyn Colab,
    tool: &str,
    args: &Value,
    work: Option<Job>,
    time: Duration,
    survey: Option<inputs::Survey>,
    live: Vec<Value>,
) -> Result<Value> {
    if tool == "show_colab" {
        return show(ops, client, args);
    }
    if matches!(tool, "start_session" | "show_session" | "stop_session") {
        return colab_sessions::call(ops, client, tool, args, &live);
    }
    if tool == "stop_colab" {
        let name = args["runtime"].as_str().unwrap();
        // A session's runtime carries every run queued on it.
        let runs: Vec<Run> = ledger_runs(ops)?
            .into_iter()
            .filter(|run| run.text("runtime") == name && run.outcome == "started")
            .collect();
        let session = colab_sessions::on_runtime(ops, name)?;
        if live.iter().all(|r| r["name"] != name) {
            // A detached run whose runtime is already gone has nothing to
            // stop; say how it ended instead of refusing.
            ensure!(!runs.is_empty() || session.is_some(), "runtime is not active");
            let mut state = "interrupted".to_string();
            for run in &runs {
                state = close_gone(ops, run, "interrupted")?.unwrap_or(state);
            }
            if let Some(session) = &session {
                colab_sessions::end(ops, session, "released")?;
            }
            return Ok(json!({"runtime":name,"deleted":false,"state":state}));
        }
        ops.ledger
            .record(&ops.actor, None, tool, "requested", json!({"runtime":name}))?;
        release(client, name)?;
        for run in &runs {
            end_run(ops, run, "stopped")?;
        }
        if let Some(session) = &session {
            colab_sessions::end(ops, session, "stopped")?;
        }
        let result = json!({"runtime":name,"deleted":true});
        ops.ledger.record(&ops.actor, None, tool, "ok", result.clone())?;
        return Ok(result);
    }
    let subscription = client.subscription()?;
    let eligible = client.eligible_specs()?;
    if tool == "status_colab" {
        // Runs past their hard stop time whose runtime is still there.
        let overdue: Vec<Value> = ledger_runs(ops)?
            .iter()
            .filter(|run| run.overdue() && live.iter().any(|r| r["name"] == run.text("runtime")))
            .map(|run| json!(run.text("runtime")))
            .collect();
        return Ok(json!({
            "subscription": subscription, "runtimes": live, "active_count": live.len(),
            "eligible": eligible, "unit_balance_available": false, "overdue": overdue,
            "sessions": colab_sessions::live_sessions(ops)?,
        }));
    }
    let job = work.context("missing Colab job")?;
    if job.session_id.is_some() {
        return colab_sessions::submit(ops, client, job, survey, time, &live);
    }
    ensure!(
        matches!(
            subscription["tier"].as_str(),
            Some("SUBSCRIPTION_TIER_PRO" | "SUBSCRIPTION_TIER_PRO_PLUS")
        ),
        "expected personal Colab Pro or Pro+"
    );
    // The first accelerator the account may use, in the order preferred.
    let spec = job
        .accelerators
        .iter()
        .map(|gpu| job.spec(gpu))
        .find(|spec| eligible.contains(spec))
        .context("requested Colab spec is ineligible")?;
    // A detached run that reads or writes a bucket needs its token now,
    // before a runtime is paid for.
    let token = match (&job.bucket, job.detach) {
        (Some(_), true) => Some(storage_token(ops)?.context("configure COLAB_STORAGE_TOKEN for this bucket first")?),
        _ => None,
    };
    // Stage what is not verified in the bucket yet, on this machine, before
    // a runtime is paid for. Out of time: say so, allocate nothing, and
    // let the next call resume.
    let mut staged = Value::Null;
    if let Some(survey) = survey.as_ref().filter(|survey| survey.pending()) {
        staged = inputs::stage(ops, survey, &inputs::Budget::time(time))?;
        if staged["done"] != true {
            return Ok(json!({
                "staged": false, "state": "staging", "inputs": staged,
                "next": "no runtime was allocated: call run_colab again with the same arguments; staging resumes \
                         and the run starts once every input is verified",
            }));
        }
    }
    let id = request_id();
    let short = format!("modelpnt-{}", id.replace('-', ""));
    let name = format!("runtimes/{short}");
    ensure!(live.iter().all(|r| r["name"] != name), "runtime name collision");
    let mut detail = json!({"runtime":name,"runtimeSpec":spec,"request_id":id,"claim":job.digest()});
    let colab_id = format!("c-{}", &short[9..21]);
    // The hard stop time counts from the request, so allocation and setup
    // come out of the run's allowance and never extend it.
    let stop_at = now() + job.max_run_s as f64;
    if job.detach {
        for (key, value) in [
            ("colab_id", json!(colab_id)),
            ("max_run_s", json!(job.max_run_s)),
            ("stop_at_unix", json!(stop_at.floor())),
            ("stop_at", json!(rfc3339(stop_at))),
            ("bucket", json!(job.bucket)),
            ("prefix", json!(job.prefix)),
            ("output_folder", json!(job.output_folder())),
            ("recipe", json!(job.recipe.as_ref().map(|r| r.name.as_str()))),
            ("output_use", json!(job.recipe.as_ref().map(|r| r.output_use.as_str()))),
        ] {
            detail[key] = value;
        }
    }
    check_interrupt()?;
    ops.ledger.claim_colab(&ops.actor, &detail, &live)?;
    // The server may allocate even if the response is lost. Reconcile this
    // unique request name before doing anything else. Never submit another
    // create or borrow an unrelated runtime to recover.
    let runtime = match client.create_runtime(&short, &spec, &id) {
        Ok(runtime) => runtime,
        Err(error) => match crate::colab::reconcile_creation(client.runtimes(), &name, error) {
            Ok(runtime) => runtime,
            Err(error) => {
                ops.ledger.record(&ops.actor, None, tool, "unconfirmed", detail)?;
                return Err(error);
            }
        },
    };
    ensure!(runtime["name"] == name, "unexpected runtime name, inspect colab status");
    let mut lease = Lease {
        client,
        name: &name,
        active: true,
    };
    let gpu = spec["accelerator"].as_str().unwrap();
    let matched = runtime["runtimeSpec"] == spec;
    if job.detach && matched {
        let started = (|| -> Result<(String, String)> {
            let (session, device) = open(client, &name, gpu)?;
            if let Some(token) = &token {
                give_token(client, &session, token)?;
            }
            let files = job.files(&colab_id, stop_at.floor());
            let reply = launcher_reply(&upload(client, &session, &bootstrap(&run_dir(&colab_id), &files))?)?;
            ensure!(reply["launcher_pid"].is_number(), "the run's launcher did not start");
            Ok((session, device))
        })();
        // Started: the runtime now outlives this call, on the ledger's
        // record of it. Not started: release it like any failed run.
        let error = match started {
            Ok((session, device)) => {
                detail["session"] = json!(session);
                ops.ledger.record(&ops.actor, None, tool, "started", detail.clone())?;
                lease.active = false;
                return Ok(json!({
                    "colab_id": colab_id, "runtime": name, "detached": true, "state": "running",
                    "device": device, "stop_at": detail["stop_at"], "max_run_s": job.max_run_s,
                    "output_folder": job.output_folder(), "inputs": staged,
                    "next": "show_colab reads progress; the runtime bills until stop_colab, until its launcher gives it \
                             back at the stop time or soon after the outputs are stored, or until the next Colab \
                             operation after the stop time",
                }));
            }
            Err(error) => error,
        };
        let cleanup = release(client, &name);
        lease.active = false;
        let outcome = if cleanup.is_err() { "cleanup_failed" } else { "failed" };
        ops.ledger.record(&ops.actor, None, tool, outcome, detail)?;
        cleanup?;
        return Err(error);
    }
    let held = if matched {
        execute(client, &name, &job.scripts[0].1, gpu)
    } else {
        Err(anyhow::anyhow!("allocated Colab spec did not match"))
    };
    let cleanup = release(client, &name);
    lease.active = false;
    let outcome = if cleanup.is_err() {
        "cleanup_failed"
    } else if held.is_err() {
        "failed"
    } else {
        "ok"
    };
    ops.ledger.record(&ops.actor, None, tool, outcome, detail)?;
    cleanup?;
    Ok(json!({"runtime":name,"deleted":true,"result":held?}))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    #[test]
    fn parallel_workers_share_reservations_but_distinct_sources_can_run() {
        let ledger = crate::ledger::Ledger::in_memory().unwrap();
        let a = json!({"claim":"a","runtime":"runtimes/first","request_id":"1"});
        let b = json!({"claim":"b","runtime":"runtimes/second","request_id":"2"});
        ledger.claim_colab("mcp:first", &a, &[]).unwrap();
        ledger.claim_colab("mcp:second", &b, &[]).unwrap();
        assert!(ledger.claim_colab("mcp:second", &a, &[]).is_err());
        ledger.record("mcp:first", None, "run_colab", "ok", a.clone()).unwrap();
        assert!(
            ledger
                .claim_colab("mcp:second", &a, &[json!({"name":"runtimes/first"})])
                .is_err()
        );
        ledger.claim_colab("mcp:second", &a, &[]).unwrap();
    }
    #[test]
    fn preview_never_copies_source() {
        let p = job(&json!({"code":"secret_code"})).unwrap().plan();
        assert!(!p.to_string().contains("secret_code"));
        assert_eq!(p["runtimeSpec"]["accelerator"], "A100");
        assert_eq!(p["sha256"], format!("{:x}", Sha256::digest("secret_code")));
        assert_eq!(p["delete_after_run"], true);
        assert!(job(&json!({"code":" ","accelerator":"L4"})).is_err());
        assert!(job(&json!({"code":"print(1)","accelerator":"unknown"})).is_err());
    }
    use std::cell::RefCell;

    pub(crate) const TOKEN: &str = "ya29.planted-token";
    pub(crate) const TRELLIS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/recipes/trellis2-512/recipe.ini");

    /// Colab, as far as the job code can tell: runtimes that exist until
    /// deleted, and a kernel that answers the launcher's questions.
    pub(crate) struct Fake {
        pub(crate) live: RefCell<Vec<Value>>,
        pub(crate) cells: RefCell<Vec<String>>,
        pub(crate) status: RefCell<Value>,
        /// What the uploaded source prints when it runs.
        pub(crate) printed: RefCell<String>,
        /// What a session's supervisor answers: its status, and a run queued.
        pub(crate) supervisor: RefCell<Value>,
        pub(crate) enqueue: RefCell<Value>,
        /// Every uploaded source, as the kernel would run it.
        pub(crate) sources: RefCell<Vec<String>>,
        /// Kernels that no longer answer.
        pub(crate) dead_kernels: RefCell<Vec<String>>,
        pending: RefCell<String>,
    }

    impl Fake {
        pub(crate) fn new() -> Fake {
            Fake {
                supervisor: RefCell::new(json!({"state":"idle","queued":[],"done":[],"current":"",
                    "life_remaining_s":3000,"idle_remaining_s":500,"connectionInfo":"private"})),
                enqueue: RefCell::new(json!({"queued":true,"queue_position":1,"state":"idle"})),
                sources: RefCell::new(Vec::new()),
                dead_kernels: RefCell::new(Vec::new()),
                pending: RefCell::new(String::new()),
                live: RefCell::new(Vec::new()),
                cells: RefCell::new(Vec::new()),
                status: RefCell::new(
                    json!({"state":"running","stage":"install","elapsed_s":5,"remaining_s":595,
                    "gpu":{"name":"NVIDIA A100-SXM4-40GB","memory_used_mib":10,"memory_total_mib":40960},
                    "stdout":"log line","connectionInfo":"private"}),
                ),
                printed: RefCell::new(json!({"launcher_pid":77}).to_string()),
            }
        }
    }

    impl Colab for Fake {
        fn subscription(&self) -> Result<Value> {
            Ok(json!({"tier":"SUBSCRIPTION_TIER_PRO"}))
        }
        fn runtimes(&self) -> Result<Vec<Value>> {
            Ok(self.live.borrow().clone())
        }
        fn eligible_specs(&self) -> Result<Vec<Value>> {
            Ok(["A100", "L4"]
                .iter()
                .flat_map(|gpu| {
                    ["SHAPE_STANDARD", "SHAPE_HIGHMEM"]
                        .map(|shape| json!({"variant":"VARIANT_GPU","accelerator":gpu,"shape":shape}))
                })
                .collect())
        }
        fn create_runtime(&self, runtime_id: &str, key: &Value, _: &str) -> Result<Value> {
            let runtime = json!({"name":format!("runtimes/{runtime_id}"),"runtimeSpec":key});
            self.live.borrow_mut().push(runtime.clone());
            Ok(runtime)
        }
        fn create_session(&self, runtime: &str, _: &str) -> Result<String> {
            let made = self.cells.borrow().iter().filter(|c| c.starts_with("# kernel")).count();
            self.cells.borrow_mut().push(format!("# kernel {}", made + 1));
            Ok(format!("{runtime}/sessions/s{}", made + 1))
        }
        fn execute(&self, kernel: &str, code: &str) -> Result<Value> {
            ensure!(
                !self.dead_kernels.borrow().iter().any(|dead| dead == kernel),
                "kernel gone"
            );
            self.cells.borrow_mut().push(code.to_string());
            // An upload arrives as base64 pieces and runs with the last.
            if let Some(piece) = code.strip_prefix("_mp_data") {
                let line = piece.lines().next().unwrap_or_default();
                if !line.starts_with('+') {
                    self.pending.borrow_mut().clear();
                }
                let data = line.split('\'').nth(1).unwrap_or_default();
                self.pending.borrow_mut().push_str(data);
            }
            let supervisor = code.contains("modelpnt_session.py");
            let stdout = if code.contains("--query-gpu=name") {
                "NVIDIA A100-SXM4-40GB\n".to_string()
            } else if supervisor && code.contains("'--status'") {
                self.supervisor.borrow().to_string()
            } else if supervisor && code.contains("'--cancel'") {
                json!({"cancelled":true,"state":"queued"}).to_string()
            } else if supervisor && code.contains("'--token'") {
                json!({"delivered":true}).to_string()
            } else if code.contains("'--status'") {
                self.status.borrow().to_string()
            } else if code.contains("'--upload'") {
                json!({"state":"ok","uploaded":2}).to_string()
            } else if code.contains("exec(compile(") {
                let source = String::from_utf8(STANDARD.decode(self.pending.borrow().as_bytes()).unwrap()).unwrap();
                let printed = if source.contains("'--enqueue'") {
                    self.enqueue.borrow().to_string()
                } else if source.contains("supervisor.log") {
                    json!({"supervisor_pid":88,"ready":true,"release_address":true}).to_string()
                } else {
                    self.printed.borrow().clone()
                };
                self.sources.borrow_mut().push(source);
                printed
            } else {
                String::new()
            };
            Ok(json!({"stdout":stdout}))
        }
        fn delete(&self, runtime: &str) -> Result<()> {
            self.live.borrow_mut().retain(|r| r["name"] != runtime);
            Ok(())
        }
    }

    pub(crate) fn ops(settings: &[(&str, &str)]) -> Ops {
        Ops {
            settings: crate::settings::Settings::from_pairs(settings),
            ledger: crate::ledger::Ledger::in_memory().unwrap(),
            actor: "mcp:test".into(),
            recipe: None,
            db_path: "unused.sqlite3".into(),
        }
    }

    pub(crate) fn run(ops: &Ops, fake: &Fake, args: Value) -> Result<Value> {
        let work = job(&args)?;
        call_with(ops, fake, "run_colab", &args, Some(work), inputs::PERSON_TIME)
    }

    fn detached(ops: &Ops, fake: &Fake) -> Value {
        let args = json!({"code":"print('work')","detach":true,"max_run_s":600,"confirm":true});
        run(ops, fake, args).unwrap()
    }

    /// A code job names the files it reads; the launcher fetches them
    /// into the folder the code is told of.
    #[test]
    fn a_code_job_names_the_inputs_it_reads_from_its_bucket() {
        let base = json!({"code":"print(1)","detach":true,"max_run_s":600,"bucket":"art-bucket",
            "prefix":"scratch/one","inputs":["mesh.glb","refs/front.png"]});
        let work = job(&base).unwrap();
        let file = job_file(&work, "c-0123456789ab", 0.0);
        assert_eq!(file["inputs"], json!(["mesh.glb", "refs/front.png"]));
        // Nothing asked for, nothing fetched.
        let mut none = base.clone();
        none.as_object_mut().unwrap().remove("inputs");
        assert_eq!(
            job_file(&job(&none).unwrap(), "c-0123456789ab", 0.0)["inputs"],
            json!([])
        );
        for (change, why) in [
            (json!({"inputs": ["../secrets"]}), "plain file names"),
            (json!({"inputs": ["a/b/c/d.png"]}), "plain file names"),
            (
                json!({"bucket": null, "prefix": null}),
                "give code, detach, bucket and prefix",
            ),
        ] {
            let mut args = base.clone();
            for (key, value) in change.as_object().unwrap() {
                args[key] = value.clone();
            }
            let error = job(&args).err().unwrap().to_string();
            assert!(error.contains(why), "{error}");
        }
        // A recipe's inputs are its own declaration.
        let recipe = json!({"recipe":TRELLIS,"detach":true,"max_run_s":600,"bucket":"art-bucket",
            "prefix":"scratch/one","inputs":["mesh.glb"]});
        assert!(
            job(&recipe)
                .err()
                .unwrap()
                .to_string()
                .contains("A recipe declares its own")
        );
    }

    pub(crate) fn outcomes(ops: &Ops) -> Vec<String> {
        ops.ledger
            .colab_events()
            .unwrap()
            .into_iter()
            .map(|(_, outcome, _)| outcome)
            .collect()
    }

    #[test]
    fn a_detached_run_returns_at_once_and_leaves_its_runtime_recorded_with_a_stop_time() {
        let (ops, fake) = (ops(&[]), Fake::new());
        let before = now();
        let started = detached(&ops, &fake);
        assert_eq!(started["detached"], true);
        assert_eq!(started["state"], "running");
        let colab_id = started["colab_id"].as_str().unwrap();
        assert!(colab_id.starts_with("c-") && colab_id.len() == 14, "{colab_id}");
        // The runtime outlives the call, and the ledger says until when.
        assert_eq!(fake.live.borrow().len(), 1);
        assert_eq!(outcomes(&ops), ["requested", "started"]);
        let (_, _, detail) = ops.ledger.colab_events().unwrap().pop().unwrap();
        assert_eq!(detail["runtime"], started["runtime"]);
        assert_eq!(
            detail["session"],
            format!("{}/sessions/s1", started["runtime"].as_str().unwrap())
        );
        let stop_at = detail["stop_at_unix"].as_f64().unwrap();
        assert!((before + 599.0..=now() + 600.0).contains(&stop_at), "{stop_at}");
        assert_eq!(detail["stop_at"], started["stop_at"]);
        assert_eq!(detail["max_run_s"], 600);
        // What the runtime was sent: the launcher, the job and the work.
        let sent = fake.cells.borrow().join("\n");
        assert!(sent.contains("exec(compile(") && !sent.contains("_mp_token ="));
        let listed = runs(&ops).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0]["state"], "running");
        assert_eq!(listed[0]["overdue"], false);
        // The same work cannot be allocated twice while its runtime lives.
        let again = json!({"code":"print('work')","detach":true,"max_run_s":600,"confirm":true});
        assert!(run(&ops, &fake, again).is_err());
        assert_eq!(fake.live.borrow().len(), 1);
    }

    #[test]
    fn the_run_folder_holds_the_launcher_the_job_and_the_scripts_but_no_secret() {
        let work = job(&json!({"code":"print('work')","detach":true,"max_run_s":900,
            "bucket":"art-bucket","prefix":"art/stump-01"}))
        .unwrap();
        let file = job_file(&work, "c-0123456789ab", 1_800_000_000.0);
        assert_eq!(file["entry"], "workload.py");
        assert_eq!(file["out_name"], "out");
        assert_eq!(file["bucket"], "art-bucket");
        assert_eq!(file["max_run_s"], 900);
        assert_eq!(file["stop_at_unix"], 1_800_000_000.0);
        let files = vec![
            ("launcher.py".to_string(), LAUNCHER.to_string()),
            ("job.json".to_string(), file.to_string()),
        ];
        let code = bootstrap(&run_dir("c-0123456789ab"), &files);
        assert!(code.contains("'/content/modelpnt/c-0123456789ab'"));
        assert!(code.contains("start_new_session=True"));
        // The token is taken from the kernel and handed over on a pipe.
        assert!(code.contains("globals().pop('_mp_token', '')"));
        // The launcher has no way to hold a runtime open, only to end work.
        assert!(LAUNCHER.contains("stop_at_unix") && !LAUNCHER.to_lowercase().contains("keepalive"));
        let ask = ask(
            &run_dir("c-0123456789ab"),
            "--status",
            &["2000".into(), "result.json".into()],
            false,
        );
        assert!(ask.contains("'--status', '2000', 'result.json'") && !ask.contains("input="));
    }

    #[test]
    fn a_storage_token_travels_in_one_call_body_and_reaches_no_record() {
        let ops = ops(&[("COLAB_STORAGE_TOKEN", TOKEN)]);
        let fake = Fake::new();
        let args = json!({"code":"print('work')","detach":true,"max_run_s":600,"bucket":"art-bucket",
            "prefix":"art/stump-01","confirm":true});
        let started = run(&ops, &fake, args.clone()).unwrap();
        let with_token: Vec<String> = fake
            .cells
            .borrow()
            .iter()
            .filter(|cell| cell.contains(TOKEN))
            .cloned()
            .collect();
        assert_eq!(with_token, [format!("_mp_token = '{TOKEN}'")]);
        assert!(!started.to_string().contains(TOKEN));
        assert!(!format!("{:?}", ops.ledger.events(None, 100).unwrap()).contains(TOKEN));
        // A later short call uploads with a token minted then.
        fake.cells.borrow_mut().clear();
        let shown = show(&ops, &fake, &json!({"colab_id":started["colab_id"],"upload":true})).unwrap();
        assert_eq!(fake.cells.borrow().iter().filter(|c| c.contains(TOKEN)).count(), 1);
        assert!(
            fake.cells
                .borrow()
                .iter()
                .any(|c| c.contains("'--upload'") && c.contains("input="))
        );
        assert!(!shown.to_string().contains(TOKEN));
        // No token configured: refused before a runtime is paid for.
        let (bare, other) = (super::tests::ops(&[]), Fake::new());
        assert!(
            run(&bare, &other, args)
                .unwrap_err()
                .to_string()
                .contains("COLAB_STORAGE_TOKEN")
        );
        assert!(other.live.borrow().is_empty());
        assert!(token_ok(TOKEN) && !token_ok("a'b") && !token_ok("a\\nb") && !token_ok(""));
    }

    #[test]
    fn show_reads_a_run_in_one_call_and_records_its_end_once() {
        let (ops, fake) = (ops(&[]), Fake::new());
        let started = detached(&ops, &fake);
        let args = json!({"colab_id":started["colab_id"]});
        let shown = show(&ops, &fake, &args).unwrap();
        assert_eq!(shown["state"], "running");
        assert_eq!(shown["stage"], "install");
        assert_eq!(shown["gpu"]["memory_total_mib"], 40960);
        assert_eq!(shown["stdout"], "log line");
        assert_eq!(shown["runtime_present"], true);
        // Only what the launcher is known to report is passed on.
        assert!(shown.get("connectionInfo").is_none() && shown.get("release").is_none());
        fake.status.borrow_mut()["state"] = json!("finished");
        for _ in 0..2 {
            let shown = show(&ops, &fake, &args).unwrap();
            assert_eq!(shown["state"], "finished");
            assert!(shown["release"].as_str().unwrap().contains("colab stop"));
        }
        assert_eq!(outcomes(&ops), ["requested", "started", "ok"]);
        assert_eq!(runs(&ops).unwrap()[0]["state"], "finished");
        assert!(show(&ops, &fake, &json!({"colab_id":started["colab_id"],"output":"../x"})).is_err());
        // Released afterwards: the ledger's last word stands.
        fake.live.borrow_mut().clear();
        let shown = show(&ops, &fake, &args).unwrap();
        assert_eq!(
            (&shown["state"], &shown["runtime_present"]),
            (&json!("finished"), &json!(false))
        );
        assert!(show(&ops, &fake, &json!({"colab_id":"c-nope"})).is_err());
    }

    #[test]
    fn a_runtime_colab_took_back_is_reported_interrupted() {
        let (ops, fake) = (ops(&[]), Fake::new());
        let started = detached(&ops, &fake);
        fake.live.borrow_mut().clear();
        fake.cells.borrow_mut().clear();
        for _ in 0..2 {
            let shown = show(&ops, &fake, &json!({"colab_id":started["colab_id"]})).unwrap();
            assert_eq!(shown["state"], "interrupted");
            assert_eq!(shown["runtime_present"], false);
        }
        // Nothing was executed against a runtime that is not there.
        assert!(fake.cells.borrow().is_empty());
        assert_eq!(outcomes(&ops), ["requested", "started", "interrupted"]);
        // The launcher's own word, when the machine is there but the work is not.
        let started = detached(&ops, &fake);
        fake.status.borrow_mut()["state"] = json!("interrupted");
        let shown = show(&ops, &fake, &json!({"colab_id":started["colab_id"]})).unwrap();
        assert_eq!(shown["state"], "interrupted");
        assert!(shown["release"].is_string());
    }

    #[test]
    fn stop_releases_a_detached_runtime_and_closes_its_record() {
        let (ops, fake) = (ops(&[]), Fake::new());
        let started = detached(&ops, &fake);
        let args = json!({"runtime":started["runtime"],"confirm":true});
        let stopped = call_with(&ops, &fake, "stop_colab", &args, None, inputs::PERSON_TIME).unwrap();
        assert_eq!(stopped["deleted"], true);
        assert!(fake.live.borrow().is_empty());
        assert_eq!(runs(&ops).unwrap()[0]["state"], "stopped");
        // Stopping what is already gone and closed is still refused.
        assert!(call_with(&ops, &fake, "stop_colab", &args, None, inputs::PERSON_TIME).is_err());
        // A run whose runtime vanished is closed, not refused.
        let started = detached(&ops, &fake);
        fake.live.borrow_mut().clear();
        let args = json!({"runtime":started["runtime"],"confirm":true});
        let stopped = call_with(&ops, &fake, "stop_colab", &args, None, inputs::PERSON_TIME).unwrap();
        assert_eq!(
            (&stopped["deleted"], &stopped["state"]),
            (&json!(false), &json!("interrupted"))
        );
    }

    /// A detached run with a runtime of its own whose stop time has passed.
    pub(crate) fn overdue_run(ops: &Ops, fake: &Fake, colab_id: &str, more: Value) -> String {
        let name = format!("runtimes/modelpnt-{:0>32}", colab_id.trim_start_matches("c-"));
        fake.live.borrow_mut().push(json!({"name":name}));
        let mut detail = json!({"colab_id":colab_id,"runtime":name,"session":format!("{name}/sessions/s1"),
            "stop_at_unix":now() - 10.0,"stop_at":rfc3339(now() - 10.0),"request_id":colab_id,"claim":colab_id});
        detail
            .as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        ops.ledger
            .record("mcp:test", None, "run_colab", "started", detail)
            .unwrap();
        name
    }

    #[test]
    fn a_run_past_its_stop_time_has_its_runtime_released_by_the_next_operation() {
        let (ops, fake) = (ops(&[]), Fake::new());
        let name = overdue_run(&ops, &fake, "c-0123456789ab", json!({}));
        // The ledger alone can only say so: a list makes no provider call.
        assert_eq!(runs(&ops).unwrap()[0]["overdue"], true);
        assert_eq!(fake.live.borrow().len(), 1);
        // Any operation that reaches Colab releases it, and says it did.
        let status = call_with(&ops, &fake, "status_colab", &json!({}), None, inputs::PERSON_TIME).unwrap();
        assert!(fake.live.borrow().is_empty());
        assert_eq!(status["released_overdue"][0]["runtime"], name);
        assert_eq!(status["overdue"], json!([]));
        assert_eq!(status["active_count"], 0);
        let listed = &runs(&ops).unwrap()[0];
        assert_eq!(
            (&listed["state"], &listed["overdue"]),
            (&json!("deadline"), &json!(false))
        );
        // Once, and only its own: nothing is released again, nor anyone else's.
        fake.live.borrow_mut().push(json!({"name":"runtimes/user-notebook"}));
        let again = call_with(&ops, &fake, "status_colab", &json!({}), None, inputs::PERSON_TIME).unwrap();
        assert!(again.get("released_overdue").is_none());
        assert_eq!(fake.live.borrow().len(), 1);
        // A run still inside its time is left alone, by show as well.
        let started = detached(&ops, &fake);
        let args = json!({"colab_id":started["colab_id"]});
        let shown = call_with(&ops, &fake, "show_colab", &args, None, inputs::PERSON_TIME).unwrap();
        assert_eq!(shown["runtime_present"], true);
        assert!(shown.get("released_overdue").is_none());
        // A name that is not modelpnt's is never deleted, whatever the ledger says.
        let (ops, fake) = (super::tests::ops(&[]), Fake::new());
        fake.live.borrow_mut().push(json!({"name":"runtimes/user-notebook"}));
        let detail = json!({"colab_id":"c-ffffffffffff","runtime":"runtimes/user-notebook",
            "stop_at_unix":now() - 10.0,"request_id":"r","claim":"c"});
        ops.ledger
            .record("mcp:test", None, "run_colab", "started", detail)
            .unwrap();
        let status = call_with(&ops, &fake, "status_colab", &json!({}), None, inputs::PERSON_TIME).unwrap();
        assert_eq!(fake.live.borrow().len(), 1);
        assert_eq!(status["release_failed"][0]["runtime"], "runtimes/user-notebook");
    }

    #[test]
    fn a_run_whose_runtime_is_gone_ended_as_its_launcher_last_told_the_bucket() {
        let (gcs, store) = crate::standin::bucket();
        let ops = ops(&[
            ("GOOGLE_ACCESS_TOKEN", "google-stand-in"),
            ("MODELPNT_GOOGLE_STORAGE_API", &gcs),
        ]);
        let fake = Fake::new();
        let place = json!({"bucket":"art-bucket","prefix":"art/stump-01","output_folder":"out"});
        // Finished, uploaded, and its launcher gave the runtime back.
        store.lock().unwrap().stage(
            "art/stump-01/out/status.json",
            json!({"state":"finished"}).to_string().as_bytes(),
            &[],
        );
        overdue_run(&ops, &fake, "c-0123456789ab", place.clone());
        fake.live.borrow_mut().clear();
        let shown = show(&ops, &fake, &json!({"colab_id":"c-0123456789ab"})).unwrap();
        assert_eq!(
            (&shown["state"], &shown["runtime_present"]),
            (&json!("finished"), &json!(false))
        );
        assert_eq!(runs(&ops).unwrap()[0]["state"], "finished");
        // Nothing in the bucket says how it ended: it was cut short.
        let mut other = place.clone();
        other["prefix"] = json!("art/other");
        overdue_run(&ops, &fake, "c-0000000000cd", other);
        fake.live.borrow_mut().clear();
        let shown = show(&ops, &fake, &json!({"colab_id":"c-0000000000cd"})).unwrap();
        assert_eq!(shown["state"], "interrupted");
        // A bucket that cannot be read leaves the question open, unrecorded.
        let (blind, fake) = (super::tests::ops(&[]), Fake::new());
        overdue_run(&blind, &fake, "c-0000000000ef", place);
        fake.live.borrow_mut().clear();
        let shown = show(&blind, &fake, &json!({"colab_id":"c-0000000000ef"})).unwrap();
        assert_eq!(shown["state"], "unknown");
        assert_eq!(outcomes(&blind), ["started"]);
    }

    #[test]
    fn a_detached_run_is_told_when_to_give_its_runtime_back_and_where_to_build() {
        let plain = job(&json!({"code":"print('work')","detach":true,"max_run_s":900})).unwrap();
        let file = job_file(&plain, "c-0123456789ab", 1_800_000_000.0);
        assert_eq!(file["release_at_unix"], 1_800_000_000.0);
        assert_eq!(file["linger_s"], LINGER_S);
        assert!(file.get("work_dir").is_none() && file.get("cache_prefix").is_none());
        assert!(plain.plan()["release"].as_str().unwrap().contains("UNVERIFIED"));
        // A recipe builds in a folder that is the same on every runtime.
        let base = json!({"recipe":TRELLIS,"detach":true,"max_run_s":7200,"bucket":"art-bucket",
            "prefix":"art/stump-01","cache_prefix":"env-cache"});
        let recipe = job(&base).unwrap();
        let file = job_file(&recipe, "c-0123456789ab", 0.0);
        assert_eq!(file["work_dir"], "/content/modelpnt/work/trellis2-512");
        assert_eq!(file["cache_prefix"], "env-cache");
        let names: Vec<String> = recipe.files("c-0123456789ab", 0.0).into_iter().map(|f| f.0).collect();
        assert_eq!(names[..3], ["launcher.py", "job.json", "modelpnt_env_cache.py"]);
        assert_eq!(recipe.plan()["env_cache"]["cache_prefix"], "env-cache");
        // Without a cache the module is not copied at all.
        let mut bare = base.clone();
        bare.as_object_mut().unwrap().remove("cache_prefix");
        let files = job(&bare).unwrap().files("c-1", 0.0);
        assert!(files.iter().all(|f| f.0 != "modelpnt_env_cache.py"));
        let refused = |change: Value| {
            let mut args = base.clone();
            args.as_object_mut()
                .unwrap()
                .extend(change.as_object().unwrap().clone());
            job(&args).err().map(|e| e.to_string()).unwrap_or_default()
        };
        assert!(refused(json!({"cache_prefix":"../x"})).contains("cache_prefix"));
        let code = |more: Value| {
            let mut args = json!({"code":"x","detach":true,"max_run_s":600});
            args.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
            job(&args)
        };
        let error = |more: Value| code(more).err().unwrap().to_string();
        assert!(error(json!({"cache_prefix":"c"})).contains("batch recipe"));
        // A run in a session leaves the runtime's release to the session.
        let queued = job_file(&code(json!({"session_id":"s-0123456789ab"})).unwrap(), "c-1", 5.0);
        assert_eq!(queued["session_id"], "s-0123456789ab");
        assert!(queued.get("release_at_unix").is_none() && queued.get("linger_s").is_none());
        assert!(error(json!({"session_id":"runtimes/x"})).contains("twelve hex"));
        assert!(error(json!({"session_id":"s-0123456789ab","accelerator":"L4"})).contains("A100"));
        assert!(error(json!({"renew":true})).contains("session_id"));
        assert!(error(json!({"session_id":"s-0123456789ab","detach":false,"max_run_s":null})).contains("queued"));
    }

    #[test]
    fn a_launcher_that_does_not_start_costs_no_runtime() {
        let (ops, fake) = (ops(&[]), Fake::new());
        fake.printed.borrow_mut().clear();
        let args = json!({"code":"print('work')","detach":true,"max_run_s":600,"confirm":true});
        assert!(run(&ops, &fake, args).is_err());
        assert!(fake.live.borrow().is_empty());
        assert!(runs(&ops).unwrap().is_empty());
        let events = ops.ledger.events(None, 10).unwrap();
        assert_eq!(events[0]["outcome"], "failed");
    }

    #[test]
    fn a_held_run_still_executes_and_releases_before_returning() {
        let (ops, fake) = (ops(&[]), Fake::new());
        *fake.printed.borrow_mut() = "42\n".to_string();
        let done = run(
            &ops,
            &fake,
            json!({"code":"print(42)","accelerator":"A100","confirm":true}),
        )
        .unwrap();
        assert_eq!(done["deleted"], true);
        assert_eq!(done["result"]["stdout"], "42\n");
        assert!(fake.live.borrow().is_empty());
        assert!(runs(&ops).unwrap().is_empty());
    }

    #[test]
    fn detached_runs_need_a_bounded_stop_time_and_held_runs_take_none() {
        let refused = |args: Value| job(&args).err().map(|e| e.to_string()).unwrap_or_default();
        assert!(refused(json!({"code":"x","detach":true})).contains("max_run_s"));
        assert!(refused(json!({"code":"x","detach":true,"max_run_s":59})).contains("60 to 21600"));
        assert!(refused(json!({"code":"x","detach":true,"max_run_s":MAX_RUN_S + 1})).contains("60 to 21600"));
        assert!(refused(json!({"code":"x","max_run_s":600})).contains("detach"));
        assert!(refused(json!({"code":"x","bucket":"b-1","prefix":"p"})).contains("detach"));
        let long = json!({"code":"x","detach":true,"max_run_s":600});
        let with = |extra: Value| {
            let mut args = long.clone();
            args.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            refused(args)
        };
        assert!(with(json!({"bucket":"art-bucket"})).contains("together"));
        assert!(with(json!({"bucket":"gs://art","prefix":"p"})).contains("bucket"));
        assert!(with(json!({"bucket":"art-bucket","prefix":"../p"})).contains("prefix"));
        assert_eq!(with(json!({"bucket":"art-bucket","prefix":"art/stump-01"})), "");
        assert!(refused(json!({})).contains("required"));
    }

    #[test]
    fn a_batch_recipe_runs_detached_on_its_own_accelerators_carrying_its_restriction() {
        let base = json!({"recipe":TRELLIS,"detach":true,"max_run_s":7200,
            "bucket":"art-bucket","prefix":"art/stump-01"});
        let with = |extra: Value| {
            let mut args = base.clone();
            args.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            job(&args)
        };
        let work = with(json!({})).unwrap();
        assert_eq!(work.accelerators, ["A100", "L4"]);
        assert_eq!(work.output_folder(), "out");
        assert_eq!(work.scripts[0].0, "run.py");
        assert_eq!(work.scripts[1].0, "stages.py");
        let plan = work.plan();
        assert_eq!(plan["output_folder"], "out");
        assert_eq!(plan["recipe"]["output_use"], "owner-accepted");
        assert!(
            plan["recipe"]["restriction"]
                .as_str()
                .unwrap()
                .contains("non-commercial")
        );
        assert_eq!(plan["runtimeSpec"]["shape"], "SHAPE_HIGHMEM");
        assert!(!plan.to_string().contains("def orchestrate"));
        let file = job_file(&work, "c-0123456789ab", 0.0);
        assert_eq!(file["out_name"], "out");
        assert_eq!(file["output_use"], "owner-accepted");
        assert_eq!(file["recipe"]["restriction"], plan["recipe"]["restriction"]);
        assert_eq!(file["inputs"][0], "source.png");
        assert_eq!(
            file["recipe"]["licence"],
            work.recipe.as_ref().unwrap().licence.as_str()
        );
        // The recipe decides what it can run on, and how.
        assert_eq!(with(json!({"accelerator":"L4"})).unwrap().accelerators, ["L4"]);
        let refused = |extra: Value| with(extra).err().unwrap().to_string();
        assert!(refused(json!({"accelerator":"T4"})).contains("A100, L4"));
        assert!(refused(json!({"code":"x"})).contains("not both"));
        assert!(refused(json!({"detach":false,"max_run_s":null,"bucket":null,"prefix":null})).contains("detached"));
        assert!(refused(json!({"bucket":null,"prefix":null})).contains("bucket"));
        // An endpoint recipe is not something to run this way.
        let endpoint = concat!(env!("CARGO_MANIFEST_DIR"), "/recipes/qwen4-35b-a3b/recipe.ini");
        let error = refused(json!({"recipe":endpoint}));
        assert!(format!("{error:#}").contains("recipe.ini"), "{error}");
    }

    /// A recipe run's arguments for the stand-in world of `inputs::tests`.
    fn recipe_args(world: &inputs::tests::World) -> Value {
        json!({"recipe":world.path,"detach":true,"max_run_s":7200,"bucket":"art-bucket",
            "prefix":"art/stump-01","confirm":true})
    }

    #[test]
    fn a_recipe_run_without_a_hugging_face_key_is_refused_before_anything_is_spent() {
        let world = inputs::tests::world_with("colab-nokey", None, false, &[("COLAB_STORAGE_TOKEN", TOKEN)]);
        let fake = Fake::new();
        let error = run(&world.ops, &fake, recipe_args(&world)).unwrap_err();
        assert!(error.is::<crate::settings::KeyProblem>());
        let text = error.to_string();
        assert!(text.contains("modelpnt secret set HF_TOKEN"), "{text}");
        assert!(
            text.contains("modelpnt config set huggingface --key-store HF_TOKEN"),
            "{text}"
        );
        assert!(!text.contains('\n'));
        // No runtime, no kernel call, no claim, no download, no upload.
        assert!(fake.live.borrow().is_empty() && fake.cells.borrow().is_empty());
        assert!(world.events().is_empty());
        assert!(world.hf_seen.lock().unwrap().is_empty() && world.cdn_seen.lock().unwrap().is_empty());
        assert_eq!(world.store.lock().unwrap().count("POST"), 0);
        // Files the bucket already holds verified need no key at all.
        for file in &world.recipe.fetch {
            inputs::tests::mark_verified(&world.store, "art/stump-01", file, b"staged earlier");
        }
        let started = run(&world.ops, &fake, recipe_args(&world)).unwrap();
        assert_eq!(started["state"], "running");
        assert!(started["inputs"].is_null(), "nothing was staged by this call");
        assert!(world.hf_seen.lock().unwrap().is_empty());
    }

    #[test]
    fn a_recipe_run_stages_its_declared_files_itself_before_it_allocates() {
        let world = inputs::tests::world_with("colab-stage", None, true, &[("COLAB_STORAGE_TOKEN", TOKEN)]);
        let fake = Fake::new();
        let args = recipe_args(&world);
        // Out of time: it says so, and no runtime exists.
        let work = job(&args).unwrap();
        let waiting = call_with(&world.ops, &fake, "run_colab", &args, Some(work), Duration::ZERO).unwrap();
        assert_eq!(waiting["staged"], false);
        assert_eq!(waiting["state"], "staging");
        assert_eq!(waiting["inputs"]["done"], false);
        assert!(waiting["next"].as_str().unwrap().contains("no runtime was allocated"));
        assert!(fake.live.borrow().is_empty() && fake.cells.borrow().is_empty());
        assert!(runs(&world.ops).unwrap().is_empty());
        // Given time, the same call finishes the staging and starts the run.
        let started = run(&world.ops, &fake, args).unwrap();
        assert_eq!(started["state"], "running");
        assert_eq!(started["inputs"]["done"], true);
        assert_eq!(fake.live.borrow().len(), 1);
        {
            let store = world.store.lock().unwrap();
            assert!(store.objects["art/stump-01/inputs/w/model.bin"].0 == world.model);
            assert!(store.objects["art/stump-01/inputs/w/config.json"].0 == world.config);
        }
        // Staged first, then started: both are on the ledger, in that order.
        let mut kinds: Vec<String> = world
            .events()
            .iter()
            .map(|e| format!("{} {}", e["kind"].as_str().unwrap(), e["outcome"].as_str().unwrap()))
            .collect();
        kinds.reverse();
        assert_eq!(kinds[..2], ["add_input ok", "add_input ok"]);
        assert_eq!(kinds.last().unwrap(), "run_colab started");
        // The Hugging Face key went to Hugging Face: not into a result, a
        // ledger row, a kernel cell, the job file, the bucket or the
        // download host.
        let key = inputs::tests::TOKEN;
        for text in [
            waiting.to_string(),
            started.to_string(),
            format!("{:?}", world.events()),
        ] {
            assert!(!text.contains(key), "{text}");
        }
        assert!(fake.cells.borrow().iter().all(|cell| !cell.contains(key)));
        assert!(
            world
                .store
                .lock()
                .unwrap()
                .header_values
                .iter()
                .all(|v| !v.contains(key))
        );
        for request in world.cdn_seen.lock().unwrap().iter() {
            assert!(request.header("authorization").is_none());
        }
    }

    #[test]
    fn a_recipe_plan_shows_what_would_be_staged_or_says_it_cannot_know() {
        let world = inputs::tests::world_with("colab-plan", None, true, &[]);
        let work = job(&recipe_args(&world)).unwrap();
        let plan = work.staging_plan(&world.ops).unwrap();
        assert_eq!(plan["to_stage"], 2);
        assert_eq!(plan["key_configured"], true);
        assert_eq!(plan["files"][1]["state"], "missing");
        assert_eq!(world.store.lock().unwrap().count("POST"), 0);
        // With no way to read the bucket the plan still lists the files.
        let offline = ops(&[]);
        let plan = work.staging_plan(&offline).unwrap();
        assert!(plan["state"].as_str().unwrap().starts_with("unknown"));
        assert_eq!(plan["files"][1]["input"], "w/model.bin");
        // Code, or a recipe that declares nothing, has nothing to stage.
        assert!(
            job(&json!({"code":"print(1)"}))
                .unwrap()
                .staging_plan(&offline)
                .is_none()
        );
        let hunyuan = concat!(env!("CARGO_MANIFEST_DIR"), "/recipes/hunyuan3d-21/recipe.ini");
        let plain = job(&json!({"recipe":hunyuan,"detach":true,"max_run_s":600,"bucket":"art-bucket","prefix":"p"}));
        assert!(plain.unwrap().staging_plan(&offline).is_none());
    }

    #[test]
    fn a_recipe_run_starts_on_the_first_eligible_accelerator_and_records_its_output_use() {
        // The three DINOv3 files are in the bucket, verified, as an
        // earlier staging left them.
        let (gcs, store) = crate::standin::bucket();
        for file in &recipe::load_batch(TRELLIS).unwrap().0.fetch {
            inputs::tests::mark_verified(&store, "art/stump-01", file, b"staged earlier");
        }
        let ops = ops(&[
            ("COLAB_STORAGE_TOKEN", TOKEN),
            ("GOOGLE_ACCESS_TOKEN", "google-stand-in"),
            ("MODELPNT_GOOGLE_STORAGE_API", &gcs),
        ]);
        let fake = Fake::new();
        let args = json!({"recipe":TRELLIS,"detach":true,"max_run_s":7200,"bucket":"art-bucket",
            "prefix":"art/stump-01","confirm":true});
        let started = run(&ops, &fake, args).unwrap();
        assert_eq!(started["output_folder"], "out");
        assert_eq!(fake.live.borrow()[0]["runtimeSpec"]["accelerator"], "A100");
        let listed = &runs(&ops).unwrap()[0];
        assert_eq!(listed["recipe"], "trellis2-512");
        assert_eq!(listed["output_use"], "owner-accepted");
        assert_eq!(listed["output_folder"], "out");
        assert_eq!(listed["prefix"], "art/stump-01");
    }

    #[test]
    fn unique_and_scoped() {
        let id = request_id();
        assert_ne!(id, request_id());
        assert_eq!(&id[14..15], "4");
        assert!(owned(&format!("runtimes/modelpnt-{}", id.replace('-', ""))));
        assert!(!owned("runtimes/user-session"));
        assert!(!owned("runtimes/modelpnt-../other"));
    }
    #[test]
    fn upload_stays_below_cell_limit() {
        let parts = cells(&"🐻".repeat(50000));
        assert!(parts.len() > 1 && parts.iter().all(|c| c.len() < 95000));
        assert_eq!(parts.iter().filter(|s| s.contains("exec(")).count(), 1);
        assert!(parts.last().unwrap().contains("sha256"));
    }
}

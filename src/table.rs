//! The operation table: every operation modelpnt offers an agent, defined
//! once. (IFACE-001, family convention 1)
//!
//! The MCP manifest, the argument checks, the powers a call needs and
//! `modelpnt tools` all come from here, so they cannot drift apart. Every
//! operation is always listed; a call without its power is refused by
//! naming the power (IFACE-009), and arguments are checked against the
//! schema before anything runs, never clamped (IFACE-008).

use serde_json::{Map, Value, json};

use crate::install;

/// What a call may do beyond reading non-content state, named by
/// consequence. The person grants each one when starting `modelpnt mcp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Power {
    /// Start, stop, restart and switch: interrupts work.
    Lifecycle,
    /// Deploy, fanout and terminate: spends money or destroys a Pod.
    Deploy,
    /// Benchmarks and experiments: occupies the endpoint.
    Bench,
    /// Engine logs: they can echo prompts sent to the endpoint.
    Content,
}

impl Power {
    pub const ALL: [Power; 4] = [Power::Lifecycle, Power::Deploy, Power::Bench, Power::Content];
    pub const WORDS: &[&str] = &["lifecycle", "deploy", "bench", "content"];

    pub fn named(word: &str) -> Option<Power> {
        Power::ALL.into_iter().find(|p| p.word() == word)
    }

    pub fn word(self) -> &'static str {
        match self {
            Power::Lifecycle => "lifecycle",
            Power::Deploy => "deploy",
            Power::Bench => "bench",
            Power::Content => "content",
        }
    }

    pub fn flag(self) -> String {
        format!("--allow-{}", self.word())
    }

    /// On for every agent unless the person denies it: all but content,
    /// where privacy is the point. Spending is on too; each spend still
    /// takes `confirm: true`. (IFACE-026, A20)
    pub fn on_by_default(self) -> bool {
        self != Power::Content
    }

    /// The powers that spend or keep paid resources, denied together by
    /// `--deny-spend` or `deny = spend`.
    pub const SPEND: [Power; 3] = [Power::Lifecycle, Power::Deploy, Power::Bench];

    /// The words a denial takes: each default-on power, and `spend` for
    /// all of them.
    pub const DENY_WORDS: &[&str] = &["lifecycle", "deploy", "bench", "spend"];

    /// The powers a denial's words name, `spend` opened up.
    pub fn denied_by(words: &[&str]) -> Vec<Power> {
        Power::SPEND
            .into_iter()
            .filter(|p| words.iter().any(|w| *w == p.word() || *w == "spend"))
            .collect()
    }
}

/// A parameter's type, with its limits where it has them.
#[derive(Clone, Copy, Debug)]
pub enum Kind {
    Text,
    Int {
        min: i64,
        max: i64,
    },
    Bool,
    Choice(&'static [&'static str]),
    TextList,
    /// Names to text values (engine settings to change).
    TextMap,
}

#[derive(Clone, Copy, Debug)]
pub struct Param {
    pub name: &'static str,
    pub kind: Kind,
    pub required: bool,
    /// The value used when the call leaves it out, the same on both faces.
    pub default: Option<Default>,
    pub help: &'static str,
}

/// A parameter's default, stated in the schema so a reader can recover it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Default {
    Int(i64),
    Text(&'static str),
    Bool(bool),
    List(&'static [&'static str]),
}

impl Default {
    pub fn json(self) -> Value {
        match self {
            Default::Int(n) => json!(n),
            Default::Text(t) => json!(t),
            Default::Bool(b) => json!(b),
            Default::List(l) => json!(l),
        }
    }
}

/// MCP behaviour hints, kept accurate by tests. (family convention 7.4)
#[derive(Clone, Copy, Debug)]
pub struct Hints {
    pub read_only: bool,
    pub destructive: bool,
    pub idempotent: bool,
    pub open_world: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Op {
    pub name: &'static str,
    pub summary: &'static str,
    pub params: &'static [Param],
    /// Every power listed is needed.
    pub powers: &'static [Power],
    pub hints: Hints,
}

const fn p(name: &'static str, kind: Kind, help: &'static str) -> Param {
    Param {
        name,
        kind,
        required: false,
        default: None,
        help,
    }
}

const fn must(name: &'static str, kind: Kind, help: &'static str) -> Param {
    Param {
        name,
        kind,
        required: true,
        default: None,
        help,
    }
}

const fn or(name: &'static str, kind: Kind, default: Default, help: &'static str) -> Param {
    Param {
        name,
        kind,
        required: false,
        default: Some(default),
        help,
    }
}

const NAME: Param = or("name", Kind::Text, Default::Text("qwen4"), "Deployment name.");
/// Spending money, or what cannot be undone, needs `confirm: true`, as the
/// CLI needs `--yes`. (IFACE-010)
const CONFIRM: Param = must(
    "confirm",
    Kind::Bool,
    "Must be true: this spends money or cannot be undone.",
);
/// Paging, the same on every list. (family convention 7.9)
const LIMIT: Param = or("limit", Kind::Int { min: 1, max: 500 }, Default::Int(50), "Page size.");
const CURSOR: Param = p("cursor", Kind::Text, "The last page's next_cursor.");
/// Where to deploy: Runpod, or Google Cloud. (PROV-002)
const PROVIDER: Param = or(
    "provider",
    Kind::Choice(crate::provider::NAMES),
    Default::Text("runpod"),
    "The provider: runpod, or google for Google Cloud.",
);
const DATA_CENTERS: Param = must("data_centers", Kind::TextList, "Data center IDs, such as EU-RO-1.");
const RECIPE: Param = or("recipe", Kind::Text, Default::Text("qwen4-35b-a3b"), "Recipe name.");
const EXPERIMENT_TEXT: Param = must("text", Kind::Text, "The experiment file's text.");
const RUN_ID: Param = must("run_id", Kind::Int { min: 1, max: i64::MAX }, "An experiment run.");
const TEXT: Kind = Kind::Text;
pub const BUILD_MACHINES: &[&str] = &["e2-standard-2", "e2-highcpu-8", "e2-highcpu-32"];
const BUILD_REGION: Param = must("region", TEXT, "Google Cloud Build region.");
const BUILD_ID: Param = must("build_id", TEXT, "Cloud Build ID.");
const BUILD_NAME: Param = must("name", TEXT, "Logical name used to prevent duplicate submissions.");
const BUILD_BUCKET: Param = must(
    "source_bucket",
    TEXT,
    "Private GCS bucket containing the source archive.",
);
const BUILD_OBJECT: Param = must("source_object", TEXT, "Source archive object name in the bucket.");
const BUILD_GENERATION: Param = must(
    "source_generation",
    TEXT,
    "Exact GCS object generation as decimal text.",
);
const BUILD_IMAGE: Param = must("image", TEXT, "Trusted builder image pinned by SHA-256 digest.");
const BUILD_IDENTITY: Param = must(
    "identity",
    TEXT,
    "Dedicated build service account email in the configured project.",
);
const BUILD_SHA256: Param = must(
    "source_sha256",
    TEXT,
    "SHA-256 of the source archive as 64 hexadecimal digits.",
);
const BUILD_ARTIFACTS: Param = p(
    "artifacts",
    TEXT,
    "Output filenames as a JSON string array encoded as text. Uploaded to the source bucket under results/$BUILD_ID/.",
);
const BUILD_ENTRYPOINT: Param = p("entrypoint", TEXT, "Builder executable basename.");
const BUILD_ARGS: Param = must(
    "args",
    TEXT,
    "Builder arguments as a JSON array of strings encoded as text. Never include secrets.",
);
const BUILD_TIMEOUT: Param = or(
    "timeout_s",
    Kind::Int { min: 60, max: 1200 },
    Default::Int(1200),
    "Build timeout in seconds.",
);
const BUILD_MACHINE: Param = or(
    "machine",
    Kind::Choice(BUILD_MACHINES),
    Default::Text("e2-standard-2"),
    "E2 CPU machine type.",
);
const JOB_NAME: Param = must("name", TEXT, "Cloud Run job name beginning with mp-.");
const JOB_REGION: Param = must("region", TEXT, "Google Cloud region, us-central1 or us-east4.");
const JOB_IMAGE: Param = must("image", TEXT, "Container image pinned by SHA-256 digest.");
const JOB_IDENTITY: Param = must("identity", TEXT, "Job service account email.");
const JOB_INPUTS: Param = must("inputs", TEXT, "Read-only GCS bucket with the approved worker.");
const JOB_OUTPUTS: Param = must("outputs", TEXT, "Separate GCS bucket for results.");
const JOB_WORKER: Param = must("worker_sha256", TEXT, "SHA-256 of the authorized worker.");
const JOB_PAYLOAD: Param = must("payload_sha256", TEXT, "SHA-256 of the expected payload.");
const COLAB_PROJECT: Param = p(
    "project",
    TEXT,
    "Google Cloud project used only for Colab API quota. Leave it out to use the configured default.",
);
const INPUT_RECIPE: Param = must(
    "recipe",
    TEXT,
    "A batch recipe by name, as list_recipes names it, or the path to its recipe.ini.",
);
const INPUT_BUCKET: Param = p(
    "bucket",
    TEXT,
    "Cloud Storage bucket the run reads its inputs from, without gs://. Leave it out to use the configured default.",
);
const INPUT_PREFIX: Param = p(
    "prefix",
    TEXT,
    "Path inside the bucket that is the run's folder. Left out, it is the configured prefix root and the \
     recipe's name.",
);
pub const COLAB_ACCELERATORS: &[&str] = &["A100", "L4", "T4", "H100", "G4"];
pub const SESSION_ACCELERATORS: &[&str] = &["A100", "H100", "G4"];
const SESSION_ID: Param = must("session_id", TEXT, "The session_id start_session returned.");
/// What a Colab session is: the same for its plan and for its start.
const SESSION_PARAMS: [Param; 7] = [
    p(
        "max_life_s",
        Kind::Int {
            min: crate::colab_sessions::MIN_LIFE_S,
            max: crate::colab_sessions::MAX_LIFE_S,
        },
        "Hard limit on how long the runtime exists, in seconds from the call, whatever is queued or running. \
         Needed unless a default is configured.",
    ),
    p(
        "idle_s",
        Kind::Int {
            min: crate::colab_sessions::MIN_IDLE_S,
            max: crate::colab_sessions::MAX_IDLE_S,
        },
        "Give the runtime back once nothing has been queued or running this long: the configured default, or \
         600. Reading status does not restart it.",
    ),
    p(
        "slots",
        Kind::Int {
            min: 1,
            max: crate::colab_sessions::MAX_SLOTS,
        },
        "How many runs may share the card at once: the configured default, or 1. A run starts beside others \
         only when the GPU memory it declares fits; one marked exclusive, or declaring nothing, runs alone.",
    ),
    or(
        "first_job_grace_s",
        Kind::Int {
            min: 0,
            max: crate::colab_sessions::MAX_GRACE_S,
        },
        Default::Int(crate::colab_sessions::GRACE_S),
        "Until a first run is queued, the idle window starts this long after the session did, so inputs \
         still being staged do not find it gone.",
    ),
    or(
        "highmem",
        Kind::Bool,
        Default::Bool(false),
        "Request extra host memory, for recipes that need it.",
    ),
    p(
        "purpose",
        TEXT,
        "What the session is for, in a few plain words: recorded with it. Never a secret.",
    ),
    p(
        "accelerator",
        Kind::Choice(SESSION_ACCELERATORS),
        "Exact GPU for the session. Defaults to A100. H100 and G4 require standard host RAM.",
    ),
];
const PIPELINE_ID: Param = must("pipeline_id", TEXT, "The pipeline_id run_pipeline returned.");
pub const PIPELINE_TARGETS: &[&str] = crate::pipelines::TARGETS;
/// What a pipeline run is: the same for its plan and for the run.
const PIPELINE_PARAMS: [Param; 10] = [
    p(
        "pipeline",
        TEXT,
        "A defined chain by name, as list_pipelines names it (character, motion), or the path to its file.",
    ),
    p(
        "steps",
        Kind::TextList,
        "Instead of pipeline: your own chain, as batch recipe names in order.",
    ),
    p(
        "asset",
        TEXT,
        "A short name for what is being made, such as stump-01. With no prefix given, the chain's folder is \
         the configured prefix root and this name.",
    ),
    p(
        "bucket",
        TEXT,
        "Cloud Storage bucket for every step's files, without gs://. Leave it out to use the configured default.",
    ),
    p(
        "prefix",
        TEXT,
        "The chain's folder in the bucket; each step's files go under PREFIX/N-RECIPE/. Left out, it is the \
         configured prefix root and asset.",
    ),
    or(
        "target",
        Kind::Choice(PIPELINE_TARGETS),
        Default::Text("colab"),
        "Where it runs: colab, on the session that is up, or runpod, one Pod a step.",
    ),
    or(
        "max_run_s",
        Kind::Int {
            min: crate::pipelines::MIN_STEP_S,
            max: crate::pipelines::MAX_STEP_S,
        },
        Default::Int(crate::pipelines::STEP_S),
        "Hard stop for each step, in seconds from its own start.",
    ),
    or(
        "many",
        Kind::Bool,
        Default::Bool(false),
        "Run the chain in the recipes' many-items form: you send one archive of named files (items.tar of \
         NAME.png for an image step) instead of one file, every step works through all of them in one run, and \
         the final product is an archive. Every step's recipe must have that form. Give each step enough \
         max_run_s for all the items.",
    ),
    or(
        "secure",
        Kind::Bool,
        Default::Bool(false),
        "On RunPod, take each step's Pod from Secure Cloud only, as run_batch does with secure: for when \
         Community Cloud has no Pod to give. The price is higher. Ignored on Colab.",
    ),
    p(
        "gpu",
        TEXT,
        "On RunPod, the GPU type every step's Pod uses, by id or name, as run_batch does with gpu: instead of \
         the cheapest with each step's memory. A step whose recipe cannot use it (too little memory, or a GPU \
         the recipe rules out) is refused before any Pod is created. Ignored on Colab.",
    ),
];
const BATCH_ID: Param = must("batch_id", TEXT, "The batch_id run_batch returned.");
/// What a RunPod batch run is: the same for its plan and for the run.
const BATCH_PARAMS: [Param; 9] = [
    INPUT_RECIPE,
    p(
        "bucket",
        TEXT,
        "Cloud Storage bucket the run reads inputs from and uploads outputs to, without gs://. Leave it out to \
         use the configured default.",
    ),
    INPUT_PREFIX,
    must(
        "max_run_s",
        Kind::Int {
            min: crate::batches::MIN_RUN_S,
            max: crate::batches::MAX_RUN_S,
        },
        "Hard limit in seconds from this call: the Pod is terminated by then whatever it is doing. The most \
         the run can cost is the GPU's hourly price for this long.",
    ),
    p(
        "gpu",
        TEXT,
        "A RunPod GPU type by id or name, instead of the cheapest with the recipe's memory.",
    ),
    or(
        "secure",
        Kind::Bool,
        Default::Bool(false),
        "Use Secure Cloud only. Otherwise Community Cloud is preferred and Secure is the fallback.",
    ),
    p(
        "countries",
        TEXT,
        "ISO country codes, comma separated (US,CA): the Pod is placed only in Secure Cloud data centers in \
         them, since a Community Cloud host's country cannot be chosen. A recipe whose licence excludes \
         territories is kept out of those without this.",
    ),
    p(
        "local_dir",
        TEXT,
        "CLI only. Send declared inputs from this directory over SSH without storage credentials. Poll batch show to collect results here before the deadline.",
    ),
    p(
        "expect_hourly",
        TEXT,
        "Require this exact GPU price in USD per hour before starting.",
    ),
];
const RUN_BATCH_PARAMS: [Param; 10] = [
    BATCH_PARAMS[0],
    BATCH_PARAMS[1],
    BATCH_PARAMS[2],
    BATCH_PARAMS[3],
    BATCH_PARAMS[4],
    BATCH_PARAMS[5],
    BATCH_PARAMS[6],
    BATCH_PARAMS[7],
    BATCH_PARAMS[8],
    CONFIRM,
];
const PODSESSION_ID: Param = must("session_id", TEXT, "The session_id start_podsession returned.");
const PODJOB_ID: Param = must("job_id", TEXT, "The job_id run_podjob returned.");
/// What a RunPod session is: the same for its plan and for its start.
const PODSESSION_PARAMS: [Param; 17] = [
    INPUT_RECIPE,
    INPUT_BUCKET,
    p(
        "prefix",
        TEXT,
        "Path inside the bucket under which the session keeps its record and its jobs, each in a folder of its \
         own (PREFIX/sessions/SESSION_ID/). Left out, it is the configured prefix root and the recipe's name.",
    ),
    p(
        "weights_prefix",
        TEXT,
        "Where the recipe's staged files ([fetch]) are, as add_input or an earlier run left them: \
         WEIGHTS_PREFIX/inputs/. Left out, it is prefix.",
    ),
    must(
        "max_life_s",
        Kind::Int {
            min: crate::batches::sessions::MIN_LIFE_S,
            max: crate::batches::sessions::MAX_LIFE_S,
        },
        "Hard limit in seconds from this call: the Pod is terminated by then whatever it is doing. The most the \
         session can cost is the GPU's hourly price for this long.",
    ),
    or(
        "idle_s",
        Kind::Int {
            min: crate::batches::sessions::MIN_IDLE_S,
            max: crate::batches::sessions::MAX_IDLE_S,
        },
        Default::Int(crate::batches::sessions::IDLE_S),
        "The session ends itself once nothing has been queued or running for this long.",
    ),
    or(
        "first_job_grace_s",
        Kind::Int {
            min: 0,
            max: crate::batches::sessions::MAX_GRACE_S,
        },
        Default::Int(crate::batches::sessions::GRACE_S),
        "Once prepared, how much longer than idle_s the session waits for its first job.",
    ),
    p(
        "gpu",
        TEXT,
        "A RunPod GPU type by id or name, instead of the cheapest with the recipe's memory.",
    ),
    or(
        "secure",
        Kind::Bool,
        Default::Bool(false),
        "Use Secure Cloud only. Otherwise Community Cloud is preferred and Secure is the fallback.",
    ),
    p(
        "countries",
        TEXT,
        "ISO country codes, comma separated (US,CA): the Pod is placed only in Secure Cloud data centers in them.",
    ),
    p(
        "purpose",
        TEXT,
        "One line: what the session is for. Kept in its record and on the Pod's ledger entry.",
    ),
    p(
        "ssh_files",
        Kind::Bool,
        "Transfer files over SSH with all bucket credentials local. Use podjob wait to collect before idle shutdown.",
    ),
    p(
        "direct_weights",
        Kind::Bool,
        "Resident SSH only. Try direct Hugging Face and object-scoped Cloud Storage downloads before SSH. Network egress can cost extra.",
    ),
    p(
        "expect_hourly",
        TEXT,
        "Require this exact GPU price in USD per hour before starting.",
    ),
    p(
        "hf_probe",
        Kind::Bool,
        "Measure only a direct Hugging Face checkpoint download on the base image, then terminate. No storage fallback or inference.",
    ),
    p(
        "worker_https",
        Kind::Bool,
        "Stage the loopback TLS worker for opt-in TRELLIS jobs on this new SSH session.",
    ),
    p(
        "worker_base_image",
        Kind::Bool,
        "Install on the stock PyTorch image for a new worker pilot session only.",
    ),
];
const START_PODSESSION_PARAMS: [Param; 18] = [
    PODSESSION_PARAMS[0],
    PODSESSION_PARAMS[1],
    PODSESSION_PARAMS[2],
    PODSESSION_PARAMS[3],
    PODSESSION_PARAMS[4],
    PODSESSION_PARAMS[5],
    PODSESSION_PARAMS[6],
    PODSESSION_PARAMS[7],
    PODSESSION_PARAMS[8],
    PODSESSION_PARAMS[9],
    PODSESSION_PARAMS[10],
    PODSESSION_PARAMS[11],
    PODSESSION_PARAMS[12],
    PODSESSION_PARAMS[13],
    PODSESSION_PARAMS[14],
    PODSESSION_PARAMS[15],
    PODSESSION_PARAMS[16],
    CONFIRM,
];
/// The states `list_tasks` filters by: the worker's, and `unsent` for a
/// task whose queue write was never confirmed.
pub const TASK_STATES: &[&str] = &[
    "queued",
    "running",
    "passed",
    "failed",
    "cancelled",
    "timed_out",
    "refused",
    "interrupted",
    "unsent",
];
const WORKSPACE_NAME: Param = must("name", TEXT, "Workspace name: lowercase letters, digits and hyphens.");
const WORKER_NAME: Param = must("name", TEXT, "Worker name: lowercase letters, digits and hyphens.");
const TASK_ID: Param = must("task_id", TEXT, "The task, as run_task returned it.");
/// What a task runs, the same for its plan and its run.
const TASK_SPEC: [Param; 20] = [
    must(
        "workspace",
        TEXT,
        "The registered workspace whose source to build, render or decimate.",
    ),
    must(
        "recipe",
        Kind::Choice(crate::tasks::RECIPES),
        "What the worker runs: a fixed sequence of cargo steps; render-glb, which renders every .glb \
         in the snapshot to PNG images on the worker's CPUs; decimate-glb, which lowers every .glb's \
         triangle count there, keeping its texture, skeleton and skin weights; or run-command, a command \
         line on an exec host, in the synced working tree.",
    ),
    p(
        "packages",
        Kind::TextList,
        "Cargo packages to build, test or check. Required by the cargo recipes.",
    ),
    p("bin", TEXT, "rust-build only: the one binary to build and upload."),
    p(
        "profile",
        TEXT,
        "Cargo profile: dev, release or a custom profile's name. The worker's default is dev.",
    ),
    p(
        "target",
        Kind::Choice(crate::tasks::TARGETS),
        "rust-build only: the target triple. The worker's default is x86_64-unknown-linux-gnu.",
    ),
    p("features", Kind::TextList, "Cargo features to turn on."),
    p(
        "jobs",
        Kind::Int { min: 0, max: 256 },
        "Parallel cargo jobs; 0 or absent is the worker's default.",
    ),
    p(
        "test_args",
        Kind::TextList,
        "rust-test only: arguments for the test harness, such as a filter or --nocapture.",
    ),
    p("worker", TEXT, "A worker other than the workspace's own."),
    p(
        "views",
        Kind::Int { min: 1, max: 8 },
        "render-glb only: turntable views per file, the first from the front. The worker's default is 4.",
    ),
    p(
        "size",
        Kind::Int { min: 256, max: 2048 },
        "render-glb only: image width and height in pixels. The worker's default is 1024.",
    ),
    p(
        "samples",
        Kind::Int { min: 1, max: 256 },
        "render-glb only: render samples per pixel. The worker's default is 32.",
    ),
    p(
        "wireframe",
        Kind::Bool,
        "render-glb only: also render every view with the mesh's edges drawn over it.",
    ),
    p(
        "faces",
        Kind::Int {
            min: 100,
            max: 1_000_000,
        },
        "decimate-glb only: the triangles to bring each file down to. Give this or percent.",
    ),
    p(
        "percent",
        Kind::Int { min: 1, max: 99 },
        "decimate-glb only: the share of each file's own triangles to keep. Give this or faces.",
    ),
    p(
        "command",
        Kind::TextList,
        "run-command only: the program and its arguments, run without a shell in the synced tree on an exec \
         host. Never put a secret in it.",
    ),
    p(
        "outputs",
        Kind::TextList,
        "run-command only: folders under the workspace root to bring back, with forward slashes.",
    ),
    p(
        "platform",
        TEXT,
        "run-command only: the platform the run must happen on, such as linux-x86_64; a host of another \
         platform refuses it. Blender and other tools can write different bytes on different platforms, so \
         an asset built on one should always be built there. The host's platform is recorded with the outputs.",
    ),
    p(
        "blender",
        TEXT,
        "run-command only: the Blender version the command gets on PATH and in BLENDER, such as 5.3.0; the \
         host installs it on first use. Blender writes different bytes from one version to the next, so \
         rebuild an asset with the version it was built with. Without it the host's default, 4.5.18, is on \
         PATH. A version the runner does not know is refused before anything is queued. The version used is \
         recorded with the outputs.",
    ),
];
const TASK_TIMEOUT: Param = or(
    "timeout_s",
    Kind::Int { min: 1, max: 86400 },
    Default::Int(1800),
    "Seconds the cargo step, all of a GLB recipe's Blender runs, or a command may run before the worker stops it.",
);

/// Reads the ledger or the recipes only.
const LOCAL: Hints = Hints {
    read_only: true,
    destructive: false,
    idempotent: true,
    open_world: false,
};
/// Reads from the provider or the endpoint.
const REMOTE: Hints = Hints {
    read_only: true,
    destructive: false,
    idempotent: true,
    open_world: true,
};
const fn acts(destructive: bool, idempotent: bool, open_world: bool) -> Hints {
    Hints {
        read_only: false,
        destructive,
        idempotent,
        open_world,
    }
}

pub const RECIPE_KINDS: &[&str] = &["endpoint", "batch"];
pub const PROFILES: &[&str] = &["short", "coding", "document", "concurrency", "tools"];
pub const REASONING: &[&str] = &["off", "low", "high"];

/// Operations only the MCP server has, because the server holds them open
/// for the agent; the CLI's `tunnel open` holds its tunnel until Ctrl-C.
pub const MCP_ONLY: &[&str] = &["close_tunnel"];

pub const OPS: &[Op] = &[
    Op {
        name: "status",
        summary: "Call this first, and whenever you arrive without context: what is configured, whether a Colab \
                  session is up, what is queued or running, recent pipelines and batch runs, which recipes have run \
                  for real, and what to call next for common intents. All from the ledger: no provider call, so a \
                  session may have ended since; show_session asks.",
        params: &[],
        powers: &[],
        hints: LOCAL,
    },
    Op {
        name: "balance",
        summary: "Read the current Runpod account balance.",
        params: &[],
        powers: &[],
        hints: REMOTE,
    },
    Op {
        name: "plan_build",
        summary: "Validate a private CPU build offline without contacting Google Cloud or submitting work.",
        params: &[
            BUILD_NAME,
            BUILD_REGION,
            BUILD_BUCKET,
            BUILD_OBJECT,
            BUILD_GENERATION,
            BUILD_SHA256,
            BUILD_IMAGE,
            BUILD_IDENTITY,
            BUILD_ARGS,
            BUILD_ARTIFACTS,
            BUILD_ENTRYPOINT,
            BUILD_TIMEOUT,
            BUILD_MACHINE,
        ],
        powers: &[],
        hints: LOCAL,
    },
    Op {
        name: "run_build",
        summary: "Submit a billed Google Cloud Build using a private, versioned source archive and an E2 CPU machine.",
        params: &[
            BUILD_NAME,
            BUILD_REGION,
            BUILD_BUCKET,
            BUILD_OBJECT,
            BUILD_GENERATION,
            BUILD_SHA256,
            BUILD_IMAGE,
            BUILD_IDENTITY,
            BUILD_ARGS,
            BUILD_ARTIFACTS,
            BUILD_ENTRYPOINT,
            BUILD_TIMEOUT,
            BUILD_MACHINE,
            CONFIRM,
        ],
        powers: &[Power::Deploy],
        hints: acts(false, false, true),
    },
    Op {
        name: "show_build",
        summary: "Read a Cloud Build's status without returning source or logs.",
        params: &[BUILD_ID, BUILD_REGION],
        powers: &[],
        hints: REMOTE,
    },
    Op {
        name: "list_builds",
        summary: "List Cloud Builds in one region.",
        params: &[BUILD_REGION, LIMIT, CURSOR],
        powers: &[],
        hints: REMOTE,
    },
    Op {
        name: "cancel_build",
        summary: "Cancel an unfinished Google Cloud Build.",
        params: &[BUILD_ID, BUILD_REGION, CONFIRM],
        powers: &[Power::Deploy],
        hints: acts(true, false, true),
    },
    Op {
        name: "plan_job",
        summary: "Validate a GPU job offline without contacting Google Cloud or creating resources.",
        params: &[
            JOB_NAME,
            JOB_REGION,
            JOB_IMAGE,
            JOB_IDENTITY,
            JOB_INPUTS,
            JOB_OUTPUTS,
            JOB_WORKER,
            JOB_PAYLOAD,
        ],
        powers: &[],
        hints: LOCAL,
    },
    Op {
        name: "add_job",
        summary: "Create the specified Cloud Run GPU job without starting an execution.",
        params: &[
            JOB_NAME,
            JOB_REGION,
            JOB_IMAGE,
            JOB_IDENTITY,
            JOB_INPUTS,
            JOB_OUTPUTS,
            JOB_WORKER,
            JOB_PAYLOAD,
            CONFIRM,
        ],
        powers: &[Power::Deploy],
        hints: acts(false, false, true),
    },
    Op {
        name: "run_job",
        summary: "Start a billed execution of an existing Cloud Run GPU job.",
        params: &[JOB_NAME, JOB_REGION, CONFIRM],
        powers: &[Power::Deploy],
        hints: acts(false, false, true),
    },
    Op {
        name: "show_job",
        summary: "Read Cloud Run job or execution metadata without logs or results.",
        params: &[JOB_NAME, JOB_REGION, p("execution", TEXT, "Execution name to inspect.")],
        powers: &[],
        hints: REMOTE,
    },
    Op {
        name: "list_jobs",
        summary: "List Cloud Run jobs in one region.",
        params: &[JOB_REGION, LIMIT, CURSOR],
        powers: &[],
        hints: REMOTE,
    },
    Op {
        name: "cancel_job",
        summary: "Cancel a running Cloud Run job execution, losing unfinished work.",
        params: &[
            JOB_NAME,
            JOB_REGION,
            must("execution", TEXT, "Execution name to cancel."),
            CONFIRM,
        ],
        powers: &[Power::Deploy],
        hints: acts(true, false, true),
    },
    Op {
        name: "remove_job",
        summary: "Delete a Cloud Run job.",
        params: &[JOB_NAME, JOB_REGION, CONFIRM],
        powers: &[Power::Deploy],
        hints: acts(true, false, true),
    },
    Op {
        name: "status_colab",
        summary: "Call before start_session when you need to know what Colab would give: the subscription, the \
                  runtimes that exist now and the GPU types the account may use. Allocates nothing. Next: \
                  plan_session.",
        params: &[COLAB_PROJECT],
        powers: &[],
        hints: REMOTE,
    },
    Op {
        name: "run_colab",
        summary: "Call to run your own Python, or one batch recipe, on Colab; for a chain of recipes call \
                  run_pipeline instead. With session_id and detach the run is queued on that session and nothing is \
                  allocated: the usual way. Without session_id, confirm allocates a runtime for this run alone, held \
                  until done, or with detach left running until max_run_s. Code reads its inputs in the folder named \
                  by MODELPNT_INPUT_DIR and anything it writes under MODELPNT_OUT_DIR is uploaded when the run has a \
                  bucket. A recipe's pinned files are staged first, as add_input does: when it answers staged false, \
                  nothing was queued or allocated; call it again. Next: show_colab.",
        params: &[
            COLAB_PROJECT,
            p("code", TEXT, "Python source text. Never include secrets."),
            p(
                "recipe",
                TEXT,
                "Instead of code: a batch recipe by name, as list_recipes names it, or the path to its recipe.ini.",
            ),
            p(
                "accelerator",
                Kind::Choice(COLAB_ACCELERATORS),
                "GPU type. A100 unless given, or the first a recipe prefers that the account may use.",
            ),
            or(
                "highmem",
                Kind::Bool,
                Default::Bool(false),
                "Request extra host memory.",
            ),
            or(
                "detach",
                Kind::Bool,
                Default::Bool(false),
                "Return once the work has started; the runtime stays and bills until stopped.",
            ),
            p(
                "max_run_s",
                Kind::Int {
                    min: 60,
                    max: crate::colab_jobs::MAX_RUN_S,
                },
                "Hard stop for a detached run, in seconds from this call, or from its own start when queued on a \
                 session. Required with detach.",
            ),
            p(
                "bucket",
                TEXT,
                "Cloud Storage bucket a detached run reads inputs from and uploads outputs to. Left out, a run \
                 that names a prefix or a recipe uses the configured default.",
            ),
            p(
                "prefix",
                TEXT,
                "Path inside the bucket that is this run's folder. Left out, a recipe's run uses the configured \
                 prefix root and the recipe's name.",
            ),
            p(
                "session_id",
                TEXT,
                "Queue a detached run on this session's runtime instead of allocating one. Refused if the \
                 session has ended.",
            ),
            or(
                "renew",
                Kind::Bool,
                Default::Bool(false),
                "With session_id: if that session has ended, start a new one with the same lifetime and idle \
                 window and queue the run on it.",
            ),
            p(
                "vram_gb",
                Kind::Int {
                    min: 1,
                    max: crate::colab_jobs::MAX_VRAM_GB,
                },
                "With session_id and code: the GPU memory this job needs, so it may share the card. Without it \
                 a code job runs alone. A recipe declares its own.",
            ),
            or(
                "exclusive",
                Kind::Bool,
                Default::Bool(false),
                "With session_id: run alone on the card, whatever the session's slots.",
            ),
            p(
                "inputs",
                Kind::TextList,
                "For code with a bucket: file names under PREFIX/inputs/ to fetch before it starts. The code \
                 finds them in the folder named by MODELPNT_INPUT_DIR. send_input puts a file there.",
            ),
            p(
                "cache_prefix",
                TEXT,
                "A folder of the bucket for a batch recipe's built environment: restored from there instead of \
                 installed when one matches the recipe's pins and the runtime image, stored there after a build.",
            ),
            or(
                "confirm",
                Kind::Bool,
                Default::Bool(false),
                "Execute and spend Colab compute units.",
            ),
        ],
        powers: &[Power::Deploy, Power::Content],
        hints: acts(false, false, true),
    },
    Op {
        name: "plan_input",
        summary: "Call before add_input to see what it would stage for a batch recipe: each pinned file its [fetch] \
                  section declares, the Hugging Face repository it comes from, whether the bucket already holds it \
                  verified, and whether a Hugging Face key is configured. Downloads and uploads nothing. Your own \
                  inputs (an image, a prompt) are not these: send_input puts those.",
        params: &[INPUT_RECIPE, INPUT_BUCKET, INPUT_PREFIX],
        powers: &[],
        hints: REMOTE,
    },
    Op {
        name: "add_input",
        summary: "Call only to stage a recipe's pinned files ahead of time: run_colab, run_batch and run_pipeline do \
                  the same by themselves. Downloads the files from Hugging Face on this machine with the person's \
                  key, checks each against its pin and puts it under the bucket prefix's inputs/. Files already \
                  verified there are skipped. Works for a bounded time: when it answers done false, call it again \
                  and it resumes.",
        params: &[INPUT_RECIPE, INPUT_BUCKET, INPUT_PREFIX, CONFIRM],
        powers: &[Power::Deploy],
        hints: acts(false, true, true),
    },
    Op {
        name: "show_colab",
        summary: "Call after run_colab with detach to read that run in one short call: state, stage, GPU, time left \
                  and the end of its log, or its place in a session's queue. Once the runtime is gone, says how the \
                  run ended from the bucket. Releases any runtime past its stop time first. Next: when state is \
                  finished, the outputs are under the run's prefix in the bucket.",
        params: &[
            COLAB_PROJECT,
            must("colab_id", TEXT, "The colab_id run_colab returned."),
            or(
                "log_bytes",
                Kind::Int { min: 0, max: 16384 },
                Default::Int(2000),
                "How much of the end of the log to return.",
            ),
            p(
                "output",
                TEXT,
                "A small output file to return, base64, by its name in the run.",
            ),
            or(
                "upload",
                Kind::Bool,
                Default::Bool(false),
                "First copy the run's outputs to its bucket with a fresh storage token.",
            ),
        ],
        powers: &[],
        hints: acts(false, true, true),
    },
    Op {
        name: "list_colabs",
        summary: "Detached Colab runs as the ledger last recorded them, newest first. No provider call.",
        params: &[LIMIT, CURSOR],
        powers: &[],
        hints: LOCAL,
    },
    Op {
        name: "stop_colab",
        summary: "Release a Colab runtime. Unsaved files and running work will be lost.",
        params: &[
            COLAB_PROJECT,
            must("runtime", TEXT, "Full Colab runtime resource name."),
            CONFIRM,
        ],
        powers: &[Power::Deploy],
        hints: acts(true, false, true),
    },
    Op {
        name: "plan_session",
        summary: "Call before start_session to see what it would allocate: one GPU runtime, its hard lifetime, its \
                  idle window, how it is released and that compute units are consumed the whole time it is up, idle \
                  time included. Allocates and spends nothing. Next: start_session with the same arguments and \
                  confirm.",
        params: &SESSION_PARAMS,
        powers: &[],
        hints: LOCAL,
    },
    Op {
        name: "start_session",
        summary: "Call once at the start of a stretch of GPU work, when status shows no session: allocates one GPU \
                  Colab runtime with a queue, so every later run reuses it and a recipe's environment is installed \
                  once. The runtime is given back when the queue has been empty for idle_s, and at max_life_s at the \
                  latest; compute units are consumed while it is up. One session at a time. Next: run_pipeline, or \
                  run_colab with the session_id.",
        params: &[
            COLAB_PROJECT,
            SESSION_PARAMS[0],
            SESSION_PARAMS[1],
            SESSION_PARAMS[2],
            SESSION_PARAMS[3],
            SESSION_PARAMS[4],
            SESSION_PARAMS[5],
            SESSION_PARAMS[6],
            CONFIRM,
        ],
        powers: &[Power::Deploy],
        hints: acts(false, false, true),
    },
    Op {
        name: "show_session",
        summary: "Call to see what a session is doing, or whether it is still there: what is running in each slot, \
                  what is queued, the card's memory, and the time left in its idle window and its lifetime. Reading \
                  does not restart the idle window. Releases a runtime past its time first. Next: if it has ended, \
                  start_session, or pass renew to run_colab or run_pipeline.",
        params: &[
            COLAB_PROJECT,
            SESSION_ID,
            or(
                "upload",
                Kind::Bool,
                Default::Bool(false),
                "First hand the session a fresh storage token, for queued runs that outlast the last one.",
            ),
        ],
        powers: &[],
        hints: acts(false, true, true),
    },
    Op {
        name: "list_sessions",
        summary: "Call to find a session_id: Colab sessions as the ledger last recorded them, newest first. No \
                  provider call, so a session listed as up may have ended; show_session asks.",
        params: &[LIMIT, CURSOR],
        powers: &[],
        hints: LOCAL,
    },
    Op {
        name: "stop_session",
        summary: "Call when the GPU work is done and you do not want to wait for the idle window: releases the \
                  session's runtime now, which stops the use of compute units. Queued and running work is lost; \
                  outputs already in the bucket stay.",
        params: &[COLAB_PROJECT, SESSION_ID, CONFIRM],
        powers: &[Power::Deploy],
        hints: acts(true, false, true),
    },
    Op {
        name: "plan_batch",
        summary: "Call before run_batch to see what one recipe would cost on RunPod: the cheapest GPU type with the \
                  recipe's memory and stock now, its price, the runner-up, the most the run can cost (price times \
                  max_run_s), the account balance, the image and which pinned inputs would be staged first. Creates \
                  and spends nothing. Next: run_batch with the same arguments and confirm.",
        params: &BATCH_PARAMS,
        powers: &[],
        hints: REMOTE,
    },
    Op {
        name: "run_batch",
        summary: "Call to run one batch recipe on a RunPod Pod of its own, when there is no Colab session or the \
                  work should not wait for one; for a chain call run_pipeline with target runpod. Stages the \
                  recipe's pinned inputs first (staged false: no Pod was created; call again), refuses a run that \
                  can cost more than the account balance or the MCP compute budget, then creates the Pod and starts \
                  the run. The Pod is terminated when the run ends and its outputs are in the bucket, and at \
                  max_run_s at the latest. Next: when state is booting the run has NOT started: call show_batch until \
                  it is running, or the Pod ends itself unused 20 minutes after the request. A running run needs \
                  no further call to finish and end its Pod.",
        params: &RUN_BATCH_PARAMS,
        powers: &[Power::Deploy, Power::Content],
        hints: acts(false, false, true),
    },
    Op {
        name: "show_batch",
        summary: "Call after run_batch to read that run in one short call: state, stage, GPU, time left and the end \
                  of its log. Starts a run whose Pod was still booting (only this call can), sends a fresh storage \
                  token to a run that ended with outputs not yet stored, terminates a Pod whose run has ended, and \
                  reads how a run ended from its bucket once the Pod is gone. Next: when state is finished, the \
                  outputs are under the run's prefix in the bucket.",
        params: &[
            BATCH_ID,
            or(
                "log_bytes",
                Kind::Int { min: 0, max: 16384 },
                Default::Int(2000),
                "How much of the end of the log to return.",
            ),
            p(
                "output",
                TEXT,
                "A small output file to return, base64, by its name in the run.",
            ),
            or(
                "upload",
                Kind::Bool,
                Default::Bool(false),
                "First copy the run's outputs to its bucket with a fresh storage token.",
            ),
        ],
        powers: &[],
        hints: acts(false, true, true),
    },
    Op {
        name: "list_batches",
        summary: "Call to find a batch_id: RunPod batch runs as the ledger last recorded them, newest first. Asks \
                  RunPod nothing, except to terminate the Pod of a run that is past its delete-by time.",
        params: &[LIMIT, CURSOR],
        powers: &[],
        hints: REMOTE,
    },
    Op {
        name: "stop_batch",
        summary: "Call to end a batch run early: terminates its Pod now. Outputs not yet in the bucket are lost with \
                  its disk.",
        params: &[BATCH_ID, CONFIRM],
        powers: &[Power::Deploy],
        hints: acts(true, true, true),
    },
    Op {
        name: "plan_podsession",
        summary: "Call before start_podsession to see what a RunPod session of one batch recipe would cost: the \
                  GPU, its hourly price, the most the session can cost (price times max_life_s), the balance, how \
                  long preparing took and how long one job took on earlier sessions of the recipe, the staged \
                  files it fetches once and the inputs each job brings. Creates and spends nothing. Next: \
                  start_podsession with the same arguments and confirm.",
        params: &PODSESSION_PARAMS,
        powers: &[],
        hints: REMOTE,
    },
    Op {
        name: "start_podsession",
        summary: "Call when one batch recipe will run several times soon: starts one RunPod Pod that fetches the \
                  recipe's staged files once, installs and prepares the recipe once (a recipe that can keeps its \
                  model loaded) and then runs each job queued with run_podjob. The Pod ends itself idle_s after \
                  its last job, when its preparation fails, and at max_life_s at the latest. Refuses a session \
                  that can cost more than the balance or the MCP compute budget. Next: when state is booting \
                  nothing is prepared yet: call show_podsession until it is running. Jobs may be queued as soon as \
                  it is running; they wait for the preparation.",
        params: &START_PODSESSION_PARAMS,
        powers: &[Power::Deploy, Power::Content],
        hints: acts(false, false, true),
    },
    Op {
        name: "show_podsession",
        summary: "Call after start_podsession to read a session in one short call: its state, how far its \
                  preparation is (the staged files' progress and rate), what is queued, running and done, time \
                  left before idle and lifetime, and its jobs. Starts a session whose Pod was still booting (only \
                  this call can), hands the session a fresh storage token, and once the Pod is gone reads how the \
                  session ended from the bucket.",
        params: &[PODSESSION_ID],
        powers: &[],
        hints: acts(false, true, true),
    },
    Op {
        name: "list_podsessions",
        summary: "Call to find a session_id: RunPod sessions as the ledger last recorded them, newest first. Asks \
                  RunPod nothing, except to terminate the Pod of a session past its delete-by time.",
        params: &[LIMIT, CURSOR],
        powers: &[],
        hints: REMOTE,
    },
    Op {
        name: "stop_podsession",
        summary: "Call to end a RunPod session now instead of at its idle window: terminates its Pod. Queued and \
                  running jobs are lost; outputs already in the bucket stay.",
        params: &[PODSESSION_ID, CONFIRM],
        powers: &[Power::Deploy],
        hints: acts(true, true, true),
    },
    Op {
        name: "run_podjob",
        summary: "Call to run the session's recipe once more on its prepared Pod: sends each input file (the \
                  recipe's inputs other than its staged files, such as source.png and prompt.txt) to the job's own \
                  folder in the bucket and queues the job, with a fresh storage token for the session. Spends the \
                  session's time, so it needs confirm. Next: wait_podjob, then pull_podjob.",
        params: &[
            PODSESSION_ID,
            p(
                "inputs",
                Kind::TextMap,
                "Each input the job brings, by the name the recipe reads it under, to the path of a file on this \
                 machine (at most 64 MiB each): {\"source.png\": \"C:/in/frame.png\", \"prompt.txt\": \"C:/in/p.txt\"}.",
            ),
            p(
                "params",
                Kind::TextMap,
                "Values for this job only, among the recipe's [params], such as {\"seed\": \"11\"}.",
            ),
            or(
                "max_run_s",
                Kind::Int {
                    min: crate::batches::sessions::MIN_JOB_RUN_S,
                    max: crate::batches::sessions::MAX_LIFE_S,
                },
                Default::Int(crate::batches::sessions::JOB_RUN_S),
                "The job's own hard limit, from its turn. The session's lifetime still ends it.",
            ),
            p(
                "worker_https",
                Kind::Bool,
                "Use private HTTPS over SSH for this job on a pilot session. Requires a prepared pipeline.",
            ),
            p(
                "controller",
                Kind::Bool,
                "Use the existing local controller for this worker_https session. Incompatible with then_sources.",
            ),
            p(
                "then_sources",
                Kind::TextList,
                "Up to 15 more PNG paths. With worker_https, wait and collect the sequence on one private connection.",
            ),
            CONFIRM,
        ],
        powers: &[Power::Deploy, Power::Content],
        hints: acts(false, false, true),
    },
    Op {
        name: "show_podjob",
        summary: "Call after run_podjob to read one job: queued, running (with its stage), or how it ended, the \
                  end of its log and its outputs. Sends a fresh token to a job that ended with outputs not yet \
                  stored. Once the session's Pod is gone, reads the job's end from the bucket.",
        params: &[
            PODJOB_ID,
            or(
                "log_bytes",
                Kind::Int { min: 0, max: 16384 },
                Default::Int(2000),
                "How much of the end of the log to return.",
            ),
        ],
        powers: &[],
        hints: acts(false, true, true),
    },
    Op {
        name: "wait_podjob",
        summary: "Call to wait for one job to end, reading it every ten seconds, for at most timeout_s. Next: \
                  pull_podjob when it has finished.",
        params: &[
            PODJOB_ID,
            or(
                "timeout_s",
                Kind::Int {
                    min: 1,
                    max: crate::batches::sessions::MAX_WAIT_S,
                },
                Default::Int(crate::batches::sessions::WAIT_S),
                "The longest this call waits.",
            ),
        ],
        powers: &[],
        hints: acts(false, true, true),
    },
    Op {
        name: "pull_podjob",
        summary: "Call to copy one job's outputs from the bucket to a folder on this machine, as DIR/JOB_ID/. Reads \
                  the bucket only.",
        params: &[
            PODJOB_ID,
            must("dir", TEXT, "The folder on this machine to write into."),
        ],
        powers: &[Power::Content],
        hints: acts(false, true, true),
    },
    Op {
        name: "plan_pipeline",
        summary: "Call first when you want an asset made by a chain of batch recipes (an image to a mesh to a \
                  low-poly mesh to a rig; a prompt to a motion clip). Checks that each step's product is what \
                  the next step takes, and shows each step's recipe, licence and whether it has run for real, \
                  the most restrictive use of the whole chain, the inputs you must send first and the call that \
                  sends each, where it would run and how long measured runs took. Asks no provider anything. \
                  Next: send_input for each input listed, then run_pipeline with the same arguments.",
        params: &PIPELINE_PARAMS,
        powers: &[],
        hints: LOCAL,
    },
    Op {
        name: "run_pipeline",
        summary: "Call after plan_pipeline and send_input to run the chain. On Colab (the default) every step is \
                  queued on the session that is up, and each starts by itself when the step before finishes: \
                  no further call is needed, and nothing is allocated; with no session up it refuses and says \
                  what to call. On RunPod each step is a Pod of its own and this call starts one step: call it \
                  again with the same arguments when show_pipeline says the next is due. A step that fails \
                  ends the steps after it. Called again for the same prefix it skips the steps that finished. \
                  Next: show_pipeline with the pipeline_id.",
        params: &[
            PIPELINE_PARAMS[0],
            PIPELINE_PARAMS[1],
            PIPELINE_PARAMS[2],
            PIPELINE_PARAMS[3],
            PIPELINE_PARAMS[4],
            PIPELINE_PARAMS[5],
            PIPELINE_PARAMS[6],
            PIPELINE_PARAMS[7],
            PIPELINE_PARAMS[8],
            PIPELINE_PARAMS[9],
            COLAB_PROJECT,
            p(
                "session_id",
                TEXT,
                "The Colab session to queue on. Left out, the one session that is up is used.",
            ),
            or(
                "renew",
                Kind::Bool,
                Default::Bool(false),
                "If the session has ended, start a new one with the same limits and queue on it.",
            ),
            or(
                "fresh",
                Kind::Bool,
                Default::Bool(false),
                "Run every step again, also those an earlier run of this prefix finished.",
            ),
            CONFIRM,
        ],
        powers: &[Power::Deploy, Power::Content],
        hints: acts(false, false, true),
    },
    Op {
        name: "show_pipeline",
        summary: "Call after run_pipeline, as often as you like, to read the chain in one short call: each step's \
                  state and run id, the pipeline's state, and when it has finished the final product's path in \
                  the bucket. On Colab it also hands the session a fresh storage token, which a chain longer \
                  than about an hour needs. It never creates a Pod: on RunPod, when a step is due, next says to \
                  call run_pipeline again. When a step failed, next names the call that reads its log.",
        params: &[
            PIPELINE_ID,
            COLAB_PROJECT,
            or(
                "upload",
                Kind::Bool,
                Default::Bool(false),
                "RunPod: first copy the running step's outputs to its bucket with a fresh storage token.",
            ),
        ],
        powers: &[],
        hints: acts(false, true, true),
    },
    Op {
        name: "list_pipelines",
        summary: "Call to see which chains are defined, by name, and to find a pipeline_id: pipeline runs as the \
                  ledger last recorded them, newest first. No provider call. Next: plan_pipeline with a name.",
        params: &[LIMIT, CURSOR],
        powers: &[],
        hints: LOCAL,
    },
    Op {
        name: "stop_pipeline",
        summary: "Call to end a chain early: the steps still queued are taken off the queue and the running one \
                  is stopped. Finished steps keep their outputs. On Colab the session stays up; stop_session \
                  ends it.",
        params: &[PIPELINE_ID, COLAB_PROJECT, CONFIRM],
        powers: &[Power::Deploy],
        hints: acts(true, true, true),
    },
    Op {
        name: "send_input",
        summary: "Call before run_pipeline, run_colab or run_batch to put one of your own inputs where the run \
                  reads it, PREFIX/inputs/NAME in the bucket: a file on the machine modelpnt runs on (an image, \
                  a mesh), or text given here (a prompt). plan_pipeline lists what a chain needs and the \
                  arguments for each. At most 64 MiB. Next: run_pipeline.",
        params: &[
            p(
                "bucket",
                TEXT,
                "Cloud Storage bucket, without gs://. Leave it out to use the configured default.",
            ),
            must(
                "prefix",
                TEXT,
                "The run's folder in the bucket: for a pipeline, the step's own, as plan_pipeline gives it.",
            ),
            must(
                "name",
                TEXT,
                "The input's file name, as the recipe reads it: source.png, prompt.txt.",
            ),
            p(
                "path",
                TEXT,
                "Path of the file to send, on the machine modelpnt runs on.",
            ),
            p(
                "text",
                TEXT,
                "Instead of path: the text to send, such as a motion prompt.",
            ),
            CONFIRM,
        ],
        powers: &[Power::Deploy, Power::Content],
        hints: acts(false, true, true),
    },
    Op {
        name: "add_workspace",
        summary: "Register a local source tree and the allow-list of files that may be uploaded from it. \
                  Uploads nothing.",
        params: &[
            WORKSPACE_NAME,
            must("root", TEXT, "Full path to the tree's directory on this machine."),
            must(
                "patterns",
                Kind::TextList,
                "Paths relative to the root that may be uploaded: * and ? within a name, ** across \
                 directories, a leading ! to take files out. Files that usually hold credentials are never uploaded.",
            ),
            must("worker", TEXT, "The worker this workspace's tasks go to."),
        ],
        powers: &[Power::Content],
        hints: acts(false, true, false),
    },
    Op {
        name: "show_workspace",
        summary: "A workspace's root, allow-list and worker.",
        params: &[WORKSPACE_NAME],
        powers: &[],
        hints: LOCAL,
    },
    Op {
        name: "list_workspaces",
        summary: "Registered workspaces.",
        params: &[LIMIT, CURSOR],
        powers: &[],
        hints: LOCAL,
    },
    Op {
        name: "plan_workspace",
        summary: "Count the files a workspace's allow-list lets through, their size and the snapshot's SHA-256. \
                  Uploads nothing and names no file.",
        params: &[WORKSPACE_NAME],
        powers: &[],
        hints: LOCAL,
    },
    Op {
        name: "remove_workspace",
        summary: "Forget a workspace. Its files, its tasks and what was uploaded stay.",
        params: &[WORKSPACE_NAME, CONFIRM],
        powers: &[Power::Deploy],
        hints: acts(true, true, false),
    },
    Op {
        name: "add_worker",
        summary: "Record an existing Compute Engine VM as a task worker, with the bucket it reads, or create an \
                  exec host for heavy commands (profile exec-host, create, confirm). Without create the VM is not \
                  created or changed; with create and no confirm, the plan.",
        params: &[
            WORKER_NAME,
            must("project", TEXT, "Google Cloud project the VM is in."),
            must("zone", TEXT, "The VM's zone, such as us-central1-a."),
            must("instance", TEXT, "The VM's instance name."),
            must(
                "bucket",
                TEXT,
                "Cloud Storage bucket tasks travel through, without gs://.",
            ),
            or("prefix", TEXT, Default::Text("mp"), "Folder in the bucket."),
            p(
                "machine_type",
                TEXT,
                "The VM's machine type. Required unless creating an exec host, whose default is c2d-standard-8.",
            ),
            p(
                "hourly_cents",
                Kind::Int { min: 0, max: 1_000_000 },
                "What the VM costs an hour while running, in US cents; plans estimate from it. Required unless \
                 creating an exec host on the default machine type (37).",
            ),
            or(
                "idle_shutdown_s",
                Kind::Int { min: 0, max: 86400 },
                Default::Int(900),
                "Seconds the worker waits with an empty queue before it powers off; 0 is never.",
            ),
            p(
                "profile",
                Kind::Choice(&["task", crate::exec_host::PROFILE]),
                "exec-host: a host for heavy commands from an agent on this machine, which records owner, purpose, \
                 lifetime and cleanup.",
            ),
            p(
                "create",
                Kind::Bool,
                "Exec hosts only: create the VM. Spends: needs confirm.",
            ),
            p(
                "owner",
                TEXT,
                "Exec hosts: who the host is for, as a label: lowercase letters, digits, - and _.",
            ),
            p("purpose", TEXT, "Exec hosts: what the host is for, as a label."),
            or(
                "lifetime_days",
                Kind::Int {
                    min: 1,
                    max: crate::exec_host::MOST_LIFETIME_DAYS,
                },
                Default::Int(crate::exec_host::DEFAULT_LIFETIME_DAYS),
                "Exec hosts: days until the host must be gone; one modelpnt creates is deleted then by Compute \
                 Engine, with its disks.",
            ),
            or(
                "disk_gb",
                Kind::Int { min: 50, max: 4000 },
                Default::Int(crate::exec_host::DEFAULT_DISK_GB),
                "Exec hosts created here: the data disk at /work, in GB.",
            ),
            p(
                "subnetwork",
                TEXT,
                "Exec hosts created here: a subnetwork of the zone's region, for a project without the default \
                 network.",
            ),
            p(
                "service_account",
                TEXT,
                "Exec hosts created here: the email of the account the VM runs as, one that can read and write \
                 only the bucket.",
            ),
            p(
                "confirm",
                Kind::Bool,
                "With create: must be true, as this spends money.",
            ),
        ],
        powers: &[Power::Deploy],
        hints: acts(false, false, true),
    },
    Op {
        name: "show_worker",
        summary: "A worker's record, its VM's status, its last heartbeat and how many tasks wait for it.",
        params: &[WORKER_NAME],
        powers: &[],
        hints: REMOTE,
    },
    Op {
        name: "list_workers",
        summary: "Recorded workers.",
        params: &[LIMIT, CURSOR],
        powers: &[],
        hints: LOCAL,
    },
    Op {
        name: "remove_worker",
        summary: "Forget a worker. The VM and the bucket are untouched, and the VM keeps billing if it is running, \
                  unless delete_vm deletes an exec host modelpnt created, with its disks.",
        params: &[
            WORKER_NAME,
            p(
                "delete_vm",
                Kind::Bool,
                "Also delete the VM and its disks: only an exec host modelpnt created, with no task open.",
            ),
            CONFIRM,
        ],
        powers: &[Power::Deploy],
        hints: acts(true, true, false),
    },
    Op {
        name: "start_worker",
        summary: "Start a worker's stopped VM. Billing resumes.",
        params: &[WORKER_NAME, CONFIRM],
        powers: &[Power::Lifecycle],
        hints: acts(false, true, true),
    },
    Op {
        name: "stop_worker",
        summary: "Stop a worker's VM. A task it is running is interrupted and is not rerun.",
        params: &[WORKER_NAME, CONFIRM],
        powers: &[Power::Lifecycle],
        hints: acts(true, true, true),
    },
    Op {
        name: "set_runner",
        summary: "Move an exec host modelpnt created onto this build's runner without creating it again: \
                  uploads the runner and sets the VM's runner pin, stopping and resetting nothing. The host \
                  takes the new runner at its next boot, which follows a power-off between tasks, so a task \
                  it is running is never cut short. Without confirm, the plan.",
        params: &[
            WORKER_NAME,
            p(
                "confirm",
                Kind::Bool,
                "Must be true to upload the runner and set the pin; without it nothing is changed.",
            ),
        ],
        powers: &[Power::Deploy],
        hints: acts(false, true, true),
    },
    Op {
        name: "plan_task",
        summary: "What run_task would queue: the worker, the snapshot's SHA-256, whether the VM would need \
                  starting and the most it could cost. Uploads and queues nothing.",
        params: &[
            TASK_SPEC[0],
            TASK_SPEC[1],
            TASK_SPEC[2],
            TASK_SPEC[3],
            TASK_SPEC[4],
            TASK_SPEC[5],
            TASK_SPEC[6],
            TASK_SPEC[7],
            TASK_SPEC[8],
            TASK_SPEC[9],
            TASK_SPEC[10],
            TASK_SPEC[11],
            TASK_SPEC[12],
            TASK_SPEC[13],
            TASK_SPEC[14],
            TASK_SPEC[15],
            TASK_SPEC[16],
            TASK_SPEC[17],
            TASK_SPEC[18],
            TASK_SPEC[19],
            TASK_TIMEOUT,
        ],
        powers: &[],
        hints: REMOTE,
    },
    Op {
        name: "run_task",
        summary: "Upload the workspace's allow-listed source and queue a task on its worker, starting the VM if \
                  it is stopped. Returns a task_id at once; the same work already queued or running is returned \
                  instead of queued twice.",
        params: &[
            TASK_SPEC[0],
            TASK_SPEC[1],
            TASK_SPEC[2],
            TASK_SPEC[3],
            TASK_SPEC[4],
            TASK_SPEC[5],
            TASK_SPEC[6],
            TASK_SPEC[7],
            TASK_SPEC[8],
            TASK_SPEC[9],
            TASK_SPEC[10],
            TASK_SPEC[11],
            TASK_SPEC[12],
            TASK_SPEC[13],
            TASK_SPEC[14],
            TASK_SPEC[15],
            TASK_SPEC[16],
            TASK_SPEC[17],
            TASK_SPEC[18],
            TASK_SPEC[19],
            TASK_TIMEOUT,
            p(
                "replace_task_id",
                TEXT,
                "Exec hosts only: the task now holding the host, to stop it and run this instead. Without it a \
                 busy host refuses the run.",
            ),
            CONFIRM,
        ],
        powers: &[Power::Deploy, Power::Content],
        hints: acts(false, false, true),
    },
    Op {
        name: "show_task",
        summary: "Read a task's state and result from its worker and record it; a queued task's stopped worker \
                  is started again. A log tail needs --allow-content.",
        params: &[
            TASK_ID,
            or(
                "log_tail_bytes",
                Kind::Int { min: 0, max: 65536 },
                Default::Int(0),
                "Also return this many bytes from the end of the task's log.",
            ),
        ],
        powers: &[],
        hints: acts(false, true, true),
    },
    Op {
        name: "list_tasks",
        summary: "Tasks as last recorded in the ledger, newest first.",
        params: &[
            p("workspace", TEXT, "Only this workspace's tasks."),
            p("state", Kind::Choice(TASK_STATES), "Only tasks in this state."),
            LIMIT,
            CURSOR,
        ],
        powers: &[],
        hints: LOCAL,
    },
    Op {
        name: "wait_task",
        summary: "Wait a bounded time for a task to end and return its state either way; call again while \
                  `done` is false.",
        params: &[
            TASK_ID,
            or(
                "timeout_s",
                Kind::Int {
                    min: 1,
                    max: crate::tasks::MOST_WAIT_S,
                },
                Default::Int(30),
                "Seconds to wait before returning the current state.",
            ),
        ],
        powers: &[],
        hints: acts(false, true, true),
    },
    Op {
        name: "cancel_task",
        summary: "Ask the worker to stop a task that has not ended. Unfinished work is lost.",
        params: &[TASK_ID, CONFIRM],
        powers: &[Power::Deploy],
        hints: acts(true, true, true),
    },
    Op {
        name: "list_artifacts",
        summary: "The files a finished task produced, each with its SHA-256 and size.",
        params: &[TASK_ID, LIMIT, CURSOR],
        powers: &[],
        hints: REMOTE,
    },
    Op {
        name: "pull_artifact",
        summary: "Download a task's artifacts into a folder on this machine, checking each SHA-256. \
                  A file already there with the right hash is left alone.",
        params: &[
            TASK_ID,
            must("dir", TEXT, "Full path to the folder to write into; made if missing."),
            p(
                "names",
                Kind::TextList,
                "Only these artifacts; all of them when absent.",
            ),
        ],
        powers: &[Power::Content],
        hints: acts(false, true, true),
    },
    Op {
        name: "quota_google",
        summary: "Read global and regional Google Cloud GPU and vCPU quotas, usage and remaining capacity.",
        params: &[p(
            "region",
            TEXT,
            "Region such as us-central1. Defaults to the configured data center's region.",
        )],
        powers: &[],
        hints: REMOTE,
    },
    Op {
        name: "list_recipes",
        summary: "Call to see what can be run. kind endpoint (the default): the recipes that serve a model, with \
                  pinned checkpoints, runtimes and compute. kind batch: the recipes that run to completion, each \
                  with what it takes, what it produces, what its output may be used for and where it has finished a \
                  live run. Next for batch: plan_pipeline.",
        params: &[
            or(
                "kind",
                Kind::Choice(RECIPE_KINDS),
                Default::Text("endpoint"),
                "endpoint: recipes that serve a model. batch: recipes that run to completion.",
            ),
            LIMIT,
            CURSOR,
        ],
        powers: &[],
        hints: LOCAL,
    },
    Op {
        name: "list_deployments",
        summary: "Deployments recorded in the ledger.",
        params: &[LIMIT, CURSOR],
        powers: &[],
        hints: LOCAL,
    },
    Op {
        name: "show_deployment",
        summary: "Ask the provider for a deployment's state and cost, and record it.",
        params: &[NAME],
        powers: &[],
        hints: acts(false, true, true),
    },
    Op {
        name: "adopt",
        summary: "Record an existing Pod as a deployment. The Pod is not changed.",
        params: &[
            NAME,
            must("resource_id", TEXT, "The provider's ID for the Pod."),
            RECIPE,
        ],
        powers: &[],
        hints: acts(false, true, true),
    },
    Op {
        name: "list_events",
        summary: "Recent actions from the ledger, newest first; give a name for one deployment's.",
        params: &[p("name", TEXT, "Only this deployment's events."), LIMIT, CURSOR],
        powers: &[],
        hints: LOCAL,
    },
    Op {
        name: "list_benchmarks",
        summary: "Benchmark summaries, newest first, with cost per million output tokens.",
        params: &[LIMIT, CURSOR],
        powers: &[],
        hints: LOCAL,
    },
    Op {
        name: "import_benchmarks",
        summary: "Read benchmark report folders (modelpnt's, or GuideLLM 0.9's) into the ledger. \
                  Over MCP, only modelpnt's own reports, by folder name.",
        params: &[must("dirs", Kind::TextList, "Report folders.")],
        powers: &[],
        hints: acts(false, true, false),
    },
    Op {
        name: "list_presets",
        summary: "Saved presets (content IDs).",
        params: &[LIMIT, CURSOR],
        powers: &[],
        hints: LOCAL,
    },
    Op {
        name: "show_preset",
        summary: "A preset's canonical text, by ID, ID prefix or name.",
        params: &[must("preset", TEXT, "ID, ID prefix or name.")],
        powers: &[],
        hints: LOCAL,
    },
    Op {
        name: "add_preset",
        summary: "Add a preset: shared text, or what a deployment would use with some values changed. \
                  Holds no secrets; adding the same text again changes nothing.",
        params: &[
            NAME,
            p("text", TEXT, "A shared preset's text, instead of runtime and set."),
            p("label", TEXT, "A name to find it by."),
            p("runtime", TEXT, "A runtime of the recipe."),
            p(
                "set",
                Kind::TextMap,
                "Engine settings (QW_KV, QW_SPEC, ...), compute.KEY or PROVIDER.KEY.",
            ),
        ],
        powers: &[],
        hints: acts(false, true, false),
    },
    Op {
        name: "plan_experiment",
        summary: "Parse an experiment file's text and list each variant's preset without running it.",
        params: &[EXPERIMENT_TEXT],
        powers: &[],
        hints: LOCAL,
    },
    Op {
        name: "list_experiments",
        summary: "Experiment runs and their rankings.",
        params: &[LIMIT, CURSOR],
        powers: &[],
        hints: LOCAL,
    },
    Op {
        name: "show_experiment",
        summary: "One experiment run: its text, version, ranking and every benchmark row.",
        params: &[RUN_ID],
        powers: &[],
        hints: LOCAL,
    },
    Op {
        name: "list_locations",
        summary: "Data centers with stock for the recipe's GPU.",
        params: &[RECIPE, LIMIT, CURSOR],
        powers: &[],
        hints: REMOTE,
    },
    Op {
        name: "list_instances",
        summary: "Every Pod on the provider account, recorded by modelpnt or not, with its status and price: \
                  what is billing now.",
        params: &[LIMIT, CURSOR],
        powers: &[],
        hints: REMOTE,
    },
    Op {
        name: "list_volumes",
        summary: "Network volumes on the provider.",
        params: &[LIMIT, CURSOR],
        powers: &[],
        hints: REMOTE,
    },
    Op {
        name: "add_volume",
        summary: "Create the recipe's model cache volume. Billed while it exists.",
        params: &[RECIPE, p("data_center", TEXT, "Where to create it."), PROVIDER, CONFIRM],
        powers: &[Power::Deploy],
        hints: acts(false, false, true),
    },
    Op {
        name: "terminate_instance",
        summary: "Terminate a Pod a modelpnt command made for its own work (status lists them as working_pods); \
                  not a deployment, which `terminate` handles. Billing stops.",
        params: &[must("pod_id", Kind::Text, "The Pod's ID."), PROVIDER, CONFIRM],
        powers: &[Power::Lifecycle],
        hints: acts(true, true, true),
    },
    Op {
        name: "remove_volume",
        summary: "Delete a network volume and the model cache on it. Refused while a deployment uses it.",
        params: &[must("volume_id", Kind::Text, "The volume's ID."), PROVIDER, CONFIRM],
        powers: &[Power::Deploy],
        hints: acts(true, true, true),
    },
    Op {
        name: "plan_caches",
        summary: "What cache add would make and cost: each data center's volume, billed every month until \
                  removed, and the one-off CPU Pod that fills it. Spends nothing. (COLD-003)",
        params: &[RECIPE, DATA_CENTERS],
        powers: &[],
        hints: REMOTE,
    },
    Op {
        name: "add_caches",
        summary: "Make a model cache volume in each data center and fill it with a CPU Pod, terminated when \
                  done, so a Pod there starts warm. Each volume bills every month until removed. Show \
                  plan_caches to the person first.",
        params: &[
            RECIPE,
            DATA_CENTERS,
            or(
                "timeout_minutes",
                Kind::Int { min: 5, max: 240 },
                Default::Int(90),
                "Give up on a fill after this long.",
            ),
            CONFIRM,
        ],
        powers: &[Power::Deploy],
        hints: acts(false, true, true),
    },
    Op {
        name: "list_caches",
        summary: "Model cache volumes, each with what it costs a month until removed.",
        params: &[LIMIT, CURSOR],
        powers: &[],
        hints: LOCAL,
    },
    Op {
        name: "remove_cache",
        summary: "Delete a model cache volume, by data center or volume ID. Refused while a deployment uses it.",
        params: &[must("cache", Kind::Text, "Its data center or volume ID."), CONFIRM],
        powers: &[Power::Deploy],
        hints: acts(true, true, true),
    },
    Op {
        name: "diagnose",
        summary: "GPU, driver, memory and volume space inside the container.",
        params: &[NAME],
        powers: &[],
        hints: REMOTE,
    },
    Op {
        name: "show_log",
        summary: "The last lines of the engine log. They can echo prompts sent to the endpoint.",
        params: &[
            NAME,
            or(
                "lines",
                Kind::Int { min: 1, max: 5000 },
                Default::Int(200),
                "How many lines.",
            ),
        ],
        powers: &[Power::Content],
        hints: REMOTE,
    },
    Op {
        name: "install",
        summary: "Register modelpnt with Claude Code, or show how to point a harness or datapnt tool at the \
                  deployment (no secrets in it).",
        params: &[
            NAME,
            must("target", Kind::Choice(install::TARGETS), "Where to install."),
            p(
                "allow",
                Kind::TextList,
                "Powers to grant the MCP server (lifecycle, deploy, bench, content); \
                 the snippet then also gives the ledger allowance to set.",
            ),
            p(
                "deny",
                Kind::TextList,
                "For the MCP targets: powers the server is started without (lifecycle, deploy, bench, or spend for \
                 all three).",
            ),
            or(
                "scope",
                Kind::Choice(install::SCOPES),
                Default::Text("user"),
                "For the MCP targets: register for the person, once for every project (user), or for one project.",
            ),
        ],
        powers: &[],
        hints: LOCAL,
    },
    Op {
        name: "open_tunnel",
        summary: "Open the SSH tunnel to the endpoint for as long as this server runs, first waiting for the Pod's SSH address.",
        params: &[
            NAME,
            or(
                "ssh_timeout_s",
                Kind::Int { min: 0, max: 900 },
                Default::Int(300),
                "Seconds to wait for the Pod's SSH address; 0 to not wait.",
            ),
        ],
        powers: &[],
        hints: acts(false, true, true),
    },
    Op {
        name: "close_tunnel",
        summary: "Close a tunnel this server opened.",
        params: &[NAME],
        powers: &[],
        hints: acts(false, true, false),
    },
    Op {
        name: "wait",
        summary: "Wait until the endpoint lists the model (tunnel must be open).",
        params: &[
            NAME,
            or(
                "timeout_s",
                Kind::Int { min: 1, max: 3600 },
                Default::Int(300),
                "Seconds to wait.",
            ),
        ],
        powers: &[],
        hints: REMOTE,
    },
    Op {
        name: "smoke",
        summary: "Synthetic checks: auth, discovery, streaming, tool calls; images on vision runtimes.",
        params: &[NAME],
        powers: &[],
        hints: REMOTE,
    },
    Op {
        name: "start",
        summary: "Start a stopped Pod. Billing resumes. (IFACE-019)",
        params: &[NAME, CONFIRM],
        powers: &[Power::Lifecycle],
        hints: acts(false, true, true),
    },
    Op {
        name: "stop",
        summary: "Stop the Pod, keeping its volume; interrupts requests.",
        params: &[NAME],
        powers: &[Power::Lifecycle],
        hints: acts(true, true, true),
    },
    Op {
        name: "restart",
        summary: "Restart the container; interrupts requests and the model reloads.",
        params: &[NAME, CONFIRM],
        powers: &[Power::Lifecycle],
        hints: acts(true, false, true),
    },
    Op {
        name: "switch",
        summary: "Replace the container with another runtime of the recipe; interrupts requests and the model \
                  reloads.",
        params: &[NAME, must("runtime", TEXT, "A runtime of the recipe."), CONFIRM],
        powers: &[Power::Lifecycle],
        hints: acts(true, true, true),
    },
    Op {
        name: "plan_deploy",
        summary: "What deploy would create, before anyone confirms it: the preset's text and who added it, \
                  the recipe, GPU, image, data center and price. Spends and saves nothing. (IFACE-022)",
        params: &[
            NAME,
            RECIPE,
            p("runtime", TEXT, "A runtime of the recipe."),
            p("preset", TEXT, "A preset's ID, prefix or name."),
            p("data_center", TEXT, "Where to deploy."),
            p("volume_id", TEXT, "A network volume to attach."),
            PROVIDER,
        ],
        powers: &[],
        hints: LOCAL,
    },
    Op {
        name: "deploy",
        summary: "Create a Pod for a recipe or a preset. Billed from allocation. Show plan_deploy to the person first.",
        params: &[
            NAME,
            RECIPE,
            p("runtime", TEXT, "A runtime of the recipe."),
            p("preset", TEXT, "A preset's ID, prefix or name."),
            p("data_center", TEXT, "Where to deploy."),
            p("volume_id", TEXT, "A network volume to attach."),
            PROVIDER,
            CONFIRM,
        ],
        powers: &[Power::Deploy],
        hints: acts(false, false, true),
    },
    Op {
        name: "terminate",
        summary: "Delete the Pod (the volume stays).",
        params: &[NAME, CONFIRM],
        powers: &[Power::Deploy],
        hints: acts(true, true, true),
    },
    Op {
        name: "fanout",
        summary: "Search locations concurrently for capacity and keep one Pod; or clean up an interrupted search.",
        params: &[
            NAME,
            or(
                "regions",
                Kind::TextList,
                Default::List(&["US", "EUROPE"]),
                "Regions or data centers, most preferred first.",
            ),
            RECIPE,
            p("runtime", TEXT, "A runtime of the recipe."),
            or(
                "interval_s",
                Kind::Int { min: 30, max: 3600 },
                Default::Int(60),
                "Seconds between attempts.",
            ),
            or(
                "cleanup",
                Kind::Bool,
                Default::Bool(false),
                "Release what an interrupted search left instead of searching.",
            ),
            CONFIRM,
        ],
        powers: &[Power::Deploy],
        hints: acts(true, false, true),
    },
    Op {
        name: "run_benchmark",
        summary: "Run a benchmark profile over the open tunnel and record it. The load profiles measure \
                  speed; `tools` scores tool use on modelpnt's fixed task set at temperature 0, recorded as \
                  quality with its task_set, comparable only on the same task_set (modelpnt's own measure). \
                  Holds the billed Pod busy: show the person first.",
        params: &[
            NAME,
            must("profile", Kind::Choice(PROFILES), "The workload."),
            or(
                "seconds",
                Kind::Int { min: 1, max: 900 },
                Default::Int(90),
                "Window per strategy.",
            ),
            p(
                "input_tokens",
                Kind::Int { min: 1, max: 262_144 },
                "Prompt tokens instead of the profile's.",
            ),
            or(
                "reasoning",
                Kind::Choice(REASONING),
                Default::Text("off"),
                "Reasoning effort.",
            ),
            CONFIRM,
        ],
        powers: &[Power::Bench],
        hints: acts(false, false, true),
    },
    Op {
        name: "run_experiment",
        summary: "Run an experiment file's variants on its deployment and rank them; reconfigures the Pod.",
        params: &[EXPERIMENT_TEXT, CONFIRM],
        powers: &[Power::Bench, Power::Lifecycle],
        hints: acts(true, false, true),
    },
    Op {
        name: "rerun_experiment",
        summary: "Run a recorded experiment again from its stored text; reconfigures the Pod.",
        params: &[RUN_ID, CONFIRM],
        powers: &[Power::Bench, Power::Lifecycle],
        hints: acts(true, false, true),
    },
];

pub fn find(name: &str) -> Option<&'static Op> {
    OPS.iter().find(|op| op.name == name)
}

impl Op {
    pub fn param(&self, name: &str) -> Option<&Param> {
        self.params.iter().find(|p| p.name == name)
    }

    /// An argument, or the table's default for it.
    pub fn arg(&self, args: &Value, name: &str) -> Value {
        match args.get(name) {
            Some(v) if !v.is_null() => v.clone(),
            _ => self
                .param(name)
                .and_then(|p| p.default)
                .map_or(Value::Null, Default::json),
        }
    }

    /// Whether a call must say `confirm: true`.
    pub fn needs_confirm(&self) -> bool {
        self.param("confirm").is_some_and(|p| p.required)
    }

    pub fn dry_run(&self, args: &Value) -> bool {
        // A plan answered in place of the spend it describes.
        (self.name == "run_colab" || self.name == "set_runner" || (self.name == "add_worker" && args["create"] == true))
            && args["confirm"] != true
    }

    /// The MCP `tools/list` entry.
    pub fn manifest(&self) -> Value {
        let mut properties = Map::new();
        for param in self.params {
            let mut schema = match param.kind {
                Kind::Text => json!({"type": "string"}),
                Kind::Int { min, max } => json!({"type": "integer", "minimum": min, "maximum": max}),
                Kind::Bool => json!({"type": "boolean"}),
                Kind::Choice(values) => json!({"type": "string", "enum": values}),
                Kind::TextList => json!({"type": "array", "items": {"type": "string"}}),
                Kind::TextMap => json!({"type": "object", "additionalProperties": {"type": "string"}}),
            };
            schema["description"] = json!(param.help);
            if let Some(default) = param.default {
                schema["default"] = default.json();
            }
            properties.insert(param.name.into(), schema);
        }
        let required: Vec<&str> = self.params.iter().filter(|p| p.required).map(|p| p.name).collect();
        let mut description = self.summary.to_string();
        if !self.powers.is_empty() {
            let flags: Vec<String> = self.powers.iter().map(|p| p.flag()).collect();
            let when = if self.name == "run_colab" { " to execute" } else { "" };
            description += &format!(" Needs {}{when}.", flags.join(" and "));
        }
        json!({
            "name": self.name,
            "description": description,
            "inputSchema": {"type": "object", "properties": properties, "required": required,
                            "additionalProperties": false},
            "annotations": {"readOnlyHint": self.hints.read_only, "destructiveHint": self.hints.destructive,
                            "idempotentHint": self.hints.idempotent, "openWorldHint": self.hints.open_world},
        })
    }

    /// Refuse arguments the schema does not allow, saying what would be.
    pub fn check(&self, args: &Value) -> Result<(), String> {
        let Some(args) = args.as_object() else {
            return Err("a tool's arguments are an object".into());
        };
        let names = || self.params.iter().map(|p| p.name).collect::<Vec<_>>().join(", ");
        for (key, value) in args {
            let Some(param) = self.params.iter().find(|p| p.name == key) else {
                let valid = if self.params.is_empty() {
                    "it takes none".to_string()
                } else {
                    format!("valid: {}", names())
                };
                return Err(format!("{} has no argument `{key}`; {valid}", self.name));
            };
            check_value(param, value)?;
        }
        if let Some(missing) = self.params.iter().find(|p| p.required && !args.contains_key(p.name)) {
            return Err(format!("{} needs `{}`: {}", self.name, missing.name, missing.help));
        }
        Ok(())
    }
}

fn check_value(param: &Param, value: &Value) -> Result<(), String> {
    let name = param.name;
    let ok = match param.kind {
        Kind::Text => value.is_string(),
        Kind::Bool => value.is_boolean(),
        Kind::TextList => value.as_array().is_some_and(|items| items.iter().all(Value::is_string)),
        Kind::TextMap => value.as_object().is_some_and(|map| map.values().all(Value::is_string)),
        Kind::Int { min, max } => {
            let Some(n) = value.as_i64() else {
                return Err(format!("`{name}` is a whole number from {min} to {max}"));
            };
            if !(min..=max).contains(&n) {
                return Err(format!("`{name}` must be from {min} to {max}, not {n}"));
            }
            true
        }
        Kind::Choice(values) => {
            if !value.as_str().is_some_and(|v| values.contains(&v)) {
                return Err(format!("`{name}` is one of: {}", values.join(", ")));
            }
            true
        }
    };
    if ok {
        Ok(())
    } else {
        let what = match param.kind {
            Kind::Text => "text",
            Kind::Bool => "true or false",
            Kind::TextList => "a list of text",
            Kind::TextMap => "an object of text values",
            Kind::Int { .. } | Kind::Choice(_) => unreachable!("checked above"),
        };
        Err(format!("`{name}` is {what}"))
    }
}

/// A result as both faces return it: always an object, with nothing empty
/// or null in it; a bare list becomes `items`. MCP sends it, and CLI
/// `--json` prints it. (family convention 6.1, 7.6)
pub fn shape(value: Value) -> Value {
    // A page keeps `items` and `next_cursor` even when empty or null, so a
    // reader can tell an empty page from a result without a list. (A1, A3)
    let page = value.get("items").is_some() && value.get("next_cursor").is_some();
    let mut value = compact(value);
    if page {
        if value.get("items").is_none() {
            value["items"] = json!([]);
        }
        if value.get("next_cursor").is_none() {
            value["next_cursor"] = Value::Null;
        }
    }
    if value.is_object() {
        value
    } else {
        json!({"items": value})
    }
}

/// Remove null fields and empty lists and objects, all the way down, so a
/// result carries only what it says. (family convention 7.6)
pub fn compact(value: Value) -> Value {
    match value {
        Value::Object(map) => Value::Object(
            map.into_iter()
                .map(|(k, v)| (k, compact(v)))
                .filter(|(_, v)| !is_empty(v))
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.into_iter().map(compact).collect()),
        other => other,
    }
}

fn is_empty(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Array(items) => items.is_empty(),
        Value::Object(map) => map.is_empty(),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_unique_and_every_schema_closes() {
        let mut names: Vec<&str> = OPS.iter().map(|op| op.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), OPS.len());
        for op in OPS {
            assert_eq!(
                op.manifest()["inputSchema"]["additionalProperties"],
                false,
                "{}",
                op.name
            );
        }
    }

    #[test]
    fn hints_agree_with_what_an_operation_does() {
        for op in OPS {
            let h = op.hints;
            // A read-only operation cannot be destructive, and anything
            // that needs a power other than content changes something.
            assert!(!(h.read_only && h.destructive), "{}", op.name);
            let acts = op.powers.iter().any(|p| *p != Power::Content);
            assert!(!(acts && h.read_only), "{}", op.name);
        }
        assert!(find("terminate").unwrap().hints.destructive);
        assert!(find("show_log").unwrap().powers.contains(&Power::Content));
    }

    #[test]
    fn arguments_are_checked_not_clamped() {
        let logs = find("show_log").unwrap();
        assert!(logs.check(&json!({"lines": 200})).is_ok());
        assert!(logs.check(&json!({"lines": 9000})).unwrap_err().contains("1 to 5000"));
        assert!(logs.check(&json!({"lines": "many"})).is_err());
        assert!(
            logs.check(&json!({"tail": 5}))
                .unwrap_err()
                .contains("valid: name, lines")
        );
        let bench = find("run_benchmark").unwrap();
        assert!(bench.check(&json!({})).unwrap_err().contains("needs `profile`"));
        assert!(bench.check(&json!({"profile": "huge"})).unwrap_err().contains("short"));
        assert!(find("fanout").unwrap().check(&json!({"regions": [1]})).is_err());
    }

    /// The verbs every datapnt tool shares, each meaning one thing: the
    /// family convention's list (2.3), word for word. (IFACE-002)
    const SHARED: &[&str] = &[
        "list", "show", "add", "edit", "remove", "set", "run", "plan", "check", "search", "apply", "revert", "send",
    ];
    /// modelpnt's own domain verbs: none says a shared verb another way.
    const DOMAIN: &[&str] = &[
        "balance",
        "quota",
        "cancel",
        "import",
        "rerun",
        "open",
        "close",
        "status",
        "deploy",
        "adopt",
        "start",
        "stop",
        "restart",
        "switch",
        "terminate",
        "tunnel",
        "wait",
        "smoke",
        "fanout",
        "diagnose",
        "install",
        // Bring a task's artifacts to this machine.
        "pull",
    ];
    /// Words that would say a shared verb's meaning another way.
    const SYNONYMS: &[&str] = &[
        "get", "describe", "view", "read", "fetch", "query", "ls", "find", "lookup", "create", "new", "make", "put",
        "insert", "save", "delete", "del", "rm", "destroy", "drop", "erase", "purge", "ingest", "load", "exec",
        "execute", "launch", "preview", "dry", "bench",
    ];

    /// Every operation is `verb_noun` with a shared verb, or a domain verb
    /// alone or with its noun; no domain verb is a synonym of a shared one,
    /// and each shared verb keeps its meaning. (IFACE-002)
    #[test]
    fn operations_are_named_by_shared_and_domain_verbs() {
        assert!(SHARED.iter().all(|v| !DOMAIN.contains(v) && !SYNONYMS.contains(v)));
        assert!(DOMAIN.iter().all(|v| !SYNONYMS.contains(v)));
        for op in OPS {
            let words: Vec<&str> = op.name.split('_').collect();
            assert!(words.len() <= 2, "{}: verb_noun at most", op.name);
            let verb = words[0];
            assert!(
                DOMAIN.contains(&verb) || (SHARED.contains(&verb) && words.len() == 2),
                "{}: `{verb}` is neither a shared verb with a noun nor a domain verb",
                op.name
            );
            for word in &words {
                assert!(
                    !SYNONYMS.contains(word),
                    "{}: `{word}` is a synonym of a shared verb",
                    op.name
                );
            }
            let has = |name: &str| op.param(name).is_some();
            match verb {
                // A list pages, and asks for no power.
                "list" => assert!(
                    has("limit") && has("cursor") && op.powers.is_empty() && op.hints.read_only,
                    "{}",
                    op.name
                ),
                // A plan spends and changes nothing.
                "plan" => assert!(
                    !op.needs_confirm() && op.powers.is_empty() && op.hints.read_only,
                    "{}",
                    op.name
                ),
                // A show reads one thing; a remove destroys one, once confirmed.
                "show" => assert!(!op.needs_confirm() && !op.hints.destructive, "{}", op.name),
                "remove" => assert!(op.needs_confirm() && op.hints.destructive, "{}", op.name),
                "add" => assert!(!op.hints.destructive && !op.hints.read_only, "{}", op.name),
                "search" => assert!(op.hints.read_only && op.powers.is_empty(), "{}", op.name),
                _ => {}
            }
        }
    }

    /// A parameter that is a length of time ends in its unit, as
    /// `timeout_s` and `interval_s` do. (IFACE-002)
    #[test]
    fn durations_name_their_unit() {
        const TIME: &[&str] = &[
            "timeout", "interval", "wait", "delay", "duration", "window", "ttl", "age",
        ];
        const UNITS: &[&str] = &["s", "ms", "minutes", "hours", "days"];
        let mut seen = Vec::new();
        for op in OPS {
            for param in op.params {
                let words: Vec<&str> = param.name.split('_').collect();
                if words.iter().any(|w| TIME.contains(w)) {
                    assert!(
                        UNITS.contains(words.last().unwrap()) && matches!(param.kind, Kind::Int { .. }),
                        "{}.{} is a length of time without its unit",
                        op.name,
                        param.name
                    );
                    seen.push(param.name);
                }
            }
        }
        for name in ["timeout_s", "interval_s", "ssh_timeout_s", "timeout_minutes"] {
            assert!(seen.contains(&name), "{name}");
        }
    }

    #[test]
    fn compact_drops_nothing_that_says_something() {
        let v = compact(json!({"a": null, "b": [], "c": {"d": null}, "e": 0, "f": false, "g": ""}));
        assert_eq!(v, json!({"e": 0, "f": false, "g": ""}));
    }
}

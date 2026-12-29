use std::{
    collections::BTreeMap,
    fs,
    io::{self, IsTerminal, Write},
    path::PathBuf,
    process::ExitCode,
    sync::OnceLock,
};

use anyhow::{Context, Result, bail};
use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};
use serde_json::{Value, json};

mod config_cli;
mod task_cli;

use modelpnt::{
    dispatch, fanout, folders, install,
    ledger::Ledger,
    mcp::{self, Powers},
    ops::{DEFAULT_NAME, DEFAULT_RECIPE, Ops},
    recipe, secrets,
    settings::Settings,
    table::Power,
    tui, tunnel,
};

/// `modelpnt 0.1.0-alpha (abc1234 2026-12-12)`: the version, then the
/// commit and its date from build.rs.
const VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), " (", env!("MODELPNT_BUILD"), ")");

#[derive(Parser)]
#[command(
    version = VERSION,
    about = "Private model endpoints on rented GPUs: deploy, watch, tunnel, benchmark and experiment."
)]
struct Args {
    /// The ledger (default: modelpnt.sqlite3 in the per-user data folder).
    #[arg(long, global = true)]
    db: Option<PathBuf>,
    /// A dotenv file with RUNPOD_API_KEY, QW_API_KEY, SSH_KEY_PATH, ...
    #[arg(long, global = true)]
    env_file: Option<PathBuf>,
    /// A recipe by name or path, instead of the one a deployment records.
    #[arg(long, global = true)]
    recipe: Option<String>,
    /// Print the JSON the MCP tool returns instead of text.
    #[arg(long, global = true)]
    json: bool,
    #[command(subcommand)]
    command: Option<Command>,
}

/// The CLI, with every operation's summary and argument help taken from the
/// operation table, so `--help`, `tools` and the MCP manifest say one thing.
/// (IFACE-001, IFACE-016)
fn cli() -> clap::Command {
    let mut cli = Args::command();
    for op in modelpnt::table::OPS {
        if modelpnt::table::MCP_ONLY.contains(&op.name) {
            continue;
        }
        cli = at(cli, &cli_path(op.name), &|mut sub: clap::Command| {
            sub = sub.about(op.summary);
            // In place: mut_arg would move the argument, reordering positionals.
            sub.mut_args(|arg| match op.params.iter().find(|p| arg.get_id() == p.name) {
                Some(param) if param.name == "code" => {
                    arg.help("Python source text, or - to read stdin. Never include secrets.")
                }
                Some(param) => arg.help(param.help),
                None if arg.get_id() == "yes" => arg.help("Confirm: this spends money or cannot be undone."),
                None => arg,
            })
        });
    }
    cli
}

/// Change the subcommand at `path`.
fn at(cli: clap::Command, path: &[String], change: &dyn Fn(clap::Command) -> clap::Command) -> clap::Command {
    match path.split_first() {
        None => change(cli),
        Some((first, rest)) => cli.mut_subcommand(first, |sub| at(sub, rest, change)),
    }
}

/// Whether the person is at a terminal. Debug builds alone let a test
/// answer as if at one, so the commands that ask are driven end to end; a
/// release binary compiles this out. (IFACE-023)
fn at_terminal() -> bool {
    let at_terminal = io::stdin().is_terminal() && io::stderr().is_terminal();
    #[cfg(debug_assertions)]
    let at_terminal = at_terminal || std::env::var_os("MODELPNT_TEST_TERMINAL").is_some();
    at_terminal
}

/// Ask a yes-or-no question at a terminal; anywhere else the answer is no.
fn ask_yes(question: &str) -> Result<bool> {
    ask_yes_at(at_terminal(), &mut io::stdin().lock(), &mut io::stderr(), question)
}

/// `ask_yes` with its terminal check, input and output given, so the
/// question is tested without a terminal. Off a terminal nothing is asked
/// or read. (IFACE-023)
fn ask_yes_at(at_terminal: bool, input: &mut dyn io::BufRead, output: &mut dyn Write, question: &str) -> Result<bool> {
    if !at_terminal {
        return Ok(false);
    }
    write!(output, "{question} [y/N] ")?;
    output.flush()?;
    let mut answer = String::new();
    input.read_line(&mut answer)?;
    Ok(matches!(answer.trim(), "y" | "Y" | "yes" | "Yes"))
}

/// Open the viewer, which needs a terminal: off one it says so and points
/// at the text overview. (IFACE-014)
fn view(ledger: &Ledger, on_terminal: bool) -> Result<()> {
    if !on_terminal {
        bail!("view needs a terminal; `modelpnt status` gives the overview as text");
    }
    tui::run(ledger)
}

/// MCP `verb_noun` is CLI `noun verb`; a domain verb is the same word on
/// both faces. (IFACE-002)
fn cli_path(op: &str) -> Vec<String> {
    const DOMAIN: &[&str] = &[
        "balance",
        "status",
        "adopt",
        "deploy",
        "start",
        "stop",
        "restart",
        "switch",
        "terminate",
        "diagnose",
        "wait",
        "smoke",
        "fanout",
        "install",
    ];
    if DOMAIN.contains(&op) {
        return vec![op.to_string()];
    }
    // A deploy's plan is `deploy` without --yes on the CLI. (IFACE-022)
    if op == "plan_deploy" {
        return vec!["deploy".to_string()];
    }
    // A tool acting on a set takes the plural; the command keeps the
    // singular noun, as `benchmark list` is list_benchmarks. (A13)
    let (verb, noun) = op.split_once('_').unwrap_or((op, ""));
    let noun = match noun {
        "batches" => "batch",
        noun => noun.strip_suffix('s').unwrap_or(noun),
    };
    vec![noun.to_string(), verb.to_string()]
}

/// The deployment a command acts on. (family convention 3.1: target after
/// the verb)
#[derive(clap::Args)]
struct Target {
    /// Deployment name.
    #[arg(default_value = DEFAULT_NAME)]
    name: String,
}

/// Paging, as on every list. (family convention 7.9)
#[derive(clap::Args)]
struct Page {
    /// Page size.
    #[arg(long, default_value_t = 50)]
    limit: u32,
    /// The last page's next_cursor.
    #[arg(long)]
    cursor: Option<String>,
}

impl Page {
    fn args(&self) -> Value {
        json!({"limit": self.limit, "cursor": self.cursor})
    }
}

/// An experiment, from a file or as text.
#[derive(clap::Args)]
struct ExperimentText {
    /// The experiment file.
    #[arg(required_unless_present = "text")]
    file: Option<PathBuf>,
    /// The experiment's text instead of a file.
    #[arg(long, conflicts_with = "file")]
    text: Option<String>,
}

impl ExperimentText {
    fn read(&self) -> Result<String> {
        match (&self.text, &self.file) {
            (Some(text), _) => Ok(text.clone()),
            (None, Some(file)) => fs::read_to_string(file).with_context(|| format!("cannot read {}", file.display())),
            (None, None) => bail!("give an experiment file or --text"),
        }
    }
}

// CLI `noun verb` is MCP `verb_noun`; a domain verb with no noun is the
// same word on both faces. (IFACE-002)
#[derive(Subcommand)]
enum Command {
    /// Inspect or set the persistent MCP compute allowance in US cents.
    Budget {
        /// Total allocation for this ledger, including previous reservations.
        #[arg(long, requires = "hourly_cents")]
        cap_cents: Option<i64>,
        /// Maximum hourly compute rate to reserve through the stop time.
        #[arg(long, requires = "cap_cents")]
        hourly_cents: Option<i64>,
    },
    /// Inspect the Runpod account balance.
    Balance,
    /// Plan, run and monitor private Google Cloud CPU builds.
    #[command(subcommand)]
    Build(BuildCommand),
    /// Plan, manage and monitor Cloud Run GPU jobs.
    #[command(subcommand)]
    Job(JobCommand),
    /// Manage Colab runtimes and Python jobs.
    #[command(subcommand)]
    Colab(ColabCommand),
    /// Keep one Colab A100 runtime for a bounded time and queue runs on it.
    #[command(subcommand)]
    Session(SessionCommand),
    /// Run a batch recipe on a RunPod Pod that ends itself; the recipe is --recipe.
    #[command(subcommand)]
    Batch(BatchCommand),
    /// Keep one batch recipe prepared on a RunPod Pod and queue jobs on it; the recipe is --recipe.
    #[command(subcommand)]
    Podsession(PodSessionCommand),
    /// Hold one private TRELLIS worker connection in this foreground process.
    Controller {
        /// The running TRELLIS worker session in this ledger.
        #[arg(long)]
        session_id: String,
        /// End the local controller after this many seconds without a job operation.
        #[arg(long, default_value_t = 180)]
        idle_s: u64,
        /// Signal the local owner to exit without stopping the Pod.
        #[arg(long)]
        stop: bool,
    },
    /// Run, read, wait for and pull jobs on a RunPod session.
    #[command(subcommand)]
    Podjob(PodJobCommand),
    /// Stage a batch recipe's pinned Hugging Face files in its bucket; the recipe is --recipe.
    #[command(subcommand)]
    Input(InputCommand),
    /// Run batch recipes as one chain, each step's product the next step's input.
    #[command(subcommand)]
    Pipeline(PipelineCommand),
    /// Register source trees and what of each may be uploaded to a worker.
    #[command(subcommand)]
    Workspace(task_cli::WorkspaceCommand),
    /// Record, inspect, start and stop task worker VMs.
    #[command(subcommand)]
    Worker(task_cli::WorkerCommand),
    /// Move an exec host onto this build's runner, between tasks.
    #[command(subcommand)]
    Runner(task_cli::RunnerCommand),
    /// Plan, queue, watch and cancel tasks on a worker; the recipe is --recipe.
    #[command(subcommand)]
    Task(task_cli::TaskCommand),
    /// List and download what a task produced.
    #[command(subcommand)]
    Artifact(task_cli::ArtifactCommand),
    /// Inspect Google Cloud resources.
    #[command(name = "google", subcommand)]
    GoogleCloud(GoogleCommand),
    /// Open the viewer (the default on a terminal).
    View,
    /// An overview from the ledger, with no provider call.
    Status,
    /// Look for problems in the ledger, the per-user config and the recipes. Exit 1 on any.
    // CLI only: its findings name config files, key sources and which keys
    // are unreadable, machine setup an agent does not receive. (IFACE-012)
    Check,
    /// The operations an agent can call, with the powers each needs.
    Tools,
    /// Serve MCP on stdio for an agent harness.
    Mcp {
        /// Accepted; lifecycle is on unless denied.
        #[arg(long)]
        allow_lifecycle: bool,
        /// Accepted; deploy is on unless denied.
        #[arg(long)]
        allow_deploy: bool,
        /// Accepted; bench is on unless denied.
        #[arg(long)]
        allow_bench: bool,
        /// Allow content: engine logs, which can echo prompts. Also needs
        /// `config set ledger --allow content`.
        #[arg(long)]
        allow_content: bool,
        /// Deny start, stop, restart and switch.
        #[arg(long)]
        deny_lifecycle: bool,
        /// Deny deploy, fanout, terminate and volume add (they spend money).
        #[arg(long)]
        deny_deploy: bool,
        /// Deny benchmark runs and experiments.
        #[arg(long)]
        deny_bench: bool,
        /// Deny lifecycle, deploy and bench: everything that spends.
        #[arg(long)]
        deny_spend: bool,
    },
    /// Create a Pod from a recipe or a preset. Billed from allocation: needs --yes.
    Deploy {
        #[command(flatten)]
        target: Target,
        /// Create it. Without --yes, deploy shows what it would create.
        #[arg(long)]
        yes: bool,
        #[arg(long)]
        runtime: Option<String>,
        /// A preset's ID, prefix, name or file to deploy exactly.
        #[arg(long)]
        preset: Option<String>,
        #[arg(long)]
        data_center: Option<String>,
        #[arg(long)]
        volume_id: Option<String>,
        /// runpod, or google for Google Cloud.
        #[arg(long, default_value = "runpod", value_parser = clap::builder::PossibleValuesParser::new(modelpnt::provider::NAMES))]
        provider: String,
    },
    /// Record an existing Pod as a deployment.
    Adopt {
        #[command(flatten)]
        target: Target,
        #[arg(long)]
        resource_id: String,
    },
    /// Start a stopped Pod; billing resumes. Needs --yes.
    Start {
        #[command(flatten)]
        target: Target,
        #[arg(long, required = true)]
        yes: bool,
    },
    /// Stop the Pod, keeping its volume.
    Stop(Target),
    /// Restart the container (interrupts a serving model). Asks at a terminal; --yes elsewhere.
    Restart {
        #[command(flatten)]
        target: Target,
        #[arg(long)]
        yes: bool,
    },
    /// Delete the Pod; its volume stays. Needs --yes.
    Terminate {
        #[command(flatten)]
        target: Target,
        #[arg(long, required = true)]
        yes: bool,
    },
    /// Replace the container with another runtime (interrupts requests).
    Switch {
        #[command(flatten)]
        target: Target,
        #[arg(long)]
        runtime: String,
        /// Confirm: interrupts a serving model. Asked at a terminal.
        #[arg(long)]
        yes: bool,
    },
    /// GPU, driver, memory and volume space inside the container.
    Diagnose(Target),
    /// Wait for the endpoint to list the model (the tunnel must be open).
    Wait {
        #[command(flatten)]
        target: Target,
        #[arg(long, default_value_t = 300)]
        timeout_s: u64,
    },
    /// Synthetic checks: auth, discovery, streaming, tool calls, images.
    Smoke(Target),
    /// Search locations concurrently for one Pod. Billed from allocation: needs --yes.
    Fanout {
        #[command(flatten)]
        target: Target,
        #[arg(long, required = true)]
        yes: bool,
        #[arg(long, num_args = 1.., default_values_t = ["US".to_string(), "EUROPE".to_string()])]
        regions: Vec<String>,
        #[arg(long)]
        runtime: Option<String>,
        #[arg(long, default_value_t = 60)]
        interval_s: u64,
        /// Release what an interrupted search left instead of searching.
        #[arg(long)]
        cleanup: bool,
    },
    /// Deployments: list, or show one with the provider's current state.
    #[command(subcommand)]
    Deployment(DeploymentCommand),
    /// The recipes: pinned checkpoints, runtimes and compute.
    #[command(subcommand)]
    Recipe(RecipeCommand),
    /// Recent actions from the ledger.
    #[command(subcommand)]
    Event(EventCommand),
    /// The engine log.
    #[command(subcommand)]
    Log(LogCommand),
    /// The SSH tunnel to the endpoint.
    #[command(subcommand)]
    Tunnel(TunnelCommand),
    /// Network volumes.
    #[command(subcommand)]
    Volume(VolumeCommand),
    /// Model caches filled in advance, so a Pod in that data center starts warm.
    #[command(subcommand)]
    Cache(CacheCommand),
    /// Data centers and their stock for the recipe's GPU.
    #[command(subcommand)]
    Location(ListOnly),
    /// Every Pod on the provider account: what is billing now.
    #[command(subcommand)]
    Instance(InstanceCommand),
    /// Load benchmarks with the built-in generator.
    #[command(subcommand)]
    Benchmark(BenchmarkCommand),
    /// Saved serving setups: portable, content-addressed, no secrets.
    #[command(subcommand)]
    Preset(PresetCommand),
    /// Try presets and rank them.
    #[command(subcommand)]
    Experiment(ExperimentCommand),
    /// How to use a deployment from a harness or datapnt tool.
    Install {
        /// Where to install.
        #[arg(value_parser = clap::builder::PossibleValuesParser::new(install::TARGETS))]
        target: String,
        #[command(flatten)]
        deployment: Target,
        // The older spelling of the launch flags, still accepted. (A21)
        #[arg(long, hide = true, value_delimiter = ',', value_parser = clap::builder::PossibleValuesParser::new(Power::WORDS))]
        allow: Vec<String>,
        /// Launch flag, passed through: lifecycle is on already.
        #[arg(long)]
        allow_lifecycle: bool,
        /// Launch flag, passed through: deploy is on already.
        #[arg(long)]
        allow_deploy: bool,
        /// Launch flag, passed through: bench is on already.
        #[arg(long)]
        allow_bench: bool,
        /// Launch flag: let the server read content. The ledger's allowance is
        /// your own line at a terminal, which install prints.
        #[arg(long)]
        allow_content: bool,
        /// Launch flag: deny start, stop, restart and switch.
        #[arg(long)]
        deny_lifecycle: bool,
        /// Launch flag: deny deploy, fanout, terminate and volumes.
        #[arg(long)]
        deny_deploy: bool,
        /// Launch flag: deny benchmarks and experiments.
        #[arg(long)]
        deny_bench: bool,
        /// Launch flag: deny everything that spends.
        #[arg(long)]
        deny_spend: bool,
        /// Show what install would do and change nothing.
        #[arg(long)]
        print: bool,
        /// filepnt only: run its setup line; refused until modelpnt has a
        /// file holding only the endpoint key.
        #[arg(long)]
        run: bool,
        /// mcp-claude-code: replace a different modelpnt registration at this
        /// scope.
        #[arg(long)]
        replace: bool,
        /// Name the --env-file in an MCP server's launch, putting the path of
        /// your keys file in the agent host's config. At a terminal only.
        #[arg(long)]
        with_env_file: bool,
        /// For the MCP targets: register for the person, once for every
        /// project (user), or for one project.
        #[arg(long, default_value = "user", value_parser = clap::builder::PossibleValuesParser::new(install::SCOPES))]
        scope: String,
    },
    /// Start OpenCode against the private endpoint.
    // CLI only: it starts an interactive program in the person's terminal
    // with the endpoint key in its environment; an agent starting a child
    // process that holds the key would be handing the key on. (SAFE-003)
    Opencode {
        /// Deployment name.
        #[arg(long, default_value = DEFAULT_NAME)]
        name: String,
        /// A runtime of the recipe, instead of the deployment's.
        #[arg(long)]
        runtime: Option<String>,
        /// Passed on to OpenCode.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Secrets in the OS credential store: list, set, remove, import.
    #[command(subcommand)]
    Secret(SecretCommand),
    /// Per-user machine setup: how keys are named, defaults, agent powers per ledger.
    #[command(subcommand)]
    Config(config_cli::ConfigCommand),
}

#[derive(clap::Args)]
struct BuildSpec {
    name: String,
    #[arg(long)]
    region: String,
    #[arg(long)]
    source_bucket: String,
    #[arg(long)]
    source_object: String,
    #[arg(long)]
    source_generation: String,
    #[arg(long)]
    source_sha256: String,
    #[arg(long)]
    identity: String,
    #[arg(long)]
    artifacts: Option<String>,
    #[arg(long)]
    entrypoint: Option<String>,
    #[arg(long)]
    image: String,
    #[arg(long)]
    args: String,
    #[arg(long, default_value_t = 1200)]
    timeout_s: u64,
    #[arg(long, default_value = "e2-standard-2", value_parser = clap::builder::PossibleValuesParser::new(modelpnt::table::BUILD_MACHINES))]
    machine: String,
}

impl BuildSpec {
    fn arguments(self) -> Value {
        let mut args = json!({"name":self.name, "region":self.region, "source_bucket":self.source_bucket,
            "source_object":self.source_object, "source_generation":self.source_generation,
            "source_sha256":self.source_sha256, "identity":self.identity,
            "image":self.image, "args":self.args, "timeout_s":self.timeout_s, "machine":self.machine});
        if let Some(files) = self.artifacts {
            args["artifacts"] = json!(files);
        }
        if let Some(entrypoint) = self.entrypoint {
            args["entrypoint"] = json!(entrypoint);
        }
        args
    }
}

#[derive(clap::Args)]
struct BuildTarget {
    build_id: String,
    #[arg(long)]
    region: String,
}

impl BuildTarget {
    fn arguments(self) -> Value {
        json!({"build_id":self.build_id, "region":self.region})
    }
}

#[derive(Subcommand)]
enum BuildCommand {
    Plan(BuildSpec),
    Run {
        #[command(flatten)]
        spec: BuildSpec,
        #[arg(long)]
        yes: bool,
    },
    Show(BuildTarget),
    List {
        #[arg(long)]
        region: String,
        #[command(flatten)]
        page: Page,
    },
    Cancel {
        #[command(flatten)]
        target: BuildTarget,
        #[arg(long)]
        yes: bool,
    },
}

impl BuildCommand {
    fn arguments(self) -> (&'static str, Value) {
        match self {
            Self::Plan(spec) => ("plan_build", spec.arguments()),
            Self::Run { spec, yes } => {
                let mut args = spec.arguments();
                args["confirm"] = json!(yes);
                ("run_build", args)
            }
            Self::Show(target) => ("show_build", target.arguments()),
            Self::List { region, page } => {
                let mut args = page.args();
                args["region"] = json!(region);
                ("list_builds", args)
            }
            Self::Cancel { target, yes } => {
                let mut args = target.arguments();
                args["confirm"] = json!(yes);
                ("cancel_build", args)
            }
        }
    }
}

#[derive(clap::Args)]
struct JobTarget {
    name: String,
    #[arg(long)]
    region: String,
}

impl JobTarget {
    fn args(self) -> Value {
        json!({"name": self.name, "region": self.region})
    }
}

#[derive(clap::Args)]
struct JobSpec {
    #[command(flatten)]
    target: JobTarget,
    #[arg(long)]
    image: String,
    #[arg(long)]
    identity: String,
    #[arg(long)]
    inputs: String,
    #[arg(long)]
    outputs: String,
    #[arg(long)]
    worker_sha256: String,
    #[arg(long)]
    payload_sha256: String,
}

impl JobSpec {
    fn args(self) -> Value {
        json!({"name": self.target.name, "region": self.target.region,
            "image": self.image, "identity": self.identity, "inputs": self.inputs,
            "outputs": self.outputs, "worker_sha256": self.worker_sha256,
            "payload_sha256": self.payload_sha256})
    }
}

#[derive(Subcommand)]
enum JobCommand {
    Plan(JobSpec),
    Add {
        #[command(flatten)]
        spec: JobSpec,
        #[arg(long)]
        yes: bool,
    },
    Run {
        #[command(flatten)]
        target: JobTarget,
        #[arg(long)]
        yes: bool,
    },
    Show {
        #[command(flatten)]
        target: JobTarget,
        #[arg(long)]
        execution: Option<String>,
    },
    List {
        #[arg(long)]
        region: String,
        #[command(flatten)]
        page: Page,
    },
    Cancel {
        #[command(flatten)]
        target: JobTarget,
        #[arg(long)]
        execution: String,
        #[arg(long)]
        yes: bool,
    },
    Remove {
        #[command(flatten)]
        target: JobTarget,
        #[arg(long)]
        yes: bool,
    },
}

impl JobCommand {
    fn arguments(self) -> (&'static str, Value) {
        let confirmed = |mut args: Value, yes: bool| {
            args["confirm"] = json!(yes);
            args
        };
        match self {
            Self::Plan(spec) => ("plan_job", spec.args()),
            Self::Add { spec, yes } => ("add_job", confirmed(spec.args(), yes)),
            Self::Run { target, yes } => ("run_job", confirmed(target.args(), yes)),
            Self::Show { target, execution } => {
                let mut args = target.args();
                if let Some(name) = execution {
                    args["execution"] = json!(name);
                }
                ("show_job", args)
            }
            Self::List { region, page } => {
                let mut args = page.args();
                args["region"] = json!(region);
                ("list_jobs", args)
            }
            Self::Cancel { target, execution, yes } => {
                let mut args = target.args();
                args["execution"] = json!(execution);
                ("cancel_job", confirmed(args, yes))
            }
            Self::Remove { target, yes } => ("remove_job", confirmed(target.args(), yes)),
        }
    }
}

#[derive(Subcommand)]
enum GoogleCommand {
    Quota {
        #[arg(long)]
        region: Option<String>,
    },
}

#[derive(Subcommand)]
enum ColabCommand {
    Status {
        #[arg(long)]
        project: Option<String>,
    },
    Run {
        #[arg(long)]
        project: Option<String>,
        #[arg(long, conflicts_with = "code_file")]
        code: Option<String>,
        /// Read trusted Python source from this local file.
        #[arg(long)]
        code_file: Option<PathBuf>,
        #[arg(long, value_parser = clap::builder::PossibleValuesParser::new(modelpnt::table::COLAB_ACCELERATORS))]
        accelerator: Option<String>,
        #[arg(long)]
        highmem: bool,
        #[arg(long)]
        detach: bool,
        #[arg(long)]
        max_run_s: Option<i64>,
        #[arg(long)]
        bucket: Option<String>,
        #[arg(long)]
        prefix: Option<String>,
        #[arg(long)]
        session_id: Option<String>,
        #[arg(long)]
        renew: bool,
        #[arg(long)]
        vram_gb: Option<i64>,
        #[arg(long)]
        exclusive: bool,
        #[arg(long = "input", num_args = 1..)]
        inputs: Vec<String>,
        #[arg(long)]
        cache_prefix: Option<String>,
        #[arg(long)]
        yes: bool,
    },
    Show {
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        colab_id: String,
        #[arg(long, default_value_t = 2000)]
        log_bytes: i64,
        #[arg(long)]
        output: Option<String>,
        #[arg(long)]
        upload: bool,
    },
    List(Page),
    Stop {
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        runtime: String,
        #[arg(long)]
        yes: bool,
    },
}

impl ColabCommand {
    /// `recipe` is the global `--recipe`: for `run`, a batch recipe's file.
    fn arguments(self, recipe: Option<&str>) -> Result<(&'static str, Value)> {
        Ok(match self {
            Self::Status { project } => ("status_colab", modelpnt::table::compact(json!({"project":project}))),
            Self::Stop { project, runtime, yes } => (
                "stop_colab",
                modelpnt::table::compact(json!({"project":project, "runtime":runtime, "confirm":yes})),
            ),
            Self::List(page) => ("list_colabs", page.args()),
            Self::Show {
                project,
                colab_id,
                log_bytes,
                output,
                upload,
            } => (
                "show_colab",
                modelpnt::table::compact(json!({"project":project, "colab_id":colab_id, "log_bytes":log_bytes,
                    "output":output, "upload":upload})),
            ),
            Self::Run {
                project,
                code,
                code_file,
                accelerator,
                highmem,
                detach,
                max_run_s,
                bucket,
                prefix,
                session_id,
                renew,
                vram_gb,
                exclusive,
                inputs,
                cache_prefix,
                yes,
            } => {
                // Paths and stdin belong to the CLI. MCP only receives source text.
                let code = match (code, code_file, recipe) {
                    (Some(code), None, None) if code == "-" => {
                        Some(io::read_to_string(io::stdin().lock()).context("cannot read Python source from stdin")?)
                    }
                    (Some(code), None, None) => Some(code),
                    (None, Some(path), None) => {
                        Some(fs::read_to_string(path).context("cannot read Python source file")?)
                    }
                    (None, None, Some(_)) => None,
                    _ => bail!("give one of --code, --code-file or a batch --recipe"),
                };
                (
                    "run_colab",
                    modelpnt::table::compact(
                        json!({"project":project, "code":code, "recipe":recipe, "accelerator":accelerator,
                        "highmem":highmem, "detach":detach, "max_run_s":max_run_s, "bucket":bucket,
                        "prefix":prefix, "session_id":session_id, "renew":renew, "vram_gb":vram_gb, "exclusive":exclusive,
                        "inputs":inputs, "cache_prefix":cache_prefix,
                        "confirm":yes}),
                    ),
                )
            }
        })
    }
}

/// A RunPod batch run: where its files live, how long it may exist, and
/// on what.
#[derive(clap::Args)]
struct BatchSpec {
    #[arg(long)]
    local_dir: Option<String>,
    #[arg(long)]
    expect_hourly: Option<String>,
    #[arg(long)]
    bucket: Option<String>,
    #[arg(long)]
    prefix: Option<String>,
    #[arg(long)]
    max_run_s: i64,
    #[arg(long)]
    gpu: Option<String>,
    #[arg(long)]
    secure: bool,
    #[arg(long)]
    countries: Option<String>,
}

impl BatchSpec {
    fn args(self, recipe: Option<&str>) -> Value {
        modelpnt::table::compact(
            json!({"local_dir": self.local_dir, "expect_hourly": self.expect_hourly,"recipe": recipe, "bucket": self.bucket, "prefix": self.prefix,
            "max_run_s": self.max_run_s, "gpu": self.gpu, "secure": self.secure, "countries": self.countries}),
        )
    }
}

/// What a Colab session is, for its plan and its start.
#[derive(clap::Args)]
struct SessionSpec {
    #[arg(long, value_parser = clap::builder::PossibleValuesParser::new(modelpnt::table::SESSION_ACCELERATORS))]
    accelerator: Option<String>,
    #[arg(long)]
    max_life_s: Option<i64>,
    #[arg(long)]
    idle_s: Option<i64>,
    #[arg(long)]
    slots: Option<i64>,
    #[arg(long, default_value_t = modelpnt::colab_sessions::GRACE_S)]
    first_job_grace_s: i64,
    #[arg(long)]
    highmem: bool,
    #[arg(long)]
    purpose: Option<String>,
}

impl SessionSpec {
    fn args(self) -> Value {
        modelpnt::table::compact(json!({"max_life_s": self.max_life_s, "idle_s": self.idle_s,
            "slots": self.slots, "first_job_grace_s": self.first_job_grace_s,
            "highmem": self.highmem, "purpose": self.purpose, "accelerator": self.accelerator}))
    }
}

#[derive(Subcommand)]
enum SessionCommand {
    Plan(SessionSpec),
    Start {
        #[arg(long)]
        project: Option<String>,
        #[command(flatten)]
        spec: SessionSpec,
        #[arg(long)]
        yes: bool,
    },
    Show {
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        session_id: String,
        #[arg(long)]
        upload: bool,
    },
    List(Page),
    Stop {
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        session_id: String,
        #[arg(long)]
        yes: bool,
    },
}

impl SessionCommand {
    fn arguments(self) -> (&'static str, Value) {
        match self {
            Self::Plan(spec) => ("plan_session", spec.args()),
            Self::Start { project, spec, yes } => {
                let mut args = spec.args();
                if let Some(project) = project {
                    args["project"] = json!(project);
                }
                args["confirm"] = json!(yes);
                ("start_session", args)
            }
            Self::Show {
                project,
                session_id,
                upload,
            } => (
                "show_session",
                modelpnt::table::compact(json!({"project": project, "session_id": session_id, "upload": upload})),
            ),
            Self::List(page) => ("list_sessions", page.args()),
            Self::Stop {
                project,
                session_id,
                yes,
            } => (
                "stop_session",
                modelpnt::table::compact(json!({"project": project, "session_id": session_id, "confirm": yes})),
            ),
        }
    }
}

#[derive(Subcommand)]
enum BatchCommand {
    Plan(BatchSpec),
    Run {
        #[command(flatten)]
        spec: BatchSpec,
        #[arg(long)]
        yes: bool,
    },
    Show {
        #[arg(long)]
        batch_id: String,
        #[arg(long, default_value_t = 2000)]
        log_bytes: i64,
        #[arg(long)]
        output: Option<String>,
        #[arg(long)]
        upload: bool,
    },
    List(Page),
    Stop {
        #[arg(long)]
        batch_id: String,
        #[arg(long)]
        yes: bool,
    },
}

impl BatchCommand {
    /// `recipe` is the global `--recipe`: a batch recipe's file.
    fn arguments(self, recipe: Option<&str>) -> (&'static str, Value) {
        match self {
            Self::Plan(spec) => ("plan_batch", spec.args(recipe)),
            Self::Run { spec, yes } => {
                let mut args = spec.args(recipe);
                args["confirm"] = json!(yes);
                ("run_batch", args)
            }
            Self::Show {
                batch_id,
                log_bytes,
                output,
                upload,
            } => (
                "show_batch",
                modelpnt::table::compact(
                    json!({"batch_id": batch_id, "log_bytes": log_bytes, "output": output, "upload": upload}),
                ),
            ),
            Self::List(page) => ("list_batches", page.args()),
            Self::Stop { batch_id, yes } => ("stop_batch", json!({"batch_id": batch_id, "confirm": yes})),
        }
    }
}

/// What a RunPod session is, for its plan and its start.
#[derive(clap::Args)]
struct PodSessionSpec {
    /// Build the worker recipe on the pinned stock image instead of pulling a prebuilt environment.
    #[arg(long, requires = "worker_https")]
    worker_base_image: bool,
    /// Stage the private HTTPS worker for opt-in resident TRELLIS jobs.
    #[arg(long)]
    worker_https: bool,
    /// Benchmark only the pinned Hugging Face weight on the standard image, then terminate.
    #[arg(long)]
    hf_probe: bool,
    /// On resident SSH sessions try pinned HTTPS weight downloads first.
    #[arg(long)]
    direct_weights: bool,
    /// Require this exact GPU price in USD/hour before creation.
    #[arg(long)]
    expect_hourly: Option<String>,
    #[arg(long)]
    ssh_files: bool,
    #[arg(long)]
    bucket: Option<String>,
    #[arg(long)]
    prefix: Option<String>,
    #[arg(long)]
    weights_prefix: Option<String>,
    #[arg(long)]
    max_life_s: i64,
    #[arg(long, default_value_t = modelpnt::batches::sessions::IDLE_S)]
    idle_s: i64,
    #[arg(long, default_value_t = modelpnt::batches::sessions::GRACE_S)]
    first_job_grace_s: i64,
    #[arg(long)]
    gpu: Option<String>,
    #[arg(long)]
    secure: bool,
    #[arg(long)]
    countries: Option<String>,
    #[arg(long)]
    purpose: Option<String>,
}

impl PodSessionSpec {
    fn args(self, recipe: Option<&str>) -> Value {
        modelpnt::table::compact(json!({"recipe": recipe, "bucket": self.bucket, "prefix": self.prefix,
            "worker_base_image":self.worker_base_image.then_some(true),"worker_https":self.worker_https.then_some(true), "hf_probe":self.hf_probe.then_some(true), "direct_weights":self.direct_weights.then_some(true), "expect_hourly":self.expect_hourly,
            "ssh_files":self.ssh_files.then_some(true),"weights_prefix": self.weights_prefix, "max_life_s": self.max_life_s, "idle_s": self.idle_s,
            "first_job_grace_s": self.first_job_grace_s, "gpu": self.gpu, "secure": self.secure,
            "countries": self.countries, "purpose": self.purpose}))
    }
}

#[derive(Subcommand)]
enum PodSessionCommand {
    Plan(PodSessionSpec),
    Start {
        #[command(flatten)]
        spec: PodSessionSpec,
        #[arg(long)]
        yes: bool,
    },
    Show {
        #[arg(long)]
        session_id: String,
    },
    List(Page),
    Stop {
        #[arg(long)]
        session_id: String,
        #[arg(long)]
        yes: bool,
    },
}

impl PodSessionCommand {
    /// `recipe` is the global `--recipe`: a batch recipe's file or name.
    fn arguments(self, recipe: Option<&str>) -> (&'static str, Value) {
        match self {
            Self::Plan(spec) => ("plan_podsession", spec.args(recipe)),
            Self::Start { spec, yes } => {
                let mut args = spec.args(recipe);
                args["confirm"] = json!(yes);
                ("start_podsession", args)
            }
            Self::Show { session_id } => ("show_podsession", json!({"session_id": session_id})),
            Self::List(page) => ("list_podsessions", page.args()),
            Self::Stop { session_id, yes } => ("stop_podsession", json!({"session_id": session_id, "confirm": yes})),
        }
    }
}

#[derive(Subcommand)]
enum PodJobCommand {
    Run {
        /// Transfer this job through the session's private HTTPS worker over SSH.
        #[arg(long)]
        worker_https: bool,
        /// Submit via the foreground controller for this session.
        #[arg(long, requires = "worker_https", conflicts_with = "then_sources")]
        controller: bool,
        /// Additional cutouts in order. Reuse one private connection and collect each job before the next.
        #[arg(long = "then-source", value_name = "PNG", requires = "worker_https")]
        then_sources: Vec<String>,
        #[arg(long)]
        session_id: String,
        /// NAME=PATH: an input the job brings, as the recipe reads it, from a file on this machine.
        #[arg(long = "inputs", value_name = "NAME=PATH")]
        inputs: Vec<String>,
        /// NAME=VALUE: one of the recipe's params, for this job only.
        #[arg(long = "params", value_name = "NAME=VALUE")]
        params: Vec<String>,
        #[arg(long, default_value_t = modelpnt::batches::sessions::JOB_RUN_S)]
        max_run_s: i64,
        #[arg(long)]
        yes: bool,
    },
    Show {
        #[arg(long)]
        job_id: String,
        #[arg(long, default_value_t = 2000)]
        log_bytes: i64,
    },
    Wait {
        #[arg(long)]
        job_id: String,
        #[arg(long, default_value_t = modelpnt::batches::sessions::WAIT_S)]
        timeout_s: i64,
    },
    Pull {
        #[arg(long)]
        job_id: String,
        #[arg(long)]
        dir: String,
    },
}

impl PodJobCommand {
    fn arguments(self) -> Result<(&'static str, Value)> {
        let map = |pairs: &[String], flag: &str| -> Result<Value> {
            let mut map = serde_json::Map::new();
            for pair in pairs {
                let (name, value) = pair
                    .split_once('=')
                    .with_context(|| format!("--{flag} takes NAME=VALUE"))?;
                map.insert(name.trim().to_string(), json!(value.trim()));
            }
            Ok(Value::Object(map))
        };
        Ok(match self {
            Self::Run {
                session_id,
                inputs,
                params,
                max_run_s,
                yes,
                worker_https,
                controller,
                then_sources,
            } => (
                "run_podjob",
                json!({"controller":controller,"then_sources":then_sources,"worker_https":worker_https,"session_id": session_id, "inputs": map(&inputs, "inputs")?,
                       "params": map(&params, "params")?, "max_run_s": max_run_s, "confirm": yes}),
            ),
            Self::Show { job_id, log_bytes } => ("show_podjob", json!({"job_id": job_id, "log_bytes": log_bytes})),
            Self::Wait { job_id, timeout_s } => ("wait_podjob", json!({"job_id": job_id, "timeout_s": timeout_s})),
            Self::Pull { job_id, dir } => ("pull_podjob", json!({"job_id": job_id, "dir": dir})),
        })
    }
}

/// The bucket folder a batch run reads its inputs from.
#[derive(clap::Args)]
struct InputPlace {
    /// Cloud Storage bucket the run reads its inputs from, without gs://.
    #[arg(long)]
    bucket: Option<String>,
    /// Path inside the bucket that is the run's folder.
    #[arg(long)]
    prefix: Option<String>,
}

#[derive(Subcommand)]
enum InputCommand {
    /// What `input add` would download, and what the bucket already holds verified. Downloads nothing.
    Plan(InputPlace),
    /// Download the recipe's pinned files with your Hugging Face key, check them and upload them. Needs --yes.
    Add {
        #[command(flatten)]
        place: InputPlace,
        /// Confirm the download and upload.
        #[arg(long)]
        yes: bool,
    },
    Send {
        #[arg(long)]
        bucket: Option<String>,
        #[arg(long)]
        prefix: String,
        #[arg(long)]
        name: String,
        #[arg(long)]
        path: Option<String>,
        #[arg(long)]
        text: Option<String>,
        #[arg(long)]
        yes: bool,
    },
}

impl InputCommand {
    /// `recipe` is the global `--recipe`: a batch recipe's file.
    fn arguments(self, recipe: Option<&str>) -> (&'static str, Value) {
        let args = |place: InputPlace| {
            modelpnt::table::compact(json!({"recipe": recipe, "bucket": place.bucket, "prefix": place.prefix}))
        };
        match self {
            Self::Plan(place) => ("plan_input", args(place)),
            Self::Add { place, yes } => {
                let mut args = args(place);
                args["confirm"] = json!(yes);
                ("add_input", args)
            }
            Self::Send {
                bucket,
                prefix,
                name,
                path,
                text,
                yes,
            } => (
                "send_input",
                modelpnt::table::compact(json!({"bucket": bucket, "prefix": prefix, "name": name, "path": path,
                    "text": text, "confirm": yes})),
            ),
        }
    }
}

#[derive(Subcommand)]
enum RecipeCommand {
    List {
        #[arg(long, default_value = "endpoint", value_parser = clap::builder::PossibleValuesParser::new(modelpnt::table::RECIPE_KINDS))]
        kind: String,
        #[command(flatten)]
        page: Page,
    },
}

/// A chain of batch recipes: which, where its files go, and on what.
#[derive(clap::Args)]
struct PipelineSpec {
    #[arg(long)]
    pipeline: Option<String>,
    #[arg(long = "step", num_args = 1..)]
    steps: Vec<String>,
    #[arg(long)]
    asset: Option<String>,
    #[arg(long)]
    bucket: Option<String>,
    #[arg(long)]
    prefix: Option<String>,
    #[arg(long, default_value = "colab", value_parser = clap::builder::PossibleValuesParser::new(modelpnt::table::PIPELINE_TARGETS))]
    target: String,
    #[arg(long, default_value_t = modelpnt::pipelines::STEP_S)]
    max_run_s: i64,
    /// The recipes' many-items form: one archive of named files in, one
    /// archive of products out, every item in one run of each step.
    #[arg(long)]
    many: bool,
    /// On RunPod, Secure Cloud only for each step's Pod.
    #[arg(long)]
    secure: bool,
    /// On RunPod, the GPU type every step's Pod uses, instead of the
    /// cheapest with each step's memory.
    #[arg(long)]
    gpu: Option<String>,
}

impl PipelineSpec {
    fn args(self) -> Value {
        modelpnt::table::compact(
            json!({"pipeline": self.pipeline, "steps": self.steps, "asset": self.asset,
            "bucket": self.bucket, "prefix": self.prefix, "target": self.target, "max_run_s": self.max_run_s,
            "many": self.many.then_some(true), "secure": self.secure.then_some(true), "gpu": self.gpu}),
        )
    }
}

#[derive(Subcommand)]
enum PipelineCommand {
    Plan(PipelineSpec),
    Run {
        #[command(flatten)]
        spec: PipelineSpec,
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        session_id: Option<String>,
        #[arg(long)]
        renew: bool,
        #[arg(long)]
        fresh: bool,
        #[arg(long)]
        yes: bool,
    },
    Show {
        #[arg(long)]
        pipeline_id: String,
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        upload: bool,
    },
    List(Page),
    Stop {
        #[arg(long)]
        pipeline_id: String,
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        yes: bool,
    },
}

impl PipelineCommand {
    fn arguments(self) -> (&'static str, Value) {
        match self {
            Self::Plan(spec) => ("plan_pipeline", spec.args()),
            Self::Run {
                spec,
                project,
                session_id,
                renew,
                fresh,
                yes,
            } => {
                let mut args = spec.args();
                for (key, value) in [("project", project), ("session_id", session_id)] {
                    if let Some(value) = value {
                        args[key] = json!(value);
                    }
                }
                args["renew"] = json!(renew);
                args["fresh"] = json!(fresh);
                args["confirm"] = json!(yes);
                ("run_pipeline", args)
            }
            Self::Show {
                pipeline_id,
                project,
                upload,
            } => (
                "show_pipeline",
                modelpnt::table::compact(json!({"pipeline_id": pipeline_id, "project": project, "upload": upload})),
            ),
            Self::List(page) => ("list_pipelines", page.args()),
            Self::Stop {
                pipeline_id,
                project,
                yes,
            } => (
                "stop_pipeline",
                modelpnt::table::compact(json!({"pipeline_id": pipeline_id, "project": project, "confirm": yes})),
            ),
        }
    }
}

#[derive(Subcommand)]
enum ListOnly {
    List(Page),
}

#[derive(Subcommand)]
enum DeploymentCommand {
    /// Deployments recorded in the ledger.
    List(Page),
    /// Ask the provider for a deployment's state and cost, and record it.
    Show(Target),
}

#[derive(Subcommand)]
enum EventCommand {
    /// Newest first; give a deployment name to see only its events.
    List {
        name: Option<String>,
        #[command(flatten)]
        page: Page,
    },
}

#[derive(Subcommand)]
enum LogCommand {
    /// The last lines of the engine log.
    Show {
        #[command(flatten)]
        target: Target,
        #[arg(long, default_value_t = 200)]
        lines: u32,
    },
}

#[derive(Subcommand)]
enum TunnelCommand {
    /// Hold the tunnel open until interrupted, first waiting for the Pod's SSH address.
    Open {
        #[command(flatten)]
        target: Target,
        /// Seconds to wait for the Pod's SSH address; 0 to not wait.
        #[arg(long, default_value_t = 300, value_parser = clap::value_parser!(u64).range(0..=900))]
        ssh_timeout_s: u64,
    },
}

#[derive(Subcommand)]
enum VolumeCommand {
    List(Page),
    /// Create the model cache volume. Billed while it exists: needs --yes.
    Add {
        #[arg(long)]
        data_center: Option<String>,
        /// runpod, or google for a Google Cloud persistent disk.
        #[arg(long, default_value = "runpod", value_parser = clap::builder::PossibleValuesParser::new(modelpnt::provider::NAMES))]
        provider: String,
        #[arg(long, required = true)]
        yes: bool,
    },
    /// Delete a volume and the model cache on it. Needs --yes.
    Remove {
        volume_id: String,
        #[arg(long, default_value = "runpod", value_parser = clap::builder::PossibleValuesParser::new(modelpnt::provider::NAMES))]
        provider: String,
        #[arg(long, required = true)]
        yes: bool,
    },
}

#[derive(Subcommand)]
enum InstanceCommand {
    /// Every Pod on the provider account, recorded by modelpnt or not.
    List(Page),
    /// Terminate a Pod that is not a deployment, such as one `status` lists
    /// as a working Pod after an interrupted command. Needs --yes.
    Terminate {
        pod_id: String,
        #[arg(long, default_value = "runpod", value_parser = clap::builder::PossibleValuesParser::new(modelpnt::provider::NAMES))]
        provider: String,
        #[arg(long, required = true)]
        yes: bool,
    },
}

#[derive(Subcommand)]
enum CacheCommand {
    /// What add would make and cost; spends nothing.
    Plan {
        #[arg(long = "data-center", num_args = 1.., required = true)]
        data_centers: Vec<String>,
    },
    /// Make and fill a cache in each data center. Each volume bills monthly: needs --yes.
    Add {
        #[arg(long = "data-center", num_args = 1.., required = true)]
        data_centers: Vec<String>,
        #[arg(long, default_value_t = 90)]
        timeout_minutes: i64,
        #[arg(long, required = true)]
        yes: bool,
    },
    List(Page),
    /// Delete a cache's volume, by data center or volume ID. Needs --yes.
    Remove {
        cache: String,
        #[arg(long, required = true)]
        yes: bool,
    },
}

#[derive(Subcommand)]
enum BenchmarkCommand {
    /// Run a profile over the open tunnel and record it.
    Run {
        #[command(flatten)]
        target: Target,
        #[arg(long, value_parser = clap::builder::PossibleValuesParser::new(modelpnt::table::PROFILES))]
        profile: String,
        #[arg(long, default_value_t = 90)]
        seconds: u32,
        #[arg(long)]
        input_tokens: Option<u32>,
        #[arg(long, default_value = "off", value_parser = clap::builder::PossibleValuesParser::new(modelpnt::table::REASONING))]
        reasoning: String,
        /// Confirm: the run holds a billed Pod busy. Asked at a terminal when left out.
        #[arg(long)]
        yes: bool,
    },
    /// Read report folders (ours or GuideLLM 0.9) into the ledger.
    Import {
        #[arg(required = true)]
        dirs: Vec<PathBuf>,
    },
    /// Benchmark summaries, newest first.
    List(Page),
}

#[derive(Subcommand)]
enum SecretCommand {
    /// Where each secret comes from (never its value).
    List,
    /// Store a secret, typed without echo or piped on standard input.
    Set {
        /// The secret's name, as `secret list` shows it.
        name: String,
    },
    /// Remove a stored secret.
    Remove {
        /// The secret's name, as `secret list` shows it.
        name: String,
    },
    /// Copy the secrets in the --env-file into the store, without printing them.
    Import,
}

#[derive(Subcommand)]
enum PresetCommand {
    List(Page),
    /// A preset's canonical text: save it to a file to share it.
    Show {
        preset: String,
    },
    /// Add a preset from a shared file or text, or from what a deployment (or
    /// the recipe) would use, with changes. Adding the same text again is a no-op.
    Add {
        #[command(flatten)]
        target: Target,
        /// A shared preset file to read.
        #[arg(long, conflicts_with_all = ["runtime", "set", "text"])]
        file: Option<PathBuf>,
        /// A shared preset's text.
        #[arg(long, conflicts_with_all = ["runtime", "set"])]
        text: Option<String>,
        #[arg(long)]
        label: Option<String>,
        #[arg(long)]
        runtime: Option<String>,
        /// KEY=VALUE: an engine setting, compute.KEY or PROVIDER.KEY.
        #[arg(long = "set", value_name = "KEY=VALUE")]
        set: Vec<String>,
    },
}

#[derive(Subcommand)]
enum ExperimentCommand {
    /// Show each variant's preset without running anything.
    Plan(ExperimentText),
    /// Run every variant (reconfigures the deployment; spends GPU time). Needs --yes.
    Run {
        #[command(flatten)]
        experiment: ExperimentText,
        #[arg(long, required = true)]
        yes: bool,
    },
    /// Run a recorded experiment again from its stored text. Needs --yes.
    Rerun {
        run_id: i64,
        #[arg(long, required = true)]
        yes: bool,
    },
    List(Page),
    /// One run: its text, version, ranking and every benchmark row.
    Show {
        run_id: i64,
    },
}

/// Set once from `--json`.
static JSON: OnceLock<bool> = OnceLock::new();

/// Print a result: with `--json` exactly what the MCP tool returns, else as
/// text for people. (IFACE-006)
fn print(value: &Value) {
    print_as(value, None);
}

/// Like `print`, with the text a person reads given directly.
fn print_as(value: &Value, text: Option<&str>) {
    let shaped = modelpnt::table::shape(value.clone());
    if *JSON.get().unwrap_or(&false) {
        println!("{}", serde_json::to_string(&shaped).unwrap_or_default());
    } else if let Some(text) = text {
        print!("{text}");
        if !text.ends_with('\n') {
            println!();
        }
    } else {
        print!("{}", modelpnt::text::render(&shaped));
    }
}

fn parse_sets(sets: &[String]) -> Result<BTreeMap<String, String>> {
    sets.iter()
        .map(|s| {
            s.split_once('=')
                .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
                .context("--set takes KEY=VALUE")
        })
        .collect()
}

/// Exits: 0 success, 1 failure, 2 usage (clap exits 2 itself). An error is
/// one line on stderr. (family convention 6.3, 6.4)
/// Problems with the ledger, the per-user config and the recipes, each
/// prefixed by where it is. Never shows a key. (IFACE-020)
fn check(ops: &Ops) -> Result<Vec<String>> {
    let mut problems: Vec<String> = Vec::new();
    for line in ops.ledger.integrity()? {
        problems.push(format!("ledger: {line}"));
    }
    for deployment in ops.ledger.deployments()? {
        if let Err(e) = ops.recipe_for(&deployment) {
            problems.push(format!(
                "ledger: deployment {} names recipe {}, which does not load: {e:#}",
                deployment.name, deployment.recipe
            ));
        }
    }
    for line in ops.settings.problems() {
        problems.push(format!("config: {line}"));
    }
    match config_cli::problems(None) {
        Ok(lines) => problems.extend(lines.into_iter().map(|l| format!("config: {l}"))),
        Err(e) => problems.push(format!("config: {e:#}")),
    }
    let mut recipes: Vec<String> = recipe::built_in_names().into_iter().map(str::to_string).collect();
    recipes.extend(ops.recipe.clone());
    for name in recipes {
        if let Err(e) = recipe::load(&name) {
            problems.push(format!("recipe {name}: {e:#}"));
        }
    }
    problems.dedup();
    Ok(problems)
}

fn main() -> ExitCode {
    // The command tree is large: parsing it in an unoptimized build needs
    // more than the 1 MiB a main thread gets on Windows, so the work runs
    // on a thread that is given room.
    let work = std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(|| match run() {
            Ok(code) => ExitCode::from(code),
            Err(error) => {
                let line = format!("{error:#}").split_whitespace().collect::<Vec<_>>().join(" ");
                eprintln!("modelpnt: {line}");
                ExitCode::FAILURE
            }
        });
    match work.map(std::thread::JoinHandle::join) {
        Ok(Ok(code)) => code,
        // A panic has already said what it was; exit as a panic does.
        Ok(Err(_)) => ExitCode::from(101),
        Err(_) => {
            eprintln!("modelpnt: cannot start a thread to work on");
            ExitCode::FAILURE
        }
    }
}

/// A child program's failure, named rather than passed through as our exit.
fn child(program: &str, code: i32) -> Result<u8> {
    if code == 0 {
        Ok(0)
    } else {
        bail!("{program} exited with code {code}")
    }
}

fn run() -> Result<u8> {
    let args = Args::from_arg_matches(&cli().get_matches()).unwrap_or_else(|e| e.exit());
    JSON.set(args.json).ok();
    // The file is named on the command line only, never by the
    // environment, so nothing inherited can point modelpnt at keys. (A14)
    let env_file = args.env_file.clone();
    // A ledger the person names pins an MCP launch that install prints.
    let db_given = args.db.is_some();
    let db_path = match args.db.clone() {
        Some(path) => path,
        None => folders::data_dir()
            .context("cannot find a per-user data folder: pass --db")?
            .join("modelpnt.sqlite3"),
    };
    // Machine setup comes first, so a config that stops settings loading
    // can still be fixed with `config edit`.
    let Args { command, .. } = args;
    let command = match command {
        Some(Command::Config(c)) => return config_cli::run(c, &db_path, print),
        other => other,
    };
    let args = Args { command, ..args };
    // Commands that make or wait on things that bill tear them down on
    // Ctrl-C. The others keep the default: an interrupt ends them.
    if matches!(
        args.command,
        Some(
            Command::Deploy { .. }
                | Command::Colab(ColabCommand::Run { .. })
                | Command::Session(SessionCommand::Start { .. })
                | Command::Batch(BatchCommand::Run { .. })
                | Command::Podsession(PodSessionCommand::Start { .. })
                | Command::Podjob(PodJobCommand::Wait { .. })
                | Command::Pipeline(PipelineCommand::Run { .. })
                | Command::Wait { .. }
                | Command::Fanout { .. }
                | Command::Cache(CacheCommand::Add { .. })
                | Command::Experiment(ExperimentCommand::Run { .. } | ExperimentCommand::Rerun { .. })
        )
    ) {
        modelpnt::interrupt::install();
    }
    // An MCP server learns its client's name at initialize. The CLI is the
    // person only with a keyboard on stdin; run by a script, it is limited
    // like an agent. (A16)
    let actor = if matches!(args.command, Some(Command::Mcp { .. })) {
        "mcp:unknown".to_string()
    } else if io::stdin().is_terminal() {
        modelpnt::ops::PERSON.to_string()
    } else {
        "cli:script".to_string()
    };
    // Over MCP the ledger is opened as it is: never created, never
    // upgraded. That is the person's act at a terminal. (A17)
    let serving = matches!(args.command, Some(Command::Mcp { .. }));
    let (ledger, ledger_ready) = if serving {
        // A ledger that is missing, older, corrupt or locked: the server
        // still starts, and every tool answers that the person must see to
        // it. Nothing here creates or repairs it.
        match Ledger::open_existing(&db_path) {
            Ok(ledger) => (ledger, true),
            Err(_) => (Ledger::in_memory()?, false),
        }
    } else {
        (Ledger::open(&db_path)?, true)
    };
    let ops = Ops {
        settings: Settings::load(env_file.as_deref())?,
        ledger,
        actor,
        recipe: args.recipe.clone(),
        db_path,
    };
    let recipe_name = args.recipe.as_deref().unwrap_or(DEFAULT_RECIPE).to_string();
    let Some(command) = args.command else {
        if !io::stdout().is_terminal() {
            eprintln!("{}", Args::command().render_usage());
            eprintln!("modelpnt: with no command modelpnt opens the viewer, which needs a terminal");
            return Ok(2);
        }
        tui::run(&ops.ledger)?;
        return Ok(0);
    };
    // The CLI is the person: every operation runs through the same table
    // and dispatcher as MCP, so `--json` is the MCP result. (IFACE-001)
    // No result names the keys file unless the person asks, at a terminal,
    // with `install --with-env-file`. (SAFE-003, datapnt-convention ruling)
    let person = install::For::Person {
        env_file: None,
        db: db_given.then_some(ops.db_path.as_path()),
    };
    // A flag left out is an argument left out, not a null.
    let call = |tool: &str, args: Value| {
        let args = match args {
            Value::Object(map) => Value::Object(map.into_iter().filter(|(_, v)| !v.is_null()).collect()),
            other => other,
        };
        dispatch::call(&ops, tool, &args, person)
    };
    let with_name = |name: &str, mut extra: Value| {
        extra["name"] = json!(name);
        extra
    };
    match command {
        Command::Budget {
            cap_cents,
            hourly_cents,
        } => {
            if let (Some(cap), Some(rate)) = (cap_cents, hourly_cents) {
                if !ops.is_person() || !at_terminal() {
                    bail!("the person must confirm a budget change at a terminal");
                }
                eprint!(
                    "Set MCP compute allowance for {} to {cap} cents total at {rate} cents/hour. Type budget to confirm: ",
                    ops.db_path.display()
                );
                io::stderr().flush()?;
                let mut answer = String::new();
                io::stdin().read_line(&mut answer)?;
                if answer.trim() != "budget" {
                    bail!("budget unchanged");
                }
                ops.ledger.set_budget(cap, rate)?;
            }
            print(&ops.ledger.budget()?);
        }
        Command::View => view(&ops.ledger, io::stdout().is_terminal())?,
        Command::Status => print(&call("status", json!({}))?),
        Command::Balance => print(&call("balance", json!({}))?),
        Command::Build(command) => {
            let (tool, arguments) = command.arguments();
            print(&call(tool, arguments)?)
        }
        Command::Job(command) => {
            let (tool, arguments) = command.arguments();
            print(&call(tool, arguments)?)
        }
        Command::Colab(command) => {
            let (tool, arguments) = command.arguments(args.recipe.as_deref())?;
            print(&call(tool, arguments)?)
        }
        Command::Session(command) => {
            let (tool, arguments) = command.arguments();
            print(&call(tool, arguments)?)
        }
        Command::Batch(command) => {
            let (tool, arguments) = command.arguments(args.recipe.as_deref());
            print(&call(tool, arguments)?)
        }
        Command::Controller {
            session_id,
            idle_s,
            stop,
        } => print(&modelpnt::batches::controller::serve(&ops, &session_id, idle_s, stop)?),
        Command::Podsession(command) => {
            let (tool, arguments) = command.arguments(args.recipe.as_deref());
            print(&call(tool, arguments)?)
        }
        Command::Podjob(command) => {
            let (tool, arguments) = command.arguments()?;
            print(&call(tool, arguments)?)
        }
        Command::Input(command) => {
            let (tool, arguments) = command.arguments(args.recipe.as_deref());
            print(&call(tool, arguments)?)
        }
        Command::Pipeline(command) => {
            let (tool, arguments) = command.arguments();
            print(&call(tool, arguments)?)
        }
        Command::Workspace(command) => {
            let (tool, arguments) = command.arguments();
            print(&call(tool, arguments)?)
        }
        Command::Worker(command) => {
            let (tool, arguments) = command.arguments();
            print(&call(tool, arguments)?)
        }
        Command::Runner(command) => {
            let (tool, arguments) = command.arguments();
            print(&call(tool, arguments)?)
        }
        Command::Task(command) => {
            // A task's recipe is the global --recipe, as a deployment's is.
            let (tool, arguments) = command.arguments(args.recipe.clone());
            print(&call(tool, arguments)?)
        }
        Command::Artifact(command) => {
            let (tool, arguments) = command.arguments();
            print(&call(tool, arguments)?)
        }
        Command::GoogleCloud(GoogleCommand::Quota { region }) => {
            print(&call("quota_google", json!({"region":region}))?)
        }
        Command::Check => {
            let problems = check(&ops)?;
            let failed = !problems.is_empty();
            print(&json!({"errors": problems.len(), "problems": problems,
                          "note": if failed { Value::Null } else { json!("the ledger, config and recipes check out") }}));
            return Ok(u8::from(failed));
        }
        Command::Tools => {
            let mut text = String::new();
            for op in modelpnt::table::OPS {
                let powers: Vec<String> = op.powers.iter().map(|p| p.flag()).collect();
                let needs = if powers.is_empty() {
                    String::new()
                } else {
                    format!("  [{}]", powers.join(" "))
                };
                text += &format!("{:<18} {}{needs}\n", op.name, op.summary);
            }
            let manifest: Vec<Value> = modelpnt::table::OPS.iter().map(modelpnt::table::Op::manifest).collect();
            print_as(&json!({"tools": manifest}), Some(&text));
        }
        Command::Mcp {
            allow_lifecycle,
            allow_deploy,
            allow_bench,
            allow_content,
            deny_lifecycle,
            deny_deploy,
            deny_bench,
            deny_spend,
        } => {
            // Every power but content is on unless denied; content needs
            // its flag and the ledger's allowance. A power withheld never
            // stops the server: it says what turns the power on. (IFACE-026)
            let pick = |flags: [bool; 4]| -> Vec<Power> {
                Power::ALL
                    .into_iter()
                    .zip(flags)
                    .filter(|(_, on)| *on)
                    .map(|(p, _)| p)
                    .collect()
            };
            let asked = pick([allow_lifecycle, allow_deploy, allow_bench, allow_content]);
            let denied_at_launch = pick([deny_lifecycle, deny_deploy, deny_bench, false]);
            let entries = modelpnt::machine::load()?;
            let powers = Powers::effective(
                &asked,
                &denied_at_launch,
                deny_spend,
                &modelpnt::machine::allowed(&entries, &ops.db_path),
                &modelpnt::machine::denied(&entries, &ops.db_path),
            );
            let mut server = if ledger_ready {
                mcp::Server::new(ops, powers)
            } else {
                mcp::Server::waiting_for_person(ops, powers)
            };
            server
                .serve(io::stdin().lock(), io::stdout().lock())
                .context("the connection to the agent failed")?;
        }
        Command::Deploy {
            target,
            yes,
            runtime,
            preset,
            data_center,
            volume_id,
            provider,
        } => {
            let args = json!({"recipe": recipe_name, "runtime": runtime, "preset": preset,
                              "data_center": data_center, "volume_id": volume_id, "provider": provider});
            if yes {
                let mut args = args;
                args["confirm"] = json!(true);
                print(&call("deploy", with_name(&target.name, args))?)
            } else {
                // Shown before anything is spent; --yes creates it. (IFACE-022)
                print(&call("plan_deploy", with_name(&target.name, args))?)
            }
        }
        Command::Adopt { target, resource_id } => print(&call(
            "adopt",
            with_name(&target.name, json!({"resource_id": resource_id, "recipe": recipe_name})),
        )?),
        Command::Start { target, yes } => print(&call("start", with_name(&target.name, json!({"confirm": yes})))?),
        Command::Stop(t) => print(&call("stop", with_name(&t.name, json!({})))?),
        Command::Restart { target, yes } => {
            // It interrupts whoever is using the model: at a terminal, ask.
            let confirm = yes || ask_yes(&format!("Restart {}? Requests in flight fail.", target.name))?;
            print(&call("restart", with_name(&target.name, json!({"confirm": confirm})))?)
        }
        Command::Terminate { target, yes } => {
            print(&call("terminate", with_name(&target.name, json!({"confirm": yes})))?)
        }
        Command::Switch { target, runtime, yes } => {
            let confirm = yes
                || ask_yes(&format!(
                    "Switch {} to {runtime}? Requests in flight fail and the model reloads.",
                    target.name
                ))?;
            print(&call(
                "switch",
                with_name(&target.name, json!({"runtime": runtime, "confirm": confirm})),
            )?)
        }
        Command::Diagnose(t) => {
            let d = call("diagnose", with_name(&t.name, json!({})))?;
            let text: Vec<&str> = ["gpu", "memory", "volume"]
                .iter()
                .map(|k| d[*k].as_str().unwrap_or_default())
                .collect();
            print_as(&d, Some(&text.join("\n\n")));
        }
        Command::Wait { target, timeout_s } => {
            print(&call("wait", with_name(&target.name, json!({"timeout_s": timeout_s})))?)
        }
        Command::Smoke(t) => print(&call("smoke", with_name(&t.name, json!({})))?),
        Command::Fanout {
            target,
            yes,
            regions,
            runtime,
            interval_s,
            cleanup,
        } => print(&call(
            "fanout",
            with_name(
                &target.name,
                json!({"regions": regions, "recipe": recipe_name, "runtime": runtime,
                       "interval_s": interval_s, "cleanup": cleanup, "confirm": yes}),
            ),
        )?),
        Command::Deployment(DeploymentCommand::List(page)) => print(&call("list_deployments", page.args())?),
        Command::Deployment(DeploymentCommand::Show(t)) => {
            print(&call("show_deployment", with_name(&t.name, json!({})))?)
        }
        Command::Recipe(RecipeCommand::List { kind, page }) => {
            let mut args = page.args();
            args["kind"] = json!(kind);
            print(&call("list_recipes", args)?)
        }
        Command::Event(EventCommand::List { name, page }) => {
            let mut args = page.args();
            args["name"] = json!(name);
            print(&call("list_events", args)?)
        }
        Command::Log(LogCommand::Show { target, lines }) => {
            let log = call("show_log", with_name(&target.name, json!({"lines": lines})))?;
            print_as(&log, log["log"].as_str());
        }
        Command::Tunnel(TunnelCommand::Open {
            target: t,
            ssh_timeout_s,
        }) => {
            let plan = tunnel::plan_when_ready(&ops, &t.name, std::time::Duration::from_secs(ssh_timeout_s))?;
            return child("ssh", tunnel::run(&ops, &t.name, &plan)?);
        }
        Command::Volume(VolumeCommand::List(page)) => print(&call("list_volumes", page.args())?),
        Command::Instance(InstanceCommand::List(page)) => print(&call("list_instances", page.args())?),
        Command::Instance(InstanceCommand::Terminate { pod_id, provider, yes }) => print(&call(
            "terminate_instance",
            json!({"pod_id": pod_id, "provider": provider, "confirm": yes}),
        )?),
        Command::Volume(VolumeCommand::Add {
            data_center,
            provider,
            yes,
        }) => print(&call(
            "add_volume",
            json!({"recipe": recipe_name, "data_center": data_center, "provider": provider, "confirm": yes}),
        )?),
        Command::Cache(CacheCommand::Plan { data_centers }) => print(&call(
            "plan_caches",
            json!({"recipe": recipe_name, "data_centers": data_centers}),
        )?),
        Command::Cache(CacheCommand::Add {
            data_centers,
            timeout_minutes,
            yes,
        }) => print(&call(
            "add_caches",
            json!({"recipe": recipe_name, "data_centers": data_centers,
                   "timeout_minutes": timeout_minutes, "confirm": yes}),
        )?),
        Command::Cache(CacheCommand::List(page)) => print(&call("list_caches", page.args())?),
        Command::Cache(CacheCommand::Remove { cache, yes }) => {
            print(&call("remove_cache", json!({"cache": cache, "confirm": yes}))?)
        }
        Command::Volume(VolumeCommand::Remove {
            volume_id,
            provider,
            yes,
        }) => print(&call(
            "remove_volume",
            json!({"volume_id": volume_id, "provider": provider, "confirm": yes}),
        )?),
        Command::Location(ListOnly::List(page)) => {
            let mut args = page.args();
            args["recipe"] = json!(recipe_name);
            let sites = call("list_locations", args)?;
            let text = fanout::stock_table(sites["items"].as_array().map(Vec::as_slice).unwrap_or_default());
            print_as(&sites, Some(&text));
        }
        Command::Benchmark(BenchmarkCommand::Run {
            target,
            profile,
            seconds,
            input_tokens,
            reasoning,
            yes,
        }) => {
            // Every benchmark holds a billed Pod busy: at a terminal, ask;
            // elsewhere the dispatcher refuses without --yes. (BENCH-002)
            let confirm = yes
                || ask_yes(&format!(
                    "Run the {profile} benchmark on {}? It holds the Pod busy for about {} minutes.",
                    target.name,
                    modelpnt::bench::estimate_minutes(&profile, seconds)
                ))?;
            print(&call(
                "run_benchmark",
                with_name(
                    &target.name,
                    json!({"profile": profile, "seconds": seconds, "input_tokens": input_tokens,
                           "reasoning": reasoning, "confirm": confirm}),
                ),
            )?)
        }
        Command::Benchmark(BenchmarkCommand::Import { dirs }) => print(&call(
            "import_benchmarks",
            json!({"dirs": dirs.iter().map(|d| d.to_string_lossy()).collect::<Vec<_>>()}),
        )?),
        Command::Benchmark(BenchmarkCommand::List(page)) => print(&call("list_benchmarks", page.args())?),
        Command::Preset(PresetCommand::List(page)) => print(&call("list_presets", page.args())?),
        Command::Preset(PresetCommand::Show { preset }) => {
            let shown = call("show_preset", json!({"preset": preset}))?;
            print_as(&shown, shown["text"].as_str());
        }
        Command::Preset(PresetCommand::Add {
            target,
            file,
            text,
            label,
            runtime,
            set,
        }) => {
            let text = match file {
                Some(file) => {
                    Some(fs::read_to_string(&file).with_context(|| format!("cannot read {}", file.display()))?)
                }
                None => text,
            };
            let set = (!set.is_empty()).then(|| parse_sets(&set)).transpose()?;
            print(&call(
                "add_preset",
                with_name(
                    &target.name,
                    json!({"text": text, "label": label, "runtime": runtime, "set": set}),
                ),
            )?)
        }
        Command::Experiment(ExperimentCommand::Plan(experiment)) => {
            print(&call("plan_experiment", json!({"text": experiment.read()?}))?)
        }
        Command::Experiment(ExperimentCommand::Run { experiment, yes }) => print(&call(
            "run_experiment",
            json!({"text": experiment.read()?, "confirm": yes}),
        )?),
        Command::Experiment(ExperimentCommand::Rerun { run_id, yes }) => {
            print(&call("rerun_experiment", json!({"run_id": run_id, "confirm": yes}))?)
        }
        Command::Experiment(ExperimentCommand::List(page)) => print(&call("list_experiments", page.args())?),
        Command::Experiment(ExperimentCommand::Show { run_id }) => {
            print(&call("show_experiment", json!({"run_id": run_id}))?)
        }
        Command::Install {
            target,
            deployment,
            allow,
            allow_lifecycle,
            allow_deploy,
            allow_bench,
            allow_content,
            deny_lifecycle,
            deny_deploy,
            deny_bench,
            deny_spend,
            print: print_only,
            run,
            replace,
            with_env_file,
            scope,
        } => {
            let name = &deployment.name;
            // The launch flags, as `modelpnt mcp` spells them, and the older
            // `--allow LIST`, in one list. (IFACE-027)
            let mut allow = allow;
            for (on, word) in [
                (allow_lifecycle, "lifecycle"),
                (allow_deploy, "deploy"),
                (allow_bench, "bench"),
                (allow_content, "content"),
            ] {
                if on && !allow.iter().any(|w| w == word) {
                    allow.push(word.to_string());
                }
            }
            let deny: Vec<&str> = [
                (deny_lifecycle, "lifecycle"),
                (deny_deploy, "deploy"),
                (deny_bench, "bench"),
                (deny_spend, "spend"),
            ]
            .into_iter()
            .filter(|(on, _)| *on)
            .map(|(_, word)| word)
            .collect();
            // --run has no effect on the MCP targets, so it is no flag of
            // theirs: install registers already. (IFACE-027, A21)
            if run && target.starts_with("mcp-") {
                bail!(
                    "unexpected argument `--run` for install {target}: install registers already, and --print \
                     shows the line"
                );
            }
            if target == "mcp-claude-code" {
                // Bare, it registers; --print shows it. (IFACE-027, A21)
                if with_env_file && !at_terminal() {
                    bail!(
                        "--with-env-file puts the path of your keys file in an agent host's config: run it yourself \
                         at a terminal"
                    );
                }
                let file = if with_env_file {
                    Some(
                        env_file
                            .as_deref()
                            .context("--with-env-file names the file given with --env-file; give one")?,
                    )
                } else {
                    None
                };
                let reader = install::For::Person {
                    env_file: file,
                    db: db_given.then_some(ops.db_path.as_path()),
                };
                let powers: Vec<Power> = allow.iter().filter_map(|w| Power::named(w)).collect();
                let done = install::mcp_claude_code(&ops, name, reader, &powers, &deny, &scope, replace, print_only)?;
                // The family's shape keeps its nulls. (A21)
                if *JSON.get().unwrap_or(&false) {
                    println!("{}", serde_json::to_string(&done).unwrap_or_default());
                } else {
                    print!("{}", install::as_text(&done));
                }
                return Ok(u8::from(done["status"] == "refused"));
            }
            if with_env_file {
                if !target.starts_with("mcp-") {
                    bail!("--with-env-file is for an MCP server's launch: mcp-claude-code or mcp-opencode");
                }
                let Some(file) = env_file.as_deref() else {
                    bail!("--with-env-file names the file given with --env-file; give one");
                };
                if !at_terminal() {
                    bail!(
                        "--with-env-file puts the path of your keys file in an agent host's config: run it yourself \
                         at a terminal"
                    );
                }
                let mut args = json!({"target": target, "name": name, "scope": scope, "deny": deny});
                if !allow.is_empty() {
                    args["allow"] = json!(allow);
                }
                print(&dispatch::call(
                    &ops,
                    "install",
                    &args,
                    install::For::Person {
                        env_file: Some(file),
                        db: db_given.then_some(ops.db_path.as_path()),
                    },
                )?)
            } else if run && target == "filepnt" {
                print(&install::run_filepnt(&ops, name)?)
            } else if run {
                bail!("--run works for filepnt; for {target}, follow the printed steps");
            } else {
                let allow = (!allow.is_empty()).then_some(allow);
                let deny = (!deny.is_empty()).then_some(deny);
                print(&call(
                    "install",
                    with_name(
                        name,
                        json!({"target": target, "allow": allow, "scope": scope, "deny": deny}),
                    ),
                )?)
            }
        }
        Command::Opencode { name, runtime, args } => {
            return child(
                "opencode",
                install::launch_opencode(&ops, &name, runtime.as_deref(), &args)?,
            );
        }
        Command::Secret(command) => print(&secret_command(&ops, command, env_file.as_deref())?),
        Command::Config(_) => unreachable!("config runs before settings load"),
    }
    Ok(0)
}

/// `modelpnt secrets`: names and where they come from, never values. Each
/// change is recorded in the ledger by name. (SAFE-004)
fn secret_command(ops: &Ops, command: SecretCommand, env_file: Option<&std::path::Path>) -> Result<Value> {
    let store_off = || -> Result<()> {
        if !secrets::enabled() {
            bail!("MODELPNT_KEYRING=off: the credential store is not used");
        }
        Ok(())
    };
    let record = |kind: &str, names: &[&str]| ops.ledger.record(&ops.actor, None, kind, "ok", json!({"names": names}));
    Ok(match command {
        SecretCommand::List => {
            let mut rows = Vec::new();
            for name in secrets::NAMES {
                // Ask the store directly, so a value set elsewhere still
                // shows that a stored one is waiting behind it.
                let stored = if secrets::enabled() {
                    match secrets::get(name) {
                        Ok(value) => json!(value.is_some()),
                        Err(error) => json!(error.to_string()),
                    }
                } else {
                    json!("off")
                };
                rows.push(json!({"name": name, "used_from": ops.settings.origin(name), "in_store": stored}));
            }
            json!(rows)
        }
        SecretCommand::Set { name } => {
            store_off()?;
            if !secrets::NAMES.contains(&name.as_str()) {
                bail!("modelpnt keeps these secrets: {}", secrets::NAMES.join(", "));
            }
            let value = secrets::read_value(&name)?;
            secrets::set(&name, &value)?;
            record("secret-set", &[&name])?;
            let shadowed = matches!(ops.settings.origin(&name), Some("environment" | "env file"));
            let mut reply = json!({"stored": name});
            if shadowed {
                reply["note"] =
                    json!("the environment or --env-file also sets it, and wins until that copy is removed");
            }
            reply
        }
        SecretCommand::Remove { name } => {
            store_off()?;
            let removed = secrets::delete(&name)?;
            record("secret-remove", &[&name])?;
            json!({"removed": name, "was_stored": removed})
        }
        SecretCommand::Import => {
            store_off()?;
            let path = env_file.context("name the file with --env-file")?;
            let file = Settings::load_file(path)?;
            let mut imported = Vec::new();
            for name in secrets::NAMES {
                if let Some(value) = file.get(name) {
                    secrets::set(name, value)?;
                    imported.push(*name);
                }
            }
            record("secret-import", &imported)?;
            json!({"imported": imported, "next": "remove these lines from the file (or the file), then check with \
                   `modelpnt secret list`"})
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use modelpnt::{
        install::For,
        ledger::Deployment,
        table::{Default, Kind, MCP_ONLY, OPS, Param},
    };
    use serde_json::Map;
    use std::collections::BTreeSet;

    fn sub<'a>(cli: &'a clap::Command, path: &[String]) -> Option<&'a clap::Command> {
        path.iter().try_fold(cli, |c, name| c.find_subcommand(name))
    }

    fn default_text(default: Default) -> String {
        match default {
            Default::Int(n) => n.to_string(),
            Default::Text(t) => t.to_string(),
            Default::Bool(b) => b.to_string(),
            Default::List(l) => l.join(","),
        }
    }

    #[test]
    fn build_cli_preserves_source_generation_and_encoded_arrays() {
        modelpnt::folders::sandbox_this_process();
        let parse = |words: &[&str]| {
            let matches = cli()
                .try_get_matches_from(["modelpnt", "build"].into_iter().chain(words.iter().copied()))
                .unwrap();
            let Some(Command::Build(build)) = Args::from_arg_matches(&matches).unwrap().command else {
                panic!("expected build command")
            };
            build.arguments()
        };
        let digest = "a".repeat(64);
        let arguments = r#"["build","--locked"]"#;
        let files = r#"["game.zip"]"#;
        let mut words = vec![
            "plan",
            "client",
            "--region",
            "us-central1",
            "--source-bucket",
            "private",
            "--source-object",
            "client.tgz",
            "--source-generation",
            "9007199254740993",
            "--source-sha256",
            digest.as_str(),
            "--identity",
            "builder@example.iam.gserviceaccount.com",
            "--image",
            "pinned",
            "--args",
            arguments,
        ];
        let (tool, mut expected) = parse(&words);
        assert_eq!(tool, "plan_build");
        assert_eq!(
            expected,
            json!({"name":"client","region":"us-central1","source_bucket":"private",
            "source_object":"client.tgz","source_generation":"9007199254740993","source_sha256":digest,
            "identity":"builder@example.iam.gserviceaccount.com","image":"pinned","args":arguments,"machine":"e2-standard-2","timeout_s":1200})
        );
        words[0] = "run";
        words.extend(["--artifacts", files, "--entrypoint", "cargo", "--yes"]);
        expected["artifacts"] = json!(files);
        expected["entrypoint"] = json!("cargo");
        expected["confirm"] = json!(true);
        assert_eq!(parse(&words), ("run_build", expected));
        assert_eq!(
            parse(&["show", "build-123", "--region", "us-central1"]),
            ("show_build", json!({"build_id":"build-123","region":"us-central1"}))
        );
        assert_eq!(
            parse(&["cancel", "build-123", "--region", "us-central1"]),
            (
                "cancel_build",
                json!({"build_id":"build-123","region":"us-central1","confirm":false})
            )
        );
        assert_eq!(
            parse(&["list", "--region", "us-central1", "--cursor", "next"]),
            (
                "list_builds",
                json!({"region":"us-central1","limit":50,"cursor":"next"})
            )
        );
    }

    #[test]
    fn job_cli_sends_only_the_selected_target_and_arguments() {
        modelpnt::folders::sandbox_this_process();
        let parse = |words: &[&str]| {
            let matches = cli()
                .try_get_matches_from(["modelpnt", "job"].into_iter().chain(words.iter().copied()))
                .unwrap();
            let Some(Command::Job(job)) = Args::from_arg_matches(&matches).unwrap().command else {
                panic!("expected job command")
            };
            job.arguments()
        };
        for (verb, tool) in [("run", "run_job"), ("remove", "remove_job")] {
            assert_eq!(
                parse(&[verb, "mp-demo", "--region", "us-east4"]),
                (tool, json!({"name":"mp-demo","region":"us-east4","confirm":false}))
            );
        }
        assert_eq!(
            parse(&[
                "cancel",
                "mp-demo",
                "--region",
                "us-east4",
                "--execution",
                "mp-demo-abc",
                "--yes"
            ]),
            (
                "cancel_job",
                json!({"name":"mp-demo","region":"us-east4","execution":"mp-demo-abc","confirm":true})
            )
        );
        assert_eq!(
            parse(&["show", "mp-demo", "--region", "us-east4"]),
            ("show_job", json!({"name":"mp-demo","region":"us-east4"}))
        );
        assert_eq!(
            parse(&["list", "--region", "us-central1", "--cursor", "next"]),
            ("list_jobs", json!({"region":"us-central1","limit":50,"cursor":"next"}))
        );
        for (verb, tool) in [("plan", "plan_job"), ("add", "add_job")] {
            let mut words = vec![
                verb,
                "mp-demo",
                "--region",
                "us-central1",
                "--image",
                "pinned",
                "--identity",
                "service",
                "--inputs",
                "bucket-in",
                "--outputs",
                "bucket-out",
                "--worker-sha256",
                "worker",
                "--payload-sha256",
                "payload",
            ];
            let mut expected = json!({"name":"mp-demo","region":"us-central1","image":"pinned","identity":"service",
                "inputs":"bucket-in","outputs":"bucket-out","worker_sha256":"worker","payload_sha256":"payload"});
            if verb == "add" {
                words.push("--yes");
                expected["confirm"] = json!(true);
            }
            assert_eq!(parse(&words), (tool, expected));
        }
    }

    #[test]
    fn batch_cli_names_the_run_and_spends_only_with_yes() {
        modelpnt::folders::sandbox_this_process();
        let batch = |words: &[&str]| {
            let matches = cli()
                .try_get_matches_from(["modelpnt", "batch"].into_iter().chain(words.iter().copied()))
                .unwrap();
            let Some(Command::Batch(batch)) = Args::from_arg_matches(&matches).unwrap().command else {
                panic!()
            };
            batch.arguments(Some("recipe.ini"))
        };
        let place = ["--bucket", "b", "--prefix", "p", "--max-run-s", "3600"];
        let plan = json!({"recipe":"recipe.ini","bucket":"b","prefix":"p","max_run_s":3600,"secure":false});
        assert_eq!(batch(&[&["plan"][..], &place].concat()), ("plan_batch", plan.clone()));
        let mut run = plan;
        run["confirm"] = json!(false);
        assert_eq!(batch(&[&["run"][..], &place].concat()), ("run_batch", run.clone()));
        run["confirm"] = json!(true);
        run["secure"] = json!(true);
        run["gpu"] = json!("NVIDIA L4");
        run["countries"] = json!("US,CA");
        let more = ["--yes", "--secure", "--gpu", "NVIDIA L4", "--countries", "US,CA"];
        let words = [&["run"][..], &place, &more].concat();
        assert_eq!(batch(&words), ("run_batch", run));
        assert_eq!(
            batch(&["show", "--batch-id", "b-1", "--upload"]),
            ("show_batch", json!({"batch_id":"b-1","log_bytes":2000,"upload":true}))
        );
        assert_eq!(
            batch(&["stop", "--batch-id", "b-1"]),
            ("stop_batch", json!({"batch_id":"b-1","confirm":false}))
        );
        assert_eq!(batch(&["list"]).0, "list_batches");
        // A run with no limit is not a run.
        assert!(
            cli()
                .try_get_matches_from(["modelpnt", "batch", "run", "--bucket", "b", "--prefix", "p"])
                .is_err()
        );
    }

    #[test]
    fn pipeline_cli_takes_secure_and_gpu_on_the_plan_and_the_run_as_the_table_does() {
        modelpnt::folders::sandbox_this_process();
        let pipeline = |words: &[&str]| {
            let matches = cli()
                .try_get_matches_from(["modelpnt", "pipeline"].into_iter().chain(words.iter().copied()))
                .unwrap();
            let Some(Command::Pipeline(pipeline)) = Args::from_arg_matches(&matches).unwrap().command else {
                panic!()
            };
            pipeline.arguments()
        };
        let chain = ["--pipeline", "creature", "--asset", "herd-01", "--target", "runpod"];
        let pod = ["--secure", "--gpu", "NVIDIA RTX A5000"];
        for (word, tool) in [("plan", "plan_pipeline"), ("run", "run_pipeline")] {
            // Left out, neither is sent, so the table's defaults stand.
            let (_, plain) = pipeline(&[&[word][..], &chain].concat());
            assert!(plain.get("secure").is_none() && plain.get("gpu").is_none(), "{plain}");
            let (named, args) = pipeline(&[&[word][..], &chain, &pod].concat());
            assert_eq!(named, tool);
            assert_eq!(
                (&args["secure"], &args["gpu"]),
                (&json!(true), &json!("NVIDIA RTX A5000"))
            );
            // And the agent's face takes the same two, under the same names.
            let op = modelpnt::table::find(tool).unwrap();
            for key in args.as_object().unwrap().keys() {
                assert!(op.params.iter().any(|param| param.name == key), "{tool} has no {key}");
            }
        }
    }

    #[test]
    fn colab_cli_supplies_source_text_and_defaults_to_a_plan() {
        modelpnt::folders::sandbox_this_process();
        let parse = |extra: &[&str]| {
            cli().try_get_matches_from(
                ["modelpnt", "colab", "run", "--project", "quota-project"]
                    .into_iter()
                    .chain(extra.iter().copied()),
            )
        };
        assert!(parse(&["--code", "x", "--code-file", "x.py"]).is_err());
        let run = |extra: &[&str]| {
            let args = Args::from_arg_matches(&parse(extra).unwrap()).unwrap();
            let Some(Command::Colab(run)) = args.command else {
                panic!()
            };
            run
        };
        // Source or a batch recipe, exactly one.
        assert!(run(&[]).arguments(None).is_err());
        assert!(run(&["--code", "x"]).arguments(Some("recipe.ini")).is_err());
        let (tool, fields) = run(&["--code", "print(42)"]).arguments(None).unwrap();
        assert_eq!(tool, "run_colab");
        assert_eq!(
            fields,
            json!({"project":"quota-project","code":"print(42)","highmem":false,"detach":false,"renew":false,"exclusive":false,
                "confirm":false})
        );
        let (_, fields) = run(&["--detach", "--max-run-s", "3600", "--bucket", "b", "--prefix", "p"])
            .arguments(Some("recipe.ini"))
            .unwrap();
        assert_eq!(
            fields,
            json!({"project":"quota-project","recipe":"recipe.ini","highmem":false,"detach":true,
                "max_run_s":3600,"bucket":"b","prefix":"p","renew":false,"exclusive":false,"confirm":false})
        );
    }

    /// Fails when the CLI and the operation table disagree: a missing
    /// twin, an argument on one face only, a different default, a
    /// requirement or a choice. (IFACE-001, IFACE-007)
    #[test]
    fn the_cli_and_the_table_agree() {
        modelpnt::folders::sandbox_this_process();
        let cli = cli();
        assert!(cli.get_arguments().any(|a| a.get_id() == "recipe" && a.is_global_set()));
        for op in OPS.iter().filter(|op| !MCP_ONLY.contains(&op.name)) {
            let path = cli_path(op.name);
            let sub = sub(&cli, &path).unwrap_or_else(|| panic!("{} has no CLI twin `{}`", op.name, path.join(" ")));
            let has_text = op.params.iter().any(|p| p.name == "text");
            // Words only one face has, each for a reason: --yes is confirm;
            // a person may give a file where an agent gives text; install
            // --run registers with filepnt on this machine; --with-env-file
            // names the person's keys file, never an agent's to ask for; the
            // recipe is a global flag on the CLI.
            let cli_args: BTreeSet<&str> = sub
                .get_arguments()
                .map(|a| a.get_id().as_str())
                .filter(|id| !["help", "yes"].contains(id))
                .filter(|id| !(*id == "file" && has_text))
                .filter(|id| !(*id == "code_file" && op.name == "run_colab"))
                .filter(|id| !(["print", "run", "replace", "with_env_file"].contains(id) && op.name == "install"))
                // install's launch flags are spelled as `mcp` spells them:
                // --allow-X and --deny-X are the table's allow and deny.
                .map(|id| match (op.name, id) {
                    ("install", id) if id.starts_with("allow_") => "allow",
                    ("install", id) if id.starts_with("deny_") => "deny",
                    (_, id) => id,
                })
                .collect();
            let table_args: BTreeSet<&str> = op
                .params
                .iter()
                .map(|p| p.name)
                .filter(|n| !["confirm", "recipe"].contains(n))
                .collect();
            assert_eq!(
                cli_args,
                table_args,
                "{} and `{}` take different arguments",
                op.name,
                path.join(" ")
            );
            // `deploy` without --yes is plan_deploy, so it has --yes though
            // the plan needs no confirm.
            assert_eq!(
                sub.get_arguments().any(|a| a.get_id() == "yes"),
                op.param("confirm").is_some() || op.name == "plan_deploy",
                "{}: --yes and confirm disagree",
                op.name
            );
            for param in op.params.iter().filter(|p| table_args.contains(p.name)) {
                // install's deny is spelled as --deny-X flags, checked above.
                let Some(arg) = sub.get_arguments().find(|a| a.get_id() == param.name) else {
                    assert_eq!(
                        (op.name, param.name),
                        ("install", "deny"),
                        "no CLI argument for this parameter"
                    );
                    continue;
                };
                let defaults: Vec<String> = arg
                    .get_default_values()
                    .iter()
                    .map(|v| v.to_string_lossy().into_owned())
                    .collect();
                let want = match param.default {
                    Some(d) => default_text(d),
                    None if matches!(param.kind, Kind::Bool) => "false".to_string(),
                    None => String::new(),
                };
                // clap adds a flag's `false` only when it builds the command.
                let defaults = if defaults.is_empty() && matches!(param.kind, Kind::Bool) {
                    vec!["false".to_string()]
                } else {
                    defaults
                };
                assert_eq!(defaults.join(","), want, "{}.{}: defaults differ", op.name, param.name);
                // An experiment's text may come from a file instead.
                let required = arg.is_required_set() || (param.name == "text" && op.name.ends_with("_experiment"));
                assert_eq!(required, param.required, "{}.{}: required differs", op.name, param.name);
                if let Kind::Choice(choices) = param.kind {
                    let values: Vec<String> = arg
                        .get_possible_values()
                        .iter()
                        .map(|v| v.get_name().to_string())
                        .collect();
                    assert_eq!(values, choices.to_vec(), "{}.{}: choices differ", op.name, param.name);
                }
            }
        }
    }

    /// Every command, and every flag of it, says what it is. (IFACE-016)
    #[test]
    fn help_describes_every_command_and_flag() {
        modelpnt::folders::sandbox_this_process();
        fn walk(cmd: &clap::Command, path: &str, missing: &mut Vec<String>) {
            for arg in cmd.get_arguments().filter(|a| !a.is_hide_set()) {
                if arg.get_help().is_none() && arg.get_id() != "help" && arg.get_id() != "version" {
                    missing.push(format!("{path} {}", arg.get_id()));
                }
            }
            for sub in cmd.get_subcommands().filter(|s| s.get_name() != "help") {
                let here = format!("{path} {}", sub.get_name());
                if sub.get_about().is_none() {
                    missing.push(here.clone());
                }
                walk(sub, &here, missing);
            }
        }
        let mut cli = cli();
        cli.build();
        let mut missing = Vec::new();
        walk(&cli, "modelpnt", &mut missing);
        assert!(missing.is_empty(), "no help for: {missing:#?}");
    }

    /// Commands that are not operations an agent calls: the viewer, machine
    /// setup and the launcher are the person's (reasons at their
    /// definitions), and `tools` and `mcp` are MCP's own tools/list and the
    /// server itself. (IFACE-007)
    // Like the MCP server itself, only the local operator launches a connection owner.
    const HUMAN_ONLY: &[&str] = &["controller", "budget", "view", "check", "opencode", "secret", "config"];
    const FACES: &[&str] = &["tools", "mcp"];

    fn ops_on(ledger: Ledger) -> Ops {
        Ops {
            settings: Settings::default(),
            ledger,
            actor: "cli:script".into(),
            recipe: None,
            db_path: std::env::temp_dir().join("modelpnt-main-test.sqlite3"),
        }
    }

    fn every_power() -> Powers {
        Powers {
            lifecycle: true,
            deploy: true,
            bench: true,
            content: true,
            ..Powers::default()
        }
    }

    /// What MCP answers a tool call with: its text, and whether it failed.
    fn over_mcp(server: &mut mcp::Server, tool: &str, args: &Value) -> (String, bool) {
        let reply = server
            .answer(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                            "params": {"name": tool, "arguments": args}}))
            .unwrap();
        let result = &reply["result"];
        (
            result["content"][0]["text"].as_str().unwrap_or_default().to_string(),
            result["isError"] == true,
        )
    }

    /// What the CLI prints for the same call: `--json`, or the one-line
    /// error `main` prints.
    fn on_cli(ops: &Ops, tool: &str, args: &Value) -> Result<Value, String> {
        dispatch::call(
            ops,
            tool,
            args,
            For::Person {
                env_file: None,
                db: None,
            },
        )
        .map(modelpnt::table::shape)
        .map_err(|e| format!("{e:#}").split_whitespace().collect::<Vec<_>>().join(" "))
    }

    /// A value the table accepts for a parameter.
    fn valid(param: &Param) -> Value {
        match param.kind {
            Kind::Text => json!("x"),
            Kind::TextList => json!(["x"]),
            Kind::Int { min, .. } => json!(min),
            Kind::Bool => json!(true),
            Kind::Choice(choices) => json!(choices[0]),
            Kind::TextMap => json!({}),
        }
    }

    /// The command line for arguments given as an MCP call would give them.
    fn words(sub: &clap::Command, path: &[String], args: &Map<String, Value>) -> Vec<String> {
        // A list is its items, one word each.
        let text = |v: &Value| -> Vec<String> {
            match v {
                Value::Array(items) => items.iter().flat_map(|i| i.as_str().map(str::to_string)).collect(),
                Value::String(s) => vec![s.clone()],
                other => vec![other.to_string()],
            }
        };
        let mut words: Vec<String> = std::iter::once("modelpnt".to_string())
            .chain(path.iter().cloned())
            .collect();
        for arg in sub.get_positionals() {
            if let Some(value) = args.get(arg.get_id().as_str()) {
                words.extend(text(value));
            }
        }
        for arg in sub.get_arguments() {
            let (Some(long), Some(value)) = (arg.get_long(), args.get(arg.get_id().as_str())) else {
                continue;
            };
            words.push(format!("--{long}"));
            if !value.is_boolean() {
                words.extend(text(value));
            }
        }
        if args.get("confirm") == Some(&json!(true)) {
            words.push("--yes".into());
        }
        words
    }

    /// Every limit holds on both faces: the CLI takes the table's least and
    /// greatest value, and a value outside them is refused by the CLI
    /// itself or reaches the dispatcher, which refuses it in the very words
    /// MCP does. (IFACE-001, IFACE-007)
    #[test]
    fn every_limit_is_the_same_on_both_faces() {
        modelpnt::folders::sandbox_this_process();
        // CLI commands that act without the dispatcher, so their own flags
        // must hold the table's limits.
        const OWN_PATH: &[&str] = &["open_tunnel"];
        let cli = cli();
        let ops = ops_on(Ledger::in_memory().unwrap());
        let mut server = mcp::Server::new(ops_on(Ledger::in_memory().unwrap()), every_power());
        let mut checked = 0;
        for op in OPS.iter().filter(|op| !MCP_ONLY.contains(&op.name)) {
            let path = cli_path(op.name);
            let sub = sub(&cli, &path).unwrap();
            let mut required: Map<String, Value> = op
                .params
                .iter()
                .filter(|p| p.required && p.name != "confirm")
                .map(|p| (p.name.to_string(), valid(p)))
                .collect();
            if op.needs_confirm() {
                required.insert("confirm".into(), json!(true));
            }
            for param in op.params {
                let Kind::Int { min, max } = param.kind else { continue };
                let with = |n: i64| {
                    let mut args = required.clone();
                    args.insert(param.name.into(), json!(n));
                    args
                };
                let parses = |n: i64| cli.clone().try_get_matches_from(words(sub, &path, &with(n))).is_ok();
                let what = format!("{}.{}", op.name, param.name);
                assert!(parses(min), "{what}: the CLI refuses {min}, which the table allows");
                assert!(parses(max), "{what}: the CLI refuses {max}, which the table allows");
                for outside in [min.checked_sub(1), max.checked_add(1)].into_iter().flatten() {
                    checked += 1;
                    if !parses(outside) {
                        continue;
                    }
                    assert!(
                        !OWN_PATH.contains(&op.name),
                        "{what}: the CLI takes {outside}, outside {min} to {max}, and does not check it"
                    );
                    let args = Value::Object(with(outside));
                    let cli_says = on_cli(&ops, op.name, &args).unwrap_err();
                    assert!(cli_says.contains(&format!("from {min} to {max}")), "{what}: {cli_says}");
                    assert_eq!(over_mcp(&mut server, op.name, &args), (cli_says, true), "{what}");
                }
            }
        }
        assert!(checked > 10, "only {checked} limits were tried");
    }

    /// The same arguments, refused through the CLI's dispatcher and over
    /// MCP, are refused in the same words. (IFACE-001)
    #[test]
    fn the_same_bad_call_is_refused_alike_on_both_faces() {
        modelpnt::folders::sandbox_this_process();
        let ops = ops_on(Ledger::in_memory().unwrap());
        let mut server = mcp::Server::new(ops_on(Ledger::in_memory().unwrap()), every_power());
        for (tool, args) in [
            ("show_log", json!({"tail": 5})),
            ("show_log", json!({"lines": "many"})),
            ("run_benchmark", json!({"confirm": true})),
            ("run_benchmark", json!({"profile": "huge", "confirm": true})),
            ("restart", json!({})),
            ("switch", json!({"runtime": "vllm", "confirm": false})),
            ("list_events", json!({"cursor": "made-up"})),
            ("show_experiment", json!({"run_id": 7})),
        ] {
            let cli_says = on_cli(&ops, tool, &args).unwrap_err();
            assert_eq!(over_mcp(&mut server, tool, &args), (cli_says, true), "{tool} {args}");
        }
    }

    /// The same call on the same ledger gives the same result on both
    /// faces, paging included: CLI `--json` is what MCP returns. These
    /// results hold no machine setup or person-written text, the only
    /// things MCP takes out. (IFACE-001)
    #[test]
    fn the_same_call_gives_the_same_result_on_both_faces() {
        modelpnt::folders::sandbox_this_process();
        let path = std::env::temp_dir().join(format!("modelpnt-faces-{}.sqlite3", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let ops = Ops {
            db_path: path.clone(),
            ..ops_on(Ledger::open(&path).unwrap())
        };
        ops.ledger
            .save_deployment(&Deployment {
                name: "alpha".into(),
                provider: "runpod".into(),
                recipe: DEFAULT_RECIPE.into(),
                runtime: "qwengine".into(),
                resource_id: "pod123".into(),
                status: Some("RUNNING".into()),
                ..Deployment::default()
            })
            .unwrap();
        for kind in ["deploy", "stop", "start"] {
            ops.ledger.record("cli", Some("alpha"), kind, "ok", json!({})).unwrap();
        }
        let mut server = mcp::Server::new(
            Ops {
                db_path: path.clone(),
                ..ops_on(Ledger::open(&path).unwrap())
            },
            every_power(),
        );
        let mut calls = vec![
            ("status", json!({})),
            ("list_deployments", json!({})),
            ("list_recipes", json!({"limit": 1})),
            ("list_events", json!({"name": "alpha", "limit": 2})),
            ("list_benchmarks", json!({})),
        ];
        let mut seen_cursor = false;
        while let Some((tool, args)) = calls.pop() {
            let cli_says = on_cli(&ops, tool, &args).unwrap();
            let (text, failed) = over_mcp(&mut server, tool, &args);
            assert!(!failed, "{tool}: {text}");
            let mut mcp_says = serde_json::from_str::<Value>(&text).unwrap();
            // The one addition a face makes: the server describes itself.
            if tool == "status" {
                assert!(mcp_says.as_object_mut().unwrap().remove("server").is_some());
            }
            assert_eq!(mcp_says, cli_says, "{tool} {args}");
            // Follow a page's cursor on both faces too.
            if let Some(cursor) = cli_says["next_cursor"].as_str() {
                seen_cursor = true;
                let mut next = args.clone();
                next["cursor"] = json!(cursor);
                calls.push((tool, next));
            }
        }
        assert!(seen_cursor, "no call paged");
        drop((ops, server));
        let _ = std::fs::remove_file(&path);
    }

    /// Every CLI command is an operation in the table, so it has an MCP
    /// twin, unless it is the person's own; and the person's own are not
    /// in what an MCP server lists or answers. (IFACE-007)
    #[test]
    fn every_cli_command_has_an_mcp_twin_but_the_human_only_ones() {
        modelpnt::folders::sandbox_this_process();
        fn leaves(cmd: &clap::Command, path: Vec<String>, out: &mut Vec<Vec<String>>) {
            let subs: Vec<&clap::Command> = cmd.get_subcommands().filter(|s| s.get_name() != "help").collect();
            if subs.is_empty() {
                out.push(path.clone());
            }
            for sub in subs {
                let mut here = path.clone();
                here.push(sub.get_name().to_string());
                leaves(sub, here, out);
            }
        }
        let cli = cli();
        let mut commands = Vec::new();
        leaves(&cli, Vec::new(), &mut commands);
        let twins: Vec<Vec<String>> = OPS
            .iter()
            .filter(|op| !MCP_ONLY.contains(&op.name))
            .map(|op| cli_path(op.name))
            .collect();
        for word in HUMAN_ONLY.iter().chain(FACES) {
            assert!(
                cli.find_subcommand(word).is_some(),
                "`{word}` is listed here but is no command"
            );
        }
        for command in &commands {
            if HUMAN_ONLY.contains(&command[0].as_str()) || FACES.contains(&command[0].as_str()) {
                continue;
            }
            assert!(twins.contains(command), "`{}` has no MCP twin", command.join(" "));
        }

        let mut server = mcp::Server::new(ops_on(Ledger::in_memory().unwrap()), every_power());
        let listed = server
            .answer(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}))
            .unwrap();
        let tools: Vec<&str> = listed["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap())
            .collect();
        assert_eq!(tools.len(), OPS.len());
        for tool in &tools {
            let words: Vec<&str> = tool.split('_').collect();
            assert!(
                !HUMAN_ONLY
                    .iter()
                    .any(|h| words.contains(h) || words.contains(&h.trim_end_matches('s'))),
                "`{tool}` is a human-only command over MCP"
            );
        }
        for word in HUMAN_ONLY {
            let reply = server
                .answer(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                                "params": {"name": word, "arguments": {}}}))
                .unwrap();
            assert_eq!(reply["error"]["code"], -32602, "{word}: {reply}");
        }
    }

    /// Flags carry their unit: anything that is a length of time ends in
    /// it, as `--timeout-s` and `--interval-s` do. (IFACE-002)
    #[test]
    fn durations_name_their_unit_on_the_cli() {
        modelpnt::folders::sandbox_this_process();
        fn walk(cmd: &clap::Command, path: &str, flags: &mut Vec<(String, String)>) {
            for arg in cmd.get_arguments() {
                if let Some(long) = arg.get_long() {
                    flags.push((path.to_string(), long.to_string()));
                }
            }
            for sub in cmd.get_subcommands() {
                walk(sub, &format!("{path} {}", sub.get_name()), flags);
            }
        }
        let mut flags = Vec::new();
        walk(&cli(), "modelpnt", &mut flags);
        const TIME: &[&str] = &[
            "timeout", "interval", "wait", "delay", "duration", "window", "ttl", "age",
        ];
        const UNITS: &[&str] = &["s", "ms", "minutes", "hours", "days"];
        for (path, flag) in &flags {
            let words: Vec<&str> = flag.split('-').collect();
            if words.iter().any(|w| TIME.contains(w)) {
                assert!(
                    UNITS.contains(words.last().unwrap()),
                    "{path} --{flag} is a length of time without its unit"
                );
            }
        }
        for (command, flag) in [("modelpnt wait", "timeout-s"), ("modelpnt fanout", "interval-s")] {
            assert!(
                flags.contains(&(command.to_string(), flag.to_string())),
                "{command} --{flag}"
            );
        }
    }

    /// A yes-or-no question, as restart and switch ask it: at a terminal
    /// the person's answer decides; anywhere else nothing is asked or read
    /// and the answer is no, which the dispatcher then refuses. (IFACE-023)
    #[test]
    fn restart_and_switch_ask_at_a_terminal_and_nowhere_else() {
        modelpnt::folders::sandbox_this_process();
        let question = "Restart qwen4? Requests in flight fail.";
        let ask = |at_terminal: bool, typed: &str| {
            let mut input = io::Cursor::new(typed.as_bytes().to_vec());
            let mut shown = Vec::new();
            let yes = ask_yes_at(at_terminal, &mut input, &mut shown, question).unwrap();
            (yes, String::from_utf8(shown).unwrap(), input.position())
        };
        assert_eq!(
            ask(false, "y\n"),
            (false, String::new(), 0),
            "off a terminal, nothing is asked"
        );
        let prompt = format!("{question} [y/N] ");
        for typed in ["y\n", "Y\n", "yes\n", "Yes\n", " y \r\n"] {
            let (yes, shown, _) = ask(true, typed);
            assert!(yes, "{typed:?}");
            assert_eq!(shown, prompt);
        }
        for typed in ["\n", "n\n", "no\n", "yess\n", ""] {
            let (yes, shown, _) = ask(true, typed);
            assert!(!yes, "{typed:?} is not yes");
            assert_eq!(shown, prompt);
        }
        // An answer of no is a call without confirm, which is refused.
        let ops = ops_on(Ledger::in_memory().unwrap());
        for (tool, args) in [
            ("restart", json!({"confirm": false})),
            ("switch", json!({"runtime": "vllm", "confirm": false})),
        ] {
            assert!(on_cli(&ops, tool, &args).unwrap_err().contains("--yes"), "{tool}");
        }
    }

    /// `view` off a terminal is refused, pointing at the text overview.
    /// (IFACE-014)
    #[test]
    fn view_needs_a_terminal() {
        modelpnt::folders::sandbox_this_process();
        let error = view(&Ledger::in_memory().unwrap(), false).unwrap_err().to_string();
        assert!(
            error.contains("needs a terminal") && error.contains("modelpnt status"),
            "{error}"
        );
    }

    /// Source text with comments and string and character literals taken
    /// out, so only code is left to search.
    fn code_only(source: &str) -> String {
        let chars: Vec<char> = source.chars().collect();
        let mut out = String::new();
        let mut i = 0;
        while i < chars.len() {
            match chars[i] {
                '/' if chars.get(i + 1) == Some(&'/') => {
                    while i < chars.len() && chars[i] != '\n' {
                        i += 1;
                    }
                }
                '"' => {
                    i += 1;
                    while i < chars.len() && chars[i] != '"' {
                        i += if chars[i] == '\\' { 2 } else { 1 };
                    }
                    i += 1;
                    out.push_str("\"\"");
                }
                '\'' if chars.get(i + 2) == Some(&'\'') => i += 3,
                '\'' if chars.get(i + 1) == Some(&'\\') => {
                    i += 2;
                    while i < chars.len() && chars[i] != '\'' {
                        i += 1;
                    }
                    i += 1;
                }
                c => {
                    out.push(c);
                    i += 1;
                }
            }
        }
        out
    }

    /// What in `code` names a provider: a path into one provider's module,
    /// or one of the types that module declares.
    fn provider_names_in(code: &str, modules: &[String], types: &[String]) -> Vec<String> {
        let code = code_only(code);
        let words: Vec<&str> = code
            .split(|c: char| !(c.is_alphanumeric() || c == '_' || c == ':'))
            .filter(|w| !w.is_empty())
            .collect();
        let mut found = Vec::new();
        for word in words {
            let parts: Vec<&str> = word.split("::").collect();
            for (at, part) in parts.iter().enumerate() {
                let is_module = modules.iter().any(|m| m == part) && at + 1 < parts.len();
                if is_module || types.iter().any(|t| t == part) {
                    found.push(word.to_string());
                }
            }
        }
        found
    }

    /// The CLI, MCP and the viewer reach providers only through the
    /// Provider interface: none of their code names a provider's module or
    /// a type it declares. (PROV-001)
    #[test]
    fn the_faces_name_no_provider() {
        modelpnt::folders::sandbox_this_process();
        let index = include_str!("provider/mod.rs");
        let modules: Vec<String> = index
            .lines()
            .filter_map(|l| l.trim().strip_prefix("pub mod ")?.strip_suffix(';'))
            .map(str::to_string)
            .collect();
        assert_eq!(
            modules,
            ["google", "runpod"],
            "a provider was added: list its source below"
        );
        let mut types = Vec::new();
        for source in [include_str!("provider/google.rs"), include_str!("provider/runpod.rs")] {
            for line in source.lines() {
                for kind in ["pub struct ", "pub enum ", "pub trait ", "pub type "] {
                    if let Some(rest) = line.trim().strip_prefix(kind) {
                        let name: String = rest.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
                        types.push(name);
                    }
                }
            }
        }
        assert!(types.contains(&"Runpod".to_string()) && types.contains(&"Google".to_string()));
        // The check itself finds a provider named in code, and not in text.
        assert!(!provider_names_in("let p = provider::runpod::Runpod::new(&s)?;", &modules, &types).is_empty());
        assert!(!provider_names_in("fn f(g: &Google) {}", &modules, &types).is_empty());
        assert!(
            provider_names_in(
                "// Runpod's API\nlet n = \"google\"; let p = provider::by_name(n, s);",
                &modules,
                &types
            )
            .is_empty()
        );
        for (face, source) in [
            ("main.rs", include_str!("main.rs")),
            ("config_cli.rs", include_str!("config_cli.rs")),
            ("text.rs", include_str!("text.rs")),
            ("mcp.rs", include_str!("mcp.rs")),
            ("dispatch.rs", include_str!("dispatch.rs")),
            ("table.rs", include_str!("table.rs")),
            ("tui/mod.rs", include_str!("tui/mod.rs")),
            ("tui/theme.rs", include_str!("tui/theme.rs")),
        ] {
            let found = provider_names_in(source, &modules, &types);
            assert!(found.is_empty(), "{face} names a provider: {found:?}");
        }
    }

    /// The binary's unit tests link the library built without its own
    /// test sandbox: each test here and in config_cli.rs turns it on
    /// first, so none reads the person's config, keyring or programs.
    /// (family test rule)
    #[test]
    fn every_binary_test_runs_in_the_sandbox() {
        modelpnt::folders::sandbox_this_process();
        for (name, source) in [
            ("main.rs", include_str!("main.rs")),
            ("config_cli.rs", include_str!("config_cli.rs")),
        ] {
            let source = source.replace("\r\n", "\n");
            let tests = &source[source.find("#[cfg(test)]\nmod tests").expect("a tests module")..];
            let mut count = 0;
            for (at, _) in tests.match_indices("    #[test]\n") {
                let rest = &tests[at..];
                let body = &rest[rest.find(") {\n").unwrap() + 4..];
                let first = body.lines().next().unwrap().trim();
                assert_eq!(
                    first, "modelpnt::folders::sandbox_this_process();",
                    "a test in {name} starts outside the sandbox"
                );
                count += 1;
            }
            assert!(count > 0, "{name}'s tests were found");
        }
        assert!(modelpnt::folders::sandbox().is_some());
        assert!(!modelpnt::secrets::enabled());
    }
}

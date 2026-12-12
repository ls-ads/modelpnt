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

#[derive(Parser)]
#[command(
    version,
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

/// MCP `verb_noun` is CLI `noun verb`; a domain verb is the same word on
/// both faces. (IFACE-002)
/// Ask a yes-or-no question at a terminal; anywhere else the answer is no.
fn ask_yes(question: &str) -> Result<bool> {
    if !io::stdin().is_terminal() || !io::stderr().is_terminal() {
        return Ok(false);
    }
    eprint!("{question} [y/N] ");
    io::stderr().flush()?;
    let mut answer = String::new();
    io::stdin().read_line(&mut answer)?;
    Ok(matches!(answer.trim(), "y" | "Y" | "yes" | "Yes"))
}

fn cli_path(op: &str) -> Vec<String> {
    const DOMAIN: &[&str] = &[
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
    let noun = noun.strip_suffix('s').unwrap_or(noun);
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
        /// Allow start, stop, restart and switch.
        #[arg(long)]
        allow_lifecycle: bool,
        /// Allow deploy, fanout, terminate and volume add (they spend money).
        #[arg(long)]
        allow_deploy: bool,
        /// Allow benchmark runs (and experiments with --allow-lifecycle).
        #[arg(long)]
        allow_bench: bool,
        /// Allow content: engine logs, which can echo prompts.
        #[arg(long)]
        allow_content: bool,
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
    Recipe(ListOnly),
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
        #[arg(long, value_delimiter = ',', value_parser = clap::builder::PossibleValuesParser::new(Power::WORDS))]
        allow: Vec<String>,
        /// Run the registration instead of printing it (filepnt).
        #[arg(long)]
        run: bool,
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
    match run() {
        Ok(code) => ExitCode::from(code),
        Err(error) => {
            let line = format!("{error:#}").split_whitespace().collect::<Vec<_>>().join(" ");
            eprintln!("modelpnt: {line}");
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
        match Ledger::open_existing(&db_path) {
            Ok(ledger) => (ledger, true),
            Err(error) if error.is::<modelpnt::ledger::NotReady>() => (Ledger::in_memory()?, false),
            Err(error) => return Err(error),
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
    let person = install::For::Person {
        env_file: env_file.as_deref(),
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
        Command::View => {
            if !io::stdout().is_terminal() {
                bail!("view needs a terminal; `modelpnt status` gives the overview as text");
            }
            tui::run(&ops.ledger)?
        }
        Command::Status => print(&call("status", json!({}))?),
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
        } => {
            let powers = Powers {
                lifecycle: allow_lifecycle,
                deploy: allow_deploy,
                bench: allow_bench,
                content: allow_content,
            };
            // Both halves of a grant, or the server does not start. (IFACE-009)
            let granted: Vec<Power> = Power::ALL.into_iter().filter(|p| powers.has(*p)).collect();
            let (file, allowed, missing) = config_cli::missing_allowances(&ops.db_path, &granted)?;
            if !missing.is_empty() {
                let words: Vec<&str> = missing.iter().map(|p| p.word()).collect();
                // `--allow` states the whole list, so the fix keeps what is
                // already allowed. (A4)
                let whole: Vec<&str> = allowed
                    .iter()
                    .map(String::as_str)
                    .chain(words.iter().copied())
                    .collect();
                bail!(
                    "{} granted at launch, but {} does not allow {} for this ledger: run `modelpnt config set ledger --allow {}` \
                     in a terminal (it asks you to type the ledger's full path)",
                    missing.iter().map(|p| p.flag()).collect::<Vec<_>>().join(" "),
                    file.display(),
                    words.join(", "),
                    whole.join(",")
                );
            }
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
        Command::Recipe(ListOnly::List(page)) => print(&call("list_recipes", page.args())?),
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
            run,
        } => {
            let name = &deployment.name;
            if run && target == "filepnt" {
                print(&install::run_filepnt(&ops, name, env_file.as_deref())?)
            } else if run {
                bail!("--run works for filepnt; for {target}, follow the printed steps");
            } else {
                let allow = (!allow.is_empty()).then_some(allow);
                print(&call(
                    "install",
                    with_name(name, json!({"target": target, "allow": allow})),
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
    use modelpnt::table::{Default, Kind, MCP_ONLY, OPS};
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

    /// Fails when the CLI and the operation table disagree: a missing
    /// twin, an argument on one face only, a different default, a
    /// requirement or a choice. (IFACE-001, IFACE-007)
    #[test]
    fn the_cli_and_the_table_agree() {
        let cli = cli();
        assert!(cli.get_arguments().any(|a| a.get_id() == "recipe" && a.is_global_set()));
        for op in OPS.iter().filter(|op| !MCP_ONLY.contains(&op.name)) {
            let path = cli_path(op.name);
            let sub = sub(&cli, &path).unwrap_or_else(|| panic!("{} has no CLI twin `{}`", op.name, path.join(" ")));
            let has_text = op.params.iter().any(|p| p.name == "text");
            // Words only one face has, each for a reason: --yes is confirm;
            // a person may give a file where an agent gives text; install
            // --run registers with filepnt on this machine; the recipe is a
            // global flag on the CLI.
            let cli_args: BTreeSet<&str> = sub
                .get_arguments()
                .map(|a| a.get_id().as_str())
                .filter(|id| !["help", "yes"].contains(id))
                .filter(|id| !(*id == "file" && has_text))
                .filter(|id| !(*id == "run" && op.name == "install"))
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
                op.needs_confirm() || op.name == "plan_deploy",
                "{}: --yes and confirm disagree",
                op.name
            );
            for param in op.params.iter().filter(|p| table_args.contains(p.name)) {
                let arg = sub.get_arguments().find(|a| a.get_id() == param.name).unwrap();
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
}

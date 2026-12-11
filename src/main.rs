use std::{
    collections::BTreeMap,
    fs,
    io::{self, IsTerminal},
    path::PathBuf,
    process::ExitCode,
    sync::OnceLock,
    time::Duration,
};

use anyhow::{Context, Result, bail};
use clap::{CommandFactory, Parser, Subcommand};
use serde_json::{Value, json};

mod config_cli;

use modelpnt::{
    bench, cli_deploy, endpoint, experiment, fanout, folders, install,
    ledger::Ledger,
    load_config,
    mcp::{self, Powers},
    ops::{DEFAULT_NAME, DEFAULT_RECIPE, DeployOptions, Ops},
    provider::Action,
    secrets,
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
    /// A dotenv file with RUNPOD_API_KEY, QW_API_KEY, SSH_KEY_PATH, ... (or MODELPNT_ENV_FILE).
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

/// The deployment a command acts on. (family convention 3.1: target after
/// the verb)
#[derive(clap::Args)]
struct Target {
    /// Deployment name.
    #[arg(default_value = DEFAULT_NAME)]
    name: String,
}

// CLI `noun verb` is MCP `verb_noun`; a domain verb with no noun is the
// same word on both faces. (IFACE-002)
#[derive(Subcommand)]
enum Command {
    /// Open the viewer (the default on a terminal).
    View,
    /// An overview from the ledger, with no provider call.
    Status,
    /// The operations an agent can call, with the powers each needs.
    Tools,
    /// Serve MCP on stdio for an agent harness.
    Mcp {
        /// Allow start, stop, restart and switch.
        #[arg(long)]
        allow_lifecycle: bool,
        /// Allow deploy, fanout and terminate (they spend money).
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
        #[arg(long, required = true)]
        yes: bool,
        #[arg(long)]
        runtime: Option<String>,
        /// A preset ID, name or file to deploy exactly.
        #[arg(long)]
        preset: Option<String>,
        #[arg(long)]
        data_center: Option<String>,
        #[arg(long)]
        volume_id: Option<String>,
    },
    /// Record an existing Pod as a deployment.
    Adopt {
        #[command(flatten)]
        target: Target,
        #[arg(long)]
        pod_id: String,
    },
    /// Start a stopped Pod.
    Start(Target),
    /// Stop the Pod, keeping its volume.
    Stop(Target),
    /// Restart the container.
    Restart(Target),
    /// Delete the Pod; its volume stays.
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
    /// Data centers and their stock for the recipe's GPU.
    #[command(subcommand)]
    Location(ListOnly),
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
        /// Run the registration instead of printing it (filepnt).
        #[arg(long)]
        run: bool,
    },
    /// Start OpenCode against the private endpoint.
    Opencode {
        /// Deployment name.
        #[arg(long, default_value = DEFAULT_NAME)]
        name: String,
        #[arg(long)]
        runtime: Option<String>,
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Secrets in the OS credential store: list, set, delete, import.
    #[command(subcommand)]
    Secrets(SecretsCommand),
    /// Per-user machine setup: how keys are named, defaults, agent powers per ledger.
    #[command(subcommand)]
    Config(config_cli::ConfigCommand),
}

#[derive(Subcommand)]
enum ListOnly {
    List,
}

#[derive(Subcommand)]
enum DeploymentCommand {
    /// Deployments recorded in the ledger.
    List,
    /// Ask the provider for a deployment's state and cost, and record it.
    Show(Target),
}

#[derive(Subcommand)]
enum EventCommand {
    /// Newest first; give a deployment name to see only its events.
    List {
        name: Option<String>,
        #[arg(long, default_value_t = 50)]
        limit: u32,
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
    /// Hold the tunnel open until interrupted.
    Open(Target),
}

#[derive(Subcommand)]
enum VolumeCommand {
    List,
    /// Create the model cache volume.
    Add {
        #[arg(long)]
        data_center: Option<String>,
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
        #[arg(long, default_value = "off")]
        reasoning: String,
    },
    /// Read report folders (ours or GuideLLM 0.9) into the ledger.
    Import { dirs: Vec<PathBuf> },
    /// Benchmark summaries, newest first.
    List {
        #[arg(long, default_value_t = 50)]
        limit: u32,
    },
}

#[derive(Subcommand)]
enum SecretsCommand {
    /// Where each secret comes from (never its value).
    List,
    /// Store a secret, typed without echo or piped on standard input.
    Set { name: String },
    /// Remove a stored secret.
    Delete { name: String },
    /// Copy the secrets in the --env-file into the store, without printing them.
    Import,
}

#[derive(Subcommand)]
enum PresetCommand {
    List,
    /// A preset's canonical text: save it to a file to share it.
    Show {
        preset: String,
    },
    /// Add a preset from a shared file, or from what a deployment (or the
    /// recipe) would use, with changes. Adding the same text again is a no-op.
    Add {
        #[command(flatten)]
        target: Target,
        /// A shared preset file to read instead.
        #[arg(long, conflicts_with_all = ["runtime", "set"])]
        file: Option<PathBuf>,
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
    Plan {
        file: PathBuf,
    },
    /// Run every variant (reconfigures the deployment; spends GPU time).
    Run {
        file: PathBuf,
        #[arg(long, required = true)]
        yes: bool,
    },
    /// Run a recorded experiment again from its stored text.
    Rerun {
        run_id: i64,
        #[arg(long, required = true)]
        yes: bool,
    },
    List,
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
    let args = Args::parse();
    JSON.set(args.json).ok();
    let env_file = args
        .env_file
        .clone()
        .or_else(|| std::env::var_os("MODELPNT_ENV_FILE").map(PathBuf::from));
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
    // An MCP server learns its client's name at initialize.
    let actor = if matches!(args.command, Some(Command::Mcp { .. })) {
        "mcp".to_string()
    } else {
        "cli".to_string()
    };
    let ops = Ops {
        settings: Settings::load(env_file.as_deref())?,
        ledger: Ledger::open(&db_path)?,
        actor,
        recipe: args.recipe.clone(),
        db_path,
    };
    let recipe_name = args.recipe.as_deref().unwrap_or(DEFAULT_RECIPE);
    let Some(command) = args.command else {
        if !io::stdout().is_terminal() {
            eprintln!("{}", Args::command().render_usage());
            eprintln!("modelpnt: with no command modelpnt opens the viewer, which needs a terminal");
            return Ok(2);
        }
        tui::run(&ops.ledger)?;
        return Ok(0);
    };
    match command {
        Command::View => {
            if !io::stdout().is_terminal() {
                bail!("view needs a terminal; `modelpnt status` gives the overview as text");
            }
            tui::run(&ops.ledger)?
        }
        Command::Status => print(&ops.status()?),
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
            let missing = config_cli::missing_allowances(&ops.db_path, &granted)?;
            if !missing.is_empty() {
                let words: Vec<&str> = missing.iter().map(|p| p.word()).collect();
                bail!(
                    "{} granted at launch, but this ledger does not allow {}: run `modelpnt config set ledger --allow {}` \
                     in a terminal (it asks you to type the ledger's name)",
                    missing.iter().map(|p| p.flag()).collect::<Vec<_>>().join(" "),
                    words.join(", "),
                    words.join(",")
                );
            }
            let mut server = mcp::Server::new(ops, powers);
            server
                .serve(io::stdin().lock(), io::stdout().lock())
                .context("the connection to the agent failed")?;
        }
        Command::Deploy {
            target,
            yes: _,
            runtime,
            preset,
            data_center,
            volume_id,
        } => print(&cli_deploy(
            &ops,
            &target.name,
            args.recipe.as_deref(),
            preset.as_deref(),
            DeployOptions {
                runtime,
                data_center,
                volume_id,
            },
        )?),
        Command::Adopt { target, pod_id } => print(&ops.adopt(&target.name, &pod_id, recipe_name)?),
        Command::Start(t) => print(&ops.act(&t.name, Action::Start)?),
        Command::Stop(t) => print(&ops.act(&t.name, Action::Stop)?),
        Command::Restart(t) => print(&ops.act(&t.name, Action::Restart)?),
        Command::Terminate { target, .. } => print(&ops.act(&target.name, Action::Terminate)?),
        Command::Switch { target, runtime } => print(&ops.switch(&target.name, &runtime)?),
        Command::Diagnose(t) => {
            let d = ops.diagnose(&t.name)?;
            let text: Vec<&str> = ["gpu", "memory", "volume"]
                .iter()
                .map(|k| d[*k].as_str().unwrap_or_default())
                .collect();
            print_as(&d, Some(&text.join("\n\n")));
        }
        Command::Wait { target, timeout_s } => {
            print(&endpoint::wait(&ops, &target.name, Duration::from_secs(timeout_s))?)
        }
        Command::Smoke(t) => print(&endpoint::smoke(&ops, &t.name)?),
        Command::Fanout {
            target,
            yes: _,
            regions,
            runtime,
            interval_s,
            cleanup,
        } => print(&fanout::search(
            &ops,
            fanout::Request {
                name: &target.name,
                recipe: recipe_name,
                runtime: runtime.as_deref(),
                selectors: regions,
                interval: Duration::from_secs(interval_s),
                cleanup,
            },
        )?),
        Command::Deployment(DeploymentCommand::List) => print(&ops.deployments()?),
        Command::Deployment(DeploymentCommand::Show(t)) => print(&ops.show_deployment(&t.name)?),
        Command::Recipe(ListOnly::List) => print(&ops.recipes()?),
        Command::Event(EventCommand::List { name, limit }) => print(&ops.events(name.as_deref(), limit)?),
        Command::Log(LogCommand::Show { target, lines }) => {
            let log = ops.logs(&target.name, lines)?;
            print_as(&json!({"log": log}), Some(&log));
        }
        Command::Tunnel(TunnelCommand::Open(t)) => {
            let plan = tunnel::plan(&ops, &t.name)?;
            return child("ssh", tunnel::run(&ops, &t.name, &plan)?);
        }
        Command::Volume(VolumeCommand::List) => print(&ops.volumes()?),
        Command::Volume(VolumeCommand::Add { data_center }) => {
            print(&ops.volume_create(recipe_name, data_center.as_deref())?)
        }
        Command::Location(ListOnly::List) => {
            let sites = ops.locations(recipe_name)?;
            let text = fanout::stock_table(sites.as_array().map(Vec::as_slice).unwrap_or_default());
            print_as(&sites, Some(&text));
        }
        Command::Benchmark(BenchmarkCommand::Run {
            target,
            profile,
            seconds,
            input_tokens,
            reasoning,
        }) => print(&bench::run(
            &ops,
            &target.name,
            &bench::RunOptions {
                profile,
                seconds,
                input_tokens,
                reasoning,
                experiment_run: None,
                variant: None,
            },
        )?),
        Command::Benchmark(BenchmarkCommand::Import { dirs }) => {
            let mut out = Vec::new();
            for dir in dirs {
                out.push(json!({"report": dir, "strategies": bench::import(&ops, &dir, None)?}));
            }
            print(&json!(out));
        }
        Command::Benchmark(BenchmarkCommand::List { limit }) => print(&json!(ops.ledger.benchmarks(limit)?)),
        Command::Preset(PresetCommand::List) => print(&json!(ops.ledger.configs()?)),
        Command::Preset(PresetCommand::Show { preset }) => {
            let shown = mcp::show_preset(&ops, &preset)?;
            print_as(&shown, shown["text"].as_str());
        }
        Command::Preset(PresetCommand::Add {
            file: Some(file),
            label,
            ..
        }) => {
            let config = load_config(&ops, &file.to_string_lossy())?;
            config.check(&ops.recipe_named(&config.recipe)?)?;
            ops.ledger
                .save_config(&config.id(), label.as_deref(), &config.to_text())?;
            ops.ledger
                .record(&ops.actor, None, "preset-add", "ok", json!({"preset": config.id()}))?;
            print(&json!({"preset_id": config.id()}));
        }
        Command::Preset(PresetCommand::Add {
            target,
            label,
            runtime,
            set,
            ..
        }) => print(&mcp::save_config(
            &ops,
            &target.name,
            runtime.as_deref(),
            label.as_deref(),
            &parse_sets(&set)?,
        )?),
        Command::Experiment(ExperimentCommand::Plan { file }) => print(&experiment::describe(
            &ops,
            &experiment::parse(&fs::read_to_string(&file)?)?,
        )?),
        Command::Experiment(ExperimentCommand::Run { file, .. }) => print(&experiment::run(
            &ops,
            &experiment::parse(&fs::read_to_string(&file)?)?,
        )?),
        Command::Experiment(ExperimentCommand::Rerun { run_id, .. }) => {
            let recorded = ops
                .ledger
                .experiment(run_id)?
                .with_context(|| format!("there is no experiment run {run_id}"))?;
            print(&experiment::run(
                &ops,
                &experiment::parse(recorded["text"].as_str().unwrap_or_default())?,
            )?)
        }
        Command::Experiment(ExperimentCommand::List) => print(&json!(ops.ledger.experiments(100)?)),
        Command::Experiment(ExperimentCommand::Show { run_id }) => {
            let mut recorded = ops
                .ledger
                .experiment(run_id)?
                .with_context(|| format!("there is no experiment run {run_id}"))?;
            recorded["benchmarks"] = json!(ops.ledger.experiment_benchmarks(run_id)?);
            print(&recorded)
        }
        Command::Install {
            target,
            deployment,
            run,
        } => {
            let name = &deployment.name;
            if run && target == "filepnt" {
                print(&install::run_filepnt(&ops, name, env_file.as_deref())?)
            } else if run {
                bail!("--run works for filepnt; for {target}, follow the printed steps");
            } else {
                print(&install::snippet(
                    &ops,
                    name,
                    &target,
                    install::For::Person {
                        env_file: env_file.as_deref(),
                    },
                )?)
            }
        }
        Command::Opencode { name, runtime, args } => {
            return child(
                "opencode",
                install::launch_opencode(&ops, &name, runtime.as_deref(), &args)?,
            );
        }
        Command::Secrets(command) => print(&secrets_command(&ops, command, env_file.as_deref())?),
        Command::Config(_) => unreachable!("config runs before settings load"),
    }
    Ok(0)
}

/// `modelpnt secrets`: names and where they come from, never values. Each
/// change is recorded in the ledger by name. (SAFE-004)
fn secrets_command(ops: &Ops, command: SecretsCommand, env_file: Option<&std::path::Path>) -> Result<Value> {
    let store_off = || -> Result<()> {
        if !secrets::enabled() {
            bail!("MODELPNT_KEYRING=off: the credential store is not used");
        }
        Ok(())
    };
    let record = |kind: &str, names: &[&str]| ops.ledger.record(&ops.actor, None, kind, "ok", json!({"names": names}));
    Ok(match command {
        SecretsCommand::List => {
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
        SecretsCommand::Set { name } => {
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
        SecretsCommand::Delete { name } => {
            store_off()?;
            let removed = secrets::delete(&name)?;
            record("secret-delete", &[&name])?;
            json!({"deleted": name, "was_stored": removed})
        }
        SecretsCommand::Import => {
            store_off()?;
            let path = env_file.context("name the file with --env-file or MODELPNT_ENV_FILE")?;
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
                   `modelpnt secrets list`"})
        }
    })
}

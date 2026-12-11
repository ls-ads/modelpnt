use std::{
    collections::BTreeMap,
    fs,
    io::{self, IsTerminal},
    path::PathBuf,
    process::ExitCode,
    time::Duration,
};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use serde_json::{Value, json};

use modelpnt::{
    bench, cli_deploy, endpoint, experiment, fanout, folders, install,
    ledger::Ledger,
    load_config,
    mcp::{self, Powers},
    ops::{DEFAULT_NAME, DEFAULT_RECIPE, DeployOptions, Ops},
    provider::Action,
    secrets,
    settings::Settings,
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
    /// The deployment to act on.
    #[arg(long, short, global = true, default_value = DEFAULT_NAME)]
    name: String,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Open the viewer (the default).
    View,
    /// List the recipes.
    Recipes,
    /// List deployments in the ledger.
    Deployments,
    /// Create a Pod from a recipe or a configuration.
    Deploy {
        #[arg(long)]
        runtime: Option<String>,
        /// A configuration ID, name or file to deploy exactly.
        #[arg(long)]
        config: Option<String>,
        #[arg(long)]
        datacenter: Option<String>,
        #[arg(long)]
        volume: Option<String>,
    },
    /// Record an existing Pod as a deployment.
    Adopt {
        pod_id: String,
    },
    /// The provider's state for a deployment.
    Status,
    Start,
    Stop,
    Restart,
    /// Delete the Pod; its volume stays.
    Terminate {
        #[arg(long, required = true)]
        yes: bool,
    },
    /// Replace the container with another runtime (interrupts requests).
    Switch {
        runtime: String,
    },
    /// GPU, driver, memory and volume space inside the container.
    Diagnose,
    /// The last lines of the engine log.
    Logs {
        #[arg(long, default_value_t = 200)]
        lines: u32,
    },
    /// Hold an SSH tunnel to the endpoint open.
    Tunnel,
    /// Wait for the endpoint to list the model.
    Wait {
        #[arg(long, default_value_t = 300)]
        timeout: u64,
    },
    /// Synthetic checks: auth, discovery, streaming, tool calls, images.
    Smoke,
    /// List network volumes.
    Volumes,
    /// Create the model cache volume.
    VolumeCreate {
        #[arg(long)]
        datacenter: Option<String>,
    },
    /// Data centers and their stock for the recipe's GPU.
    Locations,
    /// Search locations concurrently for one Pod.
    Fanout {
        #[arg(long, num_args = 1.., default_values_t = ["US".to_string(), "EUROPE".to_string()])]
        regions: Vec<String>,
        #[arg(long)]
        runtime: Option<String>,
        #[arg(long, default_value_t = 60)]
        interval: u64,
        #[arg(long)]
        cleanup: bool,
    },
    /// Load benchmarks with the built-in generator.
    #[command(subcommand)]
    Bench(BenchCommand),
    /// Portable, versioned configurations.
    #[command(subcommand)]
    Config(ConfigCommand),
    /// Try configurations and rank them.
    #[command(subcommand)]
    Experiment(ExperimentCommand),
    /// How to use the deployment from a harness or datapnt tool.
    Install {
        /// opencode, filepnt, mcp-claude-code, mcp-opencode or openai.
        target: String,
        /// Run the registration instead of printing it (filepnt).
        #[arg(long)]
        run: bool,
    },
    /// Start OpenCode against the private endpoint.
    Opencode {
        #[arg(long)]
        runtime: Option<String>,
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Secrets in the OS credential store: list, set, delete, import.
    #[command(subcommand)]
    Secrets(SecretsCommand),
    /// Recent actions from the ledger.
    Events {
        #[arg(long, default_value_t = 50)]
        limit: u32,
    },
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
    /// The operations an agent can call, with the powers each needs.
    Tools,
}

#[derive(Subcommand)]
enum BenchCommand {
    /// Run a profile: short, coding, document or concurrency.
    Run {
        profile: String,
        #[arg(long, default_value_t = 90)]
        seconds: u32,
        #[arg(long)]
        input_tokens: Option<u32>,
        #[arg(long, default_value = "off")]
        reasoning: String,
    },
    /// Read report folders (ours or GuideLLM 0.9)s into the ledger.
    Import { dirs: Vec<PathBuf> },
    /// Benchmark summaries.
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
enum ConfigCommand {
    /// Save the configuration the deployment (or recipe) would use, with changes.
    Save {
        #[arg(long)]
        label: Option<String>,
        #[arg(long)]
        runtime: Option<String>,
        /// KEY=VALUE: an engine setting, compute.KEY or PROVIDER.KEY.
        #[arg(long = "set", value_name = "KEY=VALUE")]
        set: Vec<String>,
    },
    List,
    Show {
        config: String,
    },
    /// Write a configuration to a file to share it.
    Export {
        config: String,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Read a shared configuration into the ledger.
    Import {
        file: PathBuf,
        #[arg(long)]
        label: Option<String>,
    },
}

#[derive(Subcommand)]
enum ExperimentCommand {
    /// Show each variant's configuration without running anything.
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
        run: i64,
        #[arg(long, required = true)]
        yes: bool,
    },
    List,
    Show {
        run: i64,
    },
}

fn print(value: &Value) {
    println!("{}", serde_json::to_string_pretty(value).unwrap_or_default());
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

fn main() -> ExitCode {
    match run() {
        Ok(code) => ExitCode::from(code),
        Err(error) => {
            eprintln!("modelpnt: {error:#}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<u8> {
    let args = Args::parse();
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
    let actor = if matches!(args.command, Some(Command::Mcp { .. })) {
        "mcp"
    } else {
        "cli"
    };
    let ops = Ops {
        settings: Settings::load(env_file.as_deref())?,
        ledger: Ledger::open(&db_path)?,
        actor,
        recipe: args.recipe.clone(),
        db_path,
    };
    let name = args.name.as_str();
    let recipe_name = args.recipe.as_deref().unwrap_or(DEFAULT_RECIPE);
    let Some(command) = args.command else {
        if !io::stdout().is_terminal() {
            bail!("the viewer needs a terminal; see `modelpnt --help` for commands");
        }
        tui::run(&ops.ledger)?;
        return Ok(0);
    };
    match command {
        Command::View => tui::run(&ops.ledger)?,
        Command::Recipes => print(&ops.recipes()?),
        Command::Deployments => print(&ops.deployments()?),
        Command::Deploy {
            runtime,
            config,
            datacenter,
            volume,
        } => print(&cli_deploy(
            &ops,
            name,
            args.recipe.as_deref(),
            config.as_deref(),
            DeployOptions {
                runtime,
                data_center: datacenter,
                volume_id: volume,
            },
        )?),
        Command::Adopt { pod_id } => print(&ops.adopt(name, &pod_id, recipe_name)?),
        Command::Status => print(&ops.status(name)?),
        Command::Start => print(&ops.act(name, Action::Start)?),
        Command::Stop => print(&ops.act(name, Action::Stop)?),
        Command::Restart => print(&ops.act(name, Action::Restart)?),
        Command::Terminate { .. } => print(&ops.act(name, Action::Terminate)?),
        Command::Switch { runtime } => print(&ops.switch(name, &runtime)?),
        Command::Diagnose => {
            let d = ops.diagnose(name)?;
            for key in ["gpu", "memory", "volume"] {
                println!("{}\n", d[key].as_str().unwrap_or_default());
            }
        }
        Command::Logs { lines } => println!("{}", ops.logs(name, lines)?),
        Command::Tunnel => {
            let plan = tunnel::plan(&ops, name)?;
            return Ok(tunnel::run(&ops, name, &plan)?.clamp(0, 255) as u8);
        }
        Command::Wait { timeout } => print(&endpoint::wait(&ops, name, Duration::from_secs(timeout))?),
        Command::Smoke => print(&endpoint::smoke(&ops, name)?),
        Command::Volumes => print(&ops.volumes()?),
        Command::VolumeCreate { datacenter } => print(&ops.volume_create(recipe_name, datacenter.as_deref())?),
        Command::Locations => {
            let sites = ops.locations(recipe_name)?;
            print!(
                "{}",
                fanout::stock_table(sites.as_array().map(Vec::as_slice).unwrap_or_default())
            );
        }
        Command::Fanout {
            regions,
            runtime,
            interval,
            cleanup,
        } => print(&fanout::search(
            &ops,
            fanout::Request {
                name,
                recipe: recipe_name,
                runtime: runtime.as_deref(),
                selectors: regions,
                interval: Duration::from_secs(interval),
                cleanup,
            },
        )?),
        Command::Bench(BenchCommand::Run {
            profile,
            seconds,
            input_tokens,
            reasoning,
        }) => print(&bench::run(
            &ops,
            name,
            &bench::RunOptions {
                profile,
                seconds,
                input_tokens,
                reasoning,
                experiment_run: None,
                variant: None,
            },
        )?),
        Command::Bench(BenchCommand::Import { dirs }) => {
            let mut out = Vec::new();
            for dir in dirs {
                out.push(json!({"report": dir, "strategies": bench::import(&ops, &dir, None)?}));
            }
            print(&json!(out));
        }
        Command::Bench(BenchCommand::List { limit }) => print(&json!(ops.ledger.benchmarks(limit)?)),
        Command::Config(ConfigCommand::Save { label, runtime, set }) => print(&mcp::save_config(
            &ops,
            name,
            runtime.as_deref(),
            label.as_deref(),
            &parse_sets(&set)?,
        )?),
        Command::Config(ConfigCommand::List) => print(&json!(ops.ledger.configs()?)),
        Command::Config(ConfigCommand::Show { config }) => print!("{}", load_config(&ops, &config)?.to_text()),
        Command::Config(ConfigCommand::Export { config, out }) => {
            let config = load_config(&ops, &config)?;
            let text = format!("; modelpnt configuration {}\n{}", config.id(), config.to_text());
            match out {
                Some(path) => {
                    fs::write(&path, text)?;
                    eprintln!("wrote {} ({})", path.display(), config.id());
                }
                None => print!("{text}"),
            }
        }
        Command::Config(ConfigCommand::Import { file, label }) => {
            let config = load_config(&ops, &file.to_string_lossy())?;
            config.check(&ops.recipe_named(&config.recipe)?)?;
            ops.ledger
                .save_config(&config.id(), label.as_deref(), &config.to_text())?;
            ops.ledger
                .record(ops.actor, None, "config-import", "ok", json!({"config": config.id()}))?;
            print(&json!({"id": config.id()}));
        }
        Command::Experiment(ExperimentCommand::Plan { file }) => print(&experiment::describe(
            &ops,
            &experiment::parse(&fs::read_to_string(&file)?)?,
        )?),
        Command::Experiment(ExperimentCommand::Run { file, .. }) => print(&experiment::run(
            &ops,
            &experiment::parse(&fs::read_to_string(&file)?)?,
        )?),
        Command::Experiment(ExperimentCommand::Rerun { run, .. }) => {
            let recorded = ops
                .ledger
                .experiment(run)?
                .with_context(|| format!("there is no experiment run {run}"))?;
            print(&experiment::run(
                &ops,
                &experiment::parse(recorded["text"].as_str().unwrap_or_default())?,
            )?)
        }
        Command::Experiment(ExperimentCommand::List) => print(&json!(ops.ledger.experiments(100)?)),
        Command::Experiment(ExperimentCommand::Show { run }) => {
            let mut recorded = ops
                .ledger
                .experiment(run)?
                .with_context(|| format!("there is no experiment run {run}"))?;
            recorded["benchmarks"] = json!(ops.ledger.experiment_benchmarks(run)?);
            print(&recorded)
        }
        Command::Install { target, run } => {
            if run && target == "filepnt" {
                print(&install::run_filepnt(&ops, name, env_file.as_deref())?)
            } else if run {
                bail!("--run works for filepnt; for {target}, follow the printed steps");
            } else {
                print(&install::snippet(&ops, name, &target, env_file.as_deref())?)
            }
        }
        Command::Opencode { runtime, args } => {
            return Ok(install::launch_opencode(&ops, name, runtime.as_deref(), &args)?.clamp(0, 255) as u8);
        }
        Command::Events { limit } => print(&ops.events(None, limit)?),
        Command::Tools => {
            for op in modelpnt::table::OPS {
                let powers: Vec<String> = op.powers.iter().map(|p| p.flag()).collect();
                let needs = if powers.is_empty() {
                    String::new()
                } else {
                    format!("  [{}]", powers.join(" "))
                };
                println!("{:<18} {}{needs}", op.name, op.summary);
            }
        }
        Command::Secrets(command) => print(&secrets_command(&ops, command, env_file.as_deref())?),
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
            let mut server = mcp::Server::new(ops, powers);
            server
                .serve(io::stdin().lock(), io::stdout().lock())
                .context("the connection to the agent failed")?;
        }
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
    let record = |kind: &str, names: &[&str]| ops.ledger.record(ops.actor, None, kind, "ok", json!({"names": names}));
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

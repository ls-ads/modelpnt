//! `modelpnt workspace`, `worker`, `task` and `artifact`: the command line
//! for durable tasks on a worker VM. Each command only turns its flags
//! into the arguments of its operation in the table; the dispatcher does
//! the rest, so `--json` is the MCP result. (IFACE-001)

use clap::{Args, Subcommand, builder::PossibleValuesParser};
use serde_json::{Value, json};

use modelpnt::{table::TASK_STATES, tasks};

use super::Page;

/// The workspace, worker or task a command acts on.
#[derive(clap::Args)]
pub struct Named {
    /// Its name.
    name: String,
}

/// A task by its ID.
#[derive(clap::Args)]
pub struct TaskTarget {
    /// The task, as `task run` returned it.
    task_id: String,
}

fn confirmed(tool: &'static str, key: &str, value: String, yes: bool) -> (&'static str, Value) {
    let mut args = json!({"confirm": yes});
    args[key] = json!(value);
    (tool, args)
}

#[derive(Subcommand)]
pub enum WorkspaceCommand {
    /// Register a source tree and what of it may be uploaded. Uploads nothing.
    Add {
        /// Workspace name: lowercase letters, digits and hyphens.
        name: String,
        /// Full path to the tree's directory.
        #[arg(long)]
        root: String,
        /// Paths relative to the root that may be uploaded: * and ? within a name, ** across directories, a leading ! to take files out.
        #[arg(long = "pattern", num_args = 1.., required = true)]
        patterns: Vec<String>,
        /// The worker this workspace's tasks go to.
        #[arg(long)]
        worker: String,
    },
    /// A workspace's root, allow-list and worker.
    Show(Named),
    /// Registered workspaces.
    List(Page),
    /// Count the files the allow-list lets through and hash the snapshot; uploads nothing.
    Plan(Named),
    /// Forget a workspace; its files and tasks stay. Needs --yes.
    Remove {
        #[command(flatten)]
        target: Named,
        /// Confirm the removal.
        #[arg(long)]
        yes: bool,
    },
}

impl WorkspaceCommand {
    pub fn arguments(self) -> (&'static str, Value) {
        match self {
            Self::Add {
                name,
                root,
                patterns,
                worker,
            } => (
                "add_workspace",
                json!({"name": name, "root": root, "patterns": patterns, "worker": worker}),
            ),
            Self::Show(t) => ("show_workspace", json!({"name": t.name})),
            Self::List(page) => ("list_workspaces", page.args()),
            Self::Plan(t) => ("plan_workspace", json!({"name": t.name})),
            Self::Remove { target, yes } => confirmed("remove_workspace", "name", target.name, yes),
        }
    }
}

#[derive(Args)]
pub struct AddWorker {
    /// Worker name: lowercase letters, digits and hyphens.
    name: String,
    /// Google Cloud project the VM is in.
    #[arg(long)]
    project: String,
    /// The VM's zone, such as us-central1-a.
    #[arg(long)]
    zone: String,
    /// The VM's instance name.
    #[arg(long)]
    instance: String,
    /// Cloud Storage bucket tasks travel through, without gs://.
    #[arg(long)]
    bucket: String,
    /// Folder in the bucket.
    #[arg(long, default_value = "mp")]
    prefix: String,
    /// The VM's machine type; an exec host created here defaults to c2d-standard-8.
    #[arg(long)]
    machine_type: Option<String>,
    /// What the VM costs an hour while running, in US cents.
    #[arg(long)]
    hourly_cents: Option<i64>,
    /// Seconds the worker waits with an empty queue before it powers off; 0 is never.
    #[arg(long, default_value_t = 900)]
    idle_shutdown_s: i64,
    /// exec-host: a host for heavy commands from an agent on this machine.
    #[arg(long, value_parser = PossibleValuesParser::new(["task", modelpnt::exec_host::PROFILE]))]
    profile: Option<String>,
    /// Exec hosts only: create the VM. Spends: needs --yes; without it, the plan.
    #[arg(long)]
    create: bool,
    /// Exec hosts: who the host is for, as a label.
    #[arg(long)]
    owner: Option<String>,
    /// Exec hosts: what the host is for, as a label.
    #[arg(long)]
    purpose: Option<String>,
    /// Exec hosts: days until the host must be gone.
    #[arg(long, default_value_t = modelpnt::exec_host::DEFAULT_LIFETIME_DAYS)]
    lifetime_days: i64,
    /// Exec hosts created here: the data disk at /work, in GB.
    #[arg(long, default_value_t = modelpnt::exec_host::DEFAULT_DISK_GB)]
    disk_gb: i64,
    /// Exec hosts created here: the account the VM runs as.
    #[arg(long)]
    service_account: Option<String>,
    /// Exec hosts created here: a subnetwork of the zone's region, when the project has no default network.
    #[arg(long)]
    subnetwork: Option<String>,
    /// Confirm the creation and its spend.
    #[arg(long)]
    yes: bool,
}

#[derive(Subcommand)]
pub enum WorkerCommand {
    /// Record an existing VM as a task worker, or create an exec host (--profile exec-host --create --yes).
    // Boxed: these flags make the variant many times larger than the others.
    Add(Box<AddWorker>),
    /// A worker's record, VM status, last heartbeat and queue length.
    Show(Named),
    /// Recorded workers.
    List(Page),
    /// Forget a worker; the VM and bucket are untouched unless --delete-vm. Needs --yes.
    Remove {
        #[command(flatten)]
        target: Named,
        /// Also delete the VM and its disks: only an exec host modelpnt created.
        #[arg(long)]
        delete_vm: bool,
        /// Confirm the removal.
        #[arg(long)]
        yes: bool,
    },
    /// Start a worker's stopped VM. Billing resumes: needs --yes.
    Start {
        #[command(flatten)]
        target: Named,
        /// Confirm the start.
        #[arg(long)]
        yes: bool,
    },
    /// Stop a worker's VM, interrupting a running task. Needs --yes.
    Stop {
        #[command(flatten)]
        target: Named,
        /// Confirm the stop.
        #[arg(long)]
        yes: bool,
    },
}

impl WorkerCommand {
    pub fn arguments(self) -> (&'static str, Value) {
        match self {
            Self::Add(add) => {
                let AddWorker {
                    name,
                    project,
                    zone,
                    instance,
                    bucket,
                    prefix,
                    machine_type,
                    hourly_cents,
                    idle_shutdown_s,
                    profile,
                    create,
                    owner,
                    purpose,
                    lifetime_days,
                    disk_gb,
                    service_account,
                    subnetwork,
                    yes,
                } = *add;
                let mut args = json!({"name": name, "project": project, "zone": zone, "instance": instance,
                       "bucket": bucket, "prefix": prefix, "machine_type": machine_type,
                       "hourly_cents": hourly_cents, "idle_shutdown_s": idle_shutdown_s, "profile": profile,
                       "owner": owner, "purpose": purpose, "service_account": service_account,
                       "subnetwork": subnetwork});
                // The profile's own values only with the profile, so a plain
                // worker's call is what it always was.
                if args["profile"] == modelpnt::exec_host::PROFILE {
                    args["lifetime_days"] = json!(lifetime_days);
                    args["disk_gb"] = json!(disk_gb);
                }
                if create {
                    args["create"] = json!(true);
                    args["confirm"] = json!(yes);
                }
                ("add_worker", args)
            }
            Self::Show(t) => ("show_worker", json!({"name": t.name})),
            Self::List(page) => ("list_workers", page.args()),
            Self::Remove { target, delete_vm, yes } => {
                let (tool, mut args) = confirmed("remove_worker", "name", target.name, yes);
                if delete_vm {
                    args["delete_vm"] = json!(true);
                }
                (tool, args)
            }
            Self::Start { target, yes } => confirmed("start_worker", "name", target.name, yes),
            Self::Stop { target, yes } => confirmed("stop_worker", "name", target.name, yes),
        }
    }
}

/// The runner an exec host boots. (docs/exec-hosts.md)
#[derive(Subcommand)]
pub enum RunnerCommand {
    /// Move an exec host onto this build's runner; it switches at its next boot, between tasks. Without --yes, the plan.
    Set {
        #[command(flatten)]
        target: Named,
        /// Upload the runner and set the pin.
        #[arg(long)]
        yes: bool,
    },
}

impl RunnerCommand {
    pub fn arguments(self) -> (&'static str, Value) {
        match self {
            Self::Set { target, yes } => confirmed("set_runner", "name", target.name, yes),
        }
    }
}

/// What a task runs. The recipe is the global --recipe flag: rust-build,
/// rust-test, rust-clippy, render-glb or decimate-glb.
#[derive(clap::Args)]
pub struct TaskSpec {
    /// The registered workspace whose source to build, render or decimate.
    workspace: String,
    /// Cargo packages to build, test or check. Required by the cargo recipes.
    #[arg(long, num_args = 1..)]
    packages: Vec<String>,
    /// rust-build only: the one binary to build and upload.
    #[arg(long)]
    bin: Option<String>,
    /// Cargo profile: dev, release or a custom profile's name.
    #[arg(long)]
    profile: Option<String>,
    /// rust-build only: the target triple.
    #[arg(long, value_parser = PossibleValuesParser::new(tasks::TARGETS))]
    target: Option<String>,
    /// Cargo features to turn on.
    #[arg(long, num_args = 1..)]
    features: Vec<String>,
    /// Parallel cargo jobs; 0 or absent is the worker's default.
    #[arg(long)]
    jobs: Option<i64>,
    /// rust-test only: arguments for the test harness; write one that starts with a hyphen as --test-args=--nocapture.
    #[arg(long, num_args = 1..)]
    test_args: Vec<String>,
    /// A worker other than the workspace's own.
    #[arg(long)]
    worker: Option<String>,
    /// Seconds the cargo step, or all of a GLB recipe's Blender runs, may run before the worker stops it.
    #[arg(long, default_value_t = 1800)]
    timeout_s: i64,
    /// render-glb only: turntable views per file, 1 to 8; the worker's default is 4.
    #[arg(long)]
    views: Option<i64>,
    /// render-glb only: image width and height in pixels, 256 to 2048; the worker's default is 1024.
    #[arg(long)]
    size: Option<i64>,
    /// render-glb only: render samples per pixel, 1 to 256; the worker's default is 32.
    #[arg(long)]
    samples: Option<i64>,
    /// render-glb only: also render every view with the mesh's edges drawn over it.
    #[arg(long)]
    wireframe: bool,
    /// decimate-glb only: the triangles to bring each file down to, 100 to 1000000. Give this or --percent.
    #[arg(long)]
    faces: Option<i64>,
    /// decimate-glb only: the share of each file's own triangles to keep, 1 to 99. Give this or --faces.
    #[arg(long)]
    percent: Option<i64>,
    /// run-command only: folders under the workspace root to bring back.
    #[arg(long, num_args = 1..)]
    outputs: Vec<String>,
    /// run-command only: the platform the run must happen on, such as linux-x86_64; recorded with the outputs.
    #[arg(long)]
    platform: Option<String>,
    /// run-command only: the Blender version on PATH and in BLENDER, such as 5.3.0; recorded with the outputs.
    #[arg(long)]
    blender: Option<String>,
    /// run-command only: the program and its arguments, after `--`; no shell.
    #[arg(last = true)]
    command: Vec<String>,
}

impl TaskSpec {
    fn arguments(self, recipe: Option<String>) -> Value {
        let mut args = json!({"workspace": self.workspace, "recipe": recipe, "packages": self.packages,
            "bin": self.bin, "profile": self.profile, "target": self.target, "jobs": self.jobs,
            "worker": self.worker, "timeout_s": self.timeout_s, "views": self.views, "size": self.size,
            "samples": self.samples, "wireframe": self.wireframe, "faces": self.faces, "percent": self.percent});
        // A list flag left out is an argument left out.
        if !self.features.is_empty() {
            args["features"] = json!(self.features);
        }
        if !self.test_args.is_empty() {
            args["test_args"] = json!(self.test_args);
        }
        if !self.outputs.is_empty() {
            args["outputs"] = json!(self.outputs);
        }
        if !self.command.is_empty() {
            args["command"] = json!(self.command);
        }
        if let Some(platform) = self.platform {
            args["platform"] = json!(platform);
        }
        if let Some(blender) = self.blender {
            args["blender"] = json!(blender);
        }
        args
    }
}

#[derive(Subcommand)]
pub enum TaskCommand {
    /// What run would queue, on which worker, and the most it could cost; uploads nothing.
    Plan(TaskSpec),
    /// Upload the workspace's allow-listed source and queue the task. Spends: needs --yes.
    Run {
        #[command(flatten)]
        spec: TaskSpec,
        /// Exec hosts only: the task now holding the host, to stop it and run this instead.
        #[arg(long)]
        replace_task_id: Option<String>,
        /// Confirm the upload and the spend.
        #[arg(long)]
        yes: bool,
    },
    /// Read a task's state and result from its worker.
    Show {
        #[command(flatten)]
        target: TaskTarget,
        /// Also print this many bytes from the end of the task's log.
        #[arg(long, default_value_t = 0)]
        log_tail_bytes: i64,
    },
    /// Tasks as last recorded, newest first.
    List {
        /// Only this workspace's tasks.
        #[arg(long)]
        workspace: Option<String>,
        /// Only tasks in this state.
        #[arg(long, value_parser = PossibleValuesParser::new(TASK_STATES))]
        state: Option<String>,
        #[command(flatten)]
        page: Page,
    },
    /// Wait a bounded time for a task to end; prints its state either way.
    Wait {
        #[command(flatten)]
        target: TaskTarget,
        /// Seconds to wait before printing the current state.
        #[arg(long, default_value_t = 30)]
        timeout_s: i64,
    },
    /// Ask the worker to stop a task. Unfinished work is lost: needs --yes.
    Cancel {
        #[command(flatten)]
        target: TaskTarget,
        /// Confirm the cancellation.
        #[arg(long)]
        yes: bool,
    },
}

impl TaskCommand {
    pub fn arguments(self, recipe: Option<String>) -> (&'static str, Value) {
        match self {
            Self::Plan(spec) => ("plan_task", spec.arguments(recipe)),
            Self::Run {
                spec,
                replace_task_id,
                yes,
            } => {
                let mut args = spec.arguments(recipe);
                args["confirm"] = json!(yes);
                args["replace_task_id"] = json!(replace_task_id);
                ("run_task", args)
            }
            Self::Show { target, log_tail_bytes } => (
                "show_task",
                json!({"task_id": target.task_id, "log_tail_bytes": log_tail_bytes}),
            ),
            Self::List { workspace, state, page } => {
                let mut args = page.args();
                args["workspace"] = json!(workspace);
                args["state"] = json!(state);
                ("list_tasks", args)
            }
            Self::Wait { target, timeout_s } => {
                ("wait_task", json!({"task_id": target.task_id, "timeout_s": timeout_s}))
            }
            Self::Cancel { target, yes } => confirmed("cancel_task", "task_id", target.task_id, yes),
        }
    }
}

#[derive(Subcommand)]
pub enum ArtifactCommand {
    /// The files a finished task produced, with their SHA-256 and size.
    List {
        #[command(flatten)]
        target: TaskTarget,
        #[command(flatten)]
        page: Page,
    },
    /// Download a task's artifacts into a folder, checking each SHA-256.
    Pull {
        #[command(flatten)]
        target: TaskTarget,
        /// Full path to the folder to write into; made if missing.
        #[arg(long)]
        dir: String,
        /// Only these artifacts; all of them when absent.
        #[arg(long, num_args = 1..)]
        names: Vec<String>,
    },
}

impl ArtifactCommand {
    pub fn arguments(self) -> (&'static str, Value) {
        match self {
            Self::List { target, page } => {
                let mut args = page.args();
                args["task_id"] = json!(target.task_id);
                ("list_artifacts", args)
            }
            Self::Pull { target, dir, names } => {
                let mut args = json!({"task_id": target.task_id, "dir": dir});
                if !names.is_empty() {
                    args["names"] = json!(names);
                }
                ("pull_artifact", args)
            }
        }
    }
}

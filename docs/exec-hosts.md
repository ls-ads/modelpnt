# Exec hosts: heavy commands on a CPU VM

An exec host is a Compute Engine CPU VM that runs heavy commands for an agent working on your machine: a release build, a headless capture on software Vulkan, a Blender run. The agent, its credentials and your commits stay on your machine. The host gets the changed files of your working tree, runs one command at a time, and sends back the command's log and the folders you named.

Nothing is installed on the host that talks to a model: no agent CLI, no API key, no login and no token of yours. The only credential on the host is its own service account, which can read and write the task bucket and nothing else.

## Create one

```sh
modelpnt worker add heavy-1 --project my-project --zone us-central1-a --instance heavy-1 \
  --bucket my-bucket --profile exec-host --create \
  --owner someone --purpose game-builds --service-account worker@my-project.iam.gserviceaccount.com
```

Without `--yes` this is the plan: the machine type, the hourly price, the disk and its monthly price, the date the VM deletes itself, and the most it could cost if it never went idle. Add `--yes` to create it. The MCP tool is `add_worker` with `profile: "exec-host"`, `create: true` and `confirm: true`.

| Setting | Default | Notes |
| --- | --- | --- |
| machine type | `n2d-standard-16` (16 vCPU, 64 GB) | about 68 US cents an hour on demand in us-central1; check the price list for your region |
| data disk | 200 GB pd-balanced at `/work` | about $20 a month while the VM exists, running or not; the 30 GB boot disk adds about $3 |
| lifetime | 14 days, at most 90 | Compute Engine deletes the VM and both disks at that time, even if modelpnt is not running |
| idle power-off | 900 s | an exec host must power off when idle; 0 is refused |

Every exec host is labelled `managed-by=modelpnt`, `modelpnt-profile=exec-host`, `owner`, `purpose`, `delete-after` and `cleanup`, so a stray one is easy to find in the console. `worker show` adds `delete_overdue` when the date has passed and the VM still answers.

The first boot installs the toolset, which takes several minutes: build prerequisites, clang and lld, the Vulkan loader with Mesa's lavapipe driver, xvfb, git, rsync, Python, Rust through rustup, and later Blender from the runner's checksummed download. The package list is one block at the top of [`startup.sh`](../recipes/rust-worker/startup.sh). Before the VM is created, modelpnt uploads this build's runner to `runner/` in the bucket, and the VM refuses any other runner.

`worker remove heavy-1 --delete-vm --yes` deletes the VM and its disks, and only for an exec host modelpnt created, with nothing queued or running on it.

## Run a command

```sh
modelpnt workspace add my-game --root /path/to/game --worker heavy-1 --pattern '**' '!target/**'
modelpnt task run my-game --recipe run-command --outputs captures --timeout-s 1800 --yes -- \
  cargo run --release --bin capture -- --out captures
modelpnt task wait <task_id>
modelpnt artifact pull <task_id> --dir /path/to/results
```

The MCP tools are the same as for any task: `plan_task`, `run_task` with `recipe: "run-command"`, `command` (a list of words) and `outputs`, then `wait_task`, `show_task` and `pull_artifact`.

- **No shell.** `command` is a program and its arguments. To use a pipe or `&&`, commit a script to the tree and run it. Never put a secret in a command: it is stored in the bucket and the ledger.
- **The working folder** is the synced tree on the host. `CARGO_TARGET_DIR` and `CARGO_HOME` live on the data disk and stay warm between runs. `VK_ICD_FILENAMES` points at lavapipe, Blender is on `PATH`, and `MODELPNT_TASK_ID` names the task.
- **Outputs** are folders under the tree. Files an earlier run left in them are removed first, so what comes back was made by this run. `pull_artifact` writes them under `--dir` at their paths, skipping any file already there with the same hash. At most 20,000 files come back from one run.
- **Logs** come back as with any task: `show_task` gives the tail, `pull_artifact` the whole log.
- **What is synced** is the workspace allow-list, as for any task: `.git`, `.env` files, `*.pem`, `*.key` and other well-known credential files are never sent, whatever the patterns say.
- **Commits stay local.** Nothing from `.git` is synced, and nothing comes back but the log and the outputs.

## One run at a time

An exec host runs one command at a time, and modelpnt holds a lock per host in its ledger.

- The same work again (the same tree, command and outputs) while it is queued or running returns that task with `already: true`.
- Other work is refused, naming the task holding the host.
- `--replace-task-id <id>` (`replace_task_id`) asks that task to stop and queues the new one behind it.
- A task whose manifest never reached the bucket does not hold the host: the next look at it marks it `unsent`.

## How the sync works, and what a small edit costs

Files travel through the bucket, each stored once under its SHA-256 at `sync/files/<sha256>`. A run's tree is a list of paths and hashes at `sync/trees/<sha256>.json`, and that hash is the task's `source_sha256`.

On your machine modelpnt keeps a small cache beside the ledger, by path, size and modification time, of what each file hashed to and which hashes the bucket already holds. A file changed in the last two seconds is hashed again next time, as git does. So a run after a small edit reads only the edited files, sends only those, and asks the bucket about nothing else. If the host reports a missing file, the cache is dropped and the next run checks every file.

On the host, the runner applies only the difference from the last tree it applied. It writes the changed files, deletes the files the old tree had and the new one does not, and leaves everything else alone, build products included. Unchanged files keep their times, so cargo rebuilds only what changed. After a task an exec host checks its queue every second for ten minutes, then every five seconds.

**An estimate, not yet measured:** for a one-file edit with the VM running, the round trip outside the command itself is about 2 to 5 seconds. Sending the file and the tree list takes about a second, the host picks the task up within a second, and applying the change, uploading the log and outputs, and `wait_task` noticing the end take a few more. Pulling outputs adds their transfer time. A stopped VM adds about a minute to boot. A first sync of a large tree is bounded by your upload speed. Each run costs a few dozen Cloud Storage operations, a fraction of a cent.

## Limits

- The command runs as the host's `mp` user, and that user can reach the VM's metadata server and so the bucket. Keep one bucket, or one prefix and service account, per host and person.
- Files in the bucket are not removed: `sync/files` grows with every distinct file content sent. Delete old objects with a bucket lifecycle rule.
- Symbolic links and empty folders are not synced. The executable bit is synced from Linux and macOS; on Windows every file arrives without it.
- A build script that reads `.git` sees no repository on the host.
- Two machines driving one host do not share the lock: each has its own ledger.
- The host is pinned to the runner it was created with. A newer modelpnt's runner reaches it only by creating the host again.

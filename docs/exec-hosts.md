# Exec hosts: heavy commands on a CPU VM

An exec host is a Compute Engine CPU VM that runs heavy commands for an agent working on your machine: a build, a headless capture on software Vulkan, a Blender run. The agent, its credentials and your commits stay on your machine. The host gets the changed files of your working tree, runs one command at a time, and sends back the command's log and the folders you named.

Nothing is installed on the host that talks to a model: no agent CLI, no API key, no login and no token of yours. The host's only credential is its own service account, which can read and write the task bucket. The runner uses it. A command cannot: it runs as a separate user that the host's firewall keeps off the metadata server, where the token comes from.

## Create one

```sh
modelpnt worker add heavy-1 --project my-project --zone us-central1-a --instance heavy-1 \
  --bucket my-bucket --profile exec-host --create \
  --owner someone --purpose game-builds --service-account worker@my-project.iam.gserviceaccount.com
```

Without `--yes` this is the plan:
- the machine type, its hourly price and the disk with its monthly price
- the date the VM deletes itself
- the most it could cost if it never went idle
- whether the project's quotas have room (below)

Add `--yes` to create it. The MCP tool is `add_worker` with `profile: "exec-host"`, `create: true` and `confirm: true`. A project with no default network names a subnetwork of the zone's region with `--subnetwork`.

| Setting | Default | Notes |
| --- | --- | --- |
| machine type | `c2d-standard-8` (8 vCPU, 32 GB) | $0.363192 an hour on demand on Compute Engine's compute-optimized price page; recorded as 37 cents. Check the price for your region |
| data disk | 90 GB pd-balanced at `/work` | with the 30 GB boot disk, 120 GB: about $12 a month while the VM exists, running or not |
| lifetime | 14 days, at most 90 | Compute Engine deletes the VM and both disks at that time, even if modelpnt is not running |
| idle power-off | 900 s | an exec host must power off when idle; 0 is refused |

Every exec host carries these labels, so a stray one is easy to find in the console: `managed-by=modelpnt`, `modelpnt-profile=exec-host`, `owner`, `purpose`, `delete-after` and `cleanup`. It also carries the network tag `modelpnt-exec-host`. `worker show` adds `delete_overdue` when the date has passed and the VM still answers.

### First boot

The first boot installs the toolset: build prerequisites, the Vulkan loader with Mesa's lavapipe driver, git, rsync, Python, Rust through rustup, and later Blender from the runner's checksummed download. A trial host was ready in about three minutes. The package list is one block at the top of [`startup.sh`](../recipes/rust-worker/startup.sh).

Before the VM is created, modelpnt uploads this build's runner to `runner/` in the bucket. The VM refuses any other runner.

### Deleting one

`worker remove heavy-1 --delete-vm --yes` deletes the VM and its disks. It does this only for an exec host modelpnt created, and only with nothing queued or running on it.

## Quotas are checked first

A new project often has 32 vCPUs in all regions and 500 GB of SSD disk per region. Two 16-vCPU workers use all 32.

Before an exec host is created or started, modelpnt reads the project's quotas. It checks three:
- `CPUS_ALL_REGIONS`
- the region's quota for the machine family, such as `C2D_CPUS` (or `CPUS` when the family has none)
- on create only, `SSD_TOTAL_GB` for the disks

These are the quotas `quota_google` reads, for CPUs and disks instead of GPUs. A host that does not fit is refused before anything is uploaded, created or started. The message names the quota, what is free, and the recorded workers in that project and region. Then stop one of them (`worker stop NAME --yes`), choose a smaller `disk_gb`, or raise the quota in the console's Quotas page. The plan shows the same as `quota_problem`.

The same check runs when `run_task` would have to start a stopped host: a run that cannot start is not queued. A quota Google does not list is reported as unknown, not as room.

## Run a command

```sh
modelpnt workspace add my-game --root /path/to/game --worker heavy-1 --pattern '**' '!target/**'
modelpnt task run my-game --recipe run-command --outputs captures --platform linux-x86_64 --timeout-s 1800 --yes -- \
  cargo run --release --bin capture -- --out captures
modelpnt task wait <task_id>
modelpnt artifact pull <task_id> --dir /path/to/results
```

The MCP tools are the same as for any task. Call `plan_task`, then `run_task` with `recipe: "run-command"`, `command` (a list of words), `outputs` and `platform`, then `wait_task`, `show_task` and `pull_artifact`.

- **No shell.** `command` is a program and its arguments. To use a pipe or `&&`, commit a script to the tree and run it. Never put a secret in a command: it is stored in the bucket and the ledger.
- **The working folder** is the synced tree on the host. `CARGO_TARGET_DIR` lives on the data disk and stays warm between runs, as does the command's own cargo home. `VK_ICD_FILENAMES` points at lavapipe, Blender is on `PATH`, and `MODELPNT_TASK_ID` names the task. A run that names a Blender version (below) also gets `BLENDER`, that Blender's path. That is the whole environment.
- **Outputs** are folders under the tree.
  - Files an earlier run left in them are removed first, so what comes back was made by this run.
  - `pull_artifact` writes them under `--dir` at their paths, skipping any file already there with the same hash.
  - At most 20,000 files come back from one run.
- **Logs** come back as with any task: `show_task` gives the tail, `pull_artifact` the whole log.
- **What is synced** is the workspace allow-list, as for any task. `.git`, `.env` files, `*.pem`, `*.key` and other well-known credential files are never sent, whatever the patterns say.
- **Commits stay local.** Nothing from `.git` is synced, and nothing comes back but the log and the outputs.

### One asset, one platform

Blender and some other tools write different bytes for the same input on different platforms. In a trial, one asset built on Linux and on Windows had the same triangles, bones, clips and bounds. The vertex counts differed by a few, because floating-point noise changed which vertices the exporter merged at seams. So its hash in a lock file changed with the platform.

Build each asset on one platform, always. Give that platform as `platform`:
- A host of any other platform refuses the run.
- Every exec host today is `linux-x86_64`.
- The host's platform is recorded in `outputs.json`, which comes back with the outputs, in `show_task` as `platform`, and in the `pull_artifact` result.

### One asset, one Blender version

Blender writes different bytes from one version to the next, so the version is part of where an asset came from. An asset built with Blender 5.3.0 is rebuilt with exactly 5.3.0:

```sh
modelpnt task run my-game --recipe run-command --outputs build/assets --platform linux-x86_64 --blender 5.3.0 --yes -- \
  blender -b --factory-startup --python tools/build_assets.py
```

Over MCP, give `blender: "5.3.0"` to `plan_task` and `run_task`.

- **Versions.** The runner holds a table of the versions it installs, each pinned by the SHA-256 Blender publishes beside its archive: today `4.5.18` and `5.3.0`. modelpnt reads that same table from the runner it uploads, so a version the runner does not know is refused before anything is sent or queued, with the known versions listed.
- **Without `blender`,** nothing changes: `4.5.18` is on `PATH` when the host has it, and `BLENDER` is not set.
- **Install.** The first run that names a version installs it, which takes a download of a few hundred MB and an unpack. The runner does this as itself, never as `mpcmd`, into `/work/_blender/blender-<version>-linux-x64`. The archive is checked against its pin before it is unpacked. It is unpacked into a staging folder and moved into place only when whole. A wrong SHA-256, a failed download or a failed unpack leaves nothing behind, and the run is refused with the reason. Each version keeps its own folder; installing one never touches another.
- **Who can write it.** The folders are mode 0755 and no file is writable by group or others, and they belong to the runner's user, whose group `mpcmd` is not in. A command can run Blender but cannot change what a later command or render runs.
- **What is recorded.** The version used is `toolchain.blender` in `result.json` and `blender` in `outputs.json`, beside `platform`. `show_task` shows it as `blender`, and the `pull_artifact` result has it under `outputs`.

The `render-glb` and `decimate-glb` recipes still use `4.5.18`.

## One run at a time

An exec host runs one command at a time, and modelpnt holds a lock per host in its ledger.

- The same work again (the same tree, command and outputs) while it is queued or running returns that task with `already: true`.
- Other work is refused, naming the task holding the host.
- `--replace-task-id <id>` (`replace_task_id`) asks that task to stop and queues the new one behind it.
- A task whose manifest never reached the bucket does not hold the host: the next look at it marks it `unsent`.

## How the sync works, and what a small edit costs

Files travel through the bucket, each stored once under its SHA-256 at `sync/files/<sha256>`. That folder is at the top of the bucket, outside every host's prefix, so every exec host in one bucket shares one copy of each file. A run's tree is a list of paths and hashes at `sync/trees/<sha256>.json` under the host's own prefix, and that hash is the task's `source_sha256`.

**On your machine**, modelpnt keeps a small cache beside the ledger, keyed by path, size and modification time. It records what each file hashed to and which hashes the bucket already holds; that half is kept per bucket, not per host. A file changed in the last two seconds is hashed again next time, as git does. So a run after a small edit reads only the edited files, sends only those, and asks the bucket about nothing else. If the host reports a missing file, the cache is dropped and the next run checks every file.

**What the bucket lacks** is found with one listing of `sync/files` when more than 32 hashes are unknown (a thousand names a request), or by asking about each in parallel when fewer are. The missing files then go up 16 at a time. A second host given the same tree is sent only the tree list.

| Sync | Requests | Time |
| --- | --- | --- |
| First sync, 874 files and 22.5 MB, before this change | about 1,750, one at a time: a check and an upload a file | about 245 s per host, every host |
| The same, against a local stand-in that waits 140 ms on each request | 876: one listing, 874 files, the tree list | 12 s |
| The same tree to a second host in the bucket | 1: the tree list | about a second |

On a real line of about 10 MB/s the first sync of such a tree should take 15 to 20 seconds: the bytes take about 2.5 s, and the rest is 55 rounds of 16 requests. This is an estimate, not yet measured on a host.

A runner from before the shared folder looks for files under its own prefix only. modelpnt marks every command's manifest with `files_at`, so such a runner refuses the run, saying `unknown manifest field 'files_at'`, rather than look in the wrong place. `show_task` then says to move the host to this build's runner with `runner set`. Outputs come back from wherever the runner says it put them, so an old runner's outputs can still be pulled.

**On the host**, the runner applies only the difference from the last tree it applied:
- It writes the changed files.
- It deletes the files the old tree had and the new one does not.
- It leaves everything else alone, build products included. Unchanged files keep their times, so cargo rebuilds only what changed.

After a task an exec host checks its queue every second for ten minutes, then every five seconds.

**Measured on a trial host** (c2d-standard-8, Debian 12, no GPU, files carried by hand rather than by this sync):

| Step | Time |
| --- | --- |
| Provisioning | about 3 minutes |
| First debug build of a Bevy game | 568 s |
| Headless capture on lavapipe, 300 frames | about 75 s, start-up included |
| Headless capture on lavapipe, 1050 frames | about 4 minutes |
| Upload of 3.16 GB of untracked data from a desktop | 10 minutes, at about 5.6 MiB/s |
| Download of that data on the VM | a few seconds |
| Warm sync of a branch as a git bundle | 17 s end to end |

**An estimate for this sync, not yet measured:** for a one-file edit with the VM running, the round trip outside the command itself is about 2 to 5 seconds.
- Sending the file and the tree list takes about a second.
- The host picks the task up within a second.
- Applying the change, uploading the log and outputs, and `wait_task` noticing the end take a few more.

Other costs:
- Pulling outputs adds their transfer time.
- A stopped VM adds about a minute to boot.
- A first sync of a large tree is bounded by your upload speed. Send large, rarely changing folders once and let later runs reuse them.
- Each run costs a few dozen Cloud Storage operations, a fraction of a cent.

## What a command can and cannot reach

A command runs as the user `mpcmd`, not as the runner's user. The startup script sets this up at every boot, before the runner starts:

- **No token.** A firewall rule rejects every connection from `mpcmd` to the metadata server (169.254.169.254, and fd20:ce::254 on an IPv6-only VM), except DNS. That server is where the VM's service-account token comes from, over HTTP (and HTTPS on Shielded VMs).
- **Names still resolve.** The same address is the VM's DNS resolver, as Compute Engine's internal DNS page says. So the rule lets `mpcmd` reach it on port 53, over UDP and TCP, and nothing else. A first version blocked the address outright, and every `cargo` call failed with `Could not resolve host`.
- **Checked before the first command.** The runner checks, as `mpcmd`, that the metadata server refuses it and that a public name (`storage.googleapis.com`) resolves within 5 seconds. If either fails it refuses commands, and the reason says which: the metadata server, or DNS. A check that fails is made again for the next command; one that passes holds until the runner restarts.
- **No runner.** The runner, its scripts and its temporary folder cannot be read by `mpcmd`.
- **No privileges.** The command starts with no capabilities and no way to gain any. It has only the environment the runner gives it. Its home, cargo home and temporary folder are its own, under `/work/_cmd`.
- **Nothing left behind.** When a command ends, is cancelled or times out, every process of `mpcmd` is killed. The runner then takes the synced tree back, so a command cannot block the next sync.

The runner reaches `mpcmd` only through three small helpers, which are the only commands its sudo rule names.

### Access

Nothing connects to an exec host, as with every task worker: work and results go through the bucket. No SSH key is put on it, project-wide keys are refused, and modelpnt adds no firewall rule.

If you want a shell on one to look around, use SSH through IAP:
- Add a firewall rule allowing TCP 22 only from IAP's range, 35.235.240.0/20, to the tag `modelpnt-exec-host`.
- Use `gcloud compute ssh --tunnel-through-iap`, which puts a key on that instance only.
- Delete the rule when you are done.

## Moving a host to a newer runner

A host boots only the runner its metadata pins (`mp-runner-sha256`), fetched from `runner/` in the bucket at every boot. `runner set` moves a host modelpnt created onto this build's runner without creating it again:

```sh
modelpnt runner set heavy-1          # the plan: the pins now and new, the VM's state, any open task
modelpnt runner set heavy-1 --yes    # upload the runner and its scripts, then set the pin and the startup script
```

The MCP tool is `set_runner`, with `confirm: true` to apply. It sets the startup script too, and the startup script holds the firewall rule for `mpcmd`, so a new rule reaches a host the same way: at its next boot.

Nothing is stopped, started or reset. The runner on the host goes on with what it is doing, a task included. The host takes the new runner at its next boot, and it boots only after powering itself off between tasks:
- A runner older than this one powers off when its idle period ends (900 s by default).
- A runner of this build or later also checks its pin once a minute while idle. When the pin has changed, it powers off then.

modelpnt starts the host again when the next task is queued, about a minute of boot. `worker show` lists `heartbeat.blender_versions` once the host runs the new runner. A task naming `blender` that reaches the old runner first is refused by it, saying `unknown param 'blender'`; run it again once the host has switched.

Every worker reading the same bucket and prefix fetches the new runner at its next boot too. One still pinned to the old runner keeps the copy it has, because the fetched runner does not match its pin. The plan lists those workers under `shares_runner_folder_with`, so set each in turn.

A worker modelpnt did not create is updated by hand, as in [Updating the runner](../recipes/rust-worker/README.md#updating-the-runner).

## Limits

- Files in the bucket are not removed: `sync/files` grows with every distinct file content sent. Delete old objects with a bucket lifecycle rule. A lifecycle rule on a prefix no longer covers them: the shared folder is `sync/files/` at the top of the bucket. Past about 20,000 files there, the listing gives way to asking about each unknown file, 16 at a time.
- Symbolic links and empty folders are not synced. The executable bit is synced from Linux and macOS. On Windows every file arrives without it.
- A build script that reads `.git` sees no repository on the host.
- Two machines driving one host do not share the lock: each has its own ledger.
- No GPU: captures draw on the CPU through lavapipe, so their frame times say nothing about a GPU. A project's GPU quota is often 0 until raised.

## Check CPU capacity

Run `modelpnt google quota --region us-central1 --json` for a read-only snapshot.
Check `global.CPUS_ALL_REGIONS` and the applicable regional quota (`CPUS` or
the machine family's entry such as `N2_CPUS`). Each reports limit, usage and
remaining vCPUs. Use the smaller applicable remainder and divide by vCPUs per
worker, rounding down. Keep preemptible quotas separate. Missing metrics are
unknown. Quota does not guarantee inventory. Plan each worker before spending.

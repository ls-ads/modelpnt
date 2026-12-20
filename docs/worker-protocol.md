# Worker task protocol (draft 1)

The contract between modelpnt (the submitting side) and a persistent worker VM (the runner).
Everything travels through one Cloud Storage bucket. The worker opens no inbound port and
modelpnt never needs SSH. Both sides are written against this file; change it only through
the lead.

## Words

- **workspace**: a registered source tree (for example `my-game`). Not called "project",
  which already means a Google Cloud project in modelpnt.
- **task**: one durable, asynchronous unit of work with a `task_id`. Not called "job",
  which already means a Cloud Run GPU job in modelpnt.
- **worker**: a persistent VM that runs tasks of the kinds its image supports.
- **artifact**: a file a task produced, named by its SHA-256.

## Bucket layout

`gs://<bucket>/<prefix>/` where prefix defaults to `mp`.

```
source/<sha256>.tar.gz              content-addressed source snapshot (gzip tar, deterministic)
queue/<worker>/<task_id>.json       a task waiting for that worker
claimed/<worker>/<task_id>.json     the same manifest after the runner took it
tasks/<task_id>/status.json         current state, rewritten by the runner
tasks/<task_id>/log.txt             combined stdout and stderr, rewritten at least every 15 s while running
tasks/<task_id>/result.json         written once, last, when the task ends
tasks/<task_id>/artifacts/<name>    output files
tasks/<task_id>/cancel              empty object; its presence asks the runner to stop the task
workers/<worker>/heartbeat.json     rewritten every 30 s while the runner is alive
```

## Task manifest (`queue/<worker>/<task_id>.json`)

```json
{
  "protocol": 1,
  "task_id": "t-20261218T201500Z-3f9c2a1b",
  "workspace": "my-game",
  "recipe": "rust-build",
  "source_sha256": "<64 hex>",
  "params": { "packages": ["game"], "bin": "game", "profile": "measure",
              "target": "x86_64-unknown-linux-gnu", "features": [], "jobs": 0 },
  "timeout_s": 1800,
  "submitted_at": "2026-12-18T20:15:00Z",
  "owner": "mcp:claude-code"
}
```

- `task_id` matches `^t-[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}$`.
- `workspace` matches `^[a-z0-9][a-z0-9-]{0,39}$`.
- The manifest carries no command line, no environment, no secret and no credential.
  A recipe is a fixed sequence of steps built into the runner; `params` only fills in
  validated values. The runner refuses unknown recipes, unknown params and values that
  fail validation, with state `refused`.

## Recipes (runner side, version 1)

| recipe | what it runs | params |
|---|---|---|
| `rust-build` | `cargo build --locked` | `packages` (list, required), `bin` (optional), `profile` (`dev`, `release` or a name matching `^[a-z][a-z0-9-]{0,31}$`), `target`, `features` (list), `jobs` (0 = runner default) |
| `rust-test` | `cargo test --locked` | `packages` (required), `profile`, `features`, `jobs`, `test_args` (list of strings matching `^[A-Za-z0-9_:=.,-]{1,80}$`) |
| `rust-clippy` | `cargo clippy --locked --all-targets -- -D warnings` | `packages` (required), `features`, `jobs` |
| `render-glb` | a pinned Blender, headless on the CPU, once per `.glb` file in the snapshot | `views` (1 to 8, default 4), `size` (256 to 2048, default 1024), `samples` (1 to 256, default 32), `wireframe` (boolean, default false) |
| `decimate-glb` | the same Blender, once per `.glb` file in the snapshot, lowering its triangle count | exactly one of `faces` (100 to 1000000) and `percent` (1 to 99) |

- `target` is one of `x86_64-unknown-linux-gnu` (default) or `x86_64-pc-windows-gnu`.
  `x86_64-pc-windows-msvc` is reserved and refused until the owner has accepted the
  Microsoft SDK licence terms.
- Package, bin and feature names match `^[A-Za-z0-9_-]{1,64}$`.
- `rust-build` uploads the built binaries it was asked for as artifacts. `rust-test`
  uploads a `tests.json` summary (suites, passed, failed, ignored, names of failures).

## Runner behaviour

1. Poll `queue/<worker>/` every 5 s. Take the oldest manifest by `submitted_at`.
2. Claim it by copying to `claimed/<worker>/` with `ifGenerationMatch=0`, then deleting
   the queue object. If the copy fails the task is already claimed: skip it.
3. Fetch `source/<sha256>.tar.gz`, verify the SHA-256, unpack into
   `/work/<workspace>/src` (replace the tree; never reuse files from another workspace).
4. Run with `CARGO_TARGET_DIR=/work/<workspace>/target` (kept between tasks), a shared
   `CARGO_HOME`, and sccache if installed. One task at a time per worker.
5. While running: rewrite `status.json` and `log.txt`; check for `cancel` every 5 s.
6. At the end: upload artifacts, then `result.json`, then a final `status.json`.
7. With an empty queue for `idle_shutdown_s` (default 900), power the VM off
   (`shutdown -h now`). A stopped VM bills only for its disk. modelpnt starts the VM
   again when it queues a task for a worker that is not running.
8. On start, any manifest left in `claimed/<worker>/` without a `result.json` is marked
   `interrupted` (the VM stopped mid-task); it is not rerun automatically.

## `status.json`

```json
{ "protocol": 1, "task_id": "...", "state": "running", "worker": "build-1",
  "step": "cargo build", "started_at": "...", "updated_at": "...", "log_bytes": 18234 }
```

`state` is one of `queued` (written by modelpnt at submission), `running`, `passed`,
`failed`, `cancelled`, `timed_out`, `refused`, `interrupted`.

## `result.json`

```json
{ "protocol": 1, "task_id": "...", "state": "passed", "exit_code": 0,
  "worker": "build-1", "machine_type": "c2d-highcpu-16",
  "source_sha256": "...", "recipe": "rust-build", "params": { },
  "started_at": "...", "finished_at": "...", "duration_s": 142.3,
  "toolchain": { "rustc": "1.100.1", "cargo": "1.100.1" },
  "cache": { "target_dir_warm": true, "sccache_hits": 0, "sccache_misses": 0 },
  "artifacts": [ { "name": "game", "sha256": "<64 hex>", "bytes": 123456 } ],
  "refusal": null }
```

`result.json` is the provenance record: source hash, recipe, params, toolchain, machine
and producing task for every artifact listed.

## `heartbeat.json`

```json
{ "protocol": 1, "worker": "build-1", "updated_at": "...", "state": "idle",
  "task_id": null, "idle_since": "...", "runner_version": "1", "recipes": ["rust-build","rust-test","rust-clippy"],
  "machine_type": "c2d-highcpu-16", "vcpus": 16, "disk_free_gb": 71 }
```

## Amendments (draft 2)

- A bad snapshot hash, a missing snapshot or an unsafe archive member ends the task as `refused` with a reason.
- An interrupted task gets a `result.json` as well as a final `status.json`, so it is terminal.
- Heartbeat `state` is `idle`, `running` or `stopping` (the last beat before power-off).
- Shutdown race: after queueing, the submitter checks the instance state again and starts
  the worker if it is not running. `task show` and `task wait` do the same while a task is
  still `queued`.
- `timeout_s` is 1 to 86400 and covers the cargo step. `exit_code` is null unless the state
  is `passed` or `failed`.
- Unknown top-level manifest fields are refused. Names may not start with `-`. A null
  optional param counts as absent.
- `rust-build` always passes `--target`; without `bin` it uploads binaries named after the packages.
- `tests.json`: `{protocol, task_id, suites (count), passed, failed, ignored, failures: ["<suite>: <test>"]}`.
- `test_args` may not start with `--format` or `--logfile`.
- `mp-idle-shutdown-s=0` means never power off. Optional `mp-runner-sha256` pins the fetched runner.
- Shared directories on the worker are `/work/_cargo`, `/work/_rustup`, `/work/_sccache`, `/work/_tmp`.
- Claimed manifests are kept; removing a task's objects is modelpnt's job (not built yet).

## Amendments (draft 3)

- `render-glb` takes no `packages`. Its artifacts are PNG images named `<file>-<kind>-<view>.png`
  (kind `shaded`, `wire` or `bones`) and `<file>-sheet.png`, where `<file>` is the file's path
  without `.glb`, every other character turned into `-`. Then `render.json`:
  `{protocol, task_id, blender, params, files: [{source, name, state, exit_code, facts, images}]}`.
- The render script is `runner/render_glb.py` beside `runner/runner.py` in the bucket. The runner
  holds its SHA-256 and refuses to run one that differs. Blender is unpacked under `/work/_blender`.
- `timeout_s` covers all of a render task's Blender runs together. `toolchain.blender` is the
  Blender version; `rustc` and `cargo` are null for a render task.
- `decimate-glb` takes no `packages` and exactly one of `faces` and `percent`; none or both is
  refused. Its artifacts are `<file>.glb` for each file, named as `render-glb` names its images,
  then `decimate.json`:
  `{protocol, task_id, blender, params, files: [{source, name, state, exit_code, facts, output}]}`.
  `facts` is `{target, before, after, joints, change, kept}` as the script measured them; `output`
  is the artifact's name, or null when none was written. A file whose script left with 4 was
  written but lost something named in `kept`: it is uploaded and its state is `failed`.
- The decimate script is `runner/decimate_glb.py`, pinned by the runner as the render script is.

## Amendments (draft 4): exec hosts

- A VM whose instance metadata says `mp-profile=exec-host` is an exec host. Its runner accepts one
  more recipe, `run-command`, and lists it in its heartbeat. Any other runner refuses
  `run-command`. The profile is read from metadata only: no environment variable sets it.
- `run-command` params: `command`, 1 to 64 printable words, the first neither starting with `-`
  nor holding `=`, run without a shell; `outputs`, up to 16 relative folders with forward
  slashes; `platform`, optional, such as `linux-x86_64`. No other key. A runner of another
  platform refuses the task.
- Its `source_sha256` names `sync/trees/<sha256>.json`:
  `{"protocol":1,"files":[[path,sha256,bytes,executable],...]}`, sorted by path. Each file's
  bytes are at `sync/files/<sha256>`: under the prefix when the manifest has no `files_at`, and
  at the top of the bucket, outside every prefix, when it has `"files_at": "bucket"`. modelpnt
  sends `files_at` with every `run-command` manifest, so every exec host in one bucket reads one
  copy of each file. A runner from before the field refuses such a manifest with
  `unknown manifest field 'files_at'`, and modelpnt's `show_task` then says to run `runner set`. The runner checks the list's hash and every path, then
  applies the difference from the last tree it applied to `/work/<workspace>/tree`. It records
  the applied tree in `/work/<workspace>/.mp-tree.json`, beside the tree.
- A missing file is refused with a refusal starting `a synced file is missing from the bucket`.
  modelpnt then checks every file again on the next run.
- Before the command, files in the output folders that the tree does not hold are removed. After
  it, each output file is stored at `sync/files/<sha256>`, in the same place as the tree's files,
  and the artifact `outputs.json` lists them: `{protocol, task_id, platform, files: [[path,
  sha256, bytes]], truncated}`, with `files_at` copied from the manifest when it had one.
  `toolchain.platform` in `result.json` is the runner's platform, `<system>-<machine>`.
- The command runs as the user `mpcmd`, through `sudo` and the helper
  `/usr/local/sbin/mp-run-command`, with only the environment the runner gives it. A firewall
  rule rejects `mpcmd`'s connections to the metadata server, except DNS (UDP and TCP port 53):
  the metadata server is also the VM's resolver. The runner refuses every command until it has
  seen, as `mpcmd`, both that the metadata server refuses it and that a public name resolves
  within 5 s; a refusal names which failed. After each command every `mpcmd` process is killed and the
  tree is given back to the runner.
- An exec host checks its queue every second for ten minutes after a task, then every 5 s.
- The command runs with the cargo environment, `VK_ICD_FILENAMES` set to lavapipe's driver,
  Blender on `PATH` when it is available, and `MODELPNT_TASK_ID`. `toolchain.blender` is set when
  Blender was available.

## Amendments (draft 5): Blender by version

- `run-command` takes one more optional param, `blender`: a version from the runner's
  `BLENDER_VERSIONS` table, such as `5.3.0`. Any other value is refused. Without it the command
  gets `BLENDER_DEFAULT` (`4.5.18`) on `PATH` when it can be had, as before. With it, the runner
  installs that version, refuses the task if it cannot, and puts it on `PATH` and in `BLENDER`.
- `toolchain.blender` in `result.json` is the version the command had, and `outputs.json` has
  `blender` beside `platform`: `{protocol, task_id, platform, blender, files, truncated}`.
- The heartbeat lists `blender_versions`.
- An idle runner whose instance metadata pins another runner (`mp-runner-sha256`) powers off
  as at the end of its idle period, so the next boot fetches the new one. It looks once a minute,
  only between tasks, and never when `mp-idle-shutdown-s` is `0`.

## What never goes in the bucket

Credentials, tokens, environment dumps, anything from outside the workspace allow-list.
The worker's service account can read and write only this bucket and can do nothing else.

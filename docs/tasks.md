# Tasks on a worker VM

A task is one durable unit of work, such as a cargo build, that runs on a persistent Compute Engine VM while you keep working. Modelpnt uploads a snapshot of your source to a Cloud Storage bucket and writes a small manifest beside it. The runner on the VM picks the manifest up, runs a fixed recipe and writes status, log, result and artifacts back to the bucket. Nothing connects to the VM directly. The exchange is specified in [the worker protocol](worker-protocol.md).

Modelpnt does not create the VM or the bucket. Make them once, install the runner, then record the VM as a worker.

## Setup

Configure the Google token command as for other Google Cloud work. See [Google setup](google-cloud.md). The worker's project, zone and bucket come from its own record, so the default `GOOGLE_PROJECT` is not used.

```sh
modelpnt worker add build-1 --project my-project --zone us-central1-a --instance build-1 \
  --bucket my-task-bucket --machine-type c2d-highcpu-16 --hourly-cents 60

modelpnt workspace add my-game --root /full/path/to/my-game --worker build-1 \
  --pattern "Cargo.toml" "Cargo.lock" "crates/**" "assets/**" "!target/**"

modelpnt workspace plan my-game
```

`--hourly-cents` is your own figure for the VM while it runs. Plans estimate from it. Modelpnt does not read prices from Google.

A workspace's patterns are its allow-list. Only matching regular files under the root are ever uploaded. `*` and `?` stay within one name, `**` crosses directories and a leading `!` takes files out. Links are not followed. `.git`, `.env` files, `*.pem`, `*.key` and a few well-known credential files are never uploaded whatever the patterns say. `workspace plan` reports the file count, the size and the snapshot's SHA-256 without uploading. One snapshot holds at most 100,000 files and 1 GiB.

The snapshot is a gzip tar with sorted paths, no owners, no times and one file mode. The same files always give the same SHA-256, so unchanged source is uploaded once.

## Run, wait, pull

The recipe is the global `--recipe` flag: `rust-build`, `rust-test`, `rust-clippy` or `render-glb`.

```sh
modelpnt task plan my-game --recipe rust-build --packages game --bin game --profile release
modelpnt task run  my-game --recipe rust-build --packages game --bin game --profile release --yes
modelpnt task wait t-20261218T201500Z-3f9c2a1b
modelpnt task show t-20261218T201500Z-3f9c2a1b --log-tail-bytes 4000
modelpnt artifact list t-20261218T201500Z-3f9c2a1b
modelpnt artifact pull t-20261218T201500Z-3f9c2a1b --dir /full/path/to/out
```

`task plan` shows the worker, the snapshot hash, whether the VM would need starting and the most the task could cost: the hourly figure for the whole timeout. It also shows the cost of the idle time before the worker powers itself off.

`task run` returns a `task_id` at once. It uploads the snapshot if the bucket lacks it, writes the manifest, then starts the VM if it is not running. Asking for the same workspace, recipe, parameters and source while that task is queued or running returns the existing task with `already: true`.

`rust-test` always passes `--no-fail-fast` to cargo, so with several packages every crate's suites run and one failing crate does not hide the others; the task ends `failed` if any did. `test_args` go to the test harness, after `--`.

`task wait` holds for at most 50 seconds and returns the current state either way. Call it again while `done` is false. A task ends as `passed`, `failed`, `cancelled`, `timed_out`, `refused` or `interrupted`. While a task is still queued, `task show` and `task wait` start the worker again if it has powered off.

If the queue write fails or is never answered, the task is recorded as `unsent` and the error names it. `task show` then says whether the worker has it. The same work can be run again.

`artifact pull` downloads into the folder you name and checks each file's SHA-256 and size. A file already there with the right hash is left alone. A file with the wrong hash is replaced. Artifact names are plain file names. Anything else in a result is not listed.

`rust-test` takes harness arguments with `--test-args`. The cargo recipes need `--packages`; `render-glb` takes none. Write one that starts with a hyphen as `--test-args=--nocapture`.

## Render GLB files

`render-glb` renders every `.glb` file in the snapshot to PNG images on the worker's CPUs, so the outputs of a mesh, retopology or rigging run can be looked at without a desktop. Register a workspace whose patterns take the files in:

```sh
modelpnt workspace add renders --root /full/path/to/models --worker build-1 --pattern "**/*.glb"
modelpnt task plan renders --recipe render-glb
modelpnt task run  renders --recipe render-glb --wireframe --timeout-s 5400 --yes
modelpnt artifact pull t-20261218T201500Z-3f9c2a1b --dir /full/path/to/renders
```

| flag | values | worker's default |
| --- | --- | --- |
| `--views` | turntable views per file, the first from the front | 4 |
| `--size` | width and height in pixels, 256 to 2048 | 1024 |
| `--samples` | render samples per pixel, 1 to 256 | 32 |
| `--wireframe` | also render each view with the mesh's edges drawn over it | off |

Each file is shown as imported, with an armature in its rest pose. For a file `models/rock.glb` the artifacts are `models-rock-shaded-0.png` and on, `models-rock-wire-0.png` with `--wireframe`, `models-rock-bones-0.png` when the file has joints (the mesh see-through, the bones drawn inside it), and `models-rock-sheet.png`, a contact sheet with a row per kind. `render.json` lists every file with its counts of meshes, vertices, faces, triangles, quads, joints, skinned meshes, materials, images and animations, its size, and the images made from it.

The worker fetches one pinned Blender release the first time and checks its SHA-256; later tasks reuse it. A file that fails to render fails the task, and the other files' images are still kept. `--timeout-s` covers all the renders together: a few seconds per image at the defaults on 16 vCPUs, more for dense meshes.

## Commands

| CLI | MCP | Purpose |
| --- | --- | --- |
| workspace add, show, list, plan, remove | add_workspace, show_workspace, list_workspaces, plan_workspace, remove_workspace | Register a source tree and its allow-list |
| worker add, show, list, remove | add_worker, show_worker, list_workers, remove_worker | Record a VM and its bucket; show reads its status, heartbeat and queue |
| worker start, stop | start_worker, stop_worker | Start or stop the VM |
| task plan, run | plan_task, run_task | Preview, then upload and queue |
| task show, list, wait, cancel | show_task, list_tasks, wait_task, cancel_task | Follow a task or ask the worker to stop it |
| artifact list, pull | list_artifacts, pull_artifact | See and download what a task produced |

## Agent access

Plans, lists, `show_task`, `wait_task`, `show_worker` and `list_artifacts` need no power. A plan returns counts and a hash and names no file.

`add_workspace`, `run_task` and `pull_artifact` need `--allow-content`: they name a local folder, upload from it or write into one. A log tail from `show_task` needs it too, because a build log can echo source. `run_task`, `add_worker`, `remove_worker`, `remove_workspace` and `cancel_task` need the deploy power. `start_worker` and `stop_worker` need the lifecycle power.

`run_task`, `cancel_task`, `start_worker`, `stop_worker` and both removals need `confirm: true`, or `--yes` on the command line.

With an MCP compute budget set, `run_task` is refused: a task has no reservation against the budget yet. `cancel_task` and the removals stay available.

Ledger rows and events hold task IDs, names, hashes and states. They hold no token. A manifest carries a recipe name and checked values only, never a command line, an environment or a credential.

## Limits

- Modelpnt does not create, resize or delete the VM, and does not remove a finished task's objects from the bucket.
- A stopped VM still bills for its disk. A removed worker's VM keeps billing if it is running.
- Starting or stopping returns once Google accepts the request. `worker show` says where the VM stands.
- An interrupted task is not rerun automatically.

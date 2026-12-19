# Tasks on a worker VM

A task is one durable unit of work, such as a cargo build, that runs on a persistent Compute Engine VM while you keep working. Modelpnt uploads a snapshot of your source to a Cloud Storage bucket and writes a small manifest beside it. The runner on the VM picks the manifest up, runs a fixed recipe and writes status, log, result and artifacts back to the bucket. Nothing connects to the VM directly. The exchange is specified in [the worker protocol](worker-protocol.md).

Modelpnt does not create the bucket. For the fixed recipes, make the VM once, install the runner, then record the VM as a worker. To run your own heavy commands, let modelpnt create an [exec host](exec-hosts.md) instead.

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

The recipe is the global `--recipe` flag: `rust-build`, `rust-test`, `rust-clippy`, `render-glb`, `decimate-glb`, or `run-command` on an [exec host](exec-hosts.md).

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

`rust-test` takes harness arguments with `--test-args`. The cargo recipes need `--packages`; `render-glb` and `decimate-glb` take none. Write one that starts with a hyphen as `--test-args=--nocapture`.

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

## Decimate GLB files

`decimate-glb` lowers the triangle count of every `.glb` file in the snapshot on the worker's CPUs, with the same pinned Blender. It keeps each file's UVs, materials and images, and for a rigged file its skeleton and skin weights. Give the target as a triangle count or as a share of each file's own triangles, never both:

```sh
modelpnt workspace add models --root /full/path/to/models --worker build-1 --pattern "**/*.glb"
modelpnt task plan models --recipe decimate-glb --faces 5000
modelpnt task run  models --recipe decimate-glb --faces 5000 --yes
modelpnt task run  models --recipe decimate-glb --percent 20 --yes
modelpnt artifact pull t-20261218T201500Z-3f9c2a1b --dir /full/path/to/low
```

| flag | values |
| --- | --- |
| `--faces` | triangles to bring each file down to, 100 to 1,000,000; a file that already has fewer is not reduced |
| `--percent` | share of each file's own triangles to keep, 1 to 99 |

For a file `models/rock.glb` the artifact is `models-rock.glb`. `decimate.json` lists every file with what was measured in the source (`before`) and in the written file read back (`after`): meshes, vertices, faces and triangles; meshes with UVs, materials, textured materials and images; joints, skinned vertices, vertices with no bone weight and the most bones on one vertex; open and non-manifold edges, counted with coincident vertices welded; and the bounding box. `kept` says whether the UVs, materials, images, joints, skin and animations are all still there. `change` says how far the result moved: `surface_mean` and `surface_most` are distances from the new surface to the old one, and `box` the bounding box's movement, all as fractions of the model's diagonal; `colour_mean` is the difference in texture colour seen at the same place, 0 to 1; `skin_mean` and `skin_most` are the share of a vertex's bone weight that now sits on other bones than at the nearest old vertex.

The method is edge collapse, Blender's Decimate modifier. A GLB stores a vertex once for each UV island it borders, so the file as stored is open along every texture seam; decimating it that way pulls the seams apart. The recipe therefore welds coincident vertices first, which leaves the UV seams on the face corners, collapses edges, and writes smooth normals with edges bent more than 60 degrees kept hard. It does not make new UVs or bake a new texture, so a model whose texture is cut into many small islands keeps many more vertices than a clean low-poly of the same triangle count would have.

A file fails, and so does the task, when Blender cannot read or write it or when `kept` has a `false`; the other files' outputs are kept, and a file that lost something is still uploaded so it can be looked at. Numbers do not show a damaged silhouette: run `render-glb --wireframe` over the pulled files and look. One file of 49,000 triangles takes under a minute on 16 vCPUs, once Blender is there.

## Commands

| CLI | MCP | Purpose |
| --- | --- | --- |
| workspace add, show, list, plan, remove | add_workspace, show_workspace, list_workspaces, plan_workspace, remove_workspace | Register a source tree and its allow-list |
| worker add, show, list, remove | add_worker, show_worker, list_workers, remove_worker | Record a VM and its bucket, or create and delete an exec host; show reads its status, heartbeat and queue |
| worker start, stop | start_worker, stop_worker | Start or stop the VM |
| runner set | set_runner | Move an exec host modelpnt created onto this build's runner; it switches at its next boot, between tasks. Without `--yes`, the plan |
| task plan, run | plan_task, run_task | Preview, then upload and queue |
| task show, list, wait, cancel | show_task, list_tasks, wait_task, cancel_task | Follow a task or ask the worker to stop it |
| artifact list, pull | list_artifacts, pull_artifact | See and download what a task produced |

## Agent access

Plans, lists, `show_task`, `wait_task`, `show_worker` and `list_artifacts` need no power. A plan returns counts and a hash and names no file.

`add_workspace`, `run_task` and `pull_artifact` need `--allow-content`: they name a local folder, upload from it or write into one. A log tail from `show_task` needs it too, because a build log can echo source. `run_task`, `add_worker`, `remove_worker`, `remove_workspace`, `cancel_task` and `set_runner` need the deploy power. `start_worker` and `stop_worker` need the lifecycle power.

`run_task`, `cancel_task`, `start_worker`, `stop_worker` and both removals need `confirm: true`, or `--yes` on the command line. So do `add_worker` with `create: true` and `set_runner`; without it, either call returns the plan.

With an MCP compute budget set, `run_task` is refused: a task has no reservation against the budget yet. `cancel_task` and the removals stay available.

Ledger rows and events hold task IDs, names, hashes and states. They hold no token. A manifest carries a recipe name and checked values only, never an environment or a credential. Only `run-command` carries a command line, which only an exec host accepts.

## Limits

- Before it creates or starts an exec host, modelpnt checks the project's vCPU and disk quotas. It does not check them for a plain worker.
- Modelpnt does not create, resize or delete a plain worker's VM, and does not remove a finished task's objects from the bucket. It creates and deletes only exec hosts.
- A stopped VM still bills for its disk. A removed worker's VM keeps billing if it is running.
- Starting or stopping returns once Google accepts the request. `worker show` says where the VM stands.
- An interrupted task is not rerun automatically.

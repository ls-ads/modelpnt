# For agents

This page is for an AI agent that has modelpnt's MCP tools and nothing else. The first half is how to get GPU work done with them. The second half, [launching the server](#launching-the-server-and-its-powers), is for the person who starts it.

## The model in ten lines

1. A **session** is one Colab A100 with a queue. It is started once, runs whatever is queued on it, and gives the GPU back when the queue has been empty for its idle window, or at its lifetime.
2. A **recipe** is one pinned model run: `trellis2-512` turns an image into a mesh, `unirig` a mesh into a rig. `list_recipes` with `kind: "batch"` names them and says what each takes and makes.
3. A **pipeline** is a chain of recipes where each step's product is the next step's input. You submit it once; nobody carries a file between steps.
4. The **bucket** is how files move. You put inputs under `PREFIX/inputs/`, a run writes under `PREFIX/out/`. Nothing else goes in or out of the GPU machine.
5. **Defaults** (the bucket, the Colab quota project, a prefix root, session limits) are set by the person once. Leave those arguments out; the result's `defaults_used` says what was filled in.
6. `plan_*` tools change and cost nothing. Call the plan first; it tells you what the real call needs.
7. Anything that spends or cannot be undone needs `confirm: true`, and a **power** the person granted when starting the server. A call without its power is refused with the line that grants it: pass that line to the person, do not work around it.
8. `run_colab`, `run_batch`, `run_pipeline` and `send_input` need the `deploy` and `content` powers. Content is off unless the person turned it on.
9. Every result has a `next`. When in doubt, do what it says.
10. Arriving with no context, call `status`. It asks no provider anything and its `gpu_work` block says what is configured, whether a session is up, what ran lately and what to call.

## Start here: `status`

```json
{"tool": "status", "args": {}}
```

Read `gpu_work`:

| Field | What it tells you |
| --- | --- |
| `defaults.set` | The bucket, project, prefix root and session limits your calls will get. |
| `defaults.unset` | What is not configured, each with the `set_with` command. Only the person can run it: give them the command. |
| `session` | The session the ledger has as up, with its `session_id`, `stop_at` and `slots`; `null` when none. The ledger can be behind: `show_session` asks Colab. |
| `session_runs_open` | Runs queued or running on it. |
| `pipelines`, `batches` | The last three of each, with their states. |
| `verified` | Recipes that have finished a live run, per platform. |
| `next` | The calls for the common intents below. |

## Make a rigged low-poly prop from an image

1. Plan. `asset` is a short name for the thing; with a prefix root configured, the chain's folder becomes `ROOT/ASSET`.

   ```json
   {"tool": "plan_pipeline", "args": {"pipeline": "character", "asset": "stump-01"}}
   ```

   Read `plan.problems` (must be empty, or you understand each line), `plan.use.output_use` (what the result may be used for), `plan.runs` (whether a session is up) and `plan.you_stage`: every input you must send, each with a ready `send_with` call.

2. If `plan.runs.session` is `null`, start one. The limits come from the defaults; `plan_session` shows them first. With no default lifetime configured, give `max_life_s` (seconds) yourself.

   ```json
   {"tool": "start_session", "args": {"confirm": true}}
   ```

3. Send each input `plan.you_stage` lists, using its `send_with.args` with the real path. The path is on the machine modelpnt runs on.

   ```json
   {"tool": "send_input", "args": {"prefix": "art/stump-01/1-trellis2-512", "name": "source.png", "path": "C:/work/stump.png", "confirm": true}}
   ```

4. Run, with the same arguments as the plan and `confirm`.

   ```json
   {"tool": "run_pipeline", "args": {"pipeline": "character", "asset": "stump-01", "confirm": true}}
   ```

   Keep `pipeline_id`. `state` is `running` and every step is `queued`. If the answer has `staged: false`, the recipe's pinned weights were still being copied to the bucket: call it again with the same arguments, as its `next` says.

5. Read it, as often as you like. Nothing else is needed for the chain to complete: each step starts by itself when the one before finishes.

   ```json
   {"tool": "show_pipeline", "args": {"pipeline_id": "p-0123456789ab"}}
   ```

   Read `state` (`running`, `finished`, `failed`, `stopped`), each `steps[].state` and `stage`, and when `state` is `finished`, `final_product.path`: the rigged GLB in the bucket. Each step's other files are under its own `steps[].prefix`, in `out/`.

For another chain give your own steps instead of a name: `"steps": ["trellis2-512", "bpt", "skintokens"]`. The plan refuses a chain whose kinds do not meet, and says which step.

## Which chain to use

Use `creature` (`trellis2-512`, then `unirig`) for anything with limbs, and for any asset that should keep its texture. It is the same four calls with `"pipeline": "creature"`.

One comparison on a four-legged creature image, on a Colab A100, decided this. It is one image, so treat it as a starting point and look at every result with `render-glb`.

| Chain | Result |
|---|---|
| `trellis2-512` → `unirig` | Textured mesh; 26 joints laid out as a spine, neck, head and four legs |
| `trellis2-512` → `skintokens` | Textured mesh; 25 joints, less clearly connected than UniRig's |
| `trellis2-512` → `meshanything-v2` → `unirig` or `skintokens` | Low-poly but with holes and no texture; 34 joints |
| `hunyuan3d-21` → `meshanything-v2` → `unirig` | Mesh broken into slabs; not usable |

The learned retopology recipes drop the texture and, on organic shapes, tear the surface. To lower the triangle count of a rigged result, decimate it with the `decimate-glb` task instead: that keeps the texture, the skeleton and the skin weights, and needs no desktop. Pull the chain's `final_product` into a folder, register the folder as a workspace on a build worker, and run:

```json
{"tool": "add_workspace", "args": {"name": "creature-low", "root": "/full/path/to/folder", "worker": "build-1", "patterns": ["*.glb"]}}
{"tool": "run_task", "args": {"workspace": "creature-low", "recipe": "decimate-glb", "faces": 5000, "confirm": true}}
{"tool": "wait_task", "args": {"task_id": "t-20261218T201500Z-3f9c2a1b"}}
{"tool": "pull_artifact", "args": {"task_id": "t-20261218T201500Z-3f9c2a1b", "dir": "/full/path/to/low"}}
```

Give `faces` (triangles per file) or `percent` (of the file's own triangles). Read `decimate.json`: every `kept` value should be `true`, and `change` says how far the surface, the texture colour and the skin weights moved. Then render the pulled files with `render-glb` and `wireframe: true` and look, because thin parts such as fur tufts, ears and toes are what a low target flattens first. On the one creature tried, 49,000 triangles went to 10,000 with little visible loss and to 5,000 with a visibly faceted outline; both kept the texture and all 26 joints. [Tasks on a worker VM](tasks.md#decimate-glb-files) has the details. `character` keeps its retopology step for hard-surface props where a clean low-poly shell matters more than texture.

## Many assets in one run

To make many creatures, do not run the chain once for each picture: every run pays for its machine, its install and its weights again. Run the chain once in its many-items form. You send one archive of pictures; each step works through all of them on one machine; the result is one archive of rigged GLBs and a folder for each item. [How the form works](cloud-art.md#many-items-in-one-run).

The pictures are transparent PNG cutouts, as for a single run, named for the asset: `fox.png` becomes the item `fox`. A name is letters, digits, `.`, `_` and `-`. Put nothing else in the archive, and at most 64 pictures.

```sh
tar -cf items.tar -C pictures .          # 25 pictures: pictures/fox.png, pictures/owl.png, ...
```

**On RunPod**, a Pod for each step, so two confirmed calls:

```json
{"tool": "plan_pipeline", "args": {"pipeline": "creature", "asset": "herd-01", "many": true, "target": "runpod", "max_run_s": 7200}}
{"tool": "send_input", "args": {"prefix": "art/herd-01/1-trellis2-512", "name": "items.tar", "path": "C:/work/items.tar", "confirm": true}}
{"tool": "run_pipeline", "args": {"pipeline": "creature", "asset": "herd-01", "many": true, "target": "runpod", "max_run_s": 7200, "confirm": true}}
{"tool": "show_pipeline", "args": {"pipeline_id": "p-0123456789ab"}}
```

When `show_pipeline` says `state: "waiting"`, make the call in `next.start_it`: the same `run_pipeline` again, which copies `meshes.tar` into the rig step's inputs and starts its Pod. At a terminal the same is `modelpnt pipeline plan|run --pipeline creature --asset herd-01 --many --target runpod --max-run-s 7200`, with `--yes` on `run`, and `modelpnt input send` for the archive.

If `run_pipeline` answers that RunPod created no Pod, Community Cloud had none of that GPU to give at that moment, whatever the plan's stock figure said. Call again, or add `"secure": true` (`--secure`) to both calls: each step's Pod then comes from Secure Cloud, at its price. `"gpu": "NVIDIA RTX A5000"` (`--gpu`) on both calls makes every step's Pod that GPU type instead of the cheapest that fits, as `run_batch` takes it; a step whose recipe cannot use it is refused before a Pod is made. `plan_pipeline`, `run_pipeline` and the `pipeline` commands all take both. If a tool list shows neither, the MCP server was started from an older build: restart it.

Both recipes in `creature`, like most here, pin a torch build that has no kernels for the newest cards (RTX 50, RTX PRO Blackwell, B200), and say so with `max_cuda_capability` in their `recipe.ini`. Such a step is never placed on a newer card, nor on a card modelpnt cannot place in a generation; a `gpu` naming one is refused before a Pod is made. `plan_batch` for the step's recipe shows `max_cuda_capability`, and its `gpus_ruled_out_by_build` lists the cards it passed over for that, each with its capability or `not known`. If that leaves nothing in stock, try again later or with `secure` changed.

**On a Colab session**, both steps are queued at once and the second starts by itself:

```json
{"tool": "start_session", "args": {"confirm": true}}
{"tool": "send_input", "args": {"prefix": "art/herd-01/1-trellis2-512", "name": "items.tar", "path": "C:/work/items.tar", "confirm": true}}
{"tool": "run_pipeline", "args": {"pipeline": "creature", "asset": "herd-01", "many": true, "max_run_s": 7200, "confirm": true}}
{"tool": "show_pipeline", "args": {"pipeline_id": "p-0123456789ab"}}
```

Call `show_pipeline` every half hour or so while it runs: it hands the session the fresh storage token a chain this long needs. `stop_session` when it has finished.

What to read when it has finished:

- `final_product.path` is `.../2-unirig/out/rigs.tar`: one `NAME.glb` for each creature that was rigged, and `items.json`.
- `.../2-unirig/out/result.json` lists every item under `items` with its `state`, `seconds` and `peak_vram_bytes`, and says `result`: `passed`, `partial` or `failed`. **A step whose `result` is `partial` still ends `finished`**, so the pipeline's `state: "finished"` does not mean all 25 came through: read `finished`, `failed`, `not_started` and `not_supplied` in the last step's `result.json`. `not supplied` is an item the mesh step did not finish; its reason is in `.../1-trellis2-512/out/items/NAME/result.json`.
- Each creature's own files are under `.../1-trellis2-512/out/items/NAME/` (`candidate.glb`, two previews, `validation.json`, `result.json`) and `.../2-unirig/out/items/NAME/` (`rigged.glb`, `validation.json`, `result.json`).

`max_run_s` is each step's hard stop and must cover the whole batch: the install, then every item. One live run on RunPod, four pictures: the mesh step took 18 minutes to install, 81 seconds to load and then 26 to 91 seconds a picture on an RTX A5000; the rig step took 4 minutes to install and then about 85 seconds a mesh on an RTX 2000 Ada. For 25 that is about 45 minutes for each step, so `7200` leaves room; the run stops its work a tenth of that early to upload. A Pod ends itself when the run does, so a generous `max_run_s` costs nothing unless it is used. On a session, its lifetime has to cover both steps. An item that could not finish before the stop is `not started`, never half made. To finish those, or to retry the failed ones after replacing their pictures, send the new `items.tar` and make the same `run_pipeline` call once with `"fresh": true`: without it a finished step is skipped as a whole. Each step then runs again on a new machine, restores what is in the bucket, pays its install again, and makes only the items that are not already finished for the same file. On RunPod, start the second step with the call `show_pipeline` gives, which has no `fresh`. This path has unit tests for the recipes' side and has not been run live.

Not there yet: the plan does not look inside the archive, so a wrong file name is found in the run's first seconds and not before; every item shares one seed and one set of params; and only `trellis2-512` and `unirig` have the form, so `creature` is the one defined chain that takes `many`.

## Animating a rigged result

No recipe here turns a rigged creature into a game-ready animation yet. Two were tried on one four-legged rig; treat both as experiments.

| Recipe | What it needs | What one live run gave |
|---|---|---|
| `anytop` | The rig only; no prompt, a seed is the one control | A 6 s clip in about 4 minutes on an 8 GB card. The legs paddle and never reach the ground |
| `puppeteer-anim` | The rig and a short video of that same mesh moving, from a known camera on white | Follows the video when seen from its camera; weak in depth, no ground contact, no loop. About 44 minutes on a 48 GB card |

Neither makes a walk cycle to ship, and both use non-commercial weights. For two-legged, human-shaped characters, make a clip with `momask` or `hy-motion-1` and retarget it onto the rig in a modelling tool. For other shapes, animate by hand or drive the legs procedurally in the engine.

## Make a motion clip from a prompt

The same four calls with the `motion` pipeline. Its input is text, sent as text:

```json
{"tool": "plan_pipeline", "args": {"pipeline": "motion", "asset": "shuffle-walk"}}
{"tool": "send_input", "args": {"prefix": "art/shuffle-walk/1-momask", "name": "prompt.txt", "text": "a person shuffles forward slowly, dragging one leg", "confirm": true}}
{"tool": "run_pipeline", "args": {"pipeline": "motion", "asset": "shuffle-walk", "confirm": true}}
{"tool": "show_pipeline", "args": {"pipeline_id": "p-0123456789ab"}}
```

`final_product.path` is a BVH file.

## Run my own Python on the GPU

Queue code on the session. It needs no recipe.

```json
{"tool": "run_colab", "args": {
  "code": "import os, pathlib\nsrc = pathlib.Path(os.environ['MODELPNT_INPUT_DIR'])\nout = pathlib.Path(os.environ['MODELPNT_OUT_DIR'])\n(out / 'sizes.txt').write_text(str((src / 'mesh.glb').stat().st_size))\n",
  "detach": true, "max_run_s": 900, "session_id": "s-0123456789ab",
  "prefix": "scratch/mesh-size", "inputs": ["mesh.glb"], "vram_gb": 4, "confirm": true}}
```

What the code can rely on:

- Each name in `inputs` is fetched from `PREFIX/inputs/` in the bucket into the folder named by the environment variable `MODELPNT_INPUT_DIR` before the code starts. `send_input` puts a file there. A name that is not in the bucket fails the run before the code runs.
- Every file the code writes under the folder named by `MODELPNT_OUT_DIR` is uploaded to `PREFIX/out/` when the run ends. Files written anywhere else stay on the machine and go when it does.
- `max_run_s` is a hard stop. `vram_gb` says how much GPU memory the code needs, so the session can run it beside other work; leave it out and it runs alone.
- Without `prefix` the run has no bucket: nothing is fetched or uploaded, and its printed output is all you get.

Then read it with the `colab_id` the call returned. `stdout` is the end of the log, and is only passed on when the server has the content power.

```json
{"tool": "show_colab", "args": {"colab_id": "c-0123456789ab", "log_bytes": 4000}}
```

Never put a key, token or password in `code`.

## Playtest a build on a GPU

The `headless-app` recipe runs any Linux program on a RunPod GPU for a bounded time and returns its log, the files it wrote and what the card did ([recipe](../recipes/headless-app/README.md)). For a game: build a Linux release, then pack the binary with every folder it reads at run time, as they sit beside it.

```sh
# app.tar.gz: the binary at the top, executable, and its data folders
mkdir -p stage && cp my-game stage/ && chmod +x stage/my-game && cp -r assets packs stage/
tar -czf app.tar.gz -C stage .
cat > run.json <<'EOF'
{"command": ["./my-game", "--headless", "--frames", "1800", "--stats", "stats.json",
             "--shot", "shots/end.png"],
 "timeout_s": 900, "collect": ["stats.json", "shots/*.png"]}
EOF
gcloud storage cp app.tar.gz run.json gs://BUCKET/playtest/build-42/inputs/
modelpnt batch plan --recipe recipes/headless-app/recipe.ini --bucket BUCKET --prefix playtest/build-42 --max-run-s 1800 --json
modelpnt batch run  --recipe recipes/headless-app/recipe.ini --bucket BUCKET --prefix playtest/build-42 --max-run-s 1800 --yes --json
modelpnt batch show --batch-id B --log-bytes 4000 --json
gcloud storage cat gs://BUCKET/playtest/build-42/out/report.json
```

With the MCP tools alone the same is `send_input` for each of the two files, then `plan_batch`, `run_batch` and `show_batch` with the same recipe path and prefix. When `run_batch` answers `booting`, the run has not started: call `show_batch` about once a minute until it says `running`, or the Pod ends itself unused at `start_by`. A build made by a task is fetched with `modelpnt artifact pull TASK_ID --dir DIR`. Use a new prefix for each build: a rerun on the same prefix runs the program again on a new Pod and replaces that prefix's report. `MODELPNT_STORAGE_TOKEN` must be set for `run` and `show`.

Read `report.json` first: `result` (`passed` or `failed`), `exit_code`, `timed_out`, `adapter` (what the program logged it drew with), `on_nvidia_gpu`, `peak_gpu_util_pct`, `peak_gpu_memory_mib`, `frames` and `fps`. `on_nvidia_gpu` is about what the program drew with, and comes only from the adapter it logged:

- `true`, with an NVIDIA adapter: the frames were drawn on the card.
- `false`, with an `llvmpipe` adapter: the frames were drawn by the CPU. `loader_errors` and `graphics.json` (`attempts`, `fallback`, `diagnosis`) say why the card was not usable, and the frame times say nothing about the GPU.
- `null`: the program logged no adapter, because it ended before drawing (a refused flag, a crash at start) or does not log one. Nothing is known about what it drew with; read `exit_code` and the log. It does not mean the card was missed.

`vulkan.nvidia_listed` says whether the card could be reached at all, and `vulkan.repaired_by: egl-icd` that the graphics stage had to point Vulkan at the driver's EGL entry point, which RunPod's containers have needed. The program's whole output is `out/app.log`; `out/run.log` is the run's own log with the program's output in it.

### Several captures on one Pod

Each batch run is a new Pod: about a minute before the program starts, measured on hosts that already held the image, and longer on one that has to pull it. For several short captures of one build, give `run.json` a list of `runs` and they execute one after another on the same Pod, in the same unpacked folder:

```json
{"runs": [
  {"name": "forest", "command": ["./my-game", "--headless", "--scene", "forest", "--shot", "shots/forest.png"],
   "timeout_s": 180, "collect": ["shots/forest.png"]},
  {"name": "cave", "command": ["./my-game", "--headless", "--scene", "cave", "--shot", "shots/cave.png"],
   "timeout_s": 180, "collect": ["shots/cave.png"], "env": {"RUST_LOG": "info"}},
  {"name": "frames", "command": ["./my-game", "--headless", "--frames", "1800", "--stats", "frames.json"],
   "timeout_s": 300, "collect": ["frames.json"]}
]}
```

Each run has a `name` (letters, digits, `.`, `_`, `-`), its own `command`, `timeout_s`, and optionally `collect` and `env`. One that fails does not stop the others. Read `report.json`: `result` is `passed` only when every run exited 0 in its time; `runs[]` has one entry for each, with its own `result`, `exit_code`, `timed_out`, `wall_s`, GPU peaks, `adapter`, `on_nvidia_gpu` and `collected`. Each run's log is `out/runs/NAME/app.log`, its GPU samples `out/runs/NAME/gpu-samples.csv`, and its collected files `out/files/NAME/`. `show_batch` says `failed` when any run failed; the other runs' files are there all the same.

Set `max_run_s` to the sum of the timeouts plus about three minutes. The runs share it: a run is cut at the batch's hard stop less two minutes for the upload, and one with under ten seconds left is not started and says so (`not_started: true`). The folder is not reset between runs, so give each run its own output file names.

### Data that rarely changes: upload it once

Keep the large, rarely changing files out of `app.tar.gz`. Pack them as `data.tar.gz`, laid out as the program finds them beside the binary, and stage it once under a prefix of its own. Then every `run.json` names it, in either form:

```json
{"runs": [ ... ],
 "shared": {"data.tar.gz": {"prefix": "playtest/data-3f2a9c1e04b7", "sha256": "the archive's SHA-256, 64 hex digits"}}}
```

The Pod reads `playtest/data-3f2a9c1e04b7/inputs/data.tar.gz` from the same bucket, checks the SHA-256, unpacks it first and `app.tar.gz` over it. Nothing is copied into the run's prefix. A wrong hash or a missing archive ends the run `failed` before the program starts, with the reason in `show_batch`.

The three cases, with `R=recipes/headless-app/recipe.ini`:

```sh
# 1. New data: stage the archive once, under a prefix named for its hash.
sha256sum data.tar.gz                    # goes into run.json, and its first digits into the prefix
gcloud storage cp data.tar.gz gs://BUCKET/playtest/data-3f2a9c1e04b7/inputs/data.tar.gz
#    (64 MiB or less: modelpnt input send --prefix playtest/data-3f2a9c1e04b7 --name data.tar.gz --path data.tar.gz --yes)
modelpnt input send --prefix playtest/build-42 --name app.tar.gz --path app.tar.gz --yes
modelpnt input send --prefix playtest/build-42 --name run.json --path run.json --yes
modelpnt batch plan --recipe $R --prefix playtest/build-42 --max-run-s 1200 --json
modelpnt batch run  --recipe $R --prefix playtest/build-42 --max-run-s 1200 --yes --json
modelpnt batch show --batch-id B --log-bytes 4000 --json

# 2. A new binary, the same data: only the small files, under a new prefix. run.json is unchanged.
modelpnt input send --prefix playtest/build-43 --name app.tar.gz --path app.tar.gz --yes
modelpnt input send --prefix playtest/build-43 --name run.json --path run.json --yes
modelpnt batch run  --recipe $R --prefix playtest/build-43 --max-run-s 1200 --yes --json

# 3. Nothing new: the same call again. Nothing is uploaded; the runs execute again on a new Pod
#    and the report under that prefix is replaced.
modelpnt batch run  --recipe $R --prefix playtest/build-43 --max-run-s 1200 --yes --json
```

Over MCP the same is `send_input` for `app.tar.gz` and `run.json`, then `plan_batch`, `run_batch`, `show_batch`. `batch plan` does not read `run.json`, so a wrong `shared` entry is found by the run, not the plan.

Two reports from live use, not guarantees:

- `input send` and `send_input` refuse a file over 64 MiB. A larger one is copied straight to `gs://BUCKET/PREFIX/inputs/NAME` with `gcloud storage cp`.
- Community Cloud Pods have sometimes stalled before SSH answered, where a Secure Cloud Pod started at once. A Pod that has not answered 20 minutes after the request is terminated. To use Secure Cloud only, add `--secure` to `batch plan` and `batch run`, or `"secure": true` to `plan_batch` and `run_batch`; the plan shows its higher price.

## The session is gone

Sessions end by design: at the idle window, at the lifetime, or when Colab takes the machine back. `show_session` or `show_pipeline` then says so, and `run_pipeline` refuses with "no Colab session is up".

- To carry on: `start_session` with `confirm`, then the same `run_pipeline` call again. Or pass `"renew": true` to `run_pipeline` (or `run_colab`) to start a new session with the last one's limits and queue on it in one call.
- Nothing finished is lost. Finished steps are in the bucket; `run_pipeline` for the same prefix skips them and feeds the next step from the bucket.
- A step that was running when the machine went is rerun from its last finished stage. A new machine has to install the recipe's environment again, which for `trellis2-512` was most of the run (about 22 of 29 minutes, measured). On RunPod a recipe that names a prebuilt image (`runpod_image`) skips that install when the image matches its pins; `plan_batch` shows the image, and `result.json` says under `image` whether the install was skipped and, if not, why. [A recipe's own image](cloud-art.md#on-runpod).

## A step failed: read the log and retry

`show_pipeline` answers `state: "failed"`, and its `next` holds both calls:

- `next.read_its_log` is the `show_colab` (or `show_batch`) call for the step that failed. Read `reason`, `stage` and `stdout`.
- `next.then_retry` is the `run_pipeline` call to make once you have fixed the cause (a missing input, too little `max_run_s`). It skips the steps that finished and reruns from the one that failed. Add `"fresh": true` only to rerun everything.

The steps after a failed one show `interrupted` with the reason "the step before it ... ended failed": they never started, and nothing was spent on them.

## Use RunPod instead

When no Colab session is available, or the work should not wait for one, add `"target": "runpod"`:

```json
{"tool": "run_pipeline", "args": {"pipeline": "character", "asset": "stump-01", "target": "runpod", "confirm": true}}
```

It differs in one way that matters. Each step is a Pod of its own, and a Pod costs money, so **one call starts one step**:

1. `run_pipeline` starts step 1 and answers `at_step: 1`, `started: true`.
2. `show_pipeline` reads it. When the step has finished and another is due, `state` is `waiting` and `next.start_it` is the call to make.
3. Make that call: the same `run_pipeline` again. It copies the product into the next step's inputs inside the bucket, and starts the next Pod.

`show_pipeline` never creates a Pod. For one recipe alone, `plan_batch` shows the price and the most the run can cost, and `run_batch` runs it. Check `plan.problems` first: a recipe that has finished on Colab may not have on RunPod.

### One recipe, many times: a RunPod session

A batch run pays for everything before its work every time: a new Pod, the install, and every staged file fetched from the bucket, which for a video model is tens of GB. When one recipe will run several times soon, start a session instead and queue jobs on it:

1. `plan_podsession` with the recipe, `max_life_s` and, when the staged files are under another prefix, `weights_prefix`: the GPU, the most the session can cost, how long preparing and one job took on earlier sessions, and which inputs a job brings.
2. `start_podsession` with `confirm`. When it answers `booting`, call `show_podsession` about once a minute until `running`.
3. `run_podjob` with `session_id`, `inputs` (each input name to a file on your machine, such as `{"source.png": "...", "prompt.txt": "..."}`) and `confirm`. Jobs may be queued while the session still prepares; they wait for it.
4. `wait_podjob`, then `pull_podjob` with `dir`.

The session ends itself `idle_s` after its last job, when its preparation fails, and at `max_life_s` at the latest; `stop_podsession` ends it now. A queue longer than an hour needs a `show_podsession` (or another `run_podjob`) within the hour: each brings the session a fresh storage token. At the command line: `modelpnt podsession plan|start|show|list|stop --recipe RECIPE ...` and `modelpnt podjob run|show|wait|pull`.

## Where you run, and where the heavy work runs

You, the agent, run on the person's machine, and so do your credentials: your model login, your API keys and the person's tokens. modelpnt never installs or runs an agent CLI on a worker, Pod, Colab session or VM. It never copies, syncs, tunnels or relays a key, login or token to one. What goes to a remote host is heavy work: a build, a render, a capture, a model run. You send the command and get its outputs and log back. Commits are made here, never on the host.

For builds, captures and Blender runs on a CPU, use an [exec host](exec-hosts.md):

1. `plan_task` with `recipe: "run-command"`, `command` as a list of words and `outputs` as folders. It says what would be sent and whether the host is busy.
2. `run_task` with `confirm: true`. Only the files changed since the last run are sent. A busy host is refused, naming the task holding it; pass `replace_task_id` to stop that task and run yours.
3. `wait_task` until it is done, then `pull_artifact` with a `dir` to bring back the log and the output folders.

The host runs one command at a time, without a shell. Put pipes and several steps in a script in the tree. Never put a secret in a command: it is stored in the bucket and the ledger. When a run builds an asset, pass `platform` (`linux-x86_64`), because the same asset built on another platform can come out with different bytes. A host whose project quota has no room is refused before anything starts, with the quota and the workers to stop named: pass that on to the person.

## What am I allowed to ship

Every recipe declares what its outputs may be used for, and a chain is as restricted as its most restricted step. `plan_pipeline` and `show_pipeline` give the chain's `output_use` and every step's `restriction`:

| `output_use` | Meaning |
| --- | --- |
| `releasable` | The licence allows release. Keep its notices. |
| `owner-accepted` | A restriction, usually non-commercial use only, that the owner has accepted for development. |
| `private-study` | Private study only. The files are marked `PRIVATE-study` and must not enter any asset pipeline. |

Most of the models here are `owner-accepted`: non-commercial, or under terms the owner took on knowingly. Treat everything they make as development and prototyping material. It must not go into a shipping asset pipeline that requires CC0 or otherwise unrestricted inputs unless the owner decides so. That is the owner's decision, not yours: report the `output_use` and the restrictions with the result, and do not launder a file by renaming or converting it.

## Costs and limits

- A session consumes Colab compute units for the whole time it is up, idle time included. Nothing reads the remaining balance. `stop_session` when the work is done; do not leave one idling for its window.
- One A100 at a time: Colab refused this account a second runtime while one was up. More work means more runs on the one session (`slots`), or RunPod.
- The storage token a run uses lasts about an hour. `show_pipeline` hands the session a fresh one each time it is called, so call it now and then during a long chain. For a single run, `show_session` or `show_colab` with `"upload": true` does the same.
- On RunPod the most a run can cost is its hourly price times `max_run_s`. `plan_batch` shows it, and a run that could cost more than the balance or the MCP compute budget is refused.
- What has actually been run, on which GPU, and how long it took is in [`recipes/verified.ini`](../recipes/verified.ini), and in every plan. A recipe not listed there has not finished a live run.

## Launching the server and its powers

### Defaults for GPU work

An agent should not have to be told your bucket or project on every call. Set them once, at a terminal; `config` is not an MCP operation, so an agent cannot. The names stay in your per-user config and in no repository.

```sh
modelpnt config set colab --project PROJECT --session-max-life-seconds 14400 --session-idle-seconds 900 --session-slots 2
modelpnt config set batch --bucket BUCKET --prefix-root art --recipes-dir /path/to/modelpnt/recipes
```

`--recipes-dir` lets a call name a recipe or pipeline (`unirig`, `character`) instead of giving a path; without it, names resolve only when the server was started in the repository. A call that names a bucket, project or prefix itself is never overridden. Each result lists what was filled in under `defaults_used`, and `status` shows what is set. The environment and `--env-file` override the config, under `COLAB_QUOTA_PROJECT`, `MODELPNT_BUCKET`, `MODELPNT_PREFIX_ROOT`, `MODELPNT_RECIPES_DIR`, `COLAB_SESSION_MAX_LIFE_S`, `COLAB_SESSION_IDLE_S` and `COLAB_SESSION_SLOTS`.

The storage token is short-lived, so name the command that mints it instead of a value; a server that stays up for hours then gets a fresh one for every call:

```sh
modelpnt config set storage --key-command "gcloud auth print-access-token --impersonate-service-account=WORKER_ACCOUNT --scopes=https://www.googleapis.com/auth/devstorage.read_write"
```

Running anything on a GPU also needs the content power (below), a Colab key command, a Google key command for the bucket, and a storage token: see [Google setup](google-cloud.md) and [queue coordination](gpu-queue.md).

### The server

For shared CPU builds, Cloud Run tasks and personal Colab runtimes, see [queue coordination](gpu-queue.md).

```sh
modelpnt mcp                                  # every power but content: lifecycle, deploy, bench
modelpnt mcp --deny-spend                     # - start/stop/switch, deploy, benchmarks (all spending)
modelpnt mcp --deny-deploy                    # - deploy, fanout, terminate, volume add only
modelpnt mcp --allow-content                  # + engine logs and the labels and text you wrote
modelpnt install mcp-claude-code              # registers with Claude Code, once per machine
modelpnt install mcp-claude-code --print      # shows that `claude mcp add` line and changes nothing
modelpnt install mcp-claude-code --scope project  # ... for one project instead
modelpnt install mcp-claude-code --allow-content  # ... with the flag; prints the allowance to give
modelpnt install mcp-claude-code --deny-spend     # ... launch flags as `modelpnt mcp` spells them
modelpnt install mcp-claude-code --replace        # ... replacing a different registration
modelpnt install mcp-claude-code --with-env-file  # names your keys file in its launch (terminal only)
modelpnt tools                                # every operation and the power it needs
```

`install` performs exactly its one line and nothing else: it sets no
allowance and writes no modelpnt config. It reads what is registered from
Claude Code's own files. If modelpnt is already registered the same way, it
says so and changes nothing; if a different registration is there it shows
both and stops unless you pass `--replace`; a registration for this folder
that takes precedence is named and left alone. Without `claude` on PATH it
prints the line for you to run. The output is the lines to paste, each on
its own, with everything else after `#`; `--json` gives `target`, `scope`,
`line`, `command`, `allowance`, `status`, `existing` and `said`.

One registration serves every session: `install` registers the server for
you, not for a project (`claude mcp add --scope user`, or your own OpenCode
config), and its launch names no ledger. The server uses your own ledger
from the per-user data folder; `--db` given to `install` pins the launch to
another, and launches that already name one keep working. With nothing set
up yet, the server still starts and each tool says what to run.

The printed launch names no keys file: an agent host's config is often
readable by its agents. The server then finds the provider key in the
credential store (`modelpnt secret set RUNPOD_API_KEY`) or through a key
command (`modelpnt config set runpod --key-command ...`), and `install` says
so when neither is set up. `--with-env-file`, at a terminal, names the file
instead and says what that puts in the host's config.

Every tool is always listed. A call without its power is refused with the
line that turns it on, and arguments outside a tool's schema are refused
rather than adjusted. The server's instructions say which powers are on.

Lifecycle, deploy and bench are on by default: an agent may start, stop,
deploy and benchmark. Each spend still needs `confirm: true`, which the agent can supply.
Set a provider stop time within 24 hours for MCP deployments and starts.
Use [MCP spending](index.md#mcp-spending) to set a persistent compute allowance.
With that allowance enabled, MCP rejects unpriced Cloud Build, Cloud Run and Colab
executions. Cancel and release operations still require their usual permissions
and confirmation. To restrict agents at launch, use `--deny-...` or set a ledger policy.

```sh
modelpnt config set ledger --deny spend      # or lifecycle, deploy, bench
```

Narrowing needs nobody's confirmation; lifting a denial asks you to type the
ledger's full path at a terminal, and no launch flag lifts it. Content takes
two halves: `--allow-content` at launch, and an allowance for the ledger,
given the same way:

```sh
modelpnt config set ledger --allow content
```

A power withheld never stops the server: it starts, and says what is
missing. Give an agent the MCP server, not a shell: the CLI is you and
is not gated.

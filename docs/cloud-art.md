# Image-to-3D batch recipes on Colab

Two batch recipes turn one image into one GLB on a personal Colab GPU: [TRELLIS.2 at 512](../recipes/trellis2-512/README.md) (textured) and [Hunyuan3D 2.1](../recipes/hunyuan3d-21/README.md) (shape only). **Neither has finished a run.** TRELLIS.2's first run failed installing into the Colab image's own Python; its install stage now builds its own pinned Python, torch and CUDA toolkit instead ([what it builds](../recipes/trellis2-512/README.md)), and that has not run. The launcher, the stage bookkeeping and the recipe parsing are tested offline. The install, the inference, the peak memory and the preview render are not, and every such value is marked `UNVERIFIED` in the recipe and repeated in `result.json`. Both recipes are `owner-accepted`: each licence has a restriction the owner has knowingly taken on, stated in the recipe and repeated in every `result.json`.

Sixteen more recipes were written from model cards alone and are listed, with their licences, gates and what each produces, in [the recipe table](../recipes/README.md). None has run. None has its upstream code commit pinned, and each refuses to start, before installing or writing anything, while a pin it needs still begins with `UNVERIFIED`. Five of them describe a model whose upstream has no one-shot command, and refuse as not implemented. Gated weights are never fetched by the runtime. Where a recipe pins the exact files (`trellis2-512` and `pixal3d` do), modelpnt downloads them on your own machine with your Hugging Face key and puts them in the bucket; for the rest you stage your own approved copy as an input. Either way the run goes offline before inference, so nothing unpinned can arrive.

The candidate is a starting point. It has no rig, animation or sockets. Finalize it in Blender for scale, origin, topology and triangle budget, then validate it in the game.

## What a batch recipe is

A recipe with `kind = batch` runs a script to completion instead of serving an endpoint. It has no `port`, `context`, `[tokenizer]`, `[runtime.NAME]` or `[compute]`. Its `[batch]` section states the entry script, the inputs it reads, the outputs it writes, `min_vram_gb`, the accelerators to try in order, `licence`, `licence_url`, `output_use`, `gated` (the Hugging Face repositories the person must have been granted) and optionally `produces` (`object-mesh` unless given; also `refiner`, `splat`, `scene`, `hair`, `hands`).

| `output_use` | Meaning | Outputs |
| --- | --- | --- |
| `releasable` | No licence restriction. A `restriction` is refused. | Plain names under `out/` |
| `owner-accepted` | A restriction the owner has accepted for this recipe. `restriction` is required: one sentence naming it. | Plain names under `out/` |
| `private-study` | A restriction that keeps outputs out of everything else. `restriction` is required. | Quarantined under `PRIVATE-study/` |

`licence`, `licence_url`, `output_use` and `restriction` are written into `result.json` whatever the use. `[pins]` holds every other commit and version the script uses. `[params]` holds its choices. The script reads all of them from the run's job file and holds no pins of its own.

An optional `[fetch]` section lists the input files modelpnt may download from Hugging Face for you. Each line is `input = repository revision path pin`:

```ini
[fetch]
dino/config.json = facebook/dinov3-vitl16-pretrain-lvd1689m ea8dc2863c51be0a264bab82070e3e8836b02d51 config.json blob:ab2a8b183fd4fd5213e9898a7f499c7c857b1a86
dino/model.safetensors = facebook/dinov3-vitl16-pretrain-lvd1689m ea8dc2863c51be0a264bab82070e3e8836b02d51 model.safetensors sha256:dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179
```

The input is one of `[batch] inputs`. The revision is a full 40-digit commit. The pin is `sha256:` with the file's SHA-256 (what Hugging Face lists for a large file), `blob:` with its Git blob id (what it lists for a small one), or both. A line with a branch name, a path that leaves the repository, no pin, or a value that starts with `UNVERIFIED` is refused when the recipe is read. Public weights can be declared the same way. A recipe without the section has its inputs staged by hand.

Deploy, fanout, cache and the other endpoint operations refuse a batch recipe in one line. `colab run --recipe` refuses an endpoint recipe the same way. Batch recipes load by path only. None is compiled in until it has run for real.

## Before spending

- Colab bills the signed-in person's compute units for as long as the runtime exists. Nothing reads the remaining balance. Check it in Colab before and after.
- Read the licences. TRELLIS.2's code and weights are MIT, but the recipe installs nvdiffrast and nvdiffrec under NVIDIA source licences that allow non-commercial use only, and the upstream background model `briaai/RMBG-2.0` is CC BY-NC 4.0. Hunyuan3D 2.1's licence excludes the European Union, the United Kingdom and South Korea, forbids using outputs to improve another model, and needs a separate licence above a million monthly users.
- Request access to `facebook/dinov3-vitl16-pretrain-lvd1689m` for TRELLIS.2, on its Hugging Face page, with the account whose key you give modelpnt. Request `briaai/RMBG-2.0` only if you change `background` to it. Hunyuan3D 2.1 has no gated weights.
- Hunyuan3D 2.1 refuses to start until `eligible_territory = confirmed` is written in its recipe. Accepting the licence's restrictions does not cover this one: the licence grants nothing inside the excluded territories. Write it only if you and the runtime are outside them.

## Storage

The runtime's disk disappears with the runtime. A Cloud Storage prefix is the only place a run's results survive, and the only way large inputs arrive.

```text
gs://BUCKET/PREFIX/inputs/...          what the recipe declares as inputs
gs://BUCKET/PREFIX/out/...             outputs of a releasable or owner-accepted recipe
gs://BUCKET/PREFIX/PRIVATE-study/...   outputs of a private-study recipe
```

`source.png` is yours: upload it to `inputs/` yourself. The files a recipe lists under `[fetch]` are staged by modelpnt. For TRELLIS.2 those are the three files of the pinned DINOv3 snapshot, `dino/config.json`, `dino/preprocessor_config.json` and `dino/model.safetensors`. modelpnt downloads them on your machine with your Hugging Face key, checks each against its pin, and uploads it to `inputs/`. The script checks the same pins again before using them. No Hugging Face token ever reaches the runtime.

Set the two keys this needs once:

```sh
modelpnt secret set HF_TOKEN
modelpnt config set huggingface --key-store HF_TOKEN
modelpnt config set google --key-command "gcloud auth print-access-token"
```

The Hugging Face key is read when a command needs it and is sent to `huggingface.co` only. Large files are answered with a redirect to a download host; modelpnt follows it itself and sends that host no key. The Google token is the one that writes to your bucket from this machine. It is separate from `COLAB_STORAGE_TOKEN` below, which is the narrower one the runtime gets.

`colab run --yes` does the staging itself before it allocates a runtime, so one command is enough. To stage, or only look, without starting a run:

```sh
modelpnt --recipe "$R" input plan --bucket BUCKET --prefix art/stump-01
modelpnt --recipe "$R" input add  --bucket BUCKET --prefix art/stump-01 --yes
```

`input plan` lists each file, the repository it comes from, whether the bucket already holds it verified, its size when Hugging Face says, and whether a key is configured. It downloads nothing. If access to a gated repository has not been granted, the plan says so for that file, with the page to request it on.

How a file is staged:

- It is downloaded to the per-user data folder, in `staging/`, and hashed there. A file that does not match its pin is deleted and never uploaded.
- It is uploaded in 8 MiB pieces through a resumable session, so no file is held in memory whatever its size. Its SHA-256 is recorded as metadata on the object.
- The object is read back. If Cloud Storage does not hold the size and hash that were sent, the object is deleted.
- The local copy is removed. The ledger records the repository, revision, file and size. It records no key.
- A later run finds the recorded hash, sees that it matches the pin, and skips the file. An object without that record, such as one you uploaded by hand, is staged again.

If no Hugging Face key is configured and a file still has to be staged, `colab run` and `input add` refuse before anything is spent and name the two commands above. If every declared file is already verified in the bucket, no key is needed.

Over MCP a call stays short. `add_input` and `run_colab` work for about 40 seconds and then answer: `add_input` with `done: false`, `run_colab` with `staged: false` and no runtime allocated. Call again with the same arguments. The download continues from the bytes on disk and the upload from the bytes Cloud Storage already holds. At the command line the same commands simply run to the end.

Give modelpnt a short-lived token for the bucket in `COLAB_STORAGE_TOKEN` (the environment or `--env-file`). Mint it for a service account that can read and write objects in that one bucket and nothing else. modelpnt cannot check what a token is allowed to do, and the runtime installs third-party code. The token is sent in the body of one call, handed to the launcher on a pipe and kept in memory. It is not written to the ledger, a result, an error, a file in the run or the workload's environment.

Tokens last about an hour. The launcher uploads after each finished stage while its token works. For anything longer, `colab show --upload` sends a fresh token and copies what is not yet in the bucket.

## Run

```sh
R=recipes/trellis2-512/recipe.ini
modelpnt --recipe "$R" colab run --project PROJECT --detach --max-run-s 7200 \
  --bucket BUCKET --prefix art/stump-01
```

That prints the plan: the runtime, the recipe with its licence and unverified fields, the output folder, the stop time and, under `inputs`, which declared files would be staged first. Add `--yes` to spend. The call stages what the bucket does not hold verified, then allocates a runtime, checks the GPU, copies the launcher and scripts, starts them detached and returns a `colab_id`.

```sh
modelpnt colab show --project PROJECT --colab-id c-0123456789ab
modelpnt colab show --project PROJECT --colab-id c-0123456789ab --upload
modelpnt colab show --project PROJECT --colab-id c-0123456789ab --output result.json
modelpnt colab list
modelpnt colab stop --project PROJECT --runtime runtimes/modelpnt-ID --yes
```

`show` is one short call: state, stage, seconds elapsed and left, the GPU's name and memory from `nvidia-smi`, the end of the log and the output files. `--output` returns one file of at most 256 KiB as base64. Fetch the GLB from the bucket.

States: `running`, `finished`, `failed`, `deadline` (stopped at the hard stop time) and `interrupted` (Colab took the runtime back, or the launcher died). **Stop the runtime yourself** once the outputs are in the bucket. A finished run's runtime keeps billing until `colab stop` or until Colab reclaims it.

## The stop time

`max_run_s` is required, at most 21600, and counts from the confirmed call. The ledger records the stop time before the runtime is created. The launcher ends the workload at that time, or after `max_run_s` on its own clock, whichever is earlier.

The launcher cannot release the runtime, and modelpnt is not running in between calls. After the stop time the runtime sits idle until `colab stop`. `colab list`, `colab show` and `colab status` mark it overdue. Nothing keeps a runtime alive: no pings, no hidden activity. How long Colab leaves an idle runtime made through this API is not something this project has measured.

## On RunPod

The same recipes, launcher, bucket layout and `result.json` run on a RunPod Pod with `batch` in place of `colab`. Nothing in a recipe's folder changes. What differs is who ends the machine: a batch Pod ends itself.

```sh
R=recipes/hunyuan3d-21/recipe.ini
modelpnt --recipe "$R" batch plan --bucket BUCKET --prefix art/stump-01 --max-run-s 3600
modelpnt --recipe "$R" batch run  --bucket BUCKET --prefix art/stump-01 --max-run-s 3600 --yes
modelpnt batch show --batch-id b-0123456789ab
modelpnt batch show --batch-id b-0123456789ab --upload
modelpnt batch list
modelpnt batch stop --batch-id b-0123456789ab --yes
```

**The GPU.** `batch plan` reads RunPod's GPU types with their prices and stock as they are now and picks the cheapest one with at least the recipe's `min_vram_gb` that has stock. Community Cloud is preferred; Secure Cloud is used when Community has nothing that fits, or alone with `--secure`. The plan shows the type, its price per hour, the runner-up and the most the run can cost, which is that price for all of `max_run_s`. `--gpu` names a type instead, by id or name; the memory check still applies. A recipe may narrow the choice and size the disk:

```ini
[batch]
runpod_gpus = NVIDIA RTX A5000, NVIDIA GeForce RTX 4090
runpod_disk_gb = 120
```

Without `runpod_disk_gb` the container disk is 80 GB. No network volume is created: the disk goes with the Pod, so the bucket is the only place a result survives, and `--bucket` and `--prefix` are required.

**What is refused.** A run that can cost more than the account's balance is refused before anything is created, as is one for which the balance cannot be read. modelpnt never adds credit and never touches billing settings. Over MCP the run's whole cost is reserved against the ledger's compute budget first and refused if it does not fit.

**The image.** `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, pinned by the digest Docker Hub listed for that tag on 2026-12-18. No image is built. UNVERIFIED: no batch run has started on it yet, so that RunPod accepts a tag with a digest, that SSH comes up under the Pod's own command and that each recipe installs on it are all unseen. The plan says so too.

**The token.** Give modelpnt the short-lived bucket token in `MODELPNT_STORAGE_TOKEN` (`COLAB_STORAGE_TOKEN` still works for both targets). A Pod's environment and command are readable in RunPod's console and API, so the token is in neither. Once the Pod answers, modelpnt opens one SSH command to it, with the Pod's host key pinned, and writes the token to that command's standard input; the launcher reads it from a pipe and keeps it in memory. It is not in the ledger, a result or an error. No Hugging Face key and no RunPod key reach the Pod. `batch show --upload` sends a fresh token the same way.

**The lifetime.** `max_run_s` is 600 to 43200 and counts from the confirmed call; boot and install come out of it. It is a hard limit, held three ways:

1. The Pod's own command waits for the launcher's release file or the delete-by time and then exits. The Pod is created with RunPod's `restarts` policy `NEVER` and `terminateOnExit`, so RunPod terminates it when that command exits. No credential is involved.
2. The Pod is created with `stopAt` at the same time, RunPod's own clock.
3. Every later `batch` command, `list` included, terminates the Pod of any run that is past its time.

The launcher stops the workload a tenth of `max_run_s` early (between two and ten minutes) so the last upload fits. When the run ends, passed or failed, and its outputs are in the bucket, the launcher writes the release file and the Pod is terminated at once; `batch show` terminates it too if it sees the run ended. If the last upload failed, the Pod stays until its delete-by time so `batch show --upload` can finish, and then goes whether or not it did.

`batch show` of a run whose Pod is already gone reads `status.json` from the bucket's output folder to say how it ended. The Pod's name carries all of it for `instance list`: `modelpnt-batch-RECIPE-b-RUNID-until-YYYYMMDDtHHMMSSz`.

`batch run` at the command line waits for the Pod to answer, up to twenty minutes, and removes it if it never does. Over MCP the call answers `booting` after about 40 seconds and the next `show_batch` starts the run.

## What a rerun can skip

The script writes a marker when a stage finishes. A later run with the same bucket and prefix restores the output folder first, then skips a stage only if all of this holds:

- the marker's key matches: the same input image, pins and params;
- every output the marker lists is present with the recorded SHA-256;
- for a stage whose products stay on the runtime's disk, it is the same boot of the same machine and the paths still exist.

| Stage | Survives a new runtime | Why |
| --- | --- | --- |
| install, weights | No | The checkout, built extensions and checkpoints are on the lost disk. |
| generate | Yes, once uploaded | The GLB and its marker are in the bucket. |
| validate | Yes, once uploaded | So is `validation.json`. |
| preview | Never skipped | It is cheap, and a skipped preview proves nothing. |

A runtime reclaimed during install or generate loses that stage. If the upload never happened, by token expiry with no `show --upload` or by reclaim before a stage finished, nothing survives. When generate is restored instead of rerun, `result.json` says so and carries the original run's peak memory and timings.

## Outputs

`result.json` records the recipe, licence, licence URL, output use, restriction, gated repositories, what the recipe produces, every revision used, the params, per-stage seconds and whether each was skipped, the GPU name, peak GPU memory from `torch.cuda.max_memory_allocated`, Python and torch versions, each output's size and SHA-256, the geometry check and the preview report.

The geometry check reads the GLB back: header, vertex and face counts, bounds, watertightness and degenerate faces. Without trimesh it reports the header and says the rest was skipped. The preview tries pyrender over EGL, then an untextured matplotlib silhouette. If neither runs it writes no image and lists the reasons.

## Quarantine

Neither shipped recipe is quarantined now. Accepting a restriction does not remove it: the outputs of both remain non-commercial or territory-bound as their `restriction` says, and that sentence is all that travels with them.

Outputs of a `private-study` recipe go under a `PRIVATE-study` folder, in the run and in the bucket, and each file's own name starts with `PRIVATE-study-`. modelpnt chooses the folder from the recipe; no argument changes it. The launcher refuses a private-study job aimed anywhere else, and the script refuses to write outside it.

A name is a warning, not provenance. Renaming or converting a file removes it. Keep these files and anything derived from them out of repositories, depots and shipping assets. A later artifact store should refuse to promote any object whose path contains `PRIVATE-study` or whose `result.json` says `"private": true`. It should also copy `licence`, `licence_url`, `output_use` and `restriction` from `result.json` into each artifact's provenance, for every use. Neither exists yet: `result.json` is the hook.

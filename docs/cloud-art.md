# Image-to-3D batch recipes on Colab

> **For agents:** to chain these recipes with only the MCP tools (`plan_pipeline`, `send_input`, `run_pipeline`, `show_pipeline`), follow [the agent guide](agents.md). Which recipe has finished a live run, and where, is in [`recipes/verified.ini`](../recipes/verified.ini); where this page and that record differ, the record is right.

Two batch recipes turn one image into one GLB on a personal Colab GPU: [TRELLIS.2 at 512](../recipes/trellis2-512/README.md) (textured) and [Hunyuan3D 2.1](../recipes/hunyuan3d-21/README.md) (shape only). TRELLIS.2 at 512 has finished a run on a Colab A100 (2026-12-18, [`verified.ini`](../recipes/verified.ini)); Hunyuan3D 2.1 has not finished one. TRELLIS.2's install stage builds its own pinned Python, torch and CUDA toolkit ([what it builds](../recipes/trellis2-512/README.md)). The launcher, the stage bookkeeping and the recipe parsing are tested offline. The install, the inference, the peak memory and the preview render are not, and every such value is marked `UNVERIFIED` in the recipe and repeated in `result.json`. Both recipes are `owner-accepted`: each licence has a restriction the owner has knowingly taken on, stated in the recipe and repeated in every `result.json`.

Sixteen more recipes were written from model cards alone and are listed, with their licences, gates and what each produces, in [the recipe table](../recipes/README.md). Those that have finished a live run are in [the record](../recipes/verified.ini); a recipe whose upstream code commit is still unpinned refuses to start, before installing or writing anything, while a pin it needs still begins with `UNVERIFIED`. Five of them describe a model whose upstream has no one-shot command, and refuse as not implemented. Gated weights are never fetched by the runtime. Where a recipe pins the exact files (`trellis2-512` and `pixal3d` do), modelpnt downloads them on your own machine with your Hugging Face key and puts them in the bucket; for the rest you stage your own approved copy as an input. Either way the run goes offline before inference, so nothing unpinned can arrive.

Four further recipes take a mesh instead of an image and rebuild it with far fewer faces: [chaining a retopology recipe](#chaining-a-retopology-recipe-after-an-image-to-3d-one). `meshanything` and `meshanything-v2` have each finished a run on a Colab A100 and on a RunPod RTX 3070; `bpt` has not finished one and `edgerunner` refuses.

The candidate is a starting point. It has no rig, animation or sockets. Finalize it in Blender for scale, origin, topology and triangle budget, then validate it in the game.

## What a batch recipe is

A recipe with `kind = batch` runs a script to completion instead of serving an endpoint. It has no `port`, `context`, `[tokenizer]`, `[runtime.NAME]` or `[compute]`. Its `[batch]` section states the entry script, the inputs it reads, the outputs it writes, `min_vram_gb`, the accelerators to try in order, `licence`, `licence_url`, `output_use`, `gated` (the Hugging Face repositories the person must have been granted) and optionally `produces` (`object-mesh` unless given; also `refiner`, `retopology`, `splat`, `scene`, `hair`, `hands`, `rig`, `motion`).

Two more `[batch]` lines say how a recipe joins a chain, so one step can be wired to the next without reading its script:

- `takes` lists the files a caller supplies for each run, each as `role file`, separated by commas: `takes = image source.png, mesh coarse.glb`. The roles are `image`, `mesh`, `rig` (a mesh with a skeleton and skin weights), `prompt`, `video` and `frames` (an archive of ordered stills). Each file is one of `inputs`. Staged weights are inputs too but have no role and are not listed.
- `product` names the one output a later step would consume, as `kind file`: `product = mesh candidate.glb`. The kinds are `mesh`, `rig`, `motion`, `splat`, `scene`, `hair` and `hands`. The file is one of `outputs`, and the kind must agree with `produces`: `object-mesh`, `refiner` and `retopology` all hand on a `mesh`, and every other kind is named as `produces` names it.

A `mesh` product fills a later step's `mesh` input, under the name that step's `takes` gives: `trellis2-512` (`image source.png` to `mesh candidate.glb`), then `meshanything` (`mesh mesh.glb` to `mesh retopo.glb`), then `unirig` (`mesh mesh.glb` to `rig rigged.glb`). The file in the bucket is `PREFIX/out/` and the product's name, or `PREFIX/PRIVATE-study/` for a private-study recipe. Both lines are optional to the parser and every shipped batch recipe states them; `plan` prints them under `recipe` as `takes` and `product`. A single run does not copy a product to the next run's inputs; a pipeline does (`plan_pipeline`, `run_pipeline`: [the agent guide](agents.md)), from exactly these two lines.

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

An optional `[batch] shared_from = FILE` names one of the recipe's own JSON inputs. That file's `shared` object may then name further inputs that are staged under other prefixes of the same bucket, each with the SHA-256 its bytes must have: `"shared": {"data.tar.gz": {"prefix": "playtest/data-3f2a", "sha256": "..."}}`. The launcher reads each from `PREFIX/inputs/NAME`, in place, and ends the run before the entry script starts when one is missing or has other bytes. A name the recipe already lists under `inputs` cannot be replaced this way, and nothing outside an `inputs/` folder of the run's bucket can be named. `headless-app` uses it for a data archive that many builds share; a recipe without the line reads its own prefix only.

Two optional `[batch]` lines give a recipe a many-items form, in which one run works through an archive of inputs: `many_takes = image items.tar` and `many_product = mesh meshes.tar`. Both or neither. The first names the archive staged in place of the one `takes` input of that kind; the second names the archive of products, of the kind `product` is. Each is a plain `.tar` name that is not among `inputs` or `outputs`, and a `private-study` recipe may not have the form. See [many items in one run](#many-items-in-one-run).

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

States: `running`, `finished`, `failed`, `deadline` (stopped at the hard stop time) and `interrupted` (Colab took the runtime back, or the launcher died). A run that came through a session can also be `queued`. Check that the runtime is gone once the outputs are in the bucket: `colab show` says `runtime_present`. The launcher asks Colab to take the runtime back, but that is unverified, and until it or a later command releases the runtime it bills.

## Where a Colab runtime is

Colab gives no choice of location. The launcher asks the machine's own metadata server for its zone (`computeMetadata/v1/instance/zone`, three seconds at most per address, nothing outside the machine). On the first live Colab runs the server's name gave nothing and every run recorded `unknown`. The launcher now also tries the host named by `GCE_METADATA_HOST`, when the image sets one, and the server's fixed address `169.254.169.254`; whether either answers on Colab is unproven. No outside geolocation service is asked. When all fail the record stays `unknown`, lists what was tried and adds what the firmware calls the machine, which says who runs it and never where. The launcher records `runtime_location` in `status.json`, in `colab show` and in `runtime_location.json` beside the outputs; the workload gets it as `MODELPNT_RUNTIME_LOCATION`.

For a recipe with `eligible_territory`, a readable zone in any `europe-*` region or in `asia-northeast3` (Seoul) ends the run as `failed` before the entry script starts. Every European region is treated as excluded, including the few outside the Union. When the zone cannot be read, the location is recorded as `unknown` with a note that the run continues only because the owner confirmed their own location: nothing then shows where the runtime was. That it is readable on a Colab runtime is UNVERIFIED until a live run.

## The stop time

`max_run_s` is required, at most 21600, and counts from the confirmed call. The ledger records the stop time before the runtime is created. The launcher ends the workload at that time, or after `max_run_s` on its own clock, whichever is earlier.

At the stop time, or 600 seconds after the work ended with its outputs stored, the launcher asks Colab to take the runtime back, with the request Colab's own `google.colab.runtime.unassign()` makes. One live session's runtime was gone at its idle deadline with no delete recorded, so the request appears to work; that is one observation. If the runtime is still there afterwards, `colab show` gives the answer it got as `self_release`. modelpnt is not running in between calls, so the second line is the next call: `colab status`, `colab show`, `colab run` and the session commands release every modelpnt runtime past its stop time before they do anything else. `colab list` reads the ledger only and marks such a run overdue. Nothing keeps a runtime alive: no pings, no hidden activity. How long Colab leaves an idle runtime made through this API is not something this project has measured.

## Local files on RunPod

For small inputs, the CLI can transfer files over SSH without a bucket or storage token.
Put only the recipe's declared inputs in a local directory. Plan before running.

```sh
modelpnt batch plan --recipe recipes/grog3d/recipe.ini --local-dir ./pair --max-run-s 3600
```

Use the same arguments for `batch run` after approval. Add `--gpu` with the approved GPU ID and
`--expect-hourly` with the exact quoted USD hourly rate to refuse a changed price.
Keep calling `batch show --batch-id ID`. On completion it downloads the declared outputs
and status over SSH, verifies SHA-256, publishes them under `./pair/ID/` and removes the Pod.
A failed workload returns status only. Retry a failed transfer with the same show command.
**Until collection the Pod bills. At the hard stop any uncollected files are lost.**
Local mode supports flat regular input files totalling up to 32 MiB and flat outputs up to
4 GiB each. Recipes with staged or shared inputs or private-study quarantine require bucket mode.
The bucket mode below sends a storage token to the Pod and is unsuitable when credentials must stay local.

## Sessions with local credentials

Use `modelpnt podsession plan --ssh-files --recipe recipes/trellis2-512/recipe.ini --prefix art/session-01 --max-life-s 3600 --idle-s 600`.
Use the same flag on an approved start. The CLI verifies staged weights on this
machine before renting and caches them under `ssh-weights` in the data folder.
Allow time for the local connection to upload them over SSH. Only the named
files go to the Pod. The CLI retains all bucket access. Jobs inherit this mode.

Call `modelpnt podjob wait --job-id ID` until each job ends. A wait or show that
sees completion saves the declared files in the local data folder under `ssh-results`.
Use `podjob pull` as usual afterward. Idle and lifetime limits still apply during
collection. If the Pod ends first, uncollected jobs and supervisor logs are lost.
This path has not run live. A previous inline batch upload timed out at 300 seconds.
Binary inputs now stream separately with a length and SHA-256 check.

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

**The card's generation.** A PyTorch wheel has kernels for a fixed list of GPU architectures, and fails at the first kernel on a card newer than that list: torch 2.6.0 from the cu124 index stops at CUDA compute capability 9.0, and an RTX 50 or RTX PRO Blackwell card is 12.0. A recipe that pins such a build says where it stops:

```ini
[batch]
max_cuda_capability = 9.0
```

A run of it is then placed only on a card modelpnt knows to be of that generation or an older one. A build runs on every card of a major generation it has kernels for, so `8.6` admits an 8.9 card and not a 9.0 one. A newer card is never chosen, `--gpu` naming one is refused, and so is a card whose generation modelpnt does not know: the names RunPod uses are read in one place, `src/cuda_capability.rs`, and a new generation has to be entered there first. The plan shows `max_cuda_capability` and, under `gpus_ruled_out_by_build`, the cards with the memory and the stock that were passed over, each with its capability or `not known`. Take the figure from the build itself (`python -c "import torch; print(torch.cuda.get_arch_list())"` in the recipe's environment: `sm_90` is 9.0). A recipe that states nothing may land on any card. CUDA 12.8 is the first toolkit that builds for Blackwell, so a wheel from the `cu126` index or an older one stops at 9.0 at most, and a test refuses a recipe whose `torch_index` is such an index and which does not say so. A recipe that uses the Colab image's own torch, or whose torch is not pinned, states nothing. The recipes that state it today: `ace-music-v1-flash`, `obs-splat` (cu126), `trellis2-512`, `pixal3d`, `unirig`, `hunyuan3d-2`, `hunyuan3d-21`, `hunyuanvideo-15-i2v`, `hy-motion-1`, `minimax-h3-i2v`, `wan22-i2v-a14b`, `wan22-ti2v-5b`, `anytop`, `bpt`, `gvhmr`, `meshanything`, `meshanything-v2`, `puppeteer`, `puppeteer-anim` (9.0), `momask`, `wham` (8.6) and `mdm` (8.0).

Without `runpod_disk_gb` the container disk is 80 GB. No network volume is created: the disk goes with the Pod, so the bucket is the only place a result survives, and `--bucket` and `--prefix` are required.

**Where it runs.** RunPod's API places a Pod two ways: a create may name data centers (`dataCenterIds`), and the catalog lists which Secure Cloud data centers have a GPU and can be narrowed by country (`countryCodes`). Community Cloud has neither: the catalog names no data center for a Community host, a create has no country field, and the Pod that comes back often names no data center. So the country of a Community Pod cannot be chosen and is usually not even reported.

`--countries US,CA` (ISO codes) therefore moves the run to Secure Cloud and names every data center in those countries that has the GPU in stock. A data center counts only when its id names an admitted country (`US-TX-3`, `CA-MTL-1`, `EU-RO-1`, `EUR-IS-1`: a data center has no country field) and RunPod's own by-country listing has it too. After the create, the Pod's reported data center must be one of those named, or the Pod is terminated at once, because the reference calls the list "preferred" in one place.

A recipe with `eligible_territory` in its params is under a licence that grants nothing in the European Union, the United Kingdom or South Korea. A run of it is placed this way without being asked, with those 29 countries ruled out (the list is `EXCLUDED` in `src/territory.rs`, kept nowhere else), and naming one of them in `--countries` is refused. If no admitted data center has a fitting GPU, the run is refused before a Pod exists. The plan shows `placement`: the data centers and countries, why, the GPU the run would have used with no restriction, and the difference per hour and over `max_run_s`. On 2026-12-18 that difference was +$0.08/h for a 10 or 12 GB recipe (an A4000 in Iceland at $0.25 against $0.17 on Community), +$0.10/h for those with `--countries US`, and -$0.07/h for a 24 GB one, where a Secure A5000 in Illinois was cheaper than the Community 4090.

Every run, constrained or not, records `location` in its ledger events and in `batch show` and `batch list`: the data center RunPod reported, the country its id names or `unknown`, and whether that country is excluded. The launcher is told the same and writes it to `status.json` and to `runtime_location.json` beside the outputs; for a territorial recipe it refuses to start the entry script on a machine known to be in an excluded country.

**What is refused.** A run that can cost more than the account's balance is refused before anything is created, as is one for which the balance cannot be read. modelpnt never adds credit and never touches billing settings. Over MCP the run's whole cost is reserved against the ledger's compute budget first and refused if it does not fit.

**The image.** `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, pinned by the digest Docker Hub listed for that tag on 2026-12-18. No image is built. A first live run on 2026-12-18 showed that RunPod accepts the tag with its digest and that the image's own start script brings SSH up under the Pod's command. Whether each recipe installs on it is still UNVERIFIED recipe by recipe.

**A recipe's own image.** A batch recipe may name an image that already holds its built environment, so a fresh Pod skips the install stage:

```ini
[batch]
runpod_image = ghcr.io/OWNER/REPO-RECIPE@sha256:DIGEST
```

It is pinned by digest: a name with only a tag is refused when the recipe is read, because a tag can be moved to another image. The recipe's `image/Dockerfile` builds it on the base image above by running the recipe's own install stage (`recipes/batch_common/prebuilt.py`), and the `Recipe images` workflow builds and pushes it by hand only; the recipe's README says how. The image leaves a marker in the work folder, `/opt/modelpnt/prebuilt/RECIPE`, naming the recipe, every pin it was built from and the scripts that built it. A run on it compares the marker with the recipe's pins as they are now. Only when every pin agrees, the built folders are there and the environment's own version check passes is the install stage recorded as finished without running; on anything else it builds as on the base image. `batch plan` shows the image and `prebuilt_image: true`, `batch show` and `batch list` name the image a run's Pod was created from, and `result.json` says under `image` which image ran, `install_skipped` and, when it was not, `fallback` with the reason. A script that differs from the one the image was built with is named under `scripts_differ` and does not stop the image being used: the pins decide. No weights are ever in such an image; the weights stage fetches and checks them as always. A recipe without the line runs exactly as before. Only TRELLIS.2 at 512 has an `image/Dockerfile` so far, and it names no image yet: none has been built.

**The SSH key.** The Pod admits one key: the public half of the key modelpnt connects with (`SSH_KEY_PATH`, or `ssh-key` in the runpod entry of `modelpnt config`; `~/.ssh/id_ed25519` when neither is set), sent as `PUBLIC_KEY` in the Pod's environment. It is public, and it is the only thing in that environment. `batch plan` shows `ssh_key: ok` or what is wrong, and `batch run` refuses before creating a Pod if the private key or its `.pub` is missing or is not a key.

**Booting.** On a host that already holds the image a Pod answered 36 seconds after the request. A host that does not must pull several GB first, which can take many minutes on Community Cloud. That time comes out of `max_run_s`, and a Pod that has not answered over SSH twenty minutes after the request is terminated. A `booting` run has not started: the storage token can only be handed to the Pod by a call from your machine, so the next `batch show` (`show_batch`) is what starts it. The answer says so under `next` and gives `start_by`. A Pod whose run nobody has started by then, twenty minutes after the request, ends itself by its own command, so a forgotten `booting` run costs at most that long and never idles to `max_run_s`; the next `batch show` records it as `failed`, with the reason. While a run is `booting`, `batch show` says how far it has come under `boot`: no SSH address yet (image pulling or container starting), or the container is up and SSH failed, with the failure named by kind (key file unusable, key refused, nothing listening, timed out, host key mismatch). What ssh printed is never relayed.

**The token.** Give modelpnt the short-lived bucket token in `MODELPNT_STORAGE_TOKEN` (`COLAB_STORAGE_TOKEN` still works for both targets). A Pod's environment and command are readable in RunPod's console and API, so the token is in neither. Once the Pod answers, modelpnt opens one SSH command to it, with the Pod's host key pinned, and writes the token to that command's standard input; the launcher reads it from a pipe and keeps it in memory. It is not in the ledger, a result or an error. No Hugging Face key and no RunPod key reach the Pod. `batch show --upload` sends a fresh token the same way.

**The lifetime.** `max_run_s` is 600 to 43200 and counts from the confirmed call; boot and install come out of it. It is a hard limit, held three ways:

1. The Pod's own command waits for the launcher's release file or the delete-by time and then exits. The Pod is created with RunPod's `restarts` policy `NEVER` and `terminateOnExit`, so RunPod terminates it when that command exits. No credential is involved.
2. The Pod is created with `stopAt` at the same time, RunPod's own clock.
3. Every later `batch` command, `list` included, terminates the Pod of any run that is past its time.

The launcher stops the workload a tenth of `max_run_s` early (between two and ten minutes) so the last upload fits. When the run ends, passed or failed, and its outputs are in the bucket, the launcher writes the release file and the Pod is terminated at once; `batch show` terminates it too if it sees the run ended. None of that needs a call from you; until a `batch show` reads the end, though, the ledger, `batch list` and `status` still say `running`. If the last upload failed, usually because the run outlived its token, the Pod stays until its delete-by time so a fresh token can finish it, and then goes whether or not it did. The first `batch show` that sees such a run sends a fresh token itself; `--upload` asks for that at any time. A read that arrives while the Pod is shutting down may be refused by RunPod as a conflict (HTTP 409): `batch show` and `batch stop` then answer `pod: ending` and what to do, which is to read again in a few seconds, and report no error.

`batch show` of a run whose Pod is already gone reads `status.json` from the bucket's output folder to say how it ended. The Pod's name carries all of it for `instance list`: `modelpnt-batch-RECIPE-b-RUNID-until-YYYYMMDDtHHMMSSz`.

`batch run` at the command line waits for the Pod to answer, up to twenty minutes, and removes it if it never does. Over MCP the call answers `booting` after about 40 seconds and the next `show_batch` that finds the Pod answering starts the run: call it about once a minute until the state is `running`.

**Fetching from the bucket.** The launcher fetches every input of 128 MiB or more as 64 MiB byte ranges, sixteen at a time, each written in place and retried on its own up to four times; a file is renamed into place only when all its ranges have arrived, and a failure leaves no part behind. `status.json` carries `restore` (bytes, files, seconds, MB/s) while it runs. One file at a time, LTX-2.5's 71 GB took about 44 minutes on an L40S Community Pod (about 27 MB/s); in ranges, 3.8 minutes on another L40S Community Pod (about 308 MB/s) and 12.8 minutes on an RTX 6000 Ada one (about 93 MB/s). The host's network sets the pace, and it varies more than threefold. A Pod outside Google's network pays the bucket's internet egress on every fetch.

## RunPod sessions

A batch run pays for its Pod, its install and its fetch every time. A session pays for them once and then runs queued jobs of one recipe on the loaded model:

```sh
R=recipes/ltx25-i2v/recipe.ini
modelpnt podsession plan  --recipe "$R" --prefix art/clips --weights-prefix art/clips/staged --max-life-s 5400
modelpnt podsession start --recipe "$R" --prefix art/clips --weights-prefix art/clips/staged --max-life-s 5400 --yes
modelpnt podjob run  --session-id ps-0123456789ab --inputs source.png=frame.png --inputs prompt.txt=p.txt --yes
modelpnt podjob wait --job-id pj-0123456789ab
modelpnt podjob pull --job-id pj-0123456789ab --dir out   # writes out/pj-0123456789ab/
modelpnt podsession show --session-id ps-0123456789ab
modelpnt podsession stop --session-id ps-0123456789ab --yes
```

**What runs.** The same image, Pod command and `stopAt` as a batch run. The supervisor (`pod_session.py`) fetches the recipe's staged files from `--weights-prefix`, runs the recipe's own preparation once (`run.py --prepare`: the GPU check, the install, the weights check, and whatever the recipe loads ahead, such as LTX-2.5's pipeline kept built by `ltx_generate.py --serve`), then runs queued jobs one at a time. A job brings only the recipe's other inputs (`job_inputs` in the plan) and its own `--params`; its outputs go to `PREFIX/sessions/SESSION/jobs/JOB/out/`.

**The lifetime.** `max_life_s` (600 to 43200) from the confirmed call, held the three batch ways. Inside it the Pod ends itself `idle_s` (default 600) after its last job, `first_job_grace_s` after preparing if no job comes, and at once if the preparation fails; before ending it puts its record (`status.json`, `prepare.log`, `supervisor.log`) under the session's folder. `podsession show` closes the ledger entry for a session whose Pod has gone and says why, with the end of the preparation's log when it failed.

**Tokens.** The storage token goes to the supervisor on SSH standard input, as for a batch run, and is held in memory. Every `podjob run` and every `podsession show` brings a fresh one; a token is never in the Pod's environment, its command or any RunPod API call. A queue that outlives an hour without a call stalls at its next upload until one comes.

**Cost.** The plan gives the most a session can cost (hourly price times `max_life_s`) and, once sessions of the recipe have run here, the measured time to ready and per job. Every `podjob run` needs `--yes`: it spends the session's time.

## What a rerun can skip

The script writes a marker when a stage finishes. A later run with the same bucket and prefix restores the output folder first, then skips a stage only if all of this holds:

- the marker's key matches: the same input image, pins and params;
- every output the marker lists is present with the recorded SHA-256;
- for a stage whose products stay on the runtime's disk, it is the same boot of the same machine and the paths still exist.

| Stage | Survives a new runtime | Why |
| --- | --- | --- |
| install | Only from the cache, where a recipe uses it | The checkout and built extensions are on the lost disk. |
| weights | No | The checkpoints are on the lost disk. |
| generate | Yes, once uploaded | The GLB and its marker are in the bucket. |
| validate | Yes, once uploaded | So is `validation.json`. |
| preview | Never skipped | It is cheap, and a skipped preview proves nothing. |

A runtime reclaimed during install or generate loses that stage. If the upload never happened, by token expiry with no `show --upload` or by reclaim before a stage finished, nothing survives. When generate is restored instead of rerun, `result.json` says so and carries the original run's peak memory and timings.

## Reusing an environment

A session can run several jobs on its card at once; see [Colab sessions](gpu-queue.md#colab-sessions). A recipe takes part with its `min_vram_gb`, or not at all with `exclusive = true` under `[batch]`.

**In one session.** A recipe's work folder is `/content/modelpnt/work/RECIPE` on every runtime, whatever the run. The install stage leaves a marker beside what it built, so a later run on the same runtime, under any prefix, skips the install when its key matches: the same pins and params. The stage's marker in the output folder then says `reused`. Start a session (`modelpnt session start --project PROJECT --max-life-s 7200 --highmem --yes`) and give each run `--session-id`; see [Colab sessions](gpu-queue.md#colab-sessions). All recipes built on the shared batch module and Hunyuan3D-2.1 reuse an install this way. Weights are not reused: each run checks and places its own.

**Across runtimes.** With `--cache-prefix NAME` the launcher keeps the built environment in the bucket at `NAME/RECIPE/KEY-FINGERPRINT/`, as `env.tar` with `env.json` beside it holding the archive's SHA-256, size and the facts it was built under. Only TRELLIS.2 asks for it so far. The fingerprint covers the Python version, machine, libc, torch, CUDA compiler, gcc and the work folder's path, so an image Colab has changed is a miss, not a broken import. After a successful install the folders are streamed to the bucket in 16 MiB pieces, each retried from the byte the bucket kept. On a later runtime the archive is downloaded, checked against its SHA-256 and unpacked; a miss, a mismatch or a damaged archive falls back to the normal install, and a damaged one is replaced afterwards. `result.json` and `colab show` say which happened under `env_cache`.

Limits, stated plainly:

- A uv environment is not relocatable: scripts and `pyvenv.cfg` hold absolute paths. The cache does not rewrite them. It works because the path is the same on every runtime, and the path is part of the fingerprint.
- Every file is scanned for the storage token while it is archived, and a hit abandons the save. No Hugging Face key reaches a runtime at all. The archive is otherwise as trusted as the bucket: whoever can write there can change what the next run imports.
- The download is not resumable, and an upload cut off by an expired token is abandoned. Either costs a normal install, never a wrong environment.
- Nothing prunes old archives. Delete a cache folder to drop it.
- That a restored TRELLIS.2 environment imports and runs on a fresh A100 runtime is unproven until a live run does it.

## Chaining a retopology recipe after an image-to-3D one

An image-to-3D recipe's GLB is dense: TRELLIS.2 decimates to `decimation_target` faces, 50,000 as shipped. A recipe that `produces = retopology` takes such a mesh as `mesh.glb` and writes `retopo.glb`, a low-poly mesh in the style an artist would draw. It comes after the first recipe and does not replace it. `meshanything` and `meshanything-v2` have each finished a run on a Colab A100 and on a RunPod RTX 3070: 447 faces from the first, in 81 to 94 seconds of generation at a peak of 4.6 GB, and 1687 and 1725 faces from the second, over upstream's 1600, which is why that figure is reported and not enforced. `bpt`'s first run stopped in upstream's mesh loader; its trimesh is now pinned and no run has finished since.

| Recipe | Most faces | Upstream's memory figure | Use |
| --- | --- | --- | --- |
| [meshanything](../recipes/meshanything/README.md) | 800 | about 7 GB | non-commercial (S-Lab License 1.0) |
| [meshanything-v2](../recipes/meshanything-v2/README.md) | 1600 by upstream's figure; live runs gave up to 1725 | about 8 GB | non-commercial (S-Lab License 1.0 on the code; the weights' card says MIT) |
| [bpt](../recipes/bpt/README.md) | about 8000, not a hard limit | about 12 GB | Tencent Hunyuan 3D 2.0 Community License on the code: not in the EU, UK or South Korea; the weights' card says MIT |
| [edgerunner](../recipes/edgerunner/README.md) | 4000 | about 16 GB | refuses: NVIDIA has published no checkpoint |

The two runs are separate: each has its own prefix, its own runtime and its own `result.json`. Nothing links them but the file you copy.

1. Run the first recipe to the end and stop its runtime. Its GLB is at `gs://BUCKET/art/stump-01/out/candidate.glb`.
2. Copy that object to the second run's inputs under the name the recipe declares. modelpnt does not do this for you: `mesh.glb` is your own input, like `source.png`.
3. Look at what modelpnt would stage, then run. The weights are public files pinned under `[fetch]`, so `colab run --yes` downloads them on your machine, checks them and puts them in the bucket before it allocates anything.

```sh
gcloud storage cp gs://BUCKET/art/stump-01/out/candidate.glb gs://BUCKET/art/stump-01-retopo/inputs/mesh.glb
R=recipes/meshanything-v2/recipe.ini
modelpnt --recipe "$R" input plan --bucket BUCKET --prefix art/stump-01-retopo
modelpnt --recipe "$R" colab run --project PROJECT --detach --max-run-s 3600 \
  --bucket BUCKET --prefix art/stump-01-retopo
```

Add `--yes` to spend, then `colab show` and `colab stop` as for any run. `bpt` also needs `eligible_territory = confirmed` written in its recipe first.

What comes out, under `gs://BUCKET/art/stump-01-retopo/out/`:

- `retopo.glb`: geometry only. It has no texture, UVs or materials; the first run's `candidate.glb` keeps those. Upstream returns a unit-sized mesh at the origin, and the recipe scales and moves it back over the input's bounding box unless `fit_to_input = false`.
- `retopology.json`: the input's and output's vertex and face counts and bounds, the scale and move applied, and upstream's arguments.
- `validation.json`: the geometry check, with `face_limit`. A MeshAnything result over its limit is refused; a BPT result over 8000 is reported.
- `result.json`: as for any recipe, with the second recipe's own licence and restriction. It does not repeat the first run's: a mesh made by chaining is bound by both, and both `result.json` files are its record.

These recipes build their own Python and torch, as TRELLIS.2 does, because upstream documents torch 2.1 and the two MeshAnything models need flash-attn, which has no wheel for the Colab image's versions. Upstream warns that a soft, blobby input cannot be drawn well in a few hundred faces; whether a 512 TRELLIS.2 mesh is sharp enough is not known.

## Many items in one run

A run pays for its machine, its install and its weights before the first result. `trellis2-512` and `unirig` therefore each have a second form that takes many items in one run. Nothing in the call changes: the form follows from what is staged under the run's prefix.

| | Single form | Many-items form |
| --- | --- | --- |
| `trellis2-512` reads | `inputs/source.png` | `inputs/items.tar`, holding `NAME.png` cutouts |
| `trellis2-512` writes | `out/candidate.glb` and its files | `out/items/NAME/` for each, `out/meshes.tar`, `out/result.json` |
| `unirig` reads | `inputs/mesh.glb` | `inputs/meshes.tar`, holding `NAME.glb` meshes |
| `unirig` writes | `out/rigged.glb` and its files | `out/items/NAME/` for each, `out/rigs.tar`, `out/result.json` |

**The archive.** A tar of plain files at its top, each named `NAME.png` (or `NAME.glb`), 1 to 64 of them, each at most 256 MiB. `NAME` is the item: letters, digits, `.`, `_` and `-`, starting with a letter or digit, at most 64 characters. A folder, a link, another suffix, a name twice or a stray file such as `Thumbs.db` is refused before anything runs, so nothing is written outside the item's own folder. `tar -cf items.tar -C pictures .` makes one from a folder of pictures; the leading `./` that writes is accepted. A prefix that holds both the archive and the single input is refused by the launcher: which one the run meant cannot be known.

**Each item** gets a folder `out/items/NAME/` with what a single run writes: the product (`candidate.glb` or `rigged.glb`), `validation.json`, and its own `result.json` with `gpu` as the object a single run gives (`name`, and what the gpu stage found, such as `total_vram_bytes`), and with the item's state, seconds, timings, peak GPU memory and the same licence, restriction, gated repositories and revisions a single run records. `trellis2-512` adds the two preview frames. Each finished item is a stage of its own (`item-NAME`), so it is uploaded when it ends and survives a machine that is taken back.

**One failing does not stop the next.** A picture that is not a transparent cutout, a mesh upstream cannot rig, an out-of-memory error: the item is `failed`, its `result.json` says why in one line, and the run goes on. The traceback is in `run.log`.

**The hard stop.** Before each item the run compares the time left before its hard stop, less 90 seconds for packing, with what an item may take: a fixed 240 seconds for the first, then a quarter more than the slowest item so far. An item that might not finish is `not started`, and so is every one after it; they are never half made. Run the same prefix again and only they run.

**The run's `result.json`** has `form: "many"` and `items`, one entry for each with `name`, `state` (`finished`, `failed`, `not started`, or `not supplied` for one the step before did not finish), `seconds`, `timings`, `peak_vram_bytes`, and `reused: true` for one an earlier run of the prefix had finished. Beside them: `finished`, `failed`, `not_started`, `not_supplied`, `items_s`, the highest `peak_vram_bytes`, and `result`: `passed` when every item finished, `partial` when some did, `failed` when none did. Only `failed` ends the run as failed. A `partial` run ends `finished`, so that the items that are done go on to the next step: read `result` and the counts, not only the run's state.

**The product archive** (`meshes.tar`, `rigs.tar`) holds each finished item's product as `NAME.glb`, and `items.json`, the list of every item with its state. It is exactly what the next recipe's many-items form takes, and that run reports the items the list says are missing as `not supplied`.

**A rerun** of the same prefix skips every item whose product is proven finished for the same file, pins and params, and makes the rest. When all are proven, nothing is made again.

**What loads once.** In `trellis2-512` the pipeline is loaded once and every picture goes through it in the same process. In `unirig` the install and the weights download are paid once, but upstream's three commands are still three processes for each mesh, so the two checkpoints are read from disk again for each item. That is deliberate for now: upstream's directory mode would share one process, and one mesh it cannot handle would then end the rest.

**By hand**, the chain is two runs and one copy inside the bucket:

```sh
T=recipes/trellis2-512/recipe.ini
U=recipes/unirig/recipe.ini
tar -cf items.tar -C pictures .
modelpnt input send --bucket BUCKET --prefix art/herd-01/mesh --name items.tar --path items.tar --yes
modelpnt --recipe "$T" batch run --bucket BUCKET --prefix art/herd-01/mesh --max-run-s 7200 --yes
modelpnt batch show --batch-id b-0123456789ab
gcloud storage cp gs://BUCKET/art/herd-01/mesh/out/meshes.tar gs://BUCKET/art/herd-01/rig/inputs/meshes.tar
modelpnt --recipe "$U" batch run --bucket BUCKET --prefix art/herd-01/rig --max-run-s 7200 --yes
```

`input send` carries at most 64 MiB, which is enough for an archive of pictures and not for one of meshes: that is why the second archive is copied inside the bucket. With `colab run --detach` in place of `batch run` the same two runs go to a Colab runtime or a session.

**As a pipeline** the copy is made for you. `pipeline plan` and `pipeline run` take `--many` (`"many": true` on `plan_pipeline` and `run_pipeline`): the chain is then checked and fed in its many-items form, `you_stage` asks for `items.tar`, and the final product is `rigs.tar`. Every step's recipe must have the form; a chain with `meshanything-v2` in it is refused. See [the agent guide](agents.md#many-assets-in-one-run) for the calls.

**One live chain**, 2026-12-19 on RunPod, four drawn cutouts through `pipeline run --many`: `trellis2-512` on an RTX A5000 finished all four (install 1098 s, weights 12 s, load 81 s, then 91, 51, 51 and 26 s), and `unirig` on an RTX 2000 Ada rigged three of the four meshes (install 250 s, then 87, 81 and 91 s) and recorded the fourth as failed after 74 s in upstream's skin step. The two Pods were up for about 25 and 11 minutes. Four single chains would have paid both installs, both weights downloads, the load and two Pod starts four times over.

Not done: `batch plan` and `pipeline plan` do not open the archive, so a refused member is found by the run in its first seconds, not by the plan; there are no per-item params (one seed and one set of params for all); and a single run of `unirig` still loads its checkpoints for each item.

## Outputs

`result.json` records the recipe, licence, licence URL, output use, restriction, gated repositories, what the recipe produces, every revision used, the params, per-stage seconds and whether each was skipped, the GPU name, peak GPU memory from `torch.cuda.max_memory_allocated`, Python and torch versions, each output's size and SHA-256, the geometry check and the preview report.

The geometry check reads the GLB back: header, vertex and face counts, bounds, watertightness and degenerate faces. Without trimesh it reports the header and says the rest was skipped. With TRELLIS.2's `largest_piece_only = true` every piece of the mesh but the one with the most surface area is dropped before the GLB is written, and `validation.json` says under `pieces` how many there were and what share of the triangles went ([why the largest only](../recipes/trellis2-512/README.md#keeping-only-the-largest-piece)). The preview tries pyrender over EGL, then an untextured matplotlib silhouette. If neither runs it writes no image and lists the reasons.

## Quarantine

Neither shipped recipe is quarantined now. Accepting a restriction does not remove it: the outputs of both remain non-commercial or territory-bound as their `restriction` says, and that sentence is all that travels with them.

Outputs of a `private-study` recipe go under a `PRIVATE-study` folder, in the run and in the bucket, and each file's own name starts with `PRIVATE-study-`. modelpnt chooses the folder from the recipe; no argument changes it. The launcher refuses a private-study job aimed anywhere else, and the script refuses to write outside it.

A name is a warning, not provenance. Renaming or converting a file removes it. Keep these files and anything derived from them out of repositories, depots and shipping assets. A later artifact store should refuse to promote any object whose path contains `PRIVATE-study` or whose `result.json` says `"private": true`. It should also copy `licence`, `licence_url`, `output_use` and `restriction` from `result.json` into each artifact's provenance, for every use. Neither exists yet: `result.json` is the hook.

## Rigging and motion recipes

Nine batch recipes take the pipeline past a static mesh. `unirig`, `skintokens`, `momask`, `hy-motion-1` and `puppeteer-anim` have finished live runs ([`verified.ini`](../recipes/verified.ini)); the other four have not run. [The recipe table](../recipes/README.md#rigging-and-motion-recipes) lists licences and what each needs; each recipe's README has the detail.

| Step | Recipes | In | Out |
| --- | --- | --- | --- |
| Rig a mesh | `unirig`, `skintokens` (`puppeteer` refuses) | `mesh.glb` | `rigged.glb`: skeleton and skin weights |
| Motion from text | `hy-motion-1`, `momask` (`mdm` refuses) | `prompt.txt` | `motion.fbx`, or `motion.bvh` with joint positions |
| Motion from video | `gvhmr` (`wham` refuses) | `video.mp4` and your body-model files | `motion.pt`: SMPL-X parameters per frame |
| Animate a rig from a video | `puppeteer-anim` | `rigged.glb` and `video.mp4` of that mesh moving | `animated.glb`: the same GLB with a skeleton animation |

`produces` is `rig` for the first row and `motion` for the other three.

**The mesh.** `mesh.glb` is an input like `source.png`: upload it to `inputs/` yourself, from another recipe's output or from Blender. The rigging recipes read the result back and refuse a GLB without joints or without a mesh weighted to them. They do not judge the rig: check it in Blender, where a wrong skeleton is quicker to fix than a wrong skin.

**The prompt.** A text-to-motion recipe reads its text from `prompt.txt`, one line, staged in `inputs/` like any file. There is no prompt argument, so the text is in no command, plan, ledger row or `result.json`: the run records only that the input's hash changed. One prompt makes one motion; a second motion is a second run under another prefix.

**The video.** `video.mp4` is yours and should show one person. It is read on the runtime and not copied to the outputs, and neither are the overlay videos upstream renders from it.

**Body models.** `gvhmr` (and `mdm` and `wham`, if they are ever written) needs SMPL or SMPL-X. Max Planck licenses those to the person who registers, for non-commercial research, education and artistic projects, and forbids passing the files on. So modelpnt never downloads them, no recipe has a `[fetch]` line for them, and no output contains them. Register at `smpl.is.tue.mpg.de` and `smpl-x.is.tue.mpg.de`, download the neutral models and stage them:

```text
gs://BUCKET/PREFIX/inputs/body_models/smplx/SMPLX_NEUTRAL.npz
gs://BUCKET/PREFIX/inputs/body_models/smpl/SMPL_NEUTRAL.pkl
```

A run without one stops before the weights are downloaded and says this. The files then sit in a bucket and on a rented disk that are both yours to clear.

**Weights.** Nothing here is gated, so no Hugging Face key is involved. Weights on Hugging Face are fetched by the run at a pinned revision, without a token, and checked against the SHA-256 the recipe pins. `momask` and `gvhmr` take theirs from Google Drive, as upstream does: a Drive file has no revision, so the recipe pins the id from upstream's own script at the pinned commit, and the first run records the digest for the recipe to pin afterwards.

**Environment.** Each of these builds its own Python and torch in the run's folder (`recipes/batch_common/py_env.py`) and asks `nvidia-smi`, not the image's torch, about the GPU. `momask` pins torch 1.12.0 for CUDA 11.3, as upstream does; whether that runs on a current card is one of the things a first run will show.

**From motion to a game animation.** `hy-motion-1` writes an FBX on its own humanoid skeleton and `momask` a BVH on the 22-joint HumanML3D skeleton; both import into Blender and retarget onto a rigged character there. `gvhmr` writes SMPL-X parameters, and upstream has no BVH or FBX export: that conversion is not part of any recipe yet. No recipe retargets, and none checks that a motion suits a rig. `anytop` goes the other way: it takes a `rigged.glb` and generates a motion for that skeleton, with no prompt, and writes it into the GLB. Its one live run made a creature that paddles in the air, and its weights are research-only: [its README](../recipes/anytop/README.md).

**Animating a rig from a video.** `puppeteer-anim` also writes an animation onto your own skeleton, by following a video. It takes the rig (`takes = rig rigged.glb`) and a short video of that same mesh moving, seen from a known camera on a white background and starting in the rest pose, and fits the joints to it. It does not make the video and does not invent motion; upstream expects the video from an image-to-video model. Its weights are non-commercial. [Its README](../recipes/puppeteer-anim/README.md) has the video's requirements and what one measured run recovered.

**From motion to a game animation.** `hy-motion-1` writes an FBX on its own humanoid skeleton and `momask` a BVH on the 22-joint HumanML3D skeleton; both import into Blender and retarget onto a rigged character there. `gvhmr` writes SMPL-X parameters, and upstream has no BVH or FBX export: that conversion is not part of any recipe yet. No recipe retargets, and none checks that a motion suits a rig.

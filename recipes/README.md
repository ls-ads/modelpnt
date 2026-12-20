# Recipes

Endpoint recipes (`gemma4-26b-a4b`, `qwen4-35b-a3b`), the Cloud Build and Cloud Run adapters (`grip-l4`) and `rust-worker` have their own READMEs. This page lists the batch recipes: `kind = batch`, run to completion on RunPod with `modelpnt batch run` or on a Colab GPU with `modelpnt --recipe PATH colab run --detach`. See [image-to-3D batch recipes](../docs/cloud-art.md) for how a run works and [the GPU queue](../docs/gpu-queue.md) for who stops the runtime.

The `Verified` column is where a recipe has finished a live run, and is copied from [`verified.ini`](verified.ini), the record `plan_pipeline`, `list_recipes` and `status` read; `cargo test` fails when the two disagree. `no` means no finished run. The newer rows were written from model cards alone: each `recipe.ini` marks what nobody has checked as `UNVERIFIED`, and a run refuses to start while a pin it needs is one of those. Recipes with pinned upstream code include `grog3d`, `trellis2-512`, `hunyuan3d-2`, `hunyuan3d-21`, `pixal3d` and the four retopology rows, whose commits, weights and licence files were read upstream.

| Recipe | Model | Produces | Licence | `output_use` | Min VRAM (GB) | Smallest documented GPU | Gates | `run.py` | Verified |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [trellis2-512](trellis2-512/README.md) | `microsoft/TRELLIS.2-4B` | object-mesh | MIT; NVIDIA non-commercial deps | owner-accepted | 24 | A100 (tested upstream) | `facebook/dinov3-vitl16-pretrain-lvd1689m`, `briaai/RMBG-2.0` | inference | Colab A100, RunPod RTX A5000 |
| [hunyuan3d-21](hunyuan3d-21/README.md) | `tencent/Hunyuan3D-2.1` | object-mesh | Tencent Hunyuan 3D 2.1 Community | owner-accepted | 10 | none named (10 GB, shape) | none | inference | RunPod RTX 2000 Ada |
| [pixal3d](pixal3d/README.md) | `TencentARC/Pixal3D` | object-mesh | MIT; NVIDIA non-commercial deps | owner-accepted | 24 (guard) | none named | `facebook/dinov3-vitl16-pretrain-lvd1689m`, `briaai/RMBG-2.0` | inference | RunPod RTX A5000 |
| [direct3d-v3](direct3d-v3/README.md) | `wushuang98/Direct3D-V3` | object-mesh | MIT | releasable | 24 (guard) | none named | `facebook/dinov3-vith16plus-pretrain-lvd1689m` | inference | no |
| [stable-fast-3d](stable-fast-3d/README.md) | `stabilityai/stable-fast-3d` | object-mesh | Stability AI Community | owner-accepted | 6 | T4 | `stabilityai/stable-fast-3d` | inference | no |
| [stable-point-aware-3d](stable-point-aware-3d/README.md) | `stabilityai/stable-point-aware-3d` | object-mesh | Stability AI Community | owner-accepted | 11 | T4 | `stabilityai/stable-point-aware-3d` | inference | no |
| [hunyuan3d-2](hunyuan3d-2/README.md) | `tencent/Hunyuan3D-2` | object-mesh | Tencent Hunyuan 3D 2.0 Community | owner-accepted | 6 | none named (6 GB, shape) | none | inference | RunPod RTX A4000 |
| [hi3d-refine](hi3d-refine/README.md) | `hi3d-official/Hi3Dv1.0` | refiner | Hi3D Open License 1.0 | owner-accepted | 24 (guard) | none named (not a T4) | none | inference | no |
| [meshanything](meshanything/README.md) | `Yiwen-ntu/MeshAnything` | retopology | S-Lab 1.0 (non-commercial); GPL-3.0 encoder code | owner-accepted | 7 | A6000 (tested upstream) | none | inference | Colab A100, RunPod RTX 3070 |
| [meshanything-v2](meshanything-v2/README.md) | `Yiwen-ntu/MeshAnythingV2` | retopology | S-Lab 1.0 code (non-commercial); card says MIT | owner-accepted | 8 | A6000 (tested upstream) | none | inference | Colab A100, RunPod RTX 3070 |
| [bpt](bpt/README.md) | `whaohan/bpt` | retopology | Tencent Hunyuan 3D 2.0 Community code; card says MIT | owner-accepted | 24 | none named (12 GB) | none | inference | RunPod RTX A5000 |
| [edgerunner](edgerunner/README.md) | none released (`NVlabs/EdgeRunner` code) | retopology | NVIDIA Source Code (non-commercial) | owner-accepted | 16 | none named (16 GB) | none | refuses | no |
| [blip-3d](blip-3d/README.md) | `weikaih/BLIP-3D` | object-mesh | CC BY-NC 4.0 | owner-accepted | 24 (guard) | none (authors ran on H200) | DINOv3 (variant unconfirmed) | inference | no |
| [flito](flito/README.md) | `apple/FLiTo` | object-mesh | Apple ML Research Model License | owner-accepted | 24 (guard) | none named (not a T4) | `briaai/RMBG-2.0` | refuses | no |
| [dust-research](dust-research/README.md) | `Sandflow/dust-research-v1-comfyui` | object-mesh | CC BY-NC 4.0 weights, Apache-2.0 code | owner-accepted | 15 | none named (15 GB, 4B int8) | none | refuses | no |
| [idol](idol/README.md) | `speridlabs/idol` | splat | Apache-2.0; needs FLUX.2-dev VAE | owner-accepted | 8 | none named (7.2 GB) | `facebook/dinov3-vith16plus-pretrain-lvd1689m`, `black-forest-labs/FLUX.2-dev` | inference | no |
| [h3-image-to-splat](h3-image-to-splat/README.md) | `tazmannner/H3-Image-to-Splat` | splat | MIT workflows; CC BY-NC dep | owner-accepted | 24 | RTX 5090 | none | refuses | no |
| [vggt](vggt/README.md) | `facebook/VGGT-1B-Commercial` | scene | VGGT License v1 | releasable | 24 (guard) | none named | `facebook/VGGT-1B-Commercial` | refuses | no |
| [lingbot-map](lingbot-map/README.md) | `robbyant/lingbot-map` | scene | Apache-2.0 | releasable | 24 (guard) | none named | none | refuses | no |
| [grog3d](grog3d/README.md) | `facebook/grog3d` | scene | FAIR Noncommercial Research | owner-accepted | 48 | A40 (upstream, see VRAM caveat) | none | inference | no |
| [hairdeck](hairdeck/README.md) | `hyz317/HairDeck` | hair | Apache-2.0; VRoid template unconfirmed | owner-accepted | 24 (guard) | none named | `facebook/sam3`, `facebook/dinov3-vitl16-pretrain-lvd1689m` | inference | no |
| [mirohand](mirohand/README.md) | `miro-dynamics/MiroHand` | hands | MiroHand License 1.0 | owner-accepted | 24 (guard) | none named | none | inference | no |

Reading the table:

- `output_use`: `releasable` has no licence restriction found; `owner-accepted` has one the owner has taken on, written as one sentence in `recipe.ini` and copied into every `result.json`. Accepting a restriction does not remove it.
- A recipe whose pinned torch build has no kernels for the newest cards says where the build stops with `[batch] max_cuda_capability` (9.0 at most for a wheel from the `cu126` index or an older one; a test holds every recipe to it), and a RunPod run of it is never placed on a newer card: see [the card's generation](../docs/cloud-art.md#on-runpod).
- Min VRAM is `min_vram_gb`, which the GPU stage enforces. `(guard)` means the model card gives no figure: 24 keeps the run off a T4 until a peak is measured, and is not a measurement. `grog3d` targets RunPod and has not run live. Upstream reports testing the 48 GB A40, but its usage guide calls for 80 GB. Peak VRAM is UNVERIFIED.
- Smallest documented GPU is what upstream names, not what was tried here.
- Gates are Hugging Face repositories the person must be granted. No token reaches the runtime. `trellis2-512` and `pixal3d` pin their gated DINOv3 files in a `[fetch]` section, and modelpnt downloads those on the person's machine with the person's key and stages them in the bucket. Every other recipe's gated snapshot is not pinned yet (`UNVERIFIED`), so the person stages their own approved copy as inputs, and the recipe's README says how.
- `run.py`: `inference` means the stages are written, ending in upstream's own command line or pipeline. `refuses` means the recipe is a complete description and the script stops with "not implemented", because upstream has no one-shot command that could be written credibly without reading its code.
- `retopology` rows take a mesh, not an image: `mesh.glb` is another recipe's GLB, and the result is a low-poly, untextured mesh of at most 800 (`meshanything`), about 1600 (`meshanything-v2`, whose live runs gave up to 1725) or about 8000 (`bpt`) faces. `meshanything` and `meshanything-v2` have each finished a run on a Colab A100 and a RunPod RTX 3070; `bpt` has not finished one. Their weights are public and pinned under `[fetch]`, so modelpnt stages them like the gated DINOv3 files and the runtime asks Hugging Face for nothing. `edgerunner` refuses because NVIDIA has published no checkpoint. See [chaining](../docs/cloud-art.md#chaining-a-retopology-recipe-after-an-image-to-3d-one).
- `direct3d-v3` covers both `wushuang98/Direct3D-V3` and `wushuang98/Direct3D-V3-1.1` through its `variant` param. `Comfy-Org/Direct3D-v3` is a ComfyUI packaging of the same weights and has no recipe.


Recipes are chained by [pipelines](pipelines/): `pipelines/character.ini` is `trellis2-512`, `meshanything-v2`, `unirig`; `pipelines/motion.ini` is `momask`. A pipeline is checked from each recipe's `takes` and `product`, and run with `modelpnt pipeline plan|run|show` ([for agents](../docs/agents.md)). With `--many` a chain of recipes that have a many-items form takes an archive of pictures and returns an archive of results: `creature` does.
## Shared code

`batch_common/stages.py` keeps a run's output folder, stage markers, GLB check, preview and `result.json`. `batch_common/batch.py` holds what the entry scripts share: the refusal while a needed pin is `UNVERIFIED`, the checkout at one commit, the run's own offline Hugging Face cache of pinned and staged snapshots, the timed upstream command and the stage order. `batch_common/pinned_env.py` builds a recipe's own Python, torch and flash-attn wheel in the run's folder when upstream needs older ones than the Colab image has; `batch_common/trellis_env.py` adds TRELLIS.2's CUDA toolkit and native extensions to it, and `batch_common/retopo.py` is what the retopology recipes share. `batch_common/many.py` is the many-items form: one archive of named inputs worked through in one run, each item in its own folder of the outputs, and one archive of the products for the next step. `trellis2-512` and `unirig` have it ([many items in one run](../docs/cloud-art.md#many-items-in-one-run)). `batch_common/recipe_cases.py` is the set of tests every recipe passes, and `batch_common/retopo_cases.py` the further ones for a retopology recipe.

```sh
for d in recipes/*/; do ls "$d"test_*.py >/dev/null 2>&1 && python -B -m unittest discover -s "$d"; done
```

`cargo test` loads every `recipes/*/recipe.ini` of kind batch and fails on one that does not parse or lacks a full revision, a licence, a valid `output_use` with its `restriction`, or a valid `produces`, and on one that does not state `takes` and `product`: the files a caller supplies with their roles, and the one output a later step would take with its kind ([how they are written](../docs/cloud-art.md#what-a-batch-recipe-is)).

## Rigging and motion recipes

Ten more batch recipes cover the character pipeline after a mesh exists: a rig, a motion from text, a motion from video, a rig animated to follow a video, and a motion generated for a rig's own skeleton. `unirig`, `skintokens`, `momask`, `hy-motion-1`, `puppeteer-anim` and `anytop` have finished live runs ([`verified.ini`](verified.ini)); the other four have not run. `anytop` ran, and its motion is not usable. Unlike the rows above, each has its upstream code commit pinned, read from GitHub on 2026-12-18, and each builds its own Python environment with `batch_common/py_env.py` instead of installing into the image. See [rigging and motion recipes](../docs/cloud-art.md#rigging-and-motion-recipes) for inputs, the prompt file and the body models.

| Recipe | Model | Produces | Input | Output | Licence | `output_use` | Min VRAM (GB) | You must supply | `run.py` | Verified |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [unirig](unirig/README.md) | `VAST-AI/UniRig` | rig | `mesh.glb` | `rigged.glb` | MIT | releasable | 8 | nothing | inference | Colab A100, RunPod RTX 3070 |
| [skintokens](skintokens/README.md) | `VAST-AI/SkinTokens` | rig | `mesh.glb` | `rigged.glb` | MIT | releasable | 14 | nothing | inference | Colab A100, RunPod RTX A4000 |
| [puppeteer](puppeteer/README.md) | `Seed3D/Puppeteer` | rig | `mesh.glb` | `rigged.fbx` | Apache-2.0; PartField and Michelangelo deps | owner-accepted | 24 (guard) | nothing | refuses | no |
| [hy-motion-1](hy-motion-1/README.md) | `tencent/HY-Motion-1.0` | motion | `prompt.txt` | `motion.fbx` | Tencent HY-Motion 1.0 Community | owner-accepted | 26 | territory confirmation | inference | RunPod A40 |
| [momask](momask/README.md) | MoMask (Google Drive) | motion | `prompt.txt` | `motion.bvh`, `motion-joints.npy` | MIT code; HumanML3D-trained weights | owner-accepted | 8 (guard) | nothing | inference | Colab A100, RunPod RTX 3070 |
| [anytop](anytop/README.md) | `Inbar2344/AnyTop` | motion | `rigged.glb` | `animated.glb` | research-only weights; MIT code | owner-accepted | 8 (guard) | nothing | inference; poor motion | RunPod RTX 3070 |
| [mdm](mdm/README.md) | MDM (Google Drive) | motion | `prompt.txt`, SMPL | `motion-joints.npy` | MIT code; SMPL | owner-accepted | 8 (guard) | SMPL | refuses | no |
| [gvhmr](gvhmr/README.md) | GVHMR (Google Drive) | motion | `video.mp4`, SMPL-X, SMPL | `motion.pt` | GVHMR PRL 1.0; SMPL, SMPL-X | owner-accepted | 24 (guard) | SMPL-X and SMPL | inference | no |
| [wham](wham/README.md) | WHAM (Google Drive) | motion | `video.mp4`, SMPL | `motion.pkl` | MIT code; SMPL | owner-accepted | 24 (guard) | SMPL | refuses | no |
| [puppeteer-anim](puppeteer-anim/README.md) | `Seed3D/Puppeteer` (animation stage) | motion | `rigged.glb`, `video.mp4` | `animated.glb` | Apache-2.0 code; CoTracker3 and Video-Depth-Anything-Large weights CC BY-NC 4.0 | owner-accepted | 24 (guard) | a video of that mesh moving | inference | RunPod A40 |

Reading this table:

- Nothing here is gated on Hugging Face and no recipe has a `[fetch]` section. Public weights are downloaded by the run itself, without a token, at a pinned revision and held to the SHA-256 Hugging Face lists. Weights that upstream keeps on Google Drive have no revision: the recipe pins the Drive id from upstream's own script and records the digest of what arrived, to be pinned after a first run. For those rows `checkpoint` in `recipe.ini` is the code repository.
- "You must supply" is what modelpnt will not obtain for you. SMPL and SMPL-X are licensed by Max Planck to the person who registered, for non-commercial use, and may not be passed on: they are inputs you stage, never downloaded, never in an output.
- `puppeteer-anim` is the one row that takes a rig: any GLB with one skinned mesh on one skeleton, such as `unirig` writes. It fits the skeleton to a video of that same mesh moving and writes the GLB back with the animation added. It makes no motion of its own, and no recipe makes the video: its README says what the video must be.
- `refuses` here has a different cause from the rows above. Upstream has a command; what is missing is an environment or a dependency that could be written down credibly without running it. Each README says which.

`batch_common/py_env.py` builds the environment: a standalone CPython and virtual environment by uv, torch from its pinned index, and files named by URL or Drive id held to a digest. `batch_common/anim.py` reads the prompt file, refuses a run without a body model it needs, and checks that a product is a rig (joints, and a mesh weighted to them) or a motion (frames, joints, finite values). `batch_common/anim_cases.py` is the set of tests these recipes pass.

## Running a program: headless-app

`headless-app` runs no model. It takes the caller's own Linux program in `app.tar.gz` and how to start it in `run.json`, runs it on a RunPod GPU for a bounded time, and returns its log, the files it wrote and `report.json`: exit code, wall time, the adapter the program drew with, GPU use and memory, frames and fps. Its `checkpoint` and `revision` are `none`, it `produces = playtest`, and it asks for the driver's graphics libraries with `graphics = true`. See [playtest a build on a GPU](../docs/agents.md#playtest-a-build-on-a-gpu).

| Recipe | Model | Produces | Input | Output | Licence | `output_use` | Min VRAM (GB) | You must supply | `run.py` | Verified |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [headless-app](headless-app/README.md) | none (your program) | playtest | `app.tar.gz`, `run.json` | `report.json`, `app.log`, collected files | MIT (the recipe) | releasable | 8 (guard) | the program | runs it | RunPod RTX 3070 |

On RunPod the driver's own Vulkan manifest (GLX) does not start without an X server; the recipe offers an EGL manifest instead, and with it a game build drew on an RTX 3070 at 84.5 fps. If no NVIDIA device can be reached the program draws on the CPU through Mesa's lavapipe, and `report.json` says so (`on_nvidia_gpu: false`; `null` when the program logged no adapter at all).

`run.json` may list several `runs`, executed one after another on one Pod with a log, GPU samples, collected files and a report entry each, so short captures share one Pod start. It may also name a `data.tar.gz` staged once under another prefix of the same bucket, by prefix and SHA-256 (`shared`), so the data a program reads is not uploaded with every build. A matrix of four runs with such an archive ran on a RunPod RTX 3070 from two prefixes and a rerun; see the recipe's README.

## Benchmark standard

Follow the [modelpnt benchmark protocol](../tools/eval3d/README.md#benchmark-protocol-for-recipe-authors)
for new model comparisons. Include a representative workload, a native
repeat, per-output quality, backend evidence and cold and warm timings.
Report unsupported backends explicitly.

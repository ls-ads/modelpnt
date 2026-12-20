# trellis2-512

TRELLIS.2 image to textured GLB at 512, as a `kind = batch` recipe for a Colab GPU or RunPod. `owner-accepted`: non-commercial use only. What has run, and where, is in [`verified.ini`](../verified.ini). See [Image-to-3D batch recipes](../../docs/cloud-art.md) for how to run it and what survives.

| | |
| --- | --- |
| Entry | `run.py`, with `../batch_common/stages.py`, `../batch_common/pinned_env.py`, `../batch_common/trellis_env.py` and `../batch_common/many.py` |
| Inputs | `source.png` (yours), or `items.tar` of many (below), and `dino/` with the pinned DINOv3 `config.json`, `preprocessor_config.json` and `model.safetensors` (staged by modelpnt) |
| Outputs | `candidate.glb`, `validation.json`, `preview-030.png`, `preview-210.png`, `result.json` |
| GPU | 24 GB or more. A100 first. L4 is borderline and unverified. On RunPod, cards up to CUDA compute capability 9.0 only (`max_cuda_capability`): torch 2.6.0 for CUDA 12.4 has no kernels for an RTX 50 or RTX PRO Blackwell card, and modelpnt places no run on one. |
| Gated | `facebook/dinov3-vitl16-pretrain-lvd1689m` always. `briaai/RMBG-2.0` only if `background` names it. |

Why not releasable: nvdiffrast and nvdiffrec are non-commercial, and so is the upstream background model. The owner has accepted that for this recipe, so outputs keep their plain names and `result.json` carries the restriction. The default `background = alpha-only` takes an RGBA cutout and loads no background model, which removes the third blocker and leaves the first two.

Inputs: `source.png` is your own image; upload it to `gs://BUCKET/PREFIX/inputs/source.png`. The three DINOv3 files are listed in the recipe's `[fetch]` section. modelpnt downloads them on your machine with your Hugging Face key, checks each against its pin and puts it in the bucket before the run starts. They never enter the runtime by any other route, and your key never enters it at all. Request access to the gated repository first, then:

```sh
modelpnt secret set HF_TOKEN
modelpnt config set huggingface --key-store HF_TOKEN
modelpnt --recipe recipes/trellis2-512/recipe.ini input plan --bucket BUCKET --prefix PREFIX
```

`colab run --yes` stages whatever `input plan` shows as not verified. The script still checks the two Git blob ids and the weights' SHA-256 against the recipe before using the files.

Environment: the install stage does not use the Colab image's Python, torch or CUDA toolkit, which change under it. It builds what upstream's `setup.sh` builds, in the run's own folder on the runtime's disk, and every later stage runs on that interpreter (`env/bin/python`):

- Python 3.10, a standalone CPython downloaded by `uv`. If the image has no `uv`, it is installed with pip into the run's folder, not into the image.
- torch 2.6.0 and torchvision 0.21.0 from the cu124 index. Later installs are constrained to them.
- flash-attn 2.7.3 from the official prebuilt wheel, by URL. Nothing compiles flash-attn.
- nvcc, the CUDA runtime headers and CCCL at CUDA 12.4 from NVIDIA's redistributable archives, checked against NVIDIA's published SHA-256s. The native extensions (nvdiffrast, nvdiffrec, CuMesh, FlexGEMM, o-voxel) compile with these and the image's gcc. The install stops early, with one line, if gcc is missing or newer than 13 or if nvcc does not report 12.4.

`result.json` records under `environment` the Python, torch, torchvision, CUDA, flash-attn, uv, gcc and nvcc versions that were actually there, and the SHA-256 of the flash-attn wheel it downloaded. `flash_attn_wheel_sha256` is the hash observed on the second run's real download; any other file is refused. setuptools 75.8.0 and wheel 0.45.1 are pinned as the build tools, with ninja, because `uv` otherwise seeds whatever is newest; they are the releases current when torch 2.6.0 came out, not something upstream names. Each native extension is installed with `pip -v`, so the compiler's output is in `run.log` whether or not the build fails, and the build tools found are logged before the first one.

Install-only run: set `stop_after = install` in `[params]` and run as usual, on the same accelerator. The run checks the GPU, builds the environment, writes `install-check.json` (`"model_run": false`, the environment's versions, stage times) and stops. It fetches no weights, generates nothing and writes no `result.json`; the weights and generate stages refuse to start in that mode. Set it back to `none` for a real run: on the same runtime the finished install is reused.

Unverified: that the native extensions compile in this environment, the CPython patch release and the unpinned pip packages, peak memory, install and run time. Untested choice: `background = ZhengPeng7/BiRefNet` (MIT). There is no attention option: TRELLIS.2's sparse attention accepts only flash-attn or xformers, so the recipe always uses flash-attn.

## RunPod sessions

Use `podsession plan --ssh-files` with this recipe, the staged weights prefix and explicit lifetime and idle limits. Keep the same flags for an approved start. The client verifies and streams the three DINOv3 files. The Pod may still download public dependencies and pipeline weights. This session path has only passed offline tests with simulated GPU stages. Live generation remains unverified.

The supervisor calls `run.py --prepare` before dispatch. Preparation checks the GPU, installs or verifies the pinned environment and prepares weights in the shared working directory. It writes `prepared.json`. Check `podsession show` for `prepare.step = ready` before the first trial. A running supervisor can still be preparing. An HTTP 409 on status leaves readiness and shutdown unknown. Check inventory before any new launch.

Queue one RGBA cutout as `source.png` with transparent background and an opaque subject. Jobs run serially in a session. Use `podjob wait` while the Pod is alive to collect outputs over SSH, then `podjob pull` into a fresh directory. Review validation and result JSON alongside the GLB. If no renderer works, the preview report explains the missing frames. Save status during preparation. The client records observed preparation failures, but a Pod that disappears before a read can take its local logs with it.

## Small props

For a fresh session using this revision, pass repeated job options such as
`--params seed=42 --params decimation_target=700 --params texture_size=512`.
Targets from 100 to 800 enable the prop checks and require 512 textures.
The regular defaults remain 50000 and 2048. The pipeline samples at resolution
512 and requests decimation during GLB export. Actual triangle counts vary.
This low target has only been tested offline with a simulated exporter.

Validation rejects props outside 100 to 800 indexed triangles, missing normals
or UVs, normal maps without tangents, and textures other than embedded 512 by
512 PNGs. Inspect the GLB for visual quality. A matplotlib preview shows only
flat grey geometry. Seed, triangle target, texture size and piece selection
change the generated artifact while allowing reuse of staged weights.

## A prebuilt image for RunPod

On a fresh RunPod Pod the install stage is most of a run: 1098 s of the live run below, about 18 to 20 of every 25 to 31 minutes. `image/Dockerfile` builds that environment ahead of time, on the base image every RunPod batch run starts from, by running this recipe's own install stage (`../batch_common/prebuilt.py build`). Every version comes from `recipe.ini`; the Dockerfile names none. No weights, no Hugging Face key and nothing secret are in the image: DINOv3 is gated and is still fetched and checked by every run.

A run on the image uses its environment only when the marker the build left (`/opt/modelpnt/prebuilt/trellis2-512/.modelpnt-prebuilt.json`) names this recipe and exactly its current pins, the built folders are there and the environment's own version check passes. On anything else it installs as usual and `result.json` says why under `image.fallback`. So after a pin changes, the image is simply not used until it is rebuilt.

The recipe names the image built from commit 29b28bf. A run on RunPod starts from it and skips the install stage when the image's recorded pins match the recipe's; it has not yet run on a Pod, so whether pulling it is faster than installing is unmeasured. To rebuild it:

1. In the repository's Actions tab, run **Recipe images** by hand with `recipe` = `trellis2-512` and `dockerfile` = `image/Dockerfile` (`tag` is not used for this kind). It pushes `ghcr.io/OWNER/REPO-trellis2-512:SHORTCOMMIT` and prints in its summary the line to paste, `runpod_image = ghcr.io/...@sha256:...`. The new package may be private: if a Pod cannot pull it anonymously, set it public once in its package settings. The first build, from commit 29b28bf, took 32 minutes on a standard runner (about 22 of them the install stage, giving a 7.4 GB environment) and was pullable anonymously without any change.
2. Paste that line under `[batch]` in `recipe.ini` and commit. `batch plan` then shows the image and `prebuilt_image: true`.

After any change to `[pins]` or to how the install stage builds, run step 1 again and paste the new digest. A run given the old image installs as before and says so.

Size, estimated, not measured: the base image is roughly 8 to 12 GB unpacked, and the environment adds about 8 to 10 GB (torch 2.6 with its CUDA libraries is most of it; the toolkit, flash-attn and the five extensions built for five GPU generations are the rest), so about 17 to 22 GB unpacked and 8 to 11 GB compressed. A standard GitHub runner has about 14 GB free as it starts, too little; the workflow first removes preinstalled toolchains it does not use, which usually leaves 40 GB or more, and pushes straight from the builder without loading the image a second time. That should fit, with little room to spare, and the workflow prints the free space before and after. If it does not, the next step is to move Docker's data to the runner's second disk (`/mnt`), or to use a larger runner; neither is done here. Building the five extensions on four cores is the long part: expect one to two hours for the first build.

Unproven until a real build and a live Pod: that the native extensions compile without a GPU on the build machine (the Dockerfile sets the GPU generations, `FORCE_CUDA` and the stub `libcuda` for that), the image's real size and whether it fits the runner, that a Pod pulls it in less time than the install takes, and that the environment then imports and generates on a Pod.

## Many pictures in one run

Stage `items.tar` in place of `source.png` and one run makes every picture in it. The archive holds `NAME.png` cutouts at its top, 1 to 64 of them (`tar -cf items.tar -C pictures .`); `NAME` is letters, digits, `.`, `_` and `-`. The DINOv3 files are staged and checked as for a single run, and the call is the same: the form follows from which input the prefix holds, and a prefix with both is refused.

- The install and the weights are paid once, and the pipeline is loaded once: every picture goes through it in the same process.
- Each picture gets `out/items/NAME/` with `candidate.glb`, `validation.json`, `preview-030.png`, `preview-210.png` and its own `result.json` (state, seconds, timings, peak memory, the licence and restriction, every revision).
- A picture that fails (not a transparent cutout, out of memory) is recorded as `failed` with its reason and the next one runs. One that could not finish before the run's hard stop is `not started`.
- The run's `result.json` lists every item under `items` and says `result`: `passed`, `partial` or `failed`. A `partial` run still ends `finished`.
- `out/meshes.tar` holds the finished meshes as `NAME.glb` with `items.json`: it is what `unirig`'s many-items form takes, and what `pipeline run --many` copies to it.
- A rerun of the prefix makes only the pictures that are not proven finished.

**One live run.** Four cutouts on a RunPod RTX A5000, 2026-12-19: all four finished. Install 1098 s and weights 12 s, once; pipeline load 81 s, once; then 91, 51, 51 and 26 s for the four pictures (219 s together), the first being slower as the first always is. Peak GPU memory as torch counts it was 2.8 GB during each. A single run of one picture on the same GPU type pays the install, the weights and the load for that one picture.

See [many items in one run](../../docs/cloud-art.md#many-items-in-one-run).

## Keeping only the largest piece

TRELLIS.2 sometimes leaves stray geometry beside its subject: a flat plate, a sliver under a belly. Set `largest_piece_only = true` in `[params]` and every connected piece of the mesh but the one with the most surface area is dropped before the GLB is written (`../batch_common/mesh_pieces.py`). Pieces are found on positions, so a texture seam does not split a piece, and pieces that touch at a single point are one. The mesh's vertices, UVs, normals, material and texture are filtered, never rewritten. `validation.json` then says under `pieces` how many pieces there were, how many were removed, and what share of the triangles and of the surface went; in the many-items form each item's own `validation.json` does.

Only the largest is kept, not every piece above some share of it: a stray plate can carry more area than a real part, so no threshold would be dependable. The cost is that a subject honestly made of separate pieces (eyes set into a head, a sword beside its owner) loses all but its largest: leave the option off for such a subject, and read `pieces` when it is on. Off by default; a recipe that does not name it makes what it always made, and turning it on makes the meshes again. Tested on small synthetic meshes (two cubes apart, a cube with a stray quad, a seamed textured mesh written to GLB and read back); unproven on real TRELLIS.2 output until a live run.

Pins come from an earlier private worker script, this repository's earlier worker and upstream's `setup.sh` at the pinned commit.

Tests: `python -B -m unittest discover -s recipes/trellis2-512`

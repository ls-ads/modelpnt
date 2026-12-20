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

For bucket-based runs, `source.png` is your own image. Upload it to `gs://BUCKET/PREFIX/inputs/source.png`. The three DINOv3 files are listed in the recipe's `[fetch]` section. modelpnt downloads them on your machine with your Hugging Face key, checks each against its pin and puts it in the bucket before the run starts. For SSH sessions see the instructions below. Request access to the gated repository first, then:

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

Use the matching modelpnt binary and this recipe together. The resident
pipeline completed live CUDA jobs. See the L40 measurements below and
the [runtime matrix](../../tools/trellis_accel/README.md#measure-generated-meshes).

Start with a quote. Supply the bucket and prefix that hold the pinned files.

```sh
modelpnt podsession plan --ssh-files --recipe recipes/trellis2-512/recipe.ini --bucket BUCKET --weights-prefix PREFIX --gpu "RTX 3090" --max-life-s 3600 --idle-s 600 --first-job-grace-s 300 --json
```

Check `resident`, `ssh_files`, the GPU, hourly price, maximum cost and
lifetime. Keep all plan flags unchanged for an approved start. The client
verifies the three gated files locally and streams them over SSH once per
session. Public pipeline weights download directly on the Pod. No bucket
credentials, public inference service or additional network port are needed.

The weight transfer deadline is the session work cutoff minus
`weight_transfer_reserve_s` (one quarter of the lifetime, capped at 600 s).
Time spent booting or sending earlier files reduces the time left. There
is no transfer retry. A slow link may leave too little time for generation.
The existing idle release, job timeout and provider stop remain in force.

Preparation verifies the installation, stages weights and loads the model
in a single process. Check `podsession show` for `prepare.step = ready` and
`prepare.prepared.serving.state = ready` before dispatch. A provider HTTP
409 leaves readiness unknown. Check inventory before another launch.
Save preparation reports locally because a terminated Pod loses its logs.

Send one transparent RGBA cutout per job. For each approved job use
`podjob run --session-id ID --inputs source.png=FILE --params seed=42 --params decimation_target=700 --params texture_size=512`.
Choose a separate seed per output as needed. The session runs one job at
a time. The model stays loaded while the launcher validates and previews
each mesh separately. A failed inference stops the model process. Check
the session before sending any more work.

Use one `podjob wait` per job while the Pod is alive to collect the outputs
over SSH, followed by `podjob pull --job-id JOB --dir FOLDER`. Preserve the
job ID and the finished report alongside each result. The result includes
session and job IDs, source SHA-256, parameters, output hashes and validation.
Compare `serving.pid` within a session to verify reuse. `serving.load_s`
is the one-time model load, shared by all receipts. Per-job
`generate_timings.load_s` is zero for resident generation.

## Export settings

| Triangle target | Texture edge | Validation |
| --- | --- | --- |
| 700 (default) | 512 | Small prop checks below |
| 1350 | 512 | Standard GLB and geometry report |
| 6500 | 1024 | Standard GLB and geometry report |

Sampling stays at resolution 512. Decimation during export is approximate.
Small prop validation rejects meshes outside 100 to 800 indexed triangles,
missing normals or UVs, normal maps without tangents, and textures other
than embedded 512 by 512 PNGs. Inspect the GLB for visual quality.
A matplotlib preview shows only flat grey geometry. Preview files may be
absent when no renderer works. The archive workflow below is separate
from these single-image SSH sessions.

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

## Direct weight downloads for resident sessions

Add `--direct-weights` to both `podsession plan` and `podsession start`
with `--ssh-files`. This opt-in applies to the resident TRELLIS pipeline.
Use the same recipe, staged weights prefix, GPU and limits for both calls.
Use `--expect-hourly` with the quoted price to check it before creation
and again on the allocated Pod. A mismatched allocation is removed.

    modelpnt podsession plan --recipe recipes/trellis2-512/recipe.ini --bucket BUCKET --prefix art/transfer-test --weights-prefix art/staged --ssh-files --direct-weights --max-life-s 1200 --idle-s 60 --first-job-grace-s 0

Direct mode requires a verified staged copy under the weights prefix.
It refuses to stage missing files automatically. Direct transfers use the staged
size and recipe digest. Only SSH fallback verifies the local cache and
may fetch an uncached weight to this machine during the session. Tiny files and Git blob pins continue to use SSH.
For files of at least 8 MiB with a SHA-256 pin, the order is:

1. The local Hub client requests a download link at the pinned revision.
   A separate HTTPS download host can serve the Pod without the Hub key.
2. If unavailable, Google Security Token Service exchanges a local storage
   credential (or the configured Google key command) for a short-lived
   credential restricted to reading one staged object. Unsupported
   credentials skip this route. Cloud Storage reads and egress may cost
   extra and are outside the GPU cost cap.
3. The original verified file streams over SSH with the remaining time.

The receiver takes the request on SSH stdin. It refuses redirects and
checks size and SHA-256 before publishing. The source credential stays
local. Temporary links and delegated tokens are sensitive and should
never be logged. Each HTTPS receiver gets at most 200 seconds and half
the remaining transfer window. A failed SSH control channel ends the
attempt. No route extends the session lifetime.

Read `weight_transfers` on the session for the source, skipped or failed
routes, bytes, digest and elapsed seconds. The measurement includes
authorization and any failed paths. Use a separate prefix for each
test. Stop the session after the test. No inference job is required.

### Measure only the Hub download

Use `--hf-probe` with `--direct-weights --ssh-files` for a disposable
transfer test. It uses the standard RunPod PyTorch image and checks
that the pinned Hub file has a usable download link before allocation.
The Pod receives a fresh URL through SSH stdin. The checkpoint comes
only from a Hugging Face download host. No Cloud Storage or SSH file
fallback is permitted, and no inference pipeline starts.

    modelpnt podsession plan --recipe recipes/trellis2-512/recipe.ini --bucket BUCKET --prefix art/hf-test --ssh-files --direct-weights --hf-probe --secure --gpu "NVIDIA GeForce RTX 4090" --max-life-s 2700 --idle-s 60 --first-job-grace-s 0

For an approved test use the same arguments with `podsession start`,
`--expect-hourly` and the quoted rate, and confirm the start. The
session requests termination immediately after the measurement. If the
caller returns during boot, continue with `podsession show` as directed.
Check that the Pod was removed. The test allows up to 35 minutes for
boot, subject to the session deadline, and 270 seconds for the HTTPS GET.

The transfer record reports decimal MB/s. Its elapsed time includes
connection setup, writing the file, checking SHA-256 and publishing the
verified file. The session's elapsed time also includes allocation,
boot, SSH and removal. Multiplying the session seconds by the hourly
rate and dividing by 3600 gives an estimate of GPU charges.

### Private native wheels on an RTX 4090 (experimental)

This optional RunPod pilot leaves the default recipe alone. The separate stock
image build compiles utils3d and the five TRELLIS packages from the pinned
sources into wheels. Flash Attention retains its independently checked wheel.
The archive contains executable code. Keep it private, review its provenance
and license terms and pin the SHA-256 locally. Do not accept a pin supplied
by an untrusted host. Model weights are separate.

From the project root, generate a fresh build recipe once. The generator
refuses to overwrite an existing work folder. The empty source.png satisfies
the input schema and is never decoded. The build has no gated inputs.

~~~text
python -B recipes/trellis2-512/native_recipe.py build
modelpnt --recipe target/trellis-native/build/recipe.ini batch plan --local-dir target/trellis-native/build --gpu "NVIDIA GeForce RTX 4090" --max-run-s 2400
~~~

Check the price, hard stop and cost limit before authorizing a batch run.
Keep polling batch show until the CLI has collected both native-pack.zip and
install-check.json into the batch ID folder and confirmed termination. The
local transfer uses SSH. Allow time for collection before the hard stop.
Compare the independently verified archive digest to the build receipt in
environment.native_pack. The build and restore both run small CuMesh and
FlexGEMM checks before reporting success.

~~~text
python -B recipes/trellis2-512/native_recipe.py SHA256 --pack target/trellis-native/build/BATCH_ID/native-pack.zip
modelpnt --recipe target/trellis-native/SHA256/recipe.ini podsession plan --gpu "NVIDIA GeForce RTX 4090" --ssh-files --direct-weights --worker-https --worker-base-image --bucket BUCKET --prefix PREFIX --max-life-s 3600
~~~

Replace uppercase placeholders. Use the existing verified weights prefix.
The CLI checks the local pack before rental. With --direct-weights, it tries one
private read of the staged input native/SHA256.zip, then falls back to SSH
if the object or its delegated read is unavailable. The download must match
both byte length and SHA-256. The Hub is never queried for this archive.
Without --direct-weights, the archive travels over SSH. No archive upload
happens automatically.

To opt into the storage cache, verify that the bucket is private and permits
the intended use. Use the weights prefix in the session plan. For a private
archive up to 64 MiB the staging command is as follows. Replace SHA256 with
the trusted lowercase digest. Storage and transfer costs are separate from
the GPU cap. Only run the confirmed upload after reviewing the plan.

~~~text
modelpnt input send --bucket BUCKET --prefix WEIGHTS_PREFIX --name native/SHA256.zip --path PATH_TO_PRIVATE_ARCHIVE --yes
~~~

The remote receives a short-lived read capability for that one object.
The session record retains the route, duration, size and digest. The installer checks the outer digest, inventory, wheel hashes,
pins, exact GPU, driver, CUDA, CPython, torch, platform and ABI. Incompatible
bundles fail without switching to a source build. Restore skips the CUDA
toolkit download and wheel compilation. It still installs Python, torch,
other dependencies and the pinned TRELLIS source. Review the receipt and first validated GLB before relying on this path.
Performance and output equivalence across hosts remain unverified.

The first isolated 4090 build completed and passed both GPU checks. Its
54,297,800-byte bundle transferred to another 4090 over SSH in 16.84 s.
During restore, pip processed all six local wheels and then tried to resolve
o-voxel's direct Git dependency on CuMesh. The Pod disappeared before a
final diagnosis or GLB. Local installs now use --no-deps --no-index to
prevent transitive Git downloads. The corrected installer restored the native wheels in 11.71 seconds.
Preparation took 300 seconds, including 190.881 seconds for installation,
21.109 seconds for weights and 79.186 seconds to load the model.
SSH transfer of the archive took a separate 756.61 seconds on that host.
Two research jobs with the same synthetic cutout and seed returned verified
textured GLBs of 692 and 654 triangles. The raw geometry checks reported
non-watertight meshes. Exact position welding found no boundary or
nonmanifold edges. The fallback previews show shape only.

A separate session verified the same archive from private storage in 11.27
seconds and the 1.21 GB checkpoint from the Hub in 6.00 seconds. The host
stopped answering during preparation and was removed. This validates the
transfer only. These single-host measurements are not startup guarantees.

## Native host checks

Generate a fresh recipe with the current helper before planning a restore.
The serial, parallel and encoder profiles verify the private archive digest
before reading its manifest and check its target against the recipe pins.
The plan lists `native_driver`, `native_glibc` and `native_python` under
`job_params`. They describe requirements, not an observation of the host.
Old generated recipes still follow the original startup sequence.

RunPod assigns the host after allocation. Once SSH responds, modelpnt uses
a fixed query for GPU name, driver, architecture and glibc. A mismatch
or unavailable probe stops the new session before the large transfers.
Allocation and boot time may still be billed. There is no replacement
request. The installer requests the exact managed Python patch in the
manifest. The original full fingerprint, wheel hashes and GPU smoke
checks are still required before inference.

An offline check used the original private archive with Python 3.10.18,
glibc 2.39 and driver 595.112.07. A simulated incompatible host was removed
before sending any weight files. The updated profile passed a read-only
Secure RTX 4090 plan.

In a subsequent live preflight, the Secure RTX 4090's driver differed
from the private archive. The CLI terminated the pod before staging any
weight or archive bytes. This confirms the exact-match refusal path.
It does not identify the cause of earlier interruptions.

### Optional CUDA 12.4 driver evaluation

The [RunPod API schema](https://docs.runpod.io/api-reference/openapi.json)
lists allowed CUDA versions for GPU pods. It does not document selection of
an exact driver build. A matching GPU name alone is insufficient.

For a separate wheel evaluation, generate a new profile with the command
below. Use the generated recipe path for a fresh plan with its own ledger,
prefix, lifetime and price limit. The normal profile still requires the
original driver.

~~~console
python -B recipes/trellis2-512/native_recipe.py SHA256 --pack PATH/native-pack.zip --parallel --qualify-cuda124
~~~

The generated path is `target/trellis-native/cuda124/parallel/SHA256/recipe.ini`.
Only this profile may qualify a different driver. It requires the same
RTX 4090, SM 8.9, x86-64 and glibc. It uses 550.54.15 as a conservative
Linux floor from [NVIDIA's CUDA 12.4 Update 1 release notes, table 3](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-toolkit-release-notes/).
Before staging large files, a fixed probe initializes CUDA and requires
[cuDriverGetVersion](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VERSION.html)
to report at least 12040. The installer repeats the checks, compares the
observed runtime with the full archive fingerprint except for the separately
checked driver and runs the existing native smoke tests. A changed Python,
torch, CUDA toolkit, C++ ABI, device or recipe identity still fails.

BATCH-050 adds a separate opt-in evaluation on another Ada device. For
example, append `--ada "NVIDIA L40"` to the generation command above.
The other choices are `NVIDIA L40S` and `NVIDIA RTX 6000 Ada Generation`.
Use the printed recipe path (under `target/trellis-native/NVIDIA-L40/`
for L40) and the identical device name with `--gpu` in both plan and start.
Use a fresh ledger and prefix. Each profile permits only its selected card.
The preflight and torch must agree on that card and SM 8.9. The trusted
archive must still name the original RTX 4090. The receipt exposes
`archive_gpu` alongside the observed target. The default build and restore
keep their original device constraint. A successful test on one card does
not qualify the other cards.

The archive driver remains bound to the trusted manifest. On a successful
run, inspect `environment.native_pack.driver_qualification` for both drivers
and the observed CUDA driver API version. The runtime fingerprint records
the actual host. Successful native checks alone cannot establish rendering
or performance equivalence. Validate a cold and a warm GLB on the new
driver before drawing conclusions. This option covers private native wheels
only. It does not authorize engine reuse or change the default launcher.

Offline tests covered driver boundaries, initialization failure, ABI
mismatches, pre-transfer refusal and retention of both version records.
The L40 trial below exercised a different driver. Other driver pairs remain unverified.

## Parallel dependency restore pilot

The default profile retains its serial installer. To compare the same
private native archive on a fresh stock-image session, generate a second
profile from this checkout.

~~~console
python -B recipes/trellis2-512/native_recipe.py SHA256 --pack PATH/native-pack.zip --parallel
modelpnt --db target/parallel.sqlite --recipe target/trellis-native/parallel/SHA256/recipe.ini podsession plan --secure --gpu "NVIDIA GeForce RTX 4090" --ssh-files --direct-weights --worker-https --worker-base-image --bucket BUCKET --prefix UNIQUE_PREFIX --weights-prefix WEIGHTS_PREFIX --max-life-s 2400 --idle-s 300
~~~

Use the trusted archive digest and an already staged private weights prefix
as described above. Review the live quote and confirm the exact price with
`--expect-hourly` before any authorized start. Secure placement keeps a
newly available Community offer from changing the planned tier. Record
startup, transfers and per-job timings separately. Keep the session under
local supervision until confirmed closed.

The installer overlaps the pinned recursive source checkout and checked
FlashAttention download with binary-only installation using the same uv
that provisions Python. It selects CUDA-tagged torch and torchvision
wheels from the recipe's CUDA index, then resolves the other dependencies
under the existing constraints. Only one installer writes at a time. The
FlashAttention and native wheel installs remain offline and do not resolve
dependencies. The profile retains the native fingerprint, operator smoke
and version checks. Unpinned transitive packages still resolve at install
time. Any failure aborts this profile. No silent rebuild or fallback.

After successful inference, inspect `environment.parallel_restore` in
`result.json`. The five phase durations overlap. Use `wall_s` for their
combined time. It excludes environment creation, native restoration,
pipeline weights and resident loading. The serial profile uses a separate
install identity.

Poll `podsession show` during preparation. SSH sessions retain the last
observed phase and its first observation time in `last_prepare_phase` and
`last_prepare_seen`. These are samples, not proof that the worker is
currently ready. If a subsequent lookup finds a terminal or missing pod,
`provider_end` distinguishes `terminated`, `exited`, `error`, `not_found` and
`unconfirmed`. The observation time `provider_end_seen` is separate from
the provider's billing clock. No provider reply or installation log is
copied into those fields.

In the first parallel trial the 54,297,800-byte archive came from GCS
in 15.45 s and the 1,212,559,808-byte DINO snapshot came from Hugging Face
in 17.80 s. The last live preparation log showed Python package downloads.
The session then ended before a readiness receipt or inference. The
terminal observations above were added afterward. The cause is unknown.

### L40 qualification

One isolated Secure L40 (48 GB) restored the trusted 4090 bundle with
`--parallel --qualify-cuda124 --ada "NVIDIA L40"`. The archive driver was
595.112.07 and the observed driver was 595.112.13. Both smoke checks passed.
The archive arrived from GCS in 12.89 s and 1.21 GB of encoder weights
arrived directly from Hugging Face in 5.55 s. Request to ready took 246 s,
including 176 s of preparation (64.28 s install, 17.93 s weights and
85.10 s load). The earlier serial 4090 trial took 1,100 s with a 756.61 s
SSH archive transfer. Different cards, hosts and transfer paths prevent
attributing the difference to the installer alone.

Three private HTTPS jobs used the same resident process, input, seed 42,
700-triangle target and 512-pixel textures.

| Job | Sample (s) | Export (s) | Worker (s) | Triangles |
| --- | ---: | ---: | ---: | ---: |
| First | 89.01 | 5.58 | 97.36 | 698 |
| Warm 1 | 20.07 | 4.00 | 26.26 | 676 |
| Warm 2 | 15.57 | 3.83 | 21.64 | 680 |

Worker time includes validation and previews. All three output sets
passed digest checks. Each raw mesh reported open edges. Exact position
welding gave zero boundary and nonmanifold edges. Identical seeds did
not produce identical geometry. At the quoted USD 0.82/hour, 500 s of
local elapsed time through termination gives an estimated USD 0.114 for
the session, excluding storage and egress. This is one trial.

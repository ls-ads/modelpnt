# trellis2-512

TRELLIS.2 image to textured GLB at 512, as a `kind = batch` recipe for a Colab GPU. `owner-accepted`: non-commercial use only. **No run has finished**: two runs on an A100 failed in the install stage. The second built the environment and failed compiling nvdiffrast, with no compiler output; the cause is not confirmed. See [Image-to-3D batch recipes](../../docs/cloud-art.md) for how to run it and what survives.

| | |
| --- | --- |
| Entry | `run.py`, with `../batch_common/stages.py`, `../batch_common/pinned_env.py` and `../batch_common/trellis_env.py` |
| Inputs | `source.png` (yours), and `dino/` with the pinned DINOv3 `config.json`, `preprocessor_config.json` and `model.safetensors` (staged by modelpnt) |
| Outputs | `candidate.glb`, `validation.json`, `preview-030.png`, `preview-210.png`, `result.json` |
| GPU | 24 GB or more. A100 first. L4 is borderline and unverified. |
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

Pins come from Zombie Zoo's `tools/colab_art/trellis.py`, this repository's earlier worker and upstream's `setup.sh` at the pinned commit.

Tests: `python -B -m unittest discover -s recipes/trellis2-512`

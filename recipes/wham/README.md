# wham

WHAM (CVPR 2024) recovers one person's motion from one video, in world coordinates, as SMPL parameters. This recipe is **a description only: `run.py` refuses**. Use [gvhmr](../gvhmr/README.md), a later method for the same job that installs on a current torch. The facts come from upstream's README, `docs/INSTALL.md`, `fetch_demo_data.sh`, `demo.py` and `requirements.txt` at the pinned commit, read on 2026-12-18.

| | |
| --- | --- |
| Inputs | `video.mp4`, `body_models/smpl/SMPL_NEUTRAL.pkl` (your own registered download) |
| Outputs | `motion.pkl`, `validation.json`, `result.json` |
| GPU | `min_vram_gb = 24` (a guard: upstream gives no figure) |
| Code | `github.com/yohanshin/WHAM` at `2b54f7797391c94876848b905ed875b154c4a295` |
| Weights | Google Drive files named in `fetch_demo_data.sh` (ids under `[pins]`): two WHAM checkpoints, HMR2, DPVO, YOLOv8x, ViTPose-H; no revisions, no digests |
| Environment | Upstream: Python 3.9, PyTorch 1.11.0 for CUDA 11.3, mmcv 1.3.9, ViTPose and DPVO from submodules, DPVO compiled with gcc 9 from conda |

**Licence.** MIT for the code. WHAM needs the SMPL body model, licensed by Max Planck for non-commercial use only and not to be passed on. The licences of the released weights and of the HMR2, ViTPose, YOLOv8 and DPVO checkpoints it downloads were not read. Hence `owner-accepted`.

**Why it refuses.** Upstream's environment is a conda one built around torch 1.11.0 for CUDA 11.3, mmcv 1.3.9 and a DPVO compiled with an old gcc, which this project's environment builder cannot reproduce credibly without running it. Upstream's fetch script also asks for your SMPL and SMPLify site usernames and passwords and downloads the models with them; modelpnt never handles a password, so you would stage `SMPL_NEUTRAL.pkl` yourself, and what else the script's "auxiliary SMPL-related data" archive supplies was not read.

**What it would produce.** `wham_output.pkl`: SMPL pose, shape and translation per frame. Upstream has no BVH or FBX export.

**Unverified.** Every Drive file's digest. The auxiliary archive's contents and terms. Whether the pinned commit runs on a newer torch. Memory, install time, run time.

## Run

It does not run. `modelpnt --recipe recipes/wham/recipe.ini colab run ...` prints the plan, and a confirmed run stops with "not implemented" before it installs or writes anything. See [rigging and motion recipes](../../docs/cloud-art.md#rigging-and-motion-recipes).

Tests: `python -B -m unittest discover -s recipes/wham`

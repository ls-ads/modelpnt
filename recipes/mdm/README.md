# mdm

MDM, the Human Motion Diffusion Model (ICLR 2023), turns text into humanoid motion as joint positions. This recipe is **a description only: `run.py` refuses**. Use [momask](../momask/README.md) for text-to-motion: it writes BVH and needs no SMPL files. The facts come from upstream's README, `environment.yml`, `prepare/` scripts and `utils/config.py` at the pinned commit, read on 2026-12-18.

| | |
| --- | --- |
| Inputs | `prompt.txt`, `body_models/smpl/SMPL_NEUTRAL.pkl` (your own registered download) |
| Outputs | `motion-joints.npy`, `validation.json`, `result.json` |
| GPU | `min_vram_gb = 8` (a guard: upstream gives no figure) |
| Code | `github.com/GuyTevet/motion-diffusion-model` at `ef8edce6a53c6ab19e53b4d4dcf15bc0bc60a778` |
| Weights | Google Drive, e.g. `humanml-encoder-512-50steps`, id `1cfadR1eZ116TIdXK7qDX1RugAerEiJXr` from upstream's README; no revision, no digest |
| Environment | Upstream: Python 3.7.13, PyTorch 1.7.1 for CUDA 11.0, spaCy, OpenAI's CLIP package, `smplx`, `chumpy` |

**Licence.** MIT for the code. Upstream says its dependencies (it names CLIP, SMPL, SMPL-X and PyTorch3D) and datasets carry their own licences. SMPL is licensed by Max Planck for non-commercial use only and may not be passed on. The weights were trained on HumanML3D, which is built from AMASS motion capture; AMASS's terms were not read. Hence `owner-accepted`.

**Why it refuses.** Upstream's environment is Python 3.7 with torch 1.7.1, which predates current images. Its setup takes SMPL files from a Google Drive archive that is not the Max Planck site; this project will not fetch that, and which of the archive's auxiliary files a run needs beyond your own `SMPL_NEUTRAL.pkl` was not established. Sampling from text also loads statistics and split files from a copy of the HumanML3D repository. Until someone establishes what the pinned commit runs without, the stages cannot be written credibly.

**What it would produce.** `results.npy`: joint positions for the 22-joint HumanML3D skeleton at 20 frames a second, plus a stick-figure video. A separate SMPLify pass writes SMPL parameters and per-frame meshes. Upstream has no BVH or FBX export.

**Unverified.** The weights' digest. HumanML3D's commit and AMASS's terms. Whether the pinned commit runs on a newer torch. Memory, install time, run time.

## Run

It does not run. `modelpnt --recipe recipes/mdm/recipe.ini colab run ...` prints the plan, and a confirmed run stops with "not implemented" before it installs or writes anything. See [rigging and motion recipes](../../docs/cloud-art.md#rigging-and-motion-recipes).

Tests: `python -B -m unittest discover -s recipes/mdm`

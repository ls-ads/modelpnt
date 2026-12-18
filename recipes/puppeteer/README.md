# puppeteer

Puppeteer (NeurIPS 2025, `Seed3D/Puppeteer`) rigs a 3D object and then animates the rig by optimising it against a guidance video. This recipe is **a description only: `run.py` refuses**. Use [unirig](../unirig/README.md) or [skintokens](../skintokens/README.md) to rig a mesh. The facts come from upstream's README, `demo_rigging.sh` and folder READMEs at the pinned commit and the Hugging Face file list, read on 2026-12-18.

| | |
| --- | --- |
| Inputs | `mesh.glb` (upstream reads OBJ; a run would convert) |
| Outputs | `rigged.fbx`, `validation.json`, `result.json` |
| GPU | `min_vram_gb = 24` (a guard: upstream gives no figure) |
| Code | `github.com/Seed3D/Puppeteer` at `1c0f9fc6ad209667a0ec5ceac9b59964938a8b51` |
| Weights | `Seed3D/Puppeteer` at `d83b1b73cd2e1507968d3eade2d6314082c82763`: three skeleton checkpoints of 4.4 GB and three skinning checkpoints of 1.7 to 2.2 GB |
| Environment | Upstream: Python 3.10.13, torch 2.1.1 (cu118), flash-attn 2.6.3, torch-scatter, PyTorch3D, xformers 0.0.23; `bpy==4.2.0` for FBX export |

**Licence.** Puppeteer's code and weights are Apache-2.0. It cannot run without two third-party checkpoints: Michelangelo's (`Maikou/Michelangelo`, model card LGPL-3.0, code repository GPL-3.0) for the skeleton stage, and NVIDIA's PartField (`mikaelaangel/partfield-ckpt`, no licence on the card; the PartField repository's licence is not a standard open-source one and was not read) for the skinning stage. Hence `owner-accepted`, with that sentence as the restriction.

**Why it refuses.** Rigging is two programs in two folders (`skeleton/demo.py`, then `skinning/main.py` under `torchrun`), each with its own checkpoints, forked submodules and one of the third-party weights above. It reads OBJ, writes a text rig, and a third script turns that into FBX with Blender. The animation half needs a video of the object moving, which upstream expects from a video generation model. None of that has been run here, and stages written from the README alone would only look like upstream.

**Unverified.** PartField's licence. The submodule forks' commits and licences. Which video model the animation half expects, and its terms. Memory, install time, run time.

## Run

It does not run. `modelpnt --recipe recipes/puppeteer/recipe.ini colab run ...` prints the plan, and a confirmed run stops with "not implemented" before it installs or writes anything. See [rigging and motion recipes](../../docs/cloud-art.md#rigging-and-motion-recipes).

Tests: `python -B -m unittest discover -s recipes/puppeteer`

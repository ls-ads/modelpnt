# gvhmr

GVHMR (SIGGRAPH Asia 2024) recovers one person's motion from one video, in world coordinates: `video.mp4` in, `motion.pt` out, holding SMPL-X pose, shape and translation per frame. It needs the SMPL-X and SMPL body models, which only you can obtain. A `kind = batch` recipe, `owner-accepted`. **Not yet run**: the facts come from upstream's README, `docs/INSTALL.md`, `tools/demo/demo.py`, `requirements.txt` and `LICENSE` at the pinned commit, read on 2026-12-18.

| | |
| --- | --- |
| Entry | `run.py`, with `stages.py`, `batch.py`, `py_env.py` and `anim.py` from `../batch_common` |
| Inputs | `video.mp4`, `body_models/smplx/SMPLX_NEUTRAL.npz`, `body_models/smpl/SMPL_NEUTRAL.pkl` |
| Outputs | `motion.pt`, `validation.json`, `result.json` |
| GPU | `min_vram_gb = 24` (a guard: upstream gives no figure); tries A100, L4 |
| Code | `github.com/zju3dv/GVHMR` at `07baa88d928103957f43689edb19abf5a8fba2f5` |
| Weights | A Google Drive folder, id `1eebJ13FUEXrKBawHpJroW0sNSxLjh9xD` from upstream's install notes: GVHMR, HMR2, ViTPose-H and YOLOv8x checkpoints; no revision, digests recorded per run |
| Environment | Python 3.10, torch 2.3.0 (cu121), upstream's `requirements.txt` including its PyTorch3D wheel |

**Licence.** Two, and both restrict.

- GVHMR's code and weights are under the GVHMR Project Registration License 1.0. Research, education and personal use need no registration. Use in an organisation's project, or in any commercial project, requires registering the project with the authors' form before work begins; a complete submission authorises eligible use with no fee. Non-commercial projects are eligible. For commercial projects the authors license only uses whose main purpose is health, activity or quality of life, and say they do not currently license general motion capture services or animation production for entertainment.
- SMPL and SMPL-X are licensed by Max Planck for non-commercial scientific research, education and artistic projects. Commercial use needs a licence from Meshcapade. The files may not be copied or passed to anyone else.

The owner has accepted these: the recipe is `owner-accepted`. Whether to register this project under the first is the owner's decision; nothing here does it.

**The body models are yours.** Register at `smpl.is.tue.mpg.de` and `smpl-x.is.tue.mpg.de`, download the neutral models, and stage them as the two inputs above. modelpnt never downloads them, has no `[fetch]` line for them and writes them to no output. A run without one stops with these instructions. `motion.pt` holds pose parameters, not the body model.

**Your video stays yours.** It is an input like any other. The overlay videos upstream renders from it are left on the runtime and not kept.

**No game-ready animation yet.** Upstream has no BVH or FBX export. `motion.pt` is `smpl_params_global` (and the camera-space equivalent): turning that into an animation on your character's skeleton is a separate retargeting step outside this recipe.

**Unverified.** That gdown lays the Drive folder out as upstream draws it. The licence of each third-party checkpoint file in that folder (their repositories are MIT, Apache-2.0 and, for Ultralytics YOLOv8, AGPL-3.0). Install time, run time, peak memory. None of these stops the run: with the two body-model files staged it starts.

## Run

```sh
R=recipes/gvhmr/recipe.ini
modelpnt --recipe "$R" colab run --project PROJECT --detach --max-run-s 7200 \
  --bucket BUCKET --prefix anim/gvhmr-01
```

That prints the plan. Add `--yes` to spend, poll with `modelpnt colab show`, and stop the runtime yourself with `modelpnt colab stop`: see [the GPU queue](../../docs/gpu-queue.md) and [rigging and motion recipes](../../docs/cloud-art.md#rigging-and-motion-recipes). As shipped the run starts once the two body-model files are staged.

Tests: `python -B -m unittest discover -s recipes/gvhmr`

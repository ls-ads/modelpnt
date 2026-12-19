# momask

MoMask (CVPR 2024) turns one line of English into one humanoid motion: `prompt.txt` in, `motion.bvh` and `motion-joints.npy` out, on the 22-joint HumanML3D skeleton at 20 frames a second. Small and fast; upstream's hosted demo runs on a CPU. A `kind = batch` recipe, `owner-accepted`. **Not yet run**: the facts come from upstream's README, `prepare/download_models.sh`, `gen_t2m.py` and `requirements.txt` at the pinned commit, read on 2026-12-18.

| | |
| --- | --- |
| Entry | `run.py`, with `stages.py`, `batch.py`, `py_env.py` and `anim.py` from `../batch_common` |
| Inputs | `prompt.txt`: one line, at most 400 characters, no `#` |
| Outputs | `motion.bvh`, `motion-joints.npy` (frames x 22 x 3), `validation.json`, `result.json` |
| GPU | `min_vram_gb = 8` (a guard: upstream gives no figure); tries L4, A100 |
| Code | `github.com/EricGuo5513/momask-codes` at `94a6636c9c463b7a9414c3401a6f1b67e6c51824` |
| Weights | `humanml3d_models.zip` on Google Drive, id `1vXS7SHJBgWPt59wupQ5UUzhFObrnGkQ0` from upstream's script; no revision, digest not yet observed |
| Environment | Python 3.9, torch 1.12.0 (cu113), the packages inference imports at upstream's pins, OpenAI's CLIP at `d05afc4` |

**Licence.** MIT for the code. Upstream states no separate licence for the weights and says the datasets it uses carry their own. The weights were trained on HumanML3D, which is built from AMASS motion capture; AMASS's terms were not read for this recipe. The owner has accepted that: the recipe is `owner-accepted`, and that sentence travels in every `result.json`.

**Gates.** None, and no SMPL files: the BVH comes from joint positions by upstream's own converter.

**The prompt.** Stage a `prompt.txt` holding one line of English. It is hashed into the run's key like any input and written nowhere else. `frames = NA` lets the model's length estimator decide; a number from 40 to 196 fixes it. `foot_ik = true` keeps upstream's foot-IK version of the BVH instead, which upstream says sometimes fails.

**Retargeting.** The BVH imports into Blender. Upstream retargets to Mixamo characters with the Keemap add-on and reports larger foot error with Rokoko.

**One live run, not yet a pass.** On RunPod the install stage failed: upstream's `requirements.txt` lists `chumpy`, whose `setup.py` imports pip and cannot build in an isolated build. Nothing in upstream's repository imports chumpy, and the file also pins matplotlib 3.1.3, which has no wheel past Python 3.8. So the recipe no longer installs that file. It installs what `gen_t2m.py` imports (CLIP, numpy 1.21.5, einops 0.6.1, ftfy 6.1.1, Pillow 9.2.0, scipy, tqdm) on Python 3.9, with matplotlib 3.3.4, the last release with a wheel there before the 3.5 change that breaks upstream's plotting code. The install stage then imports `gen_t2m` in the new environment, so a missing package fails there. A second run installed, fetched the weights and stopped as CUDA started: torch 1.12 refuses the `expandable_segments` allocator option the shared entry script sets, so this recipe now removes it for its own stages. Generation itself has not run.

**Unverified.** The archive's digest: Drive publishes none, so the first run records what it downloaded and the pin is filled in afterwards. That torch 1.12.0 for CUDA 11.3 runs on the card a run gets. That matplotlib 3.3.4 draws upstream's stick figures as 3.1.3 did, and that gdown 5.2.0 fetches the Drive file. That the image has `ffmpeg`, which upstream's script needs for the stick-figure videos it also renders. Install time, run time, peak memory. None of these stops the run: as shipped it starts.

## Run

```sh
R=recipes/momask/recipe.ini
modelpnt --recipe "$R" colab run --project PROJECT --detach --max-run-s 7200 \
  --bucket BUCKET --prefix anim/momask-01
```

That prints the plan. Add `--yes` to spend, poll with `modelpnt colab show`, and stop the runtime yourself with `modelpnt colab stop`: see [the GPU queue](../../docs/gpu-queue.md) and [rigging and motion recipes](../../docs/cloud-art.md#rigging-and-motion-recipes). As shipped the run starts: every pin it needs is set.

Tests: `python -B -m unittest discover -s recipes/momask`

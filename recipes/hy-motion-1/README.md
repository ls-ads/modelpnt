# hy-motion-1

HY-Motion 1.0 (`tencent/HY-Motion-1.0`) turns one line of English into one humanoid skeletal animation: `prompt.txt` in, `motion.fbx` out, at 30 frames a second on upstream's own humanoid template. A `kind = batch` recipe, `owner-accepted`. **Passed on RunPod** (A40, 2026-12-19, batch `b-ca076cf2a4a4`): install 2.6 min, generate 35 s, a 16.8 MB FBX, 23.6 GB peak by nvidia-smi; see [`verified.ini`](../verified.ini). The other facts come from upstream's README, `ckpts/README.md`, `local_infer.py` and licence at the pinned commit and the Hugging Face file list, read on 2026-12-18.

| | |
| --- | --- |
| Entry | `run.py`, with `stages.py`, `batch.py`, `py_env.py` and `anim.py` from `../batch_common` |
| Inputs | `prompt.txt`: one line, at most 400 characters, no `#` |
| Outputs | `motion.fbx`, `validation.json`, `result.json` |
| GPU | `min_vram_gb = 26` (upstream: 26 GB standard, 24 GB Lite); A100 |
| Code | `github.com/Tencent-Hunyuan/HY-Motion-1.0` at `c71ea6c694d8f221c742ff435d9447fa88f91707` |
| Weights | `tencent/HY-Motion-1.0` at `620dd559f8d964aac2f82f1204fe6a35ad8ad14d`: `HY-Motion-1.0/latest.ckpt` (4.2 GB) or `HY-Motion-1.0-Lite/latest.ckpt` (1.8 GB), held to its SHA-256 |
| Text encoders | `openai/clip-vit-large-patch14` at `32bd6428…` (1.7 GB) and `Qwen/Qwen3-8B` at `b968826d…` (16 GB, Apache-2.0) |
| Environment | Python 3.10 (this recipe's choice), torch 2.5.1, upstream's `requirements.txt`, `fbxsdkpy` for the FBX |

**Licence.** The Tencent HY-Motion 1.0 Community License. It does not apply in the European Union, the United Kingdom or South Korea; it forbids using the model or its outputs to improve any other AI model; and anyone above one million monthly active users needs a separate licence from Tencent. Tencent claims no rights in outputs. The owner has accepted the restrictions, so the recipe is `owner-accepted`. The territory is not something acceptance covers: the run refuses until `eligible_territory = confirmed` is written in the recipe, and that is only true if you and the runtime are outside those places.

**Gates.** None. Everything is public and fetched by the run itself, without a token, at pinned revisions.

**The prompt.** Stage a `prompt.txt` holding one line of English describing the motion of one person's limbs and torso. Upstream does not support animals, emotions, clothing, scenes, several people, or loops. The text is hashed into the run's key like any input and written nowhere else: not the ledger, not `result.json`, not a command line. `frames` sets the length (150 is five seconds). Upstream's LLM prompt rewriter and duration estimator are off: they are a third model of about 61 GB.

**No SMPL files.** The skeleton is upstream's own template, shipped in its repository as Git LFS files. The FBX is the official path to a retargetable animation.

**git-lfs.** The runpod/pytorch image has none: the install stage installs it with apt, checks the code out with LFS smudging off, then runs `git lfs pull`.

**Unverified.** That `fbxsdkpy` imports on another image; without it upstream writes no file and the run fails. The environment's `diffusers` does not import (huggingface_hub too new for it); inference never imports it. Upstream draws its seeds at random, so a run is not reproducible. The FBX is checked by header and size only: no reader here opens it. The CLIP model card states no licence field. Install time, run time, peak memory.

## Run

```sh
R=recipes/hy-motion-1/recipe.ini
modelpnt --recipe "$R" colab run --project PROJECT --detach --max-run-s 7200 \
  --bucket BUCKET --prefix anim/hy-motion-1-01
```

That prints the plan. Add `--yes` to spend, poll with `modelpnt colab show`, and stop the runtime yourself with `modelpnt colab stop`: see [the GPU queue](../../docs/gpu-queue.md) and [rigging and motion recipes](../../docs/cloud-art.md#rigging-and-motion-recipes). As shipped the run refuses to start until the territory is confirmed.

Tests: `python -B -m unittest discover -s recipes/hy-motion-1`

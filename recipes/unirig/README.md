# unirig

UniRig (`VAST-AI/UniRig`, SIGGRAPH 2025) rigs a static mesh: `mesh.glb` in, `rigged.glb` out with a predicted skeleton and per-vertex skin weights. It handles humanoids, animals and objects. A `kind = batch` recipe, `releasable`. **Not yet run**: the facts come from upstream's README, its scripts at the pinned commit and the Hugging Face file list, read on 2026-12-18.

| | |
| --- | --- |
| Entry | `run.py`, with `stages.py`, `batch.py`, `py_env.py` and `anim.py` from `../batch_common` |
| Inputs | `mesh.glb`, your own static mesh |
| Outputs | `rigged.glb`, `validation.json`, `result.json` |
| GPU | `min_vram_gb = 8` (upstream's figure); tries L4, A100 |
| Code | `github.com/VAST-AI-Research/UniRig` at `6793c6640ff01c8fb389f3993434124bb43d2933` |
| Weights | `VAST-AI/UniRig` at `36842e2b5947e9e60f89275b83208c8e74071c63`: `skeleton/articulation-xl_quantization_256/model.ckpt` (1.4 GB) and `skin/articulation-xl/model.ckpt` (4.4 GB), each held to its SHA-256 |
| Environment | Python 3.11, torch 2.6.0 (cu124), the prebuilt flash-attn 2.7.3 wheel, `spconv-cu124`, `torch_scatter`, `torch_cluster`, `bpy==4.2` |

**Licence.** MIT for the code and for the weights. No restriction on outputs was found. `bpy` (Blender as a module, GPL) is a tool the run uses, not part of the output. The released checkpoints were trained on Articulation-XL2.0; that dataset's terms were not read.

**Gates.** None. The weights are public and are fetched by the run itself, without a token, at the pinned revision. `facebook/opt-350m` is read for its `config.json` only.

**What it runs.** Upstream's three scripts in order: `generate_skeleton.sh` (mesh to `skeleton.fbx`), `generate_skin.sh` (skeleton to `skin.fbx`), `merge.sh` (skin onto your mesh, to `rigged.glb`). Upstream warns that skinning degrades when the predicted skeleton is wrong, and recommends fixing the skeleton by hand first; this recipe does not stop between the two. Change `seed` for a different skeleton. The run then reads the GLB back and refuses it unless it has joints and a mesh weighted to them.

**Unverified.** The digest of the flash-attn wheel (recorded on first run). That upstream finds the pinned weights in the run's offline cache. System libraries for `bpy`, `open3d` and `pyrender`. Everything `requirements.txt` leaves unpinned. Install time, run time, peak memory. None of these stops the run: as shipped it starts.

## Run

```sh
R=recipes/unirig/recipe.ini
modelpnt --recipe "$R" colab run --project PROJECT --detach --max-run-s 7200 \
  --bucket BUCKET --prefix anim/unirig-01
```

That prints the plan. Add `--yes` to spend, poll with `modelpnt colab show`, and stop the runtime yourself with `modelpnt colab stop`: see [the GPU queue](../../docs/gpu-queue.md) and [rigging and motion recipes](../../docs/cloud-art.md#rigging-and-motion-recipes). As shipped the run starts: every pin it needs is set.

Tests: `python -B -m unittest discover -s recipes/unirig`

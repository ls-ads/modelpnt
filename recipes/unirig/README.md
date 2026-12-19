# unirig

UniRig (`VAST-AI/UniRig`, SIGGRAPH 2025) rigs a static mesh: `mesh.glb` in, `rigged.glb` out with a predicted skeleton and per-vertex skin weights. It handles humanoids, animals and objects. A `kind = batch` recipe, `releasable`. **Not yet run**: the facts come from upstream's README, its scripts at the pinned commit and the Hugging Face file list, read on 2026-12-18.

| | |
| --- | --- |
| Entry | `run.py`, with `stages.py`, `batch.py`, `py_env.py`, `anim.py` and `many.py` from `../batch_common` |
| Inputs | `mesh.glb`, your own static mesh, or `meshes.tar` of many (below) |
| Outputs | `rigged.glb`, `validation.json`, `result.json` |
| GPU | `min_vram_gb = 8` (upstream's figure); tries L4, A100. On RunPod, cards up to CUDA compute capability 9.0 only (`max_cuda_capability`): torch 2.6.0 for CUDA 12.4 has no kernels for an RTX 50 or RTX PRO Blackwell card, and modelpnt places no run on one |
| Code | `github.com/VAST-AI-Research/UniRig` at `6793c6640ff01c8fb389f3993434124bb43d2933` |
| Weights | `VAST-AI/UniRig` at `36842e2b5947e9e60f89275b83208c8e74071c63`: `skeleton/articulation-xl_quantization_256/model.ckpt` (1.4 GB) and `skin/articulation-xl/model.ckpt` (4.4 GB), each held to its SHA-256 |
| Environment | Python 3.11, torch 2.6.0 (cu124), the prebuilt flash-attn 2.7.3 wheel, `spconv-cu124`, `torch_scatter`, `torch_cluster`, `bpy==4.2` |

**Licence.** MIT for the code and for the weights. No restriction on outputs was found. `bpy` (Blender as a module, GPL) is a tool the run uses, not part of the output. The released checkpoints were trained on Articulation-XL2.0; that dataset's terms were not read.

**Gates.** None. The weights are public and are fetched by the run itself, without a token, at the pinned revision. `facebook/opt-350m` is read for its `config.json` only.

**What it runs.** Upstream's three scripts in order: `generate_skeleton.sh` (mesh to `skeleton.fbx`), `generate_skin.sh` (skeleton to `skin.fbx`), `merge.sh` (skin onto your mesh, to `rigged.glb`). Upstream warns that skinning degrades when the predicted skeleton is wrong, and recommends fixing the skeleton by hand first; this recipe does not stop between the two. Change `seed` for a different skeleton. The run then reads the GLB back and refuses it unless it has joints and a mesh weighted to them.

**One live run, not yet a pass.** On RunPod (RTX 3070, `runpod/pytorch` cu128 image) install and weights passed and the skeleton step wrote its FBX. The skin step then failed on torch 2.6 refusing to unpickle the checkpoint's `box.Box` configuration, and the merge step on `libEGL.so.1` missing for `open3d`. Since then: the install stage looks for the system libraries, installs the missing ones with `apt-get` (it needs root) and fails in one line if it cannot; generate hashes both checkpoints against their pins again and only then lets upstream unpickle them in full (torch's `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD`, for that stage's processes only); and each step is held to the file it must write, because upstream's scripts exit 0 whatever happened. Those fixes have not run.

**Unverified.** The digest of the flash-attn wheel (recorded on first run). Everything `requirements.txt` leaves unpinned. Install time, run time, peak memory. None of these stops the run: as shipped it starts.

## Many meshes in one run

Stage `meshes.tar` in place of `mesh.glb` and one run rigs every mesh in it. The archive holds `NAME.glb` files at its top, 1 to 64 of them; it is what `trellis2-512`'s many-items form writes as `out/meshes.tar`, and `pipeline run --many` copies it here. The call is the same as for one mesh: the form follows from which input the prefix holds, and a prefix with both is refused.

- The install and the two checkpoints' download are paid once.
- Each mesh gets `out/items/NAME/` with `rigged.glb`, `validation.json` and its own `result.json` (state, seconds, the three commands' timings, peak memory, the licence, every revision).
- A mesh upstream cannot rig is recorded as `failed` with its reason and the next one runs. One that could not finish before the run's hard stop is `not started`. One the step before did not finish is `not supplied`.
- The run's `result.json` lists every item under `items` and says `result`: `passed`, `partial` or `failed`. A `partial` run still ends `finished`.
- `out/rigs.tar` holds the finished rigs as `NAME.glb` with `items.json`.
- A rerun of the prefix rigs only the meshes that are not proven finished.

What it does not save: upstream's three commands are three processes for each mesh, so the skeleton and skin checkpoints are read from disk again for every item. Upstream's own directory mode would load each once, and is not used, because there one mesh it cannot handle ends the batch.

**One live run.** The four meshes of `trellis2-512`'s live many-items run, copied here by `pipeline run --many`, on a RunPod RTX 2000 Ada, 2026-12-19. Install 250 s and weights 13 s, once. Three meshes were rigged, in 87, 81 and 91 s (25 joints on the four-legged one); peak GPU memory 4.4 GB. The fourth, a mushroom shape with no limbs, failed in upstream's skin step after 74 s (`index 3 is out of bounds for axis 1 with size 3`), was recorded as `failed`, and the run went on: its `result` is `partial`, and `rigs.tar` holds the three. An item takes as long as a single run's generation does; what is saved is the machine, the install and the weights for every item after the first.

See [many items in one run](../../docs/cloud-art.md#many-items-in-one-run).

## Run

```sh
R=recipes/unirig/recipe.ini
modelpnt --recipe "$R" colab run --project PROJECT --detach --max-run-s 7200 \
  --bucket BUCKET --prefix anim/unirig-01
```

That prints the plan. Add `--yes` to spend, poll with `modelpnt colab show`, and stop the runtime yourself with `modelpnt colab stop`: see [the GPU queue](../../docs/gpu-queue.md) and [rigging and motion recipes](../../docs/cloud-art.md#rigging-and-motion-recipes). As shipped the run starts: every pin it needs is set.

Tests: `python -B -m unittest discover -s recipes/unirig`

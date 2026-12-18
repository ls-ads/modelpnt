# blip-3d

BLIP-3D (`weikaih/BLIP-3D`) turns one image into one PBR-textured GLB. Upstream also takes text or two to four views; this recipe gives it one image. A `kind = batch` recipe for a Colab GPU, `owner-accepted`. **Not yet run**: every fact here comes from the model card.

| | |
| --- | --- |
| Entry | `run.py`, with `../batch_common/stages.py` and `../batch_common/batch.py` |
| Inputs | `source.png`, `dino.tar` |
| Outputs | `candidate.glb`, `validation.json`, `preview-030.png`, `preview-210.png`, `result.json` |
| GPU | `min_vram_gb = 24`; tries A100 |
| Weights | `weikaih/BLIP-3D` at `c91f200ef4623486a25b8c7d0863e6f6802bb234` |

**Licence.** The weights are CC BY-NC 4.0 and nvdiffrast is under an NVIDIA non-commercial source licence: non-commercial use only. The owner has accepted that: the recipe is `owner-accepted`.

**Gates.** DINOv3 is gated and needed, but the model card does not say which DINOv3 repository, so `gated` is empty until `dino_repo` is known. Request access on that repository's page under [huggingface.co/facebook](https://huggingface.co/facebook) and stage your copy as `dino.tar`.

**Unverified.** A long list. The upstream commit (`code`), the DINOv3 repository and commit, and the names of `tools/infer.py`'s image and output options, which the model card elides: the run refuses until all are pinned. Memory: no figure (the authors ran on an H200), 24 GB is a guard. The versions of nvdiffrast, o_voxel, cumesh, flex_gemm, spconv and flash-attn. Install time, run time, peak memory.

## Run

```sh
R=recipes/blip-3d/recipe.ini
modelpnt --recipe "$R" colab run --project PROJECT --detach --max-run-s 7200 \
  --bucket BUCKET --prefix art/blip-3d-01
```

That prints the plan. Add `--yes` to spend, poll with `modelpnt colab show`, and stop the runtime yourself with `modelpnt colab stop`: see [the GPU queue](../../docs/gpu-queue.md) and [image-to-3D batch recipes](../../docs/cloud-art.md). As shipped the run refuses to start, before it installs or writes anything, and names the pins it is waiting for.

Tests: `python -B -m unittest discover -s recipes/blip-3d`

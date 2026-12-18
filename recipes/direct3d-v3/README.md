# direct3d-v3

Direct3D-V3 (`wushuang98/Direct3D-V3`, or with `variant = V3-1.1` the 22-block retrain `wushuang98/Direct3D-V3-1.1`) turns one image into one untextured GLB. A `kind = batch` recipe for a Colab GPU, `releasable`. **Not yet run**: every fact here comes from the model card.

| | |
| --- | --- |
| Entry | `run.py`, with `../batch_common/stages.py` and `../batch_common/batch.py` |
| Inputs | `source.png`, `dino.tar` |
| Outputs | `candidate.glb`, `validation.json`, `preview-030.png`, `preview-210.png`, `result.json` |
| GPU | `min_vram_gb = 24`; tries A100, L4 |
| Weights | `wushuang98/Direct3D-V3` at `eb07ea6f671a7424d365b41ca0119cb981c158b3` |

**Licence.** The weights and VecShape are MIT and DINOv3's licence allows commercial use with its notice, so the recipe is `releasable` as shipped. That rests on `enhance = false`, which passes upstream's `--no-enhance`. The enhance step uses Qwen-Image-2.1-Turbo under a non-commercial licence: set `enhance = true` and `result.json` records the run as `owner-accepted` with that restriction, whatever the recipe file says. `Comfy-Org/Direct3D-v3` is a ComfyUI packaging of the same two sets of weights (with DINOv3 ViT-H bundled under the DINOv3 licence); it is a variant of this recipe, not a recipe of its own.

**Gates.** Request [`facebook/dinov3-vith16plus-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m) and stage your copy of the snapshot as one tar, `dino.tar`.

**Unverified.** The upstream commit (`code`), the DINOv3 commit (`dino`), and the repositories and commits of VecShape and BiRefNet, which the card names without either: the run refuses until all are pinned. For `variant = V3-1.1`, the name of `infer.py`'s option that selects the weights. For `enhance = true`, the Qwen-Image-2.1-Turbo repository and commit. Memory: no figure, 24 GB is a guard. Where `infer.py` writes its GLB (the run takes the one new `.glb` in the checkout). The native builds (voxelization, fill_holes, flash-attn). Install time, run time, peak memory.

## Run

```sh
R=recipes/direct3d-v3/recipe.ini
modelpnt --recipe "$R" colab run --project PROJECT --detach --max-run-s 7200 \
  --bucket BUCKET --prefix art/direct3d-v3-01
```

That prints the plan. Add `--yes` to spend, poll with `modelpnt colab show`, and stop the runtime yourself with `modelpnt colab stop`: see [the GPU queue](../../docs/gpu-queue.md) and [image-to-3D batch recipes](../../docs/cloud-art.md). As shipped the run refuses to start, before it installs or writes anything, and names the pins it is waiting for.

Tests: `python -B -m unittest discover -s recipes/direct3d-v3`

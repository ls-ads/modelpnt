# pixal3d

Pixal3D (`TencentARC/Pixal3D`, a TRELLIS.2 backbone) turns one image into one PBR-textured GLB. A `kind = batch` recipe for a Colab GPU, `owner-accepted`. **Not yet run**: every fact here comes from the model card.

| | |
| --- | --- |
| Entry | `run.py`, with `../batch_common/stages.py`, `../batch_common/batch.py`, `../batch_common/pinned_env.py` and `../batch_common/trellis_env.py` |
| Inputs | `source.png`, `dino/config.json`, `dino/preprocessor_config.json`, `dino/model.safetensors` |
| Outputs | `candidate.glb`, `validation.json`, `preview-030.png`, `preview-210.png`, `result.json` |
| GPU | `min_vram_gb = 24`; tries A100, L4 |
| Weights | `TencentARC/Pixal3D` at `b0cb2e1b794cab9aa0ac38a95d794a4d9337437f` |

**Licence.** The weights are MIT. The recipe is `owner-accepted`, not releasable: the TRELLIS.2 environment it inherits installs nvdiffrast and nvdiffrec under NVIDIA non-commercial source licences, upstream's background model `briaai/RMBG-2.0` is CC BY-NC 4.0, and the model card disallows download from the European Union. The default `background = alpha-only` takes an RGBA cutout and never fetches RMBG-2.0. The script refuses to start until `eligible_territory = confirmed`: write it only if you and the runtime are outside the European Union.

**Gates.** Request [`facebook/dinov3-vitl16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) with the account whose key modelpnt uses. The recipe's `[fetch]` section pins `dino/config.json`, `dino/preprocessor_config.json` and `dino/model.safetensors`, the same snapshot `trellis2-512` uses, and modelpnt downloads them on your machine and stages them in the bucket before the run: see [Storage](../../docs/cloud-art.md#storage). [`briaai/RMBG-2.0`](https://huggingface.co/briaai/RMBG-2.0) is listed because upstream defaults to it; this recipe cannot fetch a gated background model.

**Environment.** The install stage builds the same isolated environment as `trellis2-512` (Python 3.10, torch 2.6.0 from cu124, the prebuilt flash-attn 2.7.3 wheel, a CUDA 12.4 toolkit for the native extensions), then adds natten; later stages run on its interpreter. See [trellis2-512](../trellis2-512/README.md) for what it does, what `result.json` records and the wheel hash that must be pinned after the first successful run.

**Unverified.** The upstream commit (`code`): the run refuses until it is pinned. Memory: the card gives no figure, and 24 GB is TRELLIS.2's, used as a guard. That the TRELLIS.2 pins borrowed from `trellis2-512` plus natten 0.21.0 are all Pixal3D needs. That `inference.py` finds the pinned weights and DINOv3 in the run's offline cache, and that it skips its background model for an RGBA cutout. Install time, run time, peak memory.

## Run

```sh
R=recipes/pixal3d/recipe.ini
modelpnt --recipe "$R" colab run --project PROJECT --detach --max-run-s 7200 \
  --bucket BUCKET --prefix art/pixal3d-01
```

That prints the plan. Add `--yes` to spend, poll with `modelpnt colab show`, and stop the runtime yourself with `modelpnt colab stop`: see [the GPU queue](../../docs/gpu-queue.md) and [image-to-3D batch recipes](../../docs/cloud-art.md). As shipped the run refuses to start, before it installs or writes anything, and names the pins it is waiting for.

Tests: `python -B -m unittest discover -s recipes/pixal3d`

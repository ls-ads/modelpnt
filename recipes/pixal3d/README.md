# pixal3d

Pixal3D (`TencentARC/Pixal3D`, a TRELLIS.2 backbone) turns one image into one PBR-textured GLB. A `kind = batch` recipe, `owner-accepted`. **Passed on RunPod** (RTX A5000, 2026-12-19, batch `b-32cdfb274e60`): install 31 min, inference 660 s at `resolution = 1024` with `low_vram`, a 34.6 MB GLB of 956,252 faces, 15.3 GB peak; see [`verified.ini`](../verified.ini). The pins were read from GitHub and Hugging Face on 2026-12-19.

| | |
| --- | --- |
| Entry | `run.py`, with `../batch_common/stages.py`, `../batch_common/batch.py`, `../batch_common/pinned_env.py` and `../batch_common/trellis_env.py` |
| Inputs | `source.png`, `dino/config.json`, `dino/preprocessor_config.json`, `dino/model.safetensors` |
| Outputs | `candidate.glb`, `validation.json`, `preview-030.png`, `preview-210.png`, `result.json` |
| GPU | `min_vram_gb = 24`; 15.3 GB measured with the defaults |
| Weights | `TencentARC/Pixal3D` at `b0cb2e1b794cab9aa0ac38a95d794a4d9337437f` |

**Licence.** The weights are MIT. The recipe is `owner-accepted`, not releasable: the TRELLIS.2 environment it inherits installs nvdiffrast and nvdiffrec under NVIDIA non-commercial source licences, upstream's background model `briaai/RMBG-2.0` is CC BY-NC 4.0, the MoGe-2 camera model's weights are CC BY-NC-SA 4.0, and the model card disallows download from the European Union. The default `background = alpha-only` takes an RGBA cutout and never fetches RMBG-2.0. The script refuses to start until `eligible_territory = confirmed`: write it only if you and the runtime are outside the European Union.

**Gates.** Request [`facebook/dinov3-vitl16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) with the account whose key modelpnt uses. The recipe's `[fetch]` section pins `dino/config.json`, `dino/preprocessor_config.json` and `dino/model.safetensors`, the same snapshot `trellis2-512` uses, and modelpnt downloads them on your machine and stages them in the bucket before the run: see [Storage](../../docs/cloud-art.md#storage). [`briaai/RMBG-2.0`](https://huggingface.co/briaai/RMBG-2.0) is listed because upstream defaults to it; this recipe cannot fetch a gated background model.

**Environment.** The install stage builds the same isolated environment as `trellis2-512` (Python 3.10, torch 2.6.0 from cu124, the prebuilt flash-attn 2.7.3 wheel, a CUDA 12.4 toolkit for the native extensions), with utils3d at the commit MoGe pins, then adds Pixal3D at its pinned commit, natten 0.21.0 built for the card's own compute capability, and MoGe's code without its dependency list. Later stages run on its interpreter.

**What runs.** Upstream's `inference.run_inference`, in the generate stage's own process, so that what it would fetch by name comes from this disk instead: the DINOv3 feature extractors from the staged `dino/` files (upstream names a mirror), MoGe-2's `model.pt` from `Ruicheng/moge-2-vitl` at the last revision that holds it, NAF's code at a pinned commit where `torch.hub` looks, and a `pipeline.json` whose background model is never built. Defaults: `low_vram = true` and `resolution = 1024`, upstream's own low-VRAM pairing, so a 24 GB card is enough.

**Unverified.** NAF's weights come from a GitHub release URL with no published digest; the pin is what the passing run downloaded. Upstream's `requirements.txt` is not installed. `resolution = 1536` and other cards are unmeasured.

## Run

```sh
R=recipes/pixal3d/recipe.ini
modelpnt --recipe "$R" colab run --project PROJECT --detach --max-run-s 7200 \
  --bucket BUCKET --prefix art/pixal3d-01
```

That prints the plan. Add `--yes` to spend, poll with `modelpnt colab show`, and stop the runtime yourself with `modelpnt colab stop`: see [the GPU queue](../../docs/gpu-queue.md) and [image-to-3D batch recipes](../../docs/cloud-art.md). As shipped the run refuses to start, before it installs or writes anything, until `eligible_territory = confirmed`.

Tests: `python -B -m unittest discover -s recipes/pixal3d`

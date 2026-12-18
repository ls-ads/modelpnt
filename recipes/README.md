# Recipes

Endpoint recipes (`gemma4-26b-a4b`, `qwen4-35b-a3b`), the Cloud Build and Cloud Run adapters (`zoo-cpu`, `grip-l4`) and `rust-worker` have their own READMEs. This page lists the batch recipes: `kind = batch`, run to completion on a Colab GPU with `modelpnt --recipe PATH colab run --detach`. See [image-to-3D batch recipes](../docs/cloud-art.md) for how a run works and [the GPU queue](../docs/gpu-queue.md) for who stops the runtime.

**None of these has run.** `verified` says `no` for every row. The newer rows were written from model cards alone: each `recipe.ini` marks what nobody has checked as `UNVERIFIED`, and a run refuses to start while a pin it needs is one of those. No upstream code commit is pinned except for `trellis2-512`, `hunyuan3d-21` and the four retopology rows, whose commits, weights and licence files were read upstream.

| Recipe | Model | Produces | Licence | `output_use` | Min VRAM (GB) | Smallest documented GPU | Gates | `run.py` | Verified |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [trellis2-512](trellis2-512/README.md) | `microsoft/TRELLIS.2-4B` | object-mesh | MIT; NVIDIA non-commercial deps | owner-accepted | 24 | A100 (tested upstream) | `facebook/dinov3-vitl16-pretrain-lvd1689m`, `briaai/RMBG-2.0` | inference | no |
| [hunyuan3d-21](hunyuan3d-21/README.md) | `tencent/Hunyuan3D-2.1` | object-mesh | Tencent Hunyuan 3D 2.1 Community | owner-accepted | 10 | none named (10 GB, shape) | none | inference | no |
| [pixal3d](pixal3d/README.md) | `TencentARC/Pixal3D` | object-mesh | MIT; NVIDIA non-commercial deps | owner-accepted | 24 (guard) | none named | `facebook/dinov3-vitl16-pretrain-lvd1689m`, `briaai/RMBG-2.0` | inference | no |
| [direct3d-v3](direct3d-v3/README.md) | `wushuang98/Direct3D-V3` | object-mesh | MIT | releasable | 24 (guard) | none named | `facebook/dinov3-vith16plus-pretrain-lvd1689m` | inference | no |
| [stable-fast-3d](stable-fast-3d/README.md) | `stabilityai/stable-fast-3d` | object-mesh | Stability AI Community | owner-accepted | 6 | T4 | `stabilityai/stable-fast-3d` | inference | no |
| [stable-point-aware-3d](stable-point-aware-3d/README.md) | `stabilityai/stable-point-aware-3d` | object-mesh | Stability AI Community | owner-accepted | 11 | T4 | `stabilityai/stable-point-aware-3d` | inference | no |
| [hunyuan3d-2](hunyuan3d-2/README.md) | `tencent/Hunyuan3D-2` | object-mesh | Tencent Hunyuan 3D 2.0 Community | owner-accepted | 6 | none named (6 GB, shape) | none | inference | no |
| [hi3d-refine](hi3d-refine/README.md) | `hi3d-official/Hi3Dv1.0` | refiner | Hi3D Open License 1.0 | owner-accepted | 24 (guard) | none named (not a T4) | none | inference | no |
| [meshanything](meshanything/README.md) | `Yiwen-ntu/MeshAnything` | retopology | S-Lab 1.0 (non-commercial); GPL-3.0 encoder code | owner-accepted | 7 | A6000 (tested upstream) | none | inference | no |
| [meshanything-v2](meshanything-v2/README.md) | `Yiwen-ntu/MeshAnythingV2` | retopology | S-Lab 1.0 code (non-commercial); card says MIT | owner-accepted | 8 | A6000 (tested upstream) | none | inference | no |
| [bpt](bpt/README.md) | `whaohan/bpt` | retopology | Tencent Hunyuan 3D 2.0 Community code; card says MIT | owner-accepted | 12 | none named (12 GB) | none | inference | no |
| [edgerunner](edgerunner/README.md) | none released (`NVlabs/EdgeRunner` code) | retopology | NVIDIA Source Code (non-commercial) | owner-accepted | 16 | none named (16 GB) | none | refuses | no |
| [blip-3d](blip-3d/README.md) | `weikaih/BLIP-3D` | object-mesh | CC BY-NC 4.0 | owner-accepted | 24 (guard) | none (authors ran on H200) | DINOv3 (variant unconfirmed) | inference | no |
| [flito](flito/README.md) | `apple/FLiTo` | object-mesh | Apple ML Research Model License | owner-accepted | 24 (guard) | none named (not a T4) | `briaai/RMBG-2.0` | refuses | no |
| [dust-research](dust-research/README.md) | `Sandflow/dust-research-v1-comfyui` | object-mesh | CC BY-NC 4.0 weights, Apache-2.0 code | owner-accepted | 15 | none named (15 GB, 4B int8) | none | refuses | no |
| [idol](idol/README.md) | `speridlabs/idol` | splat | Apache-2.0; needs FLUX.2-dev VAE | owner-accepted | 8 | none named (7.2 GB) | `facebook/dinov3-vith16plus-pretrain-lvd1689m`, `black-forest-labs/FLUX.2-dev` | inference | no |
| [h3-image-to-splat](h3-image-to-splat/README.md) | `tazmannner/H3-Image-to-Splat` | splat | MIT workflows; CC BY-NC dep | owner-accepted | 24 | RTX 5090 | none | refuses | no |
| [vggt](vggt/README.md) | `facebook/VGGT-1B-Commercial` | scene | VGGT License v1 | releasable | 24 (guard) | none named | `facebook/VGGT-1B-Commercial` | refuses | no |
| [lingbot-map](lingbot-map/README.md) | `robbyant/lingbot-map` | scene | Apache-2.0 | releasable | 24 (guard) | none named | none | refuses | no |
| [grog3d](grog3d/README.md) | `facebook/grog3d` | scene | FAIR Noncommercial Research | owner-accepted | 48 | none named (48 GB) | none | inference | no |
| [hairdeck](hairdeck/README.md) | `hyz317/HairDeck` | hair | Apache-2.0; VRoid template unconfirmed | owner-accepted | 24 (guard) | none named | `facebook/sam3`, `facebook/dinov3-vitl16-pretrain-lvd1689m` | inference | no |
| [mirohand](mirohand/README.md) | `miro-dynamics/MiroHand` | hands | MiroHand License 1.0 | owner-accepted | 24 (guard) | none named | none | inference | no |

Reading the table:

- `output_use`: `releasable` has no licence restriction found; `owner-accepted` has one the owner has taken on, written as one sentence in `recipe.ini` and copied into every `result.json`. Accepting a restriction does not remove it.
- Min VRAM is `min_vram_gb`, which the GPU stage enforces. `(guard)` means the model card gives no figure: 24 keeps the run off a T4 until a peak is measured, and is not a measurement. `grog3d` asks for 48 GB, more than any Colab accelerator modelpnt knows.
- Smallest documented GPU is what upstream names, not what was tried here.
- Gates are Hugging Face repositories the person must be granted. No token reaches the runtime. `trellis2-512` and `pixal3d` pin their gated DINOv3 files in a `[fetch]` section, and modelpnt downloads those on the person's machine with the person's key and stages them in the bucket. Every other recipe's gated snapshot is not pinned yet (`UNVERIFIED`), so the person stages their own approved copy as inputs, and the recipe's README says how.
- `run.py`: `inference` means the stages are written, ending in upstream's own command line or pipeline. `refuses` means the recipe is a complete description and the script stops with "not implemented", because upstream has no one-shot command that could be written credibly without reading its code.
- `retopology` rows take a mesh, not an image: `mesh.glb` is another recipe's GLB, and the result is a low-poly, untextured mesh of at most 800 (`meshanything`), 1600 (`meshanything-v2`) or about 8000 (`bpt`) faces. Their weights are public and pinned under `[fetch]`, so modelpnt stages them like the gated DINOv3 files and the runtime asks Hugging Face for nothing. `edgerunner` refuses because NVIDIA has published no checkpoint. See [chaining](../docs/cloud-art.md#chaining-a-retopology-recipe-after-an-image-to-3d-one).
- `direct3d-v3` covers both `wushuang98/Direct3D-V3` and `wushuang98/Direct3D-V3-1.1` through its `variant` param. `Comfy-Org/Direct3D-v3` is a ComfyUI packaging of the same weights and has no recipe.

## Shared code

`batch_common/stages.py` keeps a run's output folder, stage markers, GLB check, preview and `result.json`. `batch_common/batch.py` holds what the entry scripts share: the refusal while a needed pin is `UNVERIFIED`, the checkout at one commit, the run's own offline Hugging Face cache of pinned and staged snapshots, the timed upstream command and the stage order. `batch_common/pinned_env.py` builds a recipe's own Python, torch and flash-attn wheel in the run's folder when upstream needs older ones than the Colab image has; `batch_common/trellis_env.py` adds TRELLIS.2's CUDA toolkit and native extensions to it, and `batch_common/retopo.py` is what the retopology recipes share. `batch_common/recipe_cases.py` is the set of tests every recipe passes, and `batch_common/retopo_cases.py` the further ones for a retopology recipe.

```sh
for d in recipes/*/; do ls "$d"test_*.py >/dev/null 2>&1 && python -B -m unittest discover -s "$d"; done
```

`cargo test` loads every `recipes/*/recipe.ini` of kind batch and fails on one that does not parse or lacks a full revision, a licence, a valid `output_use` with its `restriction`, or a valid `produces`.

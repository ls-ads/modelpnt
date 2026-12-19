# hunyuan3d-2

Hunyuan3D 2.0 (`tencent/Hunyuan3D-2`) turns one image into one untextured GLB. A `kind = batch` recipe, `owner-accepted`. **Passed on RunPod** (RTX A4000, 2026-12-19, batch `b-048087420f5e`): install 3.1 min, load 54.0 s, sample 31.9 s, 436,172 faces, 5.6 GB peak; see [`verified.ini`](../verified.ini).

| | |
| --- | --- |
| Entry | `run.py`, with `stages.py`, `batch.py`, `py_env.py` and `hunyuan_shape.py` from `../batch_common` |
| Code | `github.com/Tencent-Hunyuan/Hunyuan3D-2` at `f8db63096c8282cb27354314d896feba5ba6ff8a` |
| Environment | Python 3.10 and torch 2.5.1+cu124 (2.1's documented stack; 2.0 names none), built in the run's own folder |
| Inputs | `source.png` |
| Outputs | `candidate.glb`, `validation.json`, `preview-030.png`, `preview-210.png`, `result.json` |
| GPU | `min_vram_gb = 6`; 5.6 GB measured |
| Weights | `tencent/Hunyuan3D-2` at `9cd649ba6913f7a852e3286bad86bfa9a2d83dcf`: `hunyuan3d-dit-v2-0/config.yaml` and `model.fp16.safetensors`, held to its SHA-256 |

**Licence.** The Tencent Hunyuan 3D 2.0 Community Licence grants nothing in the European Union, the United Kingdom or South Korea. The owner has accepted its restrictions, so the recipe is `owner-accepted`. The territory is different: as with `hunyuan3d-21`, the script refuses to start until `eligible_territory = confirmed`, and nothing can check where you or the runtime are. Only the territory exclusion was read from the licence; read the rest before relying on it.

**Gates.** None: the weights are public.

**Texture.** Not run: the paint model needs two native extensions built against the environment, which nobody has tried.

**Unverified.** Python and torch are this recipe's choice: upstream names none for 2.0. Only the territory exclusion was read from the licence.

## Run

```sh
R=recipes/hunyuan3d-2/recipe.ini
modelpnt --recipe "$R" colab run --project PROJECT --detach --max-run-s 7200 \
  --bucket BUCKET --prefix art/hunyuan3d-2-01
```

That prints the plan. Add `--yes` to spend, poll with `modelpnt colab show`, and stop the runtime yourself with `modelpnt colab stop`: see [the GPU queue](../../docs/gpu-queue.md) and [image-to-3D batch recipes](../../docs/cloud-art.md). As shipped the run refuses to start, before it installs or writes anything, until `eligible_territory = confirmed`.

Tests: `python -B -m unittest discover -s recipes/hunyuan3d-2`

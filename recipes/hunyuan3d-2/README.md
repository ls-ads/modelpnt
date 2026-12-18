# hunyuan3d-2

Hunyuan3D 2.0 (`tencent/Hunyuan3D-2`) turns one image into one GLB: shape alone, or with `texture = true` shape and texture. A `kind = batch` recipe for a Colab GPU, `owner-accepted`. **Not yet run**: every fact here comes from the model card.

| | |
| --- | --- |
| Entry | `run.py`, with `../batch_common/stages.py` and `../batch_common/batch.py` |
| Inputs | `source.png` |
| Outputs | `candidate.glb`, `validation.json`, `preview-030.png`, `preview-210.png`, `result.json` |
| GPU | `min_vram_gb = 6`; tries A100, L4, T4 |
| Weights | `tencent/Hunyuan3D-2` at `9cd649ba6913f7a852e3286bad86bfa9a2d83dcf` |

**Licence.** The Tencent Hunyuan 3D 2.0 Community Licence grants nothing in the European Union, the United Kingdom or South Korea. The owner has accepted its restrictions, so the recipe is `owner-accepted`. The territory is different: as with `hunyuan3d-21`, the script refuses to start until `eligible_territory = confirmed`, and nothing can check where you or the runtime are. Only the territory exclusion was read from the licence; read the rest before relying on it.

**Gates.** None: the weights are public.

**Unverified.** The upstream commit (`code`), the shape model's folder in the weights repository (`shape_subfolder`), and the Python module paths the generate stage imports (`api`): the run refuses until each is pinned or confirmed. For `texture = true`, the two native build folders (`texture_build`). The environment: the research gives none. Upstream's 6 GB (shape) and 16 GB (with texture) figures, install time, run time and peak memory are unmeasured here.

## Run

```sh
R=recipes/hunyuan3d-2/recipe.ini
modelpnt --recipe "$R" colab run --project PROJECT --detach --max-run-s 7200 \
  --bucket BUCKET --prefix art/hunyuan3d-2-01
```

That prints the plan. Add `--yes` to spend, poll with `modelpnt colab show`, and stop the runtime yourself with `modelpnt colab stop`: see [the GPU queue](../../docs/gpu-queue.md) and [image-to-3D batch recipes](../../docs/cloud-art.md). As shipped the run refuses to start, before it installs or writes anything, and names the pins it is waiting for.

Tests: `python -B -m unittest discover -s recipes/hunyuan3d-2`

# hi3d-refine

Hi3D 1.0 (`hi3d-official/Hi3Dv1.0`) refines a coarse mesh against an image: `source.png` and `coarse.glb` in, one refined, untextured `refined.glb` out. It produces a `refiner` result, not a first mesh. A `kind = batch` recipe for a Colab GPU, `owner-accepted`. **Not yet run**: every fact here comes from the model card.

| | |
| --- | --- |
| Entry | `run.py`, with `../batch_common/stages.py` and `../batch_common/batch.py` |
| Inputs | `source.png`, `coarse.glb` |
| Outputs | `refined.glb`, `validation.json`, `preview-030.png`, `preview-210.png`, `result.json` |
| GPU | `min_vram_gb = 24`; tries A100, L4 |
| Weights | `hi3d-official/Hi3Dv1.0` at `23d1bace196f618265b4b0b9c90d95fa9a9b1df5` |

**Licence.** The Hi3D Open License 1.0 requires "Powered by Hi3D 1.0" branding and a separate licence above 200,000 monthly active users or USD 1 million of monthly revenue. The owner has accepted that: the recipe is `owner-accepted`. Upstream's optional coarse stage (Hunyuan3D-2 mini, territory-limited) is not run; bring the coarse mesh from another recipe.

**Gates.** None: the weights are public.

**Unverified.** The upstream commit (`code`): the run refuses until it is pinned. Memory: no figure, 24 GB is a guard. Upstream needs CUDA compute capability 8.0, so no T4; the script checks it. The version of `spconv-cu120`. That `demo/refine_mesh.py` finds the pinned weights in the run's offline cache. Install time, run time, peak memory.

## Run

```sh
R=recipes/hi3d-refine/recipe.ini
modelpnt --recipe "$R" colab run --project PROJECT --detach --max-run-s 7200 \
  --bucket BUCKET --prefix art/hi3d-refine-01
```

That prints the plan. Add `--yes` to spend, poll with `modelpnt colab show`, and stop the runtime yourself with `modelpnt colab stop`: see [the GPU queue](../../docs/gpu-queue.md) and [image-to-3D batch recipes](../../docs/cloud-art.md). As shipped the run refuses to start, before it installs or writes anything, and names the pins it is waiting for.

Tests: `python -B -m unittest discover -s recipes/hi3d-refine`

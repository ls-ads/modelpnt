# flito

FLiTo (`apple/FLiTo`) turns one image into a splat (`.spz` or `.ply`) and an SDF mesh GLB. **`run.py` refuses: not implemented.** Upstream has no one-shot command, only a server demo, and how to start that server, call it once and stop it was not read and could not be written credibly offline. A `kind = batch` recipe for a Colab GPU, `owner-accepted`. **Not yet run**: every fact here comes from the model card.

| | |
| --- | --- |
| Entry | `run.py`, with `../batch_common/stages.py` and `../batch_common/batch.py` |
| Inputs | `source.png` |
| Outputs | `candidate.glb`, `splat.ply`, `validation.json`, `preview-030.png`, `preview-210.png`, `result.json` |
| GPU | `min_vram_gb = 24`; tries A100, L4 |
| Weights | `apple/FLiTo` at `b84cb6fe868b9724c27b9c832dccd743c9af7d9a` |

**Licence.** The Apple ML Research Model License allows research use only, and upstream's default background model `briaai/RMBG-2.0` is CC BY-NC 4.0. The owner has accepted that: the recipe is `owner-accepted`.

**Gates.** [`briaai/RMBG-2.0`](https://huggingface.co/briaai/RMBG-2.0), upstream's default background model.

**Unverified.** Everything about running it: the upstream commit, the server's command and protocol, the splat format a run would keep. Memory: no figure, 24 GB is a guard; upstream builds for compute capability 8.0 or later, so no T4. Upstream's environment is Python 3.11, torch 2.9.1, CUDA 12.8, installed with pixi.

## Run

```sh
R=recipes/flito/recipe.ini
modelpnt --recipe "$R" colab run --project PROJECT --detach --max-run-s 7200 \
  --bucket BUCKET --prefix art/flito-01
```

That prints the plan. Add `--yes` to spend, poll with `modelpnt colab show`, and stop the runtime yourself with `modelpnt colab stop`: see [the GPU queue](../../docs/gpu-queue.md) and [image-to-3D batch recipes](../../docs/cloud-art.md). This recipe refuses whatever is pinned, before it writes anything, so do not spend on it.

Tests: `python -B -m unittest discover -s recipes/flito`

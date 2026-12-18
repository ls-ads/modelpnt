# lingbot-map

LingBot-Map (`robbyant/lingbot-map`) turns a folder of frames into a streaming point cloud and camera poses. It maps a scene; it does not make a game asset. **`run.py` refuses: not implemented yet.** The model card's command is a demo with its arguments elided, and whether it writes files or only opens a viewer was not read. A `kind = batch` recipe for a Colab GPU, `releasable`. **Not yet run**: every fact here comes from the model card.

| | |
| --- | --- |
| Entry | `run.py`, with `../batch_common/stages.py` and `../batch_common/batch.py` |
| Inputs | `frames.tar` |
| Outputs | `scene.tar`, `result.json` |
| GPU | `min_vram_gb = 24`; tries A100, L4 |
| Weights | `robbyant/lingbot-map` at `832df2c9083d335a0b0eb02859a35ae577ad37ed` |

**Licence.** Apache-2.0, with no restriction found: `releasable`. One thing is open: the licence of the bundled sky segmentation model is unconfirmed.

**Gates.** None.

**Unverified.** Everything about running it: the upstream commit, the command's arguments, its outputs. The sky segmentation model's licence. Memory: no figure, 24 GB is a guard. Upstream documents Python 3.10, torch 2.8.0, CUDA 12.8.

## Run

```sh
R=recipes/lingbot-map/recipe.ini
modelpnt --recipe "$R" colab run --project PROJECT --detach --max-run-s 7200 \
  --bucket BUCKET --prefix art/lingbot-map-01
```

That prints the plan. Add `--yes` to spend, poll with `modelpnt colab show`, and stop the runtime yourself with `modelpnt colab stop`: see [the GPU queue](../../docs/gpu-queue.md) and [image-to-3D batch recipes](../../docs/cloud-art.md). This recipe refuses whatever is pinned, before it writes anything, so do not spend on it.

Tests: `python -B -m unittest discover -s recipes/lingbot-map`

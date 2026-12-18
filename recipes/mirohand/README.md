# mirohand

MiroHand (`miro-dynamics/MiroHand`) turns one video into MANO hand meshes, `hands.npz`. A `kind = batch` recipe for a Colab GPU, `owner-accepted`. **Not yet run**: every fact here comes from the model card.

| | |
| --- | --- |
| Entry | `run.py`, with `../batch_common/stages.py` and `../batch_common/batch.py` |
| Inputs | `input.mp4` |
| Outputs | `hands.npz`, `result.json` |
| GPU | `min_vram_gb = 24`; tries A100, L4 |
| Weights | `miro-dynamics/MiroHand` at `1c26d2ddfa3d2560cfa9bc3d48dfdbc4e1b05d19` |

**Licence.** The MiroHand License 1.0 allows commercial use only by organisations of under 50 people and under USD 500,000 of revenue, and the MANO assets it needs are licensed separately. The owner has accepted that: the recipe is `owner-accepted`.

**Gates.** None on Hugging Face. MANO's model files come from their own site under their own licence.

**Unverified.** The upstream commit (`code`), and where `infer_video.py` expects the MANO files and how they reach the runtime (`mano`): the run refuses until both are settled. Memory: no figure, 24 GB is a guard. Install time, run time, peak memory.

## Run

```sh
R=recipes/mirohand/recipe.ini
modelpnt --recipe "$R" colab run --project PROJECT --detach --max-run-s 7200 \
  --bucket BUCKET --prefix art/mirohand-01
```

That prints the plan. Add `--yes` to spend, poll with `modelpnt colab show`, and stop the runtime yourself with `modelpnt colab stop`: see [the GPU queue](../../docs/gpu-queue.md) and [image-to-3D batch recipes](../../docs/cloud-art.md). As shipped the run refuses to start, before it installs or writes anything, and names the pins it is waiting for.

Tests: `python -B -m unittest discover -s recipes/mirohand`

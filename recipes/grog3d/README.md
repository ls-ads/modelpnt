# grog3d

GROG3D (`facebook/grog3d`) turns two views of a scene into a scene mesh. It reconstructs a scene; it does not make a game asset. The run packs whatever upstream writes into `scene.tar`. A `kind = batch` recipe for a Colab GPU, `owner-accepted`. **Not yet run**: every fact here comes from the model card.

| | |
| --- | --- |
| Entry | `run.py`, with `../batch_common/stages.py` and `../batch_common/batch.py` |
| Inputs | `view-0.png`, `view-1.png` |
| Outputs | `scene.tar`, `result.json` |
| GPU | `min_vram_gb = 48`; tries A100 |
| Weights | `facebook/grog3d` at `cd266d849fcde16b141d33b156cf7b60841634c9` |

**Licence.** The FAIR Noncommercial Research License allows non-commercial research use only. The owner has accepted that: the recipe is `owner-accepted`.

**Gates.** None.

**Unverified.** The upstream commit (`code`): the run refuses until it is pinned. **Upstream documents 48 GB or more, and no Colab accelerator modelpnt knows has it**: on an A100 the GPU stage refuses and says why. What `grog3d --out` writes. Install time, run time, peak memory.

## Run

```sh
R=recipes/grog3d/recipe.ini
modelpnt --recipe "$R" colab run --project PROJECT --detach --max-run-s 7200 \
  --bucket BUCKET --prefix art/grog3d-01
```

That prints the plan. Add `--yes` to spend, poll with `modelpnt colab show`, and stop the runtime yourself with `modelpnt colab stop`: see [the GPU queue](../../docs/gpu-queue.md) and [image-to-3D batch recipes](../../docs/cloud-art.md). As shipped the run refuses to start, before it installs or writes anything, and names the pins it is waiting for.

Tests: `python -B -m unittest discover -s recipes/grog3d`

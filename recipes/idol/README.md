# idol

IDOL (`speridlabs/idol`) turns one image into one Gaussian splat, `splat.ply`. No mesh. A `kind = batch` recipe for a Colab GPU, `owner-accepted`. **Not yet run**: every fact here comes from the model card.

| | |
| --- | --- |
| Entry | `run.py`, with `../batch_common/stages.py` and `../batch_common/batch.py` |
| Inputs | `source.jpg`, `dino.tar`, `flux.tar` |
| Outputs | `splat.ply`, `result.json` |
| GPU | `min_vram_gb = 8`; tries T4, L4, A100 |
| Weights | `speridlabs/idol` at `2731c2291fc65a797c5cb627a5e5526fc1490902` |

**Licence.** The weights and code are Apache-2.0, but the model needs the FLUX.2-dev VAE, whose repository is tagged non-commercial; whether that tag covers the VAE is unconfirmed. The owner has accepted that: the recipe is `owner-accepted`.

**Gates.** Request [`facebook/dinov3-vith16plus-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m) and [`black-forest-labs/FLUX.2-dev`](https://huggingface.co/black-forest-labs/FLUX.2-dev), and stage your copies as `dino.tar` and `flux.tar`. The model card says only "FLUX.2-dev"; the owner name is the publisher's usual one.

**Unverified.** The upstream commit (`code`), the commits of both gated snapshots, and the option that tells `python -m idol.sample` where to write: the run refuses until all are pinned. Upstream's 7.2 GB figure, install time, run time and peak memory are unmeasured here.

## Run

```sh
R=recipes/idol/recipe.ini
modelpnt --recipe "$R" colab run --project PROJECT --detach --max-run-s 7200 \
  --bucket BUCKET --prefix art/idol-01
```

That prints the plan. Add `--yes` to spend, poll with `modelpnt colab show`, and stop the runtime yourself with `modelpnt colab stop`: see [the GPU queue](../../docs/gpu-queue.md) and [image-to-3D batch recipes](../../docs/cloud-art.md). As shipped the run refuses to start, before it installs or writes anything, and names the pins it is waiting for.

Tests: `python -B -m unittest discover -s recipes/idol`

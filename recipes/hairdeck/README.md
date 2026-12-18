# hairdeck

HairDeck (`hyz317/HairDeck`) turns one character image into hair cards (GLB or VRM). The run packs whatever upstream writes into `hair.tar`. A `kind = batch` recipe for a Colab GPU, `owner-accepted`. **Not yet run**: every fact here comes from the model card.

| | |
| --- | --- |
| Entry | `run.py`, with `../batch_common/stages.py` and `../batch_common/batch.py` |
| Inputs | `character.png`, `sam3.tar`, `dino.tar` |
| Outputs | `hair.tar`, `result.json` |
| GPU | `min_vram_gb = 24`; tries A100, L4 |
| Weights | `hyz317/HairDeck` at `7d2e07c5b4b22fbffa2df58d20b242db035ed69c` |

**Licence.** The weights are Apache-2.0, but the hair is built on a bundled VRoid template whose licence is unconfirmed, so outputs are treated as restricted until it is read. The owner has accepted that: the recipe is `owner-accepted`. The terms of `facebook/sam3` were not read either.

**Gates.** Request [`facebook/sam3`](https://huggingface.co/facebook/sam3) and [`facebook/dinov3-vitl16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m), and stage your copies as `sam3.tar` and `dino.tar`. The DINOv3 commit is the one `trellis2-512` pins.

**Unverified.** The upstream commit (`code`) and the SAM 3 commit: the run refuses until both are pinned. Memory: no figure, 24 GB is a guard. What `scripts/image_to_hair.py` writes under `--out`. Install time, run time, peak memory.

## Run

```sh
R=recipes/hairdeck/recipe.ini
modelpnt --recipe "$R" colab run --project PROJECT --detach --max-run-s 7200 \
  --bucket BUCKET --prefix art/hairdeck-01
```

That prints the plan. Add `--yes` to spend, poll with `modelpnt colab show`, and stop the runtime yourself with `modelpnt colab stop`: see [the GPU queue](../../docs/gpu-queue.md) and [image-to-3D batch recipes](../../docs/cloud-art.md). As shipped the run refuses to start, before it installs or writes anything, and names the pins it is waiting for.

Tests: `python -B -m unittest discover -s recipes/hairdeck`

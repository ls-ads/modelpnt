# vggt

VGGT (`facebook/VGGT-1B-Commercial`) turns views of a scene into cameras, depth and point maps. It reconstructs a scene; it does not make a game asset. **`run.py` refuses: not implemented yet.** The model card gives a README example rather than a command, and it was not read. A `kind = batch` recipe for a Colab GPU, `releasable`. **Not yet run**: every fact here comes from the model card.

| | |
| --- | --- |
| Entry | `run.py`, with `../batch_common/stages.py` and `../batch_common/batch.py` |
| Inputs | `view-0.png`, `view-1.png`, `weights.tar` |
| Outputs | `scene.npz`, `result.json` |
| GPU | `min_vram_gb = 24`; tries A100, L4 |
| Weights | `facebook/VGGT-1B-Commercial` at `ebb29a532abe92960eeb6903a5530f16990ef4ab` |

**Licence.** The research found the VGGT License v1 `releasable`. It forbids military use. A recipe cannot be both `releasable` and carry a `restriction`, so that term lives here and in a comment in `recipe.ini`, not in `result.json`: decide whether it should be `owner-accepted` instead before the first run.

**Gates.** Request [`facebook/VGGT-1B-Commercial`](https://huggingface.co/facebook/VGGT-1B-Commercial). Access is granted by hand, not automatically.

**Unverified.** Everything about running it: the upstream commit, the command, the output format (`scene.npz` is this recipe's own name), the environment. Memory: no figure, 24 GB is a guard.

## Run

```sh
R=recipes/vggt/recipe.ini
modelpnt --recipe "$R" colab run --project PROJECT --detach --max-run-s 7200 \
  --bucket BUCKET --prefix art/vggt-01
```

That prints the plan. Add `--yes` to spend, poll with `modelpnt colab show`, and stop the runtime yourself with `modelpnt colab stop`: see [the GPU queue](../../docs/gpu-queue.md) and [image-to-3D batch recipes](../../docs/cloud-art.md). This recipe refuses whatever is pinned, before it writes anything, so do not spend on it.

Tests: `python -B -m unittest discover -s recipes/vggt`

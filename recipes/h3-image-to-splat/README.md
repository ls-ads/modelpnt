# h3-image-to-splat

H3 Image-to-Splat (`tazmannner/H3-Image-to-Splat`) is a ComfyUI workflow from one image to a Gaussian splat; the repository holds workflows, no weights. **`run.py` refuses: not implemented yet.** Upstream has no one-shot command, and running a ComfyUI workflow headless needs it in API form, which was not read. A `kind = batch` recipe for a Colab GPU, `owner-accepted`. **Not yet run**: every fact here comes from the model card.

| | |
| --- | --- |
| Entry | `run.py`, with `../batch_common/stages.py` and `../batch_common/batch.py` |
| Inputs | `source.png` |
| Outputs | `splat.ply`, `result.json` |
| GPU | `min_vram_gb = 24`; tries A100 |
| Weights | `tazmannner/H3-Image-to-Splat` at `68b40815ca4755581ad91d825c936dd6d4f61e92` |

**Licence.** The workflows are MIT, but they run VGGT-1B under CC BY-NC and MiniMax H3, whose terms are unconfirmed: non-commercial use only. The owner has accepted that: the recipe is `owner-accepted`.

**Gates.** None known.

**Unverified.** Everything about running it: the upstream commit, the VGGT-1B repository, MiniMax H3's terms, a ComfyUI commit, the workflow. Upstream documents about 24 to 32 GB and 38 to 45 minutes on an RTX 5090.

## Run

```sh
R=recipes/h3-image-to-splat/recipe.ini
modelpnt --recipe "$R" colab run --project PROJECT --detach --max-run-s 7200 \
  --bucket BUCKET --prefix art/h3-image-to-splat-01
```

That prints the plan. Add `--yes` to spend, poll with `modelpnt colab show`, and stop the runtime yourself with `modelpnt colab stop`: see [the GPU queue](../../docs/gpu-queue.md) and [image-to-3D batch recipes](../../docs/cloud-art.md). This recipe refuses whatever is pinned, before it writes anything, so do not spend on it.

Tests: `python -B -m unittest discover -s recipes/h3-image-to-splat`

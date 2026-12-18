# dust-research

Dust Research v1 (`Sandflow/dust-research-v1-comfyui`) turns one image into a GLB with vertex colours, aimed at hard-surface props. **`run.py` refuses: not implemented.** Upstream has no one-shot command: it is a ComfyUI workflow template (`dust_image_to_glb`), and running it headless needs that template in ComfyUI's API form, which was not read. A `kind = batch` recipe for a Colab GPU, `owner-accepted`. **Not yet run**: every fact here comes from the model card.

| | |
| --- | --- |
| Entry | `run.py`, with `../batch_common/stages.py` and `../batch_common/batch.py` |
| Inputs | `source.png` |
| Outputs | `candidate.glb`, `validation.json`, `preview-030.png`, `preview-210.png`, `result.json` |
| GPU | `min_vram_gb = 15`; tries A100, L4 |
| Weights | `Sandflow/dust-research-v1-comfyui` at `661eb1441408f8989e78e9b1c923aac6bd4bf538` |

**Licence.** The weights are CC BY-NC 4.0 (the ComfyUI node code is Apache-2.0): non-commercial use only. The owner has accepted that: the recipe is `owner-accepted`.

**Gates.** None.

**Unverified.** Everything about running it: the upstream commit, a ComfyUI commit (0.47.0 or later), the workflow, and whether a run uses the 4B int8 weights (15 GB or less, the recipe's figure) or the 9B bf16 ones (24 GB or more).

## Run

```sh
R=recipes/dust-research/recipe.ini
modelpnt --recipe "$R" colab run --project PROJECT --detach --max-run-s 7200 \
  --bucket BUCKET --prefix art/dust-research-01
```

That prints the plan. Add `--yes` to spend, poll with `modelpnt colab show`, and stop the runtime yourself with `modelpnt colab stop`: see [the GPU queue](../../docs/gpu-queue.md) and [image-to-3D batch recipes](../../docs/cloud-art.md). This recipe refuses whatever is pinned, before it writes anything, so do not spend on it.

Tests: `python -B -m unittest discover -s recipes/dust-research`

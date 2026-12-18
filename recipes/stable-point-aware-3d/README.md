# stable-point-aware-3d

Stable Point Aware 3D (`stabilityai/stable-point-aware-3d`) turns one image into one textured GLB. A `kind = batch` recipe for a Colab GPU, `owner-accepted`. **Not yet run**: every fact here comes from the model card.

| | |
| --- | --- |
| Entry | `run.py`, with `../batch_common/stages.py` and `../batch_common/batch.py` |
| Inputs | `source.png`, `weights.tar` |
| Outputs | `candidate.glb`, `validation.json`, `preview-030.png`, `preview-210.png`, `result.json` |
| GPU | `min_vram_gb = 11`; tries T4, L4, A100 |
| Weights | `stabilityai/stable-point-aware-3d` at `5699918cb34f55cd7d828493d2725f3038313761` |

**Licence.** The Stability AI Community Licence covers use only while annual revenue is under USD 1 million and the user has registered with Stability AI. The owner has accepted that: the recipe is `owner-accepted`, outputs keep their plain names and `result.json` carries the restriction.

**Gates.** Accept the form on [`stabilityai/stable-point-aware-3d`](https://huggingface.co/stabilityai/stable-point-aware-3d) (access is automatic) and stage your copy of the pinned snapshot as one tar, `weights.tar`. No Hugging Face token reaches the runtime.

**Unverified.** The upstream commit (`code`): the run refuses until it is pinned. The environment: the research gives none. That `run.py` finds the staged weights in the run's offline cache. Where under `--output-dir` the GLB lands. Upstream's 10.5 GB figure (about 7 GB with `low_vram = true`), install time, run time and peak memory are unmeasured here.

## Run

```sh
R=recipes/stable-point-aware-3d/recipe.ini
modelpnt --recipe "$R" colab run --project PROJECT --detach --max-run-s 7200 \
  --bucket BUCKET --prefix art/stable-point-aware-3d-01
```

That prints the plan. Add `--yes` to spend, poll with `modelpnt colab show`, and stop the runtime yourself with `modelpnt colab stop`: see [the GPU queue](../../docs/gpu-queue.md) and [image-to-3D batch recipes](../../docs/cloud-art.md). As shipped the run refuses to start, before it installs or writes anything, and names the pins it is waiting for.

Tests: `python -B -m unittest discover -s recipes/stable-point-aware-3d`

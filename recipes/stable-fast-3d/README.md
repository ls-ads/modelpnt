# stable-fast-3d

Stable Fast 3D (`stabilityai/stable-fast-3d`) turns one image into one UV-unwrapped, textured GLB. A `kind = batch` recipe for a Colab GPU, `owner-accepted`. **Not yet run**: every fact here comes from the model card.

| | |
| --- | --- |
| Entry | `run.py`, with `../batch_common/stages.py` and `../batch_common/batch.py` |
| Inputs | `source.png`, `weights.tar` |
| Outputs | `candidate.glb`, `validation.json`, `preview-030.png`, `preview-210.png`, `result.json` |
| GPU | `min_vram_gb = 6`; tries T4, L4, A100 |
| Weights | `stabilityai/stable-fast-3d` at `f0c9a8ffd62cb1bbc8a7a53c9f87a0be1b6be778` |

**Licence.** The Stability AI Community Licence covers use only while annual revenue is under USD 1 million and the user has registered with Stability AI. The owner has accepted that: the recipe is `owner-accepted`, outputs keep their plain names and `result.json` carries the restriction.

**Gates.** Accept the form on [`stabilityai/stable-fast-3d`](https://huggingface.co/stabilityai/stable-fast-3d) (access is automatic) and stage your copy of the pinned snapshot as one tar, `weights.tar`. No Hugging Face token reaches the runtime.

**Unverified.** The upstream commit (`code`): the run refuses until it is pinned. Which background remover `run.py` loads and under what licence. That `run.py` finds the staged weights in the run's offline cache. Where under `--output-dir` the GLB lands (the run takes the one `.glb` there). The native baker and unwrapper builds. Upstream's 6 GB figure, install time, run time and peak memory are unmeasured here.

## Run

```sh
R=recipes/stable-fast-3d/recipe.ini
modelpnt --recipe "$R" colab run --project PROJECT --detach --max-run-s 7200 \
  --bucket BUCKET --prefix art/stable-fast-3d-01
```

That prints the plan. Add `--yes` to spend, poll with `modelpnt colab show`, and stop the runtime yourself with `modelpnt colab stop`: see [the GPU queue](../../docs/gpu-queue.md) and [image-to-3D batch recipes](../../docs/cloud-art.md). As shipped the run refuses to start, before it installs or writes anything, and names the pins it is waiting for.

Tests: `python -B -m unittest discover -s recipes/stable-fast-3d`

# skintokens

SkinTokens (`VAST-AI/SkinTokens`; the model is called TokenRig) is UniRig's successor from the same group: `mesh.glb` in, `rigged.glb` out, skeleton and skin weights generated as one sequence instead of in two stages. A `kind = batch` recipe, `releasable`. **Not yet run**: the facts come from upstream's README, `download.py` and `demo.py` at the pinned commit and the Hugging Face file list, read on 2026-12-18.

| | |
| --- | --- |
| Entry | `run.py`, with `stages.py`, `batch.py`, `py_env.py` and `anim.py` from `../batch_common` |
| Inputs | `mesh.glb`, your own static mesh |
| Outputs | `rigged.glb`, `validation.json`, `result.json` |
| GPU | `min_vram_gb = 14` (upstream's figure); tries L4, A100 |
| Code | `github.com/VAST-AI-Research/SkinTokens` at `273b691d35989d71cd17ff2895fdc735097b92d1` |
| Weights | `VAST-AI/SkinTokens` at `79736cad0fd84de384d5eede659b4ebd24effe33`: `grpo_1400.ckpt` (1.1 GB) and the skin tokenizer `last.ckpt` (0.5 GB), each held to its SHA-256 |
| Environment | Python 3.11, torch 2.7.0 with torchvision 0.22.0 (cu128, upstream's own lines), the prebuilt flash-attn 2.8.0.post2 wheel, `bpy>=4.2` |

**Licence.** MIT for the code and for the weights. No restriction on outputs was found. Upstream says the recommended checkpoint was trained on ArticulationXL 2.0, VRoid Hub and ModelsResource; none of those sources' terms were read, and the recipe says so under `[pins]`.

**Gates.** None. `Qwen/Qwen3-0.6B` (Apache-2.0) is read for its configuration and tokenizer files only; its weights are skipped, as in upstream's `download.py`.

**What it runs.** `python demo.py --input mesh.glb --output rigged.glb --use_transfer`. `use_transfer = true` keeps your mesh's texture and scale. `demo.py` starts a local Blender helper process for import and export. The run then reads the GLB back and refuses it unless it has joints and a mesh weighted to them. Upstream's troubleshooting note: remove the `glTF_not_exported` node when importing the result into Blender.

**One live run, not yet a pass.** On RunPod install and weights passed, and generate stopped at `import scipy`: upstream imports it and its `requirements.txt` does not list it. The recipe now installs scipy, and its install stage imports `demo.py`, the Blender helper and the modules upstream loads late, so a missing package fails install instead. A second run was stopped by that check: upstream's `requirements.txt` gives lower bounds only, and the day's diffusers 0.43.0 no longer had what upstream imports. diffusers, transformers, bpy and numpy are now pinned inside upstream's bounds (see `recipe.ini` for why those versions). Neither fix has run.

**Unverified.** The digest of the flash-attn wheel, and that a wheel built for CUDA 12 and torch 2.7 loads against torch 2.7.0 from the cu128 index (upstream compiles flash-attn instead). The same two fixes as [unirig](../unirig/README.md), made after that recipe's live run: system libraries installed with `apt-get` when missing, and the two hash-pinned checkpoints unpickled in full; neither has run here. Everything `requirements.txt` gives only a lower bound for. Install time, run time, peak memory. None of these stops the run: as shipped it starts.

## Run

```sh
R=recipes/skintokens/recipe.ini
modelpnt --recipe "$R" colab run --project PROJECT --detach --max-run-s 7200 \
  --bucket BUCKET --prefix anim/skintokens-01
```

That prints the plan. Add `--yes` to spend, poll with `modelpnt colab show`, and stop the runtime yourself with `modelpnt colab stop`: see [the GPU queue](../../docs/gpu-queue.md) and [rigging and motion recipes](../../docs/cloud-art.md#rigging-and-motion-recipes). As shipped the run starts: every pin it needs is set.

Tests: `python -B -m unittest discover -s recipes/skintokens`

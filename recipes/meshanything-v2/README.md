# meshanything-v2

MeshAnything V2 (`Yiwen-ntu/MeshAnythingV2`, 350m) rebuilds a dense mesh as an artist-style mesh of **at most 1600 faces**: `mesh.glb` in, one untextured `retopo.glb` out. It produces a `retopology` result and comes after an image-to-3D recipe such as [trellis2-512](../trellis2-512/README.md); it does not replace one. A `kind = batch` recipe for a Colab GPU, `owner-accepted`: non-commercial use only. **Not yet run.** The facts here were read from upstream's repository and model card on 2026-12-18.

| | |
| --- | --- |
| Entry | `run.py`, with `../batch_common/stages.py`, `../batch_common/batch.py`, `../batch_common/pinned_env.py` and `../batch_common/retopo.py` |
| Inputs | `mesh.glb` (yours), and `weights/config.json`, `weights/model.safetensors` (2.0 GB), `opt/config.json` (staged by modelpnt) |
| Outputs | `retopo.glb`, `retopology.json`, `validation.json`, `preview-030.png`, `preview-210.png`, `result.json` |
| GPU | `min_vram_gb = 8` (upstream: about 8 GB and 45 s on an A6000); unmeasured here. Colab runs use the A100 |
| Code | `github.com/buaacyw/MeshAnythingV2` at `461d3b6ed750ab3443281b2e4a0e30e8ee98097e` |
| Weights | `Yiwen-ntu/MeshAnythingV2` at `eaa7704d9d0c58456ab415e880e3fb82db9b3c81`, public |

**Licence.** Two statements that do not agree. The code repository's `LICENSE.txt` is the S-Lab License 1.0: redistribution and use for non-commercial purposes only. The weights' model card, and the hub metadata in the code itself, say MIT. The weights cannot run without the code, so the recipe goes by the narrower one and records the disagreement as `weights_licence`. The Michelangelo point encoder's code under `MeshAnything/miche` carries the GPL, version 3. `opt/config.json` comes from `facebook/opt-350m` (its card says licence "other"; no OPT weights are downloaded or used). The owner has accepted the non-commercial restriction for development use: the recipe is `owner-accepted`, and the sentence travels in every `result.json`. Accepting it does not remove it.

**Gates.** None. The three files in `[fetch]` are public; modelpnt still downloads them on your machine and stages them in the bucket, each checked against its pin, so the runtime never asks Hugging Face for anything. The script sets `HF_HUB_OFFLINE` from its first stage, checks the pins again, and lays the files out in a cache of the run's own under the names `main.py` asks for (it spells the weights' repository in lower case).

**What it does.** The input GLB is reduced to one mesh of vertices and faces, since upstream's loader expects a single mesh. Upstream then runs as documented:

```sh
python main.py --input_path mesh.obj --out_dir OUT --input_type mesh --mc --mc_level 7 --seed 0
```

`marching_cubes = true` is upstream's `--mc`, which its README recommends for a mesh not made by Marching Cubes; `mc_level` 7 is a 128 grid and 8 a 256 grid. Upstream samples 8192 points with normals from the result. `sampling` is its `--sampling`. Upstream normalises its input to a unit box, so its mesh comes back unit-sized at the origin. With `fit_to_input = true` the recipe scales it uniformly and moves it so its bounding box sits over the input's; `retopology.json` records the scale and the move, and the input's and output's vertex and face counts. The output is geometry only: no texture, UVs or materials. Baking the dense mesh's texture onto it is a later step this recipe does not do.

A result with more than 1600 faces is kept and reported as over the limit: the first live run returned 1687 faces, so the model can exceed upstream's figure. Upstream also warns that the input must be sharp enough to be drawn in 1600 faces, and that feed-forward image-to-3D output often is not.

**Environment.** The install stage does not use the Colab image's Python or torch (3.13 and 2.14 when last seen, for which flash-attn does not build). It makes upstream's documented one in the run's own folder, and every later stage runs on it:

- Python 3.10, a standalone CPython downloaded by `uv`; torch 2.1.1 and torchvision 0.16.1 from the cu118 index, with later installs constrained to them.
- setuptools 75.8.0 and wheel 0.45.1, pinned and held, with ninja; the environment is used as an activated one (`VIRTUAL_ENV`, `env/bin` first on `PATH`, `CC`/`CXX` defaulting to gcc and g++, and the CUDA headers and libraries of torch's own wheels on `CPATH` and `LIBRARY_PATH`).
- Upstream's `requirements.txt` at the pinned commit, which pins numpy 1.26.4, installed with `pip -v` so a failed compile shows in `run.log`.
- flash-attn 2.6.3 from the official prebuilt wheel for Python 3.10, torch 2.1 and CUDA 11.8, by URL. Nothing compiles flash-attn. The model has no other attention path.

`result.json` records the versions that were actually there, the wheel's SHA-256, the GPU, peak memory sampled from `nvidia-smi` and the timings.

**Unverified.** Nothing blocks a run: every pin the script needs was read upstream. Not yet seen: the flash-attn wheel's hash (the first run records it; pin it afterwards), which flash-attn version upstream used, that mesh2sdf compiles on Python 3.10 with the image's gcc, that torch built for CUDA 11.8 runs on the image's driver, that every hub lookup resolves in the offline cache, which licence the authors mean for the weights, how a TRELLIS.2 mesh fares as input, peak memory, install and run time.

## Run

The input is another run's GLB. Copy it to this run's `inputs/` as `mesh.glb`, look at what modelpnt would stage, then run: see [chaining](../../docs/cloud-art.md#chaining-a-retopology-recipe-after-an-image-to-3d-one).

```sh
R=recipes/meshanything-v2/recipe.ini
gcloud storage cp gs://BUCKET/art/stump-01/out/candidate.glb gs://BUCKET/art/stump-01-meshanything-v2/inputs/mesh.glb
modelpnt --recipe "$R" input plan --bucket BUCKET --prefix art/stump-01-meshanything-v2
modelpnt --recipe "$R" colab run --project PROJECT --detach --max-run-s 3600 \
  --bucket BUCKET --prefix art/stump-01-meshanything-v2
```

That prints the plan. Add `--yes` to spend, poll with `modelpnt colab show`, and stop the runtime yourself with `modelpnt colab stop`: see [the GPU queue](../../docs/gpu-queue.md) and [image-to-3D batch recipes](../../docs/cloud-art.md).

Tests: `python -B -m unittest discover -s recipes/meshanything-v2`

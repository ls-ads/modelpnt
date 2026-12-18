# meshanything

MeshAnything (`Yiwen-ntu/MeshAnything`, the 350m weights) rebuilds a dense mesh as an artist-style mesh of **at most 800 faces**: `mesh.glb` in, one untextured `retopo.glb` out. It produces a `retopology` result and comes after an image-to-3D recipe such as [trellis2-512](../trellis2-512/README.md); it does not replace one. A `kind = batch` recipe for a Colab GPU, `owner-accepted`: non-commercial use only. **Not yet run.** The facts here were read from upstream's repository and model card on 2026-12-18.

| | |
| --- | --- |
| Entry | `run.py`, with `../batch_common/stages.py`, `../batch_common/batch.py`, `../batch_common/pinned_env.py` and `../batch_common/retopo.py` |
| Inputs | `mesh.glb` (yours), and `weights/MeshAnything_350m.pth` (2.4 GB), `opt/config.json`, `bert/config.json` (staged by modelpnt) |
| Outputs | `retopo.glb`, `retopology.json`, `validation.json`, `preview-030.png`, `preview-210.png`, `result.json` |
| GPU | `min_vram_gb = 7` (upstream: about 7 GB and 30 s on an A6000); unmeasured here. Colab runs use the A100 |
| Code | `github.com/buaacyw/MeshAnything` at `7a3cd736a5caa48950af40fdb11a5f0185229e85` |
| Weights | `Yiwen-ntu/MeshAnything` at `d023238e47212c8800380ef008f4f7822824a705`, public |

**Licence.** The code repository's `LICENSE.txt` is the S-Lab License 1.0: redistribution and use for non-commercial purposes only, with commercial use by agreement with the contributors. The model card states no licence for the weights; the recipe takes the code's to cover them. The Michelangelo point encoder's code that upstream bundles under `MeshAnything/miche` carries the GPL, version 3. The two config files come from `facebook/opt-350m` (its card says licence "other"; no OPT weights are downloaded or used) and `google-bert/bert-base-uncased` (Apache-2.0). The owner has accepted the non-commercial restriction for development use: the recipe is `owner-accepted`, and the sentence travels in every `result.json`. Accepting it does not remove it.

**Gates.** None. The three files in `[fetch]` are public; modelpnt still downloads them on your machine and stages them in the bucket, each checked against its pin, so the runtime never asks Hugging Face for anything. The script sets `HF_HUB_OFFLINE` from its first stage, checks the SHA-256 and the two Git blob ids again, and lays the files out in a cache of the run's own under the names `main.py` asks for (`bert-base-uncased` is asked for without its owner).

**What it does.** The input GLB is reduced to one mesh of vertices and faces, since upstream's loader expects a single mesh. Upstream then runs as documented:

```sh
python main.py --input_path mesh.obj --out_dir OUT --input_type mesh --mc --seed 0
```

`marching_cubes = true` is upstream's `--mc`, which its README recommends for a mesh not made by Marching Cubes; upstream samples 4096 points with normals from the result. `sampling` is its `--sampling`. Upstream normalises its input to a unit box, so its mesh comes back unit-sized at the origin. With `fit_to_input = true` the recipe scales it uniformly and moves it so its bounding box sits over the input's; `retopology.json` records the scale and the move, and the input's and output's vertex and face counts. The output is geometry only: no texture, UVs or materials. Baking the dense mesh's texture onto it is a later step this recipe does not do.

A result with more than 800 faces is refused, when it is made and again when the file is read back: the model cannot produce one. Upstream also warns that the input must be sharp enough to be drawn in 800 faces, and that feed-forward image-to-3D output often is not.

**Environment.** The install stage does not use the Colab image's Python or torch (3.13 and 2.14 when last seen, for which flash-attn does not build). It makes upstream's documented one in the run's own folder, and every later stage runs on it:

- Python 3.10, a standalone CPython downloaded by `uv`; torch 2.1.1 and torchvision 0.16.1 from the cu118 index, with later installs constrained to them and to numpy 1.26.4.
- setuptools 75.8.0 and wheel 0.45.1, pinned and held, with ninja; the environment is used as an activated one (`VIRTUAL_ENV`, `env/bin` first on `PATH`, `CC`/`CXX` defaulting to gcc and g++, and the CUDA headers and libraries of torch's own wheels on `CPATH` and `LIBRARY_PATH`).
- Upstream's `requirements.txt` at the pinned commit, installed with `pip -v` so a failed compile shows in `run.log`.
- flash-attn 2.6.3 from the official prebuilt wheel for Python 3.10, torch 2.1 and CUDA 11.8, by URL. Nothing compiles flash-attn. The model has no other attention path.

`result.json` records the versions that were actually there, the wheel's SHA-256, the GPU, peak memory sampled from `nvidia-smi` and the timings.

**Unverified.** Nothing blocks a run: every pin the script needs was read upstream. Not yet seen: the flash-attn wheel's hash (the first run records it; pin it afterwards), which flash-attn version upstream used, that mesh2sdf compiles on Python 3.10 with the image's gcc, that torch built for CUDA 11.8 runs on the image's driver, that every hub lookup resolves in the offline cache, the weights' licence, how a TRELLIS.2 mesh fares as input, peak memory, install and run time.

## Run

The input is another run's GLB. Copy it to this run's `inputs/` as `mesh.glb`, look at what modelpnt would stage, then run: see [chaining](../../docs/cloud-art.md#chaining-a-retopology-recipe-after-an-image-to-3d-one).

```sh
R=recipes/meshanything/recipe.ini
gcloud storage cp gs://BUCKET/art/stump-01/out/candidate.glb gs://BUCKET/art/stump-01-meshanything/inputs/mesh.glb
modelpnt --recipe "$R" input plan --bucket BUCKET --prefix art/stump-01-meshanything
modelpnt --recipe "$R" colab run --project PROJECT --detach --max-run-s 3600 \
  --bucket BUCKET --prefix art/stump-01-meshanything
```

That prints the plan. Add `--yes` to spend, poll with `modelpnt colab show`, and stop the runtime yourself with `modelpnt colab stop`: see [the GPU queue](../../docs/gpu-queue.md) and [image-to-3D batch recipes](../../docs/cloud-art.md).

Tests: `python -B -m unittest discover -s recipes/meshanything`

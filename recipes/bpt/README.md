# bpt

BPT ("Blocked and Patchified Tokenization", from the Tencent Hunyuan3D team; the open 500m point-cloud model `whaohan/bpt`) rebuilds a dense mesh as an artist-style mesh of **up to about 8k faces**: `mesh.glb` in, one untextured `retopo.glb` out. It produces a `retopology` result and comes after an image-to-3D recipe such as [trellis2-512](../trellis2-512/README.md); it does not replace one. A `kind = batch` recipe, `owner-accepted`. **Passed on RunPod** (RTX A5000, 2026-12-19, batch `b-d970244d4f41`): a 106,496-face GLB became 4,700 faces in 414 s of generation, 7.5 GB peak by nvidia-smi, after a 3.7-minute install; see [`verified.ini`](../verified.ini). Earlier Colab A100 runs stopped in upstream's mesh loader (answered by the trimesh pin) and then on NaNs in fp16 sampling, which is why main.py now runs in fp32. The facts here were read from upstream's repository and model card on 2026-12-18.

| | |
| --- | --- |
| Entry | `run.py`, with `../batch_common/stages.py`, `../batch_common/batch.py`, `../batch_common/pinned_env.py` and `../batch_common/retopo.py` |
| Inputs | `mesh.glb` (yours), and `weights/bpt-8-16-500m.pt` (1.6 GB, staged by modelpnt) |
| Outputs | `retopo.glb`, `retopology.json`, `validation.json`, `preview-030.png`, `preview-210.png`, `result.json` |
| GPU | `min_vram_gb = 24`: upstream says about 12 GB at fp16, two minutes a mesh on average, and this recipe runs main.py in fp32 because fp16 sampling died on NaNs; unmeasured here. Colab runs use the A100 |
| Code | `github.com/Tencent-Hunyuan/bpt` at `4e6510e7ebaac6d21f558252ad7eb573aed0234a` (`whaohan/bpt` on GitHub is the project's website only) |
| Weights | `whaohan/bpt` at `4a7c93a2691b38682fc33ba8a414f2bf849700e3`, public |

**Licence.** Two statements that do not agree. The code repository's `License` file is the Tencent Hunyuan 3D 2.0 Community License Agreement, and its `Notice` says that agreement covers the inference code, parameters and weights. The weights' model card says MIT. The recipe goes by the narrower one. That agreement does not apply in the European Union, the United Kingdom or South Korea; forbids using the works or their outputs to improve another AI model; asks anyone with more than 1 million monthly active users to request a licence from Tencent; and carries an acceptable-use policy. The Michelangelo point encoder's code under `miche/` carries the GPL, version 3. The owner has accepted these for development use: the recipe is `owner-accepted`, and the sentence travels in every `result.json`. Accepting them does not remove them.

**It refuses to start until `eligible_territory = confirmed`** is written in `recipe.ini`. Accepting the restrictions does not cover that one: the licence grants nothing inside the excluded territories. Write it only if you and the runtime are outside them.

**Gates.** None. The checkpoint is public; modelpnt still downloads it on your machine and stages it in the bucket, checked against its SHA-256, and the script checks it again before use. It is a pickled PyTorch checkpoint, which runs code when loaded, so only the pinned bytes are ever loaded. `main.py` takes it as a path and asks Hugging Face for nothing; the script sets `HF_HUB_OFFLINE` from its first stage all the same.

**What it does.** The input GLB is reduced to one mesh of vertices and faces. Upstream then runs as documented, on one file rather than a folder:

```sh
python main.py --config config/BPT-open-8k-8-16.yaml --model_path bpt-8-16-500m.pt --output_path OUT \
  --batch_size 1 --temperature 0.5 --input_type mesh --input_path mesh.obj
```

Upstream samples 4096 points with normals from the mesh. `temperature` is its "key sampling parameter". `main.py` takes no seed, so two runs of one input differ. Upstream normalises its input to a unit box, so its mesh comes back unit-sized at the origin. With `fit_to_input = true` the recipe scales it uniformly and moves it so its bounding box sits over the input's; `retopology.json` records the scale and the move, and the input's and output's vertex and face counts. The output is geometry only: no texture, UVs or materials. Baking the dense mesh's texture onto it is a later step this recipe does not do.

Upstream states no hard face limit: the paper speaks of meshes exceeding 8k faces, and the released config is named 8k with a 10000-token sequence. The recipe records 8000 as the nominal limit and reports a count over it in `validation.json` and `retopology.json` without refusing the mesh.

**Environment.** The install stage does not use the Colab image's Python or torch. It makes upstream's documented one in the run's own folder, and every later stage runs on it:

- Python 3.9, a standalone CPython downloaded by `uv`; torch 2.1.2 and torchvision 0.16.2 from the cu121 index, with later installs constrained to them.
- setuptools 75.8.0 and wheel 0.45.1, pinned and held, with ninja; the environment is used as an activated one (`VIRTUAL_ENV`, `env/bin` first on `PATH`, `CC`/`CXX` defaulting to gcc and g++, and the CUDA headers and libraries of torch's own wheels on `CPATH` and `LIBRARY_PATH`).
- Upstream's `requirements.txt` at the pinned commit, installed with `pip -v` so a failed compile shows in `run.log`, and **without `open3d-python`**: PyPI has that package for Python 2.7 to 3.7 only, so the documented install cannot complete on Python 3.9, and no file on the inference path imports it. The install stops if the file no longer lists it.
- trimesh held at 4.5.3. Upstream lists it without a version, and its `utils.py` passes an already loaded mesh to `trimesh.load`, which trimesh 4.6.0 and later refuse. The first live run (Colab A100, trimesh 4.12.2) installed, loaded the checkpoint and then stopped there with `file_type 'None' not supported`; MeshAnything pins trimesh 4.2.3 itself and was not affected.
- No flash-attn: BPT's attention is torch's own.

`result.json` records the versions that were actually there, the requirement that was left out, the GPU, peak memory sampled from `nvidia-smi` and the timings.

**Unverified.** Nothing but the territory confirmation blocks a run: every pin the script needs was read upstream. The first live run showed the requirements installing on Python 3.9, torch 2.1.2 running on the A100 and the checkpoint loading; `recipe.ini` still marks those `UNVERIFIED` until a run finishes. Not yet seen: generation itself with trimesh 4.5.3, the real face ceiling, how a TRELLIS.2 mesh fares as input, peak memory, install and run time. Upstream's image-conditioned inference and training are not released.

## Run

The input is another run's GLB. Copy it to this run's `inputs/` as `mesh.glb`, look at what modelpnt would stage, then run: see [chaining](../../docs/cloud-art.md#chaining-a-retopology-recipe-after-an-image-to-3d-one).

```sh
R=recipes/bpt/recipe.ini
gcloud storage cp gs://BUCKET/art/stump-01/out/candidate.glb gs://BUCKET/art/stump-01-bpt/inputs/mesh.glb
modelpnt --recipe "$R" input plan --bucket BUCKET --prefix art/stump-01-bpt
modelpnt --recipe "$R" colab run --project PROJECT --detach --max-run-s 3600 \
  --bucket BUCKET --prefix art/stump-01-bpt
```

That prints the plan. Add `--yes` to spend, poll with `modelpnt colab show`, and stop the runtime yourself with `modelpnt colab stop`: see [the GPU queue](../../docs/gpu-queue.md) and [image-to-3D batch recipes](../../docs/cloud-art.md).

Tests: `python -B -m unittest discover -s recipes/bpt`

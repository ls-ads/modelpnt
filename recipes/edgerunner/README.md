# edgerunner

EdgeRunner (NVIDIA, `github.com/NVlabs/EdgeRunner`) rebuilds a dense mesh as an artist-style mesh of up to 4000 faces. **`run.py` refuses: there is nothing to run.** Upstream has released its training and inference code and no pretrained checkpoint: its README lists "Release pretrained checkpoints" as not done, its last commit is from December 2024, and a search of Hugging Face on 2026-12-18 found no EdgeRunner model repository. A `kind = batch` recipe for a Colab GPU, `owner-accepted`, kept as a description so the model is not looked up again from nothing.

| | |
| --- | --- |
| Entry | `run.py`, with `../batch_common/stages.py` and `../batch_common/batch.py` |
| Inputs | `mesh.glb` |
| Outputs | `retopo.glb`, `result.json` |
| GPU | `min_vram_gb = 16` (upstream: "about 16GB"); unmeasured here. Colab runs use the A100 |
| Code | `github.com/NVlabs/EdgeRunner` at `c2fa1cea884af1b83ef8129af3e0cade7d27d020` |
| Weights | none published. `checkpoint` and `revision` in `recipe.ini` name the code repository and its commit, because the format needs both; nothing is fetched from either |

**Licence.** The repository's `license.md` is the NVIDIA Source Code License for EdgeRunner: the work and anything derived from it may be used non-commercially only, which the licence defines as research or evaluation, and only with NVIDIA processors. There are no weights, so no licence for weights has been stated. The owner has accepted the restriction for development use.

**What upstream documents.** For a point cloud sampled from a mesh (8192 points in its options):

```sh
python infer.py ArAE --workspace OUT --resume pretrained/ArAE.safetensors --test_path MESH \
  --generate_mode sample --test_num_face 1000 --test_repeat 3 --seed 42
```

`--test_num_face` offers 1000, 2000 and 4000, and upstream calls 1000 the most robust. Install is `pip install flash-attn`, its own `meto` mesh tokenizer and `requirements.txt`; the README names no Python or torch version, `requirements.lock.txt` pins torch 2.4.1 and the Dockerfile installs torch 2.0.1 on CUDA 11.7.

**To make this a real recipe** once NVIDIA publishes `ArAE.safetensors`: pin the weights' repository, revision and SHA-256 under `[fetch]`, pick a Python and torch with a prebuilt flash-attn wheel, and write the stages on `../batch_common/retopo.py` as [meshanything-v2](../meshanything-v2/README.md) does. Until then use that recipe, [meshanything](../meshanything/README.md) or [bpt](../bpt/README.md).

**Unverified.** Everything about running it: the command, the environment, the face counts, memory and time.

## Run

Do not spend on it: the script refuses whatever is pinned, before it writes anything.

Tests: `python -B -m unittest discover -s recipes/edgerunner`

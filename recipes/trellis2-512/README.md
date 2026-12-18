# trellis2-512

TRELLIS.2 image to textured GLB at 512, as a `kind = batch` recipe for a Colab GPU. `owner-accepted`: non-commercial use only. **Not yet run.** See [Image-to-3D batch recipes](../../docs/cloud-art.md) for how to run it and what survives.

| | |
| --- | --- |
| Entry | `run.py`, with `../batch_common/stages.py` |
| Inputs | `source.png` (yours), and `dino/` with the pinned DINOv3 `config.json`, `preprocessor_config.json` and `model.safetensors` (staged by modelpnt) |
| Outputs | `candidate.glb`, `validation.json`, `preview-030.png`, `preview-210.png`, `result.json` |
| GPU | 24 GB or more. A100 first. L4 is borderline and unverified. |
| Gated | `facebook/dinov3-vitl16-pretrain-lvd1689m` always. `briaai/RMBG-2.0` only if `background` names it. |

Why not releasable: nvdiffrast and nvdiffrec are non-commercial, and so is the upstream background model. The owner has accepted that for this recipe, so outputs keep their plain names and `result.json` carries the restriction. The default `background = alpha-only` takes an RGBA cutout and loads no background model, which removes the third blocker and leaves the first two.

Inputs: `source.png` is your own image; upload it to `gs://BUCKET/PREFIX/inputs/source.png`. The three DINOv3 files are listed in the recipe's `[fetch]` section. modelpnt downloads them on your machine with your Hugging Face key, checks each against its pin and puts it in the bucket before the run starts. They never enter the runtime by any other route, and your key never enters it at all. Request access to the gated repository first, then:

```sh
modelpnt secret set HF_TOKEN
modelpnt config set huggingface --key-store HF_TOKEN
modelpnt --recipe recipes/trellis2-512/recipe.ini input plan --bucket BUCKET --prefix PREFIX
```

`colab run --yes` stages whatever `input plan` shows as not verified. The script still checks the two Git blob ids and the weights' SHA-256 against the recipe before using the files.

Untested choices: `background = ZhengPeng7/BiRefNet` (MIT) and `attn_backend = sdpa`.

Pins come from Zombie Zoo's `tools/colab_art/trellis.py` and this repository's earlier worker. One differs from upstream: `flash_attn = 2.8.3` here, 2.7.3 in upstream's `setup.sh`.

Tests: `python -B -m unittest discover -s recipes/trellis2-512`

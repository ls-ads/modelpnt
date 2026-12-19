# hunyuan3d-21

Hunyuan3D 2.1 image to untextured shape, as a `kind = batch` recipe. `owner-accepted`: territory and use restrictions apply. **Passed on RunPod** (RTX 2000 Ada, 2026-12-19, batch `b-3befedfd12e4`): install 3.3 min, load 42.8 s, sample 63.6 s, 420,472 faces, 8.2 GB peak; see [`verified.ini`](../verified.ini). See [Image-to-3D batch recipes](../../docs/cloud-art.md).

| | |
| --- | --- |
| Entry | `run.py`, with `stages.py`, `batch.py`, `py_env.py` and `hunyuan_shape.py` from `../batch_common` |
| Environment | Python 3.10 and torch 2.5.1+cu124, as upstream documents, built in the run's own folder (the image's Python refuses pip installs); the shape package's imports at upstream's `requirements.txt` pins |
| Inputs | `source.png` |
| Outputs | `candidate.glb`, `validation.json`, `preview-030.png`, `preview-210.png`, `result.json` |
| GPU | 10 GB for shape alone, as upstream documents; 8.2 GB measured |
| Weights | `hunyuan3d-dit-v2-1/config.yaml` and `model.fp16.ckpt`, held to its SHA-256 |
| Gated | None |

The [licence](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/blob/main/LICENSE) excludes the European Union, the United Kingdom and South Korea, forbids using outputs to improve another model, and needs a separate licence above a million monthly users. The owner has accepted the use restrictions for this recipe, so outputs keep their plain names and `result.json` carries the restriction. The territory exclusion is different: the script refuses to start until the recipe says `eligible_territory = confirmed`. Nothing can check where you or the runtime are: confirm it only if it is true.

The texture model (`hunyuan3d-paintpbr-v2-1`) is not run.

Tests: `python -B -m unittest discover -s recipes/hunyuan3d-21`

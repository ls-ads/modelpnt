# hunyuan3d-21

Hunyuan3D 2.1 image to untextured shape, as a `kind = batch` recipe for a Colab GPU. `owner-accepted`: territory and use restrictions apply. **Not yet run.** See [Image-to-3D batch recipes](../../docs/cloud-art.md).

| | |
| --- | --- |
| Entry | `run.py`, with `../batch_common/stages.py` |
| Inputs | `source.png` |
| Outputs | `candidate.glb`, `validation.json`, `preview-030.png`, `preview-210.png`, `result.json` |
| GPU | 10 GB for shape alone, as upstream documents. Unverified here. |
| Gated | None |

The [licence](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/blob/main/LICENSE) excludes the European Union, the United Kingdom and South Korea, forbids using outputs to improve another model, and needs a separate licence above a million monthly users. The owner has accepted the use restrictions for this recipe, so outputs keep their plain names and `result.json` carries the restriction. The territory exclusion is different: the script refuses to start until the recipe says `eligible_territory = confirmed`. Nothing can check where you or the runtime are: confirm it only if it is true.

The texture model (`hunyuan3d-paintpbr-v2-1`) is not run.

Tests: `python -B -m unittest discover -s recipes/hunyuan3d-21`

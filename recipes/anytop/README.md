# anytop

AnyTop (2025) is a motion diffusion model that takes a skeleton instead of a fixed body: joint names, the tree and the rest pose go in, a motion for exactly those joints comes out. This recipe hands it a rigged GLB and writes the same GLB back with one animation on its own skeleton: `rigged.glb` in, `animated.glb` out, mesh and skin untouched. A `kind = batch` recipe, `owner-accepted`. **It has run, and the motion it made is not usable**: see the run below.

| | |
| --- | --- |
| Entry | `run.py`, with `rig_motion.py`, `skeleton_names.py` and `stages.py`, `batch.py`, `py_env.py`, `anim.py` from `../batch_common` |
| Inputs | `rigged.glb`: one skin, no bone of zero length |
| Outputs | `animated.glb`, `motion.bvh` and `motion.mp4` (upstream's own files), `preview-1.png` to `preview-4.png`, `validation.json`, `result.json` |
| GPU | `min_vram_gb = 8` (a guard; one run peaked at 1.1 GB); tries L4, A100 |
| Code | `github.com/anytop2025/anytop` at `e780d1575ca0121f29bb53821b309cf564156a95`; its BVH library `github.com/inbar-2344/Motion` at `ac236251f90e5ca37c444c53ad383fc85de6d833` |
| Weights | `Inbar2344/AnyTop` on Hugging Face at `2358c7bc236516f60c50003e56940a3a823ea27d`: five checkpoints of 9 MB and the skeleton file, each checked against a pinned SHA-256; `google-t5/t5-base` at a pinned revision for the joint names |
| Environment | Python 3.8, torch 2.4.1 (cu121), the pip list of upstream's `environment.yaml` |

**No text prompt.** AnyTop is not a text-to-motion model. Its sampler takes a skeleton, a length (at most 9.8 s at 20 frames a second) and a seed; which motion comes out is the seed's choice. The only words it reads are the joint names. So this recipe has no `prompt.txt`, and `seed` in `[params]` is the one handle on the result.

**Licence.** The code is MIT. The checkpoints carry their own terms: non-commercial research only, and no rights to the Truebones Zoo dataset they were trained on. The recipe is marked `owner-accepted`, the mark this repository uses for a model whose terms the owner has to take on, and the restriction travels in every `result.json`. A motion made here is not cleared for a commercial product.

**An unseen skeleton.** Upstream supports one, but from BVH motions of that skeleton: its preprocessing measures the mean and spread of every feature from them, and the sampler works in those units. A bare rig has no motions. This recipe writes the rig's rest pose as a BVH and a short clip that stands still, runs upstream's preprocessing on them, keeps the mean it measures (the rest pose) and fills in the spreads with the median of those upstream published for the skeletons the chosen checkpoint was trained on. That is this recipe's own approximation. Upstream neither documents nor tested it.

**Joint names.** The model reads names, and a rig from an automatic rigger has `bone_0`, `bone_1`. Such a rig is named from its shape in the style of the training skeletons (`Bip01_L_Thigh`, `BN_Tail_01`): legs are the chains that reach the ground, pairs are split left and right, front from rear by where the root sits. `names = keep` in `[params]` sends the rig's own names instead; `front` overrides the facing; `model` overrides the checkpoint, which is otherwise chosen by the number of legs. `validation.json` records every name given.

**Back onto the rig.** Upstream writes a BVH in its own frame and scale. The recipe recovers that placement from the bone offsets, turns each joint's rotation into the rig's local rotations and writes them as one glTF animation with the root's translation. Nothing else in the file changes.

**One rig, RunPod, 2026-12-19.** A textured four-legged creature of 26 numbered joints and 43,835 vertices, on an RTX 3070, twice with the same bytes out: install 171 s and 194 s, weights 11 s and 14 s, generation 29 s (sampling 19 s), peak memory 1.1 GB, about four minutes from start to end. The joints were named as intended and the quadruped checkpoint chosen. The GLB has 120 frames at 20 a second on 26 joints, passes the Khronos validator with the input's one warning, and plays back onto the mesh. The motion is poor. The trunk drifts a fifth of the creature's height forward and rises; the legs swing by about a tenth of its height and stay half folded; no foot comes within 0.03 heights of the ground in any frame (the lowest is 0.12 heights up), so the creature hangs in the air and paddles. The sampler's own joint positions were on average 16% off the rig's bone lengths before upstream's inverse kinematics forced them on, which says the model was not working in units it knew. It is not a walk and not a game animation.

**Tried and dropped.** A second run moved each joint's mean off the rest pose by as far as joints of that name rest from their means in the training skeletons. Bone stretch fell to 12%, but the neck dropped by a third of the creature's height and a joint turned 101 degrees. The simpler statistics stayed.

**Unverified.** That any choice of statistics gives a usable motion for a rig with no motions of its own; the honest fix is motions of that skeleton, which is what upstream asks for. That shape-given names suit anything but a creature on legs under a level trunk. Any rig but the one tried, any checkpoint but `quadropeds`, any seed but 10. Bone twist: rotations come from upstream's inverse kinematics on positions, which leaves the turn about a bone free. Feet are not pinned to the ground afterwards.

## Run

```sh
R=recipes/anytop/recipe.ini
modelpnt --recipe "$R" input send --prefix anim/anytop-01 --name rigged.glb --path rigged.glb
modelpnt --recipe "$R" batch plan --prefix anim/anytop-01 --max-run-s 1800
```

`batch run` with the same arguments and `--yes` spends; `modelpnt batch show` reads it. See [rigging and motion recipes](../../docs/cloud-art.md#rigging-and-motion-recipes).

Tests: `python -B -m unittest discover -s recipes/anytop` (the skeleton tests need numpy)

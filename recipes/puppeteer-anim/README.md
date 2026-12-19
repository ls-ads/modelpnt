# puppeteer-anim

The animation stage of Puppeteer (NeurIPS 2025, `Seed3D/Puppeteer`): a rigged GLB and a video of that same object moving go in, and the GLB comes back with a skeleton animation that follows the video. A `kind = batch` recipe, `owner-accepted`. The facts come from upstream's code at the pinned commit, the Hugging Face file lists, read on 2026-12-19, and one finished RunPod run ([`verified.ini`](../verified.ini)).

**It is an optimiser, not a generator.** It invents no motion. It fits one rotation per joint and frame, by gradient descent, until renders of the rig match the video's colours, silhouette, optical flow, depth and tracked points. The motion comes from the video, and the video has to be of this very mesh: same shape, same texture, same camera, starting in the rest pose. Upstream gets that video by rendering the mesh's first frame and giving it to an image-to-video model; it names a hosted commercial one and pins no open model, so this recipe does not make the video. See [The video](#the-video).

| | |
| --- | --- |
| Entry | `run.py`, with `rig_glb.py` and `stages.py`, `batch.py`, `py_env.py`, `anim.py` from `../batch_common` |
| Inputs | `rigged.glb` (one skinned mesh on one skeleton with one root) and `video.mp4` |
| Outputs | `animated.glb`, `preview-0.png` to `preview-3.png`, `validation.json`, `result.json` |
| GPU | `min_vram_gb = 24` (a guard: see the measured run); RTX 30 and 40 cards, A5000, A6000, A40, L4. Not RTX 50: torch 2.1.1 for CUDA 11.8 has no kernels for them |
| Code | `github.com/Seed3D/Puppeteer` at `1c0f9fc6ad209667a0ec5ceac9b59964938a8b51`, with its `co_tracker`, `Video_Depth_Anything` and `ptlflow` submodules at the commits that commit records. The two rigging submodules are not fetched |
| Weights | `facebook/cotracker3` `scaled_offline.pth` (102 MB), `depth-anything/Video-Depth-Anything-Large` `video_depth_anything_vitl.pth` (1.5 GB), ptlflow's `dpflow-sintel-b44b072c.ckpt` (40 MB), each held to its SHA-256. None of Puppeteer's own checkpoints: those are for rigging |
| Environment | Python 3.10, torch 2.1.1 and torchvision 0.16.1 (cu118), PyTorch3D 0.7.5 from its prebuilt wheel, xformers 0.0.23 from the cu118 index, numpy 1.26.4, `libigl` 2.5.1, OpenCV 4.9.0.80, ffmpeg from `imageio-ffmpeg` |

**Licence.** Puppeteer's code is Apache-2.0. The stage cannot run without CoTracker3 and Video-Depth-Anything-Large, whose weights are both CC BY-NC 4.0, so **the animation it produces is for non-commercial use**; the CoTracker fork's code is CC BY-NC 4.0 as well. The optical-flow checkpoint was trained on MPI Sintel among other datasets, whose terms were not read. Hence `owner-accepted`, with that sentence as the restriction in every `result.json`. Accepting it does not remove it.

**Gates.** None. The weights are public and are fetched by the run itself, without a token.

## What it runs

Upstream's three commands from its `animation` folder, with this recipe's own conversion on either side.

1. **`rigged.glb` to what upstream reads** (`rig_glb.py`). Upstream takes `mesh.obj` and a rig in RigNet's text form, and its skeleton has no rest rotations. The GLB's skinned mesh is put in its rest pose in world space, with joint positions and parents from the node tree and skin weights from `JOINTS_0` and `WEIGHTS_0`.
2. **A proxy mesh for the optimiser.** Upstream rasterises without binning, every face against every pixel, four times a step for every frame, and its own examples have 1,700 to 4,100 faces. A generated mesh has tens of thousands. So the optimiser sees a copy decimated to `proxy_faces` (6,000), with each proxy vertex taking the skin weights of the nearest original vertex and each face one flat colour from the texture. The skeleton is the original.
3. `ffmpeg -i input.mp4 -vf fps=10 imgs/frame_%04d.png`, scaled to `image_size`.
4. `python utils/save_flow.py`: optical flow between neighbouring frames.
5. `python optimization.py --iter 200 --img_size 960 --main_renderer VIEW`: tracks, depth, then the fit.
6. **Upstream's result onto your GLB.** Upstream leaves tensors (`local_quats.pt`, `root_quats.pt`, `root_pos.pt`) and rendered frames, nothing a game loads. Its forward kinematics are replayed and written as one glTF animation: a rotation track for each joint and a translation track for the root, linear, one key per video frame. The input file's mesh, skin, materials and images are copied byte for byte; only the animation is added. A test holds the written animation to upstream's own skinning arithmetic.

`validation.json` then says what the file holds, read back and played: joints, frames, fps, how many joints turn by more than 2 degrees, and for each appendage (a chain ending in a leaf joint: a leg, the tail, the head) how far its tip travels relative to the root, with `limbs_move` true when any does. It does not judge whether the motion is right. The four previews are upstream's own renders of the proxy in the fitted poses.

## The video

Upstream's optimiser assumes all of this, and none of it is checked for you beyond the frame being square:

- **Square**, and scaled to `image_size` on the way in.
- **A white background.** Everything not close to white is taken as the object.
- **Shot from one of upstream's eight cameras**, named by `view`: 2 units from the centre of the mesh after it is scaled to a unit cube, field of view 39.6 degrees. `front` looks at the GLB from +Z. The camera files are in upstream's `animation/utils/cameras`, in Blender's form.
- **The first frame is the rest pose.** The fit holds frame 1 to the rig as it stands and tracks every joint from there.
- **Of this mesh.** A clip of a different animal of the same kind will not do: colours and silhouette are compared pixel for pixel.
- **Short.** One pose is fitted per extracted frame and all frames are optimised at once: 2 to 60 frames at `fps` (10), so up to six seconds.

How upstream makes one: render the mesh from the chosen camera (`python utils/render_first_frame.py`), give that image to an image-to-video model, save the result as `input.mp4`. Its README names Jimeng AI as an example, a hosted commercial service; no open model is named or pinned, so that route is not part of this recipe, and what a video model's terms allow is for whoever uses one.

The live run used a clip rendered in Blender for the purpose: the same rig with a hand-written walk in place (legs swinging in diagonal pairs, the head nodding, the tail swinging), 24 frames at 10 a second, 960 pixels, through upstream's `front_left` camera. That makes the test a round trip: the motion that made the video is known, so what the fit recovered can be measured against it.

## The measured run

One run, RunPod, NVIDIA A40 (48 GB), 2026-12-19, on a generated four-legged creature rigged by `unirig`: 26 joints, 43,835 vertices, 49,167 faces, decimated to a 6,000-face proxy. `view = front_left`, 200 steps, 960 pixels, 24 frames.

| | |
| --- | --- |
| Install | 170 s |
| Weights | 5 s |
| Optical flow | 15 s |
| Tracks, depth and the fit | 2,598 s: 12.7 s a step for 200 steps |
| Peak GPU memory | 21.2 GB, the whole card as `nvidia-smi` saw it |
| Result | 26 joints, 24 keys at 10 a second, 27 tracks; 25 joints turn more than 2 degrees, the largest 24 degrees; all six appendages move |

So allow `--max-run-s 5400` for upstream's settings. 24 GB stays a guard: the peak fits a 24 GB card on paper and none has been tried. The run before it, without xformers, stopped in the depth model asking for 43 GB; that is why xformers is installed.

**What the motion is like.** From the camera the video was shot from, the animated GLB played back in Blender is close to the video: the legs step in the same order, the head nods. Away from that camera it is less right, as the figures below show. Measured against the motion that made the clip, with the mesh scaled so its longest side is 1:

| | Mean joint error | Had nothing moved |
| --- | --- | --- |
| All 26 joints, 24 frames | 0.029 | 0.033 |

The four feet follow the true paths with correlations of 0.41, 0.59, 0.70 and 0.91, and travel 57% to 93% as far as they should. That is the honest size of it: in three dimensions the fit is only a little nearer the truth than the rest pose is, because one camera says little about depth and the depth term is a relative estimate. It is a motion that looks right from one side, not a recovered walk cycle. A real generated video, with changing light and a texture that swims, will be harder than this clean render, not easier.

The run was made from this recipe with two lines changed: `view = front_left`, and `takes = mesh rigged.glb` because the installed modelpnt predated the `rig` role. Neither changes what the script does.

## Limits

- **One view.** The fit sees one camera. What that camera cannot see is not constrained, and upstream lists multi-view supervision as not done.
- **No ground contact, no physics, no loop.** Feet can slide and the last frame does not meet the first.
- **Slow.** Rasterising without binning is why: see the timings above. `iterations`, `image_size` and `proxy_faces` all trade time for fit.
- **One skeleton, one root, one skinned mesh.** Anything else is refused before the GPU is used. Meshes with several primitives on one skin are joined for the optimiser.
- **10 keys a second**, linear. A player interpolates between them.
- **Not RTX 50 cards**, and nothing here has run on Colab.

**Unverified.** Everything the install leaves unpinned (`other_pip`). The Sintel terms. Other cards, frame counts and mesh sizes than the one run.

## Run

```sh
R=recipes/puppeteer-anim/recipe.ini
modelpnt --recipe "$R" input send --bucket my-bucket --prefix anim/creature-01 --name rigged.glb --path rigged.glb --yes
modelpnt --recipe "$R" input send --bucket my-bucket --prefix anim/creature-01 --name video.mp4 --path video.mp4 --yes
modelpnt --recipe "$R" batch plan --bucket my-bucket --prefix anim/creature-01 --max-run-s 5400
```

That prints the plan and the most the run can cost. Add `--yes` to `batch run` to spend, and poll with `modelpnt batch show`. Set `view` in `recipe.ini` to the camera the video was shot from. As shipped the run starts: every pin it needs is set. See [rigging and motion recipes](../../docs/cloud-art.md#rigging-and-motion-recipes).

Tests: `python -B -m unittest discover -s recipes/puppeteer-anim`

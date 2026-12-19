# hunyuanvideo-15-i2v

HunyuanVideo 1.5 (`tencent/HunyuanVideo-1.5`, Tencent's open-weights video model, 8.3 billion parameters) in image-to-video mode: `source.png` and one line of text in `prompt.txt` go in, and `video.mp4` comes out, a few seconds that start from that image. A `kind = batch` recipe, `owner-accepted`. **Passed on RunPod** (A40, 2026-12-19, batch `b-ecab1ef0e106`): 36 minutes from request to result, 28.1 GB peak. The facts come from upstream's README, `checkpoints-download.md`, `generate.py`, pipeline code and licence at the pinned commit, and from the Hugging Face and ModelScope file lists, read on 2026-12-19; and from one finished RunPod run, described under [The measured run](#the-measured-run).

It was written to make the video the [`puppeteer-anim`](../puppeteer-anim/README.md) recipe follows: that recipe fits a rig to a clip of the same mesh moving, and no recipe made the clip. So besides the video this one writes `video-driving.mp4`, cut to what `puppeteer-anim` reads, and three measurements of how well the clip keeps that recipe's assumptions. See [As a driving clip](#as-a-driving-clip).

| | |
| --- | --- |
| Entry | `run.py`, with `drive.py`, `driving_clip.py` and `stages.py`, `batch.py`, `py_env.py`, `anim.py` from `../batch_common` |
| Inputs | `source.png` (square; a transparent cutout is put on white) and `prompt.txt` (one line, at most 400 characters, no `#`) |
| Outputs | `video.mp4`, `video-driving.mp4`, `preview-0.png` to `preview-3.png`, `validation.json`, `result.json` |
| GPU | `min_vram_gb = 24` (a guard: the measured peak was 28.1 GB on a 48 GB card); on RunPod the 48 GB and 80 GB cards. Not RTX 50: torch 2.6.0 for CUDA 12.4 has no kernels for them |
| Code | `github.com/Tencent-Hunyuan/HunyuanVideo-1.5` at `60783e704160023913bee78f0b47036d393d4dfa` |
| Weights | `tencent/HunyuanVideo-1.5` at `9b49404b…`: one transformer of `transformer/480p_i2v`, `480p_i2v_distilled`, `480p_i2v_step_distilled`, `720p_i2v`, `720p_i2v_distilled` (33 GB each) and `vae` (5 GB), each held to its SHA-256 |
| Text encoders | `Qwen/Qwen2.5-VL-7B-Instruct` at `cc594898…` (17 GB, Apache-2.0), `google/byt5-small` at `68377bdc…` (Apache-2.0), and Glyph-ByT5-v2's `byt5_model.pt` from ModelScope `AI-ModelScope/Glyph-SDXL-v2` at `4bfc170a…` (877 MB), every weight file held to its SHA-256 |
| Image encoder | SigLIP so400m, from `hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v` at `5a700ee8…` (857 MB): see [Gates](#gates) |
| Environment | Python 3.10, torch 2.6.0, torchvision 0.21.0 and torchaudio 2.6.0 (cu124), upstream's `requirements.txt`, flash-attn 2.7.4.post1 from its prebuilt wheel |

## Licence

The Tencent Hunyuan Community License Agreement, in the version released with HunyuanVideo 1.5 on 2025-11-21 (`LICENSE` at the pinned commit; the model card says the same). As read:

- **Territory.** It grants rights "for the Territory only", and the Territory is the world without the European Union, the United Kingdom and South Korea. It also says the model, and its outputs, must not be used, reproduced, modified, distributed or displayed outside the Territory. The United States is inside it.
- **No training of other models.** The model and its outputs must not be used to improve any other AI model.
- **Scale.** Anyone whose products had more than 100 million monthly active users in the month before the release must ask Tencent for a licence first. (The 3D and motion licences say one million.)
- **Acceptable use.** Among twenty points: no military use, and nothing generated may be placed in public without saying plainly that it is machine-generated.
- **Passing the model on** needs a copy of the agreement, a notice file and a statement that Tencent is not behind the service. This recipe passes nothing on: each run downloads from Tencent.
- **Outputs.** Tencent claims no rights in them; the user is responsible for them. The restrictions above still apply to them.

The owner has accepted these, so the recipe is `owner-accepted` and the sentence in `recipe.ini` travels in every `result.json`. The territory is not something acceptance covers: the run refuses until `eligible_territory = confirmed` is written in the recipe, and that is only true if you and the runtime are outside those places. On RunPod a run of this recipe is placed in named Secure Cloud data centers outside them without being asked ([where it runs](../../docs/cloud-art.md#on-runpod)).

Two further things in the restriction sentence are not Tencent's: the image encoder's source, below, and Glyph-ByT5-v2, whose model card states no licence.

## Gates

None is used, and one was avoided. Upstream's `checkpoints-download.md` takes the SigLIP image encoder from `black-forest-labs/FLUX.1-Redux-dev`, which is gated and under the FLUX.1 [dev] Non-Commercial License. The same two folders, `image_encoder` and `feature_extractor`, are public in `hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v`, the repository upstream's own README points to for diffusers, and this recipe pins that copy. The weights file there has the size of the gated one to the byte and the preprocessor file is the same; Hugging Face hides the gated file's SHA-256 from anyone not admitted, so that the bytes are the same was not checked. The weights are Google's SigLIP so400m vision tower, which Google publishes as Apache-2.0. Both points are `UNVERIFIED` in `recipe.ini`. Everything is fetched by the run itself, without a token.

## What it runs

Upstream's `generate.py`, with super resolution and the prompt rewriter off: the first loads a second 33 GB transformer, the second calls a hosted model. Upstream starts it with `torchrun` and takes the prompt as an argument. Here `drive.py` reads the prompt from a file and calls upstream's own `main()` inside the process, so no command line holds the text. Around that call it does four things the command has no option for; the file says why for each:

- sets the five environment variables `torchrun --nproc_per_node=1` would;
- writes `guidance` and `flow_shift` into upstream's table of defaults;
- has the text encoder loaded in half precision, the precision upstream converts it to a line later, so its load takes 17 GB of system memory and not 33;
- times the pipeline call apart from the loading.

Upstream's own log prints the prompt, and the log is uploaded with the run. The prompt is in no other file.

**The frame.** In image-to-video mode upstream takes the frame's shape from the image, not from an option. A square image gives 640 by 640 at `480p` and 960 by 960 at `720p`. This recipe refuses an image that is not square. Clips are 24 frames a second; `frames` is one more than a multiple of four, and 121 (five seconds) is what upstream calls optimal.

**Params.** `resolution`, `variant`, `steps`, `guidance`, `flow_shift`, `frames`, `seed` and `offload`. As shipped they are upstream's defaults for the standard 480p model: 50 steps, guidance 6, flow shift 5, 121 frames, seed 123. `variant = cfg-distilled` needs `guidance = 1` and halves the work per step; `variant = step-distilled` (480p only) needs `guidance = 1`, 8 to 12 steps and `flow_shift = 7`. `resolution = 720p` wants `flow_shift = 7`. Only the shipped values have run.

**Memory.** `offload = model` keeps each model off the card until its turn and puts the transformer on it whole while it samples. `offload = group` is upstream's own choice below 60 GB and what its "14 GB at least" refers to: the transformer goes to the card block by block, which upstream says takes much more system memory. It has not run here. `none` puts everything on the card at once.

## As a driving clip

`puppeteer-anim` assumes a square video, a white background, a camera that does not move, and a first frame in the rig's rest pose, and reads at most 60 frames at 10 a second. A video model promises none of that; the prompt can only ask. So:

- `video-driving.mp4` is `video.mp4` cut to the frame nearest each tenth of a second, from the first, for at most 60 frames: 51 frames for the default five seconds. Stage it as that recipe's `video.mp4`.
- `validation.json` (repeated in `result.json`) carries `fitness`, measured over every frame of `video.mp4`:

| | What it is |
| --- | --- |
| `border_white` | The share of the frame's outer band (6% of the side) that is white, a pixel being white when its darkest channel is at least 235: first frame, last, lowest and mean, with the band's mean colour at both ends, and the share of the whole frame that is white at both ends |
| `camera` | The subject's bounding box (everything more than 40 levels from that frame's own background, so a background that has greyed is still background) against the first frame's: how far its centre drifts, as a share of the frame's side, and how its diagonal grows or shrinks. A pan moves the box; a zoom resizes it |
| `first_frame` | Frame 0 against `source.png` brought to the frame's size: mean absolute difference in levels of 255, PSNR, and the overlap of the two subjects |

They are measurements and not a verdict. A subject that walks out of place moves its box exactly as a pan would, and a dark enough shadow under the feet stretches the box. Look at the four previews.

## The measured run

One run, RunPod Secure Cloud, NVIDIA A40 (48 GB) in `CA-MTL-1` (Canada), 2026-12-19, batch `b-ecab1ef0e106`, from this recipe with one line changed (`eligible_territory = confirmed`). The image was a 960-pixel render of a generated four-legged creature on white, in its rest pose; the prompt asked for a walk in place, a locked camera and a plain white background with no shadows.

| | |
| --- | --- |
| Install | 155 s |
| Weights | 102 s for 58 GB, every digest matching its pin |
| Generate | 1,896 s: 92 s loading, 1,803 s in the pipeline, about 35 s a step for 50 steps with guidance (two passes a step) |
| Request to result | 36 minutes, about $0.36 at $0.59 an hour |
| Peak GPU memory | 28.1 GB, the whole card as `nvidia-smi` saw it; 24.6 GB allocated by torch |
| Video | 121 frames, 640 by 640, 24 a second, 5.04 s, 252 kB; `video-driving.mp4` 51 frames at 10 a second |
| Environment | Python 3.10.18, torch 2.6.0+cu124, diffusers 0.35.0, transformers 4.57.1, flash-attn 2.7.4.post1 |

| Fitness | |
| --- | --- |
| Border white | 1.000 in the first frame, 0.992 in the last, never below 0.990. But the band's mean colour goes from 253.9 to 237.8 |
| Camera | The box's centre drifts 0.035 of the frame's side at most (0.024 at the end); its diagonal stays between 0.98 and 1.03 of the first frame's |
| First frame | Mean absolute difference 1.57 levels of 255, PSNR 39.3 dB, subject overlap 0.995 |

**What the clip is like.** The animal stays the same animal: shape, horns and coat hold from the first frame to the last. It stays in the middle of the frame at the same size and steps through a walk, the legs lifting in turn; the camera does not pan or zoom. What the prompt did not get is the background. Within the first five frames it turns from white to a flat light grey, about 238 of 255, and stays there, and a soft shadow appears on the ground under the feet. The border figure above hides this because 238 is just over the line this recipe calls white. `puppeteer-anim` takes everything not close to white as the object, so a clip like this one may need its background lifted back to white first; nothing here does that, and that recipe has not been run on this clip.

The camera figures in the table were computed from this run's `video.mp4` after the run, with `driving_clip.py` as it now stands. The run itself measured the box as everything darker than white, and the greyed background made that box grow to 1.38 times its size while the animal had not moved; the measure was changed to follow what stands apart from each frame's own background. The other two measures are the run's own.

## Limits

- **The camera and the background are asked for, not set.** The model has no option for either, and the one run greyed the background and added a shadow against the prompt.
- **The clip is not of the mesh.** It starts from a render of it and the model redraws every later frame: texture and proportions can drift, and `puppeteer-anim` compares pixels.
- **`video.mp4` is upstream's own encoding** (libx264 at imageio's default quality), and `video-driving.mp4` is cut from it, not from the frames in memory.
- **No loop**, no sound, and five seconds is what the model is trained for.
- **Not on Colab**, and only the shipped params have run.

**Unverified.** Everything `recipe.ini` marks so: the image encoder's bytes and licence, Glyph-ByT5-v2's licence, what the install leaves unpinned, the system memory figure, group offloading and its 14 GB, the other variants and 720p.

## Run

```sh
R=recipes/hunyuanvideo-15-i2v/recipe.ini
modelpnt --recipe "$R" input send --bucket my-bucket --prefix video/creature-01 --name source.png --path first-frame.png --yes
modelpnt --recipe "$R" input send --bucket my-bucket --prefix video/creature-01 --name prompt.txt --path prompt.txt --yes
modelpnt --recipe "$R" batch plan --bucket my-bucket --prefix video/creature-01 --max-run-s 5400
```

That prints the plan, where the Pod would be and the most the run can cost. Add `--yes` to `batch run` to spend, and poll with `modelpnt batch show`. As shipped the run refuses to start until the territory is confirmed.

Tests: `python -B -m unittest discover -s recipes/hunyuanvideo-15-i2v`

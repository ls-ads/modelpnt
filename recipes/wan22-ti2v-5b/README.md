# wan22-ti2v-5b

Wan 2.2 TI2V-5B (`Wan-AI/Wan2.2-TI2V-5B`, code `Wan-Video/Wan2.2`) makes a short video from one picture and one line of text: the picture is the first frame, the text says how it moves. `source.png` and `prompt.txt` in, `video.mp4` out, square, with a second file cut down for the rig-animation recipe and three measurements of whether the clip can drive a rig. A `kind = batch` recipe, `releasable`. **Passed on RunPod** (RTX A5000, 2026-12-19, batch `b-71c8d5980b21`): see [The measured run](#the-measured-run). The other facts come from upstream's code and licence at the pinned commit and the Hugging Face file list and model card, read on 2026-12-19.

| | |
| --- | --- |
| Entry | `run.py`, with `wan_infer.py`, `clip_check.py` and `stages.py`, `batch.py`, `py_env.py`, `anim.py` from `../batch_common` |
| Inputs | `source.png`: a square picture. `prompt.txt`: one line, at most 400 characters, no `#` |
| Outputs | `video.mp4` (928 x 928, 121 frames at 24 a second), `video-driving.mp4` (the same clip at 10 frames a second, 60 at most), `preview-0.png` to `preview-3.png`, `validation.json`, `result.json` |
| GPU | `min_vram_gb = 24` (upstream's figure, and the measured run filled a 24 GB card); RTX A5000, 3090, 4090, A6000, A40. Not RTX 50: torch 2.5.1 for CUDA 12.4 has no kernels for them |
| Code | `github.com/Wan-Video/Wan2.2` at `1ea34ff48f87168174e12956e200b1d908b1c5ff` |
| Weights | `Wan-AI/Wan2.2-TI2V-5B` at `921dbaf3f1674a56f47e83fb80a34bac8a8f203e`: `Wan2.2_VAE.pth` (2.8 GB), `models_t5_umt5-xxl-enc-bf16.pth` (11.4 GB), the transformer in three safetensors parts (20 GB) and the tokenizer, each large file held to the SHA-256 Hugging Face lists. About 34 GB |
| Environment | Python 3.10, torch 2.5.1 and torchvision 0.20.1 (cu124), flash-attn 2.7.4.post1 from its own release wheel, diffusers 0.34.0, transformers 4.51.3, accelerate 1.9.0, numpy 1.26.4, ffmpeg from `imageio-ffmpeg` |

**Licence.** `LICENSE.txt` at the pinned commit is the Apache License 2.0, word for word, and the model card's licence field says `apache-2.0`. The Hugging Face repository itself holds no licence file. Upstream's README and model card add a sentence beside the grant: they claim no rights in what you generate, and say use of the models "must not involve sharing any content that violates applicable laws, causes harm to individuals or groups, disseminates personal information intended for harm, spreads misinformation, or targets vulnerable populations". That is not in the licence text; whether it binds beyond it was not judged, and it is recorded as `use_policy` among the unverified pins so it travels in every `result.json`. The text encoder is Google's umT5-XXL as Wan redistributes it; its own terms were not read separately.

**Gates.** None. The weights are public and are fetched by the run itself, without a token.

## What it runs

Upstream's `WanTI2V` class, through `wan_infer.py` instead of upstream's `generate.py`. Three things differ from that script, and nothing else:

- **The prompt is read from a file.** `generate.py` takes it as an argument, where a process list shows it, and puts it in the output's file name.
- **The frame is square.** For this model `generate.py` accepts only `1280*704` and `704*1280`, and what it hands on from them is an area: the frame follows the picture's shape inside that area. With a square picture and upstream's area that gives 960 x 928. Here the area is `size` squared, so upstream's own arithmetic gives `size` x `size`; 928 is the largest multiple of 32 whose square fits inside 704 x 1280. A square is not a size upstream names (`square_size` among the unverified pins).
- **Only the TI2V path is imported.** `import wan` loads the speech and animation pipelines, which need `decord`, `peft`, `librosa` and more. The package is entered without its `__init__`, and only what this model imports is installed: not `torchaudio`, `opencv-python` or `dashscope`.

The options are those of upstream's single-GPU command, `--offload_model True --convert_model_dtype`, with its defaults for this model from `wan/configs/wan_ti2v_5B.py`: 121 frames at 24 a second, 50 steps, guidance 5.0, shift 5.0, the UniPC solver, and upstream's own negative prompt. The seed is fixed (42) where upstream draws one at random. `t5_cpu = false` keeps the text encoder on the card and moves it off before sampling, which is `generate.py`'s default; upstream's 24 GB command line adds `--t5_cpu`, and `t5_cpu = true` does the same.

A transparent picture is put on white first: upstream's `convert("RGB")` would show whatever colour lies under the transparency. A picture that is not square is refused. Upstream scales the picture to the frame with Lanczos.

flash-attn is not optional: upstream's transformer calls it directly. It is installed from flash-attn's own release wheel for Python 3.10, torch 2.5 and CUDA 12, held to a SHA-256, so nothing is compiled. The two `.pth` checkpoints are pickles, which torch 2.5.1 loads in full; both are held to their digests before that.

## Fit to drive a rig

[`puppeteer-anim`](../puppeteer-anim/README.md) fits a skeleton to a video and assumes a white background, a camera that does not move, and a first frame that is the picture the mesh was rendered to. No video model promises those, so `clip_check.py` measures them on the frames read back from `video.mp4`, and `validation.json` holds the numbers under `fitness`:

| Measurement | What is measured | Counted as holding when |
| --- | --- | --- |
| `background` | The share of the frame's outer ring (4% of its side) that is white, frame by frame, the ring's brightness, and the share of the whole frame that is not white | at least 99% of the ring is white in every frame |
| `camera` | The subject's bounding box: how far its centre travels, in frame sides, and how its size changes against frame 0 | the centre moves at most 0.03 and the size changes at most 8% |
| `first_frame` | Frame 0 against the input picture at the frame's size: mean absolute difference and PSNR | the mean difference is at most 0.03 |

The thresholds are this recipe's own choices. `fit_to_drive_a_rig` is true when all three hold. None of it judges the motion: whether the subject moves as asked, keeps its shape or grows a limb is for a person looking at the previews. The camera measurement cannot tell a camera that moves from a subject that does: a creature that steps toward the lens reads as a zoom.

`video-driving.mp4` is the source frame nearest each tenth of a second, never blended, 60 at most: upstream's 121 frames become 51. A longer clip is cut there, not sped up. It is the same size as `video.mp4`; `puppeteer-anim` scales it itself.

## The measured run

One run, RunPod Secure Cloud, NVIDIA RTX A5000 (24 GB), CA-MTL-1, 2026-12-19, batch `b-71c8d5980b21`. The picture was a 960-pixel render of a generated four-legged creature in its rest pose on white; the prompt asked for a walk in place, a locked-off camera and a plain white background. Defaults throughout: 928 pixels, 121 frames, 50 steps, seed 42.

| | |
| --- | --- |
| Install | 135 s |
| Weights (34 GB) | 51 s |
| Generate | 1,004 s: 99 s loading, 0.7 s encoding the text, 822 s for the 50 steps (16.0 s a step), 70 s decoding |
| Whole run | 1,209 s from the start of the script to its end; about 22 minutes of Pod at $0.27 an hour, so about $0.10 |
| Peak GPU memory | 24,015 MiB of the card's 24,564 by `nvidia-smi`; 23.8 GB by torch's own count, reached while decoding |
| Peak process memory | 32.5 GB |
| `video.mp4` | 928 x 928, 121 frames, 24 a second, 5.1 MB |
| `video-driving.mp4` | 51 frames at 10 a second, 6.0 MB |

| Measurement | Result |
| --- | --- |
| `background` | holds: every ring pixel white in all 121 frames, ring brightness 0.995 to 0.999. The part of the frame that is not white grows from 19.7% to 24.1% |
| `camera` | does not hold: the subject's box centre travels 0.049 of a frame side and the box grows 10.4% by the last frame |
| `first_frame` | holds: mean difference 0.0056, PSNR 42.5 dB |
| `fit_to_drive_a_rig` | false |

**What the clip shows**, from the four previews (frames 0, 40, 80, 120). The background stays plain white with no shadow and no floor. Frame 0 is the input. The creature does step: the legs are in a different position in each preview, with a front leg lifted and a hind leg crossing. It does not stay the same object. By frame 40 the head has turned from profile to face the camera, the two horns have become a single upright one, the beard is gone and the stylised tufts of the coat have turned into softer, more photographic fur; by frame 120 the head is back in profile with both horns and the beard, and the whole animal is about a tenth larger and further right than it began. So the measured camera failure is the subject drifting toward the lens or a slow push in; the two cannot be told apart from the box.

For `puppeteer-anim` that is a poor driving clip: it compares colours and silhouette pixel for pixel against renders of one fixed mesh, and this subject changes its head, its horns and its texture on the way. One seed and one prompt were tried. Whether another seed, fewer frames or a prompt naming the head would hold the shape is not known.

The run was made from this recipe before the flash-attn wheel's digest was pinned: that run reported the digest, and it is pinned now. Nothing else the script reads has changed.

## Limits

- **A 24 GB card is the floor, with almost nothing to spare.** The measured peak was half a gigabyte under the card's size, at the default frame and length. A larger frame is refused; a longer clip (`frames` up to 161) has not been tried.
- **32.5 GB of process memory** at the peak of the measured run, with the transformer and the text encoder both loaded. Its host had far more; a Pod with 32 GB or less would likely fail there, and modelpnt does not choose a Pod by its memory.
- **Slow on an A5000**: 16 s a step, 17 minutes for the clip. Upstream's "under 9 minutes" names no card.
- **The subject is redrawn, not moved.** Nothing holds the model to the picture after frame 0.
- **English or Chinese prompts**, one line. Upstream's prompt extension (a hosted service or a second language model) is not used.
- **Square pictures only**, and nothing here has run on Colab.

**Unverified.** That a square frame is within what the model was trained for (`square_size`). The use sentence beside the licence (`use_policy`). Everything the install leaves unpinned (`other_pip`). Other cards, sizes, lengths, seeds and prompts than the one run.

## Run

```sh
R=recipes/wan22-ti2v-5b/recipe.ini
modelpnt --recipe "$R" input send --bucket my-bucket --prefix video/creature-01 --name source.png --path first-frame.png --yes
modelpnt --recipe "$R" input send --bucket my-bucket --prefix video/creature-01 --name prompt.txt --path prompt.txt --yes
modelpnt --recipe "$R" batch plan --bucket my-bucket --prefix video/creature-01 --max-run-s 3600
```

That prints the plan and the most the run can cost. Add `--yes` to `batch run` to spend, and poll with `modelpnt batch show`. As shipped the run starts: every pin it needs is set. `video-driving.mp4` is what to stage as `video.mp4` for `puppeteer-anim`, after reading `fitness` and looking at the previews.

Tests: `python -B -m unittest discover -s recipes/wan22-ti2v-5b`

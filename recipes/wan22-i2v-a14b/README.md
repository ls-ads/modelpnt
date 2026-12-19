# wan22-i2v-a14b

Wan 2.2 I2V-A14B (`Wan-AI/Wan2.2-I2V-A14B`) turns one image and one line of text into a short video that starts on that image: `source.png` and `prompt.txt` in, `video.mp4` out. A `kind = batch` recipe, `releasable`. It exists to make the driving clip [`puppeteer-anim`](../puppeteer-anim/README.md) needs and upstream of that recipe leaves to a hosted service: render the mesh's first frame, give it here with a prompt, and hand the result on. The facts come from upstream's README, `generate.py`, `wan/image2video.py`, configuration and licence at the pinned commit, the model card and file list on Hugging Face, read on 2026-12-19, and one finished RunPod run ([The measured run](#the-measured-run)).

| | |
| --- | --- |
| Entry | `run.py`, with `wan_driver.py`, `clip_fitness.py` and `stages.py`, `batch.py`, `py_env.py`, `anim.py` from `../batch_common` |
| Inputs | `source.png`: the first frame, square. `prompt.txt`: one line, at most 400 characters, no `#` |
| Outputs | `video.mp4`, `video-driving.mp4`, `preview-0.png` to `preview-3.png`, `validation.json`, `result.json` |
| GPU | `min_vram_gb = 48`: a 48 GB card at 480P, which the measured run nearly filled. The host needs more memory than the card: see [Memory](#memory) |
| Code | `github.com/Wan-Video/Wan2.2` at `1ea34ff48f87168174e12956e200b1d908b1c5ff` |
| Weights | `Wan-AI/Wan2.2-I2V-A14B` at `206a9ee1b7bfaaf8f7e4d81335650533490646a3`, 126 GB: two 14B experts of six shards each (57 GB each), the umT5-XXL text encoder (11.4 GB), the Wan 2.1 VAE (0.5 GB). Every Git LFS file is held to the SHA-256 Hugging Face lists for it |
| Environment | Python 3.10, torch 2.6.0 and torchvision 0.21.0 (cu124), flash-attn 2.7.4.post1 from its official wheel, diffusers 0.34.0, transformers 4.51.3, numpy 1.26.4, ffmpeg from `imageio-ffmpeg` |

**Licence.** Apache-2.0, for code and weights both: the repository's `LICENSE.txt` at the pinned commit is the Apache License 2.0, and the model card states `license: apache-2.0`. The card says the authors claim no rights over generated content, and asks that the model not be used to share content that breaks the law, harms people or spreads misinformation. That is a statement about use beside the licence, not a term added to it, so the recipe is `releasable` with no restriction sentence. The card links a `LICENSE.txt` that the Hugging Face repository does not hold; the text read is GitHub's. The text encoder and VAE ship in the same repository under the same statement.

**Gates.** None. Everything is public and fetched by the run itself, without a token, at pinned revisions.

## What it runs

Upstream's README command for one GPU, with its offload options and every sampling choice stated:

```sh
python generate.py --task i2v-A14B --size 480*832 --ckpt_dir CKPT --offload_model True --convert_model_dtype \
  --image first-frame.png --prompt "..." --frame_num 81 --sample_steps 40 --sample_shift 5.0 \
  --sample_guide_scale 3.5 --base_seed -1 --save_file clip.mp4
```

It is started through `wan_driver.py`, which changes nothing of upstream's: it reads the prompt from a file and hands it to upstream's own argument parser inside the process, so the text is on no command line, drops the two log lines that would repeat it, and records what upstream's command does not say: the seed it drew, how long loading and sampling took, and peak memory.

- **Size.** For image to video upstream's `--size` is an area, and the frame keeps the input image's shape. A square image at `480*832` gives 624 by 624 pixels. `source.png` must be square; anything transparent in it is laid on white first, because upstream's own conversion would turn it black.
- **Length.** 81 frames at 16 a second, a little over five seconds, upstream's default. `frames` is 4n+1.
- **Seed.** Upstream's default, `-1`, draws one; `validation.json` records it, and writing it back as `seed` asks for the same noise.
- **Negative prompt.** Upstream's own, from its configuration. `generate.py` has no option for another.
- **No prompt extension.** Upstream can rewrite the prompt with a hosted service or a local language model; neither is used.

Then the clip is read back frame by frame with ffmpeg and:

- `video-driving.mp4` is written: the same clip at 10 frames a second, at most 60 frames, the first frame first, nearly lossless. That is the form `puppeteer-anim` reads.
- four stills are kept as `preview-0.png` to `preview-3.png`: the first frame, the last and two between.
- `validation.json` records frames, frames a second, size, seed, steps, load and sampling time, peak GPU memory (nvidia-smi samples of the whole card, and torch's own count), the process's peak host memory, and three measurements of the clip as a driving clip.

## Fitness as a driving clip

`puppeteer-anim` fits a rig to the video pixel by pixel and assumes a white background, a camera that does not move and a first frame that is the rest pose. Nothing can make a video model honour that, so `clip_fitness.py` measures it, cheaply:

| Measurement | What is read | Verdict, by this recipe's own threshold |
| --- | --- | --- |
| Background | The outer 4% band of each frame: its mean level, and the share of its pixels with every channel at 235 or more. The lowest frame is named | `background_stays_white`: at least 99% of the band white in the worst frame |
| Camera | The subject's bounding box in each frame against frame 0: how far its centre moves, as a share of the frame's side, and how its width and height change; how much the band changes | `camera_appears_fixed`: centre within 3%, width and height within 10%, the background white, the subject always present |
| First frame | Frame 0 against the input image at the video's size: mean absolute difference of 255, PSNR, overlap of the two silhouettes | `starts_on_the_input`: silhouette overlap at least 0.90 and a mean difference of at most 10 |

These are arithmetic on pixels and a first sieve for a person. A walk in place moves the box a little under a perfectly still camera; a shadow counts as subject; a subject that reaches the edge reads as a background that is not white. None of them judges the motion: whether the creature walks is for whoever looks at the previews.

## Memory

Upstream's README says its single-GPU command "can run on a GPU with at least 80GB VRAM". Its own table of measurements, for that command with `--offload_model True --convert_model_dtype`, gives a peak of 41.0 GB at 480P and 59.7 GB at 720P, and 810 seconds on an A100 at 480P. The run here peaked higher at 480P: 43.9 GB by torch's count and 46.0 GB of the whole card. So `min_vram_gb` is 48, and the script refuses the two 720P sizes on a card under 60 GB.

The card is not the only limit. Offloading means both 14B experts are loaded into host memory and wait there, each about 28 GB once converted to bfloat16, with the 11 GB text encoder beside them, and each expert is read as 57 GB of float32 before it is converted. Upstream states no host memory figure; the run here peaked at 77 GB for the process. `validation.json` records that peak and what the machine had. `runpod_gpus` names the type that ran and the 80 GB types. The cheaper 48 GB types (A40, RTX A6000) are left out because their hosts are believed to come with about 50 GB of memory, a figure remembered from RunPod's listings and not read for this recipe; they have not been tried.

## The measured run

One run, RunPod Secure Cloud, NVIDIA L40S (48 GB), 2026-12-19, batch `b-eb7217f97526`: a 960-pixel render of a four-legged creature in its rest pose on white, with a prompt asking for a walk in place, a locked-off camera and a plain white background. Shipped settings; upstream drew seed 26054754534558142.

| | |
| --- | --- |
| Install | 119 s |
| Weights | 127 s to download 126.2 GB and hash every file |
| Loading the models | 83 s |
| Sampling | 1,070 s: 40 steps at about 25.4 s a step, with text encoding and the VAE |
| Peak GPU memory | 46.0 GB of the card's 48.3 GB as `nvidia-smi` saw it; 43.9 GB allocated by torch's own count. Upstream's table says 41.0 |
| Peak host memory | 77.0 GB for the process, on a host that allowed the container 188 GB |
| Result | 81 frames of 624 by 624 at 16 a second, 2.5 MB; `video-driving.mp4` has 51 frames at 10 a second |

About 24 minutes of Pod time. The fitness figures:

| | |
| --- | --- |
| Background | 99.98% of the outer band white in the worst frame (frame 49), 100% on average; band level 252.6 to 253.1 of 255. `background_stays_white`: true |
| Camera | The subject's box centre moves at most 4.4% of the frame's side and ends 2.6% to the left; its width runs from 0.835 to 1.026 of frame 0's and its height from 0.951 to 1.084; the band changes by at most 1.1 of 255. `camera_appears_fixed`: false, on the width |
| First frame | Mean absolute difference 3.4 of 255, PSNR 34.0 dB, silhouette overlap 0.997. `starts_on_the_input`: true |

**What the clip is like**, from the four stills and a sheet of every fourth driving frame. The creature stays where it stands and steps: fore and hind legs lift and plant in turn through the clip, a walk in place and not a slide. The background stays plain white with no shadow, floor or scenery. Nothing in the stills shows the camera moving; the box narrows because the animal itself turns, which the camera measurement cannot tell from a camera move. Over the five seconds it swings its head from profile to facing the viewer and its body yaws a little the same way, so the last frame is not the pose of the first, and the far horn and far side of the face, unseen in the input, are invented. Fur, colour and proportions hold; the hooves are the weak part, their cloven tips changing shape from frame to frame and two legs sometimes merging behind one another. For `puppeteer-anim` that means usable leg motion with a head turn and body yaw it will try to fit as well, on a subject whose texture is no longer pixel for pixel the mesh's. Whether its fit follows this clip has not been tried.

**What was tried.** The first Pod was a Community Cloud L40S (batch `b-d4d9c6f44c12`). Its downloads fell under 1 MB/s during the install, so 126 GB of weights could not have arrived in the time allowed, and it was stopped after about twelve minutes without reaching the weights. The second, on Secure Cloud, is the run above. No 80 GB card was needed. The cheaper 48 GB types were not tried: if their hosts have the 50 GB of memory they are believed to, the measured host peak of 77 GB says they would not hold both experts.

The run was made from this recipe with two lines changed: `produces = motion` and `product = motion video.mp4`, because the installed modelpnt predated the `video` kind. Neither changes what the script does.

## Limits

- **A video model, not a renderer.** It was asked for a fixed camera and a white background in words. It may pan, zoom, add a shadow or a floor, change the subject's proportions or texture between frames, or hardly move at all. The fitness figures say which of those pixels can show; the previews show the rest.
- **One clip per run, one seed.** A different seed gives a different clip. Nothing here picks the best of several.
- **126 GB of weights are downloaded by every run** on a fresh Pod: no cache is kept between Pods.
- **480P is what has run.** 720P needs a card of 60 GB or more and has not been tried here.
- **RunPod only.** Colab's A100 has 40 GB, under the minimum.

**Unverified.** Everything the install leaves unpinned (`other_pip`). Other cards, sizes, frame counts and step counts than the one run. How little host memory is enough. That `puppeteer-anim` can follow a clip made this way.

## Run

```sh
R=recipes/wan22-i2v-a14b/recipe.ini
modelpnt --recipe "$R" input send --bucket my-bucket --prefix video/creature-01 --name source.png --path first-frame.png --yes
modelpnt --recipe "$R" input send --bucket my-bucket --prefix video/creature-01 --name prompt.txt --path prompt.txt --yes
modelpnt --recipe "$R" batch plan --bucket my-bucket --prefix video/creature-01 --max-run-s 4200
```

That prints the plan and the most the run can cost. Add `--yes` to `batch run` to spend, and poll with `modelpnt batch show`. As shipped the run starts: every pin it needs is set. For `puppeteer-anim`, stage `video-driving.mp4` as its `video.mp4`, with the rig the first frame was rendered from and `view` set to the camera of that render.

Tests: `python -B -m unittest discover -s recipes/wan22-i2v-a14b`

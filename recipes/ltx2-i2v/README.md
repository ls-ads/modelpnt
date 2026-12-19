# ltx2-i2v

Lightricks' LTX-2.3 as an image-to-video step: a first frame and one line of text go in, and a short, square, silent clip that starts on that frame comes out. A `kind = batch` recipe, `owner-accepted`. It exists to make the driving clip [`puppeteer-anim`](../puppeteer-anim/README.md) reads, and it measures each clip against what that recipe assumes. The facts come from upstream's code at the pinned commit, the licence files in that repository and the Hugging Face file lists, all read on 2026-12-19, and from the RunPod run under [The measured run](#the-measured-run).

| | |
| --- | --- |
| Entry | `run.py`, with `ltx_generate.py`, `clip_check.py` and `stages.py`, `batch.py`, `py_env.py`, `anim.py` from `../batch_common` |
| Inputs | `source.png` (square; the object on white, in the pose the clip starts from) and `prompt.txt` (one line of English, at most 400 characters) |
| Outputs | `video.mp4`, `video-driving.mp4`, `preview-0.png` to `preview-3.png`, `validation.json`, `result.json` |
| GPU | `min_vram_gb = 40`, a guard: upstream publishes no figure for the 22B model, and the one measured peak is 26.8 GB on a 48 GB card. 160 GB of disk |
| Code | `github.com/Lightricks/LTX-2` at `c3a7efb18256cba2d76cc32f5b47811d7c9ad642`: its `ltx-core` and `ltx-pipelines` packages |
| Weights | `Lightricks/LTX-2.3` at `c1521179de480464f366a98a9d9b2acc4cc097b9`: `ltx-2.3-22b-distilled-1.1.safetensors` (46 GB) and `ltx-2.3-spatial-upscaler-x2-1.1.safetensors` (1 GB). Gemma 3 12B, the text encoder, from `Lightricks/LTX-2` at `64f65d09e0b76c96202b5bc09997673184cf9b5d` (eleven shards, 49 GB, and the tokenizer). Every weight file is held to the SHA-256 Hugging Face lists, and the encoder is then written again in bf16 for the 48 GB card |
| Environment | Python 3.12, torch 2.8.0, torchvision 0.23.0 and torchaudio 2.8.0 (cu128), transformers 5.14.1, PyAV 19.1.0 |

## Which model, and why not the newest

Lightricks has two image-to-video models with published weights, both run by the same code repository:

- **LTX-2.5** (`Lightricks/LTX-2.5`, November 2026) is the newest. Its weights are **gated** on Hugging Face: the files cannot be read until the account holder accepts the LTX-2.x Community License Agreement on the model page. That is the owner's act and nobody else's, and `modelpnt input plan` showed the configured key has not been granted access. modelpnt also sends no Hugging Face key to a runtime, so gated files would have to be downloaded on the owner's machine and staged in the bucket: about 66 GiB for the distilled pipeline.
- **LTX-2.3** (`Lightricks/LTX-2.3`, 22B parameters) is not gated, and is what this recipe runs. Upstream calls it legacy and still supports it in every pipeline.

LTX-2.5 is a different recipe, not a pin change: its weights are one file per component, its text encoder is Gemma 4, its licence is another document with further terms (see below), and its default video decoder wants torch 2.13 on CUDA 13.2. What would be pinned, from Hugging Face on 2026-12-19, revision `69ecadd4932572caf956135d41cbcdbd697aa442`:

| File | SHA-256 |
| --- | --- |
| `diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors` (42 GB) | `31eb3cad89b9e54e99dd3baf286f70825ac4f6c660a70d9184d895be76d7bff4` |
| `text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors` (26 GB) | `ef7243612fdae7a75cb4d5cee9433e81380675fb6c213bd98ae74a9cd16561d1` |
| `vae/ltx-2.5-video-vae-conv-bf16.safetensors` (1.5 GB, the decoder that needs no extra dependency) | `685b06ee3d9b2039647698fc4ea33175112462fc374e2777312c907897dfce8d` |
| `vae/ltx-2.5-audio-vae-bf16.safetensors` (0.4 GB) | `c52733d37f6a7fb7949c3dc0fb468c6cb2169e4d836983a73babb9f0d54837a5` |
| `latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` (1 GB) | `eb5a71fe4068ee87ccdb1c3aa635e547ca76bd2d30ae20ae889f2c325c0677e8` |

## Licence

Upstream's code is Apache-2.0. The weights are not: LTX-2.3 is under the **LTX-2 Community License Agreement** (`LICENSE-2` in the code repository, dated 5 January 2026), which is not an open-source licence. As read:

- The grant is worldwide, royalty-free and "for any purpose", subject to Attachment A. **No country is excluded**; the only territorial terms are export-control and sanctions representations.
- An entity with **annual revenues of at least 10,000,000 US dollars** must obtain a paid licence from Lightricks to use the model at all. Subsidiaries and affiliates count together.
- **Attachment A** binds the model and its outputs. Among its twenty restrictions: outputs placed in any context must be expressly disclosed as machine generated; no use in a product or service that competes with Lightricks' own; no commercial use to train or improve another model; no impersonation, no military use, no medical advice.
- Lightricks claims no rights in outputs, may restrict use that breaks the agreement, and asks for "reasonable efforts to use the latest version".
- New York law, ICC arbitration.

**The text encoder is Google's.** The model cannot run without Gemma 3 12B. Upstream's instructions point at `google/gemma-3-12b-it-qat-q4_0-unquantized`, which is gated; Lightricks also publishes the encoder, ungated, inside its own `Lightricks/LTX-2` repository, and that copy is what this recipe fetches. It remains under Google's Gemma Terms of Use, **which were not read here**, and whether it is byte for byte the checkpoint upstream names for LTX-2.3 was not checked (`gemma_same_weights` in `recipe.ini`).

Hence `owner-accepted`, with those terms as the restriction sentence in every `result.json`. Accepting them does not remove them.

LTX-2.5's licence, the **LTX-2.x Community License Agreement** (`LICENSE-2_x`, 11 August 2026, amended 11 November 2026), has the same revenue threshold, softened for non-commercial use, and adds terms this recipe would have to honour: watermarking, provenance and disclosure features in the model or applied to outputs may not be removed or disabled, and an acceptable-use policy that Lightricks may change is part of the agreement. Upstream's marking (VideoSeal and AudioSeal) is opt-in in the code at this commit; a 2.5 recipe should turn it on, and should not re-encode a marked clip without checking the mark survives.

**Gates.** None for what this recipe fetches. No token reaches the runtime.

## What it runs

`ltx_generate.py` calls upstream's pipeline classes as upstream's own `main()` functions do. It is not `python -m ltx_pipelines.distilled`, for two reasons: that command takes the prompt as an argument, where a process list shows it, and it always writes the audio it generates.

- `pipeline = distilled` (the default, and upstream's "starting point"): `DistilledPipeline` on `ltx-2.3-22b-distilled-1.1`. Eight sampling steps at half the size, the x2 latent upscaler, three more steps, no guidance. The schedule is upstream's and fixed: `steps` and `guidance` do not apply.
- `pipeline = one-stage`: `TI2VidOneStagePipeline` on `ltx-2.3-22b-dev` (another 46 GB file), sampled once at the full size with `steps` (30) and `guidance` (the video classifier-free guidance scale, 3.0); every other guidance value is upstream's default for the checkpoint. **Written from upstream's code and never run.** Upstream calls this pipeline "primarily for educational purposes".

`source.png` is flattened onto white, scaled to `size` and given to the model as frame 0 at full strength; upstream re-compresses a conditioning image with H.264 at the checkpoint's own quality before encoding it, as it was trained. A picture that is not square is refused, because upstream would crop it.

**Audio.** LTX-2 is a joint audio and video model and upstream has no switch for video alone: the audio latents are sampled with the video. The recipe gives the distilled pipeline no audio decoder, which upstream's decoder documents as "video-only", so no audio is decoded, and `video.mp4` has no audio stream. A clip that came back with one would fail the run.

| Param | Default | |
| --- | --- | --- |
| `pipeline` | `distilled` | or `one-stage` |
| `seed` | 10 | upstream's default |
| `frames` | 121 | upstream's default; 8k + 1 |
| `fps` | 24 | upstream's default |
| `size` | 960 | the side; upstream's default is not square. A multiple of 64 (`distilled`) or 32 |
| `steps` | 30 | `one-stage` only |
| `guidance` | 3.0 | `one-stage` only |
| `quantization` | `fp8-cast` | or `none` (bf16) |

## What comes out

- `video.mp4`: upstream's file, byte for byte. H.264, square, silent.
- `video-driving.mp4`: the same clip as `puppeteer-anim` wants it: the frame nearest each tenth of a second from frame 0, at most 60 of them, at 10 frames a second, re-encoded at high quality. The default five seconds give 51 frames.
- `preview-0.png` to `preview-3.png`: four frames spread from first to last.
- `validation.json`, repeated in `result.json`: frames, frame rate, size, seed, the seconds the generating process took and each diffusion stage within it, torch's peak memory, and three measurements of the clip as a driving clip (`clip_check.py`):

| | What is measured | What a good driving clip shows |
| --- | --- | --- |
| `background` | For every frame, the share of the border (the outer 4% on each edge) whose pixels are white (every channel at least 235), and its mean level | A share that stays at 1.0. Grey, shadow or scenery pulls it down, and `worst_frame` says where |
| `camera` | The subject is everything not white. Its centroid's drift from frame 0, its bounding box's centre drift and size against frame 0, and the frames in which it touches the edge | Small drift and a box scale near 1.0. A pan moves the centroid; a zoom changes the scale. An animal stepping in place moves both a little by itself |
| `first_frame` | Frame 0 against the input image at the same size: mean absolute difference, PSNR, and the overlap (IoU) of the two silhouettes | An IoU near 1.0. The model re-encodes the image, so the pixels are never identical |

They are numbers for a person to read. None of them knows whether the motion is the one asked for, whether the texture swims, or whether the animal grew a leg: look at the previews.

## The measured run

One run, on RunPod, 2026-12-19: an NVIDIA A40 (48 GB, Secure Cloud, 0.59 USD an hour), the defaults above, a 960 by 960 render of a four-legged animal on white and a prompt asking for a walk in place with a locked camera and a pure white background.

| | |
| --- | --- |
| Install | 148 s |
| Weights | 181 s: 96 GB downloaded and hashed, and the text encoder written again in bf16 (24.4 GB) |
| Generate | 100 s for the stage; 84 s inside the generating process, of which the two diffusion stages took 30 s and 32 s, each including loading the transformer |
| Whole run | 446 s from the script's start to its end, on a card that held nothing; the Pod's boot is on top |
| Peak memory | 26.8 GB of the card by `nvidia-smi`; 26.4 GB by torch's own count |
| Clip | 121 frames, 24 a second, 960 by 960, H.264, no audio stream, 0.86 MB; the driving clip is 51 frames at 10 a second |
| Background | border white share 1.0 on frame 0, 0.979 at worst (the last frame), 0.9986 on average |
| Camera | centroid drift at most 0.098 of the side, 0.038 at the end; box scale 0.955 to 1.170, 1.157 at the end; the subject touches the edge in 1 frame |
| First frame | silhouette IoU 0.994, PSNR 39.8 dB, mean absolute difference 0.004 |

What the frames show: the same animal, recognisably, taking walking steps with its legs alternating, on a background that stays white with no shadow and no scenery. It is not quite in place: the animal comes forward and grows by about a sixth over the five seconds, which is what the box scale records, and a hoof reaches the bottom edge in the last frame. The head turns a little toward the viewer and back. Fur detail softens while a leg moves. Whether `puppeteer-anim` can fit this clip has not been tried.

An earlier run on the same card failed in the generate stage, out of memory while loading the text encoder: upstream's loader puts the float32 files on the card before converting them. That is why the weights stage now writes the encoder in bf16 first.

## Limits

- **Not the newest model**, for the reason above.
- **A video model promises nothing puppeteer-anim needs.** White background, a fixed camera and a subject that stays the same mesh are asked for in the prompt and measured afterwards, not enforced.
- **The camera is whatever the image shows.** `puppeteer-anim` fits against one of its eight fixed cameras; the image has to have been rendered from one for the clip to be usable there.
- **One card.** The measured peak is 26.8 GB on a 48 GB card with `fp8-cast`; nothing smaller has been tried, `quantization = none` has not run, and upstream's offloading modes are not exposed. `min_vram_gb` stays at 40 until a smaller card passes.
- **The text encoder is not run from the published bytes.** They are checked against their SHA-256 and then rounded to bf16, the precision upstream computes in. The copy takes 24 GB of disk and about a minute.
- **About 96 GB is downloaded on every fresh runtime.** Three minutes in the measured data center; it can be far longer elsewhere. Half of it is the text encoder, which Lightricks publishes in float32.
- **Sampling is not bit-reproducible across cards** as far as anyone here has checked: one seed, one run.

**Unverified.** The one-stage pipeline. The Gemma terms and whether the encoder is the one upstream names. Everything the install leaves unpinned (`other_pip`). Other cards, sizes and frame counts than the measured run.

## Run

```sh
R=recipes/ltx2-i2v/recipe.ini
modelpnt --recipe "$R" input send --bucket my-bucket --prefix video/creature-01 --name source.png --path first-frame.png --yes
modelpnt --recipe "$R" input send --bucket my-bucket --prefix video/creature-01 --name prompt.txt --path prompt.txt --yes
modelpnt --recipe "$R" batch plan --bucket my-bucket --prefix video/creature-01 --max-run-s 3600
```

That prints the plan and the most the run can cost. Add `--yes` to `batch run` to spend, and poll with `modelpnt batch show`. Then stage `video-driving.mp4` as `puppeteer-anim`'s `video.mp4`.

Tests: `python -B -m unittest discover -s recipes/ltx2-i2v`

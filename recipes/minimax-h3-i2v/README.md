# minimax-h3-i2v

MiniMax-H3 (`MiniMaxAI/MiniMax-H3`), first-frame image and text to a short square video with no sound, written as the clip that [`puppeteer-anim`](../puppeteer-anim/README.md) follows. A `kind = batch` recipe.

**It has not run, and from the United States, the European Union, the United Kingdom or South Korea it must not.** No weight was downloaded and no inference was made, anywhere. Everything below was read on 2026-12-19 from the model card, the licence file, Hugging Face's file lists and the diffusers source at the pinned commit. Nothing here is a measurement.

## The licence, and why this is gated

The weights and code are under the MiniMax H3 Community License Agreement (licence date 2 August 2026, licensor Nanonoble Pte. Ltd.), [at the pinned revision](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE). What it says about place, in its own section numbers:

- **I.3 and I.5.** The "Applicable Territory" is the world less the "Excluded Territories", and those are the European Union, the United Kingdom, the Republic of Korea and the United States of America.
- **II.** The grant to use, reproduce, distribute and modify is made solely within the Applicable Territory. A person in an Excluded Territory is invited to ask MiniMax for a separate licence.
- **V.4.** The model, anything derived from it, and its outputs or results may not be used, reproduced, modified, distributed or displayed outside the Applicable Territory.
- **Exhibit A, item 1.** Use outside the Applicable Territory is the first prohibited use.

Section V.4 covers outputs as well as the model. So a person in an excluded territory gains nothing by renting a machine elsewhere: the run would be theirs, and the video would come back to where the licence forbids using it. The licence gives no test for where a use happens (the person, the company or the machine), and this recipe does not pick the reading that suits it: person and runtime must both be outside.

The licence is not limited to non-commercial use. Its other conditions: no use of the model or its outputs to improve any other AI model (V.3); an Acceptable Use Policy (Exhibit A); separate written authorisation above 20 million US dollars of yearly revenue, and "MiniMax H3" shown in a commercial product's interface (IV); recipients bound to the same restrictions (V.2). Using or running any part of the model is acceptance (preamble).

MiniMax's own question-and-answer page says an organisation in an excluded region can apply through a form on its platform, and that the hosted API is offered worldwide. Neither is part of this recipe.

**How the gate is declared**, as for the Tencent recipes ([hunyuan3d-21](../hunyuan3d-21/README.md), [hy-motion-1](../hy-motion-1/README.md)) with one addition:

- `eligible_territory = unconfirmed` in `[params]`. The script refuses to start, before anything is written, until a person writes `confirmed`: a statement that they and the runtime are outside all four territories. Someone inside one of them leaves it alone.
- `also_excluded = US` in `[params]`. modelpnt keeps one list of excluded countries, the Union, the Kingdom and South Korea. This line adds the United States for this recipe: `batch plan` and `batch run` never place its Pod there, `--countries US` is refused before RunPod is asked, and a Pod found there is recorded as excluded so the launcher stops before the entry script. The script itself refuses if the line is taken out.
- `output_use = owner-accepted` is the schema's word for "restricted, and the restriction travels in every `result.json`". It does not mean this repository's owner has accepted the licence: they have not, and from the United States cannot.

On Colab the launcher's own check knows Google's European and Seoul regions only. A run there is still refused twice: by the confirmation, and by the 80 GB floor no Colab card meets.

## What it would run

| | |
| --- | --- |
| Entry | `run.py`, with `driving_clip.py` and `stages.py`, `batch.py`, `py_env.py`, `anim.py` from `../batch_common` |
| Inputs | `source.png` (square; the subject on white, in the pose the clip starts from) and `prompt.txt` (one line) |
| Outputs | `video.mp4`, `video-driving.mp4`, `preview-0.png` to `preview-3.png`, `validation.json`, `result.json` |
| Product | `video video.mp4`, which a step with a `video` input takes |
| GPU | `min_vram_gb = 80`, by diffusers' one-card recipe; host memory for about 134 GB of weights |
| Code | `github.com/huggingface/diffusers` at `f53d552036a0d1bd5570782a39cd40cfabf112bc`, the commit that added the MiniMax-H3 blocks and the one upstream's `requirements.txt` installs |
| Weights | `MiniMaxAI/MiniMax-H3` at `12253298adb81e36757eabebb81d2ba1c0cc70cc`: the diffusers-format `transformer/`, `text_encoder/`, `vae/`, `audio_vae/`, schedulers, processor and tokenizer. 32 large files, 144.0 GB, each held to the SHA-256 Hugging Face lists. `transformer_ref/` (the reference workflow) and the original-format `FL2VA/` and `Ref2VA/` folders are not fetched |
| Environment | Python 3.11, torch 2.6.0 and torchvision 0.21.0 (cu124), transformers 4.57.1; the rest of upstream's list unpinned |

**The model.** A 33-billion-parameter transformer that denoises video and a stereo soundtrack together, conditioned by a Qwen3-VL text and vision encoder. Two checkpoints were released, both guidance-distilled: one for text and first or last frame (`fl2va`, used here) and one for mixed references. It generates at 24 frames a second, 5 to 15 seconds, with a 768-pixel short edge; frame counts are of the form 17 n + 5 and sides are multiples of 32. The model card lists 1:1 among its aspect ratios.

**The call.** Diffusers integrates it as modular blocks only. The generate stage is the documented first-frame call on one card:

```py
manager = ComponentsManager()
pipe = ModularPipeline.from_pretrained("MiniMaxAI/MiniMax-H3", components_manager=manager)
pipe.load_components(workflow="fl2va", dtype=torch.bfloat16)
manager.enable_auto_cpu_offload(device="cuda", memory_reserve_margin="12GB")
pipe(prompt=..., image=..., height=768, width=768, num_frames=124, num_inference_steps=50,
     generator=torch.Generator().manual_seed(0), output_type="np", output=["videos"])
```

The hub is offline for that stage and the repository name resolves to the pinned snapshot, the only one in the run's cache. Diffusers' faster attention backend fetches kernels from the Hub at run time, unpinned, and is not used.

**Sound.** The model always makes a soundtrack. The recipe does not ask for it back, and neither MP4 has an audio stream.

**Params**, with the model's own defaults:

| Param | Default | |
| --- | --- | --- |
| `seed` | 0 | the seed in upstream's reproducible first-frame request |
| `steps` | 50 | the pipeline's default; whether upstream intends it for the distilled weights is unverified |
| `frames` | 124 | 17 n + 5, from 124 (5.2 s) to 345 (14.4 s) |
| `size` | 768 | the square's side, a multiple of 32 from 256 to 992 |
| `guidance` | `none` | distilled weights: there is no scale, and any other value is refused |

## For `puppeteer-anim`

That recipe fits a rig to a video that must be square, on white, from a camera that does not move, starting in the mesh's rest pose, and at most 60 frames at 10 a second. So:

- `source.png` is put on white and scaled to the canvas; a picture that is not square is refused, not cropped.
- `video-driving.mp4` is the clip resampled to 10 frames a second and at most 60 frames: 52 from the default 124. It is the file to stage as `puppeteer-anim`'s `video.mp4`.
- `validation.json` records frames, fps, resolution, seed, steps, loading and sampling time, peak GPU memory, and three measurements under `fitness`:
  - `background`: how white the outer 4% band of each frame stays (mean brightness, and the share of its pixels with every channel at least 235), with the first frame, the worst frame and the mean.
  - `camera`: how far the subject's centre and size wander from the first frame. On white there is nothing else to see a camera move by, so a pan and an animal walking off look alike; for a driving clip both are the same fault.
  - `first_frame`: mean absolute difference, PSNR and silhouette overlap between frame 0 and the picture given.

These are figures to read. No threshold has been tried against a fit, and none is applied (`judged: false`). Whether this model holds a white background and a locked camera for a prompt that asks for them is unknown: it has not been run.

## Limits

- **Not run.** The pipeline call, the install and every figure for memory and time are from documentation. `[pins]` marks each as `UNVERIFIED`.
- **The digests are Hugging Face's.** They were read from its file-list API without downloading a file.
- **One 80 GB card, full precision.** Diffusers also documents an int8 route for 24 to 48 GB cards and a two-card split; neither is written here.
- **Five seconds at least.** The model makes nothing shorter than 124 frames.
- **The prompt goes in as written.** Upstream says its hosted prompt-refining system matters a great deal to quality and is not part of the open release.

## If you are outside all four territories

```sh
R=recipes/minimax-h3-i2v/recipe.ini
modelpnt --recipe "$R" input send --bucket my-bucket --prefix video/creature-01 --name source.png --path first-frame.png --yes
modelpnt --recipe "$R" input send --bucket my-bucket --prefix video/creature-01 --name prompt.txt --path prompt.txt --yes
modelpnt --recipe "$R" batch plan --bucket my-bucket --prefix video/creature-01 --max-run-s 7200
```

Read the licence yourself first; then `eligible_territory = confirmed` is yours to write, and `--max-run-s` yours to guess, since no run has been timed.

Tests: `python -B -m unittest discover -s recipes/minimax-h3-i2v`

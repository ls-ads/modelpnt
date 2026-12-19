# ltx25-i2v

Lightricks' LTX-2.5 as an image-to-video step: a first frame and one line of text go in, and a short, square, silent clip that starts on that frame comes out. A `kind = batch` recipe, `owner-accepted`, and gated. It is the sibling of [`ltx2-i2v`](../ltx2-i2v/README.md) for the newer model, with the same inputs, outputs and measurements, so that the two can be compared and either can make the driving clip [`puppeteer-anim`](../puppeteer-anim/README.md) reads. The facts come from upstream's code at the pinned commit, the licence file in that repository and the Hugging Face file list, all read on 2026-12-19, and from the RunPod run under [The measured run](#the-measured-run).

| | |
| --- | --- |
| Entry | `run.py`, with `ltx_generate.py`, `clip_check.py` and `stages.py`, `batch.py`, `py_env.py`, `anim.py` from `../batch_common` |
| Inputs | `source.png` (square; the object on white, in the pose the clip starts from), `prompt.txt` (one line of English, at most 400 characters), and the five model files under `ltx25/`, which modelpnt stages |
| Outputs | `video.mp4`, `video-driving.mp4`, `preview-0.png` to `preview-3.png`, `validation.json`, `result.json` |
| GPU | `min_vram_gb = 40`, a guard: upstream publishes no figure. 120 GB of disk |
| Code | `github.com/Lightricks/LTX-2` at `c3a7efb18256cba2d76cc32f5b47811d7c9ad642`: its `ltx-core` and `ltx-pipelines` packages |
| Weights | `Lightricks/LTX-2.5` at `69ecadd4932572caf956135d41cbcdbd697aa442`, five files, 71.1 GB (66.2 GiB), each pinned by SHA-256 under `[fetch]` |
| Environment | Python 3.12, torch 2.8.0, torchvision 0.23.0 and torchaudio 2.8.0 (cu128), transformers 5.14.1, PyAV 19.1.0: the one `ltx2-i2v` ran in |

## The gate, and how the weights get there

`Lightricks/LTX-2.5` cannot be read until the account holder accepts the licence on the model's page. That is the person's own act. Once it is done, modelpnt downloads the five files on the person's machine with the person's Hugging Face key, checks each against the SHA-256 in `recipe.ini`, and uploads it to the run's folder in the bucket (`modelpnt input plan`, `modelpnt input add`; `batch run` does the same by itself). The runtime reads them from the bucket, checks each digest again in its `weights` stage, and asks Hugging Face for nothing. No key reaches the runtime, a log or a result.

| Staged as `ltx25/…` | From | Size |
| --- | --- | --- |
| `ltx-2.5-22b-distilled-transformer-bf16.safetensors` | `diffusion_models/` | 42.0 GB |
| `gemma4-12b-with-proj-ltx-2.5-bf16.safetensors` | `text_encoders/` | 26.3 GB |
| `ltx-2.5-video-vae-conv-bf16.safetensors` | `vae/` | 1.5 GB |
| `ltx-2.5-audio-vae-bf16.safetensors` | `vae/` | 0.4 GB |
| `ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` | `latent_upscale_models/` | 1.0 GB |

These are the files of upstream's quick start, with one substitution (the video VAE, below). The audio VAE is never decoded from; upstream's pipeline cannot be built without its path. Staging is the slow part: it goes through the person's connection twice, down and up. It is resumable, and a file already staged and verified under the same folder is not sent again, so runs that reuse a folder pay once.

STAGING-MEASURED

## Licence

Upstream's code is Apache-2.0. The weights are under the **LTX-2.x Community License Agreement** (`LICENSE-2_x` in the code repository, dated 11 August 2026 and amended 11 November 2026), which is not an open-source licence. As read:

- The grant is worldwide, royalty-free and "for any purpose", subject to Attachment A. **No country is excluded**; the only territorial terms are export-control and sanctions representations.
- An entity with **annual revenues of at least 10,000,000 US dollars** must obtain a paid licence from Lightricks, except for a "Non-Commercial Purpose": an individual's personal research, learning or hobby use unconnected to any commercial activity, or an entity's testing and evaluation in a non-production environment, in both cases with no payment arising from the use. Below the threshold no paid licence is asked for.
- **Attachment A** and Lightricks' **Acceptable Use Policy**, which Lightricks may update, bind the model and its outputs. Among the restrictions: outputs placed in any context must be expressly disclosed as machine generated; no use in a product or service that competes with Lightricks' own; no commercial use to train or improve another model.
- **Watermarks and provenance.** Section 6 and restriction 19 forbid removing, disabling, altering or circumventing any safety measure, disclosure, metadata, watermarking, content provenance or latent disclosure feature included in the model or in the code it runs through, or applied to an output. The same section makes the user responsible for whatever marking or labelling the law asks of them.
- Lightricks claims no rights in outputs, may restrict use that breaks the agreement, and asks for "reasonable efforts to use the latest version".
- New York law, ICC arbitration.

The text encoder is Gemma 4 with Lightricks' projection, published by Lightricks inside the gated repository as one file. Whether Google's Gemma terms also apply to it is not something the files read here say; the model card, which is behind the gate, was not read.

Hence `owner-accepted`, with those terms as the restriction sentence in every `result.json`. Accepting them does not remove them.

### What this recipe does about the watermark

Upstream's watermarking (VideoSeal on the frames, AudioSeal on the sound) is, in upstream's words, "opt-in" and "post-hoc": its command applies it only when given `--marker-root-path` and a separately downloaded pack, and applies nothing otherwise. The model does not mark its own output. This recipe does what upstream's command does without that flag:

- **It applies no watermark.** `video.mp4` is not marked, and `validation.json` says so (`watermark`).
- **It removes and disables nothing.** There is no mark to remove; `video.mp4` is the file upstream's encoder wrote, byte for byte; the code path that would mark is not patched, only not asked for.
- **It writes no audio**, as in `ltx2-i2v`: the pipeline is given no audio decoder. Nothing in the licence asks for an audio stream to be present, and no provenance data travels in one here.

Whether the licence's "maintain" wording expects the opt-in marker to be switched on is a question for the person who accepted it (`marking` in `recipe.ini` is `UNVERIFIED`). Turning it on would mean the pinned `Lightricks/LTX-2-Marking` pack, Meta's `videoseal` package at upstream's pinned commit and its dependencies, and then `video-driving.mp4`, which is resampled and re-encoded, would need its mark checked. The disclosure duty stands either way: a clip from this recipe that is placed anywhere must be labelled as machine generated.

## What it runs

`ltx_generate.py` calls upstream's `DistilledPipeline` as upstream's own `main()` does: the distilled transformer, eight sampling steps at half the size, the x2 latent upscaler, three more steps, no guidance. The schedule is upstream's and fixed. It is not `python -m ltx_pipelines.distilled`, because that command takes the prompt as an argument, where a process list shows it, and always writes the audio it generates.

- **The video VAE is the convolutional one** (`ltx-2.5-video-vae-conv-bf16`), not upstream's default. The default decoder is a diffusion model whose fast path wants upstream's NATTEN extra, pinned to torch 2.13 on CUDA 13.2. The convolutional VAE needs nothing beyond the torch that is known to run on the RunPod image. Upstream publishes both and lets the file choose; the difference in the picture was not measured.
- **No duration head** is given, so the clip is always `frames` long. **No prompt enhancement**, upstream's default.
- Upstream's production path, DFR, adds a detailing LoRA and more passes. It is not used.

`source.png` is flattened onto white, scaled to `size` and given to the model as frame 0 at full strength; upstream re-compresses a conditioning image with H.264 before encoding it, as it was trained. A picture that is not square is refused, because upstream would crop it.

| Param | Default | |
| --- | --- | --- |
| `seed` | 10 | upstream's default in its Python interface, and `ltx2-i2v`'s |
| `frames` | 121 | upstream's default; 8k + 1 |
| `fps` | 24 | upstream's default |
| `size` | 960 | the side, a multiple of 64; upstream's default is not square |
| `quantization` | `fp8-cast` | or `none` (bf16) |

## What comes out

As `ltx2-i2v`, whose README describes the three measurements (`background`, `camera`, `first_frame`) and what each can and cannot say:

- `video.mp4`: upstream's file, byte for byte. H.264, square, silent, unmarked.
- `video-driving.mp4`: the frame nearest each tenth of a second from frame 0, at most 60 of them, at 10 frames a second, re-encoded at high quality.
- `preview-0.png` to `preview-3.png`: four frames spread from first to last.
- `validation.json`, repeated in `result.json`: frames, frame rate, size, seed, sampling seconds, torch's peak memory, the three measurements and the watermark statement.

## The measured run

One run, on RunPod, 2026-12-19: an NVIDIA L40S (48 GB, Community Cloud, 0.79 USD an hour), the defaults above, and the same first frame and prompt as the `ltx2-i2v` run, so that the two clips compare: a 960 by 960 render of a four-legged animal on white, and a prompt asking for a walk in place with a locked camera and a pure white background.

| | |
| --- | --- |
| Restore | about 2,665 s: the runtime fetched the five staged files, 71.1 GB, from the bucket one after another before any stage began, about 27 MB a second |
| Install | 139 s |
| Weights | 47 s: the five files hashed against their `[fetch]` digests |
| Generate | 60 s for the stage; 47 s inside the generating process, of which the two diffusion stages took 14 s and 20 s, each including loading the transformer |
| Whole run | 2,923 s from the runner's start to its end, nearly all of it the restore; the Pod's boot is on top |
| Peak memory | 26.5 GB of the card by `nvidia-smi`; 25.9 GB by torch's own count |
| Clip | 121 frames, 24 a second, 960 by 960, H.264, no audio stream, 0.65 MB; the driving clip is 51 frames at 10 a second |
| Background | border white share 1.0 on frame 0, 0.9985 at worst (the last frame), 1.0 on average |
| Camera | centroid drift at most 0.027 of the side, 0.018 at the end; box scale 0.948 to 1.063, 1.063 at the end; the subject never touches the edge |
| First frame | silhouette IoU 0.996, PSNR 41.3 dB, mean absolute difference 0.004 |

What the frames show: the same animal, recognisably, stepping with its legs alternating and its body dipping slightly with the steps, on a background that stays white with no shadow and no scenery. It stays closer to in place than the `ltx2-i2v` clip: it neither comes forward nor grows by more than about 6 %, where the LTX-2.3 clip grew by about a sixth and put a hoof on the bottom edge. What moves instead is the pose: from about the second second the head and then the shoulders turn toward the viewer, and the clip ends with the face almost frontal and both horns showing, a view the first frame does not have. Fur detail softens on a moving leg, as in the older model. Whether `puppeteer-anim` can fit this clip has not been tried.

The staging on the person's machine took about five and a half hours on a home connection: about 11 MB a second each way, every file downloaded, hashed, then uploaded. One upload call ended with a storage 401; calling `input add` again resumed it.

## Limits

- **Staging is hours on a home connection**, once per bucket folder, and the runtime then spends about three quarters of an hour fetching the 71 GB from the bucket before the first stage: allow `--max-run-s 3600` at least.
- **A video model promises nothing puppeteer-anim needs.** White background, a fixed camera and a subject that stays the same mesh are asked for in the prompt and measured afterwards, not enforced.
- **Not upstream's default decoder, and not its production pipeline**, as above.
- **One card.** One run on an L40S; nothing smaller than 48 GB has been tried, `quantization = none` has not run, and upstream's offloading modes are not exposed.
- **Sampling is not bit-reproducible across cards** as far as anyone here has checked: one seed, one run.

**Unverified.** Whether the marker should be on. Everything the install leaves unpinned (`other_pip`). Other cards, sizes and frame counts than the measured run.

## Run

```sh
R=recipes/ltx25-i2v/recipe.ini
modelpnt --recipe "$R" input plan --bucket my-bucket --prefix video/creature-01
modelpnt --recipe "$R" input add --bucket my-bucket --prefix video/creature-01 --yes
modelpnt --recipe "$R" input send --bucket my-bucket --prefix video/creature-01 --name source.png --path first-frame.png --yes
modelpnt --recipe "$R" input send --bucket my-bucket --prefix video/creature-01 --name prompt.txt --path prompt.txt --yes
modelpnt --recipe "$R" batch plan --bucket my-bucket --prefix video/creature-01 --max-run-s 3600
```

`input add` answers `done: false` when its time is up: call it again and it resumes. `batch plan` prints the plan and the most the run can cost. Add `--yes` to `batch run` to spend, and poll with `modelpnt batch show`. Then stage `video-driving.mp4` as `puppeteer-anim`'s `video.mp4`.

Tests: `python -B -m unittest discover -s recipes/ltx25-i2v`

# obs-splat

ObsSplat (`LatrixLabs/obs-splat`, code `latrixlabs/obs-splat`, PyPI `obs-splat`) is a 20 million parameter video super-resolution model: it gives a video back with 2, 4, 6 or 8 times the pixels on each side and, if asked, more frames in between. `video.mp4` in, `video.mp4` out at twice the size with the same frames and rate, plus the numbers and two pictures that say whether the larger clip is still the same clip. A `kind = batch` recipe, `releasable`. **Passed on RunPod** (RTX A4000, 2026-12-19, batch `b-3d276cdf3e87`): see [The measured run](#the-measured-run). The other facts come from upstream's code, documentation and licence at the pinned commit and the Hugging Face file list and model card, read on 2026-12-19.

It is here for one job: the image-to-video recipes make clips of 624 to 640 pixels, and [`puppeteer-anim`](../puppeteer-anim/README.md), which fits a rig to a clip, works at 960. This recipe takes a `video` and gives a `video`, so it can stand between them in a pipeline. Whether a sharper clip fits a rig any better has not been tried.

| | |
| --- | --- |
| Entry | `run.py`, with `obs_upscale.py`, `upscale_check.py` and `stages.py`, `batch.py`, `py_env.py`, `anim.py` from `../batch_common` |
| Inputs | `video.mp4`: at least two frames. Sound is not carried over |
| Outputs | `video.mp4` (the input's width and height times `scale`; at `time_scale = 1` the same frames at the same rate; H.264, no audio), `preview-0.png`, `preview-1.png`, `validation.json`, `result.json` |
| GPU | `min_vram_gb = 16` (the card of the one run, which used 6.8 GB of it: a guard, not a floor); RTX A4000, A5000, 3090, 4090, L4 |
| Code | `github.com/latrixlabs/obs-splat` at `1aaaa9e2f5c0860ed71e636c56d7e17f829285e4`, the commit tagged `v0.1.1` |
| Weights | `LatrixLabs/obs-splat` at `42b60889b4fcce9ecf310da9869c02491170eeb8`: `obssplat.safetensors`, 80,977,916 bytes, held to SHA-256 `763b6d82bf82c78ec9df4a08ccf6b4e95ef1f1767ed495e1779fff94671695cf` |
| Environment | Python 3.12, torch 2.14.1 and torchvision 0.29.1 (cu126), which bring Triton 3.8.0; numpy 2.2.6, opencv-python-headless 4.12.0.88, safetensors 0.5.3, huggingface_hub 0.34.3, imageio 2.37.0, Pillow 11.3.0, ffmpeg from `imageio-ffmpeg` 0.6.0 |

**Licence.** Apache-2.0 for the code and for the weights. `LICENSE` at the pinned commit and `LICENSE` in the weights repository at the pinned revision are the same file byte for byte: the Apache License 2.0, unchanged but for the copyright line, "Copyright 2026 Latrix Labs / ObsSplat contributors". The model card's licence field, the package metadata on PyPI and upstream's README ("Code and weights: Apache License 2.0") say the same, and the model card says the weights were trained on upstream's own private data. One thing was not checked and is recorded as `third_party` among the unverified pins: upstream's encoder follows RVRT, whose own repository is under CC BY-NC 4.0, with alignment after IART (MIT) and optical flow from torchvision's RAFT. Upstream presents its code as its own under Apache-2.0; whether any of it derives from RVRT's was not compared. What an upscaled clip may be used for also depends on the clip that went in, which is the caller's.

**Gates.** None. The weights are public and are fetched by the run itself, without a token.

## What it runs

Upstream's own command line, `obssplat upscale`, through `obs_upscale.py`, which hands it every word unchanged and keeps the report it prints:

```
obssplat upscale --input FRAMES --out OUT --weights obssplat.safetensors --scale 2 --time-scale 1 --fps 16 --output-format png --tile auto --backend auto --device cuda
```

Two things differ from typing `obssplat upscale -i video.mp4 -o out.mp4`:

- **Frames in, frames out.** Upstream reads a video file with `ffprobe` and writes one with `ffmpeg`, which the rented image does not have. It reads and writes a folder of PNG frames with OpenCV alone. So the recipe unpacks the input to PNGs, upstream upscales the folder, and the recipe encodes what it wrote: H.264 at upstream's own default quality (`-crf 14`), `yuv420p`, no audio, with the ffmpeg that `imageio-ffmpeg` carries. The frames reach the model undamaged and are compressed once.
- **The weights are fetched by the recipe**, at the pinned revision and held to their SHA-256, and passed with `--weights`. Upstream's `obssplat download` is not used.

`scale` is upstream's `--scale` (2, 4, 6, 8; this recipe's default is 2, upstream's is 4). `time_scale` is its `--time-scale`: 1 keeps the frame count and the rate, and 2, 4 or 8 put that many output frames in each interval, so T frames become (T - 1) x `time_scale` + 1 at `time_scale` times the rate. `tile` is its `--tile`: `auto` picks the largest of 448, 384, 320, 256, 192 and 128 input pixels that fits the card's free memory, a frame no larger than the tile runs in one pass, and a larger one is cut into overlapping tiles and blended. `backend` is its `--backend`.

torch is installed first, from its own index, because upstream's package does not depend on it; upstream's package is then installed from the checkout without dependencies, and its three dependencies at their pins.

## What is checked

`upscale_check.py` reads both files back and writes `validation.json`:

| | |
| --- | --- |
| `input`, `output` | width, height, frames, frames a second, seconds and audio codec, each from decoding the whole file |
| `checks` | the output is the input's size times `scale`; it has the frames and the rate upstream's rule gives; it has no audio; at `time_scale = 1`, `frames_and_fps_unchanged` |
| `round_trip` | for the first, middle and last frame: the mean absolute difference, in 8-bit levels, between the input frame and the output frame averaged back down over `scale` x `scale` blocks, with the same number for a bicubic enlargement beside it. `output_is_the_input_enlarged` is true when the worst is at most 6 levels, a threshold that is this recipe's own |
| `upstream` | upstream's own report: frames, seconds, frames a second and torch's peak memory |

A wrong size, frame count or rate fails the run. The round-trip number does not: it is there so that a shifted, tinted, mis-tiled or mismatched output shows as a number. It cannot say the output is sharper. An enlargement that added nothing would score best of all.

The two pictures are for that. Each puts the input frame enlarged with plain bicubic on the left and the model's output on the right, the same crop of both, for the middle frame: `preview-0.png` is the whole frame, and `preview-1.png` is the third of it with the most edges, every pixel doubled.

## The measured run

One finished run, RunPod Secure Cloud, NVIDIA RTX A4000 (16 GB), 2026-12-19, batch `b-3d276cdf3e87`. The input was a clip from the `wan22-i2v-a14b` recipe: 624 x 624, 81 frames at 16 a second, a generated goat-like creature walking on a white background. Defaults throughout: `scale = 2`, `time_scale = 1`, `tile = auto`, `backend = auto`.

| | |
| --- | --- |
| Install | 208 s |
| Weights (77 MiB) | 3 s |
| Generate | 366 s: 3 s unpacking frames, 352 s in upstream's command, 5 s encoding, 3 s checking |
| Upstream's own clock | 342 s for 81 frames, 0.24 frames a second. By its progress line the first 16 frames came out after about 250 s and the other 65 in about 90 s: most of the time is Triton compiling kernels, which a fresh Pod does every run |
| Whole run | 592 s from the start of the script to its end; about 10 minutes of Pod at $0.25 an hour, so about $0.04 |
| Peak GPU memory | 6.8 GB of the whole card by `nvidia-smi`; 5.7 GiB by torch's own count. Which tile `auto` chose is not in upstream's report |
| `video.mp4` | 1248 x 1248, 81 frames, 16 a second, 5.06 s, 2.4 MB, no audio |

| Check | Result |
| --- | --- |
| size, frames, rate, no audio | all hold; `frames_and_fps_unchanged` is true |
| round trip, frame 0 | 1.66 levels (bicubic 0.20) |
| round trip, frame 40 | 1.68 levels (bicubic 0.23) |
| round trip, frame 80 | 1.14 levels (bicubic 0.23) |
| `output_is_the_input_enlarged` | true: worst 1.68 against a threshold of 6 |

For scale: the same input enlarged with Lanczos and encoded the same way scored 1.0 to 1.1, so about one level is what the encoding alone costs.

**What the pictures show.** The model's side is visibly sharper than bicubic. The overlapping tufts of the coat have clean edges where bicubic has soft ones, and the outline of the legs and hooves against the white is crisp; no halo, ringing or tile seam was seen in the two previews. It gets there partly by cleaning: the fine speckle on the short hair of the legs, and the compression grain everywhere, are smoothed away, so the surface reads flatter and more painted than the input. No detail was seen that the input did not hold. The subject is about one level lighter overall. The white background is the weak point: the input's is a slightly grainy off-white (mean 253), and the model lifts it toward pure white (mean 254.7) unevenly, so that with the contrast pushed there are patches of the old off-white beside cleaner white, and in the last frame faint grey smudges beside and below a hoof where the leg had been. None is darker than 244, well above the 235 the video recipes' own white test uses, and none is visible without stretching the contrast.

Two runs before it did not finish, and both changed the recipe:

- With torch 2.11.0 from the cu128 index, which brings Triton 3.6.0, upstream's `auto` backend stopped at the first kernel with a Triton `CompilationError` (batch `b-73874688296c`). Upstream's documentation says Triton 3.6 and 3.7 are supported; at this commit, with that Triton, it was not so. torch 2.14.1 is the first release that asks for Triton 3.8.
- With the same torch and `backend = pytorch`, upstream's plain PyTorch kernels, the run was stopped by its time limit after 24 minutes in the generate stage (batch `b-809c1badb1ef`). Upstream's progress line was switched off then, so whether it was slow or stuck is not known. `pytorch` has not been tried with the torch now pinned.

The finished run was made from this recipe before its measured figures were written into `recipe.ini`. No pin or setting the script reads has changed since.

## Limits

- **One run, one clip, one scale.** 4, 6 and 8 times, `time_scale` above 1, a frame that is not square, a tile forced by hand and every card but an A4000 are untried.
- **Made for camera footage.** Upstream describes a model for real video: deblurring, compression recovery, camera noise. A generated clip of a stylised subject on white is not what it names, and the one run above is the only evidence here of what it does to one (`generated_input` among the unverified pins).
- **It cleans as well as enlarges.** Grain and fine speckle go. A later step that compares colours pixel for pixel against a render sees a slightly lighter, smoother subject and a whiter, less even background.
- **Four minutes of compiling on every fresh Pod**, against a minute and a half of work for 81 frames. The compiled kernels are in Triton's cache on the Pod's disk, which goes with the Pod.
- **Disk.** Every input and output frame is a PNG on the Pod's disk until the video is written: 81 frames at 1248 pixels are small, a long clip at 8 times is not.
- **The frame rate goes through imageio as a decimal**, so a rate such as 30000/1001 is written as 29.97.
- **Triton, setuptools and the dependencies of the pinned packages** resolve at install time (`other_pip`). numpy is pinned, and the install of torch briefly brings a newer one before the pin replaces it.

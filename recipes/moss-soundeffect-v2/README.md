# moss-soundeffect-v2

OpenMOSS's MOSS-SoundEffect v2.0 as a sound-design step: a file of descriptions goes in, one per line, and a short sound effect comes out for each, with as many takes as asked. A `kind = batch` recipe, `releasable`. One Pod makes the whole file. The facts come from upstream's code at the pinned commit, its licence file, the Hugging Face file lists and model cards, all read on 2026-12-19, and from the RunPod run under [The measured run](#the-measured-run).

| | |
| --- | --- |
| Entry | `run.py`, with `moss_generate.py`, `sounds.py` and `stages.py`, `batch.py`, `py_env.py`, `anim.py` from `../batch_common` |
| Input | `prompt.txt`: one description of a sound per line, 1 to 32 lines, each at most 400 characters, English or Chinese. Empty lines are skipped and do not count |
| Outputs | `sounds.tar` (the product: every sound and `sounds.json`), the same sounds as `sounds/NN-K.wav` for line NN and take K, `sounds.json`, `preview.png`, `validation.json`, `result.json` |
| Sound | WAV, 48 kHz, one channel, 24-bit PCM |
| GPU | `min_vram_gb = 20`: upstream publishes no figure, and the one measured peak is 16.6 GB of a 20 GB card. 40 GB of disk |
| Code | `github.com/OpenMOSS/MOSS-TTS` at `6d24d68d3cb785c9ce8b627e18e1ae83c162c7f0`: its `moss_soundeffect_v2` folder, run from the checkout |
| Weights | `OpenMOSS-Team/MOSS-SoundEffect-v2.0` at `517659da401f2702565ddafda9379efc7ccfc6ab`: the transformer (5.7 GB), the DAC VAE (1.5 GB), the Qwen3-1.7B text encoder (4.1 GB in two files) and its tokenizer, 11.3 GB in all, each of those files held to the SHA-256 Hugging Face lists |
| Environment | Python 3.12, torch 2.9.0, torchaudio 2.9.0 and torchvision 0.24.0 (cu128), transformers 4.57.1, diffusers 0.37.1, descript-audiotools 0.7.2, soundfile 0.13.1: upstream's own pins |

## What the model is

As upstream describes it: a 1.3B diffusion transformer trained with flow matching, on the latents of a DAC VAE, conditioned on a Qwen3 text encoder. 48 kHz, one channel, up to 30 seconds, prompts in English or Chinese. The Hugging Face repository was created on 2026-05-25 and the code was added to MOSS-TTS on 2026-05-26. The transformer's configuration (30 layers, width 1536) and the checkpoint's `model_index.json` (48000 Hz, 30 seconds) agree with that; the parameter count was not counted here.

## Licence

- **Code**: `LICENSE` at the pinned commit is the Apache License 2.0, copyright 2026 OpenMOSS Team, Fudan University, SII and MOSI. The package's own `pyproject.toml` says Apache-2.0 too. No file under `moss_soundeffect_v2` carries another notice.
- **Weights**: the repository has **no licence file**. Its model card says `license: apache-2.0` in its metadata and nothing else about terms: no use policy, no field of use, no territory. That statement is what `Apache-2.0` rests on for the weights (`weights_licence` in `recipe.ini`).
- **Text encoder**: the two weight files and the tokenizer in the checkpoint have the same SHA-256 as those of `Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, so it is that model unchanged. Its `LICENSE` is the Apache License 2.0, copyright 2024 Alibaba Cloud.
- **VAE**: `vae/vae_128d_48k.pth` is published only inside the checkpoint. Who trained it and on what is not stated (`vae_origin`). Its code follows Descript's audio codec, and `descript-audiotools`, which it loads through, is MIT.
- **Training data**: not stated by upstream (`training_data`). Nothing here can say whether a generated sound resembles a recording the model was trained on.

Nothing read excludes any country or any commercial use, and nothing is gated: no token reaches the runtime. Hence `releasable`, with the three `UNVERIFIED` lines above standing in `result.json` for what could not be read.

## What it runs

`moss_generate.py` calls upstream's `MossSoundEffectPipeline` as upstream's own `infer_from_pipeline.py` does. It is not that script, for three reasons: the script takes the prompt as an argument, where a process list shows it; it loads the model for one sound and exits; and it saves with torchaudio, which upstream pairs with torchcodec for that. Here the lines are read from the file, the model is loaded once, and each sound is written with soundfile.

- One call of the pipeline per sound, at upstream's defaults: 100 flow-matching steps, guidance 4.0, scheduler shift 5.0, bf16.
- **Length.** The pipeline appends the length to the prompt in words (`duration: 5.0s`), always samples the full 30 seconds, and keeps the first `seconds`. A shorter sound is no quicker to make.
- **Compilation is off.** Upstream wraps the transformer in `torch.compile` and its own shell script sets `TORCHDYNAMO_DISABLE=1`; so does this.
- **The VAE file is a pickle**, which upstream loads with `torch.load`. At torch 2.9 that refuses anything but tensors and plain containers, and the file's pickle was read before any run: it names only `OrderedDict`, `FloatStorage` and torch's tensor rebuild. Nothing here turns that refusal off.
- The lines of `prompt.txt` are printed nowhere. Upstream's pipeline prints the paths it loads from and nothing of the prompt; the one line this recipe prints per sound names the file.

| Param | Default | |
| --- | --- | --- |
| `seconds` | 5 | 0.5 to 30, to one decimal; upstream's default is 10 |
| `seed` | 0 | upstream's default. Take K of every line uses `seed + K - 1` |
| `variations` | 1 | takes of each line, 1 to 8 |
| `steps` | 100 | upstream's default |
| `guidance` | 4.0 | upstream's default |
| `shift` | 5.0 | upstream's default |

## What comes out

- `sounds/NN-K.wav`: line NN of the prompt file (counting only lines that are not empty), take K.
- `sounds.json`: for each sound its line, take, file, duration, seed, size and SHA-256. **Not the text of the line.**
- `sounds.tar`: those files and `sounds.json` in one archive, for a later step or a single download.
- `preview.png`: one small spectrogram per sound, labelled with its name and peak. Time runs left to right; pitch bottom to top on a logarithmic scale from 40 Hz to 24 kHz; black is 100 dB below full scale or less, pale yellow is full scale.
- `validation.json`, repeated in `result.json`: for each sound, read back from the file that was written:

| | |
| --- | --- |
| `duration_s`, `sample_rate`, `channels`, `frames` | what the file is |
| `peak`, `peak_dbfs` | the largest sample, and that against full scale |
| `rms_dbfs` | the level of the whole file, quiet parts included |
| `silence_share` | the share of samples that are exactly zero |
| `clipped_share` | the share of samples at 0.999 of full scale or beyond |
| `peak_before_writing` | the largest sample the model gave, before the file's 24 bits: above 1 means the writer cut it off |
| `generate_s` | the seconds that sound took: prompt encoding, sampling, decoding, writing |

and `check`: which files are `silent` (never above 60 dB below full scale), `wholly_clipped` (half the samples or more at full scale), of the `wrong_length` or the `wrong_rate`, with `ok` when none is any of those. A run whose check fails still finishes and keeps every sound: read `check.ok`.

**Nobody listened.** These numbers say a file holds a signal of the right length that is neither empty nor flattened. They do not say it sounds like a door.

## The measured run

One run, on RunPod, 2026-12-19, batch `b-dbc7e1ef7786`: an NVIDIA RTX 4000 Ada (20 GB, Community Cloud, 0.20 USD an hour), the defaults above, eight lines of English asking for eight different effects (a door, a gunshot, footsteps, an animal, breaking glass, a gate, an interface sound, thunder), five seconds each, one take.

| | |
| --- | --- |
| Install | 300 s |
| Weights | 129 s: 11.3 GB downloaded and hashed |
| Generate | 222 s for the stage: 31 s to load the model, then 21.5 to 24.7 s a sound, 22.3 s on average (the first is the slowest) |
| Whole run | 661 s from the script's start to its end, on a card that held nothing; about 11.5 minutes from the request, so about 0.04 USD |
| Peak memory | 16.6 GB of the card by `nvidia-smi`; 15.6 GB by torch's own count |
| Files | eight WAV files of 5.000 s, 48 kHz, one channel, 24-bit, 720 kB each; `sounds.tar` is 5.8 MB |
| Check | `ok`: none silent, none wholly clipped, every length and rate as asked |

| Sound | Peak (dBFS) | RMS (dBFS) | Exact zeros | At full scale | What the spectrogram shows |
| --- | --- | --- | --- | --- | --- |
| `01-1` | -10.9 | -31.8 | 0.002% | 0 | gliding harmonic lines for about a second and a half, then two low, broadband thumps |
| `02-1` | 0.0 | -18.9 | 0.008% | 0.003% | one broadband onset at the very start and a tail that decays over about three seconds |
| `03-1` | -17.1 | -49.0 | 0.010% | 0 | seven evenly spaced short broadband ticks, near silence between them |
| `04-1` | 0.0 | -8.4 | 0 | 0 | sustained low energy with harmonic bands from about 1 s to 4.5 s; by far the loudest file |
| `05-1` | -1.2 | -37.0 | 0.009% | 0 | nothing for two seconds, one sharp broadband burst with a short scatter after it, then nothing |
| `06-1` | -0.6 | -18.1 | 0 | 0 | a dense run of short broadband transients over continuous low noise |
| `07-1` | -0.4 | -21.8 | 0.003% | 0 | a tonal event a tenth of a second long at the start, silence, and a second one that begins just before the five seconds end |
| `08-1` | -0.3 | -20.2 | 0 | 0 | continuous noise below about 1.5 kHz that swells in the middle and has no sharp onset |

**What can and cannot be said.** Nobody has listened to these. The shapes are of the right kind for what each line asked: a tonal creak, an impulse with a tail, separate steps, a sustained low voice, one burst, a rattle, a blip, a rumble. Two things are visibly not as asked: the line that asked for four steps gave seven, and the interface sound starts a second blip that the five-second cut slices off. The gunshot's largest sample was 0.9996 before writing and 7 of its 240,000 samples are within a thousandth of full scale; the growl peaks at 0.998. Whether any of them is convincing, clean or usable in a game is for ears. Levels differ by 40 dB between files and nothing here evens them out.

This was the first run of the recipe; nothing was changed after it but `min_vram_gb`, raised from 16 to 20 when the peak was seen.

## Limits

- **Not a 16 GB model as run here.** The peak was 16.6 GB for five-second sounds, and should be the same for any length, because the full 30 seconds are always sampled. Nothing was tried to lower it.
- **One second or thirty costs the same**: about 22 s a sound on this card, of which nothing is saved by asking for less.
- **A length is a cut, not a composition.** The model is told the length in words and usually fits the event inside it, but the file is the first `seconds` of a longer one: `07-1` shows an event sliced by the end.
- **Counts are not kept.** "Four steps" gave seven.
- **One channel.** The decoder is mono; there is no stereo.
- **Levels are the model's.** No normalising, no fades, no trimming of leading silence (`05-1` starts two seconds in).
- **One sound a call.** Upstream's pipeline can take several prompts at once; that has not run here (`batching`).
- **Sampling is not known to repeat across cards**: one seed, one run.
- **The first five minutes are the install**, on every fresh Pod: a file of one line costs nearly as much as a file of eight.

**Unverified.** The licence of the weights beyond the model card's one word, the origin of the VAE and the training data (see Licence). What the install leaves unpinned (`other_pip`). The compiled path, the batched call, any length but 5 seconds, any card but this one, more than one take, Chinese prompts, Colab.

## Run

```sh
R=recipes/moss-soundeffect-v2/recipe.ini
modelpnt --recipe "$R" input send --bucket my-bucket --prefix sound/doors-01 --name prompt.txt --path prompt.txt --yes
modelpnt --recipe "$R" batch plan --bucket my-bucket --prefix sound/doors-01 --max-run-s 1800
```

That prints the plan and the most the run can cost. Add `--yes` to `batch run` to spend, and poll with `modelpnt batch show`. Set `variations` or `seconds` in a copy of `recipe.ini`.

Tests: `python -B -m unittest discover -s recipes/moss-soundeffect-v2` (two of them need `soundfile`, and are skipped without it)

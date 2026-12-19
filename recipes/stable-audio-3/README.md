# stable-audio-3

Stability AI's Stable Audio 3 Small SFX as a sound-design step: a file of short descriptions goes in, and one stereo sound effect per line comes out, or several takes of each. A `kind = batch` recipe, `owner-accepted`, and gated: the person accepts the terms on the model page once, and modelpnt stages the weights from their machine. The facts come from upstream's code at the pinned commit, the licence files, the public base model's card and the Hugging Face file lists, all read on 2026-12-19, and from the RunPod run under [The measured run](#the-measured-run). The gated repository's model card was read at the pinned revision once access was granted.

| | |
| --- | --- |
| Entry | `run.py`, with `sfx_generate.py`, `sound_check.py` and `stages.py`, `batch.py`, `py_env.py`, `anim.py` from `../batch_common` |
| Inputs | `prompt.txt`: one description a line, 1 to 32 lines, each at most 400 characters. And nine files under `weights/`, which modelpnt stages (see [Gates](#gates)) |
| Outputs | `sounds/NN-K.wav` for line NN and take K, `sounds.json`, `sounds.tar` (the product: every sound and the index), `preview.png`, `validation.json`, `result.json` |
| GPU | `min_vram_gb = 4`, a guard above upstream's own figures for the small models (1.69 GB at 5 seconds, 2.40 GB at 120). 30 GB of disk |
| Code | `github.com/Stability-AI/stable-audio-3` at `4007b6f2987bcb760626c2b4ae3e3541753984e9` (MIT), imported from the checkout |
| Weights | `stabilityai/stable-audio-3-small-sfx` at `05ca3857881c94a2b84026b1111c537d78f5f9f0`: `model.safetensors` (2.27 GB, the diffusion transformer and the SAME-Small autoencoder), `model_config.json`, and the `t5gemma-b-b-ul2` text encoder (1.18 GB) with its tokenizer. Each file is held to the digest Hugging Face lists |
| Environment | Python 3.10, torch and torchaudio 2.7.1 (cu128), transformers 5.8.0, huggingface-hub 1.7.1, numpy 2.2.6: upstream's own lock, except the CUDA build |

## Which model

Stability AI released three Stable Audio 3 models with open weights, each a gated Hugging Face repository, and keeps a fourth, Large, behind its API:

| Upstream name | Repository | For | Longest sound | Needs |
| --- | --- | --- | --- | --- |
| `small-sfx` | `stabilityai/stable-audio-3-small-sfx` | sound effects only | 120 s | runs on a CPU; 1.7 to 2.4 GB on a GPU |
| `small-music` | `stabilityai/stable-audio-3-small-music` | music only | 120 s | the same |
| `medium` | `stabilityai/stable-audio-3-medium` | music and sound effects | 380 s | a CUDA GPU, 5 to 6.5 GB, and Flash Attention 2 |

The figures are upstream's README. This recipe runs `small-sfx` and has no `variant` param. The other two are not a switch: each is another gated repository whose files would be staged whether or not a run used them (9.2 GB for Medium's checkpoint), and Medium also needs a Flash Attention wheel built for the pinned torch and Python. Each would be a recipe of its own, written from this one. Whether Medium makes better sound effects than Small SFX is not something read anywhere: upstream's README calls Medium "High Quality" and Small SFX "Lightweight sound effects-only inference", the Small SFX model card says nothing of intended use, limits or the other models, and neither was compared here.

There are also `-base` repositories (ungated, not post-trained, 50 steps at guidance 7, meant for fine-tuning) and `stabilityai/stable-audio-3-optimized` (TensorRT, ONNX, MLX and TFLite builds). Neither is used.

## Licence

Upstream's code is MIT. The weights are under the **Stability AI Community License Agreement** (`LICENSE.md` in the model repository, "Last Updated: July 5, 2024"), which is not an open-source licence. The gated repository's `LICENSE.md` has Git blob id `1d9ce2ee1067327543544de197291726e4fc57a4`, and so does the one in the public `stabilityai/stable-audio-3-small-sfx-base`: the same bytes, read there. As read:

- **No country is excluded.** The grant is worldwide. The only territorial term is that use and outputs must comply with applicable law "including Trade Control Laws", which the agreement defines as export control and sanctions law.
- **Revenue.** Research and non-commercial use is free. Commercial use is free while "You or Your Affiliate(s), either individually or in aggregate" make no more than **1,000,000 US dollars in annual revenue**, from any source. Above that every licence under the agreement ends and an enterprise licence must be asked for.
- **Registration.** Anyone using the model for a commercial purpose "must register with Stability AI" at `stability.ai/community-license`. That is a separate step from the form on the model page.
- **Outputs.** "As between You and Stability AI, You own any outputs generated from the Models or Derivative Works to the extent permitted by applicable law." Outputs are not derivative works. They are still bound by the use restrictions.
- **Use restrictions.** Use and outputs must follow Stability AI's Acceptable Use Policy (`stability.ai/use-policy`), which the agreement incorporates and Stability AI may update. **That policy was not read here.** Neither the model nor its outputs may be used "to create or improve any foundational generative AI model".
- **Passing the model on** requires a copy of the agreement, the attribution notice in a `Notice` file, and "Powered by Stability AI" shown prominently. This recipe passes on sounds, not the model.
- Stability AI may end the agreement on a breach, and then the model must be deleted. California law.

**The text encoder is Google's.** The model ships with T5Gemma (`t5gemma-b-b-ul2`), "redistributed under the Gemma Terms of Use" (`LICENSE_GEMMA.md`, the same blob in the gated and public repositories). Its section 3.2 forbids the uses in Google's Gemma Prohibited Use Policy, **which was not read here**, and its section 3.3 says Google claims no rights in outputs.

**Training data**, from the base model's card: 1,278,902 recordings, 806,284 licensed from AudioSparx and 472,618 from Freesound under CC0, CC BY or CC Sampling+. The card says the Freesound part was screened for copyrighted music.

Hence `owner-accepted`, with those terms as the restriction sentence in every `result.json`. Accepting them does not remove them.

## Gates

`stabilityai/stable-audio-3-small-sfx` is gated with automatic approval. Sign in to Hugging Face, open [the model page](https://huggingface.co/stabilityai/stable-audio-3-small-sfx) and agree: the form asks for a name, an email address, a country, an affiliation, whether you want Stability AI's emails, and what you intend to use the model for. By agreeing you accept the licence above, acknowledge Stability AI's privacy policy, and accept the Gemma Terms of Use for the text encoder.

After that the nine files are pinned in `[fetch]`, so modelpnt downloads them on your machine with your key, checks each against its pin and stages it in the bucket; the run checks them again. About 3.5 GB goes down to your machine and up to the bucket, once per prefix. No Hugging Face token reaches the runtime, a manifest or a log.

```sh
R=recipes/stable-audio-3/recipe.ini
modelpnt --recipe "$R" input plan --bucket BUCKET --prefix sfx/pack-01
modelpnt --recipe "$R" input add  --bucket BUCKET --prefix sfx/pack-01 --yes
modelpnt input send --bucket BUCKET --prefix sfx/pack-01 --name prompt.txt --path prompt.txt --yes
modelpnt --recipe "$R" batch plan --bucket BUCKET --prefix sfx/pack-01 --max-run-s 1800
modelpnt --recipe "$R" batch run  --bucket BUCKET --prefix sfx/pack-01 --max-run-s 1800 --yes
```

`input plan` says, for each file, whether your key can read it; if access has not been granted it names the page.

## What it runs

`sfx_generate.py` calls upstream's `StableAudioModel` as upstream's own `stable-audio` command does. It is not that command, for two reasons: the command takes prompts as arguments, where a process list shows them, and it loads the model once per call, where this loads it once for the whole file.

- The model is loaded with upstream's defaults: half precision on a GPU.
- Each line and take is one call of `generate` with `steps` (8) and `guidance` (classifier-free guidance scale 1.0, which is none): upstream's defaults for the post-trained models, and what the model card's own example uses. The sampler is upstream's default for the model's objective and is not chosen here.
- `seconds` is the length of every sound, 1 to 120. Upstream samples the length asked for plus six seconds of headroom and cuts the result to length.
- Take K of a line is sampled from `seed + K - 1`. The same line with the same seed and length gives the same request wherever it stands in the file; upstream's own default is a random seed.
- `variations` is the number of takes of each line, 1 to 8.

The sounds are written as 16-bit PCM WAV, stereo, at the model's own 44.1 kHz. Upstream's command writes 32-bit float; the samples are the same, clamped to full scale by upstream and then rounded to 16 bits here. Nothing is normalised, trimmed or faded.

**Prompts.** `prompt.txt` is read by the generating process. No line of it is put on a command line, in `settings.json`, in a result or in a log; `sounds.json` knows a sound by its line number. If upstream fails on a line, its traceback is printed with every prompt replaced by `<line N>`.

**Writing prompts.** Nothing was read from upstream about how to phrase a sound-effect prompt beyond the model card's one example, a plain description of the sound ("chugging train coming into station with horn"). Say what makes the sound, on what, where, and how many times.

## What it checks

`validation.json` holds, for every sound, read back from the file: seconds, sample rate, channels, peak and RMS level in dB below full scale, the share of frames that are digital silence, the share of samples at full scale, the share of 50 ms windows louder than -50 dBFS (a burst or a drone), the spectral centroid, the spectral flatness (1 is white noise) and the correlation of the two channels. `checks.ok` is true when no sound peaks below -60 dBFS, none has more than half its samples at full scale, and no two files are the same bytes. A run whose every sound is silent fails; a run with one bad sound among good ones finishes and says which.

`preview.png` is one spectrogram per sound, four across, each under its file name: time left to right over the whole sound, 40 Hz to 22 kHz on a logarithmic scale with low at the bottom, brightness from 90 dB below full scale. It shows whether the sounds differ from each other and have shape in time and frequency.

**Nothing here listens.** None of this says a sound is the one its line describes, or that it is good. A person has to play them.

## The measured run

One run, on 2026-12-19: RunPod batch `b-c8a15caa2901`, Community Cloud, an NVIDIA GeForce RTX 3070 (8 GB) at 0.13 US dollars an hour. Eight lines of text, five seconds each, one take, every param at its default. It finished at the first attempt.

| Stage | Seconds |
| --- | --- |
| install (Python 3.10.18, torch 2.7.1+cu128, the checkout, the pinned packages) | 150.5 |
| weights (nine staged files checked against their pins and copied into the cache) | 3.5 |
| generate, the whole stage | 20.4 |
| of which: loading the model | 9.0 |
| of which: the eight sounds | 3.9 |

The first sound took 1.17 s and each of the other seven 0.38 to 0.39 s: text encoding, eight sampling steps and decoding. The run was over about six minutes after the request, and the account balance fell by 0.011 US dollars.

Peak memory: 2.27 GB allocated by torch, and 2.51 GB on the whole card as nvidia-smi sampled it.

Every file is 5.0 s, 44,100 Hz, two channels, 16 bits. `checks.ok` was true: none silent, none clipped through, eight distinct files.

| Sound | Peak dBFS | RMS dBFS | Digital silence | At full scale | Active | Centroid Hz | Flatness | Channel correlation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `01-1` | -10.4 | -27.1 | 8.0% | 0 | 81% | 2590 | 0.011 | 1.00 |
| `02-1` | 0.0 | -26.7 | 9.0% | 0.03% | 55% | 713 | 0.001 | 1.00 |
| `03-1` | -14.1 | -45.1 | 6.1% | 0 | 12% | 454 | 0.002 | 1.00 |
| `04-1` | -13.8 | -29.2 | 13.2% | 0 | 68% | 91 | 0.000 | 1.00 |
| `05-1` | 0.0 | -26.5 | 11.5% | 0.007% | 39% | 5435 | 0.151 | 1.00 |
| `06-1` | -4.7 | -28.4 | 0.1% | 0 | 99% | 2768 | 0.006 | 1.00 |
| `07-1` | -18.5 | -40.4 | 15.2% | 0 | 16% | 1504 | 0.000 | 1.00 |
| `08-1` | -1.7 | -26.0 | 7.2% | 0 | 76% | 503 | 0.001 | 0.95 |

What the numbers and `preview.png` show, and no more than that:

- The eight sounds are eight different shapes in time and frequency, and none is flat noise. One is a set of gliding harmonics that stops abruptly; one a broadband onset with a decaying tail; one a row of eight short transients; one two bursts below 200 Hz; one a few bright broadband bursts; one two groups of rapid bursts over a steady low band; one a single short tonal onset that rings out; one a long low rumble.
- **Seven of the eight are the same signal in both channels** (correlation 1.00): stereo files, mono sound. Only the last has any width.
- Two sounds reach full scale and a few of their samples sit there (at most 0.03%). Upstream clamps; nothing here normalises.
- Levels differ by about 18 dB between the quietest and the loudest sound. A game would level them.
- The line that asked for four of something came back with eight transients on the sheet. Counting is not something this run suggests the model does.

**Nobody listened.** Whether any of these is the sound its line asked for, or is good, is not known.

The log reports that Flash Attention is not installed and that upstream therefore turns off its variable-length attention path. Upstream requires Flash Attention for Medium only; what its absence changes in this model's output was not compared (`flash_attention` in `recipe.ini`).

Staging before the run took about 23 minutes on a home connection: 3.5 GB down from Hugging Face and up to the bucket. The first `input add` ended with "Cloud Storage HTTP 401" after about fifteen minutes with the largest file already stored; the same command again finished the rest.

## Not verified

- Stability AI's Acceptable Use Policy and Google's Gemma Prohibited Use Policy.
- Whether any sound matches its description: no person or model listened.
- Sounds longer than five seconds, more than one take, guidance above 1, and any card but the RTX 3070 of the measured run.
- What the missing Flash Attention changes, if anything.
- `small-music` and `medium`, which are not in this recipe.
- The packages the pinned ones depend on in turn resolve at install time (`other_pip`).

# ace-music-v1-flash

[ACE Music](https://acemusic.ai) v1 Flash as a text-to-music step: a description and optional lyrics go in, and one 48 kHz stereo song comes out. A `kind = batch` recipe, `owner-accepted`. It is here for game music and stingers. The facts come from upstream's code at the pinned commit, the licence file and file list of the model repository at the pinned revision, all read on 2026-12-19, and from the RunPod run under [The measured run](#the-measured-run).

This recipe uses ACE Music v1 Flash. ACE Music: https://acemusic.ai

| | |
| --- | --- |
| Entry | `run.py`, with `ace_generate.py`, `song_check.py` and `stages.py`, `batch.py`, `py_env.py`, `anim.py` from `../batch_common` |
| Inputs | `prompt.txt` (how the song should sound) and `lyrics.txt` (the words to sing under section tags, or only `[Instrumental]`). Both must be staged; together at most 4,000 characters |
| Outputs | `song.flac`, `preview.png`, `validation.json`, `result.json` |
| GPU | `min_vram_gb = 24`, a guard: upstream names 24 GB for the bf16 language model. The one measured peak is 11.9 GB. 60 GB of disk |
| Code | `github.com/ACE-Music/ACE-Music-V1-Flash` at `7b525551f3419b2e106d848f5ed413a2f0b0c84a`: its Python package `acemusic` 0.3.2 |
| Weights | `ACE-Music/ACE-Music-V1-Flash` at `24af681c6be59f85cca8213a898de2e0b854ea04`: `lm/` (3.9 GB, bf16), `dit/` (5.9 GB) and `decoder/` (0.7 GB), 10.6 GB in all. Each weight file and tokenizer is held to the SHA-256 Hugging Face lists |
| Environment | Python 3.12, torch 2.14.0 (cu126), transformers 5.20.2, flash-linear-attention 0.6.0, soundfile 0.14.0: the versions of upstream's own `uv.lock` |

## Licence

Upstream's code is Apache-2.0. The weights are under the **ACE Music v1 Flash Community License Agreement** (TimeDomain, Inc.; `LICENSE` in the model repository, SHA-256 `a1a67b8b…16a4f16` at the pinned revision; its acceptable-use policy was last revised 2026-12-08), which is not an open-source licence. The repository is not gated. As read:

- The grant is worldwide, non-exclusive and royalty-free: use, reproduce, modify, distribute, perform. **No country is excluded**; the only territorial terms are export-control and sanctions law. California law.
- **Commercial use is permitted.** When the annual revenue of you and your affiliates first exceeds **500,000 US dollars**, you must tell TimeDomain in writing within 30 days, and need a separate written licence 90 days after that.
- **A service whose main purpose is generating music or audio** from what others supply needs a separate licence at any revenue. Music a product generates as part of something else, "such as a game", is named as exempt, and so is delivering finished outputs to a client.
- **Attribution.** A product or service that uses the model and is made available to anyone but you and your employees, commercial or not, must show "ACE Music" linked to https://acemusic.ai: on the screen where music is made or played, and on the product's listing or README. A tool without a graphical interface shows it in its help and its documentation. Individual output files need no link.
- **No training.** Neither the model nor its outputs may be used to train, distil or improve any other AI model, except one that only detects generated audio.
- **Acceptable use** (Exhibit A) binds the model and its outputs: among its eight points, no imitating the voice, name or likeness of a real, identifiable singer or artist without consent, no presenting an output as the work of a real person who did not make it, nothing unlawful or infringing, no military use. TimeDomain may revise the policy.
- **Outputs.** "We claim no rights in Outputs." You are responsible for them, including that they infringe nobody's rights; whether an output can be protected by copyright is left to the law where it is used. You indemnify TimeDomain for claims arising from your use.
- Distributing the weights themselves carries more duties (a copy of the agreement, a NOTICE file); this recipe distributes nothing.
- The language model is derived from Qwen3.5-2B-Base, Apache-2.0.

Hence `owner-accepted`, with those terms as the restriction sentence in every `result.json`. Accepting them does not remove them. Nothing in the agreement bars an individual making a game without revenue; a released game that generates music with the model at run time, or a tool built on it and given to others, owes the attribution above. Whether modelpnt itself, if published with this recipe, counts as such a product is the owner's question: the two lines at the top of this page are there in case it does.

**Gates.** None. No token reaches the runtime.

## How it is installed

Upstream offers a desktop installer and a one-line `curl … | sh` of the latest release's `install.sh`. **Neither is used.** The install stage checks out the code repository at the pinned commit and installs its Python package from that checkout (`pip install -e ".[pytorch]"`), with torch and everything the package names held at the versions of upstream's `uv.lock` by a constraints file. Upstream's Rust program `acemusic` (the command line, the service and the web page) is not built: the Python package has its own entry, `python -m acemusic.generate`, and `ace_generate.py` makes the same calls.

The weights stage fetches only `lm/` (or the one quantized folder asked for), `dit/` and `decoder/` at the pinned revision: not the drafter, not the other language models. The six files that hold weights or a vocabulary are hashed and held to their pins; the small configuration files beside them are fetched at the revision and have no digest of their own (`small_files` in `recipe.ini`). What pip resolves beyond the named packages is not pinned (`other_pip`).

## What it runs

Three models in a chain, as upstream describes them: a looped Qwen3.5 2B language model writes a short plan (tempo, key, metre, length, language) and then 25 music tokens for each second; a 2B DiT and a convolutional decoder turn the tokens into audio, one 30.72-second window at a time.

`ace_generate.py` is upstream's `acemusic.generate` written out, for three reasons: that command takes the description and lyrics as arguments, where a process list shows them; it logs the description as it starts; and it keeps both texts in a session folder. Here both are read from the caller's files by the generating process, every log line that repeats a line of either text is held back, and the session folder is removed when the song is written. The texts are in no result. What `result.json` does carry of the plan is its numbers (tempo, key, metre, language code, length), which the model chooses; the plan's own restatement of the description is left out.

`song.flac` is upstream's own "listening master", the file its `export` writes: one gain for the whole song to -16 LUFS, its soft clip, 24-bit FLAC at 48 kHz stereo.

**Instrumental or sung.** Upstream has no switch: a song is instrumental when `lyrics.txt` has no sung line, that is, when it is empty, holds only section tags such as `[Intro - low strings]`, or holds `[Instrumental]`. Say "instrumental" in the description as well. `validation.json` records which it was (`request.instrumental`), by upstream's own rule. An input cannot be left out of a batch run, so `lyrics.txt` is always staged; for an instrumental, stage one that holds the line `[Instrumental]`.

**Writing the two texts** is upstream's `docs/PROMPTING.md`: describe what a listener would hear (genre, instruments, mood, tempo), not a reference artist. The acceptable-use policy forbids imitating a real singer in any case.

| Param | Default | |
| --- | --- | --- |
| `seconds` | 30 | 5 to 600, upstream's limit. The plan is told this length; the language model may still end a little early |
| `seed` | 0 | upstream draws one at random; a recipe's run always states one |
| `lm` | `bf16` | or `int8`, `int4`, `fp8`, `mxfp8`: the quantized folders upstream publishes. They need `lm_backend = vllm` |
| `lm_backend` | `transformers` | upstream's portable baseline on plain Transformers: one token at a time, bf16 only. `vllm` is upstream's default on Linux with an NVIDIA card and is faster. **`vllm`, and so every quantized model, is written from upstream's worker command and has never run here** |

Left at upstream's defaults and not exposed: 16 midpoint steps in the DiT, no guidance, no ABC score first, no cover of a reference song, no draft model, and windows rendered as the tokens arrive. Upstream compiles the decoder with `torch.compile` by default; the recipe turns that off, because it costs about a minute to save half a second a window.

## What comes out

- `song.flac`: the song.
- `preview.png`: each channel's waveform over a spectrogram of their mean, on one time axis. Music shows as horizontal bands (held notes and their harmonics), vertical strokes (hits) and sections; noise shows as an even haze from bottom to top.
- `validation.json`, repeated in `result.json`. Read back from the file with `song_check.py`, without any model:

| | What is measured | What to read from it |
| --- | --- | --- |
| `audio` | length, sample rate, channels, and that every sample is a finite number | |
| `level` | peak and RMS in dBFS (and RMS for each channel), the share of frames that are exact digital silence, the share of samples at full scale | a master near -16 LUFS has an RMS in the high minus-teens |
| `spectrum` | flatness between 20 Hz and 16 kHz (the median over the windows that are not silent), the centre of the spectrum, and the shares of energy below 250 Hz, up to 4 kHz and above | white noise has a flatness near 0.56; a tone or music is far below 0.1 |
| `envelope` | how far the loudness of each 20 ms spreads, in dB, and the steadiest pulse between 40 and 240 a minute with how strongly it repeats | a held hum has no spread and no pulse. The pulse can sit on a multiple or a fraction of the tempo a person would tap |
| `stereo` | the correlation of the two channels | 1.0 is one signal on both |
| `checks` | 48 kHz stereo; has samples; not silent (RMS above -60 dBFS and under half digital silence); not clipped throughout (under a tenth of samples at full scale); length within a tenth of what was asked | all but the length end the run when false, and the file is then not kept. The length is only stated |
| `generation` | the tokens and seconds of each language-model stage, the DiT and decoder seconds, the windows, and the plan's numbers | |

**Nothing here listens.** A drone passes every check. The measurements can say the file is not silence, not noise and not a square wave; they cannot say it is good music, or the music asked for.

## The measured run

One run, on RunPod, 2026-12-19, batch `b-9e0e84119507`: an NVIDIA RTX A5000 (24 GB, Secure Cloud, CA-MTL-1, 0.27 USD an hour), the defaults above, a description asking for a tense, sparse orchestral underscore (low strings, a slow soft timpani pulse, distant brass, no vocals) and `[Instrumental]` as the lyrics.

| | |
| --- | --- |
| Install | 221 s |
| Weights | 18 s: 10.6 GB downloaded and hashed |
| Generate | 99 s for the stage; 91 s inside the generating process, most of it starting up: the language model took 7 s to load and 37 s to read its first 89 tokens (kernels compiling on first use), the DiT's text encoding 8 s |
| Language model | the plan in two passes, 177 and 21 tokens; then 737 music tokens in 25.2 s, 29 a second: just faster than the 25 a second the song plays at |
| DiT and decoder | one window: 16 steps in 2.1 s, decoded in 1.5 s |
| Whole run | 343 s from the script's start to its end on a card that held nothing; about 6.5 minutes of Pod, about 0.03 USD |
| Peak memory | 11.9 GB of the card by `nvidia-smi` |
| Song | 29.44 s, 48 kHz, stereo, 24-bit FLAC, 5.0 MB; the plan chose 107 bpm, E♭ major, 4 beats, language `zxx` (none) |
| Level | peak -0.36 dBFS, RMS -16.8 dBFS (left -16.7, right -16.8), no digital silence, no sample at full scale |
| Spectrum | flatness 0.0001; centre 109 Hz; 88% of the energy below 250 Hz, 12% between 250 Hz and 4 kHz, none to speak of above |
| Envelope | spread 10.5 dB; steadiest pulse 176.5 a minute at strength 0.28 |
| Stereo | correlation 0.83 |
| Checks | all true |

What the preview shows: three swells of about nine seconds each, each starting with a loud attack and dying away, the last thinning into a row of small even pulses and ending near 27 s with two seconds of near silence after it. The spectrogram is stacked horizontal lines under about 3 kHz, densest below 500 Hz, with fainter harmonics to 10 kHz in the louder middle: held, pitched, low notes. That is what low strings with swells would look like, and it is not noise (the flatness is five thousand times below white noise's) and not silence. **Nobody has listened to it.** Whether it sounds like an orchestra, whether it is tense, and whether the pulse is the timpani asked for, the measurements cannot say. The measured pulse (176.5) is not the plan's tempo (107) nor a simple multiple of it; in sparse music with three attacks in thirty seconds that figure means little.

The `validation.json` of that run names only the second pass of the plan under `generation.language_model.plan`; the script now adds a stage's passes up.

## Limits

- **Nobody has heard the output**, and one seed of one prompt has run.
- **Lyrics have not run.** Only an instrumental has. Singing, the thirty languages and section tags are upstream's claims.
- **No song longer than 30 seconds has run.** Past 30.72 s a song is rendered as several windows, which this run never exercised; a 10-minute song is 15,000 tokens, about nine minutes of language model at the measured rate.
- **The slow language-model path.** Plain Transformers decodes one token at a time, about real time on an A5000. Upstream's fast path is vLLM, with or without its draft model; it is written here and unproven, and so is every quantized model.
- **Start-up is most of a short run.** About 50 of the 91 seconds were loading and first-use compiling. A warning in the log says the `causal_conv1d` kernel is not installed and a slower reference path runs; upstream lists it as optional.
- **One card.** 11.9 GB peak on a 24 GB card suggests a 16 GB card would do for bf16; none has been tried, and `min_vram_gb` stays at upstream's 24.
- **The length is asked for, not enforced.** The music ended near 27 s of the 30 asked, inside a 29.44 s file.
- **Not bit-reproducible across cards** as far as anyone here has checked: one seed, one run.
- **No loop points, no stems, no stinger trimming.** The file is a song with a beginning and an end; cutting it for a game is the caller's work.

**Unverified.** `lm_backend = vllm` and the quantized language models. Sung lyrics. Songs longer than one window. Everything the install leaves unpinned (`other_pip`, `small_files`). Other cards and lengths than the measured run.

## Run

```sh
R=recipes/ace-music-v1-flash/recipe.ini
modelpnt --recipe "$R" input send --bucket my-bucket --prefix music/cue-01 --name prompt.txt --path prompt.txt --yes
modelpnt --recipe "$R" input send --bucket my-bucket --prefix music/cue-01 --name lyrics.txt --path lyrics.txt --yes
modelpnt --recipe "$R" batch plan --bucket my-bucket --prefix music/cue-01 --max-run-s 2700
```

That prints the plan and the most the run can cost. Add `--yes` to `batch run` to spend, and poll with `modelpnt batch show`.

Tests: `python -B -m unittest discover -s recipes/ace-music-v1-flash`

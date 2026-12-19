"""Every sound a prompt file asks for, through upstream's own model class.
run.py starts this in the recipe's environment:

    python sfx_generate.py settings.json

It is upstream's `stable-audio` command written out as the Python calls
that command makes, for two reasons. Upstream's command line takes the
prompts as arguments, where a process list shows them; here they are read
from the caller's file. And upstream loads the model once per command;
here it is loaded once for the whole list.

settings.json names every path and choice. The sounds are written as
16-bit WAV files at the model's own rate, `NN-K.wav` for line NN and take
K, and what happened is written to the `report` path: seconds per sound,
the rate and torch's peak. Nothing of a prompt is printed or reported.
"""
import json
from pathlib import Path
import sys
import time
import traceback
import wave

MOST_LINES = 32
PROMPT_LIMIT = 400
NEEDED = ("upstream", "model", "prompt_file", "folder", "report", "seconds", "seed", "variations", "steps",
          "guidance")


def read_settings(path):
    settings = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [name for name in NEEDED if name not in settings]
    if missing:
        raise ValueError(f"settings.json lacks {', '.join(missing)}")
    return settings


def read_prompts(path):
    """The descriptions, one a line. Blank lines are skipped, so a sound's
    number is its place among the lines that say something. The errors
    name a line by its number and never repeat its text."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise ValueError("prompt.txt must be UTF-8 text") from None
    lines = [line.strip() for line in text.lstrip("\ufeff").splitlines() if line.strip()]
    if not 1 <= len(lines) <= MOST_LINES:
        raise ValueError(f"prompt.txt holds 1 to {MOST_LINES} lines, one sound each; this one holds {len(lines)}")
    for number, line in enumerate(lines, 1):
        if len(line) > PROMPT_LIMIT or not line.isprintable():
            raise ValueError(f"line {number} of prompt.txt is not printable text of at most {PROMPT_LIMIT} characters")
    return lines


def sound_name(line, take):
    return f"{line:02d}-{take}.wav"


def redact(text, prompts):
    """A traceback with every prompt taken out of it, longest first, so a
    failure can be read in the log without the caller's words in it."""
    for number, prompt in sorted(enumerate(prompts, 1), key=lambda item: -len(item[1])):
        text = text.replace(prompt, f"<line {number}>")
    return text


def pcm16(samples):
    """Interleaved little-endian 16-bit bytes from a float tensor of shape
    (channels, frames) in -1 to 1."""
    import torch

    whole = (samples.detach().to(torch.float32).clamp(-1, 1) * 32767).round().to(torch.int16)
    return whole.t().contiguous().cpu().numpy().astype("<i2").tobytes()


def write_wav(path, data, channels, rate):
    with wave.open(str(path), "wb") as sink:
        sink.setnchannels(channels)
        sink.setsampwidth(2)
        sink.setframerate(rate)
        sink.writeframes(data)


def generate(settings, clock=time.perf_counter):
    # Upstream is imported from its checkout: its package is not installed,
    # so nothing is built on the machine.
    sys.path.insert(0, settings["upstream"])
    import torch
    from stable_audio_3 import StableAudioModel

    prompts = read_prompts(settings["prompt_file"])
    folder = Path(settings["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    started = clock()
    model = StableAudioModel.from_pretrained(settings["model"])
    rate = int(model.model.sample_rate)
    loaded = round(clock() - started, 3)
    sounds = []
    for line, prompt in enumerate(prompts, 1):
        for take in range(1, settings["variations"] + 1):
            seed = settings["seed"] + take - 1
            began = clock()
            try:
                audio = model.generate(prompt=prompt, duration=settings["seconds"], steps=settings["steps"],
                                       cfg_scale=float(settings["guidance"]), seed=seed, disable_tqdm=True)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            except Exception:
                print(redact(traceback.format_exc(), prompts), file=sys.stderr, flush=True)
                raise RuntimeError(f"upstream could not make line {line}, take {take}: its error is above") from None
            took = round(clock() - began, 3)
            if audio.dim() != 3 or audio.shape[0] != 1 or not audio.shape[2]:
                raise RuntimeError(f"line {line}, take {take}: upstream returned audio of shape {tuple(audio.shape)}")
            name = sound_name(line, take)
            write_wav(folder / name, pcm16(audio[0]), int(audio.shape[1]), rate)
            sounds.append({"line": line, "take": take, "file": name, "seed": seed, "generate_s": took})
            print(f"sound {name}: {took} s", flush=True)
    cuda = torch.cuda.is_available()
    return {
        "model": settings["model"], "sample_rate": rate, "load_s": loaded, "sounds": sounds,
        "half_precision": bool(model.model_half), "device": str(model.device),
        "torch_peak_bytes": int(torch.cuda.max_memory_allocated()) if cuda else None,
        "gpu": torch.cuda.get_device_name(0) if cuda else "", "torch": torch.__version__,
    }


def main(argv=None):
    words = sys.argv[1:] if argv is None else argv
    if len(words) != 1:
        raise SystemExit("usage: sfx_generate.py settings.json")
    settings = read_settings(words[0])
    report = generate(settings)
    Path(settings["report"]).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

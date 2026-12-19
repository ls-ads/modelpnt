"""Every sound of one run, through upstream's own pipeline class. run.py
starts this in the recipe's environment:

    python moss_generate.py settings.json

It is upstream's infer_from_pipeline.py written out as the calls that
script makes, for three reasons. Upstream's command takes the prompt as
an argument, where a process list shows it; here the lines are read from
the caller's file. Upstream loads the model for one sound and exits; here
it is loaded once for the whole file. And upstream saves with torchaudio,
which it pairs with torchcodec for that; here each sound is written with
soundfile, which upstream pins too, as 24-bit PCM.

settings.json names every path and choice. What happened is written to
the `report` path it names: seconds for the load and for each sound, and
torch's peak. No line of the prompt file is printed or reported.
"""
import json
import os
from pathlib import Path
import sys
import time

import sounds

NEEDED = ("upstream", "model", "prompt_file", "folder", "report", "seconds", "seed", "variations", "steps",
          "guidance", "shift")
# 24 bits a sample: what a game engine or an editor opens without asking,
# and finer than anything the model's decoder resolves.
SUBTYPE = "PCM_24"


def read_settings(path):
    settings = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [name for name in NEEDED if name not in settings]
    if missing:
        raise ValueError(f"settings.json lacks {', '.join(missing)}")
    return settings


def quiet(steps):
    """In place of upstream's progress bar: a hundred steps a sound would
    fill the log with nothing a reader needs."""
    return steps


def generate(settings, clock=time.perf_counter):
    # Upstream wraps its transformer in torch.compile, and its own shell
    # script turns that off before Python starts. So does this.
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    # Upstream's script puts the checkout's root on the path the same way:
    # the folder moss_soundeffect_v2 is the package.
    sys.path.insert(0, settings["upstream"])
    import soundfile
    import torch
    from moss_soundeffect_v2 import MossSoundEffectPipeline

    lines = sounds.read_prompts(settings["prompt_file"])
    folder = Path(settings["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    started = clock()
    pipeline = MossSoundEffectPipeline.from_pretrained(settings["model"], torch_dtype=torch.bfloat16, device="cuda")
    loaded = round(clock() - started, 3)
    made = []
    for line, take, name in sounds.names(len(lines), settings["variations"]):
        seed = settings["seed"] + take - 1
        began = clock()
        audio = pipeline(prompt=lines[line - 1], seconds=settings["seconds"], num_inference_steps=settings["steps"],
                         cfg_scale=settings["guidance"], sigma_shift=settings["shift"], seed=seed,
                         progress_bar_cmd=quiet)
        # (batch, channels, samples) to (samples, channels), as floats.
        wave = audio[0].detach().to(torch.float32).cpu().numpy().T
        soundfile.write(str(folder / name), wave, pipeline.sample_rate, subtype=SUBTYPE)
        seconds = round(clock() - began, 3)
        made.append({"line": line, "take": take, "file": name, "seed": seed, "generate_s": seconds,
                     # Before the file's 24 bits: above 1 means the writer cut it off.
                     "peak_before_writing": round(float(abs(wave).max()), 6)})
        print(f"sound {name[:-4]} written in {seconds} s", flush=True)
    return {"sounds": made, "load_s": loaded, "sample_rate": int(pipeline.sample_rate), "subtype": SUBTYPE,
            "torch_peak_bytes": int(torch.cuda.max_memory_allocated()), "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__, "compiled": os.environ.get("TORCHDYNAMO_DISABLE") != "1"}


def main(argv=None):
    words = sys.argv[1:] if argv is None else argv
    if len(words) != 1:
        raise SystemExit("usage: moss_generate.py settings.json")
    settings = read_settings(words[0])
    report = generate(settings)
    Path(settings["report"]).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

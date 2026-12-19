"""MOSS-SoundEffect v2.0: lines of text to short sound effects, one or more
takes of each, for game sound design.

modelpnt starts this on a rented GPU as a batch recipe. Every pin comes
from recipe.ini through the run's job file. Stages:

    gpu       the card and its memory, from nvidia-smi
    install   the pinned Python and torch in the run's own folder (see
              py_env.py), OpenMOSS/MOSS-TTS at its pinned commit, and what
              its moss_soundeffect_v2 package imports, at upstream's pins
    weights   the checkpoint at its pinned revision: transformer, VAE,
              text encoder and tokenizer, each large file held to a SHA-256
    generate  python moss_generate.py settings.json (upstream's pipeline
              class: see that file), then every sound is read back,
              measured (sounds.py), drawn on one sheet of spectrograms and
              packed
    result    result.json

The lines of prompt.txt are read by the generating process itself: they
are on no command line, in no result and in no log.
"""
import json
from pathlib import Path
import shutil
import sys
import tarfile

import anim
import batch
import py_env
import sounds
import stages

URL = "https://github.com/OpenMOSS/MOSS-TTS.git"
# Upstream's limit, from the checkpoint's model_index.json.
MAX_SECONDS = 30
MAX_VARIATIONS = 8
# What the checkpoint's model_index.json states and upstream's decoder gives.
RATE = 48000
# The files of the checkpoint the pipeline reads, and the digest pin of
# each large one. The small ones are text, held by the revision.
FILES = ["model_index.json", "scheduler/scheduler_config.json", "transformer/config.json", "vae/config.json",
         "text_encoder/config.json", "text_encoder/generation_config.json",
         "text_encoder/model.safetensors.index.json", "tokenizer/*"]
DIGESTS = {
    "transformer_sha256": "transformer/diffusion_pytorch_model.safetensors",
    "vae_sha256": "vae/vae_128d_48k.pth",
    "text_encoder_00001_sha256": "text_encoder/model-00001-of-00002.safetensors",
    "text_encoder_00002_sha256": "text_encoder/model-00002-of-00002.safetensors",
    "tokenizer_sha256": "tokenizer/tokenizer.json",
}
# Upstream's package is run from the checkout, as its own script runs it.
IMPORTS = ("moss_soundeffect_v2", "soundfile", "numpy", "PIL")
# The PyPI name of each thing upstream's package imports, and its pin.
PINNED = {"numpy": "numpy", "einops": "einops", "pillow": "pillow", "tqdm": "tqdm", "safetensors": "safetensors",
          "transformers": "transformers", "diffusers": "diffusers", "ftfy": "ftfy", "regex": "regex",
          "soundfile": "soundfile", "imageio": "imageio", "descript-audiotools": "audiotools"}
SEEDS = 2**31 - 1


def needs(_recipe):
    return ("code", "python", "torch", "torchaudio", "torchvision", *PINNED.values())


def decimal(recipe, name, low, high):
    try:
        value = float(recipe["params"][name])
    except ValueError:
        raise ValueError(f"recipe param `{name}` is a number, {low} to {high}") from None
    if not low <= value <= high:
        raise ValueError(f"recipe param `{name}` is {low} to {high}")
    return value


def seconds(recipe):
    """How long each sound is. Upstream rounds to a tenth of a second and
    tells the model that figure in words, so the same is done here."""
    return round(decimal(recipe, "seconds", 0.5, MAX_SECONDS), 1)


def choices(recipe):
    """Every choice of the run, checked: what moss_generate.py is told."""
    variations = batch.number(recipe, "variations", 1, MAX_VARIATIONS)
    return {"seconds": seconds(recipe), "seed": batch.number(recipe, "seed", 0, SEEDS - MAX_VARIATIONS),
            "variations": variations, "steps": batch.number(recipe, "steps", 1, 500),
            "guidance": decimal(recipe, "guidance", 1, 20), "shift": decimal(recipe, "shift", 0.1, 20)}


def check(recipe):
    choices(recipe)
    py_env.pin(recipe, "torch_index", py_env.URL)
    for name in DIGESTS:
        py_env.digest_pin(recipe, name)


def packages(recipe):
    """What upstream's package imports, at upstream's own pins. The package
    itself is not installed: it is run from the checkout."""
    return [f"{package}=={py_env.pin(recipe, name)}" for package, name in PINNED.items()]


def stage_install(run, _inputs):
    recipe = run.recipe
    py_env.make_venv(recipe)
    py_env.install_torch(recipe, extra=("torchaudio", "torchvision"))
    batch.checkout("upstream", URL, batch.commit(recipe, "code"))
    py_env.pip(*packages(recipe))
    names = ("torch", "torchaudio", "transformers", "diffusers", "numpy", "soundfile", "PIL")
    found = py_env.held(recipe, py_env.measure(names), names=("python", "torch", "transformers", "numpy"))
    py_env.importable(found, names)
    found["imports"] = py_env.import_check(IMPORTS, cwd="upstream")
    return {"environment": found}


def model_folder(recipe):
    """Where the weights stage leaves the checkpoint, in this run's own
    cache: the folder upstream's pipeline is given."""
    return Path(batch.snapshot_folder(recipe["checkpoint"], recipe["revision"]))


def stage_weights(run, _inputs):
    recipe = run.recipe
    batch.fetch_snapshot(recipe["checkpoint"], recipe["revision"], patterns=FILES + sorted(DIGESTS.values()))
    folder = model_folder(recipe)
    return {name.removesuffix("_sha256"): py_env.check_digest(recipe, name, folder / path)
            for name, path in DIGESTS.items()}


def settings(recipe, folder, upstream):
    """Everything moss_generate.py is told, and nothing of the prompt but
    where its file is."""
    return dict(choices(recipe), upstream=str(upstream), model=str(model_folder(recipe)),
                prompt_file=str(folder / "prompt.txt"), folder=str(folder / "sounds"),
                report=str(folder / "report.json"))


def pack(target, folder, files):
    """The product: every sound and the index, in one tar in a fixed
    order, named as they are named beside it."""
    with tarfile.open(target, "w") as archive:
        for name in files:
            archive.add(folder / name, arcname=name, recursive=False)


def collect(run, made, told, lines):
    """Read every sound upstream's pipeline wrote, keep it under its name,
    and write the index, the measurements, the sheet and the archive."""
    import soundfile

    source = Path(told["folder"])
    kept = run.out / "sounds"
    kept.mkdir(exist_ok=True)
    timed = {item["file"]: item for item in made["sounds"]}
    index, measured, panels = [], {}, []
    for line, take, name in sounds.names(lines, told["variations"]):
        if name not in timed or not (source / name).is_file():
            raise RuntimeError(f"upstream's pipeline ended without writing {name}")
        samples, rate = soundfile.read(str(source / name), dtype="float64", always_2d=True)
        facts = sounds.measure(samples, rate)
        file = f"sounds/{name}"
        target = kept / name
        shutil.copyfile(source / name, target)
        measured[file] = dict(facts, generate_s=timed[name]["generate_s"],
                              peak_before_writing=timed[name]["peak_before_writing"])
        index.append({"line": line, "take": take, "file": file, "duration_s": facts["duration_s"],
                      "seed": timed[name]["seed"], "bytes": target.stat().st_size, "sha256": stages.sha256(target)})
        level = "silent" if facts["peak_dbfs"] is None else f"peak {facts['peak_dbfs']:.1f} dB"
        panels.append((f"{name[:-4]}  {level}", samples, rate))
    stages.write_json(run.path("sounds.json"), {
        "sample_rate": made["sample_rate"], "format": f"WAV {made['subtype']}", "seconds": told["seconds"],
        "lines": lines, "variations": told["variations"], "sounds": index,
        "note": "line N is the Nth line of the prompt file that is not empty; the lines themselves are not kept"})
    pack(run.path("sounds.tar"), run.out, [run.name("sounds.json"), *[item["file"] for item in index]])
    each = [item["generate_s"] for item in made["sounds"]]
    anim.report(run, {
        "file": run.name("sounds.tar"), "bytes": run.path("sounds.tar").stat().st_size, "count": len(index),
        "check": sounds.verdict(measured, told["seconds"], RATE), "sounds": measured,
        "request": {name: told[name] for name in ("seconds", "seed", "variations", "steps", "guidance", "shift")},
        "sampling": {"load_s": made["load_s"], "sound_s": {"mean": round(sum(each) / len(each), 3),
                                                             "least": min(each), "most": max(each)},
                     "torch_peak_bytes": made["torch_peak_bytes"], "compiled": made["compiled"],
                     "note": "load_s is reading the weights onto the card; a sound's time is its prompt encoding, "
                             "sampling, decoding and writing"},
        "preview": sounds.sheet(panels, run.path("preview.png")),
    })


def stage_generate(run, inputs):
    recipe = run.recipe
    # Read here only to refuse a file upstream could not take, before the
    # GPU is used. The generating process reads the file itself.
    lines = len(sounds.read_prompts(inputs / "prompt.txt"))
    folder = (Path.cwd() / "moss").resolve()
    folder.mkdir(exist_ok=True)
    (folder / "prompt.txt").write_bytes((inputs / "prompt.txt").read_bytes())
    told = settings(recipe, folder, Path("upstream").resolve())
    stages.write_json(folder / "settings.json", told)
    driver = Path(__file__).with_name("moss_generate.py")
    facts = anim.run_commands(
        [("generate", [str(py_env.interpreter()), str(driver), str(folder / "settings.json")], told["report"])],
        folder)
    collect(run, json.loads(Path(told["report"]).read_text(encoding="utf-8")), told, lines)
    return facts


SCRIPT = anim.Script(
    __file__, __doc__,
    {"gpu": py_env.stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="sounds.tar", needs=needs, check=check, python=py_env.python_for,
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

"""Stable Audio 3 Small SFX: a file of descriptions to a folder of short
sound effects, one or more takes of each.

modelpnt starts this on a rented GPU as a batch recipe. Every pin comes
from recipe.ini through the run's job file. Stages:

    gpu       the card and its memory, from nvidia-smi
    install   the pinned Python and torch in the run's own folder (see
              py_env.py), Stability-AI/stable-audio-3 at its pinned
              commit, and the packages it imports at the versions of its
              own lock file
    weights   the gated checkpoint and its text encoder, which modelpnt
              staged from the person's machine: each file is held to its
              [fetch] pin and put in this run's offline cache as the
              pinned snapshot. Nothing is downloaded here
    generate  python sfx_generate.py settings.json (upstream's model
              class: see that file), then every sound is read back and
              measured (sound_check.py), drawn on preview.png and packed
              into sounds.tar
    result    result.json

The prompts are read from prompt.txt by the generating process itself:
they are on no command line, in no result and in no log.
"""
import json
from pathlib import Path
import shutil
import sys
import tarfile

import anim
import batch
import py_env
import sfx_generate
import stages

URL = "https://github.com/Stability-AI/stable-audio-3.git"
# Upstream's name for the checkpoint this recipe pins.
MODEL = "small-sfx"
# The small models' longest sound, from upstream's README.
MOST_SECONDS = 120
MOST_TAKES = 8
WEIGHTS = "weights"
# The files of the gated repository upstream reads: the checkpoint, its
# configuration, and the T5Gemma text encoder with its tokenizer.
ENCODER = "t5gemma-b-b-ul2"
FILES = ("model.safetensors", "model_config.json", f"{ENCODER}/config.json", f"{ENCODER}/generation_config.json",
         f"{ENCODER}/model.safetensors", f"{ENCODER}/special_tokens_map.json", f"{ENCODER}/tokenizer.json",
         f"{ENCODER}/tokenizer.model", f"{ENCODER}/tokenizer_config.json")
# Package -> pin name: what upstream's pyproject asks for, and Pillow.
PINNED = {"transformers": "transformers", "huggingface-hub": "huggingface_hub", "tokenizers": "tokenizers",
          "numpy": "numpy", "safetensors": "safetensors", "einops": "einops", "einops-exts": "einops_exts",
          "packaging": "packaging", "tqdm": "tqdm", "soundfile": "soundfile", "pillow": "pillow"}
IMPORTS = ("stable_audio_3", "transformers", "numpy", "PIL")
SOUNDS = "sounds"


def needs(_recipe):
    return ("code", "python", "torch", "torchaudio", *PINNED.values())


def decimal(recipe, name, low, high):
    try:
        value = float(recipe["params"][name])
    except ValueError:
        raise ValueError(f"recipe param `{name}` is a number, {low} to {high}") from None
    if not low <= value <= high:
        raise ValueError(f"recipe param `{name}` is {low} to {high}")
    return value


def staged(name):
    """The input a file of the repository is staged as."""
    return f"{WEIGHTS}/{name}"


def check_files(recipe):
    """Every file upstream reads is pinned under [fetch], from the
    checkpoint at its revision. A missing line would be a file nobody
    holds to a digest."""
    pinned = {item["input"]: item for item in recipe.get("fetch", [])}
    for name in FILES:
        item = pinned.get(staged(name))
        if not item or not (item.get("sha256") or item.get("blob")):
            raise ValueError(f"the recipe pins no [fetch] entry for {staged(name)}")
        if (item["repo"], item["revision"], item["path"]) != (recipe["checkpoint"], recipe["revision"], name):
            raise ValueError(f"the [fetch] entry for {staged(name)} is not {name} of the checkpoint at its revision")


def check(recipe):
    batch.number(recipe, "seconds", 1, MOST_SECONDS)
    batch.number(recipe, "seed", 0, 2**31 - 1 - MOST_TAKES)
    batch.number(recipe, "variations", 1, MOST_TAKES)
    batch.number(recipe, "steps", 1, 100)
    decimal(recipe, "guidance", 1, 20)
    py_env.pin(recipe, "torch_index", py_env.URL)
    check_files(recipe)


def settings(recipe, folder, upstream):
    """Everything sfx_generate.py is told, and nothing of the prompts but
    where their file is."""
    return {
        "upstream": str(upstream), "model": MODEL, "prompt_file": str(folder / "prompt.txt"),
        "folder": str(folder / SOUNDS), "report": str(folder / "report.json"),
        "seconds": batch.number(recipe, "seconds", 1, MOST_SECONDS),
        "seed": batch.number(recipe, "seed", 0, 2**31 - 1 - MOST_TAKES),
        "variations": batch.number(recipe, "variations", 1, MOST_TAKES),
        "steps": batch.number(recipe, "steps", 1, 100), "guidance": decimal(recipe, "guidance", 1, 20),
    }


def packages(recipe):
    """What upstream imports, at the versions its own lock holds. The
    package itself is not installed: it is imported from the checkout."""
    return [f"{package}=={py_env.pin(recipe, name, py_env.VERSION)}" for package, name in PINNED.items()]


def stage_install(run, _inputs):
    recipe = run.recipe
    py_env.make_venv(recipe)
    py_env.install_torch(recipe, extra=("torchaudio",))
    batch.checkout("upstream", URL, batch.commit(recipe, "code"))
    py_env.pip(*packages(recipe))
    names = ("torch", "torchaudio", "transformers", "huggingface_hub", "numpy", "safetensors", "PIL")
    found = py_env.held(recipe, py_env.measure(names), names=("python", "torch", "transformers", "numpy"))
    py_env.importable(found, names)
    found["imports"] = py_env.import_check(IMPORTS, cwd="upstream")
    return {"environment": found}


def stage_weights(run, inputs):
    """The staged files, checked again where they arrived, as the pinned
    snapshot of the checkpoint in this run's own cache. Upstream asks the
    hub for the repository by name; offline, that is this folder."""
    recipe = run.recipe
    stages.check_fetched(recipe, inputs, needed=tuple(staged(name) for name in FILES))
    files = {name: Path(inputs) / WEIGHTS / name for name in FILES}
    folder = batch.seed_files(recipe["checkpoint"], recipe["revision"], files)
    return {"repository": recipe["checkpoint"], "revision": recipe["revision"], "files": len(files),
            "bytes": sum((folder / name).stat().st_size for name in FILES),
            "held_to": "the [fetch] pins: SHA-256 for the large files, Git blob id for the small ones"}


def index(made, measured):
    """sounds.json: which file is which line and take, and how long it
    is. A line is known by its number; its text is not repeated."""
    lengths = {sound["file"]: sound for sound in measured}
    return {
        "sample_rate": made["sample_rate"],
        "sounds": [{"line": sound["line"], "take": sound["take"], "file": f"{SOUNDS}/{sound['file']}",
                    "seed": sound["seed"], "seconds": lengths[sound["file"]]["seconds"],
                    "channels": lengths[sound["file"]]["channels"]} for sound in made["sounds"]],
    }


def pack(target, listing, files):
    """The product: the index and every sound, flat, in a fixed order."""
    with tarfile.open(target, "w") as archive:
        archive.add(listing, arcname="sounds.json", recursive=False)
        for path in files:
            archive.add(path, arcname=Path(path).name, recursive=False)
    return target


def stage_generate(run, inputs):
    import sound_check

    recipe = run.recipe
    # Read here only to refuse a file upstream could not take, before the
    # GPU is used. The generating process reads the file itself.
    lines = len(sfx_generate.read_prompts(inputs / "prompt.txt"))
    folder = (Path.cwd() / "sfx").resolve()
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir()
    (folder / "prompt.txt").write_bytes((inputs / "prompt.txt").read_bytes())
    told = settings(recipe, folder, (Path.cwd() / "upstream").resolve())
    stages.write_json(folder / "settings.json", told)
    driver = Path(__file__).with_name("sfx_generate.py")
    facts = anim.run_commands(
        [("generate", [str(py_env.interpreter()), str(driver), str(folder / "settings.json")], told["report"])],
        folder)
    made = json.loads(Path(told["report"]).read_text(encoding="utf-8"))
    if len(made["sounds"]) != lines * told["variations"]:
        raise RuntimeError(f"{len(made['sounds'])} sounds were written where {lines * told['variations']} were asked")

    # The sounds are upstream's samples, as 16-bit files, under their names.
    kept = run.out / SOUNDS
    shutil.rmtree(kept, ignore_errors=True)
    kept.mkdir(parents=True)
    paths = [Path(shutil.copyfile(Path(told["folder"]) / sound["file"], kept / sound["file"]))
             for sound in made["sounds"]]
    measured = [sound_check.measure(path) for path in paths]
    timings = {sound["file"]: sound["generate_s"] for sound in made["sounds"]}
    for sound in measured:
        sound["generate_s"] = timings[sound["file"]]
    stages.write_json(run.path("sounds.json"), index(made, measured))
    drawn = sound_check.sheet(paths, run.path("preview.png"))
    pack(run.path("sounds.tar"), run.path("sounds.json"), paths)
    seconds = sorted(timings.values())
    anim.report(run, {
        "file": "sounds.tar", "bytes": run.path("sounds.tar").stat().st_size,
        "checks": sound_check.overall(measured, [stages.sha256(path) for path in paths]),
        "sounds": measured,
        "request": {name: told[name] for name in ("model", "seconds", "seed", "variations", "steps", "guidance")},
        "lines": lines,
        "sampling": {"load_s": made["load_s"], "generate_s_total": round(sum(seconds), 3),
                     "generate_s_first": made["sounds"][0]["generate_s"],
                     "generate_s_median": seconds[len(seconds) // 2],
                     "torch_peak_bytes": made["torch_peak_bytes"], "half_precision": made["half_precision"],
                     "device": made["device"], "torch": made["torch"],
                     "note": "each figure is one call of upstream's generate: text encoding, sampling and "
                             "decoding; the first also warms the card up"},
        "preview": drawn,
    })
    if all(sound["silent"] for sound in measured):
        raise RuntimeError("every sound that was written is silent: see validation.json")
    return facts


SCRIPT = anim.Script(
    __file__, __doc__,
    {"gpu": py_env.stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="sounds.tar", needs=needs, check=check, python=py_env.python_for,
    extra=lambda recipe: {"model": MODEL},
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

"""ACE Music v1 Flash, text to music: a description and optional lyrics
to one 48 kHz stereo song.

modelpnt starts this on a rented GPU as a batch recipe. Every pin comes
from recipe.ini through the run's job file. Stages:

    gpu       the card and its memory, from nvidia-smi
    install   the pinned Python and torch in the run's own folder (see
              py_env.py), ACE-Music/ACE-Music-V1-Flash at its pinned
              commit, and its `acemusic` package with what it imports
              held at the versions of upstream's own lock file
    weights   the language model folder the run asked for, the DiT and
              the audio decoder, at the pinned revision, each weight file
              held to a SHA-256
    generate  python ace_generate.py settings.json (upstream's own
              pipeline: see that file), then the song is read back,
              measured (song_check.py) and drawn as preview.png
    result    result.json

The description and the lyrics are read from prompt.txt and lyrics.txt
by the generating process itself: they are on no command line, in no
log and in no result.
"""
import json
from pathlib import Path
import re
import sys

import anim
import batch
import py_env
import stages

URL = "https://github.com/ACE-Music/ACE-Music-V1-Flash.git"
# The language model folders upstream publishes for PyTorch, by the
# recipe's name for each. The MLX folders are for Apple silicon.
LM_FOLDERS = {"bf16": "lm", "int8": "lm-int8", "int4": "lm-int4", "fp8": "lm-fp8", "mxfp8": "lm-mxfp8"}
BACKENDS = ("transformers", "vllm")
# Upstream's limits: a song of at most 600 seconds, and a description and
# lyrics of at most 4,096 characters together with the headings upstream
# puts around them (ace_generate.py holds the text to that exactly).
MAX_SECONDS = 600
MAX_TEXT = 4000
# Markers of the language model's own chat format: upstream refuses them
# in the fields it checks, and here they are refused in both texts.
MARKERS = re.compile(r"</?think>|<\|[^|]*\|>")
# The package and what it imports, each as {package: pin name}, at the
# versions of upstream's uv.lock.
PINNED = {
    "transformers": "transformers", "tokenizers": "tokenizers", "huggingface-hub": "huggingface_hub",
    "numpy": "numpy", "scipy": "scipy", "pyyaml": "pyyaml", "soundfile": "soundfile", "tinytag": "tinytag",
    "loguru": "loguru", "safetensors": "safetensors", "py3langid": "py3langid",
    "flash-linear-attention": "flash_linear_attention", "fla-core": "fla_core",
    "compressed-tensors": "compressed_tensors", "einops": "einops", "matplotlib": "matplotlib",
}
IMPORTS = ("acemusic.pipeline", "acemusic.session", "acemusic.audio_output", "acemusic.backend",
           "acemusic.backend.pytorch.worker", "acemusic.backend.pytorch.lm_transformers", "soundfile", "matplotlib")


def backend(recipe):
    return batch.choice(recipe, "lm_backend", BACKENDS)


def language_model(recipe):
    """The language model's folder name in the repository. Stock
    Transformers runs the bf16 weights only; upstream's worker says so."""
    chosen = batch.choice(recipe, "lm", tuple(LM_FOLDERS))
    if chosen != "bf16" and backend(recipe) == "transformers":
        raise ValueError(f"recipe param `lm` = {chosen} needs lm_backend = vllm: plain Transformers runs bf16 only")
    return LM_FOLDERS[chosen]


def lm_digest(recipe):
    """The digest pin of the chosen language model's weights."""
    return language_model(recipe).replace("-", "_") + "_sha256"


def digests(recipe):
    """Every weight file's digest pin for this run's configuration."""
    return [lm_digest(recipe), "loop_sha256", "lm_tokenizer_sha256", "dit_sha256", "dit_tokenizer_sha256",
            "decoder_sha256"]


def needs(recipe):
    wanted = ["code", "python", "torch", *PINNED.values()]
    return (*wanted, "vllm") if backend(recipe) == "vllm" else tuple(wanted)


def check(recipe):
    batch.number(recipe, "seconds", 5, MAX_SECONDS)
    batch.number(recipe, "seed", 0, 2**32 - 1)
    language_model(recipe)
    py_env.pin(recipe, "torch_index", py_env.URL)
    for name in (*LM_FOLDERS.values(), "loop", "lm_tokenizer", "dit", "dit_tokenizer", "decoder"):
        py_env.digest_pin(recipe, name.replace("-", "_") + "_sha256")


def read_text(path, name, required):
    """One of the caller's two texts, refused here, before the GPU is
    used, if upstream could not take it."""
    try:
        text = Path(path).read_text(encoding="utf-8").strip()
    except UnicodeDecodeError:
        raise ValueError(f"{name} must be UTF-8 text") from None
    if required and not text:
        raise ValueError(f"{name} is empty: say how the song should sound")
    if MARKERS.search(text):
        raise ValueError(f"{name} holds a marker of the language model's own format, such as <|...|>")
    return text


def read_inputs(inputs):
    """Both texts checked together, and nothing returned but whether
    they pass: the generating process reads the files itself."""
    prompt = read_text(Path(inputs) / "prompt.txt", "prompt.txt", True)
    lyrics = read_text(Path(inputs) / "lyrics.txt", "lyrics.txt", False)
    if len(prompt) + len(lyrics) > MAX_TEXT:
        raise ValueError(f"prompt.txt and lyrics.txt together hold more than {MAX_TEXT} characters")


def settings(recipe, folder, models):
    """Everything ace_generate.py is told, and nothing of the texts but
    where their files are."""
    return {
        "models": str(models), "target": str(Path(models) / language_model(recipe)), "lm_backend": backend(recipe),
        "prompt_file": str(folder / "prompt.txt"), "lyrics_file": str(folder / "lyrics.txt"),
        "output": str(folder / "song.flac"), "report": str(folder / "report.json"),
        "sessions": str(folder / "sessions"), "seed": batch.number(recipe, "seed", 0, 2**32 - 1),
        "seconds": batch.number(recipe, "seconds", 5, MAX_SECONDS),
    }


def stage_install(run, _inputs):
    recipe = run.recipe
    py_env.make_venv(recipe)
    py_env.install_torch(recipe)
    py_env.constrain(recipe, PINNED)
    batch.checkout("upstream", URL, batch.commit(recipe, "code"))
    # Editable, so the package runs from the checkout as upstream's own
    # developers run it; `pytorch` is its extra for the DiT and decoder.
    py_env.pip("-e", ".[pytorch]", f"matplotlib=={py_env.pin(recipe, 'matplotlib', py_env.VERSION)}", cwd="upstream")
    if backend(recipe) == "vllm":
        py_env.pip(f"vllm=={py_env.pin(recipe, 'vllm', py_env.VERSION)}")
    names = ("torch", "transformers", "numpy", "scipy", "soundfile", "safetensors", "loguru", "fla", "matplotlib")
    found = py_env.held(recipe, py_env.measure(names), names=("python", "torch", "transformers", "numpy"))
    py_env.importable(found, names)
    found["imports"] = py_env.import_check(IMPORTS, cwd="upstream")
    return {"environment": found}


def models_folder(recipe):
    """The snapshot is laid out as upstream's models directory: lm/, dit/
    and decoder/ side by side."""
    return Path(batch.snapshot_folder(recipe["checkpoint"], recipe["revision"]))


def stage_weights(run, _inputs):
    recipe = run.recipe
    folder = language_model(recipe)
    batch.fetch_snapshot(recipe["checkpoint"], recipe["revision"],
                         patterns=[f"{folder}/*", "dit/*", "decoder/*", "config.json"])
    models = models_folder(recipe)
    held = {
        lm_digest(recipe): models / folder / "model.safetensors",
        "loop_sha256": models / folder / "loop" / "weights.safetensors",
        "lm_tokenizer_sha256": models / folder / "tokenizer.json",
        "dit_sha256": models / "dit" / "weights.safetensors",
        "dit_tokenizer_sha256": models / "dit" / "tokenizer" / "tokenizer.json",
        "decoder_sha256": models / "decoder" / "weights.safetensors",
    }
    facts = {name.removesuffix("_sha256"): py_env.check_digest(recipe, name, path) for name, path in held.items()}
    facts["bytes"] = sum(path.stat().st_size for path in models.rglob("*") if path.is_file())
    return facts


def read_song(path):
    """The song as it was written: samples, rate and how they are stored."""
    import soundfile

    with soundfile.SoundFile(str(path)) as song:
        return song.read(dtype="float64", always_2d=True), song.samplerate, song.format, song.subtype


def stage_generate(run, inputs):
    import song_check

    recipe = run.recipe
    read_inputs(inputs)
    folder = (Path.cwd() / "ace").resolve()
    folder.mkdir(exist_ok=True)
    for name in ("prompt.txt", "lyrics.txt"):
        (folder / name).write_bytes((Path(inputs) / name).read_bytes())
    told = settings(recipe, folder, models_folder(recipe))
    stages.write_json(folder / "settings.json", told)
    driver = Path(__file__).with_name("ace_generate.py")
    facts = anim.run_commands(
        [("generate", [str(py_env.interpreter()), str(driver), str(folder / "settings.json")], told["output"])],
        folder)
    made = json.loads(Path(told["report"]).read_text(encoding="utf-8"))

    # song.flac is upstream's own listening master, byte for byte.
    product = anim.keep(told["output"], run, "song.flac")
    samples, rate, container, subtype = read_song(product)
    measured = song_check.measure(samples, rate)
    held = song_check.checks(measured, told["seconds"])
    drawn = song_check.preview(samples, rate, run.path("preview.png")) if measured.get("level") else None
    anim.report(run, {
        "file": product.name, "bytes": product.stat().st_size, "format": container, "subtype": subtype,
        "audio": measured, "checks": held,
        "request": {"seconds": told["seconds"], "seed": told["seed"],
                    "lm": batch.choice(recipe, "lm", tuple(LM_FOLDERS)), "lm_backend": told["lm_backend"],
                    "instrumental": made["instrumental"]},
        "generation": {name: made[name] for name in ("music_tokens", "gain", "song_s", "language_model", "plan",
                                                     "dit_s", "decoder_s", "windows", "sampler", "steps")},
        "preview": drawn,
        "note": "measurements, not a hearing: nothing here listened to the song. `checks` are held, except "
                "the length, which is only stated; `plan` is what the language model chose for itself",
    })
    try:
        song_check.refuse(held)
    except RuntimeError:
        # validation.json stays to say why; the file is not left to be
        # taken for a song.
        product.unlink()
        raise
    return facts


SCRIPT = anim.Script(
    __file__, __doc__,
    {"gpu": py_env.stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="song.flac", needs=needs, check=check, python=py_env.python_for,
    extra=lambda recipe: {"model": f"{language_model(recipe)} ({backend(recipe)}), dit, decoder"},
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

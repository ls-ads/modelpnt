"""ObsSplat: one video to the same video with more pixels, by upstream's
own command line.

modelpnt starts this on a rented GPU as a batch recipe. Every pin comes
from recipe.ini through the run's job file. Stages:

    gpu       the card and its memory, from nvidia-smi
    install   the pinned Python and torch in the run's own folder (see
              py_env.py), ObsSplat at its pinned commit, and the few
              packages it and this recipe import
    weights   LatrixLabs/obs-splat at its pinned revision: one
              safetensors file, held to its SHA-256
    generate  the input's frames as PNGs, then
              obssplat upscale -i frames -o out --scale 2 --time-scale 1
              --output-format png ..., then the frames it wrote as
              video.mp4, measured against the input (upscale_check.py)
    result    result.json

The video is meant to sit between a recipe that makes a small clip and
one that reads a clip: it takes `video.mp4` and gives `video.mp4`. Whether
the larger clip is still the same clip is measured, not assumed: see
upscale_check.py and validation.json.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import anim
import batch
import py_env

URL = "https://github.com/latrixlabs/obs-splat.git"
HERE = Path(__file__).resolve().parent
WEIGHTS = "obssplat.safetensors"
# What upstream's package asks for (numpy, opencv-python-headless,
# safetensors), what fetches the weights, and what this recipe reads and
# writes video and pictures with. Each at its pin.
PACKAGES = {"numpy": "numpy", "opencv-python-headless": "opencv", "safetensors": "safetensors",
            "huggingface_hub": "huggingface_hub", "imageio": "imageio", "imageio-ffmpeg": "imageio_ffmpeg",
            "pillow": "pillow"}
# Upstream's own choices: `--scale` takes these four, and its model card
# names these four steps in time. The first of each is this recipe's default.
SCALES = ("2", "4", "6", "8")
TIME_SCALES = ("1", "2", "4", "8")
# `--tile auto` picks the largest of upstream's sizes that fits the free
# memory of the card; a size forces it.
TILES = ("auto", "448", "384", "320", "256", "192", "128")
BACKENDS = ("auto", "triton", "pytorch")


def needs(_recipe):
    return ("code", "python", "torch", "torchvision", *PACKAGES.values())


def scale(recipe):
    return int(batch.choice(recipe, "scale", SCALES))


def time_scale(recipe):
    return int(batch.choice(recipe, "time_scale", TIME_SCALES))


def check(recipe):
    scale(recipe)
    time_scale(recipe)
    batch.choice(recipe, "tile", TILES)
    batch.choice(recipe, "backend", BACKENDS)
    py_env.pin(recipe, "torch_index", py_env.URL)
    py_env.digest_pin(recipe, "weights_sha256")


def packages(recipe):
    # A plain value, not a three-part version: OpenCV's has four parts.
    return [f"{package}=={py_env.pin(recipe, name)}" for package, name in PACKAGES.items()]


def upscale_command(recipe, weights, frames, out, fps, report):
    """Upstream's option names, as `obssplat upscale --help` spells them.
    A folder of frames in and a folder of frames out: that path needs no
    ffmpeg or ffprobe on the machine, and nothing is encoded twice.
    Upstream's progress line is left on: it is the only sign in the log
    that a slow run is moving."""
    return [str(py_env.interpreter()), str(HERE / "obs_upscale.py"), "--report", str(report), "upscale",
            "--input", str(frames), "--out", str(out), "--weights", str(weights),
            "--scale", str(scale(recipe)), "--time-scale", str(time_scale(recipe)),
            "--fps", f"{fps:g}", "--output-format", "png",
            "--tile", batch.choice(recipe, "tile", TILES), "--backend", batch.choice(recipe, "backend", BACKENDS),
            "--device", "cuda"]


def beside_entry():
    """Let the environment's Python import the recipe's own files, which
    sit beside this one, from whatever folder a command runs in."""
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(HERE), os.environ.get("PYTHONPATH", "")]))


def stage_install(run, _inputs):
    recipe = run.recipe
    py_env.make_venv(recipe)
    # torch brings its own Triton on Linux, which upstream compiles its
    # GPU kernels with; neither is a dependency of upstream's package.
    py_env.install_torch(recipe, extra=("torchvision",))
    batch.checkout("upstream", URL, batch.commit(recipe, "code"))
    py_env.pip(*packages(recipe))
    # Alone and without dependencies, so it brings nothing unpinned.
    py_env.pip(str(Path("upstream").resolve()), options=["--no-deps"])
    names = ("torch", "torchvision", "triton", "numpy", "cv2", "safetensors", "huggingface_hub", "imageio",
             "imageio_ffmpeg", "PIL", "obssplat")
    found = py_env.held(recipe, py_env.measure(names))
    # Triton may be absent: upstream then runs its plain PyTorch kernels.
    py_env.importable(found, [name for name in names if name != "triton"])
    # Upstream's command line, imported as the generate stage will.
    subprocess.check_call([str(py_env.interpreter()), str(HERE / "obs_upscale.py"), "--check"])
    return {"environment": found}


def stage_weights(run, _inputs):
    recipe = run.recipe
    folder = Path(batch.fetch_snapshot(recipe["checkpoint"], recipe["revision"], patterns=[WEIGHTS]))
    if not (folder / WEIGHTS).is_file():
        raise RuntimeError(f"{recipe['checkpoint']} at the pinned revision did not hold {WEIGHTS}")
    return {WEIGHTS: py_env.check_digest(recipe, "weights_sha256", folder / WEIGHTS)}


def stage_generate(run, inputs):
    import upscale_check

    recipe = run.recipe
    source = (inputs / "video.mp4").resolve()
    weights = batch.snapshot_folder(recipe["checkpoint"], recipe["revision"]) / WEIGHTS
    work = (Path.cwd() / "upscale").resolve()
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    clock = time.perf_counter
    started = clock()
    clip = upscale_check.to_frames(source, work / "in")
    unpacked = clock()
    noted = work / "report.json"
    beside_entry()
    command = upscale_command(recipe, weights, work / "in", work / "out", clip["fps"], noted)
    facts = anim.run_commands([("upscale", command, noted)], work)
    upstream = json.loads(noted.read_text(encoding="utf-8"))
    encoding = clock()
    _, fps = upscale_check.expected(clip["frames"], clip["fps"], time_scale(recipe))
    upscale_check.encode(work / "out", work / "video.mp4", fps)
    product = anim.keep(work / "video.mp4", run, "video.mp4")
    checking = clock()
    report = upscale_check.describe(source, product, scale(recipe), time_scale(recipe), run.path)
    # Upstream's own account of its run: its clock starts after the model
    # is loaded, and its memory figure is torch's count, not the card's.
    report["upstream"] = {name: upstream[name] for name in (
        "input_frames", "output_frames", "output_size", "seconds", "frames_per_second", "peak_gpu_gib")
        if name in upstream}
    report["settings"] = {"tile": batch.choice(recipe, "tile", TILES),
                          "backend": batch.choice(recipe, "backend", BACKENDS), "crf": upscale_check.CRF}
    anim.report(run, report)
    facts["timings"].update(frames_s=round(unpacked - started, 3), encode_s=round(checking - encoding, 3),
                            check_s=round(clock() - checking, 3))
    if "seconds" in upstream:
        facts["timings"]["upstream_s"] = upstream["seconds"]
    # The frames are large and are in the video now.
    shutil.rmtree(work, ignore_errors=True)
    return facts


SCRIPT = anim.Script(
    __file__, __doc__,
    {"gpu": py_env.stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="video.mp4", needs=needs, check=check, python=py_env.python_for,
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

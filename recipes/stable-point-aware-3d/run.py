"""Stable Point Aware 3D: one image to one textured GLB, by upstream's own command.

modelpnt starts this inside a Colab runtime (`colab run --recipe`). Every
pin comes from recipe.ini through the run's job file, and the script
refuses to start while a pin it needs is UNVERIFIED. Stages:

    gpu       the card and its memory, checked against the recipe's minimum
    install   stable-point-aware-3d at its pinned commit, with what it requires
    weights   the person's copy of the gated weights, as the pinned snapshot
    generate  python run.py source.png --output-dir made/ [--low-vram-mode]
    validate, preview, result   as in ../batch_common
"""
from pathlib import Path
import shutil
import sys

import batch

URL = "https://github.com/Stability-AI/stable-point-aware-3d.git"


def check(recipe):
    batch.flag(recipe, "low_vram")


def needs(_recipe):
    return ("code",)


def command(recipe, source, folder):
    words = [sys.executable, "run.py", str(source), "--output-dir", str(folder)]
    return words + (["--low-vram-mode"] if batch.flag(recipe, "low_vram") else [])


def stage_gpu(run, _inputs):
    # Upstream's own figure for low-VRAM mode; the recipe's is the default's.
    return batch.stage_gpu(run, min_vram_gb=7 if batch.flag(run.recipe, "low_vram") else None)


def stage_install(run, _inputs):
    batch.checkout("upstream", URL, batch.commit(run.recipe, "code"))
    return batch.install_upstream("upstream")


def stage_weights(run, inputs):
    recipe = run.recipe
    return {"weights": batch.seed_archive(recipe["checkpoint"], recipe["revision"], inputs / "weights.tar")}


def stage_generate(run, inputs):
    made = Path("made").resolve()
    shutil.rmtree(made, ignore_errors=True)

    def collect():
        shutil.copyfile(batch.only(made, "*.glb"), run.path("candidate.glb"))

    return batch.upstream_command(run, command(run.recipe, (inputs / "source.png").resolve(), made), collect)


SCRIPT = batch.Script(
    __file__, __doc__,
    {"gpu": stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="candidate.glb", needs=needs, check=check, extra=lambda recipe: {"textured": True},
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

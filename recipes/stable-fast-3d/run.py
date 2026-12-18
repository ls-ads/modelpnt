"""Stable Fast 3D: one image to one textured GLB, by upstream's own command.

modelpnt starts this inside a Colab runtime (`colab run --recipe`). Every
pin comes from recipe.ini through the run's job file, and the script
refuses to start while a pin it needs is UNVERIFIED. Stages:

    gpu       the card and its memory, checked against the recipe's minimum
    install   stable-fast-3d at its pinned commit, with what it requires
    weights   the person's copy of the gated weights, as the pinned snapshot
    generate  python run.py source.png --output-dir made/
    validate, preview, result   as in ../batch_common
"""
from pathlib import Path
import shutil
import sys

import batch

URL = "https://github.com/Stability-AI/stable-fast-3d.git"


def needs(_recipe):
    return ("code",)


def command(_recipe, source, folder):
    return [sys.executable, "run.py", str(source), "--output-dir", str(folder)]


def stage_gpu(run, _inputs):
    return batch.stage_gpu(run)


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
    product="candidate.glb", needs=needs, extra=lambda recipe: {"textured": True},
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

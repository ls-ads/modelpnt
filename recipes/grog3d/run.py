"""GROG3D: two views of a scene to a scene mesh, by upstream's own command.

modelpnt starts this inside a Colab runtime (`colab run --recipe`). Every
pin comes from recipe.ini through the run's job file, and the script
refuses to start while a pin it needs is UNVERIFIED. Stages:

    gpu       the card and its memory: upstream documents 48 GB or more
    install   grog3d at its pinned commit, as a package
    weights   the pinned weights, in a cache of the run's own
    generate  grog3d view-0.png view-1.png --out made/ --texture
    result    result.json. What upstream wrote is packed into scene.tar as
              it is: its layout was not read, so nothing is validated.
"""
from pathlib import Path
import shutil
import sys

import batch

URL = "https://github.com/facebookresearch/grog3d.git"
VIEWS = ("view-0.png", "view-1.png")


def needs(_recipe):
    return ("code",)


def check(recipe):
    batch.flag(recipe, "texture")


def command(recipe, views, folder):
    words = ["grog3d", *[str(view) for view in views], "--out", str(folder)]
    return words + (["--texture"] if batch.flag(recipe, "texture") else [])


def stage_gpu(run, _inputs):
    return batch.stage_gpu(run)


def stage_install(run, _inputs):
    batch.checkout("upstream", URL, batch.commit(run.recipe, "code"))
    return batch.install_upstream("upstream", package=True)


def stage_weights(run, _inputs):
    batch.fetch_snapshot(run.recipe["checkpoint"], run.recipe["revision"])
    return {}


def stage_generate(run, inputs):
    made = Path("made").resolve()
    shutil.rmtree(made, ignore_errors=True)
    views = [(inputs / view).resolve() for view in VIEWS]
    return batch.upstream_command(run, command(run.recipe, views, made),
                                  lambda: batch.pack(made, run.path("scene.tar")))


SCRIPT = batch.Script(
    __file__, __doc__,
    {"gpu": stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="scene.tar", needs=needs, mesh=False, check=check,
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

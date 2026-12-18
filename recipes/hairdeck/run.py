"""HairDeck: one character image to hair cards, by upstream's own command.

modelpnt starts this inside a Colab runtime (`colab run --recipe`). Every
pin comes from recipe.ini through the run's job file, and the script
refuses to start while a pin it needs is UNVERIFIED. Stages:

    gpu       the card and its memory, checked against the recipe's minimum
    install   HairDeck at its pinned commit, with what it requires
    weights   the pinned weights, and the person's SAM 3 and DINOv3 copies,
              in a cache of the run's own
    generate  python scripts/image_to_hair.py character.png --out made/ --n 4
    result    result.json. What upstream wrote is packed into hair.tar as
              it is: its layout was not read, so nothing is validated.
"""
from pathlib import Path
import shutil
import sys

import batch

URL = "https://github.com/hyz317/HairDeck.git"
STAGED = ("sam3", "dino")


def needs(_recipe):
    return ("code",) + tuple(name + suffix for name in STAGED for suffix in ("_repo", ""))


def check(recipe):
    batch.number(recipe, "n", 1, 64)


def command(recipe, source, folder):
    return [sys.executable, "scripts/image_to_hair.py", str(source), "--out", str(folder),
            "--n", str(batch.number(recipe, "n", 1, 64))]


def stage_gpu(run, _inputs):
    return batch.stage_gpu(run)


def stage_install(run, _inputs):
    batch.checkout("upstream", URL, batch.commit(run.recipe, "code"))
    return batch.install_upstream("upstream")


def stage_weights(run, inputs):
    recipe = run.recipe
    batch.fetch_snapshot(recipe["checkpoint"], recipe["revision"])
    return {name: batch.seed_archive(batch.pin(recipe, name + "_repo"), batch.commit(recipe, name),
                                     inputs / f"{name}.tar") for name in STAGED}


def stage_generate(run, inputs):
    made = Path("made").resolve()
    shutil.rmtree(made, ignore_errors=True)
    return batch.upstream_command(run, command(run.recipe, (inputs / "character.png").resolve(), made),
                                  lambda: batch.pack(made, run.path("hair.tar")))


SCRIPT = batch.Script(
    __file__, __doc__,
    {"gpu": stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="hair.tar", needs=needs, mesh=False, check=check,
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

"""IDOL: one image to one Gaussian splat (.ply), by upstream's own command.

modelpnt starts this inside a Colab runtime (`colab run --recipe`). Every
pin comes from recipe.ini through the run's job file, and the script
refuses to start while a pin it needs is UNVERIFIED. As shipped that
includes the name of upstream's output option. Stages:

    gpu       the card and its memory, checked against the recipe's minimum
    install   idol-sdk at its pinned commit, as a package
    weights   the pinned weights, and the person's DINOv3 and FLUX.2-dev
              copies, in a cache of the run's own
    generate  python -m idol.sample --image source.jpg --mode real --OUTPUT splat.ply
    result    result.json. A splat is not a mesh: nothing is validated.
"""
import sys

import batch

URL = "https://github.com/speridlabs/idol-sdk.git"
STAGED = ("dino", "flux")


def needs(_recipe):
    return ("code", "output_option") + tuple(name + suffix for name in STAGED for suffix in ("_repo", ""))


def mode(recipe):
    value = recipe["params"].get("mode", "real")
    if not batch.PLAIN.fullmatch(value):
        raise ValueError("recipe param `mode` is a plain word")
    return value


def command(recipe, source, target):
    return [sys.executable, "-m", "idol.sample", "--image", str(source), "--mode", mode(recipe),
            "--" + batch.pin(recipe, "output_option"), str(target)]


def stage_gpu(run, _inputs):
    return batch.stage_gpu(run)


def stage_install(run, _inputs):
    batch.checkout("upstream", URL, batch.commit(run.recipe, "code"))
    return batch.install_upstream("upstream", package=True)


def stage_weights(run, inputs):
    recipe = run.recipe
    batch.fetch_snapshot(recipe["checkpoint"], recipe["revision"])
    return {name: batch.seed_archive(batch.pin(recipe, name + "_repo"), batch.commit(recipe, name),
                                     inputs / f"{name}.tar") for name in STAGED}


def stage_generate(run, inputs):
    words = command(run.recipe, (inputs / "source.jpg").resolve(), run.path("splat.ply").resolve())
    return batch.upstream_command(run, words, lambda: None)


SCRIPT = batch.Script(
    __file__, __doc__,
    {"gpu": stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="splat.ply", needs=needs, mesh=False, check=mode,
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

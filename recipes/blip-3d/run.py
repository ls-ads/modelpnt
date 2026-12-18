"""BLIP-3D: one image to one PBR-textured GLB, by upstream's own command.

modelpnt starts this inside a Colab runtime (`colab run --recipe`). Every
pin comes from recipe.ini through the run's job file, and the script
refuses to start while a pin it needs is UNVERIFIED. As shipped that
includes the names of upstream's own command-line options, which the model
card leaves out. Stages:

    gpu       the card and its memory, checked against the recipe's minimum
    install   BLIP-3D at its pinned commit, with what it requires
    weights   the pinned weights and the person's DINOv3 copy, in a cache
    generate  python tools/infer.py --IMAGE source.png --OUTPUT candidate.glb
    validate, preview, result   as in ../batch_common
"""
import sys

import batch

URL = "https://github.com/SalesforceAIResearch/BLIP-3D.git"


def needs(_recipe):
    return ("code", "dino_repo", "dino", "image_option", "output_option")


def command(recipe, source, target):
    return [sys.executable, "tools/infer.py", "--" + batch.pin(recipe, "image_option"), str(source),
            "--" + batch.pin(recipe, "output_option"), str(target)]


def stage_gpu(run, _inputs):
    return batch.stage_gpu(run)


def stage_install(run, _inputs):
    batch.checkout("upstream", URL, batch.commit(run.recipe, "code"))
    return batch.install_upstream("upstream")


def stage_weights(run, inputs):
    recipe = run.recipe
    batch.fetch_snapshot(recipe["checkpoint"], recipe["revision"])
    return {"dino": batch.seed_archive(batch.pin(recipe, "dino_repo"), batch.commit(recipe, "dino"),
                                       inputs / "dino.tar")}


def stage_generate(run, inputs):
    words = command(run.recipe, (inputs / "source.png").resolve(), run.path("candidate.glb").resolve())
    return batch.upstream_command(run, words, lambda: None)


SCRIPT = batch.Script(
    __file__, __doc__,
    {"gpu": stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="candidate.glb", needs=needs, extra=lambda recipe: {"textured": True},
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

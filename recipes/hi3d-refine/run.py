"""Hi3D 1.0: an image and a coarse mesh to one refined, untextured GLB, by
upstream's own command.

modelpnt starts this inside a Colab runtime (`colab run --recipe`). Every
pin comes from recipe.ini through the run's job file, and the script
refuses to start while a pin it needs is UNVERIFIED. Stages:

    gpu       memory against the recipe's minimum, and compute capability 8.0
    install   Hi3Dv1.0 at its pinned commit, flash-attn and spconv
    weights   the pinned weights, in a cache of the run's own
    generate  python demo/refine_mesh.py --image source.png
              --coarse-mesh coarse.glb --output refined.glb --resolution N
    validate, preview, result   as in ../batch_common
"""
import sys

import batch
import stages

URL = "https://github.com/hi3d-official/Hi3Dv1.0.git"
MIN_CAPABILITY = (8, 0)


def needs(_recipe):
    return ("code", "flash_attn", "spconv")


def check(recipe):
    batch.number(recipe, "resolution", 64, 4096)


def command(recipe, image, coarse, target):
    return [sys.executable, "demo/refine_mesh.py", "--image", str(image), "--coarse-mesh", str(coarse),
            "--output", str(target), "--resolution", str(batch.number(recipe, "resolution", 64, 4096))]


def stage_gpu(run, _inputs):
    return batch.stage_gpu(run, min_capability=MIN_CAPABILITY)


def stage_install(run, _inputs):
    recipe = run.recipe
    batch.checkout("upstream", URL, batch.commit(recipe, "code"))
    report = batch.install_upstream("upstream")
    batch.pip(f"flash-attn=={batch.pin(recipe, 'flash_attn')}", options=["--no-build-isolation"])
    batch.pip(batch.pin(recipe, "spconv"))
    return report


def stage_weights(run, _inputs):
    batch.fetch_snapshot(run.recipe["checkpoint"], run.recipe["revision"])
    return {}


def stage_generate(run, inputs):
    coarse = (inputs / "coarse.glb").resolve()
    # A truncated upload is found here, not after the model has loaded.
    if not stages.glb_header(coarse):
        raise ValueError("coarse.glb is not a complete GLB file")
    words = command(run.recipe, (inputs / "source.png").resolve(), coarse, run.path("refined.glb").resolve())
    return batch.upstream_command(run, words, lambda: None)


SCRIPT = batch.Script(
    __file__, __doc__,
    {"gpu": stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="refined.glb", needs=needs, check=check, extra=lambda recipe: {"textured": False},
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

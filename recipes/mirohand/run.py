"""MiroHand: one video to MANO hand meshes (NPZ), by upstream's own command.

modelpnt starts this inside a Colab runtime (`colab run --recipe`). Every
pin comes from recipe.ini through the run's job file, and the script
refuses to start while a pin it needs is UNVERIFIED. As shipped that
includes `mano`: the separately licensed MANO files are not in the weights,
and where upstream looks for them was not read. Stages:

    gpu       the card and its memory, checked against the recipe's minimum
    install   mirohand at its pinned commit, with what it requires
    weights   the pinned weights, in a cache of the run's own
    generate  python infer_video.py --video input.mp4 --output hands.npz
    result    result.json. Hand parameters are not a GLB: nothing is validated.
"""
import sys

import batch

URL = "https://github.com/miro-dynamics/mirohand.git"


def needs(_recipe):
    return ("code", "mano")


def command(_recipe, video, target):
    return [sys.executable, "infer_video.py", "--video", str(video), "--output", str(target)]


def stage_gpu(run, _inputs):
    return batch.stage_gpu(run)


def stage_install(run, _inputs):
    batch.checkout("upstream", URL, batch.commit(run.recipe, "code"))
    return batch.install_upstream("upstream")


def stage_weights(run, _inputs):
    batch.fetch_snapshot(run.recipe["checkpoint"], run.recipe["revision"])
    return {}


def stage_generate(run, inputs):
    words = command(run.recipe, (inputs / "input.mp4").resolve(), run.path("hands.npz").resolve())
    return batch.upstream_command(run, words, lambda: None)


SCRIPT = batch.Script(
    __file__, __doc__,
    {"gpu": stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="hands.npz", needs=needs, mesh=False,
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

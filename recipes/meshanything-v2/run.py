"""MeshAnything V2: one dense mesh to one artist-style mesh of at most
1600 faces, by upstream's own command.

modelpnt starts this inside a Colab runtime (`colab run --recipe`). Every
pin comes from recipe.ini through the run's job file, and the script
refuses to start while a pin it needs is UNVERIFIED. Stages:

    gpu       the card and its memory, checked against the recipe's minimum
    install   Python 3.10, torch 2.1.1 and the flash-attn wheel in the run's
              own folder (see pinned_env.py), then MeshAnythingV2 at its
              pinned commit and its requirements
    weights   the staged weights and their two config files, checked against
              their pins and placed in an offline cache of the run's own
    generate  python main.py --input_path mesh.obj --out_dir OUT
              --input_type mesh [--mc --mc_level L] [--sampling] --seed N
    validate, preview, result   as in ../batch_common, with the face limit

Everything after install runs on the environment's Python, not on the
Colab image's.
"""
import sys

import batch
import retopo

URL = "https://github.com/buaacyw/MeshAnythingV2.git"
# Upstream: trained on meshes of fewer than 1600 faces. Measured: a live run
# returned 1687, so the figure is reported with the result, not enforced.
MAX_FACES = 1600
# What main.py asks the hub for, by the name it uses: the weights'
# repository in lower case, which is how the cache folder must be spelt.
LAYOUT = {
    "weights/config.json": ("Yiwen-ntu/meshanythingv2", "config.json"),
    "weights/model.safetensors": ("Yiwen-ntu/meshanythingv2", "model.safetensors"),
    "opt/config.json": ("facebook/opt-350m", "config.json"),
}


def needs(_recipe):
    return retopo.needs(flash_attn=True)


def check(recipe):
    retopo.check(recipe, flash_attn=True)
    batch.flag(recipe, "marching_cubes")
    batch.flag(recipe, "sampling")
    batch.number(recipe, "mc_level", 7, 8)
    batch.number(recipe, "seed", 0, 2**31 - 1)


def command(recipe, source, folder):
    # The generate stage is already on the environment's interpreter.
    words = [sys.executable, "main.py", "--input_path", str(source), "--out_dir", str(folder), "--input_type", "mesh"]
    if batch.flag(recipe, "marching_cubes"):
        # Upstream documents 7 (a 128 grid) and 8 (256).
        words += ["--mc", "--mc_level", str(batch.number(recipe, "mc_level", 7, 8))]
    words += ["--sampling"] if batch.flag(recipe, "sampling") else []
    return words + ["--seed", str(batch.number(recipe, "seed", 0, 2**31 - 1))]


def stage_gpu(run, _inputs):
    return batch.stage_gpu(run)


def stage_install(run, _inputs):
    return retopo.install(run.recipe, URL, flash_attn=True, modules=("transformers", "trimesh", "numpy"))


def stage_weights(run, inputs):
    return retopo.seed(run.recipe, inputs, LAYOUT)


def stage_generate(run, inputs):
    # main.py writes OUT/<day_time>/mesh_gen.obj.
    return retopo.generate(run, inputs, lambda source, folder: command(run.recipe, source, folder),
                           "*_gen.obj", MAX_FACES, hard=False)


SCRIPT = retopo.Script(
    __file__, __doc__,
    {"gpu": stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    needs=needs, check=check, limit=MAX_FACES, hard=False,
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

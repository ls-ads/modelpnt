"""Hunyuan3D 2.1 shape: one image to one untextured GLB, under a licence
whose restrictions the owner has accepted.

modelpnt starts this on a rented GPU as a batch recipe. Every pin comes
from recipe.ini through the run's job file. The script refuses to start
until the recipe's `eligible_territory` says `confirmed`: the licence
does not cover the European Union, the United Kingdom or South Korea, and
nothing here can check where the person or the runtime is. Stages:

    gpu       the card and its memory, from nvidia-smi
    install   Python 3.10 and torch 2.5.1 in the run's own folder (see
              py_env.py), Hunyuan3D-2.1 at its pinned commit, and what
              its shape package imports at upstream's pins
    weights   hunyuan3d-dit-v2-1/config.yaml and model.fp16.ckpt
    generate  upstream's Hunyuan3DDiTFlowMatchingPipeline from those files
    validate, preview, result   as in ../batch_common

The restriction travels in result.json and in the mesh's metadata, not
in file names. The texture model (hunyuan3d-paintpbr-v2-1) is not run.
"""
import sys

import batch
import hunyuan_shape
import py_env

MODEL = hunyuan_shape.Model(url="https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git", root="hy3dshape",
                            module="hy3dshape.pipelines", weights="model.fp16.ckpt")
# The 2.1 denoiser's mixture-of-experts layers import timm.
MORE = ("timm",)
EXCLUDED = "the EU, the UK and South Korea, where the licence grants nothing"


def needs(_recipe):
    return hunyuan_shape.needs(MORE)


def check(recipe):
    hunyuan_shape.check(recipe, EXCLUDED)


def stage_install(run, _inputs):
    return hunyuan_shape.install(run.recipe, MODEL, MORE)


def stage_weights(run, _inputs):
    return hunyuan_shape.weights(run.recipe, MODEL)


def stage_generate(run, inputs):
    return hunyuan_shape.generate(run, inputs, MODEL)


SCRIPT = batch.Script(
    __file__, __doc__,
    {"gpu": py_env.stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="candidate.glb", needs=needs, check=check, python=py_env.python_for,
    extra=lambda _recipe: {"textured": False},
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

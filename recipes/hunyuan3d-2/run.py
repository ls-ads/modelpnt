"""Hunyuan3D 2.0 shape: one image to one untextured GLB, under a licence
whose restrictions the owner has accepted.

modelpnt starts this on a rented GPU as a batch recipe. Every pin comes
from recipe.ini through the run's job file. The script refuses to start
until the recipe's `eligible_territory` says `confirmed`: the licence
does not cover the European Union, the United Kingdom or South Korea, and
nothing here can check where the person or the runtime is. Stages:

    gpu       the card and its memory, from nvidia-smi
    install   Python 3.10 and torch 2.5.1 in the run's own folder (see
              py_env.py), Hunyuan3D-2 at its pinned commit, and what its
              shape package (hy3dgen.shapegen) imports
    weights   hunyuan3d-dit-v2-0/config.yaml and model.fp16.safetensors
    generate  upstream's Hunyuan3DDiTFlowMatchingPipeline from those files
    validate, preview, result   as in ../batch_common

The texture model (hunyuan3d-paint-v2-0) is not run: it needs two native
extensions built against the environment, which nobody has tried.
"""
import sys

import batch
import hunyuan_shape
import py_env

MODEL = hunyuan_shape.Model(url="https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git", root=".",
                            module="hy3dgen.shapegen", weights="model.fp16.safetensors")
EXCLUDED = "the EU, the UK and South Korea, where the licence grants nothing"


def needs(_recipe):
    return hunyuan_shape.needs()


def check(recipe):
    hunyuan_shape.check(recipe, EXCLUDED)


def stage_install(run, _inputs):
    return hunyuan_shape.install(run.recipe, MODEL)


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

"""Pixal3D: one image to one PBR-textured GLB, by upstream's own command.

modelpnt starts this inside a Colab runtime (`colab run --recipe`). Every
pin comes from recipe.ini through the run's job file. The script refuses to
start while a pin it needs is UNVERIFIED, or until `eligible_territory`
says `confirmed`. Stages:

    gpu       the card and its memory, checked against the recipe's minimum
    install   the TRELLIS.2 environment in the run's own folder (see
              trellis_env.py), then Pixal3D at its pinned commit and natten
    weights   the pinned weights and the person's DINOv3 copy, in a cache
    generate  python inference.py --image source.png --output candidate.glb
    validate, preview, result   as in ../batch_common

Everything after install runs on the environment's Python, not on the
Colab image's.
"""
import sys

import batch
import stages
import trellis_env

ALPHA = "alpha-only"
URL = "https://github.com/TencentARC/Pixal3D.git"
ALWAYS = ("code", "trellis_code", "dino_repo", "dino", "natten") + trellis_env.PLAIN_PINS
DINO_FILES = ("dino/config.json", "dino/preprocessor_config.json", "dino/model.safetensors")


def background(recipe):
    """`alpha-only`, or the Hugging Face repository of a background model."""
    value = recipe["params"].get("background", ALPHA)
    if value != ALPHA and not batch.REPOSITORY.fullmatch(value):
        raise ValueError("recipe param `background` is alpha-only or a Hugging Face repository")
    return value


def needs(recipe):
    return ALWAYS + (() if background(recipe) == ALPHA else ("background_revision",))


def check(recipe):
    batch.check_territory(recipe, "the European Union, from where the model card disallows download")
    batch.flag(recipe, "low_vram")
    trellis_env.check_pins(recipe)


def check_dino(recipe, inputs):
    """The staged DINOv3 files are the pinned snapshot's, byte for byte:
    the pins are the recipe's [fetch] lines, the ones modelpnt staged by."""
    stages.check_fetched(recipe, inputs, needed=DINO_FILES)


def command(recipe, source, target):
    # The generate stage is already on the environment's interpreter.
    words = [sys.executable, "inference.py", "--image", str(source), "--output", str(target)]
    return words + (["--low_vram"] if batch.flag(recipe, "low_vram") else [])


def stage_gpu(run, _inputs):
    return batch.stage_gpu(run)


def stage_install(run, _inputs):
    recipe = run.recipe
    # o-voxel comes from TRELLIS.2's own tree, as in trellis2-512.
    facts = trellis_env.install(recipe, code="trellis_code")
    batch.checkout("upstream", URL, batch.commit(recipe, "code"))
    trellis_env.pip(f"natten=={batch.pin(recipe, 'natten')}", options=["--no-binary", "natten"])
    return facts


def stage_weights(run, inputs):
    recipe = run.recipe
    dino = inputs / "dino"
    check_dino(recipe, inputs)
    names = [name.split("/", 1)[1] for name in DINO_FILES]
    batch.seed_files(batch.pin(recipe, "dino_repo"), batch.commit(recipe, "dino"), {n: dino / n for n in names})
    batch.fetch_snapshot(recipe["checkpoint"], recipe["revision"])
    choice = background(recipe)
    if choice != ALPHA:
        batch.fetch_snapshot(choice, batch.commit(recipe, "background_revision"))
    return {"background": choice}


def stage_generate(run, inputs):
    recipe = run.recipe
    trellis_env.activate()
    source = (inputs / "source.png").resolve()
    batch.check_cutout(source, background(recipe) == ALPHA)
    target = run.path("candidate.glb").resolve()
    return batch.upstream_command(run, command(recipe, source, target), lambda: None)


SCRIPT = batch.Script(
    __file__, __doc__,
    {"gpu": stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="candidate.glb", needs=needs, check=check, extra=lambda recipe: {"textured": True},
    python=trellis_env.python_for,
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

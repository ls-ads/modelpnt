"""Pixal3D: one image to one PBR-textured GLB, by upstream's own command.

modelpnt starts this inside a Colab runtime (`colab run --recipe`). Every
pin comes from recipe.ini through the run's job file. The script refuses to
start while a pin it needs is UNVERIFIED, or until `eligible_territory`
says `confirmed`. Stages:

    gpu       the card and its memory, checked against the recipe's minimum
    install   Pixal3D at its pinned commit in the TRELLIS.2 environment
    weights   the pinned weights and the person's DINOv3 copy, in a cache
    generate  python inference.py --image source.png --output candidate.glb
    validate, preview, result   as in ../batch_common
"""
import os
from pathlib import Path
import sys

import batch
import stages

ALPHA = "alpha-only"
URL = "https://github.com/TencentARC/Pixal3D.git"
TRELLIS = "https://github.com/microsoft/TRELLIS.2.git"
ALWAYS = ("code", "trellis_code", "dino_repo", "dino", "dino_sha256", "dino_config_blob", "dino_preprocessor_blob",
          "utils3d", "nvdiffrast", "nvdiffrec", "cumesh", "flexgemm", "flash_attn", "transformers", "natten")
DINO_BLOBS = {"config.json": "dino_config_blob", "preprocessor_config.json": "dino_preprocessor_blob"}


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


def check_dino(recipe, folder):
    """The staged DINOv3 files are the pinned snapshot's, byte for byte."""
    for name, key in DINO_BLOBS.items():
        if batch.git_blob(folder / name) != batch.pin(recipe, key):
            raise ValueError(f"wrong DINOv3 Git blob for {name}")
    if stages.sha256(folder / "model.safetensors") != batch.pin(recipe, "dino_sha256"):
        raise ValueError("wrong DINOv3 weights")


def command(recipe, source, target):
    words = [sys.executable, "inference.py", "--image", str(source), "--output", str(target)]
    return words + (["--low_vram"] if batch.flag(recipe, "low_vram") else [])


def stage_gpu(run, _inputs):
    return batch.stage_gpu(run)


def stage_install(run, _inputs):
    recipe = run.recipe
    os.environ["MAX_JOBS"] = "2"
    # The native extensions find the toolkit through CUDA_HOME.
    if "CUDA_HOME" not in os.environ and Path("/usr/local/cuda").is_dir():
        os.environ["CUDA_HOME"] = "/usr/local/cuda"
    batch.checkout("upstream", URL, batch.commit(recipe, "code"))
    # o-voxel comes from TRELLIS.2's own tree, as in trellis2-512.
    batch.checkout("trellis", TRELLIS, batch.commit(recipe, "trellis_code"))
    batch.pip(
        "imageio", "imageio-ffmpeg", "tqdm", "easydict", "opencv-python-headless", "ninja", "trimesh",
        f"transformers=={batch.pin(recipe, 'transformers')}", "tensorboard", "pandas", "lpips", "zstandard",
        "kornia", "timm",
        f"git+https://github.com/EasternJournalist/utils3d.git@{batch.pin(recipe, 'utils3d')}",
    )
    for package in (
        f"flash-attn=={batch.pin(recipe, 'flash_attn')}",
        f"git+https://github.com/NVlabs/nvdiffrast.git@{batch.pin(recipe, 'nvdiffrast')}",
        f"git+https://github.com/JeffreyXiang/nvdiffrec.git@{batch.pin(recipe, 'nvdiffrec')}",
        f"git+https://github.com/JeffreyXiang/CuMesh.git@{batch.pin(recipe, 'cumesh')}",
        f"git+https://github.com/JeffreyXiang/FlexGEMM.git@{batch.pin(recipe, 'flexgemm')}",
        "./trellis/o-voxel",
    ):
        batch.pip(package, options=["--no-build-isolation"])
    batch.pip(f"natten=={batch.pin(recipe, 'natten')}", options=["--no-binary", "natten"])
    return {}


def stage_weights(run, inputs):
    recipe = run.recipe
    dino = inputs / "dino"
    check_dino(recipe, dino)
    names = [*DINO_BLOBS, "model.safetensors"]
    batch.seed_files(batch.pin(recipe, "dino_repo"), batch.commit(recipe, "dino"), {n: dino / n for n in names})
    batch.fetch_snapshot(recipe["checkpoint"], recipe["revision"])
    choice = background(recipe)
    if choice != ALPHA:
        batch.fetch_snapshot(choice, batch.commit(recipe, "background_revision"))
    return {"background": choice}


def stage_generate(run, inputs):
    recipe = run.recipe
    source = (inputs / "source.png").resolve()
    batch.check_cutout(source, background(recipe) == ALPHA)
    target = run.path("candidate.glb").resolve()
    return batch.upstream_command(run, command(recipe, source, target), lambda: None)


SCRIPT = batch.Script(
    __file__, __doc__,
    {"gpu": stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="candidate.glb", needs=needs, check=check, extra=lambda recipe: {"textured": True},
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

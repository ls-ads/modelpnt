"""Hunyuan3D 2.0: one image to one GLB, shape alone or shape and texture,
under a licence whose restrictions the owner has accepted.

modelpnt starts this inside a Colab runtime (`colab run --recipe`). Every
pin comes from recipe.ini through the run's job file. The script refuses to
start until the recipe's `eligible_territory` says `confirmed` (the licence
does not cover the European Union, the United Kingdom or South Korea, and
nothing here can check where the person or the runtime is), and while a pin
it needs is UNVERIFIED.

Stages: gpu, install, weights, generate, validate, preview, result.
"""
from pathlib import Path
import subprocess
import sys

import batch

URL = "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git"
TEXTURE_VRAM_GB = 16
TEXTURE_BUILDS = ("hy3dgen/texgen/custom_rasterizer", "hy3dgen/texgen/differentiable_renderer")


def check(recipe):
    batch.check_territory(recipe, "the EU, the UK and South Korea, where the licence grants nothing")
    batch.flag(recipe, "texture")


def needs(recipe):
    return ("code", "shape_subfolder", "api") + (("texture_build",) if batch.flag(recipe, "texture") else ())


def patterns(recipe):
    """What to fetch: the shape folder alone, or with texture everything,
    because the texture model's folders are not something the recipe knows."""
    return None if batch.flag(recipe, "texture") else [batch.pin(recipe, "shape_subfolder") + "/*"]


def stage_gpu(run, _inputs):
    return batch.stage_gpu(run, min_vram_gb=TEXTURE_VRAM_GB if batch.flag(run.recipe, "texture") else None)


def stage_install(run, _inputs):
    recipe = run.recipe
    batch.checkout("upstream", URL, batch.commit(recipe, "code"))
    report = batch.install_upstream("upstream")
    if batch.flag(recipe, "texture"):
        batch.pin(recipe, "texture_build")
        for folder in TEXTURE_BUILDS:
            subprocess.check_call([sys.executable, "setup.py", "install"], cwd=str(Path("upstream") / folder))
    return report


def stage_weights(run, _inputs):
    recipe = run.recipe
    batch.fetch_snapshot(recipe["checkpoint"], recipe["revision"], patterns=patterns(recipe))
    return {"patterns": patterns(recipe) or ["everything"]}


def stage_generate(run, inputs):
    import time
    import torch
    from PIL import Image

    recipe = run.recipe
    batch.pin(recipe, "api")
    sys.path.insert(0, str(Path("upstream").resolve()))
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    with Image.open(inputs / "source.png") as opened:
        image = opened.convert("RGBA")
    torch.cuda.reset_peak_memory_stats()
    clock = time.perf_counter
    times, mark = {}, clock()
    # The hub is offline here: the name resolves to the pinned snapshot.
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        recipe["checkpoint"], subfolder=batch.pin(recipe, "shape_subfolder"))
    times["load_s"], mark = round(clock() - mark, 3), clock()
    mesh = pipeline(
        image=image, num_inference_steps=batch.number(recipe, "steps", 1, 200),
        octree_resolution=batch.number(recipe, "octree_resolution", 64, 1024),
        generator=torch.Generator(device="cuda").manual_seed(batch.number(recipe, "seed", 0, 2**31 - 1)),
    )[0]
    times["sample_s"], mark = round(clock() - mark, 3), clock()
    if batch.flag(recipe, "texture"):
        from hy3dgen.texgen import Hunyuan3DPaintPipeline

        mesh = Hunyuan3DPaintPipeline.from_pretrained(recipe["checkpoint"])(mesh, image=image)
        times["texture_s"], mark = round(clock() - mark, 3), clock()
    mesh.export(str(run.path("candidate.glb")))
    times["export_s"] = round(clock() - mark, 3)
    return {"peak_vram_bytes": int(torch.cuda.max_memory_allocated()), "timings": times,
            "gpu": torch.cuda.get_device_name(0)}


SCRIPT = batch.Script(
    __file__, __doc__,
    {"gpu": stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="candidate.glb", needs=needs, check=check,
    extra=lambda recipe: {"textured": batch.flag(recipe, "texture")},
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

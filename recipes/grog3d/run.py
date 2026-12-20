"""GROG3D: unposed views of one scene to a scene mesh, by upstream's own command.

modelpnt starts this on a RunPod Pod (`batch run --recipe`), or in a Colab
runtime, where no accelerator has the 48 GB upstream asks for and the gpu
stage refuses. Every pin comes from recipe.ini through the run's job
file, and the script refuses to start while a pin it needs is
UNVERIFIED. Stages:

    gpu       the card, from nvidia-smi: 48 GB or more, and of the one
              generation the native code is compiled for (8.x)
    install   upstream's environment in the run's own folder, as its
              environment.yml and install.sh make it: see grog3d_env.py
    weights   facebook/grog3d at the pinned revision, every large file
              held to the SHA-256 Hugging Face lists for it
    generate  grog3d view-0.png view-1.png ... --out made/ --weights DIR
              --seed S [--texture --bake-kernels K], then the files
              upstream's docs say it writes, packed into scene.tar
    result    result.json

The views are the recipe's inputs named view-0.png, view-1.png and on, in
that order. Upstream takes one or more unposed images of the same size;
the first is the reference view, whose camera is the output frame. Two is
this recipe's form; listing view-2.png and on under `inputs` and `takes`
in recipe.ini makes a run of more.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import shutil
import sys
import tarfile

import batch
import grog3d_env
import pinned_env
import stages

VIEW = re.compile(r"view-(\d+)\.png")
# The large files of facebook/grog3d at WEIGHTS_REVISION, with the SHA-256
# Hugging Face lists for each (read 2026-12-19). A run of another revision
# refuses: these would not be its digests.
WEIGHTS_REVISION = "cd266d849fcde16b141d33b156cf7b60841634c9"
WEIGHTS = {
    "ss_flow.pt": "1fde39f42efa15d8fb2b54d4def238f757f06a8d0bd90e65860a4fc2154d06d9",
    "geo_flow.pt": "01be6ac2a32625fbd7603b9db81b37d79898216de8a8752849d1769b5131704c",
    "tex_flow.pt": "38e86c3cf67a05404da5dc6f54a02b47045ad6f2d3546767e608ddcd0b8a8281",
    "vggt_omega_1b_512.pt": "c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934",
    "ss_dec_conv3d_16l8_fp16.safetensors": "1c76d4a40519aa2d711cc263a8404105231ac26db31d946bed48b84fee79009a",
    "shape_dec_next_dc_f16c32_fp16.safetensors": "e3b718d3e43e4f8780e9a24ac6fff231811a67e3b058e336e10fe654c911d581",
    "shape_enc_next_dc_f16c32_fp16.safetensors": "f37c5ff5b983b68e9946060000f09bc131f3e84318a2c8b7430a81e4b4636c41",
    "tex_dec_next_dc_f16c32_fp16.safetensors": "97ea69addea2ecd9312910f5f548234665eef51c088386180b7cd5b258645e3c",
    "dinov3-vitl16-pretrain-lvd1689m/model.safetensors":
        "dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179",
}
# What upstream's weights.download() asks for (grog3d/config.py WEIGHTS),
# with the licences beside them; not the repository's teaser videos.
PATTERNS = ["config.json", "LICENSE", "licenses/*", "*.pt", "*_fp16.json", "*_fp16.safetensors",
            "dinov3-vitl16-pretrain-lvd1689m/*"]
BAKE_KERNELS = ("trellis2-cuda", "cumesh")
# What upstream's run.py writes for the single cube (docs/USAGE.md,
# grog3d/inference/run.py at the pinned commit). The bake's intermediate
# pieces (single_texture/) are left out.
WRITES = ("run.json", "single.ply", "single_repaired.ply")
TEXTURED = "single_textured.glb"
ENVIRONMENT_PINS = ("python", "torch", "torchvision", "cuda", "setuptools", "wheel", "xformers", "transformers",
                    "flash_attn")


def needs(_recipe):
    return ("code", *ENVIRONMENT_PINS)


def views(recipe):
    """The view inputs in order: view-0.png, view-1.png and on, at least
    two, none missing between them."""
    found = sorted((int(m.group(1)), name) for name in recipe["inputs"] if (m := VIEW.fullmatch(name)))
    if len(found) < 2 or [index for index, _ in found] != list(range(len(found))):
        raise ValueError("recipe inputs name view-0.png, view-1.png and on: at least two, in order")
    return [name for _, name in found]


def check(recipe):
    views(recipe)
    batch.flag(recipe, "texture")
    batch.choice(recipe, "bake_kernels", BAKE_KERNELS)
    batch.number(recipe, "seed", 0, 2**31 - 1)
    if recipe["checkpoint"] != "facebook/grog3d":
        raise ValueError("expected the public facebook/grog3d snapshot")
    if recipe["revision"] != WEIGHTS_REVISION:
        raise ValueError(f"the weight digests in run.py were read at {WEIGHTS_REVISION}, not {recipe['revision']}")
    grog3d_env.check_pins(recipe)


def command(recipe, paths, folder, weights, program="grog3d"):
    words = [str(program), *[str(path) for path in paths], "--out", str(folder), "--weights", str(weights),
             "--seed", str(batch.number(recipe, "seed", 0, 2**31 - 1))]
    if batch.flag(recipe, "texture"):
        words += ["--texture", "--bake-kernels", batch.choice(recipe, "bake_kernels", BAKE_KERNELS)]
    return words


def expected(recipe):
    return WRITES + ((TEXTURED,) if batch.flag(recipe, "texture") else ())


def pack(folder, names, target):
    """The files upstream wrote, by name, as one tar. A missing one means
    the command did not do what its docs say, and nothing is guessed."""
    folder = Path(folder)
    missing = [name for name in names if not (folder / name).is_file() or not (folder / name).stat().st_size]
    if missing:
        raise RuntimeError(f"upstream did not write {', '.join(missing)} under {folder.name}")
    with tarfile.open(target, "w") as archive:
        for name in names:
            archive.add(folder / name, arcname=name, recursive=False)
    return {"packed": {name: (folder / name).stat().st_size for name in names}}


def same_size(paths):
    """Upstream needs every view the same size; say so before loading."""
    from PIL import Image

    sizes = set()
    for path in paths:
        with Image.open(path) as image:
            sizes.add(image.size)
    if len(sizes) != 1:
        raise ValueError(f"the views must all be the same size; these are {sorted(sizes)}")
    return list(sizes.pop())


def check_weights(folder, digests=None):
    """Every large file is the one Hugging Face lists, byte for byte."""
    digests = digests or WEIGHTS
    folder = Path(folder)
    with ThreadPoolExecutor(max_workers=4) as pool:
        found = dict(zip(digests, pool.map(lambda name: stages.sha256(folder / name), digests)))
    wrong = sorted(name for name, digest in digests.items() if found[name] != digest)
    if wrong:
        raise ValueError(f"wrong SHA-256 for {', '.join(wrong)}")
    return len(found)


def stage_gpu(run, _inputs):
    report = grog3d_env.gpu(run.recipe["min_vram_gb"])
    report["image"] = stages.environment_report()
    return report


def stage_install(run, _inputs):
    return grog3d_env.install(run.recipe)


def stage_weights(run, _inputs):
    recipe = run.recipe
    path = batch.fetch_snapshot(recipe["checkpoint"], recipe["revision"], PATTERNS)
    return {"weights": path, "checked": check_weights(path)}


def stage_generate(run, inputs):
    grog3d_env.activate()
    recipe = run.recipe
    made = Path("made").resolve()
    shutil.rmtree(made, ignore_errors=True)
    paths = [(inputs / name).resolve() for name in views(recipe)]
    size = same_size(paths)
    weights = batch.snapshot_folder(recipe["checkpoint"], recipe["revision"])
    words = command(recipe, paths, made, weights, grog3d_env.command_path())
    facts = batch.upstream_command(run, words, lambda: pack(made, expected(recipe), run.path("scene.tar")))
    facts.update(views=len(paths), view_size=size)
    return facts


SCRIPT = batch.Script(
    __file__, __doc__,
    {"gpu": stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="scene.tar", needs=needs, mesh=False, check=check, python=pinned_env.python_for,
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

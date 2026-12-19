"""What the Hunyuan3D 2.0 and 2.1 shape recipes do the same way: build the
recipe's own Python (see py_env.py), install what upstream's shape
package imports at the recipe's pins, fetch the shape model's two files,
and run upstream's pipeline from those files.

The two differ only in where the package sits in the checkout, its name,
and which checkpoint file is loaded: each run.py passes a `Model` saying
so. Upstream's requirements.txt is not installed: it carries the demo,
texture and training stacks (gradio, bpy, deepspeed, cupy) that shape
generation never imports.

Standard library only at import. modelpnt copies this file next to the
entry script of a recipe that names it under `support`.
"""
from collections import namedtuple
from pathlib import Path
import re
import sys
import time

import batch
import py_env

# url        upstream's repository
# root       the folder in the checkout that holds the package
# module     the module that defines the pipeline
# weights    the checkpoint file inside the shape subfolder
Model = namedtuple("Model", "url root module weights")

# What the shape package imports, each held at the recipe's pin of the
# same name (dashes become underscores). opencv is the headless build:
# the same cv2 without the X libraries.
PACKAGES = ("diffusers", "transformers", "accelerate", "huggingface-hub", "safetensors", "numpy", "scipy",
            "einops", "opencv-python-headless", "scikit-image", "trimesh", "pymeshlab", "omegaconf", "pyyaml",
            "tqdm", "matplotlib")
# pymeshlab loads OpenGL and OpenMP when the package is imported.
LIBRARIES = ("libGL.so.1", "libgomp.so.1", "libglib-2.0.so.0")
# A release as PyPI spells it: opencv's four parts, pymeshlab's `.post3`.
RELEASE = re.compile(r"[0-9]+(\.[0-9]+){1,3}(\.post[0-9]+)?")
PROBED = ("torch", "torchvision", "diffusers", "transformers", "trimesh", "pymeshlab", "cv2", "skimage", "numpy")


def pin_name(package):
    return package.replace("-", "_")


def needs(more=()):
    return ("code", "subfolder", "python", "torch", "torchvision", "weights_sha256",
            *(pin_name(name) for name in PACKAGES + tuple(more)))


def check(recipe, territory):
    batch.check_territory(recipe, territory)
    py_env.pin(recipe, "torch_index", py_env.URL)
    py_env.digest_pin(recipe, "weights_sha256")
    params(recipe)


def params(recipe):
    return {"steps": batch.number(recipe, "steps", 1, 200),
            "octree_resolution": batch.number(recipe, "octree_resolution", 64, 1024),
            "seed": batch.number(recipe, "seed", 0, 2**31 - 1)}


def packages(recipe, more=()):
    return [f"{name}=={py_env.pin(recipe, pin_name(name), RELEASE)}" for name in PACKAGES + tuple(more)]


def install(recipe, model, more=()):
    system = py_env.system_libraries(LIBRARIES)
    py_env.make_venv(recipe)
    py_env.install_torch(recipe, extra=("torchvision",))
    batch.checkout("upstream", model.url, batch.commit(recipe, "code"))
    # One command, so the resolver sees every pin at once.
    py_env.pip(*packages(recipe, more))
    found = py_env.held(recipe, py_env.measure(PROBED))
    py_env.importable(found, PROBED)
    found["imports"] = py_env.import_check((model.module,), cwd=str(Path("upstream") / model.root))
    found["system_libraries"] = system
    return {"environment": found}


def files(recipe, model):
    folder = batch.pin(recipe, "subfolder")
    return f"{folder}/config.yaml", f"{folder}/{model.weights}"


def weights(recipe, model):
    """The shape model's config and checkpoint at the pinned revision."""
    snapshot = Path(batch.fetch_snapshot(recipe["checkpoint"], recipe["revision"], patterns=list(files(recipe, model))))
    config, checkpoint = (snapshot / name for name in files(recipe, model))
    return {"files": list(files(recipe, model)),
            "checkpoint": py_env.check_digest(recipe, "weights_sha256", checkpoint), "config_exists": config.is_file()}


def generate(run, inputs, model):
    """Upstream's own pipeline, built from the two pinned files rather than
    by repository name, so nothing reaches for the hub. A safetensors file
    is read as tensors; a .ckpt with torch.load(weights_only=True), as
    upstream does: neither runs code from the file."""
    import importlib

    import torch
    from PIL import Image

    recipe = run.recipe
    sys.path.insert(0, str((Path("upstream") / model.root).resolve()))
    pipeline_class = importlib.import_module(model.module).Hunyuan3DDiTFlowMatchingPipeline
    snapshot = batch.snapshot_folder(recipe["checkpoint"], recipe["revision"])
    config, checkpoint = (snapshot / name for name in files(recipe, model))
    py_env.check_digest(recipe, "weights_sha256", checkpoint)
    chosen = params(recipe)
    with Image.open(inputs / "source.png") as opened:
        # An RGBA cutout: upstream's image processor crops by its alpha.
        image = opened.convert("RGBA")
    torch.cuda.reset_peak_memory_stats()
    clock = time.perf_counter
    times, mark = {}, clock()
    pipeline = pipeline_class.from_single_file(
        ckpt_path=str(checkpoint), config_path=str(config), device="cuda", dtype=torch.float16,
        use_safetensors=checkpoint.suffix == ".safetensors")
    times["load_s"], mark = round(clock() - mark, 3), clock()
    mesh = pipeline(image=image, num_inference_steps=chosen["steps"], octree_resolution=chosen["octree_resolution"],
                    generator=torch.Generator(device="cuda").manual_seed(chosen["seed"]))[0]
    times["sample_s"], mark = round(clock() - mark, 3), clock()
    mesh.metadata.update(licence=recipe["licence"], output_use=recipe["output_use"],
                         restriction=recipe["restriction"])
    mesh.export(str(run.path("candidate.glb")))
    times["export_s"] = round(clock() - mark, 3)
    return {"peak_vram_bytes": int(torch.cuda.max_memory_allocated()), "timings": times,
            "gpu": torch.cuda.get_device_name(0), "faces": int(len(mesh.faces))}

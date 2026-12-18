"""Hunyuan3D 2.1 shape: one image to one untextured GLB, under a licence
whose restrictions the owner has accepted.

modelpnt starts this inside a Colab runtime (`colab run --recipe`). Every
pin comes from recipe.ini through the run's job file. The script refuses to
start until the recipe's `eligible_territory` says `confirmed`: the licence
does not cover the European Union, the United Kingdom or South Korea, and
nothing here can check where the person or the runtime is.

The restriction is carried in result.json and in the mesh's metadata, not
in file names. Only a recipe marked private-study is quarantined by name.

Stages: gpu, install, generate, validate, preview, result. The texture
model (hunyuan3d-paintpbr-v2-1) is not run.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import stages

CHILD_STAGES = ("gpu", "install", "generate")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=CHILD_STAGES, help="run one stage's body in this process")
    return parser.parse_args(argv)


def check_eligible(recipe):
    if recipe["output_use"] == "releasable" or not recipe.get("restriction"):
        raise PermissionError("Hunyuan3D 2.1's licence restricts its outputs: the recipe must say how")
    if recipe["params"].get("eligible_territory") != "confirmed":
        raise PermissionError(
            "set eligible_territory = confirmed in the recipe only if you and the runtime are outside the "
            "EU, the UK and South Korea, where the licence grants nothing"
        )


def pin(recipe, name):
    value = recipe["pins"].get(name, "")
    if stages.UNVERIFIED in value or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,99}", value):
        raise ValueError(f"recipe pin `{name}` is missing or not a plain value")
    return value


def number(recipe, name, low, high):
    value = int(recipe["params"][name])
    if not low <= value <= high:
        raise ValueError(f"recipe param `{name}` is {low} to {high}")
    return value


def revisions(recipe):
    found = {recipe["checkpoint"]: recipe["revision"]}
    found.update({k: v for k, v in recipe["pins"].items() if stages.UNVERIFIED not in v})
    return found


def generate_key(recipe, source):
    material = json.dumps([stages.sha256(source), revisions(recipe), recipe["params"]], sort_keys=True)
    return hashlib.sha256(material.encode()).hexdigest()


def stage_gpu(run, _inputs):
    import torch

    report = stages.check_gpu(run.recipe["min_vram_gb"], torch)
    report["environment"] = stages.environment_report()
    return report


def stage_install(run, _inputs):
    recipe = run.recipe
    call = subprocess.check_call
    if not Path("hunyuan/.git").is_dir():
        call(["git", "init", "hunyuan"])
    git = ["git", "-C", "hunyuan"]
    call(git + ["fetch", "--depth=1", "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git", pin(recipe, "code")])
    call(git + ["checkout", "--detach", pin(recipe, "code")])
    call([
        sys.executable, "-m", "pip", "install", "--no-input",
        f"diffusers=={pin(recipe, 'diffusers')}", f"transformers=={pin(recipe, 'transformers')}",
        f"huggingface-hub=={pin(recipe, 'huggingface_hub')}", f"accelerate=={pin(recipe, 'accelerate')}",
        "einops", "trimesh", "omegaconf", "scikit-image", "safetensors",
    ])
    return {}


def stage_generate(run, inputs):
    import time
    import torch
    from huggingface_hub import hf_hub_download
    from PIL import Image

    recipe = run.recipe
    sys.path.insert(0, str(Path("hunyuan/hy3dshape").resolve()))
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

    def fetch(filename):
        return hf_hub_download(recipe["checkpoint"], filename, subfolder=pin(recipe, "subfolder"),
                               revision=recipe["revision"], token=False)

    with Image.open(inputs / "source.png") as opened:
        image = opened.convert("RGBA")
    torch.cuda.reset_peak_memory_stats()
    clock = time.perf_counter
    times, mark = {}, clock()
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_single_file(
        ckpt_path=fetch("model.fp16.ckpt"), config_path=fetch("config.yaml"), use_safetensors=False)
    times["load_s"], mark = round(clock() - mark, 3), clock()
    mesh = pipeline(
        image=image, num_inference_steps=number(recipe, "steps", 1, 200),
        octree_resolution=number(recipe, "octree_resolution", 64, 1024),
        generator=torch.Generator(device="cuda").manual_seed(number(recipe, "seed", 0, 2**31 - 1)),
    )[0]
    times["sample_s"], mark = round(clock() - mark, 3), clock()
    mesh.metadata.update(private_only=run.private, licence=recipe["licence"], output_use=recipe["output_use"],
                         restriction=recipe["restriction"])
    mesh.export(str(run.path("candidate.glb")))
    times["export_s"] = round(clock() - mark, 3)
    return {"peak_vram_bytes": int(torch.cuda.max_memory_allocated()), "timings": times,
            "gpu": torch.cuda.get_device_name(0)}


BODIES = {"gpu": stage_gpu, "install": stage_install, "generate": stage_generate}


def child(stage):
    subprocess.check_call([sys.executable, str(Path(__file__).resolve()), "--stage", stage])
    return stages.read_json(Path(f"{stage}.info.json")) or {}


def orchestrate(run, inputs, child=child):
    recipe = run.recipe
    glb = run.name("candidate.glb")
    key = generate_key(recipe, inputs / "source.png")
    gpu = {}
    if not run.proven("generate", key):
        gpu = child("gpu")
        run.stage("install", lambda: child("install"), local=[Path.cwd() / "hunyuan"], key=recipe["pins"]["code"],
                  shared=True)
    made = run.stage("generate", lambda: child("generate"), outputs=[glb], key=key)
    report_name = run.name("validation.json")

    def validate():
        report = stages.validate_glb(run.out / glb)
        stages.write_json(run.out / report_name, report)
        return report

    validation = run.stage("validate", validate, outputs=[report_name], key=key)
    frames = [(run.path(f"preview-{angle:03d}.png"), angle) for angle in (30, 210)]
    preview = run.stage("preview", lambda: stages.render_preview(run.out / glb, frames), key=key)
    return run.result(revisions(recipe), {
        "gpu": gpu or {"name": made.get("gpu", ""), "note": "generate was restored, not rerun, on this runtime"},
        "peak_vram_bytes": made.get("peak_vram_bytes"), "generate_timings": made.get("timings", {}),
        "textured": False, "validation": validation, "preview": preview,
    })


def main(argv=None):
    args = parse_args(argv)
    job, out, inputs = stages.load_job()
    check_eligible(job["recipe"])
    run = stages.Run(job, out)
    if args.stage:
        stages.write_json(Path(f"{args.stage}.info.json"), BODIES[args.stage](run, inputs))
        return 0
    result = orchestrate(run, inputs)
    print(json.dumps({"result": run.name("result.json"), "outputs": sorted(result["outputs"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

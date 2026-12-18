"""TRELLIS.2 at 512: one image to one textured GLB, with the facts about it.

modelpnt starts this inside a Colab runtime (`colab run --recipe`). Every
pin comes from recipe.ini through the run's job file; this script holds
none of its own. Stages, in order:

    gpu       the card and its memory, checked against the recipe's minimum
    install   TRELLIS.2 at its pinned commit and its native extensions
    weights   the pinned checkpoints, and the person's DINOv3 copy, checked
    generate  image -> mesh -> textured GLB
    validate  geometry read back from the GLB
    preview   two turntable frames, or the reason there are none
    result    result.json

Heavy stages run as child processes (`run.py --stage NAME`) so each
imports what the one before installed. A stage that is proven finished is
skipped; see stages.py for what counts as proof.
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

CHILD_STAGES = ("gpu", "install", "weights", "generate")
BACKGROUND_ALPHA = "alpha-only"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=CHILD_STAGES, help="run one stage's body in this process")
    return parser.parse_args(argv)


def pin(recipe, name):
    """A pin from the recipe, refused unless it is the plain commit, tag,
    version or repository it should be: it goes into a command line."""
    value = recipe["pins"].get(name, "")
    if stages.UNVERIFIED in value or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,99}", value):
        raise ValueError(f"recipe pin `{name}` is missing or not a plain value")
    return value


def number(recipe, name, low, high):
    value = int(recipe["params"][name])
    if not low <= value <= high:
        raise ValueError(f"recipe param `{name}` is {low} to {high}")
    return value


def background(recipe):
    """`alpha-only`, or the Hugging Face repository of a background model."""
    value = recipe["params"].get("background", BACKGROUND_ALPHA)
    if value != BACKGROUND_ALPHA and not re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", value):
        raise ValueError("recipe param `background` is alpha-only or a Hugging Face repository")
    return value


def revisions(recipe):
    """Every revision the run used, for result.json."""
    found = {recipe["checkpoint"]: recipe["revision"]}
    found.update({k: v for k, v in recipe["pins"].items() if stages.UNVERIFIED not in v})
    return found


def settings_key(recipe):
    """What the staged weights are staged for: these pins and settings."""
    material = json.dumps([revisions(recipe), recipe["params"]], sort_keys=True)
    return hashlib.sha256(material.encode()).hexdigest()


def generate_key(recipe, source):
    """What a finished generate stage is finished for: this image, these
    pins, these settings. Change any and it runs again."""
    return hashlib.sha256((stages.sha256(source) + settings_key(recipe)).encode()).hexdigest()


def check_dino(recipe, folder):
    """The staged DINOv3 files are the pinned snapshot's, byte for byte."""
    blobs = {"config.json": "dino_config_blob", "preprocessor_config.json": "dino_preprocessor_blob"}
    for name, key in blobs.items():
        data = (folder / name).read_bytes()
        if hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() != pin(recipe, key):
            raise ValueError(f"wrong DINOv3 Git blob for {name}")
    if stages.sha256(folder / "model.safetensors") != pin(recipe, "dino_sha256"):
        raise ValueError("wrong DINOv3 weights")


def check_source(path, alpha_only):
    from PIL import Image

    with Image.open(path) as image:
        if image.format != "PNG":
            raise ValueError("source.png must be a PNG")
        if alpha_only and (image.mode != "RGBA" or image.getchannel("A").getextrema() != (0, 255)):
            raise ValueError("background = alpha-only needs a transparent cutout with an opaque subject")
        return image.copy()


def stage_gpu(run, _inputs):
    import torch

    report = stages.check_gpu(run.recipe["min_vram_gb"], torch)
    report["environment"] = stages.environment_report()
    return report


def stage_install(run, _inputs):
    recipe = run.recipe
    os.environ.update(MAX_JOBS="2", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    # The native extensions find the toolkit through CUDA_HOME.
    if "CUDA_HOME" not in os.environ and Path("/usr/local/cuda").is_dir():
        os.environ["CUDA_HOME"] = "/usr/local/cuda"
    call = subprocess.check_call
    if not Path("trellis/.git").is_dir():
        call(["git", "init", "trellis"])
    git = ["git", "-C", "trellis"]
    call(git + ["fetch", "--depth=1", "https://github.com/microsoft/TRELLIS.2.git", pin(recipe, "code")])
    call(git + ["checkout", "--detach", pin(recipe, "code")])
    call(git + ["submodule", "update", "--init", "--recursive"])
    pip = [sys.executable, "-m", "pip", "install", "--no-input"]
    call(pip + [
        "imageio", "imageio-ffmpeg", "tqdm", "easydict", "opencv-python-headless", "ninja", "trimesh",
        f"transformers=={pin(recipe, 'transformers')}", "tensorboard", "pandas", "lpips", "zstandard",
        "kornia", "timm",
        f"git+https://github.com/EasternJournalist/utils3d.git@{pin(recipe, 'utils3d')}",
    ])
    native = [
        f"git+https://github.com/NVlabs/nvdiffrast.git@{pin(recipe, 'nvdiffrast')}",
        f"git+https://github.com/JeffreyXiang/nvdiffrec.git@{pin(recipe, 'nvdiffrec')}",
        f"git+https://github.com/JeffreyXiang/CuMesh.git@{pin(recipe, 'cumesh')}",
        f"git+https://github.com/JeffreyXiang/FlexGEMM.git@{pin(recipe, 'flexgemm')}",
        "./trellis/o-voxel",
    ]
    if attention(recipe) == "flash_attn":
        native.insert(0, f"flash-attn=={pin(recipe, 'flash_attn')}")
    for package in native:
        call(pip + ["--no-build-isolation", package])
    return {"attn_backend": attention(recipe)}


def attention(recipe):
    value = recipe["params"].get("attn_backend", "flash_attn")
    if value not in ("flash_attn", "sdpa"):
        raise ValueError("recipe param `attn_backend` is flash_attn or sdpa")
    return value


def stage_weights(run, inputs):
    """Stage a local pipeline config, without touching a cached snapshot."""
    from huggingface_hub import hf_hub_download

    recipe = run.recipe
    dino = (inputs / "dino").resolve()
    check_dino(recipe, dino)
    repo, revision = recipe["checkpoint"], recipe["revision"]
    config = json.loads(Path(hf_hub_download(repo, "pipeline.json", revision=revision)).read_text())
    args = config["args"]
    choice = background(recipe)
    if choice == BACKGROUND_ALPHA:
        args["rembg_model"] = {"name": "AlphaOnly", "args": {}}
    else:
        args["rembg_model"]["args"]["model_name"] = choice
    args["image_cond_model"]["args"]["model_name"] = str(dino)
    args["low_vram"] = True
    models = args["models"]
    for key in ("shape_slat_flow_model_1024", "tex_slat_flow_model_1024"):
        models.pop(key, None)
    decoder_repo = pin(recipe, "decoder_repo")
    for key, stem in models.items():
        source, commit = repo, revision
        if key == "sparse_structure_decoder":
            source, commit = decoder_repo, pin(recipe, "decoder")
            stem = stem.removeprefix(source + "/")
            models[key] = stem
        if Path(stem).parent != Path("ckpts"):
            raise ValueError("unexpected checkpoint path")
        for suffix in (".json", ".safetensors"):
            hf_hub_download(source, stem + suffix, revision=commit, local_dir="weights")
    Path("weights/pipeline.json").write_text(json.dumps(config))
    return {"background": choice}


def stage_generate(run, inputs):
    import time
    import torch

    recipe = run.recipe
    alpha_only = background(recipe) == BACKGROUND_ALPHA
    image = check_source(inputs / "source.png", alpha_only)
    sys.path.insert(0, str(Path("trellis").resolve()))
    from trellis2.pipelines import Trellis2ImageTo3DPipeline, rembg
    import o_voxel

    if alpha_only:
        # Non-opaque alpha uses TRELLIS's own crop and composite path.
        rembg.AlphaOnly = lambda: None
    torch.cuda.reset_peak_memory_stats()
    clock = time.perf_counter
    times, mark = {}, clock()
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained("weights")
    pipeline.cuda()
    times["load_s"], mark = round(clock() - mark, 3), clock()
    mesh = pipeline.run(image, seed=number(recipe, "seed", 0, 2**31 - 1), pipeline_type="512")[0]
    mesh.simplify(16777216)
    times["sample_s"], mark = round(clock() - mark, 3), clock()
    glb = o_voxel.postprocess.to_glb(
        vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs, coords=mesh.coords,
        attr_layout=mesh.layout, voxel_size=mesh.voxel_size, aabb=[[-0.5] * 3, [0.5] * 3],
        decimation_target=number(recipe, "decimation_target", 1000, 2_000_000),
        texture_size=number(recipe, "texture_size", 256, 8192),
        remesh=True, remesh_band=1, remesh_project=0, verbose=True,
    )
    glb.export(str(run.path("candidate.glb")), extension_webp=False)
    times["export_s"] = round(clock() - mark, 3)
    return {"peak_vram_bytes": int(torch.cuda.max_memory_allocated()), "timings": times,
            "gpu": torch.cuda.get_device_name(0)}


BODIES = {"gpu": stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate}


def child(stage):
    """Run a stage's body in a fresh interpreter and read back its facts."""
    subprocess.check_call([sys.executable, str(Path(__file__).resolve()), "--stage", stage])
    return stages.read_json(Path(f"{stage}.info.json")) or {}


def orchestrate(run, inputs, child=child):
    recipe = run.recipe
    glb = run.name("candidate.glb")
    key = generate_key(recipe, inputs / "source.png")
    gpu = {}
    # A fresh runtime that restored a finished GLB needs no GPU stack to
    # validate and preview it; one that did not starts from the top.
    if not run.proven("generate", key):
        gpu = child("gpu")
        work = Path.cwd()
        run.stage("install", lambda: child("install"), local=[work / "trellis"], key=recipe["pins"]["code"])
        run.stage("weights", lambda: child("weights"), local=[work / "weights" / "pipeline.json"],
                  key=settings_key(recipe))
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
        "resolution": 512, "textured": True, "validation": validation, "preview": preview,
    })


def main(argv=None):
    args = parse_args(argv)
    job, out, inputs = stages.load_job()
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    if attention(job["recipe"]) == "sdpa":
        os.environ["ATTN_BACKEND"] = "sdpa"
    run = stages.Run(job, out)
    if args.stage:
        stages.write_json(Path(f"{args.stage}.info.json"), BODIES[args.stage](run, inputs))
        return 0
    result = orchestrate(run, inputs)
    print(json.dumps({"result": run.name("result.json"), "outputs": sorted(result["outputs"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

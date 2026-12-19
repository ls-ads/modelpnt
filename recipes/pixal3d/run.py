"""Pixal3D: one image to one PBR-textured GLB, by upstream's own inference
code.

modelpnt starts this on a rented GPU as a batch recipe. Every pin comes
from recipe.ini through the run's job file. The script refuses to start
while a pin it needs is UNVERIFIED, or until `eligible_territory` says
`confirmed`. Stages:

    gpu       the card and its memory, checked against the recipe's minimum
    install   the TRELLIS.2 environment in the run's own folder (see
              trellis_env.py), Pixal3D at its pinned commit, natten built
              for this card, and MoGe's code
    weights   Pixal3D's checkpoints, the person's DINOv3 copy, MoGe-2's
              weights and NAF's code at pinned revisions, and NAF's weights
    generate  upstream's inference.run_inference, in this process
    validate, preview, result   as in ../batch_common

Upstream's command line is not run as it stands: it reaches the hub for
the DINOv3 mirror, the background model and MoGe by name, and torch.hub
for NAF. Here the same function runs with those pointed at what the
weights stage put on this disk. With `background = alpha-only` the
background model is never constructed: upstream skips it for a cutout
anyway, and building it would run RMBG-2.0's own remote code.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import batch
import stages
import trellis_env

ALPHA = "alpha-only"
URL = "https://github.com/TencentARC/Pixal3D.git"
MOGE_URL = "https://github.com/microsoft/MoGe.git"
NAF_URL = "https://github.com/valeoai/NAF.git"
ALWAYS = ("code", "trellis_code", "dino_repo", "dino", "natten", "moge_code", "moge_repo", "moge",
          "naf_code", "moge_sha256", "naf_sha256") + trellis_env.PLAIN_PINS
DINO_FILES = ("dino/config.json", "dino/preprocessor_config.json", "dino/model.safetensors")
# The checkpoints pipeline.json names for single-image inference; the
# multi-view (_mv) ones are not fetched.
WEIGHT_PATTERNS = ["pipeline.json", "ckpts/*_fp16.*", "ckpts/*_bf16.json", "ckpts/*_bf16.safetensors"]
# torch.hub keeps NAF here, under the folder the weights stage proves.
TORCH_HOME = Path("hf") / "torch"
EXCLUDED = "the European Union, from where the model card disallows download"


def background(recipe):
    """`alpha-only`, or the Hugging Face repository of a background model."""
    value = recipe["params"].get("background", ALPHA)
    if value != ALPHA and not batch.REPOSITORY.fullmatch(value):
        raise ValueError("recipe param `background` is alpha-only or a Hugging Face repository")
    return value


def needs(recipe):
    return ALWAYS + (() if background(recipe) == ALPHA else ("background_revision",))


def resolution(recipe):
    value = recipe["params"].get("resolution", "1024")
    if value not in ("1024", "1536"):
        raise ValueError("recipe param `resolution` is 1024 or 1536")
    return int(value)


def check(recipe):
    batch.check_territory(recipe, EXCLUDED)
    batch.flag(recipe, "low_vram")
    resolution(recipe)
    batch.number(recipe, "seed", 0, 2**31 - 1)
    trellis_env.check_pins(recipe)
    for name in ("moge_sha256", "naf_sha256"):
        if trellis_env.digest_pin(recipe, name) is None:
            raise ValueError(f"recipe pin `{name}` is a SHA-256")


def check_dino(recipe, inputs):
    """The staged DINOv3 files are the pinned snapshot's, byte for byte:
    the pins are the recipe's [fetch] lines, the ones modelpnt staged by."""
    stages.check_fetched(recipe, inputs, needed=DINO_FILES)


def cuda_arch(output=subprocess.check_output):
    """This card's compute capability, e.g. 8.6: natten compiles for it
    alone, which is most of an hour shorter than for every card."""
    text = output(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], text=True)
    arch = text.strip().splitlines()[0].strip()
    if not trellis_env.VERSION.fullmatch(arch):
        raise RuntimeError(f"nvidia-smi gave no compute capability: {arch!r}")
    return arch


def stage_gpu(run, _inputs):
    return batch.stage_gpu(run)


def stage_install(run, _inputs, output=subprocess.check_output):
    recipe = run.recipe
    # o-voxel comes from TRELLIS.2's own tree, as in trellis2-512.
    facts = trellis_env.install(recipe, code="trellis_code")
    batch.checkout("upstream", URL, batch.commit(recipe, "code"))
    arch = cuda_arch(output)
    # Upstream: NATTEN_CUDA_ARCH, NATTEN_N_WORKERS and no build isolation.
    os.environ.update(NATTEN_CUDA_ARCH=arch, NATTEN_N_WORKERS=str(min(os.cpu_count() or 2, 8)))
    trellis_env.pip("cmake")
    trellis_env.build_native(f"natten=={batch.pin(recipe, 'natten')}")
    # MoGe's own dependency list pins another utils3d and gradio; what it
    # imports is in the environment already, so its code alone is added.
    trellis_env.pip(f"moge @ git+{MOGE_URL}@{batch.commit(recipe, 'moge_code')}", options=["--no-deps"])
    found = facts.setdefault("environment", {})
    found["natten_cuda_arch"] = arch
    found["imports"] = import_check()
    return facts


def import_check(run=subprocess.run):
    """What inference.py imports, before any weights are fetched."""
    trellis_env.activate()
    probe = ("import sys; sys.path.insert(0, ''); import natten, moge.model.v2, inference; "
             "from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import DinoV3ProjFeatureExtractor; "
             "print('IMPORTS-OK', natten.__version__)")
    done = run([str(trellis_env.interpreter()), "-c", probe], cwd="upstream", stdout=subprocess.PIPE,
               stderr=subprocess.STDOUT)
    text = done.stdout.decode(errors="replace")
    if "IMPORTS-OK" not in text:
        raise RuntimeError("the environment was built but inference.py does not import: " + text[-1500:])
    return text.strip().splitlines()[-1]


def check_moge(recipe, path):
    """MoGe-2's checkpoint is the pinned file, or it is never loaded."""
    found = stages.sha256(path)
    if found != trellis_env.digest_pin(recipe, "moge_sha256"):
        raise ValueError(f"wrong SHA-256 for MoGe-2's model.pt: {found}")
    return found


def local_pipeline(snapshot, folder, recipe):
    """pipeline.json as the snapshot has it, with the background model
    swapped for a name the generate stage defines, and the checkpoints
    beside it by link: upstream loads `folder/ckpts/NAME`."""
    folder = Path(folder)
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    config = json.loads((Path(snapshot) / "pipeline.json").read_text(encoding="utf-8"))
    choice = background(recipe)
    if choice == ALPHA:
        config["args"]["rembg_model"] = {"name": "AlphaOnly", "args": {}}
    else:
        config["args"]["rembg_model"]["args"]["model_name"] = choice
    (folder / "pipeline.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    (folder / "ckpts").symlink_to(Path(snapshot).resolve() / "ckpts", target_is_directory=True)
    return config["args"]["rembg_model"]["name"]


def stage_weights(run, inputs):
    import torch

    recipe = run.recipe
    dino = inputs / "dino"
    check_dino(recipe, inputs)
    names = [name.split("/", 1)[1] for name in DINO_FILES]
    batch.seed_files(batch.pin(recipe, "dino_repo"), batch.commit(recipe, "dino"), {n: dino / n for n in names})
    snapshot = batch.fetch_snapshot(recipe["checkpoint"], recipe["revision"], patterns=WEIGHT_PATTERNS)
    facts = {"background": background(recipe), "rembg": local_pipeline(snapshot, "weights", recipe)}
    if background(recipe) != ALPHA:
        batch.fetch_snapshot(background(recipe), batch.commit(recipe, "background_revision"))
    # MoGe-2 by the repository name inference.py asks for, at the last
    # revision that still holds model.pt.
    moge = Path(batch.fetch_snapshot(batch.pin(recipe, "moge_repo"), batch.commit(recipe, "moge"),
                                     patterns=["model.pt"]))
    facts["moge_sha256"] = check_moge(recipe, moge / "model.pt")
    # NAF's code at its pin where torch.hub looks for the default branch,
    # then its weights from upstream's release URL, by the same call.
    os.environ["TORCH_HOME"] = str(TORCH_HOME.resolve())
    hub = TORCH_HOME / "hub" / "valeoai_NAF_main"
    shutil.rmtree(hub, ignore_errors=True)
    hub.parent.mkdir(parents=True, exist_ok=True)
    batch.checkout(str(hub), NAF_URL, batch.commit(recipe, "naf_code"))
    torch.hub.load("valeoai/NAF", "naf", pretrained=True, device="cpu", trust_repo=True)
    naf = TORCH_HOME / "hub" / "checkpoints" / "naf_release.pth"
    facts["naf_sha256"] = stages.sha256(naf)
    if facts["naf_sha256"] != trellis_env.digest_pin(recipe, "naf_sha256"):
        naf.unlink()
        raise ValueError(f"wrong SHA-256 for NAF's naf_release.pth: {facts['naf_sha256']}")
    return facts


def stage_generate(run, inputs):
    import time

    import torch

    recipe = run.recipe
    trellis_env.activate()
    os.environ["TORCH_HOME"] = str(TORCH_HOME.resolve())
    source = (inputs / "source.png").resolve()
    batch.check_cutout(source, background(recipe) == ALPHA)
    dino = str((inputs / "dino").resolve())
    weights = str(Path("weights").resolve())
    work = (Path.cwd() / "pixal3d-out").resolve()
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    upstream = Path("upstream").resolve()
    sys.path.insert(0, str(upstream))
    os.chdir(upstream)
    try:
        import inference
        from pixal3d.pipelines import rembg

        # Never constructed: the cutout's alpha is used, as upstream does.
        rembg.AlphaOnly = lambda: None
        # The four DINOv3 feature extractors, from the pinned files rather
        # than a mirror repository by name.
        for config in inference.IMAGE_COND_CONFIGS.values():
            config["model_name"] = dino
        torch.cuda.reset_peak_memory_stats()
        mark = time.perf_counter()
        inference.run_inference(
            image_path=str(source), output_path=str(work / "candidate.glb"), seed=batch.number(recipe, "seed", 0, 2**31 - 1),
            model_path=weights, low_vram=batch.flag(recipe, "low_vram"), resolution=resolution(recipe))
        seconds = round(time.perf_counter() - mark, 3)
    finally:
        os.chdir(upstream.parent)
    shutil.copyfile(work / "candidate.glb", run.path("candidate.glb"))
    return {"peak_vram_bytes": int(torch.cuda.max_memory_allocated()), "timings": {"inference_s": seconds},
            "gpu": torch.cuda.get_device_name(0)}


SCRIPT = batch.Script(
    __file__, __doc__,
    {"gpu": stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="candidate.glb", needs=needs, check=check,
    extra=lambda recipe: {"textured": True, "resolution": resolution(recipe)},
    python=trellis_env.python_for,
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

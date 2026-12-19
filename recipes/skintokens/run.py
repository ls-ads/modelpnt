"""SkinTokens (TokenRig): a static mesh to one rigged GLB, by upstream's
own command line.

modelpnt starts this on a rented GPU as a batch recipe. Every pin comes
from recipe.ini through the run's job file. Stages:

    gpu       the card and its memory, from nvidia-smi
    install   the pinned Python and torch in the run's own folder (see
              py_env.py), SkinTokens at its pinned commit, the prebuilt
              flash-attn wheel
    weights   the two pinned checkpoints where download.py puts them, and
              Qwen3-0.6B's configuration without its weights, checked
    generate  python demo.py --input mesh.glb --output rigged.glb
              [--use_transfer], then the GLB is read back: joints, and a
              mesh weighted to them
    result    result.json
"""
from pathlib import Path
import os
import sys

import anim
import batch
import py_env
import stages

URL = "https://github.com/VAST-AI-Research/SkinTokens.git"
# The paths upstream's download.py asks for, kept under the checkout.
TOKENRIG = "experiments/articulation_xl_quantization_256_token_4/grpo_1400.ckpt"
SKIN_VAE = "experiments/skin_vae_2_10_32768/last.ckpt"
QWEN_FOLDER = "models/Qwen3-0.6B"
QWEN_SKIPPED = ["*.bin", "*.safetensors"]
# What bpy and open3d load from the system: see ../unirig/run.py.
LIBRARIES = ("libEGL.so.1", "libGL.so.1", "libgomp.so.1", "libX11.so.6", "libXrender.so.1", "libXi.so.6",
             "libSM.so.6", "libxkbcommon.so.0", "libXxf86vm.so.1", "libXfixes.so.3")


UNLISTED = ("scipy",)
# Package -> pin, for what upstream's requirements.txt leaves open-ended.
HELD = {"diffusers": "diffusers", "transformers": "transformers", "bpy": "bpy", "numpy": "numpy"}
# What the command executes: demo.py, the Blender helper it starts, and
# the modules upstream's source imports only inside functions.
IMPORTS = ("demo", "bpy_server", "src.server.bpy_server", "scipy", "open3d", "flash_attn", "bottle", "requests")


def needs(_recipe):
    return ("code", "python", "torch", "torchvision", "torchaudio", "qwen_repo", "qwen", *HELD.values())


def check(recipe):
    batch.flag(recipe, "use_transfer")
    for name in ("torch_index", "flash_attn_wheel"):
        py_env.pin(recipe, name, py_env.URL)
    for name in ("tokenrig_sha256", "skin_vae_sha256", "flash_attn_wheel_sha256"):
        py_env.digest_pin(recipe, name)


def command(recipe, mesh, target):
    words = [str(py_env.interpreter()), "demo.py", "--input", str(mesh), "--output", str(target)]
    return words + (["--use_transfer"] if batch.flag(recipe, "use_transfer") else [])


def stage_install(run, _inputs):
    recipe = run.recipe
    system = py_env.system_libraries(LIBRARIES)
    py_env.make_venv(recipe)
    py_env.install_torch(recipe, extra=("torchvision", "torchaudio"))
    batch.checkout("upstream", URL, batch.commit(recipe, "code"))
    # Upstream's requirements.txt gives lower bounds only. Left to float,
    # the second live run got diffusers 0.43 and transformers 5, and
    # upstream's code no longer imported.
    py_env.constrain(recipe, HELD)
    py_env.pip("-r", "requirements.txt", cwd="upstream")
    # Upstream's code imports these and its requirements.txt does not list
    # them: the first live run stopped in generate for want of scipy.
    py_env.pip(*UNLISTED)
    wheel, digest = py_env.fetch_url(recipe, "flash_attn_wheel", Path.cwd() / "wheels")
    py_env.pip(str(wheel), options=["--no-deps"])
    found = py_env.held(recipe, py_env.measure(("torch", "flash_attn", "transformers", "diffusers", "bpy", "open3d", "numpy")))
    py_env.importable(found, ("torch", "flash_attn", "bpy", "open3d"))
    found["imports"] = py_env.import_check(IMPORTS, cwd="upstream")
    found.update(flash_attn_wheel=digest, system_libraries=system)
    return {"environment": found}


def stage_weights(run, _inputs):
    """What `python download.py --model` does, at pinned revisions and
    without a token."""
    from huggingface_hub import hf_hub_download, snapshot_download

    recipe = run.recipe
    repo, revision = recipe["checkpoint"], recipe["revision"]
    # The marker for this stage names hf/ as its proof on this disk.
    Path("hf").mkdir(exist_ok=True)
    facts = {}
    for label, name in (("tokenrig", TOKENRIG), ("skin_vae", SKIN_VAE)):
        path = hf_hub_download(repo, name, revision=revision, local_dir="upstream", token=False)
        facts[label] = py_env.check_digest(recipe, f"{label}_sha256", path)
    snapshot_download(batch.pin(recipe, "qwen_repo"), revision=batch.commit(recipe, "qwen"), token=False,
                      local_dir=str(Path("upstream") / QWEN_FOLDER), ignore_patterns=QWEN_SKIPPED)
    return facts


def stage_generate(run, inputs):
    mesh = (inputs / "mesh.glb").resolve()
    # A truncated upload is found here, not after the model has loaded.
    if not stages.glb_header(mesh):
        raise ValueError("mesh.glb is not a complete GLB file")
    work = (Path.cwd() / "rig").resolve()
    work.mkdir(exist_ok=True)
    # demo.py imports gradio even for one file; it should tell nobody.
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    py_env.use_environment()
    # torch 2.7 loads tensors only unless told otherwise, and these are
    # Lightning checkpoints from the group whose UniRig skin checkpoint
    # failed that way. Both are pinned by SHA-256 and are hashed again
    # here before upstream's command may unpickle them in full.
    upstream = Path("upstream").resolve()
    py_env.trust_checkpoints(run.recipe, {"tokenrig_sha256": upstream / TOKENRIG, "skin_vae_sha256": upstream / SKIN_VAE})
    facts = anim.run_commands([("rig", command(run.recipe, mesh, work / "rigged.glb"), work / "rigged.glb")], upstream)
    anim.report(run, anim.validate_rig(anim.keep(work / "rigged.glb", run, "rigged.glb")))
    return facts


SCRIPT = anim.Script(
    __file__, __doc__,
    {"gpu": py_env.stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="rigged.glb", needs=needs, check=check, python=py_env.python_for,
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

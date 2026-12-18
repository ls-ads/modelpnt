"""UniRig: a static mesh to one rigged GLB, by upstream's three commands.

modelpnt starts this on a rented GPU as a batch recipe. Every pin comes
from recipe.ini through the run's job file. Stages:

    gpu       the card and its memory, from nvidia-smi
    install   the pinned Python and torch in the run's own folder (see
              py_env.py), UniRig at its pinned commit, the flash-attn
              wheel, spconv, torch_scatter and torch_cluster
    weights   the two pinned checkpoints and OPT-350m's config, checked
    generate  launch/inference/generate_skeleton.sh  mesh -> skeleton.fbx
              launch/inference/generate_skin.sh      skeleton -> skin.fbx
              launch/inference/merge.sh              skin + mesh -> rigged.glb
              then the GLB is read back: joints, and a mesh weighted to them
    result    result.json
"""
from pathlib import Path
import sys

import anim
import batch
import py_env
import stages

URL = "https://github.com/VAST-AI-Research/UniRig.git"
SKELETON = "skeleton/articulation-xl_quantization_256/model.ckpt"
SKIN = "skin/articulation-xl/model.ckpt"
# What bpy and open3d load from the system. merge.py cannot import open3d
# without libEGL, which the first live run's image did not have.
LIBRARIES = ("libEGL.so.1", "libGL.so.1", "libgomp.so.1", "libX11.so.6", "libXrender.so.1", "libXi.so.6",
             "libSM.so.6", "libxkbcommon.so.0", "libXxf86vm.so.1", "libXfixes.so.3")


# What upstream's three scripts execute: run.py (skeleton and skin), the
# mesh extraction before each, and the merge.
IMPORTS = ("run", "src.data.extract", "src.inference.merge", "scipy", "torch_scatter", "torch_cluster", "spconv")


def needs(_recipe):
    return ("code", "python", "torch", "torchvision", "spconv", "numpy", "opt_repo", "opt")


def check(recipe):
    batch.number(recipe, "seed", 0, 2**31 - 1)
    for name in ("torch_index", "pyg_index", "flash_attn_wheel"):
        py_env.pin(recipe, name, py_env.URL)
    for name in ("skeleton_sha256", "skin_sha256", "flash_attn_wheel_sha256"):
        py_env.digest_pin(recipe, name)


def commands(recipe, mesh, work):
    """Upstream's README commands, in its order, each with the file it
    must leave: the scripts exit 0 whatever happened inside them. Each
    calls plain `python`, which is the environment's."""
    skeleton, skin, rigged = work / "skeleton.fbx", work / "skin.fbx", work / "rigged.glb"
    return [
        ("skeleton", ["bash", "launch/inference/generate_skeleton.sh", "--input", str(mesh),
                      "--output", str(skeleton), "--seed", str(batch.number(recipe, "seed", 0, 2**31 - 1))], skeleton),
        ("skin", ["bash", "launch/inference/generate_skin.sh", "--input", str(skeleton), "--output", str(skin)],
         skin),
        ("merge", ["bash", "launch/inference/merge.sh", "--source", str(skin), "--target", str(mesh),
                   "--output", str(rigged)], rigged),
    ]


def stage_install(run, _inputs):
    recipe = run.recipe
    system = py_env.system_libraries(LIBRARIES)
    py_env.make_venv(recipe)
    py_env.install_torch(recipe, extra=("torchvision",))
    batch.checkout("upstream", URL, batch.commit(recipe, "code"))
    # The prebuilt wheel first and by file, so requirements.txt finds
    # flash_attn present and pip never tries to compile it.
    wheel, digest = py_env.fetch_url(recipe, "flash_attn_wheel", Path.cwd() / "wheels")
    py_env.pip(str(wheel), options=["--no-deps"])
    py_env.pip("-r", "requirements.txt", cwd="upstream")
    py_env.pip(f"spconv-cu124=={py_env.pin(recipe, 'spconv', py_env.VERSION)}")
    py_env.pip("torch_scatter", "torch_cluster", options=["-f", py_env.pin(recipe, "pyg_index", py_env.URL)])
    py_env.pip(f"numpy=={py_env.pin(recipe, 'numpy', py_env.VERSION)}")
    found = py_env.held(recipe, py_env.measure(("torch", "flash_attn", "spconv", "transformers", "bpy", "open3d", "numpy")))
    py_env.importable(found, ("torch", "flash_attn", "spconv", "bpy", "open3d"))
    # The three files upstream's scripts run, imported as they will be.
    found["imports"] = py_env.import_check(IMPORTS, cwd="upstream")
    found.update(flash_attn_wheel=digest, system_libraries=system)
    return {"environment": found}


def stage_weights(run, _inputs):
    recipe = run.recipe
    folder = Path(batch.fetch_snapshot(recipe["checkpoint"], recipe["revision"], patterns=[SKELETON, SKIN]))
    facts = {
        "skeleton": py_env.check_digest(recipe, "skeleton_sha256", folder / SKELETON),
        "skin": py_env.check_digest(recipe, "skin_sha256", folder / SKIN),
    }
    batch.fetch_snapshot(batch.pin(recipe, "opt_repo"), batch.commit(recipe, "opt"), patterns=["config.json"])
    return facts


def stage_generate(run, inputs):
    mesh = (inputs / "mesh.glb").resolve()
    # A truncated upload is found here, not after the model has loaded.
    if not stages.glb_header(mesh):
        raise ValueError("mesh.glb is not a complete GLB file")
    work = (Path.cwd() / "rig").resolve()
    work.mkdir(exist_ok=True)
    if any(character.isspace() for character in f"{mesh}{work}"):
        raise ValueError("upstream's shell scripts cannot take a path with a space in it")
    py_env.use_environment()
    # Lightning restores the skin checkpoint with torch.load's default,
    # which torch 2.6 made tensors-only; the file holds its config as a
    # python-box object. Both checkpoints are pinned by SHA-256 and are
    # hashed again here before the full unpickle is allowed.
    snapshot = batch.snapshot_folder(run.recipe["checkpoint"], run.recipe["revision"])
    py_env.trust_checkpoints(run.recipe, {"skeleton_sha256": snapshot / SKELETON, "skin_sha256": snapshot / SKIN})
    facts = anim.run_commands(commands(run.recipe, mesh, work), Path("upstream").resolve())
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

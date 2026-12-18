"""GVHMR: one video of one person to that person's world-grounded motion,
by upstream's own demo command.

modelpnt starts this on a rented GPU as a batch recipe. Every pin comes
from recipe.ini through the run's job file. Stages:

    gpu       the card and its memory, from nvidia-smi
    install   the pinned Python and torch in the run's own folder (see
              py_env.py), GVHMR at its pinned commit, its requirements
    weights   the checkpoints from the Drive folder upstream links, each
              hashed; and the caller's SMPL-X and SMPL files, copied from
              the inputs to where upstream looks for them
    generate  python tools/demo/demo.py --video=video.mp4
              --output_root out [-s]
              then hmr4d_results.pt is read back: frames, joints, finite
    result    result.json

SMPL and SMPL-X are licensed to the person who registered for them. They
arrive as inputs, stay on the runtime's disk and are in no output. The
product holds pose parameters, not the body model. The videos upstream
renders of the caller's footage are left on the runtime, not kept.
"""
from pathlib import Path
import shutil
import sys

import anim
import batch
import py_env

URL = "https://github.com/zju3dv/GVHMR.git"
LICENSED = {
    "body_models/smplx/SMPLX_NEUTRAL.npz": "the neutral SMPL-X body model",
    "body_models/smpl/SMPL_NEUTRAL.pkl": "the neutral SMPL body model",
}
# What the demo loads, under inputs/checkpoints. dpvo/ is not: the demo
# no longer uses DPVO unless asked.
CHECKPOINTS = ("gvhmr/gvhmr_siga24_release.ckpt", "hmr2/epoch=10-step=25000.ckpt",
               "vitpose/vitpose-h-multi-coco.pth", "yolo/yolov8x.pt")


# What opencv-python, which upstream's requirements install, loads from
# the system. torch is 2.3.0 here, before torch.load became tensors-only.
LIBRARIES = ("libGL.so.1", "libglib-2.0.so.0", "libgomp.so.1")


def needs(_recipe):
    return ("code", "python", "torch", "torchvision", "weights_folder", "gdown")


def check(recipe):
    batch.flag(recipe, "static_camera")
    py_env.pin(recipe, "torch_index", py_env.URL)
    py_env.pin(recipe, "weights_folder", py_env.DRIVE_ID)


def command(recipe, video, target):
    words = [str(py_env.interpreter()), "tools/demo/demo.py", f"--video={video}", "--output_root", str(target)]
    return words + (["-s"] if batch.flag(recipe, "static_camera") else [])


def stage_install(run, _inputs):
    recipe = run.recipe
    system = py_env.system_libraries(LIBRARIES)
    py_env.make_venv(recipe)
    py_env.install_torch(recipe, extra=("torchvision",))
    batch.checkout("upstream", URL, batch.commit(recipe, "code"))
    py_env.pip("-r", "requirements.txt", cwd="upstream")
    py_env.pip("-e", ".", cwd="upstream")
    py_env.pip(f"gdown=={py_env.pin(recipe, 'gdown', py_env.VERSION)}")
    found = py_env.measure(("torch", "torchvision", "pytorch3d", "lightning", "ultralytics", "cv2", "smplx", "numpy"))
    py_env.importable(found, ("torch", "pytorch3d", "cv2", "ultralytics"))
    found["system_libraries"] = system
    return {"environment": py_env.held(recipe, found)}


def stage_weights(run, inputs):
    recipe = run.recipe
    anim.missing_licensed(recipe, inputs, LICENSED)
    # The marker for this stage names hf/ as its proof on this disk.
    Path("hf").mkdir(exist_ok=True)
    folder = Path("upstream") / "inputs" / "checkpoints"
    facts = {"checkpoints": py_env.fetch_drive_folder(recipe, "weights_folder", folder, CHECKPOINTS)}
    for name in LICENSED:
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(inputs / name, target)
    return facts


def measure(path):
    """The motion's arrays as (name, shape, all finite), and its joints."""
    import torch

    found = torch.load(str(path), map_location="cpu")
    world = found.get("smpl_params_global") if isinstance(found, dict) else None
    if not isinstance(world, dict) or "body_pose" not in world:
        raise ValueError("the output holds no smpl_params_global with a body_pose")
    arrays = [(name, tuple(value.shape), bool(torch.isfinite(value).all())) for name, value in sorted(world.items())]
    # Three numbers a joint, and the root's rotation is its own array.
    return arrays, world["body_pose"].shape[-1] // 3 + 1


def stage_generate(run, inputs):
    video = (inputs / "video.mp4").resolve()
    made = (Path.cwd() / "motion").resolve()
    shutil.rmtree(made, ignore_errors=True)
    made.mkdir()
    facts = anim.run_commands([("demo", command(run.recipe, video, made), made / "video" / "hmr4d_results.pt")],
                              Path("upstream").resolve())
    product = anim.keep(batch.only(made, "hmr4d_results.pt"), run, "motion.pt")
    arrays, joints = measure(product)
    report = anim.validate_arrays(product, arrays, joints)
    report["motion"].update(parameters="SMPL-X pose, shape and translation in world coordinates",
                            static_camera=batch.flag(run.recipe, "static_camera"))
    anim.report(run, report)
    return facts


SCRIPT = anim.Script(
    __file__, __doc__,
    {"gpu": py_env.stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="motion.pt", needs=needs, check=check, python=py_env.python_for, licensed=LICENSED,
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

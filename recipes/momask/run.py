"""MoMask: one line of text to one humanoid motion, by upstream's own
command.

modelpnt starts this on a rented GPU as a batch recipe. Every pin comes
from recipe.ini through the run's job file. Stages:

    gpu       the card and its memory, from nvidia-smi
    install   the pinned Python and torch in the run's own folder (see
              py_env.py), momask-codes at its pinned commit, and the
              packages its inference imports (not its requirements.txt)
    weights   humanml3d_models.zip from the Google Drive id upstream's
              script names, hashed, unpacked into checkpoints/t2m; and
              CLIP ViT-B/32, fetched now so generate needs no network
    generate  python gen_t2m.py --gpu_id 0 --ext modelpnt
              --text_path prompt-file --repeat_times 1
              then the BVH and the joint positions are read back
    result    result.json

The product is a BVH on upstream's 22-joint HumanML3D skeleton at 20
frames a second, which Blender imports and can retarget. No SMPL file is
needed for it.
"""
from pathlib import Path
import shutil
import sys
import zipfile

import anim
import batch
import py_env

URL = "https://github.com/EricGuo5513/momask-codes.git"
EXT = "modelpnt"
FPS, JOINTS = 20, 22


def needs(_recipe):
    return ("code", "python", "torch", "torchvision", "torchaudio", "weights_drive", "clip_code", "numpy",
            "matplotlib", "einops", "ftfy", "pillow", "gdown")


def frames(recipe):
    """`NA`, or a pose count upstream accepts."""
    value = recipe["params"].get("frames", "NA")
    if value == "NA":
        return value
    if not value.isdigit() or not 40 <= int(value) <= 196:
        raise ValueError("recipe param `frames` is NA or 40 to 196")
    return value


def check(recipe):
    frames(recipe)
    batch.flag(recipe, "foot_ik")
    py_env.pin(recipe, "torch_index", py_env.URL)
    py_env.pin(recipe, "weights_drive", py_env.DRIVE_ID)
    py_env.digest_pin(recipe, "weights_drive_sha256")


def prompt_line(recipe, prompt):
    """Upstream's prompt-file form: <text description>#<motion length>."""
    return f"{prompt}#{frames(recipe)}\n"


def command(prompt_file):
    return [str(py_env.interpreter()), "gen_t2m.py", "--gpu_id", "0", "--ext", EXT,
            "--text_path", str(prompt_file), "--repeat_times", "1"]


def unpack(archive, folder):
    """The model archive, refusing a name that would leave the folder."""
    with zipfile.ZipFile(archive) as source:
        names = [name for name in source.namelist() if not name.endswith("/")]
        if not names or not all(batch.inside(name) for name in names):
            raise ValueError("the model archive is empty or holds a path that leaves its folder")
        source.extractall(folder)
    return len(names)


def chosen(folder, foot_ik):
    """The one BVH of the one sample, with or without upstream's IK pass."""
    found = sorted(path for path in Path(folder).glob("sample0_repeat0_len*.bvh")
                   if path.name.endswith("_ik.bvh") == foot_ik)
    if len(found) != 1:
        raise RuntimeError(f"expected one BVH for the prompt under {Path(folder).name}, found {len(found)}")
    return found[0]


def packages(recipe):
    """What gen_t2m.py imports, at upstream's pins where it has one.

    Upstream's requirements.txt is not installed as it stands. It lists
    chumpy, whose setup.py imports pip and so cannot build (the first
    live run stopped there), and which nothing in this repository
    imports; smplx, a vector-quantisation package, and web and profiler
    packages that inference does not import either; and matplotlib
    3.1.3, which has no wheel past Python 3.8. matplotlib stays below
    3.5, where the plotting code's `ax.lines = []` stopped working."""
    def version(name):
        return py_env.pin(recipe, name, py_env.VERSION)

    return [
        f"clip @ git+https://github.com/openai/CLIP.git@{batch.commit(recipe, 'clip_code')}",
        f"numpy=={version('numpy')}", f"matplotlib=={version('matplotlib')}", f"einops=={version('einops')}",
        f"ftfy=={version('ftfy')}", f"Pillow=={version('pillow')}", f"gdown=={version('gdown')}",
        "scipy", "tqdm", "regex",
    ]


def stage_install(run, _inputs):
    recipe = run.recipe
    py_env.make_venv(recipe)
    py_env.install_torch(recipe, extra=("torchvision", "torchaudio"))
    batch.checkout("upstream", URL, batch.commit(recipe, "code"))
    # One command, so the resolver picks a scipy that fits the numpy pin.
    py_env.pip(*packages(recipe))
    found = py_env.held(recipe, py_env.measure(("torch", "clip", "numpy", "scipy", "matplotlib", "einops", "gdown")))
    py_env.importable(found, ("torch", "clip", "numpy", "scipy", "matplotlib", "einops", "gdown"))
    # gen_t2m.py is all imports and definitions above its main guard.
    found["imports"] = py_env.import_check(("gen_t2m",), cwd="upstream")
    return {"environment": found}


def stage_weights(run, _inputs):
    recipe = run.recipe
    folder = Path("upstream") / "checkpoints" / "t2m"
    # The marker for this stage names hf/ as its proof on this disk.
    Path("hf").mkdir(exist_ok=True)
    shutil.rmtree(folder, ignore_errors=True)
    archive = Path.cwd() / "weights" / "humanml3d_models.zip"
    facts = {"archive": py_env.fetch_drive(recipe, "weights_drive", archive)}
    facts["files"] = unpack(archive, folder)
    archive.unlink()
    # The same call upstream's model makes, so the file is where it looks.
    import clip
    clip.load("ViT-B/32", device="cpu", jit=False)
    return facts


def stage_generate(run, inputs):
    import numpy

    recipe = run.recipe
    # torch 1.12 refuses to start CUDA with the allocator option the
    # shared entry script sets: the second live run stopped there.
    py_env.fit_allocator(recipe)
    prompt = anim.read_prompt(inputs / "prompt.txt")
    upstream = Path("upstream").resolve()
    prompt_file = (Path.cwd() / "motion" / "prompt.txt").resolve()
    prompt_file.parent.mkdir(exist_ok=True)
    prompt_file.write_text(prompt_line(recipe, prompt), encoding="utf-8")
    made = upstream / "generation" / EXT
    shutil.rmtree(made, ignore_errors=True)
    facts = anim.run_commands([("generate", command(prompt_file))], upstream)
    foot_ik = batch.flag(recipe, "foot_ik")
    bvh = chosen(made / "animations" / "0", foot_ik)
    joints = made / "joints" / "0" / (bvh.stem + ".npy")
    report = anim.validate_bvh(anim.keep(bvh, run, "motion.bvh"))
    positions = numpy.load(anim.keep(joints, run, "motion-joints.npy"))
    if positions.ndim != 3 or positions.shape[1:] != (JOINTS, 3):
        raise ValueError(f"the joint positions are {positions.shape}, not frames x {JOINTS} x 3")
    report["joints"] = anim.validate_arrays(
        run.path("motion-joints.npy"), [("positions", positions.shape, bool(numpy.isfinite(positions).all()))], JOINTS)
    if report["joints"]["motion"]["frames"] != report["motion"]["frames"]:
        raise ValueError("the BVH and the joint positions disagree on the frame count")
    report["motion"].update(fps=FPS, foot_ik=foot_ik, skeleton="HumanML3D, 22 joints")
    anim.report(run, report)
    return facts


SCRIPT = anim.Script(
    __file__, __doc__,
    {"gpu": py_env.stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="motion.bvh", needs=needs, check=check, python=py_env.python_for,
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

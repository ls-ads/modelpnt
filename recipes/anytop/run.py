"""AnyTop: a rigged GLB to the same GLB with a generated motion on its
skeleton, by upstream's two commands.

modelpnt starts this on a rented GPU as a batch recipe. Every pin comes
from recipe.ini through the run's job file. Stages:

    gpu       the card and its memory, from nvidia-smi
    install   the pinned Python and torch in the run's own folder (see
              py_env.py), AnyTop at its pinned commit, the packages of
              upstream's environment.yaml at upstream's own versions, and
              the BVH library upstream installs from GitHub, at a commit
    weights   the five pinned checkpoints, upstream's file of the
              skeletons they were trained on, and T5-base, each checked
    generate  the rig's skeleton written as BVH files (rig_motion.py),
              named and oriented from its shape (skeleton_names.py), then
                python -m utils.process_new_skeleton   BVH -> cond.npy
                python -m sample.generate              cond.npy -> BVH
              then the generated BVH is put on the input GLB's joints as
              a glTF animation, read back, measured and drawn
    result    result.json

AnyTop takes no text. What it is given is the skeleton: its joints, their
names, how they connect and how the creature stands. The motion is a
sample of how such a creature moves, chosen by `seed`.
"""
from pathlib import Path
import re
import shutil
import sys

import anim
import batch
import py_env
import stages

URL = "https://github.com/anytop2025/anytop.git"
MOTION = "https://github.com/inbar-2344/Motion.git"
# Upstream's five checkpoints, by the name of the subset each was trained on.
MODELS = {
    "all": "all_model_dataset_truebones_bs_16_latentdim_128/model000459999.pt",
    "bipeds": "bipeds_model_dataset_truebones_bs_16_latentdim_128/model000329999.pt",
    "flying": "flying_model_dataset_truebones_bs_16_latentdim_128/model000229999.pt",
    "millipeds_snakes": "millipeds_snakes_model_dataset_truebones_bs_16_latentdim_128/model000349999.pt",
    "quadropeds": "quadropeds_model_dataset_truebones_bs_16_latentdim_128/model000189999.pt",
}
SKELETONS = "dataset/truebones/zoo/truebones_processed/cond.npy"
T5_FILES = ("config.json", "spiece.model", "tokenizer.json", "model.safetensors")
# Upstream's sampler asks the hub for this name, which is an older one
# for the repository the recipe pins.
T5_ASKED = "t5-base"
# Not one of the names upstream treats specially.
NAME = "InputRig"
# What upstream's environment.yaml lists that this run must not install:
# torch and the CUDA wheels come from the pinned index, and pymel is
# Maya's Python, imported only by functions that run inside Maya.
LEFT_OUT = ("torch", "triton", "pymel")
REQUIREMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*(==|>=)[0-9][A-Za-z0-9.]*")
IMPORTS = ("sample.generate", "utils.process_new_skeleton", "BVH", "InverseKinematics")
PREVIEWS = tuple(f"preview-{number}.png" for number in (1, 2, 3, 4))


def needs(_recipe):
    return ("code", "python", "torch", "motion_code", "t5_repo", "t5")


def seconds(recipe):
    """The clip's length. Upstream's sampler stops at 9.8 seconds."""
    try:
        value = float(recipe["params"].get("seconds", "6.0"))
    except ValueError:
        value = 0.0
    if not 1.0 <= value <= 9.8:
        raise ValueError("recipe param `seconds` is 1.0 to 9.8")
    return value


def check(recipe):
    seconds(recipe)
    batch.number(recipe, "seed", 0, 2**31 - 1)
    batch.choice(recipe, "model", ("auto", *MODELS))
    batch.choice(recipe, "names", ("auto", "keep", "label"))
    batch.choice(recipe, "front", ("auto", "+x", "-x", "+z", "-z"))
    py_env.pin(recipe, "torch_index", py_env.URL)
    for name in (*(f"model_{model}_sha256" for model in MODELS), "skeletons_sha256", "t5_sha256"):
        py_env.digest_pin(recipe, name)


def packages(environment):
    """The pip packages of upstream's environment.yaml, at its versions."""
    lines = Path(environment).read_text(encoding="utf-8").split("- pip:", 1)[-1].splitlines()
    wanted = [line.strip()[2:].strip() for line in lines if line.strip().startswith("- ")]
    bad = [word for word in wanted if not REQUIREMENT.fullmatch(word)]
    if bad or not wanted:
        raise ValueError(f"upstream's environment.yaml is not the list of pinned packages it was: {bad[:3]}")
    return [word for word in wanted
            if not word.startswith("nvidia-") and re.split("[=>]", word)[0] not in LEFT_OUT]


def preprocess(names, face, folder, out):
    """Upstream's command for a skeleton it has not seen. The rest pose is
    given twice: as the pose rotations are measured from, and as the one
    clip the folder must hold."""
    return [str(py_env.interpreter()), "-m", "utils.process_new_skeleton", "--object_name", NAME,
            "--bvh_dir", str(folder), "--save_dir", str(out),
            "--face_joints_names", *(names[joint] for joint in face),
            "--tpos_bvh", str(Path(folder) / "Rest_TPOS.bvh")]


def sample(recipe, model, skeleton, out):
    return [str(py_env.interpreter()), "-m", "sample.generate", "--model_path", str(model),
            "--object_type", NAME, "--num_repetitions", "1", "--cond_path", str(skeleton),
            "--output_dir", str(out), "--seed", str(batch.number(recipe, "seed", 0, 2**31 - 1)),
            "--motion_length", str(seconds(recipe))]


def stage_install(run, _inputs):
    recipe = run.recipe
    py_env.make_venv(recipe)
    py_env.install_torch(recipe)
    batch.checkout("upstream", URL, batch.commit(recipe, "code"))
    py_env.pip(*packages(Path("upstream") / "environment.yaml"))
    # Upstream's README: pip install git+https://github.com/inbar-2344/Motion.git
    py_env.pip(f"motion @ git+{MOTION}@{batch.commit(recipe, 'motion_code')}", options=["--no-deps"])
    modules = ("torch", "numpy", "scipy", "transformers", "matplotlib", "moviepy")
    found = py_env.held(recipe, py_env.measure(modules))
    py_env.importable(found, modules)
    found["imports"] = py_env.import_check(IMPORTS, cwd="upstream")
    return {"environment": found}


def stage_weights(run, _inputs):
    recipe = run.recipe
    files = [f"checkpoints/{path}" for path in MODELS.values()]
    settings = [f"checkpoints/{Path(path).parent.as_posix()}/args.json" for path in MODELS.values()]
    folder = Path(batch.fetch_snapshot(recipe["checkpoint"], recipe["revision"],
                                       patterns=[*files, *settings, SKELETONS]))
    facts = {name: py_env.check_digest(recipe, f"model_{name}_sha256", folder / "checkpoints" / path)
             for name, path in MODELS.items()}
    facts["skeletons"] = py_env.check_digest(recipe, "skeletons_sha256", folder / SKELETONS)
    repo, revision = batch.pin(recipe, "t5_repo"), batch.commit(recipe, "t5")
    t5 = Path(batch.fetch_snapshot(repo, revision, patterns=list(T5_FILES)))
    facts["t5"] = py_env.check_digest(recipe, "t5_sha256", t5 / "model.safetensors")
    alias = batch.hub() / f"models--{T5_ASKED}"
    if not alias.exists():
        alias.symlink_to(batch.snapshot_folder(repo, revision).parent.parent.name, target_is_directory=True)
    return facts


def trained_on(model):
    """The skeletons upstream trained a checkpoint on, and its frame rate,
    from upstream's own table."""
    sys.path.insert(0, str(Path("upstream").resolve()))
    try:
        from data_loaders.truebones.truebones_utils import param_utils
    finally:
        sys.path.pop(0)
    return list(param_utils.OBJECT_SUBSETS_DICT[model]), int(param_utils.FPS)


def stage_generate(run, inputs):
    import numpy

    import rig_motion
    import skeleton_names

    recipe = run.recipe
    source = (inputs / "rigged.glb").resolve()
    if not stages.glb_header(source):
        raise ValueError("rigged.glb is not a complete GLB file")
    rig = rig_motion.Rig(*rig_motion.read_glb(source))
    told = skeleton_names.describe(rig.names, rig.parents, rig.positions, front=batch.choice(
        recipe, "front", ("auto", "+x", "-x", "+z", "-z")), mode=batch.choice(recipe, "names", ("auto", "keep", "label")))
    model = batch.choice(recipe, "model", ("auto", *MODELS))
    picked = skeleton_names.model_for(len(told["legs"])) if model == "auto" else model
    subset, fps = trained_on(picked)

    work = (Path.cwd() / "motion").resolve()
    shutil.rmtree(work, ignore_errors=True)
    clips = work / "bvh"
    clips.mkdir(parents=True)
    for clip in ("Rest_TPOS.bvh", "Stand.bvh"):
        rig_motion.write_rest_bvh(clips / clip, told["names"], rig.parents, rig.offsets(), fps=fps)
    upstream = Path("upstream").resolve()
    snapshot = batch.snapshot_folder(recipe["checkpoint"], recipe["revision"])
    measured = work / "skeleton" / "cond.npy"
    facts = anim.run_commands(
        [("preprocess", preprocess(told["names"], told["face_joints"], clips, measured.parent), measured)], upstream)

    # Upstream's own files, hashed again before numpy unpickles them.
    py_env.check_digest(recipe, "skeletons_sha256", snapshot / SKELETONS)
    py_env.check_digest(recipe, f"model_{picked}_sha256", snapshot / "checkpoints" / MODELS[picked])
    skeleton = numpy.load(measured, allow_pickle=True).item()
    spread = rig_motion.borrowed_spread(numpy.load(snapshot / SKELETONS, allow_pickle=True).item(), subset)
    lent = rig_motion.lend_statistics(skeleton[NAME], spread)
    numpy.save(work / "cond.npy", skeleton)

    made = work / "made"
    bvh = made / f"{NAME}_rep_0_#0.bvh"
    sampled = anim.run_commands(
        [("sample", sample(recipe, snapshot / "checkpoints" / MODELS[picked], work / "cond.npy", made), bvh)], upstream)
    facts["timings"].update(sampled["timings"])
    peaks = [value for value in (facts["peak_vram_bytes"], sampled["peak_vram_bytes"]) if value is not None]
    facts["peak_vram_bytes"] = max(peaks) if peaks else None

    rotations, positions, placed = rig_motion.retarget(rig, told["names"], bvh)
    made_offsets = rig_motion.read_bvh(bvh)[2]
    stretch = rig_motion.raw_stretch(numpy.load(bvh.with_suffix(".npy")), rig.parents, made_offsets)
    target = run.path("animated.glb")
    rig_motion.animate(source, target, rig, rotations, positions, fps)
    report = anim.validate_rig(target)
    report["animation"] = rig_motion.read_animation(target)
    report["motion"] = rig_motion.measure(rig, rotations, positions, told["legs"], fps)
    report["mesh_and_skin_kept"] = rig_motion.read_glb(target)[1][:len(rig.binary)] == rig.binary
    report["skeleton"] = {
        "joints": len(rig.parents), "legs": len(told["legs"]), "names_from": told["names_from"],
        "facing_from": told["facing_from"], "forward": told["forward"],
        "face_joints": [rig.names[joint] for joint in told["face_joints"]],
        "named": dict(zip(rig.names, told["names"])),
    }
    report["model"] = {
        "checkpoint": picked, "chosen": "by the number of legs" if model == "auto" else "by the recipe",
        "conditioning": "the skeleton only: AnyTop takes no text prompt",
        "statistics": "the mean is the rest pose; the spreads are the median of those upstream published for the "
                      f"{spread['skeletons']} skeletons this checkpoint was trained on, because a rig has no motions "
                      "of its own to measure",
        "borrowed_spread": spread, "foot_joints": lent["foot_joints"],
        # Upstream turns positions into rotations by inverse kinematics; this is what it had to absorb.
        "raw_bone_stretch": stretch,
        "placement": {"scale": round(placed["scale"], 6), "worst_bone_misfit": round(placed["misfit"], 6)},
    }
    anim.keep(bvh, run, "motion.bvh")
    video = bvh.with_suffix(".mp4")
    if video.is_file():
        anim.keep(video, run, "motion.mp4")
    try:
        report["previews"] = rig_motion.draw_previews(
            rig, rotations, positions, told["forward"], [run.path(name) for name in PREVIEWS], fps)
    except Exception as error:  # a drawing is for a person to look at, never a reason to lose the motion
        report["previews"] = {"skipped": f"{type(error).__name__}: {str(error)[:200]}"}
    anim.report(run, report)
    return facts


SCRIPT = anim.Script(
    __file__, __doc__,
    {"gpu": py_env.stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="animated.glb", needs=needs, check=check, python=py_env.python_for,
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

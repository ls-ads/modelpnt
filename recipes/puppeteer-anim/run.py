"""Puppeteer's animation stage: a rigged GLB and a video of it moving, to
the same GLB with a skeleton animation.

modelpnt starts this on a rented GPU as a batch recipe. Every pin comes
from recipe.ini through the run's job file. Stages:

    gpu       the card and its memory, from nvidia-smi
    install   the pinned Python and torch in the run's own folder (see
              py_env.py), Puppeteer at its pinned commit with the three
              submodules its animation folder imports, PyTorch3D's wheel
    weights   CoTracker3 and Video-Depth-Anything-Large from Hugging Face
              and ptlflow's DPFlow checkpoint, each held to a SHA-256,
              put where upstream's code looks for them
    generate  rigged.glb -> objs/mesh.obj and objs/rig.txt (rig_glb.py)
              ffmpeg -i input.mp4 -vf fps=10 imgs/frame_%04d.png
              python utils/save_flow.py --input_path .. --seq_name clip
              python optimization.py --iter 200 --img_size 960 ...
              then upstream's rotations are written onto the input GLB
              as an animation, and the result is read back and played
    result    result.json

Upstream's three commands are its README's, run in its `animation`
folder. What is this recipe's own is on either side of them: the GLB is
turned into the OBJ and RigNet text upstream reads, and the motion
upstream leaves as tensors is turned into a glTF animation.
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import anim
import batch
import py_env
import stages

URL = "https://github.com/Seed3D/Puppeteer.git"
# Only what the animation folder imports. The other two submodules are
# for rigging, and one of them is GPL code this run has no use for.
SUBMODULES = {
    "cotracker_code": "animation/third_partys/co_tracker",
    "depth_code": "animation/third_partys/Video_Depth_Anything",
    "flow_code": "animation/third_partys/ptlflow",
}
COTRACKER = "scaled_offline.pth"
DEPTH = "video_depth_anything_vitl.pth"
VIEWS = ("front", "back", "left", "right", "front_left", "front_right", "back_left", "back_right")
SEQUENCE, SAVE = "clip", "out"
# Upstream optimises every frame at once and its tracker looks at a
# window of 60; its own examples are 51 frames.
MOST_FRAMES = 60
PREVIEWS = 4
# What OpenCV loads from the system: the image's Python has its own.
LIBRARIES = ("libGL.so.1", "libglib-2.0.so.0", "libgomp.so.1", "libSM.so.6", "libXext.so.6", "libXrender.so.1")
# The files upstream's commands run, imported as they will be, and what
# this recipe's own conversion imports.
IMPORTS = ("optimization", "utils.save_flow", "pytorch3d.renderer", "igl", "xformers.ops", "fast_simplification",
           "scipy.spatial")


def needs(_recipe):
    return ("code", "cotracker_code", "depth_code", "flow_code", "python", "torch", "torchvision", "numpy", "opencv",
            "libigl", "einops", "lightning", "imageio", "imageio_ffmpeg", "fast_simplification", "setuptools", "xformers",
            "cotracker_repo", "cotracker", "depth_repo", "depth")


def check(recipe):
    batch.choice(recipe, "view", VIEWS)
    batch.number(recipe, "iterations", 1, 2000)
    batch.number(recipe, "image_size", 256, 1024)
    batch.number(recipe, "fps", 1, 30)
    batch.number(recipe, "proxy_faces", 500, 20000)
    for name in ("torch_index", "pytorch3d_wheel", "flow_weights"):
        py_env.pin(recipe, name, py_env.URL)
    for name in ("cotracker_sha256", "depth_sha256", "pytorch3d_wheel_sha256", "flow_weights_sha256"):
        py_env.digest_pin(recipe, name)


def other_views(view):
    """Three more cameras to render the result from. Upstream's last step
    indexes exactly three and fails with fewer."""
    return [name for name in VIEWS if name != view][:3]


def frames_command(recipe, video, folder):
    """Upstream's README command, with the frames brought to the size the
    optimiser renders at: it compares the two pixel for pixel."""
    size = batch.number(recipe, "image_size", 256, 1024)
    return ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video),
            "-vf", f"fps={batch.number(recipe, 'fps', 1, 30)},scale={size}:{size}:flags=area",
            str(Path(folder) / "frame_%04d.png")]


def flow_command(data, checkpoint):
    return [str(py_env.interpreter()), "utils/save_flow.py", "--input_path", str(data), "--seq_name", SEQUENCE,
            "--checkpoint", str(checkpoint)]


def optimise_command(recipe, data, results):
    view = batch.choice(recipe, "view", VIEWS)
    return [str(py_env.interpreter()), "optimization.py", "--save_path", str(results), "--input_path", str(data),
            "--seq_name", SEQUENCE, "--save_name", SAVE,
            "--iter", str(batch.number(recipe, "iterations", 1, 2000)),
            "--img_size", str(batch.number(recipe, "image_size", 256, 1024)),
            "--main_renderer", view, "--additional_renderers", ",".join(other_views(view))]


def packages(recipe):
    """What the animation folder and its three submodules import. Upstream's
    requirements.txt is for all of Puppeteer and is not installed as it
    stands: most of it (flash-attn aside, mesh2sdf, tetgen, pymeshlab,
    transformers, boto3) is for the rigging half. The bounds on the second
    line are ptlflow's own, from its pyproject at the pinned commit."""
    def at(package, name):
        return f"{package}=={py_env.pin(recipe, name)}"

    return [
        at("opencv-python", "opencv"), at("libigl", "libigl"), at("einops", "einops"),
        f"lightning[pytorch-extra]=={py_env.pin(recipe, 'lightning', py_env.VERSION)}",
        at("imageio", "imageio"), at("imageio-ffmpeg", "imageio_ffmpeg"),
        at("fast-simplification", "fast_simplification"), at("setuptools", "setuptools"),
        "h5py<3.13", "kaleido<0.3", "loguru<0.8", "pandas<2.3", "plotly<5.25", "pypng==0.20220715.0",
        "scipy<1.15", "tabulate<0.10", "tensorboard<2.19", "timm<1.1",
        "jsonargparse", "requests", "matplotlib", "pillow", "tqdm", "easydict", "huggingface_hub", "fvcore", "iopath",
    ]


def checkout(recipe, call=subprocess.check_call, output=subprocess.check_output):
    """Upstream at its pinned commit with the animation submodules only,
    each held to the commit the recipe names."""
    revision = batch.commit(recipe, "code")
    if not Path("upstream", ".git").is_dir():
        call(["git", "init", "upstream"])
    git = ["git", "-C", "upstream"]
    call(git + ["fetch", "--depth=1", URL, revision])
    call(git + ["checkout", "--detach", revision])
    call(git + ["submodule", "update", "--init", "--depth=1", *SUBMODULES.values()])
    for name, path in SUBMODULES.items():
        found = output(["git", "-C", str(Path("upstream") / path), "rev-parse", "HEAD"]).decode().strip()
        if found != batch.commit(recipe, name):
            raise RuntimeError(f"upstream's {path} is at {found}, and the recipe pins {recipe['pins'][name]}")


def link_ffmpeg(output=subprocess.check_output):
    """Upstream calls plain `ffmpeg`. The one imageio-ffmpeg ships is put
    beside the environment's python, so no system package is needed."""
    found = output([str(py_env.interpreter()), "-c", "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"])
    target = py_env.interpreter().parent / "ffmpeg"
    target.unlink(missing_ok=True)
    target.symlink_to(found.decode().strip().splitlines()[-1])
    return str(target)


def expose_upstream():
    """Two folders upstream's files expect to import from, by name.

    `python utils/save_flow.py`, as upstream's README runs it, puts
    `utils/` first on the path, and the file then imports `third_partys`
    from the folder above: a live run stopped there. And ptlflow's own
    files import each other as `ptlflow`, a top-level package, which
    upstream's requirements.txt answers with whatever PyPI has that day;
    here the name is the pinned submodule itself."""
    animation = (Path("upstream") / "animation").resolve()
    flow = (Path("upstream") / SUBMODULES["flow_code"]).resolve()
    os.environ["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(animation), str(flow), os.environ.get("PYTHONPATH", "")]))


def stage_install(run, _inputs):
    recipe = run.recipe
    system = py_env.system_libraries(LIBRARIES)
    py_env.make_venv(recipe)
    py_env.install_torch(recipe, extra=("torchvision",))
    py_env.constrain(recipe, {"numpy": "numpy"})
    checkout(recipe)
    wheel, digest = py_env.fetch_url(recipe, "pytorch3d_wheel", Path.cwd() / "wheels")
    # One command, so the resolver settles everything against the torch
    # and numpy that are held.
    py_env.pip(str(wheel), *packages(recipe))
    # The build for this torch's CUDA, which PyPI's wheel of the same
    # version is not; alone and without dependencies, so it brings no torch.
    py_env.pip(f"xformers=={py_env.pin(recipe, 'xformers', py_env.VERSION)}",
               options=["--no-deps", "--index-url", py_env.pin(recipe, "torch_index", py_env.URL)])
    link_ffmpeg()
    names = ("torch", "torchvision", "pytorch3d", "xformers", "numpy", "cv2", "igl", "lightning", "timm", "scipy",
             "imageio")
    found = py_env.held(recipe, py_env.measure(names))
    py_env.importable(found, names)
    expose_upstream()
    found["imports"] = py_env.import_check(IMPORTS, cwd=str(Path("upstream") / "animation"))
    found.update(pytorch3d_wheel=digest, system_libraries=system)
    return {"environment": found}


def place(source, target):
    """A checkpoint where upstream's code opens it, by link."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)
    target.symlink_to(Path(source).resolve())


def stage_weights(run, _inputs):
    recipe = run.recipe
    third = Path("upstream") / "animation" / "third_partys"
    tracker = Path(batch.fetch_snapshot(batch.pin(recipe, "cotracker_repo"), batch.commit(recipe, "cotracker"),
                                        patterns=[COTRACKER])) / COTRACKER
    depth = Path(batch.fetch_snapshot(batch.pin(recipe, "depth_repo"), batch.commit(recipe, "depth"),
                                      patterns=[DEPTH])) / DEPTH
    facts = {"cotracker": py_env.check_digest(recipe, "cotracker_sha256", tracker),
             "depth": py_env.check_digest(recipe, "depth_sha256", depth)}
    place(tracker, third / "co_tracker" / "ckpt" / COTRACKER)
    place(depth, third / "Video_Depth_Anything" / "ckpt" / DEPTH)
    # Under hf/, the folder this stage's marker names as its proof.
    _path, facts["flow"] = py_env.fetch_url(recipe, "flow_weights", Path.cwd() / "hf" / "flow")
    return facts


def square(video):
    """The video's frame size, from its first frame. Upstream's cameras
    are square, and a stretched frame would be fitted as if it were not."""
    from PIL import Image

    probe = Path.cwd() / "anim" / "probe.png"
    subprocess.check_call(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-frames:v", "1", str(probe)])
    with Image.open(probe) as image:
        width, height = image.size
    if width != height:
        raise ValueError(f"video.mp4 is {width}x{height}: the video must be square, as upstream's cameras are")
    return width


def merged(*runs):
    """Several `anim.run_commands` results as one."""
    peaks = [facts["peak_vram_bytes"] for facts in runs if facts["peak_vram_bytes"] is not None]
    timings = {}
    for facts in runs:
        timings.update(facts["timings"])
    return {"peak_vram_bytes": max(peaks) if peaks else None, "peak_vram_source": runs[-1]["peak_vram_source"],
            "timings": timings, "gpu": runs[-1]["gpu"]}


def previews(run, rendered, view, frames):
    """A few of upstream's own renders of the result, spread over the
    clip, so a person can see the motion without opening the GLB."""
    kept = []
    for slot in range(PREVIEWS):
        frame = round(slot * (frames - 1) / (PREVIEWS - 1))
        source = Path(rendered) / f"{view}_frame_{frame:04d}.png"
        if source.is_file():
            shutil.copyfile(source, run.path(f"preview-{slot}.png"))
            kept.append({"file": f"preview-{slot}.png", "frame": frame})
    return kept


def stage_generate(run, inputs):
    import torch

    import rig_glb

    recipe = run.recipe
    view, fps = batch.choice(recipe, "view", VIEWS), batch.number(recipe, "fps", 1, 30)
    source = (inputs / "rigged.glb").resolve()
    if not stages.glb_header(source):
        raise ValueError("rigged.glb is not a complete GLB file")
    py_env.use_environment()
    expose_upstream()
    upstream = (Path("upstream") / "animation").resolve()
    data, results = (Path.cwd() / "anim" / "inputs").resolve(), (Path.cwd() / "anim" / "results").resolve()
    shutil.rmtree(data.parent, ignore_errors=True)
    sequence = data / SEQUENCE
    (sequence / "imgs").mkdir(parents=True)

    # The rig, as upstream reads one.
    rig = rig_glb.load_rig(source)
    mesh = rig_glb.proxy(rig, rig_glb.vertex_colours(rig), batch.number(recipe, "proxy_faces", 500, 20000))
    space = rig_glb.write_inputs(sequence / "objs", rig, mesh)

    # The video, as upstream reads one. input.mp4 is where its last step
    # looks for the original to set beside the result.
    video = sequence / "input.mp4"
    shutil.copyfile(inputs / "video.mp4", video)
    width = square(video)
    cut = anim.run_commands([("frames", frames_command(recipe, video, sequence / "imgs"),
                              sequence / "imgs" / "frame_0001.png")], upstream)
    frames = len(list((sequence / "imgs").glob("frame_*.png")))
    if not 2 <= frames <= MOST_FRAMES:
        raise ValueError(f"video.mp4 gives {frames} frames at {fps} a second; this recipe takes 2 to {MOST_FRAMES}")

    raw = results / SEQUENCE / SAVE / "raw"
    for name in ("flow", "flow_vis"):
        (sequence / name).mkdir(exist_ok=True)
    flow_weights = Path.cwd() / "hf" / "flow" / py_env.file_name(recipe, "flow_weights")
    fitted = anim.run_commands([
        ("flow", flow_command(data, flow_weights), sequence / "flow" / "flow_0000.flo"),
        ("optimise", optimise_command(recipe, data, results), raw / "local_quats.pt"),
    ], upstream)

    # Upstream's motion, onto the caller's own GLB.
    motion = [torch.load(raw / name, map_location="cpu").detach().numpy()
              for name in ("local_quats.pt", "root_quats.pt", "root_pos.pt")]
    if motion[0].shape[0] != frames:
        raise ValueError(f"upstream fitted {motion[0].shape[0]} poses to {frames} frames")
    globals_ = rig_glb.motion_globals(rig, space["centre"], space["scale"], *motion)
    target = run.path("animated.glb")
    rig_glb.animate(source, target, rig, globals_, fps)
    report = anim.validate_rig(target)
    report["animation"] = rig_glb.read_animation(target)
    report["optimisation"] = {
        "view": view, "iterations": batch.number(recipe, "iterations", 1, 2000),
        "image_size": batch.number(recipe, "image_size", 256, 1024), "video_size": width, "video_frames": frames,
        "source_vertices": len(rig["positions"]), "source_faces": len(rig["faces"]),
        "proxy_vertices": space["proxy_vertices"], "proxy_faces": space["proxy_faces"],
        "note": "the optimiser saw the proxy; the animation is written onto the input GLB, whose mesh is unchanged",
    }
    report["previews"] = {"frames": previews(run, raw, view, frames),
                          "note": "upstream's own renders of the proxy mesh in the fitted poses, from `view`"}
    anim.report(run, report)
    return merged(cut, fitted)


SCRIPT = anim.Script(
    __file__, __doc__,
    {"gpu": py_env.stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="animated.glb", needs=needs, check=check, python=py_env.python_for,
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

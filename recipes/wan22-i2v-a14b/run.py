"""Wan 2.2 I2V-A14B: a first-frame image and a line of text to a short
video, by upstream's own generate.py with its offload options.

modelpnt starts this on a rented GPU as a batch recipe. Every pin comes
from recipe.ini through the run's job file. Stages:

    gpu       the card and its memory, from nvidia-smi
    install   the pinned Python and torch in the run's own folder (see
              py_env.py), Wan2.2 at its pinned commit, the official
              flash-attn wheel held to its SHA-256, and what `import wan`
              needs
    weights   Wan-AI/Wan2.2-I2V-A14B at its pinned revision: both experts,
              the text encoder and the VAE, every large file held to the
              SHA-256 Hugging Face lists for it
    generate  python generate.py --task i2v-A14B --size 480*832
              --ckpt_dir CKPT --offload_model True --convert_model_dtype
              --image first-frame.png --prompt ... --save_file clip.mp4
              then the clip is read back frame by frame, measured as a
              driving clip for puppeteer-anim, and resampled to at most
              60 frames at 10 a second
    result    result.json

The command is upstream's README command for one GPU, started through
wan_driver.py so the prompt comes from a file and the seed, times and
peak memory are recorded. For image to video upstream's `--size` is an
area: the frame keeps the input image's shape, so a square image gives a
square video (624 pixels at 480P).
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys

import anim
import batch
import py_env
import stages

URL = "https://github.com/Wan-Video/Wan2.2.git"
TASK = "i2v-A14B"
# Upstream's SUPPORTED_SIZES for this task, as width*height areas. Its
# table of measured peaks gives 41.0 GB for 480P and 59.7 GB for 720P.
SIZES = ("480*832", "832*480", "1280*720", "720*1280")
LARGE, LARGE_VRAM_GB = ("1280*720", "720*1280"), 60
# Each pinned digest and the file it is for, inside the snapshot.
WEIGHTS = {
    "vae_sha256": "Wan2.1_VAE.pth",
    "t5_sha256": "models_t5_umt5-xxl-enc-bf16.pth",
    "t5_spiece_sha256": "google/umt5-xxl/spiece.model",
    "t5_tokenizer_sha256": "google/umt5-xxl/tokenizer.json",
    **{f"{expert}_{part}_sha256": f"{expert}_noise_model/diffusion_pytorch_model-0000{part}-of-00006.safetensors"
       for expert in ("high", "low") for part in range(1, 7)},
}
# What is fetched: the files above and the small configuration files
# beside them, which the revision alone pins. Not the card's pictures.
PATTERNS = ["Wan2.1_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth", "google/umt5-xxl/*", "high_noise_model/*",
            "low_noise_model/*"]
# puppeteer-anim reads at most 60 poses at 10 a second.
DRIVING_FPS, DRIVING_FRAMES = 10, 60
# Upstream's `sample_fps` for this model, which generate.py writes the file at.
FPS = 16
PREVIEWS = 4
# Upstream draws its own seed up to sys.maxsize, so one it drew can be
# asked for again.
SEED_MOST = 2**63 - 1
# What OpenCV and decord load from the system: `import wan` imports both.
LIBRARIES = ("libGL.so.1", "libglib-2.0.so.0", "libgomp.so.1")
# Upstream's entry file and its package, imported as the command will,
# and the attention kernel its model calls without a fallback.
IMPORTS = ("generate", "wan", "flash_attn")
PINNED = {"diffusers": "diffusers", "transformers": "transformers", "tokenizers": "tokenizers",
          "accelerate": "accelerate", "peft": "peft", "numpy": "numpy", "opencv-python": "opencv",
          "imageio": "imageio", "imageio-ffmpeg": "imageio_ffmpeg", "huggingface_hub": "huggingface_hub",
          "decord": "decord", "librosa": "librosa", "einops": "einops", "easydict": "easydict", "ftfy": "ftfy",
          "dashscope": "dashscope"}


def needs(_recipe):
    return ("code", "python", "torch", "torchvision", "flash_attn", *PINNED.values())


def decimal(recipe, name, low, high):
    """A param that is a number with a fraction, such as a guidance scale."""
    try:
        value = float(recipe["params"][name])
    except ValueError:
        raise ValueError(f"recipe param `{name}` is a number from {low} to {high}") from None
    if not low <= value <= high:
        raise ValueError(f"recipe param `{name}` is a number from {low} to {high}")
    return value


def frame_count(recipe):
    """Upstream's VAE packs four frames into one after the first."""
    frames = batch.number(recipe, "frames", 5, 81)
    if frames % 4 != 1:
        raise ValueError("recipe param `frames` is 4n+1, as upstream's --frame_num must be: 81, 49, 33, ...")
    return frames


def check(recipe):
    batch.choice(recipe, "size", SIZES)
    frame_count(recipe)
    batch.number(recipe, "steps", 1, 100)
    batch.number(recipe, "seed", -1, SEED_MOST)
    decimal(recipe, "guidance", 1.0, 20.0)
    decimal(recipe, "shift", 1.0, 20.0)
    for name in ("torch_index", "flash_attn_wheel"):
        py_env.pin(recipe, name, py_env.URL)
    for name in ("flash_attn_wheel_sha256", *WEIGHTS):
        py_env.digest_pin(recipe, name)


def command(recipe, facts, prompt, checkpoints, image, target):
    """Upstream's single-GPU README command for this task, with every
    sampling choice stated instead of left to its defaults. The first two
    paths are wan_driver.py's own; the rest is generate.py's."""
    driver = Path(__file__).resolve().parent / "wan_driver.py"
    return [str(py_env.interpreter()), str(driver), str(facts), str(prompt),
            "--task", TASK, "--size", batch.choice(recipe, "size", SIZES), "--ckpt_dir", str(checkpoints),
            "--offload_model", "True", "--convert_model_dtype", "--image", str(image),
            "--frame_num", str(frame_count(recipe)),
            "--sample_steps", str(batch.number(recipe, "steps", 1, 100)),
            "--sample_shift", str(decimal(recipe, "shift", 1.0, 20.0)),
            "--sample_guide_scale", str(decimal(recipe, "guidance", 1.0, 20.0)),
            "--base_seed", str(batch.number(recipe, "seed", -1, SEED_MOST)),
            "--save_file", str(target)]


def packages(recipe):
    """What `python generate.py` imports for this task. Upstream's
    requirements.txt gives lower bounds only and names flash_attn, which
    pip would compile; `import wan` also imports the speech and animate
    pipelines, whose own requirement files (SAM 2, whisper, onnxruntime)
    this task has no use for. So the list is this recipe's, pinned."""
    held = [f"{package}=={py_env.pin(recipe, name)}" for package, name in PINNED.items()]
    return [*held, "scipy", "regex", "safetensors", "sentencepiece", "protobuf", "pillow", "tqdm"]


def link_ffmpeg(output=subprocess.check_output):
    """The ffmpeg imageio-ffmpeg ships, beside the environment's python,
    so reading the clip back needs no system package."""
    found = output([str(py_env.interpreter()), "-c", "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"])
    target = py_env.interpreter().parent / "ffmpeg"
    target.unlink(missing_ok=True)
    target.symlink_to(found.decode().strip().splitlines()[-1])
    return str(target)


def stage_install(run, _inputs):
    recipe = run.recipe
    system = py_env.system_libraries(LIBRARIES)
    py_env.make_venv(recipe)
    py_env.install_torch(recipe, extra=("torchvision",))
    # Held for every later install. OpenCV's four-part version is not one
    # `constrain` takes; its own `==` in the package list holds it.
    py_env.constrain(recipe, {package: name for package, name in PINNED.items() if name != "opencv"})
    batch.checkout("upstream", URL, batch.commit(recipe, "code"))
    wheel, digest = py_env.fetch_url(recipe, "flash_attn_wheel", Path.cwd() / "wheels")
    # One command, so the resolver settles everything against the torch
    # that is held; the wheel is the build for exactly that torch.
    py_env.pip(str(wheel), *packages(recipe))
    link_ffmpeg()
    names = ("torch", "torchvision", "flash_attn", "diffusers", "transformers", "accelerate", "peft", "numpy", "cv2",
             "imageio", "huggingface_hub")
    found = py_env.held(recipe, py_env.measure(names))
    py_env.importable(found, names)
    if found["flash_attn"] != batch.pin(recipe, "flash_attn"):
        raise RuntimeError(f"flash-attn is {found['flash_attn']}, and the recipe pins {recipe['pins']['flash_attn']}")
    found["imports"] = py_env.import_check(IMPORTS, cwd="upstream")
    found.update(flash_attn_wheel=digest, system_libraries=system)
    return {"environment": found}


def stage_weights(run, _inputs):
    recipe = run.recipe
    folder = Path(batch.fetch_snapshot(recipe["checkpoint"], recipe["revision"], patterns=PATTERNS))
    missing = [path for path in WEIGHTS.values() if not (folder / path).is_file()]
    if missing:
        raise RuntimeError(f"the snapshot does not hold {', '.join(missing)}")
    # 126 GB to hash: four files at a time, which the disk can feed.
    with ThreadPoolExecutor(max_workers=4) as pool:
        digests = list(pool.map(lambda item: py_env.check_digest(recipe, item[0], folder / item[1]), WEIGHTS.items()))
    return {"files": dict(zip(WEIGHTS.values(), digests)),
            "bytes": sum((folder / path).stat().st_size for path in WEIGHTS.values())}


def host_memory():
    """What the machine has and what this container may use, in bytes,
    or None for either where the system does not say. Upstream keeps both
    experts in host memory, so this decides a run as much as the card."""
    total = limit = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                total = int(line.split()[1]) * 1024
        text = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        limit = int(text) if text.isdigit() else None
    except (OSError, ValueError, IndexError):
        pass
    return {"total_bytes": total, "container_limit_bytes": limit}


def first_frame(source, target):
    """The input image as upstream will read it: RGB, with anything
    transparent laid on white, because upstream's own conversion turns a
    transparent background black. Returns its side; a frame that is not
    square is refused, since the video keeps the image's shape."""
    from PIL import Image

    with Image.open(source) as image:
        width, height = image.size
        if width != height:
            raise ValueError(f"source.png is {width}x{height}: this recipe makes a square clip from a square image")
        laid = Image.new("RGB", image.size, (255, 255, 255))
        laid.paste(image.convert("RGBA"), mask=image.convert("RGBA").getchannel("A"))
    laid.save(target)
    return width


def read_frames(video, folder):
    """Every frame of a video, decoded by ffmpeg, as one array."""
    import numpy as np
    from PIL import Image

    folder = Path(folder)
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    subprocess.check_call(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), str(folder / "frame_%04d.png")])
    files = sorted(folder.glob("frame_*.png"))
    if not files:
        raise RuntimeError(f"{Path(video).name} holds no frame ffmpeg can read")
    return files, np.stack([np.asarray(Image.open(path).convert("RGB")) for path in files])


def driving_command(video, target):
    """The clip as puppeteer-anim reads one: 10 frames a second, at most
    60 of them, the first frame first. Nearly lossless, since that recipe
    compares colours pixel by pixel."""
    return ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-vf", f"fps={DRIVING_FPS}",
            "-frames:v", str(DRIVING_FRAMES), "-an", "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p",
            str(target)]


def preview_slots(frames):
    """Which frames to keep as stills: the first, the last, and two between."""
    return sorted({round(slot * (frames - 1) / (PREVIEWS - 1)) for slot in range(PREVIEWS)})


def stage_generate(run, inputs):
    import numpy as np
    from PIL import Image

    import clip_fitness

    recipe = run.recipe
    size = batch.choice(recipe, "size", SIZES)
    if size in LARGE:
        py_env.gpu(LARGE_VRAM_GB)
    prompt = anim.read_prompt(inputs / "prompt.txt")
    memory = host_memory()
    # Said before the command, so a run the kernel kills still shows it.
    print(f"host memory: {memory}", flush=True)
    py_env.use_environment()
    work = (Path.cwd() / "clip").resolve()
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    image, text, facts, made = work / "first-frame.png", work / "prompt.txt", work / "driver.json", work / "clip.mp4"
    side = first_frame(inputs / "source.png", image)
    text.write_text(prompt, encoding="utf-8")
    checkpoints = batch.snapshot_folder(recipe["checkpoint"], recipe["revision"])
    ran = anim.run_commands([("generate", command(recipe, facts, text, checkpoints, image, made), made)],
                            Path("upstream").resolve())
    driver = stages.read_json(facts) or {}
    ran["timings"].update({name: driver[name] for name in ("load_s", "sample_s") if name in driver})

    video = anim.keep(made, run, "video.mp4")
    files, frames = read_frames(video, work / "frames")
    height, width = frames.shape[1:3]
    if width != height:
        raise ValueError(f"upstream wrote a {width}x{height} video from a square image")
    if len(frames) != frame_count(recipe):
        raise ValueError(f"upstream wrote {len(frames)} frames and was asked for {frame_count(recipe)}")
    driving = run.path("video-driving.mp4")
    subprocess.check_call(driving_command(video, driving))
    _files, resampled = read_frames(driving, work / "driving-frames")
    if not 2 <= len(resampled) <= DRIVING_FRAMES or resampled.shape[1:3] != (height, width):
        raise ValueError(f"the resampled clip has {len(resampled)} frames of {resampled.shape[2]}x{resampled.shape[1]}")

    kept = []
    for slot, frame in enumerate(preview_slots(len(files))):
        shutil.copyfile(files[frame], run.path(f"preview-{slot}.png"))
        kept.append({"file": f"preview-{slot}.png", "frame": frame})
    with Image.open(image) as source:
        # Upstream brings the image to the video's size by bicubic
        # interpolation; frame 0 is compared with the same.
        resized = np.asarray(source.resize((width, height), Image.BICUBIC))
    report = {
        "file": "video.mp4", "bytes": video.stat().st_size,
        "video": {"frames": len(frames), "fps": FPS, "seconds": round(len(frames) / FPS, 3), "width": width,
                  "height": height, "square": True, "requested_size": size, "input_side": side,
                  "seed": driver.get("seed"), "steps": driver.get("steps"), "shift": driver.get("shift"),
                  "guide_scale": driver.get("guide_scale"), "solver": driver.get("solver")},
        "sampling": {"load_s": driver.get("load_s"), "sample_s": driver.get("sample_s"),
                     "sample_note": "text encoding, the denoising steps and the VAE, as one call of upstream's "
                                    "WanI2V.generate",
                     "peak_vram_bytes": ran["peak_vram_bytes"], "peak_vram_source": ran["peak_vram_source"],
                     "torch_peak_allocated_bytes": driver.get("torch_peak_allocated_bytes"),
                     "torch_peak_reserved_bytes": driver.get("torch_peak_reserved_bytes"),
                     "host_peak_rss_bytes": driver.get("host_peak_rss_bytes"), "host_memory": memory,
                     "flash_attention": driver.get("flash_attention"),
                     "offload_model": driver.get("offload_model"),
                     "convert_model_dtype": driver.get("convert_model_dtype")},
        "driving_clip": {"file": "video-driving.mp4", "bytes": driving.stat().st_size, "frames": len(resampled),
                         "fps": DRIVING_FPS, "width": width, "height": height,
                         "for": "puppeteer-anim, which takes a square clip of 2 to 60 frames at 10 a second"},
        "fitness": clip_fitness.measure(frames, resized),
        "previews": kept,
    }
    anim.report(run, report)
    return ran


SCRIPT = anim.Script(
    __file__, __doc__,
    {"gpu": py_env.stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="video.mp4", needs=needs, check=check, python=py_env.python_for,
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

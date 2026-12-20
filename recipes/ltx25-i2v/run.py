"""LTX-2.5 image-to-video: one still and one line of text to a short,
square, silent clip that starts on that still.

modelpnt starts this on a rented GPU as a batch recipe. Every pin comes
from recipe.ini through the run's job file. The model is gated: its five
files are the recipe's [fetch] lines, staged in the bucket from the
person's machine, and arrive here as inputs. Nothing asks Hugging Face
for anything. Stages:

    gpu       the card and its memory, from nvidia-smi
    install   the pinned Python and torch in the run's own folder (see
              py_env.py), Lightricks/LTX-2 at its pinned commit, and its
              ltx-core and ltx-pipelines packages
    weights   every staged model file held to the SHA-256 of its [fetch]
              line
    generate  python ltx_generate.py settings.json (upstream's distilled
              pipeline: see that file), then the clip is read back,
              measured as a driving clip (clip_check.py), and written
              again at 10 frames a second for puppeteer-anim
    result    result.json

The prompt is read from prompt.txt by the generating process itself: it
is on no command line and in no result. Upstream's opt-in watermark is
not applied, and nothing here removes one: see README.md.
"""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import anim
import batch
import py_env
import stages

URL = "https://github.com/Lightricks/LTX-2.git"
# The staged files, by what upstream's pipeline takes each as. The video
# VAE is the convolutional one: upstream's default decoder is a diffusion
# model that wants its NATTEN extra on torch 2.13 and CUDA 13.2.
FILES = {
    "transformer": "ltx25/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
    "text_encoder": "ltx25/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
    "video_vae": "ltx25/ltx-2.5-video-vae-conv-bf16.safetensors",
    # Never decoded from, but upstream's pipeline will not be built
    # without its path.
    "audio_vae": "ltx25/ltx-2.5-audio-vae-bf16.safetensors",
    "upsampler": "ltx25/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
}
QUANTIZATION = ("fp8-cast", "none")
PREVIEWS = 4
# What puppeteer-anim reads: at most 60 frames at 10 a second.
DRIVING_FPS, DRIVING_FRAMES = 10, 60
IMPORTS = ("ltx_pipelines.distilled", "ltx_pipelines.utils.media_io", "av", "PIL", "numpy")
PINNED = {"transformers": "transformers", "numpy": "numpy", "av": "av", "safetensors": "safetensors",
          "accelerate": "accelerate", "einops": "einops", "scipy": "scipy", "colour-science": "colour_science",
          "openimageio": "openimageio", "pillow": "pillow"}


def needs(_recipe):
    return ("code", "python", "torch", "torchvision", "torchaudio", *PINNED.values())


def size(recipe):
    """The clip's side. Upstream's pipeline samples at half the size and
    doubles it, so it takes multiples of 64."""
    value = batch.number(recipe, "size", 256, 1280)
    if value % 64:
        raise ValueError("recipe param `size` is a multiple of 64")
    return value


def frames(recipe):
    """Upstream's causal video VAE takes 8k + 1 frames."""
    value = batch.number(recipe, "frames", 9, 241)
    if (value - 1) % 8:
        raise ValueError("recipe param `frames` is 8k + 1: 49, 97, 121, ...")
    return value


def check(recipe):
    size(recipe)
    frames(recipe)
    batch.number(recipe, "fps", 8, 60)
    batch.number(recipe, "seed", 0, 2**31 - 1)
    batch.choice(recipe, "quantization", QUANTIZATION)
    py_env.pin(recipe, "torch_index", py_env.URL)
    pinned = {item["input"] for item in recipe.get("fetch", []) if item.get("sha256")}
    missing = sorted(set(FILES.values()) - pinned)
    if missing:
        raise ValueError(f"the recipe's [fetch] section pins no SHA-256 for {', '.join(missing)}")


def settings(recipe, folder, inputs):
    """Everything ltx_generate.py is told, and nothing of the prompt but
    where its file is. The distilled pipeline's schedule is upstream's and
    fixed, eight steps and three, with no guidance: there is nothing else
    to tell it."""
    told = {role: str((Path(inputs) / name).resolve()) for role, name in FILES.items()}
    told.update(
        image=str(folder / "first-frame.png"), prompt_file=str(folder / "prompt.txt"),
        output=str(folder / "raw.mp4"), report=str(folder / "report.json"),
        seed=batch.number(recipe, "seed", 0, 2**31 - 1), size=size(recipe), frames=frames(recipe),
        fps=batch.number(recipe, "fps", 8, 60), quantization=batch.choice(recipe, "quantization", QUANTIZATION))
    return told


def packages(recipe):
    """Upstream's two packages from the checkout, with what they import
    held at the recipe's pins: upstream ships no lock file for this torch."""
    return ["./packages/ltx-core", "./packages/ltx-pipelines",
            *[f"{package}=={py_env.pin(recipe, name)}" for package, name in PINNED.items()]]


def stage_install(run, _inputs):
    recipe = run.recipe
    py_env.make_venv(recipe)
    py_env.install_torch(recipe, extra=("torchvision", "torchaudio"))
    batch.checkout("upstream", URL, batch.commit(recipe, "code"))
    py_env.pip(*packages(recipe), cwd="upstream")
    names = ("torch", "torchvision", "torchaudio", "transformers", "numpy", "av", "safetensors", "PIL")
    found = py_env.held(recipe, py_env.measure(names), names=("python", "torch", "transformers", "numpy"))
    py_env.importable(found, names)
    found["imports"] = py_env.import_check(IMPORTS)
    return {"environment": found}


def stage_weights(run, inputs):
    """What arrived is what the recipe pins, whoever staged it."""
    stages.check_fetched(run.recipe, inputs, needed=tuple(FILES.values()))
    return {"files": {name: {"bytes": (Path(inputs) / name).stat().st_size, "pinned": True}
                      for name in FILES.values()}}


def first_frame(source, target, side):
    """The caller's image as the model is given it: square, on white, at
    the clip's size. A picture that is not square is refused, because
    upstream would crop it and the clip would no longer start on it."""
    from PIL import Image

    with Image.open(source) as image:
        if image.format != "PNG":
            raise ValueError("source.png must be a PNG")
        if image.width != image.height:
            raise ValueError(f"source.png is {image.width}x{image.height}: the image must be square")
        image = image.convert("RGBA")
        flat = Image.new("RGBA", image.size, (255, 255, 255, 255))
        flat.alpha_composite(image)
        flat = flat.convert("RGB").resize((side, side), Image.LANCZOS)
    flat.save(target)
    return flat


def read_clip(path):
    """Every frame of a clip as RGB arrays, its frame rate, and how many
    audio streams the file has."""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        rate = float(stream.average_rate)
        pictures = [frame.to_ndarray(format="rgb24") for frame in container.decode(stream)]
        return pictures, rate, len(container.streams.audio), stream.codec_context.name


def write_clip(path, pictures, rate):
    """Frames as a silent H.264 clip. The source's metadata is not there
    to carry: upstream's writer sets none."""
    import av

    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=rate)
        stream.height, stream.width = pictures[0].shape[:2]
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "12", "preset": "medium"}
        for picture in pictures:
            for packet in stream.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def stage_generate(run, inputs):
    from PIL import Image
    import numpy

    import clip_check

    recipe = run.recipe
    # Read here only to refuse a prompt upstream could not take, before
    # the GPU is used. The generating process reads the file itself.
    anim.read_prompt(inputs / "prompt.txt")
    folder = (Path.cwd() / "ltx").resolve()
    folder.mkdir(exist_ok=True)
    side = size(recipe)
    image = first_frame(inputs / "source.png", folder / "first-frame.png", side)
    (folder / "prompt.txt").write_bytes((inputs / "prompt.txt").read_bytes())
    told = settings(recipe, folder, inputs)
    stages.write_json(folder / "settings.json", told)
    if run.job.get("session_dir"):
        # On a session the model is already loaded: the clip is one request
        # to the process the session's preparation started.
        facts, made = ask_server(serve_folder(run.job), told, run.job.get("colab_id") or "clip")
    else:
        driver = Path(__file__).with_name("ltx_generate.py")
        facts = anim.run_commands(
            [("generate", [str(py_env.interpreter()), str(driver), str(folder / "settings.json")], told["output"])],
            folder)
        made = json.loads(Path(told["report"]).read_text(encoding="utf-8"))

    # video.mp4 is upstream's file, byte for byte.
    product = anim.keep(told["output"], run, "video.mp4")
    pictures, rate, audio, codec = read_clip(product)
    if not pictures:
        raise RuntimeError("upstream wrote a clip with no frames")
    height, width = pictures[0].shape[:2]
    if width != height:
        raise RuntimeError(f"upstream wrote a {width}x{height} clip where a square one was asked for")
    if audio:
        raise RuntimeError("the clip has an audio stream, and this recipe writes none")
    reference = numpy.asarray(image if side == width else image.resize((width, height), Image.LANCZOS))
    picked = clip_check.driving_frames(len(pictures), rate, DRIVING_FPS, DRIVING_FRAMES)
    write_clip(run.path("video-driving.mp4"), [pictures[index] for index in picked], DRIVING_FPS)
    shown = []
    for slot, index in enumerate(clip_check.spread(len(pictures), PREVIEWS)):
        Image.fromarray(pictures[index]).save(run.path(f"preview-{slot}.png"))
        shown.append({"file": f"preview-{slot}.png", "frame": index})
    anim.report(run, {
        "file": product.name, "bytes": product.stat().st_size,
        "video": {"frames": len(pictures), "fps": rate, "width": width, "height": height,
                  "seconds": round(len(pictures) / rate, 3), "codec": codec, "audio_streams": audio},
        "request": {name: told[name] for name in ("seed", "size", "frames", "fps", "quantization")},
        "watermark": "none: upstream's VideoSeal marking is opt-in and was not applied",
        "sampling": {"generate_s": made["generate_s"], "diffusion_stage_s": made["sampling_s"],
                     "torch_peak_bytes": made["torch_peak_bytes"],
                     "note": "generate_s is prompt encoding, both sampling stages, decoding and H.264 encoding; "
                             "each diffusion stage's time includes loading the transformer"},
        "fitness": clip_check.fitness(pictures, reference),
        "driving": {"file": "video-driving.mp4", "frames": len(picked), "fps": DRIVING_FPS, "width": width,
                    "height": height, "source_frames": [picked[0], picked[-1]],
                    "note": "every frame nearest a tenth of a second, from frame 0, for puppeteer-anim"},
        "previews": shown,
    })
    return facts


# --- a RunPod session: the model loaded once -------------------------------

def serve_folder(job):
    return Path(job["session_dir"]) / "serve" / "ltx25-i2v"


def alive(pid):
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError, TypeError):
        return False
    return True


def start_server(folder, model, popen=subprocess.Popen):
    """The process that builds upstream's pipeline once and keeps it, in a
    session of its own so it outlives the job that started it. Started
    again only if it is not running or holds another model."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    server = stages.read_json(folder / "server.json") or {}
    held = stages.read_json(folder / "model.json")
    if alive(server.get("pid")) and server.get("state") in ("loading", "ready") and held == model:
        return server
    stages.write_json(folder / "model.json", model)
    (folder / "stop").unlink(missing_ok=True)
    driver = Path(__file__).resolve().with_name("ltx_generate.py")
    with (folder / "serve.log").open("ab") as log:
        child = popen([str(py_env.interpreter()), str(driver), "--serve", str(folder)], stdin=subprocess.DEVNULL,
                      stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    return {"pid": child.pid, "state": "starting"}


def wait_ready(folder, clock=time.monotonic, sleep=time.sleep, limit_s=1800):
    """Until the pipeline is built, or it fails, or the process is gone."""
    folder = Path(folder)
    until = clock() + limit_s
    while clock() < until:
        server = stages.read_json(folder / "server.json") or {}
        if server.get("state") == "ready":
            return server
        if server.get("state") == "failed":
            raise RuntimeError(f"the model server could not build the pipeline: {server.get('error')}")
        if server.get("pid") and not alive(server["pid"]):
            raise RuntimeError("the model server stopped while loading: see serve/ltx25-i2v/serve.log")
        sleep(1)
    raise TimeoutError("the model server did not finish loading in time")


def model_of(told):
    return {name: told[name] for name in ("transformer", "text_encoder", "video_vae", "audio_vae", "upsampler",
                                          "quantization")}


def warm(run, inputs):
    """The session's preparation: build the pipeline now, so the first job
    finds it loaded."""
    folder = (Path.cwd() / "ltx").resolve()
    folder.mkdir(exist_ok=True)
    model = model_of(settings(run.recipe, folder, inputs))
    started = time.monotonic()
    start_server(serve_folder(run.job), model)
    server = wait_ready(serve_folder(run.job))
    return {"server": "ltx_generate.py --serve", "pid": server.get("pid"), "build_s": server.get("build_s"),
            "ready_after_s": round(time.monotonic() - started, 1)}


def ask_server(folder, told, ident, clock=time.monotonic, sleep=time.sleep):
    """One clip from the loaded pipeline: the request goes in, the answer
    comes back. The model files are the session's, so a request for the
    same model never reloads them."""
    folder = Path(folder)
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", ident):
        raise ValueError("unexpected request name")
    start_server(folder, model_of(told))
    # The work folder is the session's: an earlier job's clip is not this one.
    Path(told["output"]).unlink(missing_ok=True)
    reply = folder / "outbox" / f"{ident}.json"
    reply.unlink(missing_ok=True)
    (folder / "inbox").mkdir(parents=True, exist_ok=True)
    stages.write_json(folder / "inbox" / f"{ident}.json", told)
    started = clock()
    while not reply.is_file():
        server = stages.read_json(folder / "server.json") or {}
        if server.get("state") == "failed":
            raise RuntimeError(f"the model server could not build the pipeline: {server.get('error')}")
        if server.get("pid") and not alive(server["pid"]):
            raise RuntimeError("the model server stopped: see serve/ltx25-i2v/serve.log")
        sleep(0.5)
    answer = stages.read_json(reply) or {}
    reply.unlink(missing_ok=True)
    if not answer.get("ok"):
        raise RuntimeError(f"the model server could not make the clip: {answer.get('error')}")
    made = answer["report"]
    if not Path(told["output"]).is_file():
        raise RuntimeError("the model server answered without writing the clip")
    Path(told["report"]).write_text(json.dumps(made, indent=2), encoding="utf-8")
    facts = {"peak_vram_bytes": made.get("torch_peak_bytes"),
             "peak_vram_source": "torch.cuda.max_memory_allocated in the session's model server, for this clip",
             "timings": {"generate_s": round(clock() - started, 3)}, "gpu": made.get("gpu", ""),
             "model_loaded": True}
    return facts, made


SCRIPT = anim.Script(
    __file__, __doc__,
    {"gpu": py_env.stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="video.mp4", needs=needs, check=check, python=py_env.python_for,
    extra=lambda recipe: {"model": Path(FILES["transformer"]).name}, warm=warm,
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

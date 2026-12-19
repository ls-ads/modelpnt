"""LTX-2.3 image-to-video: one still and one line of text to a short,
square, silent clip that starts on that still.

modelpnt starts this on a rented GPU as a batch recipe. Every pin comes
from recipe.ini through the run's job file. Stages:

    gpu       the card and its memory, from nvidia-smi
    install   the pinned Python and torch in the run's own folder (see
              py_env.py), Lightricks/LTX-2 at its pinned commit, and its
              ltx-core and ltx-pipelines packages
    weights   the LTX-2.3 checkpoint the chosen pipeline reads, the x2
              latent upscaler, and the Gemma 3 text encoder as Lightricks
              publishes it, each file held to a SHA-256; then the text
              encoder is written again in bf16 (see `halve`)
    generate  python ltx_generate.py settings.json (upstream's pipeline
              classes: see that file), then the clip is read back,
              measured as a driving clip (clip_check.py), and written
              again at 10 frames a second for puppeteer-anim
    result    result.json

The prompt is read from prompt.txt by the generating process itself: it
is on no command line and in no result.
"""
import json
from pathlib import Path
import sys

import anim
import batch
import py_env
import stages

URL = "https://github.com/Lightricks/LTX-2.git"
# The checkpoint each of upstream's pipelines reads, by its digest pin.
PIPELINES = {"distilled": "distilled", "one-stage": "dev"}
FILES = {"distilled": "ltx-2.3-22b-distilled-1.1.safetensors", "dev": "ltx-2.3-22b-dev.safetensors"}
UPSAMPLER = "ltx-2.3-spatial-upscaler-x2-1.1.safetensors"
# Gemma 3 12B as the Lightricks/LTX-2 repository carries it: the language
# model's eleven shards and the tokenizer folder, not the second copy
# saved for diffusers.
GEMMA_SHARDS = 11
GEMMA_FILES = ["text_encoder/config.json", "text_encoder/generation_config.json",
               "text_encoder/model.safetensors.index.json", "text_encoder/model-*.safetensors", "tokenizer/*"]
QUANTIZATION = ("fp8-cast", "none")
# Where the weights stage leaves the text encoder in bf16, in the run's
# working folder.
HALVED = "gemma-bf16"
PREVIEWS = 4
# What puppeteer-anim reads: at most 60 frames at 10 a second.
DRIVING_FPS, DRIVING_FRAMES = 10, 60
IMPORTS = ("ltx_pipelines.distilled", "ltx_pipelines.ti2vid_one_stage", "ltx_pipelines.utils.media_io", "av", "PIL",
           "numpy")
PINNED = {"transformers": "transformers", "numpy": "numpy", "av": "av", "safetensors": "safetensors",
          "accelerate": "accelerate", "einops": "einops", "scipy": "scipy", "colour-science": "colour_science",
          "openimageio": "openimageio", "pillow": "pillow"}


def needs(_recipe):
    return ("code", "python", "torch", "torchvision", "torchaudio", *PINNED.values(), "gemma_repo", "gemma")


def pipeline(recipe):
    return batch.choice(recipe, "pipeline", tuple(PIPELINES))


def decimal(recipe, name, low, high):
    try:
        value = float(recipe["params"][name])
    except ValueError:
        raise ValueError(f"recipe param `{name}` is a number, {low} to {high}") from None
    if not low <= value <= high:
        raise ValueError(f"recipe param `{name}` is {low} to {high}")
    return value


def size(recipe):
    """The clip's side. Upstream's two-stage pipeline samples at half the
    size and doubles it, so it takes multiples of 64; one stage takes 32."""
    step = 64 if pipeline(recipe) == "distilled" else 32
    value = batch.number(recipe, "size", 256, 1280)
    if value % step:
        raise ValueError(f"recipe param `size` is a multiple of {step} for the {pipeline(recipe)} pipeline")
    return value


def frames(recipe):
    """Upstream's causal video VAE takes 8k + 1 frames."""
    value = batch.number(recipe, "frames", 9, 241)
    if (value - 1) % 8:
        raise ValueError("recipe param `frames` is 8k + 1: 49, 97, 121, ...")
    return value


def check(recipe):
    pipeline(recipe)
    size(recipe)
    frames(recipe)
    batch.number(recipe, "fps", 8, 60)
    batch.number(recipe, "seed", 0, 2**31 - 1)
    batch.number(recipe, "steps", 1, 100)
    decimal(recipe, "guidance", 1, 20)
    batch.choice(recipe, "quantization", QUANTIZATION)
    py_env.pin(recipe, "torch_index", py_env.URL)
    for name in digests():
        py_env.digest_pin(recipe, name)


def digests():
    """Every weight file's digest pin."""
    return ["distilled_sha256", "dev_sha256", "upsampler_sha256", "tokenizer_sha256",
            *[f"gemma_{shard:05d}_sha256" for shard in range(1, GEMMA_SHARDS + 1)]]


def settings(recipe, folder, weights):
    """Everything ltx_generate.py is told, and nothing of the prompt but
    where its file is. `steps` and `guidance` are upstream's own for the
    one-stage pipeline; the distilled one has a fixed schedule of 8 and 3
    steps and no guidance, so it is given neither."""
    chosen = pipeline(recipe)
    told = {
        "pipeline": chosen, "checkpoint": str(weights["checkpoint"]), "gemma_root": str(weights["gemma_root"]),
        "image": str(folder / "first-frame.png"), "prompt_file": str(folder / "prompt.txt"),
        "output": str(folder / "raw.mp4"), "report": str(folder / "report.json"),
        "seed": batch.number(recipe, "seed", 0, 2**31 - 1), "size": size(recipe), "frames": frames(recipe),
        "fps": batch.number(recipe, "fps", 8, 60), "quantization": batch.choice(recipe, "quantization", QUANTIZATION),
    }
    if chosen == "distilled":
        told["upsampler"] = str(weights["upsampler"])
    else:
        told.update(steps=batch.number(recipe, "steps", 1, 100), guidance=decimal(recipe, "guidance", 1, 20))
    return told


def packages(recipe):
    """Upstream's two packages from the checkout, with what they import
    held at the recipe's pins: upstream ships no lock file."""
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


def weight_paths(recipe):
    """Where the weights stage leaves each file, in this run's own cache."""
    model = Path(batch.snapshot_folder(recipe["checkpoint"], recipe["revision"]))
    gemma = Path(batch.snapshot_folder(batch.pin(recipe, "gemma_repo"), batch.commit(recipe, "gemma")))
    return {"checkpoint": model / FILES[PIPELINES[pipeline(recipe)]], "upsampler": model / UPSAMPLER,
            "gemma_source": gemma, "gemma_root": Path(HALVED).resolve()}


def halve(source, target):
    """The text encoder again, in bf16, as the folder upstream is given.

    Lightricks publishes these weights in float32: 49 GB. Upstream runs
    the encoder in bf16, but its loader first puts every file on the card
    as stored and converts there, and 49 GB does not fit a 48 GB card (the
    first run of this recipe ended that way). Rounding to bf16 on the
    host first is the same rounding, done where there is room. Every
    other file of the folder is copied as it is. Returns the bytes
    written."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    import shutil
    import torch

    written = 0
    for path in sorted(item for item in source.rglob("*") if item.is_file()):
        copy = target / path.relative_to(source)
        copy.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix != ".safetensors":
            shutil.copyfile(path, copy)
            continue
        tensors = {}
        with safe_open(str(path), framework="pt") as shard:
            for name in shard.keys():
                value = shard.get_tensor(name)
                tensors[name] = value.to(torch.bfloat16) if value.is_floating_point() else value
        save_file(tensors, str(copy), metadata={"format": "pt"})
        written += copy.stat().st_size
    return written


def stage_weights(run, _inputs):
    recipe = run.recipe
    variant = PIPELINES[pipeline(recipe)]
    wanted = [FILES[variant]] + ([UPSAMPLER] if variant == "distilled" else [])
    batch.fetch_snapshot(recipe["checkpoint"], recipe["revision"], patterns=wanted)
    batch.fetch_snapshot(batch.pin(recipe, "gemma_repo"), batch.commit(recipe, "gemma"), patterns=GEMMA_FILES)
    paths = weight_paths(recipe)
    facts = {"checkpoint": py_env.check_digest(recipe, f"{variant}_sha256", paths["checkpoint"])}
    if variant == "distilled":
        facts["upsampler"] = py_env.check_digest(recipe, "upsampler_sha256", paths["upsampler"])
    encoder = paths["gemma_source"] / "text_encoder"
    shards = sorted(encoder.glob("model-*.safetensors"))
    if len(shards) != GEMMA_SHARDS:
        raise RuntimeError(f"the text encoder has {len(shards)} weight files where the recipe pins {GEMMA_SHARDS}")
    for shard in shards:
        number = shard.name.split("-")[1]
        facts[f"gemma_{number}"] = py_env.check_digest(recipe, f"gemma_{number}_sha256", shard)
    facts["tokenizer"] = py_env.check_digest(recipe, "tokenizer_sha256",
                                             paths["gemma_source"] / "tokenizer" / "tokenizer.json")
    facts["text_encoder_bf16_bytes"] = halve(paths["gemma_source"], paths["gemma_root"])
    return facts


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
    told = settings(recipe, folder, weight_paths(recipe))
    stages.write_json(folder / "settings.json", told)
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
        "request": {name: told[name] for name in ("pipeline", "seed", "size", "frames", "fps", "quantization",
                                                    "steps", "guidance") if name in told},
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


SCRIPT = anim.Script(
    __file__, __doc__,
    {"gpu": py_env.stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="video.mp4", needs=needs, check=check, python=py_env.python_for,
    extra=lambda recipe: {"model": FILES[PIPELINES[pipeline(recipe)]]},
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

"""HunyuanVideo 1.5, image to video: a first frame and one line of text to
a short clip, by upstream's own generate.py.

modelpnt starts this on a rented GPU as a batch recipe. It refuses to
start until the recipe's `eligible_territory` says `confirmed`: the
licence grants nothing in the European Union, the United Kingdom or South
Korea. Every pin comes from recipe.ini through the run's job file. Stages:

    gpu       the card and its memory, from nvidia-smi
    install   the pinned Python and torch in the run's own folder (see
              py_env.py), HunyuanVideo-1.5 at its pinned commit, its
              requirements, and flash-attn from its prebuilt wheel
    weights   the chosen transformer, the VAE and the scheduler from
              tencent/HunyuanVideo-1.5; Qwen2.5-VL-7B-Instruct, byt5-small,
              Glyph-ByT5-v2 and the SigLIP image encoder; each weight file
              held to its SHA-256, laid out as checkpoints-download.md says
    generate  python drive.py --request clip/request.json, which hands the
              prompt to upstream's generate.py inside the process (see
              drive.py); then the clip is measured as a driving video and
              cut down to what puppeteer-anim reads (see driving_clip.py)
    result    result.json

Super resolution and the prompt rewriter are switched off: the first is a
second 33 GB transformer, the second calls a hosted model.
"""
from pathlib import Path
import re
import shutil
import sys

import anim
import batch
import py_env
import stages

URL = "https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5.git"
EXCLUDED = "the European Union, the United Kingdom and South Korea"
RESOLUTIONS = ("480p", "720p")
# The square frame upstream's buckets give at each resolution.
SIDE = {"480p": 640, "720p": 960}
# What each variant adds to the name of the folder under transformer/.
VARIANTS = {"standard": "", "cfg-distilled": "_distilled", "step-distilled": "_step_distilled"}
OFFLOADS = ("model", "group", "none")
FPS = 24
DECIMAL = re.compile(r"[0-9]{1,2}(\.[0-9])?")
WEIGHTS = "diffusion_pytorch_model.safetensors"
QWEN_PARTS = 5
# Not the Flax or TensorFlow copies of byt5-small, 1.2 GB each.
BYT5_FILES = ["config.json", "pytorch_model.bin", "generation_config.json", "special_tokens_map.json",
              "tokenizer_config.json"]
SIGLIP_FILES = ["image_encoder/config.json", "image_encoder/model.safetensors",
                "feature_extractor/preprocessor_config.json"]
# What upstream's command and this recipe's own measuring import. Not
# generate.py itself: importing it opens a process group (see drive.py).
IMPORTS = ("hyvideo.pipelines.hunyuan_video_pipeline", "flash_attn", "imageio_ffmpeg", "numpy", "PIL")


def transformer(recipe):
    """The folder under transformer/ for the chosen resolution and variant."""
    resolution = batch.choice(recipe, "resolution", RESOLUTIONS)
    variant = batch.choice(recipe, "variant", tuple(VARIANTS))
    if variant == "step-distilled" and resolution != "480p":
        raise ValueError("upstream has released a step-distilled model at 480p only")
    return f"{resolution}_i2v{VARIANTS[variant]}"


def digest_name(recipe):
    return f"transformer_{transformer(recipe)}_sha256"


def decimal(recipe, name, low, high):
    """A param that may carry one decimal place, such as guidance = 6.5."""
    text = recipe["params"].get(name, "")
    if not DECIMAL.fullmatch(text) or not low <= float(text) <= high:
        raise ValueError(f"recipe param `{name}` is a number from {low} to {high}, with at most one decimal place")
    return float(text)


def frames(recipe):
    count = batch.number(recipe, "frames", 5, 129)
    if count % 4 != 1:
        raise ValueError("recipe param `frames` is one more than a multiple of four: the VAE packs four frames into one")
    return count


def needs(_recipe):
    return ("code", "python", "torch", "torchvision", "torchaudio", "qwen_repo", "qwen", "byt5_repo", "byt5",
            "siglip_repo", "siglip")


def check(recipe):
    batch.check_territory(recipe, EXCLUDED)
    variant = batch.choice(recipe, "variant", tuple(VARIANTS))
    transformer(recipe)
    batch.choice(recipe, "offload", OFFLOADS)
    steps = batch.number(recipe, "steps", 1, 100)
    guidance = decimal(recipe, "guidance", 1, 20)
    decimal(recipe, "flow_shift", 1, 20)
    frames(recipe)
    batch.number(recipe, "seed", 0, 2**31 - 1)
    if variant != "standard" and guidance != 1:
        raise ValueError("a distilled model has its guidance built in: set guidance = 1")
    if variant == "step-distilled" and not 8 <= steps <= 12:
        raise ValueError("upstream's step-distilled model samples in 8 to 12 steps")
    for name in ("torch_index", "flash_attn_wheel", "glyph_weights", "glyph_colours", "glyph_fonts"):
        py_env.pin(recipe, name, py_env.URL)
    # Every weight file this run reads has a digest, and each is one.
    names = [digest_name(recipe), "vae_sha256", "byt5_sha256", "siglip_sha256", "flash_attn_wheel_sha256",
             "glyph_weights_sha256", "glyph_colours_sha256", "glyph_fonts_sha256"]
    names += [f"qwen_{part}_sha256" for part in range(1, QWEN_PARTS + 1)]
    for name in names:
        if py_env.digest_pin(recipe, name) is None:
            raise ValueError(f"recipe pin `{name}` is the SHA-256 of a weight file, and is not set")


def request(recipe, work, upstream):
    """What drive.py is told: paths and numbers, never the prompt."""
    return {
        "prompt_file": str(work / "prompt.txt"), "image": str(work / "source.png"),
        "output": str(work / "upstream.mp4"), "facts": str(work / "driver.json"),
        "model_path": str(Path(upstream) / "ckpts"),
        "resolution": batch.choice(recipe, "resolution", RESOLUTIONS),
        "variant": batch.choice(recipe, "variant", tuple(VARIANTS)), "transformer": transformer(recipe),
        "steps": batch.number(recipe, "steps", 1, 100), "frames": frames(recipe),
        "seed": batch.number(recipe, "seed", 0, 2**31 - 1),
        "guidance": decimal(recipe, "guidance", 1, 20), "flow_shift": decimal(recipe, "flow_shift", 1, 20),
        "offload": batch.choice(recipe, "offload", OFFLOADS),
    }


def command(work):
    return [str(py_env.interpreter()), str(Path(__file__).with_name("drive.py")), "--request",
            str(Path(work) / "request.json")]


def stage_install(run, _inputs):
    recipe = run.recipe
    py_env.make_venv(recipe)
    py_env.install_torch(recipe, extra=("torchvision", "torchaudio"))
    batch.checkout("upstream", URL, batch.commit(recipe, "code"))
    py_env.pip("-r", "requirements.txt", cwd="upstream")
    wheel, digest = py_env.fetch_url(recipe, "flash_attn_wheel", Path.cwd() / "wheels")
    # Alone and without dependencies, so it cannot bring another torch.
    py_env.pip(str(wheel), options=["--no-deps"])
    names = ("torch", "torchvision", "diffusers", "transformers", "flash_attn", "numpy", "imageio")
    found = py_env.held(recipe, py_env.measure(names))
    py_env.importable(found, names)
    found["imports"] = py_env.import_check(IMPORTS, cwd="upstream")
    found["flash_attn_wheel"] = digest
    return {"environment": found}


def stage_weights(run, _inputs):
    from huggingface_hub import snapshot_download

    recipe = run.recipe
    name = transformer(recipe)
    # The marker for this stage names hf/ as its proof on this disk.
    Path("hf").mkdir(exist_ok=True)
    ckpts = Path("upstream") / "ckpts"

    def fetch(repo, revision, folder, patterns=None):
        snapshot_download(repo, revision=revision, token=False, allow_patterns=patterns, local_dir=str(folder))

    fetch(recipe["checkpoint"], recipe["revision"], ckpts,
          [f"transformer/{name}/*", "vae/*", "scheduler/*", "config.json"])
    facts = {
        "transformer": py_env.check_digest(recipe, digest_name(recipe), ckpts / "transformer" / name / WEIGHTS),
        "vae": py_env.check_digest(recipe, "vae_sha256", ckpts / "vae" / WEIGHTS),
    }
    text = ckpts / "text_encoder"
    fetch(batch.pin(recipe, "qwen_repo"), batch.commit(recipe, "qwen"), text / "llm")
    for part in range(1, QWEN_PARTS + 1):
        file = text / "llm" / f"model-{part:05d}-of-{QWEN_PARTS:05d}.safetensors"
        facts[f"qwen_{part}"] = py_env.check_digest(recipe, f"qwen_{part}_sha256", file)
    fetch(batch.pin(recipe, "byt5_repo"), batch.commit(recipe, "byt5"), text / "byt5-small", BYT5_FILES)
    facts["byt5"] = py_env.check_digest(recipe, "byt5_sha256", text / "byt5-small" / "pytorch_model.bin")
    glyph = text / "Glyph-SDXL-v2"
    _path, facts["glyph"] = py_env.fetch_url(recipe, "glyph_weights", glyph / "checkpoints")
    _path, facts["glyph_colours"] = py_env.fetch_url(recipe, "glyph_colours", glyph / "assets")
    _path, facts["glyph_fonts"] = py_env.fetch_url(recipe, "glyph_fonts", glyph / "assets")
    siglip = ckpts / "vision_encoder" / "siglip"
    fetch(batch.pin(recipe, "siglip_repo"), batch.commit(recipe, "siglip"), siglip, SIGLIP_FILES)
    facts["siglip"] = py_env.check_digest(recipe, "siglip_sha256", siglip / "image_encoder" / "model.safetensors")
    return facts


def stage_generate(run, inputs):
    import driving_clip

    recipe = run.recipe
    prompt = anim.read_prompt(inputs / "prompt.txt")
    upstream = Path("upstream").resolve()
    work = (Path.cwd() / "clip").resolve()
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    asked = request(recipe, work, upstream)
    side = driving_clip.prepare_source(inputs / "source.png", asked["image"])
    Path(asked["prompt_file"]).write_text(prompt + "\n", encoding="utf-8")
    stages.write_json(work / "request.json", asked)

    facts = anim.run_commands([("generate", command(work), asked["output"])], upstream)
    video = anim.keep(asked["output"], run, "video.mp4")
    driver = stages.read_json(asked["facts"]) or {}

    clip, fps = driving_clip.read_video(video)
    height, width = clip[0].shape[:2]
    if width != height:
        raise ValueError(f"upstream wrote a {width}x{height} video from a square image")
    picked = driving_clip.driving_indices(len(clip), fps)
    driving_clip.write_video(run.path("video-driving.mp4"), [clip[frame] for frame in picked], driving_clip.DRIVING_FPS)
    sampling = dict(driver.get("sampling", {}), steps=asked["steps"], seed=asked["seed"], variant=asked["variant"],
                    transformer=asked["transformer"], resolution=asked["resolution"], offload=asked["offload"])
    anim.report(run, {
        "file": video.name, "bytes": video.stat().st_size,
        "video": {"frames": len(clip), "fps": fps, "width": width, "height": height,
                  "duration_s": round(len(clip) / fps, 3), "requested_frames": asked["frames"],
                  "source_side": side, "expected_side": SIDE[asked["resolution"]]},
        "sampling": sampling,
        "timings": {"pipeline_s": driver.get("pipeline_s"), "driver_total_s": driver.get("total_s"),
                    "note": "pipeline_s is text encoding, sampling and decoding; the rest of the total is loading"},
        "torch_peak_allocated_bytes": driver.get("torch_peak_allocated_bytes"),
        "torch_peak_reserved_bytes": driver.get("torch_peak_reserved_bytes"),
        "driving": {"file": "video-driving.mp4", "frames": len(picked), "fps": driving_clip.DRIVING_FPS,
                    "width": width, "height": height, "source_frames": picked,
                    "for": "the puppeteer-anim recipe, as its video.mp4"},
        "fitness": driving_clip.fitness(clip, asked["image"]),
        "previews": driving_clip.write_previews(run, clip),
    })
    return facts


SCRIPT = anim.Script(
    __file__, __doc__,
    {"gpu": py_env.stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="video.mp4", needs=needs, check=check, python=py_env.python_for,
    extra=lambda recipe: {"transformer": transformer(recipe)},
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

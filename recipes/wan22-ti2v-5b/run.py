"""Wan 2.2 TI2V-5B: one picture and one line of text to a short square
video that starts on that picture, by upstream's own pipeline.

modelpnt starts this on a rented GPU as a batch recipe. Every pin comes
from recipe.ini through the run's job file. Stages:

    gpu       the card and its memory, from nvidia-smi
    install   the pinned Python and torch in the run's own folder (see
              py_env.py), Wan2.2 at its pinned commit, what its TI2V path
              imports, and flash-attn from its own release wheel
    weights   Wan-AI/Wan2.2-TI2V-5B at its pinned revision: autoencoder,
              text encoder, transformer and tokenizer, each large file
              held to its SHA-256
    generate  python wan_infer.py --ckpt_dir ... --image source.png
              --prompt_file prompt.txt --size 928 --frame_num 121 ...
              (upstream's WanTI2V class with the options of its
              single-GPU command), then the clip is measured, cut to a
              driving clip and sampled for previews (clip_check.py)
    result    result.json

The video is made to drive a rig: the rig-animation recipe fits a
skeleton to a square clip on a white background from a camera that does
not move, starting in the rest pose. Whether a generated clip is that is
measured, not assumed: see clip_check.py and validation.json.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import anim
import batch
import py_env

URL = "https://github.com/Wan-Video/Wan2.2.git"
HERE = Path(__file__).resolve().parent
# What upstream's pipeline opens in its checkpoint folder, and the pin
# that holds each large file.
DIGESTS = {
    "Wan2.2_VAE.pth": "vae_sha256",
    "models_t5_umt5-xxl-enc-bf16.pth": "t5_sha256",
    "diffusion_pytorch_model-00001-of-00003.safetensors": "dit_1_sha256",
    "diffusion_pytorch_model-00002-of-00003.safetensors": "dit_2_sha256",
    "diffusion_pytorch_model-00003-of-00003.safetensors": "dit_3_sha256",
    "google/umt5-xxl/spiece.model": "spiece_sha256",
    "google/umt5-xxl/tokenizer.json": "tokenizer_sha256",
}
# Small files Git holds itself: the revision is their pin.
SMALL = ("config.json", "diffusion_pytorch_model.safetensors.index.json",
         "google/umt5-xxl/special_tokens_map.json", "google/umt5-xxl/tokenizer_config.json")
# Upstream's requirements.txt serves five pipelines. These are the lines
# the TI2V path imports, each at its pin; torchaudio, opencv, dashscope
# and the speech and animation lists are left out.
PACKAGES = {"diffusers": "diffusers", "transformers": "transformers", "accelerate": "accelerate",
            "huggingface_hub": "huggingface_hub", "safetensors": "safetensors", "imageio": "imageio",
            "imageio-ffmpeg": "imageio_ffmpeg", "easydict": "easydict", "ftfy": "ftfy", "einops": "einops"}
UNPINNED = ("regex", "tqdm", "pillow", "sentencepiece", "protobuf")
SIZE = (480, 928)
FRAMES = (17, 161)
PREVIEWS = 4


def needs(_recipe):
    return ("code", "python", "torch", "torchvision", "numpy", *PACKAGES.values())


def size(recipe):
    """The side of the square frame. Upstream's transformer sees patches
    of 32 pixels, and the square may not be larger than its own area."""
    side = batch.number(recipe, "size", *SIZE)
    if side % 32:
        raise ValueError("recipe param `size` is a multiple of 32")
    return side


def frames(recipe):
    count = batch.number(recipe, "frames", *FRAMES)
    if count % 4 != 1:
        raise ValueError("recipe param `frames` is 4n+1, as upstream's autoencoder packs four frames into one")
    return count


def check(recipe):
    size(recipe)
    frames(recipe)
    batch.number(recipe, "steps", 1, 100)
    batch.number(recipe, "guidance_tenths", 10, 200)
    batch.number(recipe, "shift_tenths", 10, 200)
    batch.number(recipe, "seed", 0, 2**31 - 1)
    batch.flag(recipe, "t5_cpu")
    for name in ("torch_index", "flash_attn_wheel"):
        py_env.pin(recipe, name, py_env.URL)
    for name in ("flash_attn_wheel_sha256", *DIGESTS.values()):
        py_env.digest_pin(recipe, name)


def packages(recipe):
    return [f"{package}=={py_env.pin(recipe, name, py_env.VERSION)}" for package, name in PACKAGES.items()]


def infer_command(recipe, checkpoints, image, prompt, video, facts):
    """Upstream's option names, as generate.py spells them. The prompt
    goes by file: a command line is something a process list shows."""
    words = [str(py_env.interpreter()), str(HERE / "wan_infer.py"), "--ckpt_dir", str(checkpoints),
             "--image", str(image), "--prompt_file", str(prompt), "--save_file", str(video), "--facts", str(facts),
             "--size", str(size(recipe)), "--frame_num", str(frames(recipe)),
             "--sample_steps", str(batch.number(recipe, "steps", 1, 100)),
             "--sample_guide_scale", str(batch.number(recipe, "guidance_tenths", 10, 200) / 10),
             "--sample_shift", str(batch.number(recipe, "shift_tenths", 10, 200) / 10),
             "--base_seed", str(batch.number(recipe, "seed", 0, 2**31 - 1))]
    return words + (["--t5_cpu"] if batch.flag(recipe, "t5_cpu") else [])


def beside_entry():
    """Let the environment's Python import the recipe's own files, which
    sit beside this one, from whatever folder a command runs in."""
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(HERE), os.environ.get("PYTHONPATH", "")]))


def stage_install(run, _inputs):
    recipe = run.recipe
    py_env.make_venv(recipe)
    py_env.install_torch(recipe, extra=("torchvision",))
    py_env.constrain(recipe, {"numpy": "numpy"})
    batch.checkout("upstream", URL, batch.commit(recipe, "code"))
    wheel, digest = py_env.fetch_url(recipe, "flash_attn_wheel", Path.cwd() / "wheels")
    # One command, so the resolver settles everything against the torch
    # and numpy that are held.
    py_env.pip(*packages(recipe), *UNPINNED)
    # Alone and without dependencies, so it brings no other torch.
    py_env.pip(str(wheel), options=["--no-deps"])
    names = ("torch", "torchvision", "numpy", "diffusers", "transformers", "accelerate", "huggingface_hub",
             "flash_attn", "imageio", "PIL")
    found = py_env.held(recipe, py_env.measure(names))
    py_env.importable(found, names)
    # Upstream's own pipeline, imported as the generate stage will.
    beside_entry()
    subprocess.check_call([str(py_env.interpreter()), str(HERE / "wan_infer.py"), "--check"], cwd="upstream")
    found["flash_attn_wheel"] = digest
    return {"environment": found}


def stage_weights(run, _inputs):
    recipe = run.recipe
    folder = Path(batch.fetch_snapshot(recipe["checkpoint"], recipe["revision"], patterns=[*DIGESTS, *SMALL]))
    absent = [name for name in (*DIGESTS, *SMALL) if not (folder / name).is_file()]
    if absent:
        raise RuntimeError(f"{recipe['checkpoint']} at the pinned revision did not hold {', '.join(absent)}")
    return {name: py_env.check_digest(recipe, pin, folder / name) for name, pin in DIGESTS.items()}


def previews(run, clip):
    """A few frames spread over the clip, so a person can see what it
    shows without playing it."""
    from PIL import Image

    import clip_check

    kept = []
    for slot, frame in enumerate(clip_check.preview_indices(len(clip), PREVIEWS)):
        Image.fromarray(clip[frame]).save(run.path(f"preview-{slot}.png"))
        kept.append({"file": f"preview-{slot}.png", "frame": frame})
    return kept


def describe(run, product, made, source):
    """validation.json: what the file holds, read back from the file, the
    driving clip cut from it, and the three measurements."""
    from PIL import Image

    import clip_check

    clip, fps = clip_check.read_video(product)
    count, height, width = clip.shape[:3]
    if width != height:
        raise RuntimeError(f"upstream wrote a {width}x{height} video where a square one was asked for")
    with Image.open(source) as opened:
        picture = clip_check.as_picture(opened, width)
    kept, cut = clip_check.driving_indices(count, fps)
    clip_check.write_video(run.path("video-driving.mp4"), clip[kept], clip_check.DRIVING_FPS)
    report = {
        "file": product.name, "bytes": product.stat().st_size,
        "video": {"frames": int(count), "fps": fps, "width": int(width), "height": int(height),
                  "seconds": round(count / fps, 3), "seed": made["seed"], "steps": made["steps"],
                  "guidance": made["guidance"], "shift": made["shift"], "solver": made["solver"]},
        "sampling": {name: made[name] for name in (
            "load_s", "pipeline_s", "text_encode_s", "sampling_s", "decode_s", "torch_peak_vram_bytes",
            "torch_peak_reserved_bytes", "peak_ram_bytes", "machine_ram_bytes", "t5_cpu", "offload_model",
            "convert_model_dtype", "negative_prompt", "torch", "gpu")},
        "driving": {"file": "video-driving.mp4", "frames": len(kept), "fps": clip_check.DRIVING_FPS,
                    "width": int(width), "height": int(height), "source_frames": [int(index) for index in kept],
                    "cut_short": cut,
                    "note": "the source frame nearest each tenth of a second, never blended, 60 at most"},
        "fitness": clip_check.fitness(clip, picture),
        "previews": previews(run, clip),
    }
    return anim.report(run, report)


def stage_generate(run, inputs):
    recipe = run.recipe
    # Read here first, so a prompt upstream cannot take stops the run
    # before the models load.
    anim.read_prompt(inputs / "prompt.txt")
    source, prompt = (inputs / "source.png").resolve(), (inputs / "prompt.txt").resolve()
    checkpoints = batch.snapshot_folder(recipe["checkpoint"], recipe["revision"])
    work = (Path.cwd() / "video").resolve()
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    raw, noted = work / "video.mp4", work / "infer.json"
    beside_entry()
    facts = anim.run_commands([("infer", infer_command(recipe, checkpoints, source, prompt, raw, noted), noted)],
                              Path("upstream").resolve())
    made = json.loads(noted.read_text(encoding="utf-8"))
    product = anim.keep(raw, run, "video.mp4")
    describe(run, product, made, source)
    facts["timings"].update({name: made[name] for name in ("load_s", "text_encode_s", "sampling_s", "decode_s")})
    return facts


SCRIPT = anim.Script(
    __file__, __doc__,
    {"gpu": py_env.stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="video.mp4", needs=needs, check=check, python=py_env.python_for,
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

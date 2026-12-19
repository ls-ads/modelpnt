"""MiniMax-H3: one picture and one line of text to a short square video,
for a step that fits a rig to a video.

NOT RUN, AND NOT TO BE RUN FROM AN EXCLUDED TERRITORY. The MiniMax H3
Community License Agreement grants nothing in the European Union, the
United Kingdom, South Korea or the United States, and forbids using the
model or what it makes there. This script refuses to start until the
recipe's `eligible_territory` says `confirmed`, which only a person
outside all four, with the runtime outside them too, may write. Renting a
machine in another country does not move the person. See README.md.

Every pin comes from recipe.ini through the run's job file. Stages:

    gpu       the card and its memory, from nvidia-smi
    install   the pinned Python and torch in the run's own folder (see
              py_env.py), and diffusers at the commit that added the
              MiniMax-H3 blocks, which upstream's requirements.txt names
    weights   the diffusers-format components of the first-frame workflow
              at the pinned revision, each large file held to the SHA-256
              Hugging Face lists for it
    generate  ModularPipeline, workflow fl2va, with the picture as the
              first frame; then video.mp4, video-driving.mp4, previews and
              validation.json
    result    result.json

The model makes a soundtrack with every video. It is not asked for back
and no file here has an audio stream.
"""
from pathlib import Path
import sys
import time

import anim
import batch
import driving_clip
import py_env

URL = "https://github.com/huggingface/diffusers.git"
EXCLUDED = "the European Union, the United Kingdom, South Korea and the United States"
WORKFLOW = "fl2va"
# What `load_components(workflow="fl2va")` reads, by diffusers' account of
# the layout: every component but `transformer_ref/`.
SNAPSHOT = ["model_index.json", "modular_model_index.json", "transformer/*", "text_encoder/*", "vae/*",
            "audio_vae/*", "scheduler/*", "audio_scheduler/*", "processor/*", "tokenizer/*"]
# Upstream's requirements.txt, less torch, torchvision and diffusers, which
# are installed at their pins, and librosa, which it calls optional.
PACKAGES = ["transformers", "accelerate", "safetensors", "huggingface_hub", "numpy", "einops", "PyYAML",
            "Pillow", "soundfile", "imageio", "imageio-ffmpeg", "av"]
# Diffusers' own figure for one 80 GB card.
RESERVE = "12GB"
PREVIEWS = 4


def weight_files():
    """Every large weight file of the workflow, as {digest pin: path in
    the repository}: 14 transformer shards, 14 of the text encoder, 3 of
    the video VAE and the audio VAE."""
    files = {}
    for index in range(1, 15):
        files[f"transformer_{index:02d}_sha256"] = f"transformer/diffusion_pytorch_model-{index:05d}-of-00014.safetensors"
        files[f"text_encoder_{index:02d}_sha256"] = f"text_encoder/model-{index:05d}-of-00014.safetensors"
    for index in range(1, 4):
        files[f"vae_{index:02d}_sha256"] = f"vae/diffusion_pytorch_model-{index:05d}-of-00003.safetensors"
    files["audio_vae_sha256"] = "audio_vae/diffusion_pytorch_model.safetensors"
    return files


def needs(_recipe):
    return ("code", "python", "torch", "torchvision", "transformers")


def settings(recipe):
    """The run's choices, each refused when the model cannot do it."""
    return {
        "seed": batch.number(recipe, "seed", 0, 2**31 - 1),
        "steps": batch.number(recipe, "steps", 2, 100),
        "frames": driving_clip.check_frames(batch.number(recipe, "frames", 1, 10**6)),
        "size": driving_clip.check_side(batch.number(recipe, "size", 1, 10**6)),
    }


def check(recipe):
    batch.check_territory(recipe, EXCLUDED)
    # modelpnt keeps the Pod out of the countries this line adds. Without
    # it the United States would be open to placement again.
    also = [word.strip().upper() for word in recipe["params"].get("also_excluded", "").split(",")]
    if "US" not in also:
        raise PermissionError(
            f"recipe {recipe['name']} must keep `also_excluded = US`: its licence grants nothing in the United States")
    settings(recipe)
    # Both released transformers are guidance-distilled: there is no
    # guidance scale to set, and no negative prompt.
    batch.choice(recipe, "guidance", ("none",))
    py_env.pin(recipe, "torch_index", py_env.URL)
    for name in weight_files():
        py_env.digest_pin(recipe, name)


def stage_install(run, _inputs):
    recipe = run.recipe
    py_env.make_venv(recipe)
    py_env.install_torch(recipe, extra=("torchvision",))
    py_env.constrain(recipe, {"transformers": "transformers"})
    batch.checkout("upstream", URL, batch.commit(recipe, "code"))
    py_env.pip(".", cwd="upstream")
    py_env.pip(*PACKAGES)
    found = py_env.held(recipe, py_env.measure(
        ("torch", "torchvision", "diffusers", "transformers", "accelerate", "numpy", "imageio", "av")))
    return {"environment": found}


def stage_weights(run, _inputs):
    recipe = run.recipe
    snapshot = Path(batch.fetch_snapshot(recipe["checkpoint"], recipe["revision"], patterns=SNAPSHOT))
    return {"files": {path: py_env.check_digest(recipe, name, snapshot / path)
                      for name, path in weight_files().items()}}


def write_video(path, frames, fps):
    """An H.264 file with no audio stream, by the ffmpeg imageio brings."""
    import imageio.v2 as imageio

    with imageio.get_writer(str(path), fps=fps, codec="libx264", quality=8, pixelformat="yuv420p",
                            macro_block_size=1) as writer:
        for frame in frames:
            writer.append_data(frame)


def frames_in(path):
    import imageio.v2 as imageio

    with imageio.get_reader(str(path)) as reader:
        return reader.count_frames()


def sample(recipe, prompt, image, chosen):
    """Diffusers' documented first-frame call on one card: the components
    wait in host memory and each is moved to the card when its block runs.
    Returns the frames and how long loading and the call took."""
    import torch
    from diffusers import ComponentsManager, ModularPipeline

    started = time.perf_counter()
    manager = ComponentsManager()
    pipe = ModularPipeline.from_pretrained(recipe["checkpoint"], components_manager=manager)
    pipe.load_components(workflow=WORKFLOW, dtype=torch.bfloat16)
    manager.enable_auto_cpu_offload(device="cuda", memory_reserve_margin=RESERVE)
    loaded = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    results = pipe(
        prompt=prompt, image=image, height=chosen["size"], width=chosen["size"], num_frames=chosen["frames"],
        num_inference_steps=chosen["steps"], generator=torch.Generator().manual_seed(chosen["seed"]),
        output_type="np", output=["videos"],
    )
    done = time.perf_counter()
    return results["videos"][0], {
        "peak_vram_bytes": torch.cuda.max_memory_allocated(),
        "peak_vram_source": "torch.cuda.max_memory_allocated over the pipeline call",
        "timings": {"load_s": round(loaded - started, 3), "sampling_s": round(done - loaded, 3)},
        "gpu": batch.gpu_name(),
    }


def keep(run, frames, source, chosen, facts, write=write_video, count=frames_in):
    """Everything the run leaves: the clip, the shorter clip for the fit,
    a few stills, and what was measured. `frames` are bytes."""
    import numpy as np
    from PIL import Image

    fps = driving_clip.FPS
    target = run.path("video.mp4")
    write(target, frames, fps)
    picked = driving_clip.driving_indices(len(frames), fps)
    write(run.path("video-driving.mp4"), frames[picked], driving_clip.DRIVING_FPS)
    stills = []
    for slot, index in enumerate(driving_clip.preview_indices(len(frames), PREVIEWS)):
        Image.fromarray(frames[index]).save(run.path(f"preview-{slot}.png"))
        stills.append({"file": f"preview-{slot}.png", "frame": index})
    height, width = (int(side) for side in frames.shape[1:3])
    if count(target) != len(frames):
        raise RuntimeError(f"video.mp4 was written from {len(frames)} frames and reads back as {count(target)}")
    return anim.report(run, {
        "file": "video.mp4", "bytes": target.stat().st_size,
        "video": {
            "frames": len(frames), "fps": fps, "width": width, "height": height, "square": width == height,
            "seconds": round(len(frames) / fps, 3), "audio": "none: the model's soundtrack is not kept",
            "seed": chosen["seed"], "steps": chosen["steps"], "guidance": "none (guidance-distilled weights)",
            "requested_frames": chosen["frames"], "requested_size": chosen["size"],
            "sampling_s": facts["timings"]["sampling_s"], "load_s": facts["timings"]["load_s"],
            "sampling_note": "the whole pipeline call: text encoding, every step and decoding",
            "peak_vram_bytes": facts["peak_vram_bytes"], "peak_vram_source": facts["peak_vram_source"],
        },
        "driving": {"file": "video-driving.mp4", "frames": len(picked), "fps": driving_clip.DRIVING_FPS,
                    "width": width, "height": height, "from_frames": [picked[0], picked[-1]]},
        "fitness": driving_clip.fitness(frames, np.asarray(source)),
        "previews": stills,
    })


def stage_generate(run, inputs):
    recipe = run.recipe
    chosen = settings(recipe)
    prompt = anim.read_prompt(inputs / "prompt.txt")
    source = driving_clip.first_frame(inputs / "source.png", chosen["size"])
    video, facts = sample(recipe, prompt, source, chosen)
    frames = driving_clip.to_uint8(video)
    if frames.shape[1] != frames.shape[2]:
        raise RuntimeError(f"asked for a square clip and got {frames.shape[2]} x {frames.shape[1]}")
    keep(run, frames, source, chosen, facts)
    return facts


SCRIPT = anim.Script(
    __file__, __doc__,
    {"gpu": py_env.stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="video.mp4", needs=needs, check=check, python=py_env.python_for,
    extra=lambda recipe: {"workflow": WORKFLOW, "settings": settings(recipe)},
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())

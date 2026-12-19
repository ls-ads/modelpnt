"""Run upstream's TI2V-5B pipeline once: a picture and a prompt file in,
an MP4 and a file of facts out.

This stands where upstream's generate.py would, for three reasons. That
script takes the prompt as an argument, where a process list shows it;
here it is read from a file. It accepts only 1280*704 and 704*1280, and
what it passes on from them is an area: here the area is a square's. And
`import wan` loads the speech and animation pipelines with packages this
model never uses, so the package is entered without its __init__.

Everything else is upstream's: its WanTI2V class, its configuration, its
video writer, and the options of its single-GPU command (offload_model
True, convert_model_dtype). Run in upstream's checkout, on the recipe's
environment. With --check it only imports, so a missing package fails the
install stage.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import types

TASK = "ti2v-5B"
# The model's patch times its autoencoder's stride: a frame side is a
# multiple of this.
STEP = 32
# Upstream's own area for this model, which a square may not exceed.
MOST_AREA = 704 * 1280


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--check", action="store_true", help="import upstream's pipeline and stop")
    parser.add_argument("--ckpt_dir")
    parser.add_argument("--image")
    parser.add_argument("--prompt_file")
    parser.add_argument("--save_file")
    parser.add_argument("--facts")
    parser.add_argument("--size", type=int, default=928)
    parser.add_argument("--frame_num", type=int, default=121)
    parser.add_argument("--sample_steps", type=int, default=50)
    parser.add_argument("--sample_guide_scale", type=float, default=5.0)
    parser.add_argument("--sample_shift", type=float, default=5.0)
    parser.add_argument("--base_seed", type=int, default=42)
    parser.add_argument("--t5_cpu", action="store_true")
    return parser.parse_args(argv)


def enter_upstream(folder="."):
    """Make `wan` importable as a bare package: its modules load from the
    checkout, and its __init__, which imports every pipeline upstream has,
    does not run."""
    folder = Path(folder).resolve()
    package = types.ModuleType("wan")
    package.__path__ = [str(folder / "wan")]
    sys.modules["wan"] = package
    from wan.configs import WAN_CONFIGS
    from wan.textimage2video import WanTI2V
    from wan.utils.utils import best_output_size, save_video
    return WAN_CONFIGS[TASK], WanTI2V, best_output_size, save_video


class Timed:
    """Something callable, with the seconds spent in its calls added up.
    Everything else about it is the thing itself."""

    def __init__(self, inner, sync):
        self.inner, self.sync, self.seconds = inner, sync, 0.0

    def __call__(self, *args, **kwargs):
        self.sync()
        started = time.perf_counter()
        try:
            return self.inner(*args, **kwargs)
        finally:
            self.sync()
            self.seconds += time.perf_counter() - started

    def __getattr__(self, name):
        return getattr(self.inner, name)


def peak_ram_bytes():
    """The most memory this process has held, where the system says."""
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    except (ImportError, OSError):
        return None


def machine_ram_bytes():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        return None


def generate(args):
    import torch
    from PIL import Image

    # The recipe's own files sit beside this one.
    import anim
    import clip_check

    config, pipeline_class, best_output_size, save_video = enter_upstream()
    prompt = anim.read_prompt(args.prompt_file)
    with Image.open(args.image) as opened:
        opened.load()
        if opened.width != opened.height:
            raise ValueError(f"the picture is {opened.width}x{opened.height}: this recipe takes a square one")
        # Upstream's `convert("RGB")` would show whatever colour lies
        # under a transparent background; here that is white.
        image = clip_check.as_picture(opened, opened.width)
    area = args.size * args.size
    # Upstream turns an area into a frame size itself. Asked before any
    # model is loaded, so a size it would not make square costs nothing.
    planned = best_output_size(image.width, image.height, STEP, STEP, area)
    if tuple(planned) != (args.size, args.size):
        raise ValueError(f"upstream would make a {planned[0]}x{planned[1]} frame from side {args.size}, not a square")

    def sync():
        torch.cuda.synchronize()

    started = time.perf_counter()
    pipeline = pipeline_class(config=config, checkpoint_dir=args.ckpt_dir, device_id=0, rank=0, t5_fsdp=False,
                              dit_fsdp=False, use_sp=False, t5_cpu=args.t5_cpu, convert_model_dtype=True)
    loaded = time.perf_counter()
    pipeline.text_encoder = Timed(pipeline.text_encoder, sync)
    pipeline.vae.decode = Timed(pipeline.vae.decode, sync)
    torch.cuda.reset_peak_memory_stats()
    video = pipeline.generate(prompt, img=image, max_area=area, frame_num=args.frame_num, shift=args.sample_shift,
                              sample_solver="unipc", sampling_steps=args.sample_steps,
                              guide_scale=args.sample_guide_scale, seed=args.base_seed, offload_model=True)
    sync()
    made = time.perf_counter()
    text_s, decode_s = pipeline.text_encoder.seconds, pipeline.vae.decode.seconds
    frames, height, width = int(video.shape[1]), int(video.shape[2]), int(video.shape[3])
    save_video(tensor=video[None], save_file=args.save_file, fps=config.sample_fps, nrow=1, normalize=True,
               value_range=(-1, 1))
    # Upstream's writer logs a failure and returns: the file is the proof.
    if not Path(args.save_file).is_file() or not Path(args.save_file).stat().st_size:
        raise RuntimeError("upstream's video writer left no file")
    facts = {
        "task": TASK, "frames": frames, "width": width, "height": height, "fps": config.sample_fps,
        "seed": args.base_seed, "steps": args.sample_steps, "guidance": args.sample_guide_scale,
        "shift": args.sample_shift, "solver": "unipc", "t5_cpu": bool(args.t5_cpu),
        "offload_model": True, "convert_model_dtype": True,
        "negative_prompt": "upstream's default (config.sample_neg_prompt)",
        "load_s": round(loaded - started, 3), "pipeline_s": round(made - loaded, 3),
        "text_encode_s": round(text_s, 3), "decode_s": round(decode_s, 3),
        # What is left: encoding the first frame, moving the transformer
        # onto the card, and the denoising steps, which are nearly all of it.
        "sampling_s": round(made - loaded - text_s - decode_s, 3),
        "torch_peak_vram_bytes": int(torch.cuda.max_memory_allocated()),
        "torch_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "peak_ram_bytes": peak_ram_bytes(), "machine_ram_bytes": machine_ram_bytes(),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
    }
    Path(args.facts).write_text(json.dumps(facts, indent=2), encoding="utf-8")
    return facts


def main(argv=None):
    args = parse(argv)
    # Upstream's own modules come from the folder this runs in.
    sys.path.insert(0, os.getcwd())
    if args.check:
        enter_upstream()
        import flash_attn  # noqa: F401  upstream's transformer has no path without it
        import imageio_ffmpeg
        print("CHECK-OK " + imageio_ffmpeg.get_ffmpeg_exe())
        return 0
    missing = [name for name in ("ckpt_dir", "image", "prompt_file", "save_file", "facts") if not getattr(args, name)]
    if missing:
        raise SystemExit("missing --" + ", --".join(missing))
    if args.size % STEP or args.size * args.size > MOST_AREA or args.frame_num % 4 != 1:
        raise SystemExit(f"--size is a multiple of {STEP} whose square is at most {MOST_AREA}; --frame_num is 4n+1")
    generate(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())

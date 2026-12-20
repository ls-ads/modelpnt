"""One clip from one image and one prompt, through upstream's own pipeline
class. run.py starts this in the recipe's environment:

    python ltx_generate.py settings.json

It is upstream's `python -m ltx_pipelines.distilled` written out as the
Python calls that module makes, for two reasons. Upstream's command line
takes the prompt as an argument, where a process list shows it; here it
is read from the caller's file. And upstream always muxes the audio it
generates; here the clip is written without an audio stream.

Like upstream's command without `--marker-root-path`, it applies no
watermark. It also removes none: the frames are written by upstream's own
encoder, untouched.

settings.json names every path and choice. What happened is written to
the `report` path it names: seconds, the frames written and torch's peak.
"""
import json
from pathlib import Path
import sys
import time


def read_settings(path):
    settings = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [name for name in ("transformer", "text_encoder", "video_vae", "audio_vae", "upsampler", "image",
                                 "prompt_file", "output", "report", "seed", "size", "frames", "fps",
                                 "quantization") if name not in settings]
    if missing:
        raise ValueError(f"settings.json lacks {', '.join(missing)}")
    return settings


def timed_stage(stage_class, seconds, clock=time.perf_counter):
    """Record how long each call of upstream's diffusion stage takes. A
    call builds the transformer, samples and frees it, so the first
    figure includes reading the weights. Patched on the class, so the
    pipeline still holds the object it made."""
    inner = stage_class.__call__

    def call(self, *args, **kwargs):
        started = clock()
        try:
            return inner(self, *args, **kwargs)
        finally:
            seconds.append(round(clock() - started, 3))

    stage_class.__call__ = call
    return inner


def silent(segments):
    """Upstream's decoded segments with any audio left out."""
    import dataclasses

    for segment in segments:
        yield dataclasses.replace(segment, audio=None) if segment.audio is not None else segment


# What decides which model a pipeline holds: a request that differs in any
# of these needs another pipeline; one that differs only in the clip it
# asks for (image, prompt, seed, size, frames, fps) does not.
MODEL = ("transformer", "text_encoder", "video_vae", "audio_vae", "upsampler", "quantization")
# The diffusion stage's call times, one list for the process: the class is
# patched once, whichever pipeline is built after.
SAMPLING = []


def model_key(settings):
    return json.dumps({name: settings[name] for name in MODEL}, sort_keys=True)


class Loaded:
    """Upstream's pipeline, built once from the model files, and the
    seconds each diffusion stage call took (patched once on the class)."""

    def __init__(self, settings):
        import torch
        from ltx_pipelines.distilled import DistilledPipeline
        from ltx_pipelines.utils.blocks import DiffusionStage
        from ltx_pipelines.utils.model_paths import ModelPaths
        from ltx_pipelines.utils.quantization_factory import QuantizationKind

        started = time.perf_counter()
        # LTX-2.5 is one file per component. No duration head is given, so
        # the frame count is always the caller's.
        paths = ModelPaths.from_split(
            transformer_path=settings["transformer"], text_encoder_path=settings["text_encoder"],
            video_vae_path=settings["video_vae"], audio_vae_path=settings["audio_vae"])
        policy = None
        if settings["quantization"] != "none":
            policy = QuantizationKind(settings["quantization"]).to_policy(checkpoint_path=settings["transformer"])
        self.sampling = SAMPLING
        if not getattr(DiffusionStage, "_modelpnt_timed", False):
            timed_stage(DiffusionStage, SAMPLING)
            DiffusionStage._modelpnt_timed = True
        with torch.inference_mode():
            self.pipeline = DistilledPipeline(model_paths=paths, spatial_upsampler_path=settings["upsampler"],
                                              loras=[], quantization=policy)
        # Upstream's decoder is documented to give video-only chunks
        # without one: the audio latents are still sampled with the
        # video, as the model does, and never decoded.
        self.pipeline.audio_decoder = None
        self.key = model_key(settings)
        self.build_s = round(time.perf_counter() - started, 3)


def render(loaded, settings):
    """One clip with a pipeline already built."""
    import torch
    from ltx_pipelines.utils.media_io import encode_media_segments
    from ltx_pipelines.utils.types import ImageConditioningInput

    size, fps = settings["size"], float(settings["fps"])
    prompt = Path(settings["prompt_file"]).read_text(encoding="utf-8").strip()
    # Frame 0 is the image itself; the CRF it is re-compressed at is left
    # to upstream's default.
    images = [ImageConditioningInput.at(settings["image"], 0, 1.0)]
    loaded.sampling.clear()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.inference_mode():
        chunks, frames, _tiling = loaded.pipeline.stream_chunks(
            prompt=prompt, seed=settings["seed"], height=size, width=size, frame_rate=fps, images=images,
            num_frames=settings["frames"])
        encode_media_segments(silent(chunks), fps=fps, output_path=settings["output"], video_chunks_number=None)
    return {"frames": int(frames), "fps": fps, "size": size, "seed": settings["seed"],
            "generate_s": round(time.perf_counter() - started, 3), "sampling_s": list(loaded.sampling),
            "torch_peak_bytes": int(torch.cuda.max_memory_allocated()), "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__}


def generate(settings):
    loaded = Loaded(settings)
    report = render(loaded, settings)
    # As one process measured it before: building the pipeline included.
    report["generate_s"] = round(report["generate_s"] + loaded.build_s, 3)
    report["build_s"] = loaded.build_s
    return report


# --- the model kept loaded for a session's jobs ----------------------------
#
# On a RunPod session the pipeline is built once, by the session's
# preparation, in a process of its own that outlives every job, and each
# job's generate stage hands it one request. It is reached through files
# in one folder, so nothing listens on a port:
#
#     model.json          the model files and quantization to build from
#     server.json         this process: pid, state (loading, ready, failed)
#     inbox/ID.json       one clip's settings, as for a single run
#     outbox/ID.json      the answer: {"ok": true, "report": {...}} or the error
#
# A request for another model (another quantization) rebuilds the pipeline
# first. The process ends when `stop` appears in the folder, or with the
# Pod.

def write_json(path, value):
    path = Path(path)
    partial = path.with_name(path.name + ".tmp")
    partial.write_text(json.dumps(value, indent=1), encoding="utf-8")
    partial.replace(path)


def serve(folder, build=Loaded, draw=render, clock=time.monotonic, sleep=time.sleep, turns=None):
    """Build the pipeline and answer requests until told to stop."""
    import os
    import traceback

    folder = Path(folder)
    for name in ("inbox", "outbox"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    state = {"pid": os.getpid(), "state": "loading", "requests": 0}
    write_json(folder / "server.json", state)
    try:
        loaded = build(read_model(folder / "model.json"))
    except Exception as error:  # the reason is the answer every later request gets
        traceback.print_exc()
        write_json(folder / "server.json", dict(state, state="failed", error=f"{type(error).__name__}: {error}"[:400]))
        return 1
    write_json(folder / "server.json", dict(state, state="ready", build_s=loaded.build_s))
    while turns is None or turns > 0:
        if turns is not None:
            turns -= 1
        if (folder / "stop").exists():
            write_json(folder / "server.json", dict(state, state="stopped"))
            return 0
        for request in sorted((folder / "inbox").glob("*.json")):
            reply = folder / "outbox" / request.name
            try:
                settings = read_settings(request)
                if loaded is None or model_key(settings) != loaded.key:
                    # The old pipeline goes before the new one is built:
                    # the card does not hold two.
                    loaded = None
                    loaded = build(settings)
                report = draw(loaded, settings)
                report["build_s"] = 0.0
                write_json(reply, {"ok": True, "report": report})
            except Exception as error:  # one clip's failure is that clip's
                traceback.print_exc()
                write_json(reply, {"ok": False, "error": f"{type(error).__name__}: {error}"[:400]})
            request.unlink(missing_ok=True)
            state["requests"] += 1
            write_json(folder / "server.json", dict(state, state="ready", build_s=loaded and loaded.build_s))
        sleep(0.25)
    return 0


def read_model(path):
    settings = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [name for name in MODEL if name not in settings]
    if missing:
        raise ValueError(f"model.json lacks {', '.join(missing)}")
    return settings


def main(argv=None):
    words = sys.argv[1:] if argv is None else argv
    if len(words) == 2 and words[0] == "--serve":
        return serve(words[1])
    if len(words) != 1:
        raise SystemExit("usage: ltx_generate.py settings.json | ltx_generate.py --serve FOLDER")
    settings = read_settings(words[0])
    report = generate(settings)
    Path(settings["report"]).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

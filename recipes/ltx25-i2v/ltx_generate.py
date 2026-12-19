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


def generate(settings):
    import torch
    from ltx_pipelines.distilled import DistilledPipeline
    from ltx_pipelines.utils.blocks import DiffusionStage
    from ltx_pipelines.utils.media_io import encode_media_segments
    from ltx_pipelines.utils.model_paths import ModelPaths
    from ltx_pipelines.utils.quantization_factory import QuantizationKind
    from ltx_pipelines.utils.types import ImageConditioningInput

    size, fps = settings["size"], float(settings["fps"])
    prompt = Path(settings["prompt_file"]).read_text(encoding="utf-8").strip()
    # LTX-2.5 is one file per component. No duration head is given, so
    # the frame count is always the caller's.
    paths = ModelPaths.from_split(
        transformer_path=settings["transformer"], text_encoder_path=settings["text_encoder"],
        video_vae_path=settings["video_vae"], audio_vae_path=settings["audio_vae"])
    policy = None
    if settings["quantization"] != "none":
        policy = QuantizationKind(settings["quantization"]).to_policy(checkpoint_path=settings["transformer"])
    # Frame 0 is the image itself; the CRF it is re-compressed at is left
    # to upstream's default.
    images = [ImageConditioningInput.at(settings["image"], 0, 1.0)]
    sampling = []
    timed_stage(DiffusionStage, sampling)
    started = time.perf_counter()
    with torch.inference_mode():
        pipeline = DistilledPipeline(model_paths=paths, spatial_upsampler_path=settings["upsampler"], loras=[],
                                     quantization=policy)
        # Upstream's decoder is documented to give video-only chunks
        # without one: the audio latents are still sampled with the
        # video, as the model does, and never decoded.
        pipeline.audio_decoder = None
        chunks, frames, _tiling = pipeline.stream_chunks(
            prompt=prompt, seed=settings["seed"], height=size, width=size, frame_rate=fps, images=images,
            num_frames=settings["frames"])
        encode_media_segments(silent(chunks), fps=fps, output_path=settings["output"], video_chunks_number=None)
    return {"frames": int(frames), "fps": fps, "size": size, "seed": settings["seed"],
            "generate_s": round(time.perf_counter() - started, 3), "sampling_s": sampling,
            "torch_peak_bytes": int(torch.cuda.max_memory_allocated()), "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__}


def main(argv=None):
    words = sys.argv[1:] if argv is None else argv
    if len(words) != 1:
        raise SystemExit("usage: ltx_generate.py settings.json")
    settings = read_settings(words[0])
    report = generate(settings)
    Path(settings["report"]).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Runs upstream's generate.py for one image and one prompt, inside the
recipe's environment, with the checkout as the working folder.

    python drive.py --request clip/request.json

Upstream's command takes the prompt as an argument, where any process
list shows it. Here the prompt is read from a file and handed to
upstream's own argument parser inside this process, so the command line
names only the request file. Everything else is upstream's `main()`.

Four things are done around it, each because the command has no option
for it:

    one process               upstream's file sets up torch's distributed
                              state as it is imported and is started with
                              torchrun; the five variables torchrun sets
                              for a single process are set here instead
    guidance and flow shift   upstream reads them from its table of
                              defaults (PIPELINE_CONFIGS); the request's
                              values are written into that table
    the text encoder's load   upstream reads all 8 billion weights as
                              float32 and halves them afterwards, which
                              is 33 GB of system memory for a moment;
                              asking for half precision at the load gives
                              the same numbers in half the room
    timing                    the pipeline call is timed apart from the
                              loading, and torch's peak is read after it

Standard library only until `main` runs. modelpnt copies this file next
to the entry script.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

# What `torchrun --nproc_per_node=1` puts in the environment of its one
# worker. Upstream's device mesh opens a process group from them.
ONE_PROCESS = {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1", "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "29500"}
OFFLOAD = {
    # What upstream calls each choice: --offloading and --group_offloading.
    "model": ("true", "false"),
    "group": ("true", "true"),
    "none": ("false", "false"),
}


def arguments(request, prompt):
    """Upstream's own options for this request. Super resolution would
    load a second 33 GB transformer, the rewriter calls a hosted model,
    and the generation config file would hold the prompt: all off."""
    offloading, grouped = OFFLOAD[request["offload"]]
    words = [
        # One word, so a prompt that starts with a dash is still the prompt.
        f"--prompt={prompt}",
        "--image_path", request["image"],
        "--resolution", request["resolution"],
        "--model_path", request["model_path"],
        "--num_inference_steps", str(request["steps"]),
        "--video_length", str(request["frames"]),
        "--seed", str(request["seed"]),
        "--output_path", request["output"],
        "--sr", "false", "--rewrite", "false", "--save_generation_config", "false",
        "--offloading", offloading, "--group_offloading", grouped,
    ]
    if request["variant"] == "cfg-distilled":
        words += ["--cfg_distilled", "true"]
    if request["variant"] == "step-distilled":
        words += ["--enable_step_distill", "true"]
    return words


def set_guidance(table, request):
    """The two sampling settings upstream's command cannot be given."""
    entry = table[request["transformer"]]
    entry.update(guidance_scale=float(request["guidance"]), flow_shift=float(request["flow_shift"]))
    return entry


def load_text_encoder_in_half(encoders, half):
    """Stand in for AutoModel in upstream's text encoder module only, so
    its one load asks for the precision upstream converts to next."""
    plain = encoders.AutoModel.from_pretrained

    class HalfPrecision:
        @staticmethod
        def from_pretrained(path, **options):
            options.setdefault("torch_dtype", half)
            return plain(path, **options)

    encoders.AutoModel = HalfPrecision


def time_pipeline(pipeline, facts, torch, clock=time.perf_counter):
    """Time the pipeline's call (text encoding, sampling, decoding) and
    read torch's own peak for it."""
    plain = pipeline.__call__

    def timed(self, *args, **options):
        torch.cuda.reset_peak_memory_stats()
        started = clock()
        result = plain(self, *args, **options)
        facts["pipeline_s"] = round(clock() - started, 3)
        facts["torch_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        facts["torch_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        return result

    pipeline.__call__ = timed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--request", required=True, help="the JSON file run.py wrote for this run")
    request = json.loads(Path(parser.parse_args(argv).request).read_text(encoding="utf-8"))
    prompt = Path(request["prompt_file"]).read_text(encoding="utf-8").strip()
    # The checkout, not this file's folder, is where upstream's modules are.
    sys.path[0] = os.getcwd()
    sys.argv = ["generate.py", *arguments(request, prompt)]

    for name, value in ONE_PROCESS.items():
        os.environ.setdefault(name, value)

    started = time.perf_counter()
    import torch

    import generate  # upstream's file: importing it sets up its single-GPU state
    from hyvideo.commons import PIPELINE_CONFIGS
    import hyvideo.models.text_encoders as encoders
    from hyvideo.pipelines.hunyuan_video_pipeline import HunyuanVideo_1_5_Pipeline

    facts = {"sampling": set_guidance(PIPELINE_CONFIGS, request)}
    load_text_encoder_in_half(encoders, torch.float16)
    time_pipeline(HunyuanVideo_1_5_Pipeline, facts, torch)
    generate.main()
    facts["total_s"] = round(time.perf_counter() - started, 3)
    Path(request["facts"]).write_text(json.dumps(facts, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

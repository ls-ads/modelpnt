"""Start upstream's generate.py inside this process, so the prompt is read
from a file and never put on a command line, and so the run can say what
upstream's own command does not: the seed it drew, how long loading and
sampling took, and the most memory torch and the process held.

    python wan_driver.py FACTS.json PROMPT.txt --task i2v-A14B ...

Run in upstream's checkout, on the recipe's environment. Everything after
the two paths is upstream's own argument list, parsed by upstream's own
parser; `--prompt` is added here from the file. Nothing of upstream's is
changed: its `generate(args)` runs as `python generate.py` would run it.
"""
import json
import logging
import os
from pathlib import Path
import sys
import time


def timed(times, name, function):
    """`function`, with the seconds its last call took kept under `name`."""
    def wrapper(*args, **kwargs):
        started = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            times[name] = round(time.perf_counter() - started, 3)
    return wrapper


def without(prompt):
    """A log filter that drops any line repeating the prompt: upstream logs
    its whole argument list and the prompt itself, and the log is kept."""
    return lambda record: prompt not in record.getMessage()


def peak_rss_bytes():
    """The most memory this process has held, by the kernel's own count
    (kilobytes on Linux), or None where nothing can say."""
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    except (ImportError, OSError):
        return None


def main(argv):
    facts_path, prompt_path, *words = argv
    prompt = Path(prompt_path).read_text(encoding="utf-8").strip()
    sys.path.insert(0, os.getcwd())
    sys.argv = ["generate.py", *words, "--prompt", prompt]
    logging.getLogger().addFilter(without(prompt))

    import torch

    import generate
    import wan
    from wan.modules import attention

    times = {}
    wan.WanI2V.__init__ = timed(times, "load_s", wan.WanI2V.__init__)
    wan.WanI2V.generate = timed(times, "sample_s", wan.WanI2V.generate)
    args = generate._parse_args()
    generate.generate(args)
    facts = dict(
        times, seed=int(args.base_seed), frames=int(args.frame_num), steps=int(args.sample_steps),
        shift=float(args.sample_shift), guide_scale=args.sample_guide_scale, solver=args.sample_solver,
        offload_model=bool(args.offload_model), convert_model_dtype=bool(args.convert_model_dtype),
        t5_cpu=bool(args.t5_cpu),
        flash_attention=3 if attention.FLASH_ATTN_3_AVAILABLE else 2 if attention.FLASH_ATTN_2_AVAILABLE else 0,
        torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        host_peak_rss_bytes=peak_rss_bytes(),
    )
    Path(facts_path).write_text(json.dumps(facts, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

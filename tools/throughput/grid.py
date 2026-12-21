"""Matched A100 grid. Each trial reuses one resident on an isolated session."""
import argparse
from itertools import product
import json
from pathlib import Path
import random
import time

from tools.throughput.saturate import check
from tools.throughput.sweep import measure
from tools.throughput.trellis import CASES, run

CONTROL = (1, 1, 0, 0, 1)


def design():
    # Balanced fractional factorial. Every pair of binary levels occurs four times.
    rows = [(1+a, (4*(1+b), 1+c, d, a ^ b ^ c, 1+(b ^ c ^ d)))
            for a, b, c, d in product((0, 1), repeat=4)]
    random.Random(42).shuffle(rows)
    # Check the previous best and its simultaneous two-stream counterpart early.
    return [(2, (16, 1, 0, 0, 1)), (1, (16, 2, 0, 1, 2)), *rows]


def validate(r, config, runtime, calls):
    if tuple(r["config"]) != config or r["phase"] != "complete":
        raise ValueError("wrong grid receipt")
    indices = []
    for row in r["batches"]:
        size = len(row["indices"])
        if not 0 < size <= config[0] or not 0 <= row["slot"] < config[1]:
            raise ValueError("invalid lane or batch")
        if not row["start"] <= row["flow_start"] <= row["flow_end"] <= row["end"]:
            raise ValueError("invalid stream timing")
        indices.extend(row["indices"])
        if runtime != "torch":
            calls.append(row["backend"]["calls"])
            check(runtime, dict(width=size, backend=row["backend"]), calls[-1])
        elif row.get("backend"):
            raise ValueError("expected native encoder")
    expected = list(range(r["width"]))
    if sorted(indices) != expected or sorted(x["index"] for x in r["exports"]) != expected:
        raise ValueError("missing member")
    if runtime != "torch" and sorted(calls) != list(range(1, len(calls)+1)):
        raise ValueError("missing or duplicate encoder calls")


def benchmark(args, submit, collect, warm):
    calls = []
    validate(warm, CONTROL, args.runtime, calls)
    seen = {}
    start = time.monotonic()

    def trial(stage, depth, config, count):
        packet = min(count, max(16, config[0]*config[1]))
        def receive(ticket):
            receipt = collect(ticket)
            validate(receipt, config, args.runtime, calls)
            return receipt
        cell = measure(CASES*(count//4), depth, packet, lambda group: submit(group, config), receive)
        cell.update(stage=stage, runtime=args.runtime, config=config, count=count, offset=args.offset)
        with (args.out/"grid.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(cell, allow_nan=False), file=f)
        rate = count*60/cell["seconds"]
        print(stage, config, depth, rate, flush=True)
        seen[depth, config] = rate

    trial("control", 1, CONTROL, 8)
    for depth, config in design()[args.offset:]:
        if time.monotonic()-start+400 >= args.budget:
            return
        trial("sample", depth, config, 32)
    if time.monotonic()-start+400 < args.budget:
        q, cfg = max(((q, cfg) for q, cfg in seen if cfg != CONTROL), key=seen.get)
        trial("repeat", q, cfg, 32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    for key in ("exe", "db", "recipe", "inputs", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--runtime", required=True, choices=("torch", "onnx", "trt"))
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--offset", type=int, choices=range(len(design())), default=0,
                        help="skip completed sample windows after a fresh serial control")
    parser.add_argument("--yes", required=True, action="store_true")
    args = parser.parse_args()
    args.warm_config = CONTROL
    run(args, benchmark)

"""Adaptive resident throughput search. One isolated runtime per session."""
import argparse
import json
from pathlib import Path
from time import monotonic

from tools.throughput.trellis import CASES, run
from tools.throughput.sweep import measure


def check(runtime, receipt, expected):
    info = receipt.get("backend", {})
    if runtime == "torch":
        if info:
            raise ValueError("unexpected compiled backend")
    elif (info.get("runtime") != runtime or info.get("width") != receipt["width"]
          or info.get("calls") != expected or info.get("precision") != "fp32"
          or info.get("gate") not in ("pass", "latency") or info.get("encoder_width") != 1
          or not info.get("graph_sha256")):
        raise ValueError("incorrect encoder receipt")


def active(cell):
    return sum(row["receipt"]["end"]-row["receipt"]["start"] for row in cell["records"])


def search(trial):
    """Double width until two misses, memory pressure, time limit or width cap."""
    trial(1, 1, 8, "control")
    candidates = []
    misses = 0
    best = 0
    reason = "width cap"
    for width in (4, 8, 16, 32, 64):
        count = max(16, width*2)
        if width >= 32:
            count = width
        cell = trial(min(2, count//width), width, count, "width")
        if not cell:
            reason = "time budget"
            break
        speed = count*60/active(cell)
        candidates.append((speed, width))
        misses = 0 if speed > best*1.02 else misses+1
        best = max(best, speed)
        if misses >= 2:
            reason = "two widths without 2% active improvement"
            break
        if any(2*r["receipt"]["peak_reserved_bytes"] > .9*r["receipt"]["device_free_before_bytes"]
               for r in cell["records"]):
            reason = "next width memory guard"
            break
    if not candidates:
        raise ValueError("no completed candidate")
    _, width = max(candidates)
    # Fill a longer queue at the fastest worker width, then challenge the
    # best delivered rate again. Short windows include fill and drain.
    ranked = []
    for depth in (2, 4, 8):
        count = max(16, width*max(4, depth))
        cell = trial(depth, width, count, "depth")
        if not cell:
            break
        ranked.append((count*60/cell["seconds"], depth))
        if depth == 4 and ranked[-1][0] < ranked[0][0]*.95:
            break
    if ranked:
        _, depth = max(ranked)
        trial(depth, width, max(16, width*max(4, depth)), "repeat")
    return dict(width_stop=reason, selected=width)


def sweep(args, submit, collect, warm):
    counter = 1
    check(args.runtime, warm, counter)
    deadline = monotonic()+args.budget
    estimate = 25

    def receive(ticket):
        nonlocal counter
        result = collect(ticket)
        counter += 1
        check(args.runtime, result, counter)
        return result

    def trial(depth, width, count, stage):
        nonlocal estimate
        if count*estimate+120 > deadline-monotonic():
            return None
        cell = measure(CASES*(count//4), depth, width, submit, receive)
        cell.update(stage=stage, count=count, runtime=args.runtime)
        estimate = max(15, min(35, 1.25*cell["seconds"]/count))
        with (args.out / "cells.jsonl").open("a", encoding="utf8") as out:
            print(json.dumps(cell, allow_nan=False), file=out)
        print(stage, depth, width, count, count*60/cell["seconds"], flush=True)
        return cell

    summary = search(trial)
    (args.out / "summary.json").write_text(json.dumps(summary), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    for key in ("exe", "db", "recipe", "inputs", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--runtime", required=True, choices=("torch", "onnx", "trt"))
    parser.add_argument("--budget", type=int, required=True, choices=range(300, 10001), metavar="SECONDS")
    parser.add_argument("--yes", required=True, action="store_true")
    run(parser.parse_args(), sweep)

"""Verify receipts and compare each output to its reference and serial controls."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import median

from PIL import Image

from tools.eval3d.evaluate import evaluate
from tools.throughput.appearance import drift, surface
from tools.throughput.quality import rates, regressions
from tools.throughput.sweep import grid
from tools.throughput.trellis import CASES, digest, verify

DEFECTS = ("degenerate", "duplicates", "boundary", "nonmanifold", "inconsistent")
UV = ("missing_uv", "collapsed_uv_triangles", "outside_unit_square")
RULES = dict(rgb_mae=(-1, .01), matched=(1, .01), f_at_02=(1, .01), mean_iou=(1, .01), p95_distance=(-1, .005),
             **{key: (-1, 0) for key in DEFECTS+UV})


def score(path, ref):
    mesh = evaluate(path, ref)
    mat = mesh["candidate"]["materials"]
    if (not mat["textured_primitives"] or any(size != [512, 512] for size in mat["base_color_sizes"])
            or not 100 <= mesh["topology"]["triangles"] <= 800):
        raise ValueError("export contract")
    return {**{k: mesh["shape"][k] for k in ("f_at_02", "mean_iou", "p95_distance")},
            **{k: mesh["topology"][k] for k in DEFECTS+("triangles", "components", "euler")},
            **{k: mat[k] for k in UV}}


def build(folder, inputs, runtime=None):
    items = CASES*2
    controls = defaultdict(list)
    first = {}
    cases = {c: Image.open(inputs / (c+".png")).copy() for c in CASES}
    cells = []
    seen, sessions = set(), set()
    lines = (folder / "cells.jsonl").read_text().splitlines()
    if runtime:
        from tools.throughput.saturate import check
        if not lines:
            raise ValueError("empty sweep")
        order = [(json.loads(line)["depth"], json.loads(line)["width"]) for line in lines]
        if order[0] != (1, 1) or (1, 1) in order[1:]:
            raise ValueError("need a unique serial control")
    else:
        order = grid(len(items))
    graphs = set()
    for line, (q, b) in zip(lines, order, strict=True):
        cell = json.loads(line)
        if runtime:
            if (cell["runtime"] != runtime or cell["count"] % 4 or cell["count"] < 8
                    or cell["count"] > 512 or b not in (1, 4, 8, 16, 32, 64) or q not in (1, 2, 4, 8)):
                raise ValueError("unexpected saturation cell")
            items = CASES*(cell["count"]//4)
        records = cell["records"]
        if (cell["depth"], cell["width"], len(records)*b) != (q, b, len(items)):
            raise ValueError("incomplete grid")
        outputs, jobs = [], []
        for i, record in enumerate(records):
            r = record["receipt"]
            job = r["job"]
            if job in seen or not re.fullmatch("pj-[a-f0-9]{12}", job) or record["offset"] != i*b:
                raise ValueError("wrong job or order")
            seen.add(job)
            path = folder / job
            info = json.loads((path / "result.json").read_bytes())
            sessions.add((info["session_id"], info["serving"]["pid"], info["gpu"]["name"]))
            if len(sessions) != 1 or [int(info["params"][p]) for p in
                                      ("seed", "decimation_target", "texture_size")] != [42, 700, 512]:
                raise ValueError("workload changed")
            names = items[i*b:i*b+b]
            expected = verify(path, info["session_id"], job, folder / f"{len(seen):03}.png",
                              [cases[c] for c in names])
            if r != dict(position=r["position"], **expected):
                raise ValueError("receipt changed")
            jobs.append(dict(position=r["position"], sent=record["sent"], received=record["received"],
                             sample_s=r["sample_s"], worker_s=r["end"]-r["start"], peak_bytes=r["peak"]))
            if runtime:
                check(runtime, r, len(seen)+1)
                facts = r.get("backend", {})
                graphs.add((facts.get("graph_sha256"), facts.get("version")))
                if len(graphs) != 1:
                    raise ValueError("changed graph or runtime")
                jobs[-1].update(backend=facts, reserved=r["peak_reserved_bytes"],
                                free=r["device_free_before_bytes"])
            for j, case in enumerate(names):
                scores = score(path / f"{j:02}.glb", inputs / (case+".ply"))
                points = surface(path / f"{j:02}.glb")
                scores.update(drift(first.setdefault(case, points), points))
                if q == b == 1:
                    controls[case].append(scores)
                    flags = []
                else:
                    flags = regressions(scores, controls[case], RULES)
                outputs.append(dict(case=case, sha256=r["members"][j]["mesh"], scores=scores, flags=flags))
        cells.append(dict(depth=q, width=b, seconds=cell["seconds"], jobs=jobs, members=outputs,
                          sampler_per_min=60*len(items)/sum(j["sample_s"] for j in jobs),
                          worker_per_min=60*len(items)/sum(j["worker_s"] for j in jobs),
                          median_f=median(o["scores"]["f_at_02"] for o in outputs),
                          median_iou=median(o["scores"]["mean_iou"] for o in outputs),
                          **rates(cell, [o["flags"] for o in outputs])))
        if runtime:
            cells[-1]["stage"] = cell["stage"]
    return dict(schema="modelpnt.throughput.v1", model="trellis2-512", runtime=runtime or "torch", seed=42,
                device=sessions.pop()[2], rules=RULES, cells=cells,
                inputs={name: digest((inputs / name).read_bytes()) for c in CASES for name in (c+".png", c+".ply")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "inputs", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--runtime", choices=("torch", "onnx", "trt"))
    args = parser.parse_args()
    args.output.write_text(json.dumps(build(args.folder, args.inputs, args.runtime), allow_nan=False, indent=2)+"\n",
                           encoding="utf8")

"""Offline checks for matched resident scheduler experiments."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import median

from PIL import Image

from tools.throughput.appearance import drift, surface
from tools.throughput.grid import CONTROL, design, validate
from tools.throughput.quality import rates, regressions
from tools.throughput.report import RULES, score
from tools.throughput.trellis import CASES, digest, verify


def overlap(left, right):
    return max(0., min(left[1], right[1])-max(left[0], right[0]))


def timing(r):
    batches, exports = r["batches"], r["exports"]
    flows = [(b["flow_start"], b["flow_end"]) for b in batches]
    writers = [(e["cpu_start"], e["end"]) for e in exports]
    def simultaneous(windows):
        return sum(overlap(a,b) for i,a in enumerate(windows) for b in windows[:i])
    return dict(widths=[len(row["indices"]) for row in batches],
                lanes=len({row["slot"] for row in batches}),
                simultaneous_flow_s=simultaneous(flows), simultaneous_writer_s=simultaneous(writers),
                export_during_flow=any(overlap(f, (e["start"], e["end"])) > 0 for f in flows for e in exports),
                worker_s=r["end"]-r["start"], peak_bytes=r["peak"], reserved_bytes=r["peak_reserved_bytes"],
                position=r["position"])


def build(folder, inputs, runtime, cache=None):
    cases = {c: Image.open(inputs / (c+".png")).copy() for c in CASES}
    hashes = {name: digest((inputs/name).read_bytes()) for c in CASES for name in (c+".png", c+".ply")}
    lines = (folder/"grid.jsonl").read_text().splitlines()
    offset = json.loads(lines[0]).get("offset", 0) if lines else 0
    if offset not in range(len(design())) or not lines or len(lines) > len(design())-offset+2:
        raise ValueError("unexpected window count")
    seen, residents, encoders = set(), set(), set()
    controls, first, calls, cells = defaultdict(list), {}, [1], []
    order = [(1, CONTROL)] + design()[offset:]
    for index, line in enumerate(lines):
        cell = json.loads(line)
        if cell.get("offset", 0) != offset:
            raise ValueError("changed schedule offset")
        q, config = cell["depth"], tuple(cell["config"])
        packet = min(cell["count"], max(16, config[0]*config[1]))
        if index == len(order):
            leader = max(cells[1:], key=lambda c: c["per_min"])
            order.append((leader["depth"], tuple(leader["config"])))
        stage = "control" if not index else "repeat" if index == len(design())-offset+1 else "sample"
        if ((q, config) != order[index] or cell["runtime"] != runtime or cell["stage"] != stage
                or cell["count"] != (32 if index else 8) or cell["width"] != packet
                or packet*len(cell["records"]) != cell["count"]):
            raise ValueError("wrong grid order or workload")
        jobs, members = [], []
        for record in cell["records"]:
            r = record["receipt"]
            job = r["job"]
            if job in seen or not re.fullmatch("pj-[a-f0-9]{12}", job):
                raise ValueError("unexpected ticket")
            seen.add(job)
            path = folder/job
            info = json.loads((path/"result.json").read_bytes())
            residents.add((info["session_id"], info["serving"]["pid"]))
            if (len(residents) != 1 or info["gpu"]["name"] != "NVIDIA A100-SXM4-80GB"
                    or [int(info["params"][p]) for p in ("seed", "decimation_target", "texture_size")] != [42,700,512]):
                raise ValueError("incomparable worker")
            names = CASES*(packet//4)
            expected = verify(path, info["session_id"], job, folder/f"{len(seen):03}.png",
                              [cases[c] for c in names])
            if dict(position=r["position"], **expected) != r:
                raise ValueError("changed receipt")
            validate(r, config, runtime, calls)
            for row in r["batches"]:
                facts = row.get("backend", {})
                encoders.add((facts.get("graph_sha256"), facts.get("version")))
            if len(encoders) != 1:
                raise ValueError("inconsistent encoder")
            jobs.append(dict(sent=record["sent"], received=record["received"], **timing(r)))
            for i, case in enumerate(names):
                mesh = path/f"{i:02}.glb"
                sha = r["members"][i]["mesh"]
                if case not in first:
                    first[case] = sha, surface(mesh)
                key = (sha, hashes[case+".ply"], first[case][0])
                if cache is None or key not in cache:
                    scores = score(mesh, inputs/(case+".ply"))
                    scores.update(drift(first[case][1], surface(mesh)))
                    if cache is not None:
                        cache[key] = scores
                else:
                    scores = cache[key]
                if index == 0:
                    controls[case].append(scores)
                    flags = []
                else:
                    flags = regressions(scores, controls[case], RULES)
                members.append(dict(case=case, sha256=sha, scores=scores, flags=flags))
        perf = rates(cell, [m["flags"] for m in members])
        if not index:
            perf.update(passing_per_min=None, flagged=None)
        cells.append(dict(stage=stage, depth=q, config=config, seconds=cell["seconds"], jobs=jobs,
                          members=members, worker_per_min=60*len(members)/sum(j["worker_s"] for j in jobs),
                          median_f=median(m["scores"]["f_at_02"] for m in members),
                          median_iou=median(m["scores"]["mean_iou"] for m in members), **perf))
    graph, version = encoders.pop()
    return dict(schema="modelpnt.resident-grid.v1", model="trellis2-512", device="NVIDIA A100-SXM4-80GB",
                runtime=runtime, version=version or "2.6.0", graph_sha256=graph, seed=42, inputs=hashes,
                rules=RULES, cells=cells, offset=offset, complete=len(lines) == len(design())-offset+2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "inputs", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--runtime", required=True, choices=("torch", "onnx", "trt"))
    args = parser.parse_args()
    result = build(args.folder, args.inputs, args.runtime)
    args.output.write_bytes((json.dumps(result, indent=2, allow_nan=False)+"\n").encode())

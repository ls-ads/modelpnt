"""Build a public aggregate and per-output report. Exclude private session metadata."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median

from tools.eval3d.evaluate import evaluate
from tools.trellis_accel.matrix import schedule
from tools.trellis_pilot.qualification import receipt


def build(folder, inputs):
    jobs = [json.loads(line) for line in (folder / "jobs.jsonl").read_text().splitlines()]
    if len(jobs) != 17 or len({row["job"] for row in jobs}) != 17:
        raise ValueError("expected a warm-up and 16 unique jobs")
    rows, workloads, sessions, graphs = [], {}, set(), set()
    baselines = {}
    for entry, (index, case, backend) in zip(jobs, schedule(), strict=True):
        if (entry["index"], entry["case"], entry["backend"]) != (index, case, backend):
            raise ValueError("matrix order")
        path = folder / entry["job"]
        if path.resolve().parent != folder.resolve():
            raise ValueError("job folder outside matrix")
        facts = receipt(path)
        info = json.loads((path / "result.json").read_bytes())
        probe = info["generate_timings"]["encoder"]
        sessions.add((info["session_id"], info["serving"]["pid"]))
        graphs.add(probe["graph_sha256"])
        if (len(sessions) != 1 or len(graphs) != 1 or info["job_id"] != entry["job"]
                or info["source_sha256"] != hashlib.sha256((inputs / (case+".png")).read_bytes()).hexdigest()
                or probe["selected"] != backend or probe["matrix_index"] != index
                or probe["calls"] != index + 1 or probe["requested"] != "trt-fp32"
                or any(probe["candidates"][k]["gate"] not in ("pass", "latency") for k in ("onnx", "trt"))
                or workloads.setdefault(case, facts["workload"]) != facts["workload"]):
            raise ValueError("incomparable runs")
        if index == 0:
            warmup = {key: probe[key] for key in ("device", "torch", "cuda", "baseline", "repeats",
                      "candidates", "graph_sha256", "first_probe_s", "install")}
            continue
        candidate = path / "candidate.glb"
        mesh = evaluate(candidate, inputs / (case+".ply"))
        prop = info["validation"]["prop"]
        if (int(info["params"]["seed"]) != 42 or int(info["params"]["texture_size"]) != 512
                or int(info["params"]["decimation_target"]) != 700 or prop["texture_size"] != 512
                or prop["embedded_pngs"] < 1 or prop["triangles"] != mesh["topology"]["triangles"]):
            raise ValueError("unexpected export settings or texture receipt")
        rows.append(dict(index=index, case=case, backend=backend, input_sha256=info["source_sha256"],
                         sample_s=facts["sample_s"], export_s=facts["export_s"], worker_s=facts["worker_s"],
                         mesh=mesh, embedded_pngs=prop["embedded_pngs"]))
        if backend == "torch":
            baselines.setdefault(case, candidate)
    results = defaultdict(list)
    for row, entry in zip(rows, jobs[1:], strict=True):
        baseline = baselines[row["case"]]
        candidate = folder / entry["job"] / "candidate.glb"
        if candidate != baseline:
            row["vs_first_torch"] = evaluate(candidate, baseline, align=False)["shape"]
        results[row["backend"]].append(row)
    summary = {}
    for runtime, group in results.items():
        pairs = [r["vs_first_torch"]["f_at_02"] for r in group if "vs_first_torch" in r]
        summary[runtime] = dict(samples=len(group), paired_samples=len(pairs),
            median_sample_s=median(r["sample_s"] for r in group),
            median_worker_s=median(r["worker_s"] for r in group),
            median_f=median(r["mesh"]["shape"]["f_at_02"] for r in group),
            median_iou=median(r["mesh"]["shape"]["mean_iou"] for r in group),
            median_vs_first_torch_f=median(pairs),
            open_meshes=sum(r["mesh"]["topology"]["boundary"] > 0 for r in group))
    return dict(schema="modelpnt.benchmark.v1", model="trellis2-512", component="DINOv3 encoder",
                seed=42, texture_size=512, decimation_target=700, warmup=warmup, summary=summary, outputs=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("inputs", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.folder, args.inputs), indent=2, allow_nan=False))

"""Combine public per-resident reports without counting repeats as new profiles."""
import argparse
import json
from pathlib import Path
from statistics import mean

from tools.throughput.grid import design

RUNTIMES = ("torch", "onnx", "trt")


def summarize(reports):
    shared = {}
    by_runtime = {runtime: {} for runtime in RUNTIMES}
    order = design()
    for report in reports:
        for key in ("seed", "model", "device", "inputs", "rules"):
            if shared.setdefault(key, report[key]) != report[key]:
                raise ValueError("unmatched workload")
        runtime = report["runtime"]
        index = report.get("offset", 0)
        if report["cells"][0]["stage"] != "control":
            raise ValueError("missing controls")
        for cell in report["cells"][1:]:
            if cell["stage"] == "repeat":
                continue
            if (cell["stage"] != "sample" or cell["outputs"] != 32 or cell["flagged"] is None
                    or index in by_runtime[runtime] or (cell["depth"], tuple(cell["config"])) != order[index]):
                raise ValueError("duplicate, ungraded or mismatched sample")
            by_runtime[runtime][index] = cell
            index += 1
    common = sorted(set.intersection(*(set(entries) for entries in by_runtime.values())))
    if not common:
        raise ValueError("no shared samples")
    rows = []
    for i in common:
        group = [by_runtime[runtime][i] for runtime in RUNTIMES]
        rows.append(dict(profile=i+1, depth=order[i][0], config=order[i][1],
                         mean_per_min=mean(c["per_min"] for c in group),
                         mean_passing_per_min=mean(c["passing_per_min"] for c in group),
                         flags=sum(c["flagged"] for c in group),
                         raw={k: c["per_min"] for k, c in zip(RUNTIMES, group)},
                         passing={k: c["passing_per_min"] for k, c in zip(RUNTIMES, group)}))
    return dict(schema="modelpnt.grid-summary.v1", samples={k: len(v) for k,v in by_runtime.items()},
                shared=len(rows), planned=len(order), profiles=rows,
                raw_leader=max(rows, key=lambda r: r["mean_per_min"])["profile"],
                passing_leader=max(rows, key=lambda r: r["mean_passing_per_min"])["profile"],
                clean=[r["profile"] for r in rows if r["flags"] == 0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize([json.loads(path.read_bytes()) for path in args.reports]),
                     indent=2, allow_nan=False))

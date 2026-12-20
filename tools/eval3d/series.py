"""Compare outputs from any local mesh generator. Read a private JSON manifest."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import re

from tools.eval3d.evaluate import evaluate


def summarize(manifest):
    root = manifest.resolve().parent
    config = json.loads(manifest.read_bytes())
    labels = [config["model"], config["revision"], config["hardware"], config["baseline"]]
    if not 1 <= len(config["runs"]) <= 512:
        raise ValueError("supply 1 to 512 outputs")
    rows, inputs, references, baseline = [], {}, {}, {}
    for item in config["runs"]:
        case, backend = item["case"], item["backend"]
        labels.extend([case, backend])
        if any(not isinstance(x, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_. +()-]{0,99}", x)
               for x in labels):
            raise ValueError("invalid public label")
        if type(item["seconds"]) not in (int, float) or not math.isfinite(item["seconds"]) or item["seconds"] <= 0:
            raise ValueError("positive elapsed seconds required")
        if item["actual_backend"] != backend:
            raise ValueError("record fallback results separately")
        def local(key):
            path = (root / item[key]).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError("expected a local file under the manifest directory")
            return path
        with local("input").open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        mesh = evaluate(local("output"), local("reference"))
        if (inputs.setdefault(case, digest) != digest or
                references.setdefault(case, mesh["reference"]["sha256"]) != mesh["reference"]["sha256"]):
            raise ValueError("different inputs or references for the same case")
        rows.append(dict(case=case, backend=backend, seconds=item["seconds"], input_sha256=digest, mesh=mesh))
        if backend == config["baseline"]:
            baseline.setdefault(case, local("output"))
    summary = {}
    backends = sorted({r["backend"] for r in rows})
    for backend in backends:
        group = [r for r in rows if r["backend"] == backend]
        counts = [sum(r["case"] == case for r in group) for case in inputs]
        if len(set(counts)) != 1 or min(counts) < (2 if backend == config["baseline"] else 1):
            raise ValueError("balance all cases and repeat the baseline")
        summary[backend] = dict(n=len(group), median_seconds=median(r["seconds"] for r in group),
                                median_f=median(r["mesh"]["shape"]["f_at_02"] for r in group),
                                median_iou=median(r["mesh"]["shape"]["mean_iou"] for r in group))
    if config["baseline"] not in backends:
        raise ValueError("missing baseline")
    seen = set()
    for r, item in zip(rows, config["runs"], strict=True):
        case = r["case"]
        if case not in seen and r["backend"] == config["baseline"]:
            seen.add(case)
        else:
            r["vs_first_baseline"] = evaluate(root/item["output"], baseline[case], align=False)["shape"]
    return dict(schema="modelpnt.mesh-series.v1", model=config["model"], revision=config["revision"],
                hardware=config["hardware"], baseline=config["baseline"], summary=summary, outputs=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    print(json.dumps(summarize(parser.parse_args().manifest), indent=2, allow_nan=False))

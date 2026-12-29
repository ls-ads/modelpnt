"""Evaluate trusted diagnostic mesh pairs in the private Colab workspace."""
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np
from safetensors.numpy import load_file
import trimesh

import evaluate


def pairs(folder):
    """Match every variant to its own serial reference, in stable order."""
    inputs = {}
    for path in sorted(folder.glob("*.safetensors")):
        match = re.fullmatch(r"([01])-([a-z][a-z0-9_]{0,31})\.safetensors", path.name)
        if match is None or path.is_symlink() or not 0 < path.stat().st_size <= 256*1024**2:
            raise ValueError("invalid surface snapshot")
        index, tag = match.groups()
        inputs.setdefault(int(index), {})[tag] = path
    if set(inputs) != {0, 1} or inputs[0].keys() != inputs[1].keys():
        raise ValueError("incomplete photo pair")
    if "native_serial" not in inputs[0] or len(inputs[0]) < 2:
        raise ValueError("missing baseline or candidate")
    return inputs


def surface(path, output):
    data = load_file(path)
    v, f = data["vertices"], data["faces"]
    if (v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all()
            or f.ndim != 2 or f.shape[1] != 3 or not 0 < len(f) <= 2_000_000
            or f.dtype.kind not in "iu" or f.min() < 0 or f.max() >= len(v)):
        raise ValueError("invalid triangle data")
    mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
    mesh.export(output)
    return evaluate.load(output)


def score(folder, scratch):
    for index, paths in pairs(folder).items():
        reference, meta = surface(paths["native_serial"], scratch/"reference.ply")
        for name, path in paths.items():
            if name == "native_serial":
                mesh, info = reference, meta
            else:
                mesh, info = surface(path, scratch/"candidate.ply")
            topology = evaluate.topology(mesh)
            shape = evaluate.compare(mesh, reference, align=False)
            yield dict(index=index, route=name, sha256=info["sha256"],
                       extent=round(info["original_max_extent"], 6),
                       f_at_02=round(shape["f_at_02"], 6), p95=round(shape["p95_distance"], 6),
                       mean_iou=round(shape["mean_iou"], 6),
                       **{key: topology[key] for key in ("triangles", "boundary", "nonmanifold", "components")})


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        for row in score(Path(sys.argv[1]), Path(temp)):
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), flush=True)

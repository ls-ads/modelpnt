"""Offline qualification from collected TRELLIS worker receipts. Never contacts a provider."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median
import struct


def check(test, message):
    if not test:
        raise ValueError(message)


def geometry(data):
    """Count edges after welding identical positions across texture seams."""
    magic, version, total, size, kind = struct.unpack_from("<4sIII4s", data)
    check((magic, version, total, kind) == (b"glTF", 2, len(data), b"JSON"), "GLB header")
    doc = json.loads(data[20:20+size])
    length, kind = struct.unpack_from("<I4s", data, 20+size)
    buf = memoryview(data)[28+size:]
    check(kind == b"BIN\x00" and len(buf) == length and len(doc["buffers"]) == 1, "GLB buffer")
    check(doc.get("materials") and doc.get("images") and all(
        "uri" not in part for key in ("images", "buffers") for part in doc[key]), "external media")

    def read(index, vector):
        acc = doc["accessors"][index]
        view = doc["bufferViews"][acc["bufferView"]]
        check(view["buffer"] == 0 and "sparse" not in acc, "unsupported accessor")
        if vector:
            check(acc["type"] == "VEC3" and acc["componentType"] == 5126, "position type")
            fmt = struct.Struct("<fff")
        else:
            check(acc["type"] == "SCALAR", "index type")
            fmt = struct.Struct({5121:"<B", 5123:"<H", 5125:"<I"}[acc["componentType"]])
        stride = view.get("byteStride", fmt.size)
        start = view.get("byteOffset", 0)
        offset = acc.get("byteOffset", 0)
        count = acc["count"]
        check(0 < count <= 3000000 and 0 <= start and offset >= 0 and stride >= fmt.size and
              offset + (count-1)*stride + fmt.size <= view["byteLength"] <= length-start, "buffer bounds")
        for i in range(count):
            yield fmt.unpack_from(buf, start+offset+i*stride)

    edges = Counter()
    vertices = {}
    faces = collapsed = 0
    for mesh in doc["meshes"]:
        for p in mesh["primitives"]:
            check(p.get("mode", 4) == 4 and "TEXCOORD_0" in p["attributes"] and "material" in p,
                  "expected textured triangles")
            ids = []
            for point in read(p["attributes"]["POSITION"], True):
                check(all(math.isfinite(x) for x in point), "nonfinite position")
                ids.append(vertices.setdefault(point, len(vertices)))
            indices = [ids[i] for i, in read(p["indices"], False)]
            check(len(indices) % 3 == 0, "incomplete face")
            for i in range(0, len(indices), 3):
                a, b, c = indices[i:i+3]
                faces += 1
                if len({a, b, c}) != 3:
                    collapsed += 1
                    continue
                for x, y in ((a,b), (b,c), (c,a)):
                    edges[min(x,y), max(x,y)] += 1
    check(edges and faces > collapsed, "empty geometry")
    return dict(triangles=faces, positions=len(vertices), collapsed_faces=collapsed,
                boundary_edges=sum(n == 1 for n in edges.values()),
                nonmanifold_edges=sum(n > 2 for n in edges.values()))


def receipt(folder):
    info = json.loads((folder / "result.json").read_bytes())
    check(info["recipe"] == "trellis2-512", "wrong recipe")
    for name in ("candidate.glb", "validation.json", "preview-030.png", "preview-210.png"):
        data = (folder / name).read_bytes()
        check(info["outputs"][name] == {"bytes":len(data), "sha256":sha256(data).hexdigest()}, "digest mismatch")
        if name.endswith(".png"):
            check(data.startswith(b"\x89PNG\r\n\x1a\n"), "preview")
        elif name.endswith(".glb"):
            shape = geometry(data)
        else:
            quality = json.loads(data)
    check(quality["header_ok"] and quality["geometry"]["faces"] == shape["triangles"], "triangle count")
    timing = info["generate_timings"]
    stages = {k:info["stages"][k]["seconds"] for k in ("generate","preview","validate")}
    seconds = dict(sample_s=timing["sample_s"], export_s=timing["export_s"], load_s=timing["load_s"],
                   worker_s=sum(stages.values()))
    check(all(math.isfinite(v) and v >= 0 for v in [*seconds.values(), *stages.values()]), "timing")
    check(re.fullmatch("[0-9a-f]{64}", info["source_sha256"]), "source identity")
    key = [info["source_sha256"], info["gpu"]["name"], info["params"], info["revisions"]]
    return dict(workload=sha256(json.dumps(key,sort_keys=True).encode()).hexdigest(),
                glb_sha256=info["outputs"]["candidate.glb"]["sha256"],
                degenerate_faces=quality["geometry"]["degenerate_faces"],
                watertight=quality["geometry"]["watertight"], **shape, **seconds)


def startup(session):
    """Only measurements, never local paths, tenant details or provider IDs."""
    check(session["recipe"] == "trellis2-512", "wrong session recipe")
    ready = session["ready_after_s"]
    prep = session["prepare"]
    check(prep["step"] == "ready", "session not ready")
    stages = prep["prepared"]["stages"]
    data = {"requested_to_ready_s": ready, "prepare_s": prep["ready_after_s"],
            "install_s": stages["install"]["seconds"], "weights_s": stages["weights"]["seconds"],
            "load_s": prep["prepared"]["serving"]["load_s"]}
    check(all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in data.values()),
          "bad preparation measurement")
    check(ready >= data["prepare_s"], "inconsistent clocks")
    transfers = {}
    for name, label in (("native-pack.zip", "native"), ("dino/model.safetensors", "encoder")):
        row = session.get("weight_transfers", {}).get(name)
        if row is None:
            continue
        route, n, seconds = row["source"], row["bytes"], row["elapsed_s"]
        check(route in ("ssh","gcs","huggingface") and type(n) is int and n > 0 and
              type(seconds) in (float, int) and math.isfinite(seconds) and seconds > 0, "bad transfer")
        transfers[label] = dict(route=route, bytes=n, seconds=round(seconds, 3),
                                MB_per_s=round(n/seconds/1e6, 3))
    return dict(**data, transfers=transfers)


def compare(folders, elapsed=None, hourly=None, failures=0):
    rows = [receipt(p) for p in folders]
    check(rows and len({r["workload"] for r in rows}) == 1, "incomparable workloads")
    check(type(failures) is int and failures >= 0, "failure count")
    result = dict(successes=len(rows), failures=failures, measurements=rows)
    for key in ("sample_s","export_s","load_s","worker_s"):
        result[key] = median(r[key] for r in rows)
    if elapsed is not None or hourly is not None:
        check(all(v is not None and math.isfinite(v) and v > 0 for v in (elapsed, hourly)), "cost inputs")
        result["estimated_usd_per_success"] = round(hourly*elapsed/3600/len(rows), 6)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--session", type=Path, help="Local JSON from a ready podsession show")
    parser.add_argument("--elapsed-s", type=float)
    parser.add_argument("--hourly-usd", type=float)
    parser.add_argument("--failures", type=int, default=0)
    args = parser.parse_args()
    report = compare(args.folders,args.elapsed_s,args.hourly_usd,args.failures)
    if args.session:
        session = json.loads(args.session.read_bytes())
        for folder in args.folders:
            info = json.loads((folder / "result.json").read_bytes())
            check(info["session_id"] == session["session_id"], "different session")
        report["startup"] = startup(session)
    print(json.dumps(report, indent=2))

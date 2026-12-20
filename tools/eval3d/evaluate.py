"""Offline evaluation of trusted local triangle meshes, independent of the generator."""
import argparse
import hashlib
import io
import itertools
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import trimesh

SAMPLES = 16384
SIZE = 256


def materials(scene):
    """Validate UV coordinates and decode embedded base color textures."""
    result = dict(textured_primitives=0, missing_uv=0, collapsed_uv_triangles=0,
                  outside_unit_square=0, base_color_sizes=[])
    for part in scene.geometry.values():
        tex = part.visual
        uv = getattr(tex, "uv", None)
        if uv is None:
            result["missing_uv"] += 1
            continue
        if uv.shape != (len(part.vertices), 2) or not np.isfinite(uv).all():
            raise ValueError("bad texture coordinates")
        result["outside_unit_square"] += int(((uv < 0) | (uv > 1)).any(axis=1).sum())
        a, b, c = uv[part.faces].transpose(1, 0, 2)
        u, v = b-a, c-a
        result["collapsed_uv_triangles"] += int((np.abs(u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]) < 1e-14).sum())
        image = getattr(tex.material, "baseColorTexture", None)
        if image is not None:
            image.load()
            result["textured_primitives"] += 1
            result["base_color_sizes"].append(list(image.size))
    return result


def load(path):
    fmt = path.suffix[1:].lower()
    if fmt not in ("glb", "ply", "obj", "stl") or not 0 < path.stat().st_size <= 256*1024**2:
        raise ValueError("expected local GLB, PLY, OBJ or STL up to 256 MiB")
    data = path.read_bytes()
    if fmt == "glb":
        magic, version, total, size, tag = struct.unpack_from("<4sIII4s", data)
        if (magic, version, total, tag) != (b"glTF", 2, len(data), b"JSON"):
            raise ValueError("invalid GLB")
        doc = json.loads(data[20:20+size])
        if any("uri" in item for key in ("buffers", "images") for item in doc.get(key, [])):
            raise ValueError("embedded assets only")
        if any(n.get("skin") is not None for n in doc.get("nodes", [])):
            raise ValueError("bake skinned meshes to a static pose first")
    scene = trimesh.load_scene(io.BytesIO(data), file_type=fmt, resolver={}, process=False,
                               skip_materials=(fmt != "glb"), allow_remote=False)
    if not scene.geometry or any(not isinstance(g, trimesh.Trimesh) for g in scene.geometry.values()):
        raise ValueError("export the surface as triangles first")
    mesh = scene.to_mesh()
    if not 0 < len(mesh.faces) <= 2000000 or not np.isfinite(mesh.vertices).all():
        raise ValueError("invalid or oversized mesh")
    if mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices):
        raise ValueError("bad vertex index")
    mesh.remove_unreferenced_vertices()
    scale = float(max(mesh.extents))
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("no extent")
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    mesh.apply_scale(1/scale)
    if not np.isfinite(mesh.area) or mesh.area <= 0:
        raise ValueError("no surface")
    meta = dict(sha256=hashlib.sha256(data).hexdigest(), original_max_extent=scale)
    if fmt == "glb":
        meta["materials"] = materials(scene)
    return mesh, meta


def topology(mesh):
    points, ids = np.unique(mesh.vertices, axis=0, return_inverse=True)
    f = ids.reshape(-1)[mesh.faces]
    good = mesh.area_faces > 1e-14
    faces, unique = np.unique(np.sort(f[good], axis=1), axis=0, return_index=True)
    directed = f[good][unique][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges, inv, n = np.unique(np.sort(directed, axis=1), axis=0, return_counts=True, return_inverse=True)
    signs = np.bincount(inv.reshape(-1), weights=np.sign(directed[:, 1]-directed[:, 0]))
    used, ij = np.unique(edges, return_inverse=True)
    i, j = ij.reshape(-1, 2).T
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(used), len(used)))
    return dict(triangles=len(f), positions=len(points), components=int(connected_components(
        graph, directed=False, return_labels=False)), degenerate=int((~good).sum()),
        duplicates=int(good.sum()-len(faces)), boundary=int((n == 1).sum()),
        nonmanifold=int((n > 2).sum()), inconsistent=int(((n == 2) & (signs != 0)).sum()),
        euler=len(used)-len(edges)+len(faces))


def rotations():
    for axes in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            mat = np.eye(3)[list(axes)] * np.array(signs)[:, None]
            if np.linalg.det(mat) > 0:
                yield mat


def mask(mesh, rotation, axes):
    canvas = Image.new("1", (SIZE, SIZE))
    draw = ImageDraw.Draw(canvas)
    xy = ((mesh.vertices @ rotation)[:, axes]+.5)*(SIZE-1)
    for tri in xy[mesh.faces]:
        draw.polygon(tri.reshape(-1).tolist(), fill=1)
    return np.asarray(canvas)


def distances(a, b):
    return cKDTree(b).query(a)[0], cKDTree(a).query(b)[0]


def compare(candidate, reference, align=True):
    a, b = [trimesh.sample.sample_surface(m, SAMPLES, seed=42)[0] for m in (candidate, reference)]
    score = compare_points(a, b, align)
    rotation = np.asarray(score["axis_rotation"])
    ious = []
    for axes in ((0, 1), (0, 2), (1, 2)):
        x, y = mask(candidate, rotation, axes), mask(reference, np.eye(3), axes)
        ious.append(float((x & y).sum()/(x | y).sum()))
    return dict(score, silhouette_iou=ious, mean_iou=float(np.mean(ious)))


def compare_points(a, b, align=True):
    def cost(rot):
        return sum(d.mean() for d in distances(a[:1024] @ rot, b[:1024]))
    rotation = min(rotations(), key=cost) if align else np.eye(3)
    da, db = distances(a @ rotation, b)
    p, r = float((da <= .02).mean()), float((db <= .02).mean())
    return dict(axis_rotation=rotation.astype(int).tolist(), mean_distance=float((da.mean()+db.mean())/2),
                p95_distance=float(np.percentile(np.r_[da, db], 95)), precision=p, recall=r,
                f_at_02=2*p*r/(p+r) if p+r else 0.)


def point_set(path):
    if path.suffix.lower() in (".ply", ".xyz") and 0 < path.stat().st_size <= 256*1024**2:
        data = path.read_bytes()
        if path.suffix.lower() == ".xyz":
            points = np.loadtxt(io.BytesIO(data), usecols=(0, 1, 2), ndmin=2)
        else:
            obj = trimesh.load(io.BytesIO(data), file_type="ply", resolver={}, process=False)
            if isinstance(obj, trimesh.points.PointCloud):
                points = np.asarray(obj.vertices)
            else:
                points = None
        if points is not None:
            if len(points) < 3 or not np.isfinite(points).all():
                raise ValueError("invalid point cloud")
            low, high = points.min(axis=0), points.max(axis=0)
            scale = float(max(high-low))
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("invalid point bounds")
            subset = np.random.default_rng(42).choice(len(points), min(SAMPLES, len(points)), replace=False)
            return (points[subset] - (high+low)/2)/scale, dict(
                sha256=hashlib.sha256(data).hexdigest(), original_max_extent=scale, points=len(points))
    mesh, identity = load(path)
    return trimesh.sample.sample_surface(mesh, SAMPLES, seed=42)[0], identity


def evaluate_points(path, reference, align=True):
    candidate, meta = point_set(path)
    target, ref = point_set(reference)
    return dict(schema="modelpnt.points.v1", candidate=meta, reference=ref,
                shape=compare_points(candidate, target, align))


def evaluate(path, reference=None, align=True):
    mesh, meta = load(path)
    report = dict(schema="modelpnt.mesh.v1", candidate=meta, topology=topology(mesh))
    if reference is not None:
        ref, identity = load(reference)
        report.update(reference=identity, reference_topology=topology(ref), shape=compare(mesh, ref, align))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--fixed-axes", action="store_true")
    parser.add_argument("--points", action="store_true", help="compare XYZ, PLY points or sampled mesh surfaces")
    args = parser.parse_args()
    if args.points and args.reference is None:
        parser.error("--points requires --reference")
    run = evaluate_points if args.points else evaluate
    print(json.dumps(run(args.candidate, args.reference, not args.fixed_axes), indent=2, allow_nan=False))

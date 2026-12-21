"""Measure texture drift at nearby surface points independently of UV packing."""
import numpy as np
from scipy.spatial import cKDTree
import trimesh

from tools.eval3d.evaluate import load, SAMPLES


def surface(path):
    mesh, _ = load(path)
    xyz, faces = trimesh.sample.sample_surface(mesh, SAMPLES, seed=42)
    weights = trimesh.triangles.points_to_barycentric(mesh.triangles[faces], xyz)
    uv = (mesh.visual.uv[mesh.faces[faces]] * weights[:, :, None]).sum(axis=1)
    if not np.isfinite(uv).all():
        raise ValueError("invalid sampled UV")
    texture = np.asarray(mesh.visual.material.baseColorTexture.convert("RGB"), dtype=float)
    h, w = texture.shape[:2]
    x, y = np.rint(uv.clip(0, 1)*[w-1, h-1]).astype(int).T
    return xyz, texture[h-1-y, x] / 255


def drift(first, second):
    def directed(a, b):
        distance, match = cKDTree(b[0]).query(a[0])
        close = distance <= .02
        if not close.any():
            raise ValueError("no matching surface")
        return np.abs(a[1][close]-b[1][match[close]]).mean(), close.mean()

    error, coverage = np.mean([directed(first, second), directed(second, first)], axis=0)
    return dict(rgb_mae=float(error), matched=float(coverage))

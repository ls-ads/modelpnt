"""Render original, deterministic RGBA test objects and independent reference geometry."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw
import trimesh as tm

CASES = ("round", "ring", "steps", "table")


def solid(x, y, z, occupied):
    axes = [x, y, z]
    vertices, faces = [], []
    for cell in sorted(occupied):
        for axis in range(3):
            u, v = (axis+1) % 3, (axis+2) % 3
            for side in (-1, 1):
                neighbor = list(cell)
                neighbor[axis] += side
                if tuple(neighbor) in occupied:
                    continue
                base = len(vertices)
                for a, b in [(0, 0), (1, 0), (1, 1), (0, 1)]:
                    idx = list(cell)
                    idx[axis] += int(side > 0)
                    idx[u] += a
                    idx[v] += b
                    vertices.append([axes[i][idx[i]] for i in range(3)])
                for tri in [(0, 1, 2), (0, 2, 3)]:
                    faces.append([base+j for j in tri[::side]])
    return tm.Trimesh(vertices, faces)


def objects():
    yield tm.creation.icosphere(subdivisions=3)
    ring = tm.creation.torus(major_radius=.73, minor_radius=.24)
    ring.apply_transform(tm.transformations.rotation_matrix(np.pi/2, [1, 0, 0]))
    yield ring
    yield solid([0, .6, 1.2, 1.8, 2.4], [0, .4, .8, 1.2, 1.6], [0, 1.25],
                {(i, j, 0) for i in range(4) for j in range(i+1)})
    yield solid([0, .18, 1.82, 2], [0, 1.35, 1.55], [0, .18, 1.12, 1.3],
                {(i, 1, j) for i in range(3) for j in range(3)}
                | {(i, 0, j) for i in [0, 2] for j in [0, 2]})


def render(folder):
    folder.mkdir(exist_ok=False, parents=True)
    for case, mesh in zip(CASES, objects(), strict=True):
        assert mesh.is_volume
        mesh.apply_translation(-mesh.bounds.mean(axis=0))
        mesh.apply_transform(tm.transformations.euler_matrix(.38, .34, 0, axes="syxz"))
        mesh.apply_translation(-mesh.bounds.mean(axis=0))
        mesh.apply_scale(1/max(mesh.extents))
        mesh.export(folder / (case + ".ply"))
        image = Image.new("RGBA", (1536, 1536))
        draw = ImageDraw.Draw(image)
        for i in np.argsort(mesh.triangles_center[:, 2], kind="stable"):
            if mesh.face_normals[i, 2] <= 0:
                continue
            xy = 768 + mesh.triangles[i, :, :2] * [1240, -1240]
            intensity = .48 + .52*max(0, mesh.face_normals[i] @ [-.4, .68, .6])
            color = tuple(int(k*intensity) for k in (241, 154, 68))
            draw.polygon([tuple(p) for p in xy], fill=color)
        image.resize((512, 512), Image.Resampling.LANCZOS).save(folder / (case + ".png"))


if __name__ == "__main__":
    render(Path(sys.argv[1]))

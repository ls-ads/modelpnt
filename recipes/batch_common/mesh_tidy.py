"""Make a retopology model's mesh hold together before it is handed on.

What the autoregressive retopology models write is a list of triangles
they predicted one at a time. Measured on their outputs: the vertices are
already shared, but a whole part can come out inside out (its triangles
all wound the wrong way, so a renderer that culls back faces shows it as
missing), a few triangles can be wound against their neighbours, and a
few small gaps are left where the model never closed the surface. This
pass repairs what can be repaired without inventing shape:

    merges vertices that sit on the same point;
    drops triangles with no area and triangles listed twice;
    winds every triangle the same way as its neighbours, part by part;
    turns each part outward, by the sign of the volume it encloses;
    closes holes of a few edges by a fan from one corner;

and counts the mesh's faults before and after, so the record says what
the model made and what was changed. Larger holes and edges shared by
more than two triangles are counted and left: closing them would be a
guess about shape.

numpy only: trimesh's own repair functions need networkx, which the
retopology environments do not install.
"""
from collections import defaultdict, deque

import numpy as np

# A hole of at most this many edges is closed. A creature's gaps worth
# closing blind are slivers; anything larger is a missing piece of shape.
SMALL_HOLE = 8
# Points closer than this share one vertex, as a fraction of the mesh's size.
WELD = 1e-6


def faults(vertices, faces):
    """What is wrong with a triangle mesh, counted."""
    vertices, faces = np.asarray(vertices, float), np.asarray(faces, np.int64).reshape(-1, 3)
    edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    _, uses = np.unique(edges, axis=0, return_counts=True)
    open_edges, crowded = int((uses == 1).sum()), int((uses > 2).sum())
    return {
        "vertices": int(len(vertices)),
        "faces": int(len(faces)),
        "open_edges": open_edges,
        "non_manifold_edges": crowded,
        "against_neighbour_edges": against_neighbours(faces),
        "parts": len(parts(faces)),
        "watertight": open_edges == 0 and crowded == 0 and len(faces) > 0,
        "volume": round(float(enclosed(vertices, faces)), 9),
    }


def against_neighbours(faces):
    """Edges whose two triangles both run along it the same way: one of
    the two is wound backwards."""
    directed = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    _, uses = np.unique(directed, axis=0, return_counts=True)
    return int((uses > 1).sum())


def weld(vertices, faces):
    """One vertex for every point, and the faces renumbered onto them."""
    if not len(vertices):
        return vertices, faces
    size = float(np.ptp(vertices, axis=0).max()) or 1.0
    keys = np.round(vertices / (size * WELD)).astype(np.int64)
    _, first, index = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    return vertices[first], index.reshape(-1)[faces]


def prune(vertices, faces):
    """Without triangles of no area or with a repeated corner, without a
    triangle listed twice, and without vertices no triangle uses."""
    corners = vertices[faces]
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    distinct = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])
    faces = faces[distinct & (area > 0)]
    _, once = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    faces = faces[np.sort(once)]
    used, renumbered = np.unique(faces, return_inverse=True)
    return vertices[used], renumbered.reshape(-1, 3)


def neighbours(faces):
    """For each manifold edge, the two triangles on it."""
    on_edge = defaultdict(list)
    for face, (a, b, c) in enumerate(faces.tolist()):
        for edge in ((a, b), (b, c), (c, a)):
            on_edge[(min(edge), max(edge))].append(face)
    return {edge: found for edge, found in on_edge.items() if len(found) == 2}


def parts(faces):
    """Triangles joined across shared edges, as lists of face numbers."""
    linked = defaultdict(list)
    for first, second in neighbours(faces).values():
        linked[first].append(second)
        linked[second].append(first)
    seen, found = np.zeros(len(faces), bool), []
    for start in range(len(faces)):
        if seen[start]:
            continue
        seen[start], part, queue = True, [], deque([start])
        while queue:
            face = queue.popleft()
            part.append(face)
            for other in linked[face]:
                if not seen[other]:
                    seen[other] = True
                    queue.append(other)
        found.append(part)
    return found


def runs_along(face, a, b):
    """Whether the triangle goes from a to b, rather than b to a."""
    return (face[0], face[1]) == (a, b) or (face[1], face[2]) == (a, b) or (face[2], face[0]) == (a, b)


def wind_alike(faces):
    """Every triangle wound as the first of its part is: a neighbour that
    runs along a shared edge the same way is turned over."""
    faces = faces.copy()
    linked = defaultdict(list)
    for (a, b), (first, second) in neighbours(faces).items():
        linked[first].append((second, a, b))
        linked[second].append((first, a, b))
    seen = np.zeros(len(faces), bool)
    for start in range(len(faces)):
        if seen[start]:
            continue
        seen[start], queue = True, deque([start])
        while queue:
            face = queue.popleft()
            for other, a, b in linked[face]:
                if seen[other]:
                    continue
                seen[other] = True
                if runs_along(faces[face], a, b) == runs_along(faces[other], a, b):
                    faces[other] = faces[other][::-1]
                queue.append(other)
    return faces


def enclosed(vertices, faces):
    """The signed volume the triangles enclose, about their centre:
    negative when they face inward."""
    if not len(faces):
        return 0.0
    corners = vertices[faces] - vertices[faces].reshape(-1, 3).mean(axis=0)
    return float(np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum() / 6.0)


def outward(vertices, faces):
    """Each part turned over when it encloses a negative volume."""
    faces = faces.copy()
    for part in parts(faces):
        if enclosed(vertices, faces[part]) < 0:
            faces[part] = faces[part][:, ::-1]
    return faces


def holes(faces):
    """The boundary loops, each as its vertices in order, walked the way
    the triangles around it run. A boundary that branches is left out."""
    directed = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    keys = np.sort(directed, axis=1)
    _, inverse, uses = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    boundary = directed[uses[inverse.reshape(-1)] == 1]
    following = defaultdict(list)
    for a, b in boundary.tolist():
        following[a].append(b)
    loops, used = [], set()
    for a, b in boundary.tolist():
        if (a, b) in used or len(following[a]) != 1:
            continue
        loop, here = [a], b
        used.add((a, b))
        while here != a and len(following[here]) == 1 and here not in loop and len(loop) <= SMALL_HOLE:
            used.add((here, following[here][0]))
            loop.append(here)
            here = following[here][0]
        if here == a:
            loops.append(loop)
    return loops


def close_small_holes(faces):
    """Each hole of at most SMALL_HOLE edges closed by a fan from its first
    corner, wound against the boundary so it faces as its neighbours do."""
    added = []
    for loop in holes(faces):
        if 3 <= len(loop) <= SMALL_HOLE:
            added += [(loop[0], loop[i + 1], loop[i]) for i in range(1, len(loop) - 1)]
    if not added:
        return faces, 0
    return np.vstack([faces, np.asarray(added, np.int64)]), len(added)


def turned(before, after):
    """How many triangles run the other way round than they did."""
    return int(sum(not runs_along(new, old[0], old[1]) for old, new in zip(before.tolist(), after.tolist())))


def tidy(vertices, faces):
    """The repaired mesh as (vertices, faces), and what was found and done."""
    vertices = np.asarray(vertices, float).reshape(-1, 3)
    faces = np.asarray(faces, np.int64).reshape(-1, 3)
    before = faults(vertices, faces)
    vertices, faces = weld(vertices, faces)
    merged = before["vertices"] - len(vertices)
    vertices, kept = prune(vertices, faces)
    facing = outward(vertices, wind_alike(kept))
    faces, filled = close_small_holes(facing)
    return vertices, faces, {
        "before": before,
        "after": faults(vertices, faces),
        "merged_vertices": merged,
        "dropped_faces": before["faces"] - len(kept),
        "turned_faces": turned(kept, facing),
        "hole_faces_added": filled,
    }

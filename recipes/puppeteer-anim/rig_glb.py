"""A rigged GLB in, upstream's mesh.obj and rig.txt out; upstream's motion
in, the same GLB with a skeleton animation out.

Puppeteer's animation stage reads a mesh as OBJ and a rig in RigNet's
text form, and writes one rotation per joint and frame in a skeleton of
its own making: every joint's rest orientation is the identity and a
child sits at its rest offset from its parent. Nothing upstream writes a
file a game can load. This module is both conversions:

    load_rig       the GLB's one skinned mesh in its rest pose, its
                   joints and their parents, read with numpy alone
    proxy          a decimated copy for the optimiser, which rasterises
                   every face for every pixel of every frame
    write_inputs   mesh.obj, material.mtl, texture.png, rig.txt
    motion_globals upstream's forward kinematics, replayed
    animate        the input GLB with one animation added: nothing else
                   in it is touched, so the mesh and its skin are kept
    read_animation the animation read back and played, to say what moves

numpy is imported at the top: the launcher's Python never imports this
file, only the recipe's own environment does. scipy, PIL and
fast_simplification are imported where they are used.
"""
import json
from pathlib import Path
import struct

import numpy as np

COMPONENTS = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
# A joint is "moving" past this turn, and an appendage past this share of
# the skeleton's size. Both are for the report, not for the animation.
MOVED_DEGREES = 2.0
MOVED_SHARE = 0.02


# --- reading a GLB ---------------------------------------------------------

def read_glb(path):
    """(document, binary chunk) of a binary glTF file."""
    data = Path(path).read_bytes()
    if len(data) < 20 or data[:4] != b"glTF" or struct.unpack_from("<I", data, 8)[0] != len(data):
        raise ValueError(f"{Path(path).name} is not a complete GLB file")
    length, kind = struct.unpack_from("<I4s", data, 12)
    if kind != b"JSON":
        raise ValueError("the GLB does not start with a JSON chunk")
    document = json.loads(data[20:20 + length])
    rest = 20 + length
    binary = b""
    if rest < len(data):
        size, kind = struct.unpack_from("<I4s", data, rest)
        if kind == b"BIN\x00":
            binary = data[rest + 8:rest + 8 + size]
    return document, binary


def write_glb(path, document, binary):
    text = json.dumps(document, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    binary = bytes(binary) + b"\x00" * (-len(binary) % 4)
    total = 12 + 8 + len(text) + 8 + len(binary)
    with Path(path).open("wb") as out:
        out.write(struct.pack("<4sII", b"glTF", 2, total))
        out.write(struct.pack("<I4s", len(text), b"JSON") + text)
        out.write(struct.pack("<I4s", len(binary), b"BIN\x00") + binary)


def accessor(document, binary, index):
    """One accessor as a float or integer array, rows by element."""
    spec = document["accessors"][index]
    if "sparse" in spec or "bufferView" not in spec:
        raise ValueError("the GLB uses a sparse or empty accessor, which this recipe does not read")
    view = document["bufferViews"][spec["bufferView"]]
    if view.get("buffer", 0) != 0:
        raise ValueError("the GLB keeps data outside its own binary chunk")
    kind = np.dtype(COMPONENTS[spec["componentType"]])
    width = WIDTHS[spec["type"]]
    start = view.get("byteOffset", 0) + spec.get("byteOffset", 0)
    stride = view.get("byteStride") or kind.itemsize * width
    rows = np.ndarray((spec["count"], width), dtype=kind, buffer=binary, offset=start,
                      strides=(stride, kind.itemsize)).copy()
    if spec.get("normalized") and kind.kind in "iu":
        rows = np.maximum(rows / np.iinfo(kind).max, -1.0)
    return rows


def local_matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    matrix = np.eye(4)
    matrix[:3, :3] = rotation_matrix(xyzw_to_wxyz(np.array(node.get("rotation", [0, 0, 0, 1.0])))) \
        * np.array(node.get("scale", [1.0, 1.0, 1.0]))
    matrix[:3, 3] = node.get("translation", [0.0, 0.0, 0.0])
    return matrix


def parents_of(document):
    parent = {}
    for index, node in enumerate(document.get("nodes", [])):
        for child in node.get("children", []):
            parent[child] = index
    return parent


def world_matrices(document, local=None):
    """Every node's world matrix. `local` overrides some nodes' own."""
    nodes, parent = document.get("nodes", []), parents_of(document)
    done = {}

    def world(index):
        if index not in done:
            own = local[index] if local and index in local else local_matrix(nodes[index])
            done[index] = world(parent[index]) @ own if index in parent else own
        return done[index]

    return [world(index) for index in range(len(nodes))]


# --- quaternions, scalar first as upstream writes them ---------------------

def xyzw_to_wxyz(q):
    return np.concatenate([q[..., 3:], q[..., :3]], axis=-1)


def rotation_matrix(q):
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = (q[..., i] for i in range(4))
    rows = [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]
    return np.stack(rows, axis=-1).reshape(q.shape[:-1] + (3, 3))


def quaternion_xyzw(matrix):
    """A rotation matrix as glTF's (x, y, z, w)."""
    m = matrix
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = 2 * np.sqrt(trace + 1)
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4]
    else:
        i = int(np.argmax([m[0, 0], m[1, 1], m[2, 2]]))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(max(1 + m[i, i] - m[j, j] - m[k, k], 1e-12))
        q = [0.0, 0.0, 0.0, (m[k, j] - m[j, k]) / s]
        q[i], q[j], q[k] = s / 4, (m[j, i] + m[i, j]) / s, (m[k, i] + m[i, k]) / s
    q = np.array(q, dtype=np.float64)
    return q / np.linalg.norm(q)


# --- the rig ---------------------------------------------------------------

def load_rig(path):
    """The GLB's one skinned mesh, in its rest pose and in world space.

    Refuses what the conversion cannot carry: no skin, several skins, a
    skeleton with more than one root. Returns a dict of arrays."""
    document, binary = read_glb(path)
    skins = document.get("skins") or []
    if len(skins) != 1:
        raise ValueError(f"rigged.glb has {len(skins)} skins: this recipe animates exactly one skeleton")
    skin = skins[0]
    joint_nodes = list(skin["joints"])
    count = len(joint_nodes)
    world = world_matrices(document)
    rest = np.stack([world[node] for node in joint_nodes])
    inverse_bind = (accessor(document, binary, skin["inverseBindMatrices"]).reshape(count, 4, 4).transpose(0, 2, 1)
                    if "inverseBindMatrices" in skin else np.tile(np.eye(4), (count, 1, 1)))
    parent_node = parents_of(document)
    order = {node: at for at, node in enumerate(joint_nodes)}
    parents = []
    for node in joint_nodes:
        above = parent_node.get(node)
        while above is not None and above not in order:
            above = parent_node.get(above)
        parents.append(order[above] if above is not None else -1)
    roots = [at for at, above in enumerate(parents) if above < 0]
    if len(roots) != 1:
        raise ValueError(f"the skeleton has {len(roots)} root joints: upstream's rig format has exactly one")

    positions, faces, uvs, joints, weights, materials = [], [], [], [], [], []
    offset = 0
    for node in document.get("nodes", []):
        if node.get("skin") != 0 or "mesh" not in node:
            continue
        for primitive in document["meshes"][node["mesh"]]["primitives"]:
            attributes = primitive.get("attributes", {})
            if primitive.get("mode", 4) != 4 or not {"POSITION", "JOINTS_0", "WEIGHTS_0"} <= set(attributes):
                continue
            points = accessor(document, binary, attributes["POSITION"]).astype(np.float64)
            index = (accessor(document, binary, primitive["indices"]).reshape(-1) if "indices" in primitive
                     else np.arange(len(points)))
            positions.append(points)
            faces.append(index.reshape(-1, 3).astype(np.int64) + offset)
            joints.append(accessor(document, binary, attributes["JOINTS_0"]).astype(np.int64))
            weights.append(accessor(document, binary, attributes["WEIGHTS_0"]).astype(np.float64))
            uvs.append(accessor(document, binary, attributes["TEXCOORD_0"]).astype(np.float64)
                       if "TEXCOORD_0" in attributes else np.zeros((len(points), 2)))
            materials.append((primitive.get("material"), len(points)))
            offset += len(points)
    if not positions:
        raise ValueError("rigged.glb has no triangle mesh with JOINTS_0 and WEIGHTS_0 bound to its skin")
    positions, joints, weights = np.concatenate(positions), np.concatenate(joints), np.concatenate(weights)
    dense = np.zeros((len(positions), count))
    np.add.at(dense, (np.arange(len(positions))[:, None], joints), weights)
    total = dense.sum(axis=1, keepdims=True)
    if (total <= 0).any():
        raise ValueError("rigged.glb has vertices with no skin weight at all")
    dense /= total
    # The rest pose as a viewer shows it: each vertex through its joints'
    # rest world matrices. Usually that is the stored position unchanged.
    skinning = rest @ inverse_bind
    homogeneous = np.concatenate([positions, np.ones((len(positions), 1))], axis=1)
    posed = np.einsum("vj,jab,vb->va", dense, skinning, homogeneous)[:, :3]
    return {
        "document": document, "binary": binary, "joint_nodes": joint_nodes, "parents": parents, "root": roots[0],
        "rest": rest, "joint_positions": rest[:, :3, 3].copy(), "positions": posed,
        "faces": np.concatenate(faces), "uvs": np.concatenate(uvs), "weights": dense, "materials": materials,
    }


def vertex_colours(rig):
    """Each vertex's base colour, read from its material's texture at its
    own texture coordinate. The optimiser compares colours with the video."""
    from io import BytesIO

    from PIL import Image

    document, binary = rig["document"], rig["binary"]
    colours, start = np.full((len(rig["positions"]), 3), 0.6), 0
    for material, size in rig["materials"]:
        pbr = (document["materials"][material].get("pbrMetallicRoughness", {}) if material is not None else {})
        colour = np.array(pbr.get("baseColorFactor", [1, 1, 1, 1])[:3], dtype=np.float64)
        block = np.tile(colour, (size, 1))
        texture = pbr.get("baseColorTexture")
        if texture is not None:
            image = document["images"][document["textures"][texture["index"]]["source"]]
            view = document["bufferViews"][image["bufferView"]]
            begin = view.get("byteOffset", 0)
            pixels = np.asarray(Image.open(BytesIO(binary[begin:begin + view["byteLength"]])).convert("RGB")) / 255.0
            uv = rig["uvs"][start:start + size] % 1.0
            column = np.minimum((uv[:, 0] * pixels.shape[1]).astype(int), pixels.shape[1] - 1)
            row = np.minimum((uv[:, 1] * pixels.shape[0]).astype(int), pixels.shape[0] - 1)
            block = block * pixels[row, column]
        colours[start:start + size] = block
        start += size
    return colours


def proxy(rig, colours, target_faces):
    """A decimated copy of the mesh for the optimiser, on the same rig.

    Upstream rasterises without binning, every face against every pixel,
    four times an iteration for every frame; its own examples have two to
    four thousand faces. Vertices split at texture seams are welded first
    so the decimation does not tear there. Each proxy vertex takes the
    skin weights of the nearest original vertex, and each face one flat
    colour."""
    from scipy.spatial import cKDTree

    points, inverse = np.unique(np.round(rig["positions"], 6), axis=0, return_inverse=True)
    faces = inverse.reshape(-1)[rig["faces"]]
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
    if len(faces) > target_faces:
        import fast_simplification

        points, faces = fast_simplification.simplify(points.astype(np.float32), faces.astype(np.int32),
                                                     target_count=int(target_faces))
        points, faces = np.asarray(points, dtype=np.float64), np.asarray(faces, dtype=np.int64)
    _distance, nearest = cKDTree(rig["positions"]).query(points)
    return {"positions": points, "faces": faces, "weights": rig["weights"][nearest],
            "face_colours": colours[nearest][faces].mean(axis=1)}


def write_inputs(folder, rig, mesh):
    """Upstream's `objs` folder: mesh.obj with its material and a texture
    holding one texel block per face, and rig.txt in RigNet's form."""
    from PIL import Image

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    count = len(mesh["faces"])
    side = int(np.ceil(np.sqrt(count)))
    block = 2
    image = np.zeros((side * block, side * block, 3), dtype=np.uint8)
    rows, columns = np.divmod(np.arange(count), side)
    shades = np.clip(np.round(mesh["face_colours"] * 255), 0, 255).astype(np.uint8)
    for down in range(block):
        for across in range(block):
            image[rows * block + down, columns * block + across] = shades
    Image.fromarray(image).save(folder / "texture.png")
    (folder / "material.mtl").write_text(
        "newmtl surface\nKa 1.0 1.0 1.0\nKd 1.0 1.0 1.0\nKs 0.0 0.0 0.0\nmap_Kd texture.png\n", encoding="utf-8")
    lines = ["mtllib material.mtl", "usemtl surface"]
    lines += [f"v {x:.8f} {y:.8f} {z:.8f}" for x, y, z in mesh["positions"]]
    # OBJ counts v from the bottom of the image, the array from its top.
    u = (columns * block + block / 2) / (side * block)
    v = 1.0 - (rows * block + block / 2) / (side * block)
    lines += [f"vt {a:.6f} {b:.6f}" for a, b in zip(u, v)]
    lines += [f"f {a + 1}/{n + 1} {b + 1}/{n + 1} {c + 1}/{n + 1}" for n, (a, b, c) in enumerate(mesh["faces"])]
    (folder / "mesh.obj").write_text("\n".join(lines) + "\n", encoding="utf-8")

    text = [f"joints joint{at} {x:.8f} {y:.8f} {z:.8f}" for at, (x, y, z) in enumerate(rig["joint_positions"])]
    text.append(f"root joint{rig['root']}")
    for vertex, row in enumerate(mesh["weights"]):
        held = np.nonzero(row > 1e-6)[0]
        text.append(f"skin {vertex} " + " ".join(f"joint{at} {row[at]:.6f}" for at in held))
    text += [f"hier joint{above} joint{at}" for at, above in enumerate(rig["parents"]) if above >= 0]
    (folder / "rig.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    low, high = mesh["positions"].min(axis=0), mesh["positions"].max(axis=0)
    # Upstream moves the mesh into a unit cube by exactly these two.
    return {"centre": ((low + high) / 2).tolist(), "scale": float((high - low).max()),
            "proxy_vertices": len(mesh["positions"]), "proxy_faces": count}


# --- upstream's motion, replayed -------------------------------------------

def motion_globals(rig, centre, scale, local_quats, root_quats, root_pos):
    """What upstream's `RiggingModel.animate` does to each joint, as one
    rigid world-space matrix per frame and joint, (T, J, 4, 4): the matrix
    that carries the joint's rest pose, and every vertex bound to it, to
    its pose in that frame.

    Upstream works in the unit cube (x - centre) / scale. There each joint
    starts unrotated at its rest position; a child's rotation is its
    parent's times its own, and it sits at its parent's position plus its
    rotated rest offset. The whole body then takes the root rotation and
    translation about the cube's origin."""
    local_quats, root_quats, root_pos = (np.asarray(a, dtype=np.float64) for a in (local_quats, root_quats, root_pos))
    frames, count = local_quats.shape[:2]
    if count != len(rig["parents"]):
        raise ValueError(f"the motion has {count} joints and the rig {len(rig['parents'])}")
    centre = np.asarray(centre, dtype=np.float64)
    rest = (rig["joint_positions"] - centre) / scale
    local = rotation_matrix(local_quats)
    children = [[] for _ in range(count)]
    for at, above in enumerate(rig["parents"]):
        if above >= 0:
            children[above].append(at)
    turn, place = np.zeros((frames, count, 3, 3)), np.zeros((frames, count, 3))
    turn[:, rig["root"]], place[:, rig["root"]] = local[:, rig["root"]], rest[rig["root"]]
    queue = [rig["root"]]
    while queue:
        above = queue.pop(0)
        for at in children[above]:
            turn[:, at] = turn[:, above] @ local[:, at]
            place[:, at] = np.einsum("tab,b->ta", turn[:, above], rest[at] - rest[above]) + place[:, above]
            queue.append(at)
    whole = rotation_matrix(root_quats)
    turn_all = np.einsum("tab,tjbc->tjac", whole, turn)
    place_all = np.einsum("tab,tjb->tja", whole, place) + root_pos[:, None]
    # Seen from the rest pose: x -> R (x - rest) + place, in the unit cube;
    # then back out of the cube, where rotations are unchanged.
    shift = place_all - np.einsum("tjab,jb->tja", turn_all, rest)
    out = np.tile(np.eye(4), (frames, count, 1, 1))
    out[..., :3, :3] = turn_all
    out[..., :3, 3] = scale * shift + centre - np.einsum("tjab,b->tja", turn_all, centre)
    return out


def animate(source, target, rig, globals_, fps, name="puppeteer"):
    """Write `source` again with one animation added: a rotation track for
    every joint and a translation track where a joint's offset changes,
    which is the root. The mesh, skin, materials and images are the
    input's own bytes."""
    document, binary = json.loads(json.dumps(rig["document"])), bytearray(rig["binary"])
    binary += b"\x00" * (-len(binary) % 4)
    nodes, parent = document["nodes"], parents_of(document)
    frames = globals_.shape[0]
    static = world_matrices(document)
    posed = np.einsum("tjab,jbc->tjac", globals_, rig["rest"])
    order = {node: at for at, node in enumerate(rig["joint_nodes"])}

    def add(rows, kind, limits=False):
        rows = np.ascontiguousarray(rows, dtype="<f4")
        document["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": rows.nbytes})
        binary.extend(rows.tobytes())
        spec = {"bufferView": len(document["bufferViews"]) - 1, "componentType": 5126,
                "count": len(rows), "type": kind}
        if limits:
            spec.update(min=[float(rows.min())], max=[float(rows.max())])
        document["accessors"].append(spec)
        return len(document["accessors"]) - 1

    times = add(np.arange(frames) / float(fps), "SCALAR", limits=True)
    samplers, channels = [], []
    for at, node in enumerate(rig["joint_nodes"]):
        above = parent.get(node)
        if above is None:
            base = np.tile(np.eye(4), (frames, 1, 1))
        elif above in order:
            base = posed[:, order[above]]
        else:
            base = np.tile(static[above], (frames, 1, 1))
        local = np.linalg.inv(base) @ posed[:, at]
        turns = np.zeros((frames, 4))
        for frame in range(frames):
            axes = local[frame, :3, :3]
            turns[frame] = quaternion_xyzw(axes / np.linalg.norm(axes, axis=0, keepdims=True))
            # q and -q are one rotation; a player interpolates the short way
            # only if neighbours agree in sign.
            if frame and np.dot(turns[frame], turns[frame - 1]) < 0:
                turns[frame] = -turns[frame]
        tracks = [("rotation", turns, "VEC4")]
        moves = local[:, :3, 3]
        if at == rig["root"] or np.abs(moves - moves[0]).max() > 1e-5:
            tracks.append(("translation", moves, "VEC3"))
        for path, rows, kind in tracks:
            samplers.append({"input": times, "output": add(rows, kind), "interpolation": "LINEAR"})
            channels.append({"sampler": len(samplers) - 1, "target": {"node": node, "path": path}})
    document.setdefault("animations", []).append({"name": name, "samplers": samplers, "channels": channels})
    document["buffers"][0]["byteLength"] = len(binary)
    write_glb(target, document, binary)
    return {"frames": frames, "fps": float(fps), "channels": len(channels)}


# --- reading the animation back --------------------------------------------

def read_animation(path):
    """The last animation of a GLB, played at its own keyframes: how far
    each joint turns from the first frame, and which appendages (the
    chains that end in a leaf joint: legs, tail, head) carry their tip
    somewhere else relative to the root."""
    rig = load_rig(path)
    document, binary = rig["document"], rig["binary"]
    animations = document.get("animations") or []
    if not animations:
        raise ValueError("the output GLB has no animation")
    animation = animations[-1]
    order = {node: at for at, node in enumerate(rig["joint_nodes"])}
    tracks, times = {}, None
    for channel in animation["channels"]:
        sampler = animation["samplers"][channel["sampler"]]
        stamps = accessor(document, binary, sampler["input"]).reshape(-1)
        if times is not None and (len(stamps) != len(times) or not np.allclose(stamps, times)):
            raise ValueError("the animation's tracks do not share one set of keyframes")
        times = stamps
        tracks[(channel["target"]["node"], channel["target"]["path"])] = accessor(document, binary, sampler["output"])
    frames = len(times)
    if frames < 2 or not all(np.isfinite(rows).all() for rows in tracks.values()) or not (np.diff(times) > 0).all():
        raise ValueError("the animation needs two or more keyframes at rising times and finite values")
    nodes = document["nodes"]
    tips = np.zeros((frames, len(order), 3))
    turned = np.zeros(len(order))
    for frame in range(frames):
        local = {}
        for node in order:
            own = dict(nodes[node])
            for path in ("rotation", "translation", "scale"):
                if (node, path) in tracks:
                    own.pop("matrix", None)
                    own[path] = tracks[(node, path)][frame].tolist()
            local[node] = local_matrix(own)
        world = world_matrices(document, local)
        root_inverse = np.linalg.inv(world[rig["joint_nodes"][rig["root"]]])
        for node, at in order.items():
            tips[frame, at] = (root_inverse @ world[node])[:3, 3]
    for node, at in order.items():
        if (node, "rotation") in tracks:
            rows = tracks[(node, "rotation")].astype(np.float64)
            rows /= np.linalg.norm(rows, axis=1, keepdims=True)
            turned[at] = np.degrees(2 * np.arccos(np.clip(np.abs(rows @ rows[0]), 0, 1))).max()
    children = [0] * len(order)
    for above in rig["parents"]:
        if above >= 0:
            children[above] += 1
    size = float(np.linalg.norm(np.ptp(rig["joint_positions"], axis=0))) or 1.0
    appendages = []
    for at, below in enumerate(children):
        if below:
            continue
        chain, above = [at], rig["parents"][at]
        while above >= 0 and children[above] == 1 and above != rig["root"]:
            chain.append(above)
            above = rig["parents"][above]
        travel = float(np.linalg.norm(tips[:, at] - tips[0, at], axis=1).max()) / size
        appendages.append({"tip": nodes[rig["joint_nodes"][at]].get("name", f"joint{at}"), "joints": len(chain),
                           "tip_travel_share": round(travel, 4), "moves": travel > MOVED_SHARE})
    duration = float(times[-1] - times[0])
    moving = int((turned > MOVED_DEGREES).sum())
    return {
        "joints": len(order), "frames": frames, "duration_s": round(duration, 4),
        "fps": round((frames - 1) / duration, 3), "channels": len(animation["channels"]), "finite": True,
        "moving_joints": moving, "max_joint_turn_degrees": round(float(turned.max()), 2),
        "appendages": appendages, "moving_appendages": sum(1 for a in appendages if a["moves"]),
        "limbs_move": any(a["moves"] for a in appendages),
        "note": (f"a joint is moving past {MOVED_DEGREES:g} degrees from the first frame; an appendage is a chain "
                 f"ending in a leaf joint, moving when its tip travels more than {MOVED_SHARE:.0%} of the "
                 "skeleton's size relative to the root"),
    }

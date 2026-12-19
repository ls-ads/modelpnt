"""A rig in a GLB, a motion in a BVH, and the way between the two.

AnyTop never sees the GLB. Its preprocessing reads BVH files of the
skeleton and its sampler writes a BVH back, in a frame of its own: the
creature turned to face +Z, scaled so its bones average a fixed length,
its feet on the ground plane. This file does what upstream leaves to the
caller:

    rest BVH      the rig's joints as upstream's BVH reader takes them
                  (a leaf is an `End Site #name:` line, which that reader
                  counts as a joint), every rotation zero
    statistics    upstream normalises a skeleton by the mean and spread
                  of that skeleton's own motions. A bare rig has none, so
                  the spreads are borrowed from the skeletons the chosen
                  model was trained on and the mean is the rest pose
    animated GLB  the generated BVH read back, turned and scaled into the
                  rig's own space, and written as a glTF animation on the
                  input file's joints; mesh, skin and textures untouched
    previews      the skinned mesh drawn at a few moments
    measurements  frames, joints, how far the root and the feet move

numpy only, and matplotlib for the drawings.
"""
import json
from pathlib import Path
import re
import struct

import numpy

# glTF accessor component types and element widths.
COMPONENTS = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
FLOAT, ROTATIONS = 5126, ("Xrotation", "Yrotation", "Zrotation")
REST_FRAMES = 8
# The columns of upstream's 13 features per joint: position, rotation
# (6D), velocity, foot contact.
GROUPS = {"position": 0, "rotation": 3, "velocity": 9}
CONTACT = 12


# --- the GLB ---------------------------------------------------------------

def read_glb(path):
    """The JSON document and the binary chunk of a GLB."""
    data = Path(path).read_bytes()
    if data[:4] != b"glTF" or len(data) < 20:
        raise ValueError(f"{Path(path).name} is not a GLB file")
    length, kind = struct.unpack("<I4s", data[12:20])
    if kind != b"JSON":
        raise ValueError("the GLB does not start with a JSON chunk")
    document = json.loads(data[20:20 + length])
    rest = data[20 + length:]
    binary = b""
    if len(rest) >= 8:
        size, kind = struct.unpack("<I4s", rest[:8])
        if kind == b"BIN\x00":
            binary = rest[8:8 + size]
    return document, binary


def write_glb(path, document, binary):
    body = json.dumps(document, separators=(",", ":")).encode()
    body += b" " * (-len(body) % 4)
    binary = bytes(binary) + b"\x00" * (-len(binary) % 4)
    total = 12 + 8 + len(body) + 8 + len(binary)
    with Path(path).open("wb") as out:
        out.write(struct.pack("<4sII", b"glTF", 2, total))
        out.write(struct.pack("<I4s", len(body), b"JSON") + body)
        out.write(struct.pack("<I4s", len(binary), b"BIN\x00") + binary)


def accessor(document, binary, index):
    """One accessor as a (count, width) float or integer array."""
    spec = document["accessors"][index]
    if "sparse" in spec or "bufferView" not in spec:
        raise ValueError("a sparse or empty accessor is not something this recipe reads")
    view = document["bufferViews"][spec["bufferView"]]
    if view.get("buffer", 0) != 0:
        raise ValueError("the GLB keeps data outside its own binary chunk")
    kind, width = numpy.dtype(COMPONENTS[spec["componentType"]]), WIDTHS[spec["type"]]
    start = view.get("byteOffset", 0) + spec.get("byteOffset", 0)
    stride = view.get("byteStride") or kind.itemsize * width
    rows = numpy.lib.stride_tricks.as_strided(
        numpy.frombuffer(binary, dtype=numpy.uint8, offset=start, count=stride * (spec["count"] - 1) + kind.itemsize * width),
        shape=(spec["count"], kind.itemsize * width), strides=(stride, 1))
    values = numpy.ascontiguousarray(rows).view(kind).reshape(spec["count"], width)
    if spec.get("normalized"):
        return values.astype(float) / numpy.iinfo(kind).max
    return values


def local_matrix(node):
    if "matrix" in node:
        return numpy.array(node["matrix"], dtype=float).reshape(4, 4).T
    matrix = numpy.eye(4)
    matrix[:3, :3] = quaternion_matrix(numpy.array(node.get("rotation", [0, 0, 0, 1]), dtype=float))
    matrix[:3, :3] *= numpy.array(node.get("scale", [1, 1, 1]), dtype=float)[None, :]
    matrix[:3, 3] = node.get("translation", [0, 0, 0])
    return matrix


def quaternion_matrix(q):
    """Rotation matrices from glTF quaternions (x, y, z, w)."""
    q = numpy.asarray(q, dtype=float)
    x, y, z, w = numpy.moveaxis(q / numpy.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return numpy.stack([
        numpy.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        numpy.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        numpy.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def matrix_quaternion(matrices):
    """glTF quaternions (x, y, z, w) from rotation matrices, each frame on
    the same side of the sphere as the one before so they interpolate.
    The largest of the four parts is found first and the others from it,
    which stays exact for a half turn."""
    m = numpy.asarray(matrices, dtype=float)
    trace = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    squares = numpy.stack([1 + 2 * m[..., 0, 0] - trace, 1 + 2 * m[..., 1, 1] - trace,
                           1 + 2 * m[..., 2, 2] - trace, 1 + trace], -1)
    largest = squares.argmax(-1)
    # Row k holds 4 * q[k] * q, for q = (x, y, z, w).
    products = numpy.stack([
        numpy.stack([squares[..., 0], m[..., 1, 0] + m[..., 0, 1], m[..., 0, 2] + m[..., 2, 0],
                     m[..., 2, 1] - m[..., 1, 2]], -1),
        numpy.stack([m[..., 1, 0] + m[..., 0, 1], squares[..., 1], m[..., 2, 1] + m[..., 1, 2],
                     m[..., 0, 2] - m[..., 2, 0]], -1),
        numpy.stack([m[..., 0, 2] + m[..., 2, 0], m[..., 2, 1] + m[..., 1, 2], squares[..., 2],
                     m[..., 1, 0] - m[..., 0, 1]], -1),
        numpy.stack([m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1],
                     squares[..., 3]], -1),
    ], -2)
    q = numpy.take_along_axis(products, largest[..., None, None], -2)[..., 0, :]
    q = q / numpy.linalg.norm(q, axis=-1, keepdims=True)
    if q.ndim == 2:
        for frame in range(1, len(q)):
            if q[frame] @ q[frame - 1] < 0:
                q[frame] = -q[frame]
    return q


class Rig:
    """The skeleton of a GLB's first skin, root first, parents before
    children: the order a BVH lists joints in."""

    def __init__(self, document, binary):
        skins = document.get("skins") or []
        if not skins:
            raise ValueError("the input GLB has no skin: it is a mesh, not a rig")
        self.document, self.binary, self.skin = document, binary, skins[0]
        nodes = document["nodes"]
        above = {child: index for index, node in enumerate(nodes) for child in node.get("children", [])}
        joints = set(self.skin["joints"])
        roots = [joint for joint in self.skin["joints"] if above.get(joint) not in joints]
        if len(roots) != 1:
            raise ValueError(f"the skin has {len(roots)} root joints; this recipe animates a skeleton with one")
        self.nodes, self.parents = [], []

        def walk(node, parent):
            self.nodes.append(node)
            self.parents.append(parent)
            place = len(self.nodes) - 1
            for child in nodes[node].get("children", []):
                if child in joints:
                    walk(child, place)

        walk(roots[0], -1)
        if len(self.nodes) != len(joints):
            raise ValueError("some joints of the skin hang from a node that is not a joint")
        self.names = [nodes[node].get("name", f"joint_{node}") for node in self.nodes]

        def world(node):
            matrix = local_matrix(nodes[node])
            return world(above[node]) @ matrix if node in above else matrix

        self.world = numpy.array([world(node) for node in self.nodes])
        # What the root joint hangs from stays where it is.
        self.above_root = world(above[roots[0]]) if roots[0] in above else numpy.eye(4)
        self.positions = self.world[:, :3, 3].copy()
        scales = numpy.linalg.norm(self.world[:, :3, :3], axis=1)
        self.scale = scales.mean(axis=1)
        self.rotations = self.world[:, :3, :3] / scales[:, None, :]
        square = numpy.abs(numpy.einsum("jab,jcb->jac", self.rotations, self.rotations) - numpy.eye(3)).max()
        if numpy.abs(scales / self.scale[:, None] - 1).max() > 1e-3 or square > 1e-3:
            raise ValueError("the rig's joints are sheared or scaled unevenly; this recipe needs plain rotations")

    @property
    def size(self):
        return float(numpy.linalg.norm(numpy.ptp(self.positions, axis=0)))

    def offsets(self):
        """Each joint's rest position from its parent's, in the GLB's own
        space; the root's is where it stands."""
        out = self.positions.copy()
        for joint, parent in enumerate(self.parents):
            if parent >= 0:
                out[joint] -= self.positions[parent]
        short = [self.names[j] for j in range(1, len(out)) if numpy.linalg.norm(out[j]) < 1e-6 * self.size]
        if short:
            # Upstream's reader drops or merges a joint with a zero offset.
            raise ValueError(f"joints sit exactly on their parents ({', '.join(short[:4])}): upstream cannot read that")
        return out


# --- BVH -------------------------------------------------------------------

def write_rest_bvh(path, names, parents, offsets, frames=REST_FRAMES, fps=20):
    """The skeleton standing still, as upstream's reader takes it."""
    children = [[] for _ in parents]
    for joint, parent in enumerate(parents):
        if parent >= 0:
            children[parent].append(joint)
    lines, moving = ["HIERARCHY"], []

    def joint_lines(joint, depth):
        tab = "\t" * depth
        x, y, z = offsets[joint]
        if joint and not children[joint]:
            lines.extend([f"{tab}End Site #name: {names[joint]}", f"{tab}{{", f"{tab}\tOFFSET {x:f} {y:f} {z:f}",
                          f"{tab}}}"])
            return
        lines.extend([f"{tab}{'JOINT' if joint else 'ROOT'} {names[joint]}", f"{tab}{{",
                      f"{tab}\tOFFSET {x:f} {y:f} {z:f}"])
        channels = "Zrotation Yrotation Xrotation"
        lines.append(f"{tab}\tCHANNELS 3 {channels}" if joint
                     else f"{tab}\tCHANNELS 6 Xposition Yposition Zposition {channels}")
        moving.append(joint)
        for child in children[joint]:
            joint_lines(child, depth + 1)
        lines.append(f"{tab}}}")

    joint_lines(0, 0)
    x, y, z = offsets[0]
    still = " ".join([f"{x:f} {y:f} {z:f}"] + ["0.000000 0.000000 0.000000"] * len(moving))
    lines.extend(["MOTION", f"Frames: {frames}", f"Frame Time: {1 / fps:f}"] + [still] * frames)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_bvh(path):
    """A BVH as upstream's library writes one. Returns names, parents,
    offsets, each joint's channel names, and the frames as rows."""
    names, parents, offsets, channels, stack = [], [], [], [], []
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    body = lines.index("MOTION")
    for line in lines[:body]:
        words = line.split()
        if not words:
            continue
        if words[0] in ("ROOT", "JOINT") or words[:2] == ["End", "Site"]:
            if words[0] == "End":
                named = re.search(r"#\s*name\s*:\s*(\w+)", line)
                name = named.group(1) if named else f"{names[stack[-1]]}_end_site"
            else:
                name = words[1]
            names.append(name)
            parents.append(stack[-1] if stack else -1)
            offsets.append([0.0, 0.0, 0.0])
            channels.append([])
            stack.append(len(names) - 1)
        elif words[0] == "OFFSET":
            offsets[stack[-1]] = [float(word) for word in words[1:4]]
        elif words[0] == "CHANNELS":
            channels[stack[-1]] = words[2:2 + int(words[1])]
        elif words[0] == "}":
            stack.pop()
    count = int(lines[body + 1].split()[1])
    rows = numpy.array([[float(word) for word in line.split()] for line in lines[body + 3:] if line.strip()])
    if rows.shape != (count, sum(len(c) for c in channels)):
        raise ValueError(f"the BVH claims {count} frames and holds an array of {rows.shape}")
    return names, parents, numpy.array(offsets), channels, rows


def axis_rotation(axis, degrees):
    angle = numpy.radians(degrees)
    c, s, one, zero = numpy.cos(angle), numpy.sin(angle), numpy.ones_like(angle), numpy.zeros_like(angle)
    table = {"X": [one, zero, zero, zero, c, -s, zero, s, c], "Y": [c, zero, s, zero, one, zero, -s, zero, c],
             "Z": [c, -s, zero, s, c, zero, zero, zero, one]}[axis]
    return numpy.stack(table, -1).reshape(angle.shape + (3, 3))


def bvh_pose(parents, offsets, channels, rows):
    """Each joint's world rotation and position in every frame. A BVH
    applies a joint's angles in the order its channels are listed."""
    frames, column = len(rows), 0
    rotations = numpy.tile(numpy.eye(3), (frames, len(parents), 1, 1))
    positions = numpy.zeros((frames, len(parents), 3))
    for joint, parent in enumerate(parents):
        local, moved = numpy.tile(numpy.eye(3), (frames, 1, 1)), None
        for channel in channels[joint]:
            values = rows[:, column]
            column += 1
            if channel in ROTATIONS:
                local = local @ axis_rotation(channel[0], values)
            else:
                moved = numpy.zeros((frames, 3)) if moved is None else moved
                moved[:, "XYZ".index(channel[0])] = values
        if parent < 0:
            rotations[:, joint] = local
            positions[:, joint] = moved if moved is not None else offsets[joint]
        else:
            rotations[:, joint] = rotations[:, parent] @ local
            positions[:, joint] = positions[:, parent] + rotations[:, parent] @ offsets[joint]
    return rotations, positions


def placement(rig_offsets, rig_root, made_offsets):
    """How upstream placed the skeleton: made = scale * turn @ rig + shift,
    read from the two sets of bone offsets. Returns scale, turn, shift and
    how far the worst bone is from fitting, as a share of the mean bone."""
    ours, theirs = rig_offsets[1:], made_offsets[1:]
    u, sigma, vt = numpy.linalg.svd(theirs.T @ ours)
    flip = numpy.diag([1.0, 1.0, numpy.sign(numpy.linalg.det(u @ vt))])
    turn = u @ flip @ vt
    scale = float((sigma * numpy.diag(flip)).sum() / (ours ** 2).sum())
    misfit = numpy.linalg.norm(theirs - scale * ours @ turn.T, axis=1).max() / numpy.linalg.norm(theirs, axis=1).mean()
    shift = made_offsets[0] - scale * turn @ rig_root
    return scale, turn, shift, float(misfit)


def retarget(rig, names, bvh_path):
    """The generated motion on the rig's own joints, in its own space.

    Returns per frame each joint's world rotation and position, plus the
    placement that was undone. The generated skeleton rests with every
    rotation zero, so a joint's world rotation there is how far it has
    turned from rest."""
    made_names, parents, offsets, channels, rows = read_bvh(bvh_path)
    if list(parents) != list(rig.parents) or made_names != list(names):
        raise ValueError("the generated BVH is not the skeleton that was sent: joints or their order differ")
    scale, turn, shift, misfit = placement(rig.offsets(), rig.positions[0], offsets)
    if misfit > 0.02:
        raise ValueError(f"the generated skeleton's bones do not match the rig's (worst is {misfit:.1%} off)")
    turned, moved = bvh_pose(parents, offsets, channels, rows)
    rotations = numpy.einsum("ba,fjbc,cd,jde->fjae", turn, turned, turn, rig.rotations)
    positions = (moved - shift) @ turn / scale
    return rotations, positions, {"scale": scale, "turn": turn, "shift": shift, "misfit": misfit}


# --- the animated GLB ------------------------------------------------------

def animate(source, target, rig, rotations, positions, fps, name="anytop"):
    """Write the input GLB again with one animation added: a rotation
    track for every joint that turns and a translation track for the
    root. Nothing already in the file is changed."""
    document, binary = json.loads(json.dumps(rig.document)), bytearray(rig.binary)
    if not document.get("buffers"):
        document["buffers"] = [{"byteLength": 0}]
    frames = len(rotations)

    def add(values, kind, bounds=False):
        binary.extend(b"\x00" * (-len(binary) % 4))
        data = numpy.ascontiguousarray(values, dtype="<f4").tobytes()
        document.setdefault("bufferViews", []).append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)})
        binary.extend(data)
        spec = {"bufferView": len(document["bufferViews"]) - 1, "componentType": FLOAT, "count": len(values),
                "type": kind}
        if bounds:
            spec.update(min=[float(numpy.min(values))], max=[float(numpy.max(values))])
        document.setdefault("accessors", []).append(spec)
        return len(document["accessors"]) - 1

    times = add(numpy.arange(frames) / fps, "SCALAR", bounds=True)
    samplers, channels = [], []

    def track(node, path, values, kind):
        samplers.append({"input": times, "output": add(values, kind), "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": node, "path": path}})

    above = rig.above_root[:3, :3] / numpy.linalg.norm(rig.above_root[:3, :3], axis=0)
    for joint, parent in enumerate(rig.parents):
        base = rotations[:, parent] if parent >= 0 else numpy.tile(above, (frames, 1, 1))
        local = numpy.einsum("fba,fbc->fac", base, rotations[:, joint])
        if joint and numpy.abs(local - local[0]).max() < 1e-7:
            continue  # a leaf: it has no rotation of its own in the BVH
        track(rig.nodes[joint], "rotation", matrix_quaternion(local), "VEC4")
    inverse = numpy.linalg.inv(rig.above_root)
    track(rig.nodes[0], "translation", positions[:, 0] @ inverse[:3, :3].T + inverse[:3, 3], "VEC3")
    document.setdefault("animations", []).append({"name": name, "samplers": samplers, "channels": channels})
    document["buffers"][0]["byteLength"] = len(binary) + (-len(binary) % 4)
    write_glb(target, document, binary)
    return {"animation": name, "channels": len(channels), "frames": frames}


def read_animation(path):
    """What a GLB's last animation holds, read back from the file."""
    document, binary = read_glb(path)
    animations = document.get("animations") or []
    if not animations:
        raise ValueError("the output GLB has no animation")
    animation = animations[-1]
    counts, finite = set(), True
    for sampler in animation["samplers"]:
        for index in (sampler["input"], sampler["output"]):
            values = accessor(document, binary, index)
            counts.add(len(values))
            finite = finite and bool(numpy.isfinite(values).all())
    times = accessor(document, binary, animation["samplers"][0]["input"])[:, 0]
    if len(counts) != 1 or not finite:
        raise ValueError("the output GLB's animation tracks disagree on a frame count or hold a value that is not finite")
    return {"frames": len(times), "seconds": float(times[-1]), "channels": len(animation["channels"]),
            "rotation_tracks": sum(c["target"]["path"] == "rotation" for c in animation["channels"]),
            "translation_tracks": sum(c["target"]["path"] == "translation" for c in animation["channels"]),
            "animations": len(animations), "finite": True}


# --- statistics ------------------------------------------------------------

def borrowed_spread(trained, subset):
    """The middle value, over the skeletons a model was trained on, of
    each spread upstream keeps: one number for the root and one for every
    other joint, per group of features, and how often a foot touches."""
    known = [trained[name] for name in subset if name in trained]
    if not known:
        raise ValueError("upstream's skeleton file has none of the skeletons this model was trained on")
    spread = {"root": {}, "joints": {}}
    for group, column in GROUPS.items():
        spread["root"][group] = float(numpy.median([item["std"][0, column] for item in known]))
        spread["joints"][group] = float(numpy.median([item["std"][1, column] for item in known]))
    feet = [(item["std"][:, CONTACT], item["mean"][:, CONTACT]) for item in known]
    feet = [(std[std != 1.0], mean[std != 1.0]) for std, mean in feet if (std != 1.0).any()]
    spread["contact"] = {"std": float(numpy.median([std.mean() for std, _ in feet])) if feet else 1.0,
                         "mean": float(numpy.median([mean.mean() for _, mean in feet])) if feet else 0.0}
    spread["skeletons"] = len(known)
    return spread


def lend_statistics(skeleton, spread):
    """Give a skeleton that has no motions of its own the statistics
    upstream's sampler needs. Its mean stays the rest pose that upstream's
    preprocessing measured from the standing clip; the spreads, which
    that clip cannot give (it does not move), are the borrowed ones."""
    std = numpy.ones_like(skeleton["std"], dtype=float)
    for group, column in GROUPS.items():
        width = 6 if group == "rotation" else 3
        std[0, column:column + width] = spread["root"][group]
        std[1:, column:column + width] = spread["joints"][group]
    feet = skeleton["mean"][:, CONTACT] != 0
    mean = numpy.array(skeleton["mean"], dtype=float)
    std[feet, CONTACT] = spread["contact"]["std"]
    mean[feet, CONTACT] = spread["contact"]["mean"]
    skeleton["std"], skeleton["mean"] = std, mean
    return {"foot_joints": int(feet.sum())}


def raw_stretch(features, parents, offsets):
    """How far the sampler's own joint positions are from a skeleton with
    bones of fixed length, before upstream's inverse kinematics forces
    them onto one: each bone's length in each frame against its rest
    length. `features` is upstream's frames x joints x 13 array, whose
    first three columns are positions seen from the root."""
    points = numpy.array(features[..., :3], dtype=float)
    points[:, 0, 0] = points[:, 0, 2] = 0.0  # the root's own columns hold its height only
    rest = numpy.linalg.norm(offsets[1:], axis=1)
    bones = numpy.array([numpy.linalg.norm(points[:, joint] - points[:, parents[joint]], axis=1)
                         for joint in range(1, len(parents))]).T
    off = numpy.abs(bones - rest) / rest
    return {"mean": round(float(off.mean()), 4), "worst": round(float(off.max()), 4)}


# --- measurements and drawings -------------------------------------------

def measure(rig, rotations, positions, legs, fps):
    """How much moves, in units of the rig's height so the numbers mean
    the same on any creature."""
    height = float(numpy.ptp(rig.positions[:, 1])) or 1.0
    root = positions[:, 0]
    steps = numpy.linalg.norm(numpy.diff(root, axis=0), axis=1)
    # How far each joint has turned, in the world, from where it rests.
    turned = rotations @ numpy.swapaxes(rig.rotations, -1, -2)[None]
    angles = numpy.degrees(numpy.arccos(numpy.clip((numpy.trace(turned, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))
    feet = [leg["joints"][-1] for leg in legs]
    reach = positions[:, feet] - root[:, None]
    swing = numpy.linalg.norm(reach - reach[:1], axis=-1).max(axis=0) / height
    lift = (positions[:, feet, 1].max(axis=0) - positions[:, feet, 1].min(axis=0)) / height
    return {
        "frames": int(len(positions)), "fps": fps, "seconds": round(len(positions) / fps, 3),
        "joints": len(rig.parents), "finite": bool(numpy.isfinite(positions).all() and numpy.isfinite(rotations).all()),
        "rig_height": round(height, 6),
        "root_path_heights": round(float(steps.sum() / height), 4),
        "root_net_heights": round(float(numpy.linalg.norm(root[-1] - root[0]) / height), 4),
        "joint_turn_degrees": {"mean": round(float(angles.mean()), 2), "largest": round(float(angles.max()), 2)},
        "feet": [{"joint": rig.names[joint], "swing_heights": round(float(a), 4), "lift_heights": round(float(b), 4)}
                 for joint, a, b in zip(feet, swing, lift)],
        "lowest_foot_heights": round(float((positions[:, feet, 1].min() - rig.positions[:, 1].min()) / height), 4),
        # The share of frames in which some foot is about where the feet rest.
        "grounded_frames_share": round(float(
            (numpy.abs(positions[:, feet, 1].min(axis=1) - rig.positions[feet, 1].min()) < 0.03 * height).mean()), 4),
        # A foot that swings by a twentieth of the creature's height is moving, not trembling.
        "limbs_move": bool((swing > 0.05).any()),
        "root_moves": bool(steps.sum() / height > 0.05),
    }


def skinned(rig, rotations, positions, frame):
    """The mesh's vertices in one frame, by linear blend skinning."""
    document, binary = rig.document, rig.binary
    mesh = next(node["mesh"] for node in document["nodes"] if "mesh" in node and "skin" in node)
    order = {node: place for place, node in enumerate(rig.nodes)}
    lookup = numpy.array([order[node] for node in rig.skin["joints"]])
    bind = accessor(document, binary, rig.skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    world = numpy.tile(numpy.eye(4), (len(rig.nodes), 1, 1))
    world[:, :3, :3] = rotations[frame] * rig.scale[:, None, None]
    world[:, :3, 3] = positions[frame]
    joint = world[lookup] @ bind
    out = []
    for primitive in document["meshes"][mesh]["primitives"]:
        attributes = primitive["attributes"]
        if not {"POSITION", "JOINTS_0", "WEIGHTS_0"} <= set(attributes):
            continue
        points = accessor(document, binary, attributes["POSITION"]).astype(float)
        bones = accessor(document, binary, attributes["JOINTS_0"]).astype(int)
        weights = accessor(document, binary, attributes["WEIGHTS_0"]).astype(float)
        weights /= numpy.clip(weights.sum(axis=1, keepdims=True), 1e-9, None)
        homogeneous = numpy.concatenate([points, numpy.ones((len(points), 1))], axis=1)
        moved = numpy.einsum("vk,vkab,vb->va", weights, joint[bones], homogeneous)
        out.append(moved[:, :3])
    if not out:
        raise ValueError("the rig has no skinned mesh to draw")
    return numpy.concatenate(out)


def draw_previews(rig, rotations, positions, forward, targets, fps, limit=24000):
    """The creature from its side at evenly spaced moments, every picture
    on the same axes so that travel shows, with the first frame in grey
    behind it and the skeleton on top."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot

    forward = numpy.asarray(forward, dtype=float)
    side = numpy.cross(forward, [0.0, 1.0, 0.0])
    frames = numpy.linspace(0, len(positions) - 1, len(targets)).round().astype(int)
    clouds = [skinned(rig, rotations, positions, frame) for frame in frames]
    step = max(1, len(clouds[0]) // limit)
    clouds = [cloud[::step] for cloud in clouds]
    everything = numpy.concatenate(clouds)
    low = numpy.array([(everything @ forward).min(), everything[:, 1].min()])
    high = numpy.array([(everything @ forward).max(), everything[:, 1].max()])
    pad = 0.05 * (high - low).max()
    for target, frame, cloud in zip(targets, frames, clouds):
        figure, axes = pyplot.subplots(figsize=(9, 9 * (high[1] - low[1] + 2 * pad) / (high[0] - low[0] + 2 * pad) + 0.6))
        axes.scatter(clouds[0] @ forward, clouds[0][:, 1], s=1, c="#d8d8d8", linewidths=0)
        near = numpy.argsort(cloud @ side)
        axes.scatter(cloud[near] @ forward, cloud[near, 1], s=1.5, c=(cloud @ side)[near], cmap="copper", linewidths=0)
        for joint, parent in enumerate(rig.parents):
            if parent >= 0:
                pair = positions[frame, [parent, joint]]
                axes.plot(pair @ forward, pair[:, 1], color="#1f77b4", linewidth=1.2)
        axes.plot(positions[:frame + 1, 0] @ forward, positions[:frame + 1, 0, 1], color="#d62728", linewidth=0.8)
        axes.set_xlim(low[0] - pad, high[0] + pad)
        axes.set_ylim(low[1] - pad, high[1] + pad)
        axes.set_aspect("equal")
        axes.set_title(f"frame {frame} of {len(positions)}, {frame / fps:.2f} s (grey: frame 0; red: the root's path)")
        axes.set_xlabel("forward")
        axes.set_ylabel("up")
        figure.savefig(str(target), dpi=110, bbox_inches="tight")
        pyplot.close(figure)
    return {"frames": [int(frame) for frame in frames], "files": [Path(target).name for target in targets]}

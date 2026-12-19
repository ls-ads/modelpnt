"""python -B -m unittest discover -s recipes/puppeteer-anim

The two conversions around upstream's optimiser, on a rig small enough to
check by hand. Needs numpy, scipy and Pillow, as the recipe's environment
has; without them these tests are skipped."""
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
try:
    import numpy as np
    import scipy.spatial  # noqa: F401
    from PIL import Image  # noqa: F401
    import rig_glb
except ImportError:  # pragma: no cover
    np = None


def write_rig(path, armature_offset=(0.0, 0.0, 0.0)):
    """A bar along +Y on three joints in a chain, under an armature node
    that is itself moved: root at y=0, then y=1, then y=2, and the middle
    joint's rest rotation is not the identity."""
    points = np.array([[x, y, z] for y in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5) for x, z in ((-.1, 0), (.1, 0), (0, .1))],
                      dtype="<f4")
    # A skinned mesh is placed by its joints alone, so its stored
    # positions are already where the joints are.
    points = (points + np.array(armature_offset)).astype("<f4")
    rings = len(points) // 3
    faces = []
    for ring in range(rings - 1):
        a, b = ring * 3, ring * 3 + 3
        for k in range(3):
            n = (k + 1) % 3
            faces += [[a + k, a + n, b + k], [a + n, b + n, b + k]]
    faces = np.array(faces, dtype="<u2")
    joints = np.zeros((len(points), 4), dtype="u1")
    weights = np.zeros((len(points), 4), dtype="<f4")
    for at, y in enumerate(points[:, 1] - armature_offset[1]):
        low = min(int(y), 2)
        joints[at, :2] = (low, min(low + 1, 2))
        weights[at, :2] = (1 - (y - low), y - low) if low < 2 else (1, 0)
    half = np.sqrt(0.5)
    # Joint 1 is turned a quarter about Z at rest, joint 2 turned back.
    nodes = [
        {"name": "armature", "children": [1, 4], "translation": list(armature_offset)},
        {"name": "root", "children": [2]},
        {"name": "middle", "children": [3], "translation": [0, 1, 0], "rotation": [0, 0, half, half]},
        {"name": "tip", "translation": [1, 0, 0], "rotation": [0, 0, -half, half]},
        {"name": "body", "mesh": 0, "skin": 0},
    ]
    document = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": nodes}
    world = rig_glb.world_matrices(document)
    inverse = np.stack([np.linalg.inv(world[n]).T for n in (1, 2, 3)]).astype("<f4")
    uvs = np.zeros((len(points), 2), dtype="<f4")
    blobs, views, accessors = bytearray(), [], []
    for rows, kind, component in ((points, "VEC3", 5126), (uvs, "VEC2", 5126), (joints, "VEC4", 5121),
                                  (weights, "VEC4", 5126), (faces.reshape(-1, 1), "SCALAR", 5123),
                                  (inverse.reshape(3, 16), "MAT4", 5126)):
        blobs += b"\x00" * (-len(blobs) % 4)
        views.append({"buffer": 0, "byteOffset": len(blobs), "byteLength": rows.nbytes})
        blobs += rows.tobytes()
        accessors.append({"bufferView": len(views) - 1, "componentType": component, "count": len(rows), "type": kind})
    document.update(
        meshes=[{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1, "JOINTS_0": 2, "WEIGHTS_0": 3},
                                 "indices": 4, "material": 0}]}],
        materials=[{"pbrMetallicRoughness": {"baseColorFactor": [0.2, 0.4, 0.6, 1.0]}}],
        skins=[{"joints": [1, 2, 3], "inverseBindMatrices": 5}],
        bufferViews=views, accessors=accessors, buffers=[{"byteLength": len(blobs)}])
    rig_glb.write_glb(path, document, blobs)


def turn(axis, degrees):
    half = np.radians(degrees) / 2
    return np.array([np.cos(half), *(np.sin(half) * np.array(axis, dtype=float))])


@unittest.skipIf(np is None, "numpy, scipy or Pillow is not installed")
class RigGlbTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.source = self.folder / "rigged.glb"
        write_rig(self.source, armature_offset=(0.3, -0.2, 0.1))
        self.rig = rig_glb.load_rig(self.source)

    def motion(self, frames=5):
        """Joint 1 swings about Z, joint 2 about X, and the body drifts
        and turns: every part of upstream's pose is in use."""
        local = np.zeros((frames, 3, 4))
        local[..., 0] = 1
        whole, shift = np.zeros((frames, 4)), np.zeros((frames, 3))
        for frame in range(frames):
            local[frame, 1] = turn((0, 0, 1), 12 * frame)
            local[frame, 2] = turn((1, 0, 0), -9 * frame)
            whole[frame] = turn((0, 1, 0), 5 * frame)
            shift[frame] = (0.02 * frame, 0.01 * frame, 0)
        return local, whole, shift

    def test_the_rig_is_read_in_world_space_with_its_parents(self):
        rig = self.rig
        self.assertEqual((rig["parents"], rig["root"]), ([-1, 0, 1], 0))
        np.testing.assert_allclose(rig["joint_positions"], [[0.3, -0.2, 0.1], [0.3, 0.8, 0.1], [0.3, 1.8, 0.1]],
                                   atol=1e-6)
        self.assertAlmostEqual(float(rig["positions"][:, 1].min()), -0.2, places=5)
        np.testing.assert_allclose(rig["weights"].sum(axis=1), 1.0)
        self.assertEqual(rig["faces"].shape, (30, 3))

    def test_what_upstream_reads_is_rignets_text_and_a_textured_obj(self):
        colours = rig_glb.vertex_colours(self.rig)
        np.testing.assert_allclose(colours[0], [0.2, 0.4, 0.6])
        mesh = rig_glb.proxy(self.rig, colours, 10**6)
        space = rig_glb.write_inputs(self.folder / "objs", self.rig, mesh)
        text = (self.folder / "objs" / "rig.txt").read_text().splitlines()
        self.assertEqual(text[0].split()[:2], ["joints", "joint0"])
        self.assertIn("root joint0", text)
        self.assertEqual([line for line in text if line.startswith("hier")], ["hier joint0 joint1", "hier joint1 joint2"])
        skins = [line.split() for line in text if line.startswith("skin")]
        self.assertEqual(len(skins), space["proxy_vertices"])
        for words in skins:
            self.assertAlmostEqual(sum(float(w) for w in words[3::2]), 1.0, places=4)
        obj = (self.folder / "objs" / "mesh.obj").read_text().splitlines()
        self.assertEqual(obj[:2], ["mtllib material.mtl", "usemtl surface"])
        self.assertEqual(len([line for line in obj if line.startswith("f ")]), space["proxy_faces"])
        self.assertIn("map_Kd texture.png", (self.folder / "objs" / "material.mtl").read_text())
        with Image.open(self.folder / "objs" / "texture.png") as image:
            self.assertEqual(image.getpixel((0, 0)), (51, 102, 153))
        # The cube upstream normalises into: longest side 1 about the centre.
        self.assertAlmostEqual(space["scale"], 2.5, places=5)

    def test_the_written_animation_moves_the_mesh_exactly_as_upstream_did(self):
        rig, (local, whole, shift) = self.rig, self.motion()
        centre, scale = [0.3, 1.05, 0.15], 2.5
        globals_ = rig_glb.motion_globals(rig, centre, scale, local, whole, shift)
        np.testing.assert_allclose(globals_[0], np.tile(np.eye(4), (3, 1, 1)), atol=1e-12)
        # Upstream's own arithmetic, in its unit cube, for the last frame.
        frame = 4
        rest = (rig["joint_positions"] - centre) / scale
        turns = rig_glb.rotation_matrix(local[frame])
        g1 = turns[0] @ turns[1]
        g2 = g1 @ turns[2]
        p1 = turns[0] @ (rest[1] - rest[0]) + rest[0]
        p2 = g1 @ (rest[2] - rest[1]) + p1
        body = rig_glb.rotation_matrix(whole[frame])
        cube = (rig["positions"] - centre) / scale
        want = np.zeros_like(cube)
        for at, (rotation, place) in enumerate(((turns[0], rest[0]), (g1, p1), (g2, p2))):
            moved = (cube - rest[at]) @ rotation.T + place
            want += rig["weights"][:, [at]] * (moved @ body.T + shift[frame])
        want = want * scale + centre

        target = self.folder / "animated.glb"
        facts = rig_glb.animate(self.source, target, rig, globals_, fps=10)
        self.assertEqual((facts["frames"], facts["fps"]), (5, 10.0))
        # Played back as a glTF viewer plays it: node transforms, then skin.
        document, binary = rig_glb.read_glb(target)
        animation = document["animations"][-1]
        local_nodes = {}
        for channel in animation["channels"]:
            node = channel["target"]["node"]
            own = local_nodes.setdefault(node, dict(document["nodes"][node]))
            rows = rig_glb.accessor(document, binary, animation["samplers"][channel["sampler"]]["output"])
            own[channel["target"]["path"]] = rows[frame].tolist()
        world = rig_glb.world_matrices(document, {n: rig_glb.local_matrix(o) for n, o in local_nodes.items()})
        skin = document["skins"][0]
        inverse = rig_glb.accessor(document, binary, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        stored = rig_glb.accessor(document, binary, 0).astype(float)
        homogeneous = np.c_[stored, np.ones(len(stored))]
        played = np.einsum("vj,jab,vb->va", rig["weights"], np.stack([world[n] for n in skin["joints"]]) @ inverse,
                           homogeneous)[:, :3]
        np.testing.assert_allclose(played, want, atol=1e-5)
        self.assertGreater(float(np.abs(want - rig["positions"]).max()), 0.3)
        # Only the root's offset changes: bones keep their length.
        paths = sorted((c["target"]["node"], c["target"]["path"]) for c in animation["channels"])
        self.assertEqual(paths, [(1, "rotation"), (1, "translation"), (2, "rotation"), (3, "rotation")])

    def test_the_input_is_kept_and_only_an_animation_is_added(self):
        globals_ = rig_glb.motion_globals(self.rig, [0, 0, 0], 1.0, *self.motion())
        target = self.folder / "animated.glb"
        rig_glb.animate(self.source, target, self.rig, globals_, fps=10)
        before, old = rig_glb.read_glb(self.source)
        after, new = rig_glb.read_glb(target)
        self.assertEqual(new[:len(old)], old)
        for key in ("nodes", "meshes", "skins", "materials", "scenes"):
            self.assertEqual(after[key], before[key])
        self.assertEqual(after["accessors"][:len(before["accessors"])], before["accessors"])
        self.assertEqual(len(after["animations"]), 1)

    def test_the_animation_is_read_back_and_says_what_moves(self):
        target = self.folder / "animated.glb"
        rig_glb.animate(self.source, target, self.rig, rig_glb.motion_globals(self.rig, [0, 0, 0], 1.0, *self.motion()),
                        fps=10)
        found = rig_glb.read_animation(target)
        self.assertEqual((found["joints"], found["frames"], found["fps"]), (3, 5, 10.0))
        self.assertAlmostEqual(found["duration_s"], 0.4)
        self.assertTrue(found["limbs_move"])
        self.assertEqual([a["tip"] for a in found["appendages"]], ["tip"])
        self.assertGreater(found["max_joint_turn_degrees"], 30)
        # A motion that never leaves the rest pose is a file with an
        # animation in it and nothing moving, and the report says so.
        still = np.zeros((4, 3, 4))
        still[..., 0] = 1
        whole = np.zeros((4, 4))
        whole[:, 0] = 1
        rig_glb.animate(self.source, target, self.rig,
                        rig_glb.motion_globals(self.rig, [0, 0, 0], 1.0, still, whole, np.zeros((4, 3))), fps=10)
        found = rig_glb.read_animation(target)
        self.assertFalse(found["limbs_move"])
        self.assertEqual(found["moving_joints"], 0)

    def test_what_cannot_be_carried_is_refused(self):
        document, binary = rig_glb.read_glb(self.source)
        with self.assertRaises(ValueError):
            rig_glb.read_animation(self.source)
        document["skins"] = []
        rig_glb.write_glb(self.folder / "bare.glb", document, binary)
        with self.assertRaises(ValueError) as refused:
            rig_glb.load_rig(self.folder / "bare.glb")
        self.assertIn("0 skins", str(refused.exception))
        (self.folder / "cut.glb").write_bytes(self.source.read_bytes()[:40])
        with self.assertRaises(ValueError):
            rig_glb.load_rig(self.folder / "cut.glb")
        with self.assertRaises(ValueError):
            rig_glb.motion_globals(self.rig, [0, 0, 0], 1.0, np.zeros((2, 5, 4)), np.zeros((2, 4)), np.zeros((2, 3)))


if __name__ == "__main__":
    unittest.main()

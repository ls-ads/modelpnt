"""python -B -m unittest discover -s recipes/anytop"""
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import anim_cases  # noqa: E402
import run as recipe_run  # noqa: E402

try:
    import numpy
except ImportError:  # the recipe's own environment has it; a bare checkout may not
    numpy = None

# A small creature, Y up, facing +Z, its root at the rear as a rigger
# leaves it: pelvis, two spine joints, a head, a tail and four legs of
# three joints, parents before children as a BVH lists them. Each row
# is (name, parent, position).
CREATURE = [
    ("bone_0", -1, (0.0, 1.0, -1.0)),
    ("bone_1", 0, (0.0, 1.0, 0.0)), ("bone_2", 1, (0.0, 1.0, 1.0)),
    ("bone_3", 2, (0.0, 1.3, 1.4)), ("bone_4", 3, (0.0, 1.6, 1.7)),
    ("bone_5", 2, (0.3, 0.9, 1.0)), ("bone_6", 5, (0.3, 0.5, 1.0)), ("bone_7", 6, (0.3, 0.0, 1.05)),
    ("bone_8", 2, (-0.3, 0.9, 1.0)), ("bone_9", 8, (-0.3, 0.5, 1.0)), ("bone_10", 9, (-0.3, 0.0, 1.05)),
    ("bone_11", 0, (0.3, 0.9, -1.0)), ("bone_12", 11, (0.3, 0.5, -1.1)), ("bone_13", 12, (0.3, 0.0, -1.0)),
    ("bone_14", 0, (-0.3, 0.9, -1.0)), ("bone_15", 14, (-0.3, 0.5, -1.1)), ("bone_16", 15, (-0.3, 0.0, -1.0)),
    ("bone_17", 0, (0.0, 1.1, -1.3)), ("bone_18", 17, (0.0, 0.9, -1.6)),
]
NAMES = [row[0] for row in CREATURE]
PARENTS = [row[1] for row in CREATURE]


def creature_glb(path, lift=(0.0, 0.0, 0.0)):
    """The creature as a GLB with one skin and one triangle bound to it,
    under an armature node that is moved, so nothing may assume the
    skeleton hangs from the origin."""
    world = numpy.array([row[2] for row in CREATURE], dtype=float)
    nodes = []
    for joint, (name, parent, _position) in enumerate(CREATURE):
        local = world[joint] - (world[parent] if parent >= 0 else 0)
        nodes.append({"name": name, "translation": [float(v) for v in local],
                      "children": [child for child, row in enumerate(CREATURE) if row[1] == joint]})
    count = len(nodes)
    nodes += [{"name": "geometry", "mesh": 0, "skin": 0},
              {"name": "Armature", "children": [count, 0], "translation": list(lift)}]
    bind = numpy.tile(numpy.eye(4), (count, 1, 1))
    bind[:, :3, 3] = -(world + numpy.array(lift))
    points = numpy.array([[0, 1, -1], [0, 1, 1], [0.3, 0, 1.05]], dtype="<f4") + numpy.array(lift, dtype="<f4")
    chunks = [points.tobytes(), numpy.array([[0, 0, 0, 0], [2, 0, 0, 0], [7, 0, 0, 0]], dtype="u1").tobytes(),
              numpy.array([[1, 0, 0, 0]] * 3, dtype="<f4").tobytes(),
              bind.transpose(0, 2, 1).astype("<f4").tobytes()]
    kinds = [(5126, "VEC3", 3), (5121, "VEC4", 3), (5126, "VEC4", 3), (5126, "MAT4", count)]
    views, accessors, offset = [], [], 0
    for place, (chunk, (component, kind, length)) in enumerate(zip(chunks, kinds)):
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(chunk)})
        accessors.append({"bufferView": place, "componentType": component, "count": length, "type": kind})
        offset += len(chunk)
    document = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [count + 1]}], "nodes": nodes,
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2}}]}],
        "skins": [{"joints": list(range(count)), "inverseBindMatrices": 3}],
        "buffers": [{"byteLength": offset}], "bufferViews": views, "accessors": accessors,
    }
    import rig_motion
    rig_motion.write_glb(path, document, b"".join(chunks))


class AnyTopTest(anim_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ("non-commercial research", "Truebones Zoo", "not cleared for a commercial product")
    PRODUCES = "motion"

    def test_it_takes_a_rig_and_no_prompt_and_runs_upstreams_two_commands(self):
        self.assertEqual(self.recipe["inputs"], ["rigged.glb"])
        names = ["Hip", "R", "L", "RS", "LS"]
        words = recipe_run.preprocess(names, [1, 2, 3, 4], Path("clips"), Path("out"))
        self.assertEqual(words[1:7], ["-m", "utils.process_new_skeleton", "--object_name", "InputRig", "--bvh_dir",
                                      "clips"])
        # Right hip, left hip, right shoulder, left shoulder, by name, as upstream asks.
        self.assertEqual(words[words.index("--face_joints_names") + 1:][:4], ["R", "L", "RS", "LS"])
        self.assertEqual(Path(words[-1]), Path("clips") / "Rest_TPOS.bvh")
        words = recipe_run.sample(self.recipe, Path("m.pt"), Path("cond.npy"), Path("made"))
        self.assertEqual(words[1:], ["-m", "sample.generate", "--model_path", "m.pt", "--object_type", "InputRig",
                                     "--num_repetitions", "1", "--cond_path", "cond.npy", "--output_dir", "made",
                                     "--seed", "10", "--motion_length", "6.0"])
        # Nothing in either command is text about the motion: AnyTop takes none.
        self.assertNotIn("prompt", " ".join(words))
        for params in ({"seconds": "12"}, {"seconds": "soon"}, {"seed": "-1"}, {"model": "horses"},
                       {"front": "north"}, {"names": "guess"}):
            with self.assertRaises(ValueError):
                recipe_run.SCRIPT.refuse(dict(self.recipe, params=dict(self.recipe["params"], **params)))

    def test_every_weight_is_pinned_by_revision_and_digest(self):
        pins = self.recipe["pins"]
        for name in (*(f"model_{model}_sha256" for model in recipe_run.MODELS), "skeletons_sha256", "t5_sha256"):
            self.assertRegex(pins[name], r"^[0-9a-f]{64}$")
        for name in ("code", "motion_code", "t5"):
            self.assertRegex(pins[name], r"^[0-9a-f]{40}$")
        with self.assertRaises(ValueError):
            recipe_run.check(dict(self.recipe, pins=dict(pins, model_all_sha256="abc")))
        # The weights are not under the code's licence, and the recipe does not say they are.
        self.assertIn("research-only", self.recipe["licence"])
        self.assertIn("/LICENSE", self.recipe["licence_url"])
        self.assertIn(self.recipe["revision"], self.recipe["licence_url"])
        source = (HERE / "run.py").read_text(encoding="utf-8")
        # Both files numpy unpickles are hashed again just before.
        self.assertLess(source.index('check_digest(recipe, "skeletons_sha256", snapshot'),
                        source.index("allow_pickle=True"))

    def test_the_install_is_upstreams_own_list_without_what_torch_brings(self):
        with tempfile.TemporaryDirectory() as folder:
            listed = Path(folder) / "environment.yaml"
            listed.write_text("name: anytop\ndependencies:\n  - python=3.8.15=h7a1cb2a_2\n  - pip:\n"
                              "      - numpy==1.24.4\n      - nvidia-cublas-cu12==12.1.3.1\n      - pymel==1.5.0\n"
                              "      - torch==2.4.1\n      - triton==3.0.0\n      - typing-extensions>=4.8.0\n"
                              "prefix: /home/someone/envs/anytop\n")
            self.assertEqual(recipe_run.packages(listed), ["numpy==1.24.4", "typing-extensions>=4.8.0"])
            listed.write_text("dependencies:\n  - pip:\n      - numpy==1.24.4 --index-url https://example.test\n")
            with self.assertRaises(ValueError):
                recipe_run.packages(listed)


@unittest.skipIf(numpy is None, "numpy is not installed here")
class SkeletonTest(unittest.TestCase):
    def setUp(self):
        import rig_motion
        import skeleton_names
        self.rig_motion, self.names = rig_motion, skeleton_names
        self.positions = numpy.array([row[2] for row in CREATURE], dtype=float)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_a_numbered_skeleton_is_named_and_faced_from_its_shape(self):
        told = self.names.describe(NAMES, PARENTS, self.positions)
        self.assertEqual(told["names"][0], "Bip01_Pelvis")
        self.assertEqual(told["names"][4], "Bip01_Head")
        self.assertEqual(told["names"][17:], ["BN_Tail_01", "BN_Tail_02"])
        # Facing +Z, +X is the creature's left. Hind legs are legs, front ones arms.
        self.assertEqual(told["names"][5:8], ["Bip01_L_UpperArm", "Bip01_L_Forearm", "Bip01_L_Hand"])
        self.assertEqual(told["names"][14:17], ["Bip01_R_Thigh", "Bip01_R_Calf", "Bip01_R_Foot"])
        self.assertEqual(told["names"][1:3], ["Bip01_Spine", "Bip01_Spine1"])
        self.assertEqual(len(set(told["names"])), len(NAMES))
        # Right hip, left hip, right shoulder, left shoulder.
        self.assertEqual(told["face_joints"], [14, 11, 8, 5])
        self.assertGreater(told["forward"][2], 0.99)
        self.assertEqual(len(told["legs"]), 4)
        self.assertEqual(self.names.model_for(4), "quadropeds")
        self.assertEqual([self.names.model_for(n) for n in (2, 3, 8)], ["bipeds", "all", "millipeds_snakes"])
        # Turned to face the other way, it is still told apart, and the sides swap.
        turned = self.positions * numpy.array([-1.0, 1.0, -1.0])
        again = self.names.describe(NAMES, PARENTS, turned)
        self.assertLess(again["forward"][2], -0.99)
        self.assertEqual(again["names"], told["names"])

    def test_real_names_are_kept_and_the_front_can_be_said(self):
        own = [f"Goat:{name.replace('bone_', 'part ')}x" for name in NAMES]
        told = self.names.describe(own, PARENTS, self.positions)
        self.assertEqual(told["names_from"], "the rig's own")
        self.assertEqual(told["names"][3], "Goat_part_3x")
        self.assertLess(self.names.describe(NAMES, PARENTS, self.positions, front="-z")["forward"][2], -0.99)
        with self.assertRaises(ValueError):
            self.names.describe(NAMES, PARENTS, self.positions, front="up")
        # A snake has no hips to face it by, and is refused in words.
        with self.assertRaises(ValueError) as refused:
            self.names.describe(NAMES[:5], PARENTS[:5], self.positions[:5])
        self.assertIn("legs", str(refused.exception))

    def moved_bvh(self, rig, names, turn_degrees=70.0, scale=2.5, shift=(0.4, 1.1, -0.3), frames=12):
        """A BVH as upstream would write one: the skeleton turned, scaled
        and shifted into its own frame, then moving."""
        motion = self.rig_motion
        turn = motion.axis_rotation("Y", numpy.array(turn_degrees))
        offsets = scale * rig.offsets() @ turn.T
        offsets[0] = scale * turn @ rig.positions[0] + numpy.array(shift)
        path = self.folder / "made.bvh"
        motion.write_rest_bvh(path, names, rig.parents, offsets, frames=frames)
        head = path.read_text().split("MOTION")[0]
        _names, _parents, _offsets, channels, _rows = motion.read_bvh(path)
        width = sum(len(joint) for joint in channels)
        time = numpy.linspace(0, 1, frames)
        rows = numpy.random.default_rng(3).normal(0, 20, width)[None] * numpy.sin(6 * time)[:, None]
        rows[:, :3] = offsets[0] + numpy.outer(time, [0.0, 0.0, 3.0])
        body = "\n".join(" ".join(f"{value:f}" for value in row) for row in rows)
        path.write_text(f"{head}MOTION\nFrames: {frames}\nFrame Time: 0.041667\n{body}\n")
        return path, (turn, scale, numpy.array(shift), offsets, channels, rows)

    def test_a_generated_bvh_lands_on_the_rigs_own_joints(self):
        motion = self.rig_motion
        source = self.folder / "rigged.glb"
        creature_glb(source, lift=(2.0, 0.5, -1.0))
        rig = motion.Rig(*motion.read_glb(source))
        self.assertEqual((rig.names, rig.parents), (NAMES, PARENTS))
        told = self.names.describe(rig.names, rig.parents, rig.positions)
        rest = self.folder / "rest.bvh"
        motion.write_rest_bvh(rest, told["names"], rig.parents, rig.offsets())
        text = rest.read_text()
        # Upstream's reader counts a named end site as a joint and reads every row.
        self.assertIn("End Site #name: Bip01_Head", text)
        self.assertEqual(text.count("JOINT ") + text.count("End Site") + 1, len(NAMES))
        self.assertEqual(len(text.split("MOTION")[1].strip().splitlines()), 2 + motion.REST_FRAMES)
        names, parents, offsets, channels, rows = motion.read_bvh(rest)
        self.assertEqual((names, parents), (told["names"], PARENTS))
        _turned, stood = motion.bvh_pose(parents, offsets, channels, rows)
        self.assertLess(numpy.abs(stood[0] - rig.positions).max(), 1e-5)

        made, (turn, scale, shift, made_offsets, channels, rows) = self.moved_bvh(rig, told["names"])
        rotations, positions, placed = motion.retarget(rig, told["names"], made)
        self.assertAlmostEqual(placed["scale"], scale, places=4)
        self.assertLess(numpy.abs(placed["turn"] - turn).max(), 1e-5)
        _turned, there = motion.bvh_pose(parents, made_offsets, channels, rows)
        self.assertLess(numpy.abs((there - shift) @ turn / scale - positions).max(), 1e-5)

        target = self.folder / "animated.glb"
        motion.animate(source, target, rig, rotations, positions, 20)
        read = motion.read_animation(target)
        self.assertEqual((read["frames"], read["translation_tracks"], read["finite"]), (12, 1, True))
        # Leaves have no rotation of their own: 19 joints, 6 of them leaves.
        self.assertEqual(read["rotation_tracks"], 13)
        document, binary = motion.read_glb(target)
        self.assertEqual(binary[:len(rig.binary)], rig.binary)
        self.assertEqual(document["meshes"], rig.document["meshes"])
        self.assertEqual(document["skins"], rig.document["skins"])
        # Played back by the file's own rules, every joint is where the motion put it.
        tracks = {}
        animation = document["animations"][0]
        for channel in animation["channels"]:
            output = animation["samplers"][channel["sampler"]]["output"]
            tracks[channel["target"]["node"], channel["target"]["path"]] = motion.accessor(document, binary, output)
        above = {child: node for node, body in enumerate(document["nodes"]) for child in body.get("children", [])}
        for frame in (0, 5, 11):
            def world(node):
                body = dict(document["nodes"][node])
                for path in ("rotation", "translation"):
                    if (node, path) in tracks:
                        body[path] = tracks[node, path][frame].tolist()
                local = motion.local_matrix(body)
                return world(above[node]) @ local if node in above else local
            played = numpy.array([world(node)[:3, 3] for node in rig.nodes])
            self.assertLess(numpy.abs(played - positions[frame]).max(), 1e-4)
        measured = motion.measure(rig, rotations, positions, told["legs"], 20)
        self.assertEqual((measured["frames"], measured["joints"], measured["fps"]), (12, 19, 20))
        self.assertTrue(measured["limbs_move"] and measured["root_moves"] and measured["finite"])
        still = motion.measure(rig, numpy.tile(rig.rotations, (4, 1, 1, 1)), numpy.tile(rig.positions, (4, 1, 1)),
                               told["legs"], 20)
        self.assertFalse(still["limbs_move"] or still["root_moves"])
        self.assertLess(numpy.abs(motion.skinned(rig, rig.rotations[None], rig.positions[None], 0)
                                  - numpy.array([[2, 1.5, -2], [2, 1.5, 0], [2.3, 0.5, 0.05]])).max(), 1e-5)

    def test_a_wrong_skeleton_or_a_mesh_without_a_skin_is_refused(self):
        motion = self.rig_motion
        source = self.folder / "rigged.glb"
        creature_glb(source)
        rig = motion.Rig(*motion.read_glb(source))
        made, _ = self.moved_bvh(rig, [f"other_{joint}" for joint in range(len(NAMES))])
        with self.assertRaises(ValueError):
            motion.retarget(rig, NAMES, made)
        document, binary = motion.read_glb(source)
        del document["skins"]
        with self.assertRaises(ValueError):
            motion.Rig(document, binary)
        body = json.dumps({"asset": {"version": "2.0"}}).encode()
        (self.folder / "bare.glb").write_bytes(struct.pack("<4sII", b"glTF", 2, 20 + len(body))
                                              + struct.pack("<I4s", len(body), b"JSON") + body)
        with self.assertRaises(ValueError):
            motion.read_animation(self.folder / "bare.glb")

    def test_a_rig_with_no_motions_borrows_the_spreads_and_keeps_its_rest_pose(self):
        motion = self.rig_motion

        def trained(scale, feet):
            std = numpy.ones((4, 13))
            std[0, :12], std[1:, :12] = scale, 2 * scale
            mean = numpy.zeros((4, 13))
            std[feet, 12], mean[feet, 12] = 0.3, 0.8
            return {"std": std, "mean": mean}

        known = {"Cat": trained(0.1, [3]), "Deer": trained(0.3, [2, 3]), "Fox": trained(0.2, []), "Bat": trained(9, [1])}
        spread = motion.borrowed_spread(known, ["Cat", "Deer", "Fox", "Unicorn"])
        self.assertEqual(spread["skeletons"], 3)
        self.assertAlmostEqual(spread["root"]["rotation"], 0.2)
        self.assertAlmostEqual(spread["joints"]["velocity"], 0.4)
        self.assertEqual(spread["contact"], {"std": 0.3, "mean": 0.8})
        with self.assertRaises(ValueError):
            motion.borrowed_spread(known, ["Unicorn"])
        # What upstream measures from a clip that stands still: no spread at all.
        rest = numpy.arange(5 * 13, dtype=float).reshape(5, 13) / 10
        rest[:, 12] = [0, 0, 1, 0, 1]
        skeleton = {"mean": rest.copy(), "std": numpy.zeros((5, 13))}
        lent = motion.lend_statistics(skeleton, spread)
        self.assertEqual(lent, {"foot_joints": 2})
        self.assertTrue((skeleton["mean"][:, :12] == rest[:, :12]).all())
        self.assertEqual(skeleton["mean"][:, 12].tolist(), [0, 0, 0.8, 0, 0.8])
        self.assertEqual(skeleton["std"][:, 12].tolist(), [1, 1, 0.3, 1, 0.3])
        self.assertTrue(numpy.allclose(skeleton["std"][0, :12], 0.2) and numpy.allclose(skeleton["std"][1:, :12], 0.4))

    def test_the_samplers_own_positions_are_held_against_fixed_bones(self):
        motion = self.rig_motion
        offsets = numpy.array([[0, 1.0, 0], [0, 0, 2.0], [0, -1.0, 0]])
        features = numpy.zeros((3, 3, 13))
        features[:, 0, :3] = [7.0, 1.0, 7.0]   # the root's sideways columns are not positions
        features[:, 1, :3] = [0.0, 1.0, 2.0]
        features[:, 2, :3] = [0.0, 0.0, 2.0]
        self.assertEqual(motion.raw_stretch(features, [-1, 0, 1], offsets), {"mean": 0.0, "worst": 0.0})
        features[1, 2, 1] = -0.5               # one bone half as long again, in one frame of three
        self.assertEqual(motion.raw_stretch(features, [-1, 0, 1], offsets), {"mean": round(0.5 / 6, 4), "worst": 0.5})


if __name__ == "__main__":
    unittest.main()

"""python -B -m unittest discover -s recipes/unirig"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import anim_cases  # noqa: E402
import run as recipe_run  # noqa: E402


class UniRigTest(anim_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "releasable"
    PRODUCES = "rig"

    def test_it_takes_a_mesh_and_runs_upstreams_three_commands_in_order(self):
        self.assertEqual(self.recipe["inputs"], ["mesh.glb"])
        labels, words, products = zip(*recipe_run.commands(self.recipe, Path("m.glb"), Path("w")))
        self.assertEqual(labels, ("skeleton", "skin", "merge"))
        # Upstream's scripts exit 0 whatever happened: each step is held to its file.
        self.assertEqual([path.name for path in products], ["skeleton.fbx", "skin.fbx", "rigged.glb"])
        self.assertEqual(words[0][:2], ["bash", "launch/inference/generate_skeleton.sh"])
        self.assertEqual(words[0][-2:], ["--seed", "12345"])
        # The skin stage reads the skeleton stage's file; the merge puts
        # the skinned result, not the bare skeleton, onto the caller's mesh.
        self.assertEqual(words[1][3], words[0][5])
        self.assertEqual(words[2][2:6], ["--source", words[1][5], "--target", "m.glb"])
        with self.assertRaises(ValueError):
            recipe_run.SCRIPT.refuse(dict(self.recipe, params={"seed": "-1"}))

    def test_the_checkpoints_are_the_ones_hugging_face_lists(self):
        pins = self.recipe["pins"]
        for name in ("skeleton_sha256", "skin_sha256"):
            self.assertRegex(pins[name], r"^[0-9a-f]{64}$")
        self.assertIn("cp311", pins["flash_attn_wheel"])
        self.assertIn("torch2.6", pins["flash_attn_wheel"])
        with self.assertRaises(ValueError):
            recipe_run.check(dict(self.recipe, pins=dict(pins, skin_sha256="abc")))

    def test_the_live_runs_failures_are_met_before_generate(self):
        # open3d needs libEGL to import, and merge.py imports open3d.
        self.assertIn("libEGL.so.1", recipe_run.LIBRARIES)
        source = (HERE / "run.py").read_text(encoding="utf-8")
        self.assertIn("py_env.system_libraries(LIBRARIES)", source)
        self.assertIn('"open3d"', source)
        # The full unpickle is allowed for the two hash-pinned checkpoints only.
        self.assertIn('{"skeleton_sha256": snapshot / SKELETON, "skin_sha256": snapshot / SKIN}', source)
        self.assertNotIn("weights_only=False", source)
        # The files the three scripts run are imported in the install stage.
        for name in ("run", "src.data.extract", "src.inference.merge"):
            self.assertIn(name, recipe_run.IMPORTS)
        self.assertIn('py_env.import_check(IMPORTS, cwd="upstream")', source)


if __name__ == "__main__":
    unittest.main()

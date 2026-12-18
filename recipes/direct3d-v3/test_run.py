"""python -B -m unittest discover -s recipes/direct3d-v3"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import batch  # noqa: E402
import recipe_cases  # noqa: E402
import run as recipe_run  # noqa: E402


class Direct3dTest(recipe_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "releasable"
    GATED = ["facebook/dinov3-vith16plus-pretrain-lvd1689m"]
    STAND_INS = {"variant_option": "model"}
    PARAM_SETS = ({}, {"variant": "V3-1.1"}, {"enhance": "true"})

    def test_the_variant_chooses_the_weights_and_the_pins_it_needs(self):
        self.assertEqual(recipe_run.weights(self.recipe),
                         ("wushuang98/Direct3D-V3", "eb07ea6f671a7424d365b41ca0119cb981c158b3"))
        self.assertNotIn("variant_option", recipe_run.needs(self.recipe))
        newer = self.pinned(variant="V3-1.1")["recipe"]
        self.assertEqual(recipe_run.weights(newer),
                         ("wushuang98/Direct3D-V3-1.1", "3df0baaf29128ec512e878e4d630489aec72a85d"))
        shipped = dict(self.recipe, params=dict(self.recipe["params"], variant="V3-1.1"))
        self.assertIn("variant_option", batch.waiting_pins(shipped, recipe_run.needs(shipped)))
        self.assertEqual(recipe_run.command(newer, "in.png")[1:],
                         ["infer.py", "--image", "in.png", "--no-enhance", "--model", "wushuang98/Direct3D-V3-1.1"])
        with self.assertRaises(ValueError):
            recipe_run.variant({"params": {"variant": "V4"}})

    def test_enhance_is_off_by_default_and_the_command_says_so(self):
        self.assertEqual(self.recipe["params"]["enhance"], "false")
        self.assertEqual(recipe_run.command(self.recipe, "in.png")[1:], ["infer.py", "--image", "in.png", "--no-enhance"])
        self.assertEqual(recipe_run.use(self.recipe), {"enhance": False, "variant": "V3", "textured": False})
        self.assertNotIn("enhance", recipe_run.needs(self.recipe))

    def test_turning_enhance_on_records_the_restriction_in_the_result(self):
        job = self.pinned(enhance="true")
        recipe = job["recipe"]
        self.assertNotIn("--no-enhance", recipe_run.command(recipe, "in.png"))
        self.assertLessEqual({"enhance_repo", "enhance"}, set(recipe_run.needs(recipe)))
        # As shipped, the non-commercial model is not pinned: no start.
        shipped = dict(self.recipe, params=dict(self.recipe["params"], enhance="true"))
        self.assertIn("enhance", batch.waiting_pins(shipped, recipe_run.needs(shipped)))
        _calls, result = self.run_once(job)
        self.assertTrue(result["enhance"])
        self.assertEqual(result["output_use"], "owner-accepted")
        for word in ("Non-commercial", "Qwen-Image-2.1-Turbo"):
            self.assertIn(word, result["restriction"])
        self.assertFalse(result["private"])
        # A recipe already restricted keeps its own sentence and its use.
        restricted = dict(recipe, output_use="private-study", restriction="Study only.")
        use = recipe_run.use(restricted)
        self.assertEqual(use["output_use"], "private-study")
        self.assertTrue(use["restriction"].startswith("Study only. Non-commercial"))
        with self.assertRaises(ValueError):
            recipe_run.use(dict(recipe, params={"enhance": "maybe"}))


if __name__ == "__main__":
    unittest.main()

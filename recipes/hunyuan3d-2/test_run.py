"""python -B -m unittest discover -s recipes/hunyuan3d-2"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import batch  # noqa: E402
import recipe_cases  # noqa: E402
import run as recipe_run  # noqa: E402


class Hunyuan2Test(recipe_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ("European Union", "United Kingdom", "South Korea")
    STAND_INS = {"shape_subfolder": "shape-folder", "api": "confirmed", "texture_build": "confirmed"}
    PARAM_SETS = ({}, {"texture": "true"})

    def test_the_recipe_ships_unconfirmed_and_the_script_refuses_it(self):
        self.assertEqual(self.recipe["params"]["eligible_territory"], "unconfirmed")
        pinned = self.pinned()["recipe"]
        unconfirmed = dict(pinned, params=dict(pinned["params"], eligible_territory="unconfirmed"))
        with self.assertRaises(PermissionError) as refused:
            recipe_run.SCRIPT.refuse(unconfirmed)
        self.assertIn("South Korea", str(refused.exception))
        # Confirming the territory never makes the outputs releasable.
        with self.assertRaises(PermissionError):
            recipe_run.SCRIPT.refuse(dict(pinned, output_use="releasable"))
        with self.assertRaises(PermissionError):
            recipe_run.SCRIPT.refuse(dict(pinned, restriction=""))

    def test_texture_is_a_choice_that_needs_more_memory_weights_and_a_checked_build(self):
        self.assertEqual(self.recipe["params"]["texture"], "false")
        self.assertEqual(self.recipe["min_vram_gb"], 6)
        shape = self.pinned()["recipe"]
        self.assertEqual(recipe_run.patterns(shape), ["shape-folder/*"])
        self.assertNotIn("texture_build", recipe_run.needs(shape))
        textured = dict(self.recipe, params=dict(self.recipe["params"], texture="true"))
        self.assertIn("texture_build", batch.waiting_pins(textured, recipe_run.needs(textured)))
        self.assertIsNone(recipe_run.patterns(self.pinned(texture="true")["recipe"]))
        self.assertEqual(recipe_run.TEXTURE_VRAM_GB, 16)
        _calls, result = self.run_once(self.pinned(texture="true"))
        self.assertTrue(result["textured"])


if __name__ == "__main__":
    unittest.main()

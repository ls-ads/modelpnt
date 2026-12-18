"""python -B -m unittest discover -s recipes/blip-3d"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import batch  # noqa: E402
import recipe_cases  # noqa: E402
import run as recipe_run  # noqa: E402


class Blip3dTest(recipe_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ("Non-commercial", "CC BY-NC 4.0", "nvdiffrast")
    STAND_INS = {"image_option": "image", "output_option": "output"}

    def test_the_command_waits_for_the_option_names_the_model_card_leaves_out(self):
        waiting = batch.waiting_pins(self.recipe, recipe_run.needs(self.recipe))
        self.assertEqual(waiting, ["code", "dino", "dino_repo", "image_option", "output_option"])
        with self.assertRaises(ValueError):
            recipe_run.command(self.recipe, "in.png", "out.glb")
        pinned = self.pinned()["recipe"]
        self.assertEqual(recipe_run.command(pinned, "in.png", "out.glb")[1:],
                         ["tools/infer.py", "--image", "in.png", "--output", "out.glb"])


if __name__ == "__main__":
    unittest.main()

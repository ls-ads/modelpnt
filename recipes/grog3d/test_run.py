"""python -B -m unittest discover -s recipes/grog3d"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import recipe_cases  # noqa: E402
import run as recipe_run  # noqa: E402


class Grog3dTest(recipe_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ('Non-commercial research', 'FAIR Noncommercial Research License')
    GATED = []
    PRODUCES = "scene"
    STAND_INS = {}

    def test_the_command_is_the_model_cards_and_no_colab_card_is_claimed_to_fit(self):
        self.assertEqual(recipe_run.command(self.recipe, ["v0.png", "v1.png"], "made"),
                         ["grog3d", "v0.png", "v1.png", "--out", "made", "--texture"])
        plain = dict(self.recipe, params={"texture": "false"})
        self.assertNotIn("--texture", recipe_run.command(plain, ["v0.png", "v1.png"], "made"))
        self.assertEqual(self.recipe["min_vram_gb"], 48)


if __name__ == "__main__":
    unittest.main()

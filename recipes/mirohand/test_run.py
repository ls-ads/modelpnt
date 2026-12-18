"""python -B -m unittest discover -s recipes/mirohand"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import recipe_cases  # noqa: E402
import run as recipe_run  # noqa: E402


class MiroHandTest(recipe_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ('MiroHand License 1.0', '50 people', 'USD 500,000', 'MANO')
    GATED = []
    PRODUCES = "hands"
    STAND_INS = {'mano': 'confirmed'}

    def test_the_command_is_the_model_cards_and_mano_must_be_settled_first(self):
        self.assertEqual(recipe_run.command(self.recipe, "in.mp4", "hands.npz")[1:],
                         ["infer_video.py", "--video", "in.mp4", "--output", "hands.npz"])
        self.assertIn("mano", recipe_run.needs(self.recipe))
        self.assertIn("mano", self.recipe["unverified"])


if __name__ == "__main__":
    unittest.main()

"""python -B -m unittest discover -s recipes/edgerunner"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import recipe_cases  # noqa: E402
import run as recipe_run  # noqa: E402


class EdgeRunnerTest(recipe_cases.Refuses, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ("Non-commercial", "research or evaluation", "NVIDIA processors", "NVIDIA Source Code License")
    PRODUCES = "retopology"
    CODE_PINNED = True
    WHY = "no pretrained checkpoint"

    def test_it_says_there_are_no_weights_and_declares_nothing_to_download(self):
        recipe = self.recipe
        # The checkpoint names the code repository: there is no other.
        self.assertEqual((recipe["checkpoint"], recipe["revision"]), ("NVlabs/EdgeRunner", recipe["pins"]["code"]))
        for name in ("weights", "weights_licence", "command"):
            self.assertIn(name, recipe["unverified"])
        self.assertEqual(recipe["fetch"], [])
        self.assertEqual(recipe["inputs"], ["mesh.glb"])


if __name__ == "__main__":
    unittest.main()

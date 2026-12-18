"""python -B -m unittest discover -s recipes/stable-point-aware-3d"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import recipe_cases  # noqa: E402
import run as recipe_run  # noqa: E402


class StabilityTest(recipe_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ("Stability AI Community Licence", "USD 1 million", "registered")
    GATED = ["stabilityai/stable-point-aware-3d"]

    def test_the_gated_weights_are_staged_by_the_person_not_fetched(self):
        self.assertEqual(self.recipe["inputs"], ["source.png", "weights.tar"])
        self.assertEqual(self.recipe["checkpoint"], self.recipe["gated"][0])
        source = (HERE / "run.py").read_text(encoding="utf-8")
        self.assertIn("seed_archive", source)
        self.assertNotIn("fetch_snapshot", source)
        self.assertIn("T4", self.recipe["accelerators"])

    def test_the_command_is_the_model_cards_and_low_vram_is_a_choice(self):
        self.assertEqual(recipe_run.command(self.recipe, "in.png", "made")[1:],
                         ["run.py", "in.png", "--output-dir", "made"])
        low = dict(self.recipe, params={"low_vram": "true"})
        self.assertEqual(recipe_run.command(low, "in.png", "made")[-1], "--low-vram-mode")
        self.assertEqual(self.recipe["min_vram_gb"], 11)
        with self.assertRaises(ValueError):
            recipe_run.SCRIPT.refuse(dict(self.recipe, params={"low_vram": "yes"}))


if __name__ == "__main__":
    unittest.main()

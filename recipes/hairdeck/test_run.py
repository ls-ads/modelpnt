"""python -B -m unittest discover -s recipes/hairdeck"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import recipe_cases  # noqa: E402
import run as recipe_run  # noqa: E402


class HairDeckTest(recipe_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ('VRoid template', 'unconfirmed')
    GATED = ['facebook/sam3', 'facebook/dinov3-vitl16-pretrain-lvd1689m']
    PRODUCES = "hair"
    STAND_INS = {}

    def test_the_command_is_the_model_cards_and_both_gated_models_are_staged(self):
        self.assertEqual(recipe_run.command(self.recipe, "c.png", "made")[1:],
                         ["scripts/image_to_hair.py", "c.png", "--out", "made", "--n", "4"])
        self.assertEqual(self.recipe["inputs"], ["character.png", "sam3.tar", "dino.tar"])
        needs = recipe_run.needs(self.recipe)
        self.assertLessEqual({"sam3_repo", "sam3", "dino_repo", "dino"}, set(needs))
        with self.assertRaises(ValueError):
            recipe_run.SCRIPT.refuse(dict(self.recipe, params={"n": "0"}))


if __name__ == "__main__":
    unittest.main()

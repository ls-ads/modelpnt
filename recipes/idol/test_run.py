"""python -B -m unittest discover -s recipes/idol"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import recipe_cases  # noqa: E402
import run as recipe_run  # noqa: E402


class IdolTest(recipe_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ('FLUX.2-dev', 'non-commercial', 'unconfirmed')
    GATED = ['facebook/dinov3-vith16plus-pretrain-lvd1689m', 'black-forest-labs/FLUX.2-dev']
    PRODUCES = "splat"
    STAND_INS = {'output_option': 'output'}

    def test_the_command_is_the_model_cards_plus_the_output_option_once_known(self):
        with self.assertRaises(ValueError):
            recipe_run.command(self.recipe, "in.jpg", "out.ply")
        pinned = self.pinned()["recipe"]
        self.assertEqual(recipe_run.command(pinned, "in.jpg", "out.ply")[1:], [
            "-m", "idol.sample", "--image", "in.jpg", "--mode", "real", "--output", "out.ply"])
        with self.assertRaises(ValueError):
            recipe_run.mode({"params": {"mode": "real; rm"}})
        self.assertEqual(self.recipe["inputs"], ["source.jpg", "dino.tar", "flux.tar"])
        self.assertEqual(self.recipe["min_vram_gb"], 8)


if __name__ == "__main__":
    unittest.main()

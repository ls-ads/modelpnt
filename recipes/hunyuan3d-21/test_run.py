"""python -B -m unittest discover -s recipes/hunyuan3d-21"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import hunyuan_cases  # noqa: E402
import recipe_cases  # noqa: E402
import run as recipe_run  # noqa: E402


class Hunyuan21Test(hunyuan_cases.Cases, recipe_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ("European Union", "United Kingdom", "South Korea", "improve")
    CODE_PINNED = True
    SUBFOLDER, WEIGHTS, ROOT = "hunyuan3d-dit-v2-1", "model.fp16.ckpt", "hy3dshape"

    def test_the_moe_denoiser_gets_timm(self):
        self.assertIn("timm==1.0.15", recipe_run.hunyuan_shape.packages(self.recipe, recipe_run.MORE))
        self.assertIn("vram_shape", self.recipe["unverified"])


if __name__ == "__main__":
    unittest.main()

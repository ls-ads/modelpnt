"""python -B -m unittest discover -s recipes/hunyuan3d-2"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import hunyuan_cases  # noqa: E402
import recipe_cases  # noqa: E402
import run as recipe_run  # noqa: E402


class Hunyuan2Test(hunyuan_cases.Cases, recipe_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ("European Union", "United Kingdom", "South Korea")
    CODE_PINNED = True
    SUBFOLDER, WEIGHTS, ROOT = "hunyuan3d-dit-v2-0", "model.fp16.safetensors", "."

    def test_shape_alone_at_upstreams_shape_figure(self):
        self.assertNotIn("texture", self.recipe["params"])
        self.assertEqual(self.recipe["min_vram_gb"], 6)
        self.assertEqual(self.MODULE.MODEL.module, "hy3dgen.shapegen")


if __name__ == "__main__":
    unittest.main()

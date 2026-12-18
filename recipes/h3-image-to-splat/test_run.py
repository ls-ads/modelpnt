"""python -B -m unittest discover -s recipes/h3-image-to-splat"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import recipe_cases  # noqa: E402
import run as recipe_run  # noqa: E402


class H3Test(recipe_cases.Refuses, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ('Non-commercial', 'VGGT-1B', 'CC BY-NC', 'MiniMax H3')
    GATED = []
    PRODUCES = "splat"
    WHY = "upstream has no one-shot command"


if __name__ == "__main__":
    unittest.main()

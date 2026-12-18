"""python -B -m unittest discover -s recipes/lingbot-map"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import recipe_cases  # noqa: E402
import run as recipe_run  # noqa: E402


class LingbotTest(recipe_cases.Refuses, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "releasable"
    WORDS = ()
    GATED = []
    PRODUCES = "scene"
    WHY = "demo with its arguments elided"


if __name__ == "__main__":
    unittest.main()

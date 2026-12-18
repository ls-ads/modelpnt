"""python -B -m unittest discover -s recipes/puppeteer"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import anim_cases  # noqa: E402
import run as recipe_run  # noqa: E402


class PuppeteerTest(anim_cases.Refuses, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ("Apache-2.0", "PartField", "was not read", "Michelangelo", "GPL-3.0")
    PRODUCES = "rig"
    WHY = "third-party Michelangelo and PartField weights"


if __name__ == "__main__":
    unittest.main()

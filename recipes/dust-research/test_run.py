"""python -B -m unittest discover -s recipes/dust-research"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import recipe_cases  # noqa: E402
import run as recipe_run  # noqa: E402


class DustTest(recipe_cases.Refuses, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ('Non-commercial', 'CC BY-NC 4.0')
    GATED = []
    PRODUCES = "object-mesh"
    WHY = "upstream has no one-shot command"


if __name__ == "__main__":
    unittest.main()

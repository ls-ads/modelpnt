"""python -B -m unittest discover -s recipes/flito"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import recipe_cases  # noqa: E402
import run as recipe_run  # noqa: E402


class FlitoTest(recipe_cases.Refuses, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ('Research use only', 'Apple ML Research Model License', 'RMBG-2.0')
    GATED = ['briaai/RMBG-2.0']
    PRODUCES = "object-mesh"
    WHY = "upstream has no one-shot command"


if __name__ == "__main__":
    unittest.main()

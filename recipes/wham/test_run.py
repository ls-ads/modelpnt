"""python -B -m unittest discover -s recipes/wham"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import anim_cases  # noqa: E402
import run as recipe_run  # noqa: E402


class WhamTest(anim_cases.Refuses, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ("MIT licence covers upstream's code only", "SMPL body model", "non-commercial use only",
             "may not be passed on", "were not read")
    PRODUCES = "motion"
    WHY = "SMPL site password, which modelpnt never handles"

    def test_the_smpl_file_is_the_callers_and_no_password_is_asked_for(self):
        self.assertIn("body_models/smpl/SMPL_NEUTRAL.pkl", self.recipe["inputs"])
        self.assertTrue(self.recipe["pins"]["drive_digests"].startswith("UNVERIFIED"))
        source = (HERE / "run.py").read_text(encoding="utf-8") + (HERE / "recipe.ini").read_text(encoding="utf-8")
        self.assertNotIn("download.is.tue.mpg.de", source)


if __name__ == "__main__":
    unittest.main()

"""python -B -m unittest discover -s recipes/mdm"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import anim_cases  # noqa: E402
import run as recipe_run  # noqa: E402


class MdmTest(anim_cases.Refuses, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ("MIT licence covers upstream's code only", "SMPL body model", "non-commercial use only",
             "may not be passed on", "HumanML3D", "AMASS")
    PRODUCES = "motion"
    WHY = "unofficial Google Drive archive this project will not fetch"

    def test_the_smpl_file_is_the_callers_and_no_digest_is_invented(self):
        self.assertIn("body_models/smpl/SMPL_NEUTRAL.pkl", self.recipe["inputs"])
        self.assertTrue(self.recipe["pins"]["weights_drive_sha256"].startswith("UNVERIFIED"))
        self.assertEqual(self.recipe["revision"], self.recipe["pins"]["code"])


if __name__ == "__main__":
    unittest.main()

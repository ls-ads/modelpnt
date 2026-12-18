"""python -B -m unittest discover -s recipes/gvhmr"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import anim_cases  # noqa: E402
import run as recipe_run  # noqa: E402
import stages  # noqa: E402


class GvhmrTest(anim_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ("GVHMR Project Registration License 1.0", "registering a project", "animation production for entertainment",
             "SMPL and SMPL-X", "non-commercial use only", "may not be passed on")
    PRODUCES = "motion"
    LICENSED = ("body_models/smplx/SMPLX_NEUTRAL.npz", "body_models/smpl/SMPL_NEUTRAL.pkl")

    def test_it_takes_the_callers_video_and_runs_upstreams_demo(self):
        self.assertEqual(self.recipe["inputs"][0], "video.mp4")
        words = recipe_run.command(self.recipe, "v.mp4", "out")
        self.assertEqual(words[1:], ["tools/demo/demo.py", "--video=v.mp4", "--output_root", "out"])
        still = dict(self.recipe, params={"static_camera": "true"})
        self.assertEqual(recipe_run.command(still, "v.mp4", "out")[-1], "-s")

    def test_the_body_models_are_inputs_and_never_outputs_or_downloads(self):
        recipe = self.recipe
        for name in self.LICENSED:
            self.assertIn(name, recipe["inputs"])
        self.assertFalse([name for name in recipe["outputs"] if "smpl" in name.lower()])
        source = (HERE / "run.py").read_text(encoding="utf-8")
        self.assertNotIn("download.is.tue.mpg.de", source)
        # The weights stage refuses before it downloads anything.
        (self.inputs / self.LICENSED[1]).unlink()
        run = stages.Run(self.pinned(), self.out, machine=lambda: "this machine")
        with self.assertRaises(FileNotFoundError) as refused:
            recipe_run.stage_weights(run, self.inputs)
        self.assertIn("SMPL_NEUTRAL.pkl", str(refused.exception))

    def test_the_drive_folder_is_upstreams_and_no_digest_is_invented(self):
        pins = self.recipe["pins"]
        self.assertEqual(pins["weights_folder"], "1eebJ13FUEXrKBawHpJroW0sNSxLjh9xD")
        self.assertTrue(pins["weights_digests"].startswith("UNVERIFIED"))
        self.assertNotIn("dpvo/dpvo.pth", recipe_run.CHECKPOINTS)
        self.assertEqual(self.recipe["revision"], pins["code"])


if __name__ == "__main__":
    unittest.main()

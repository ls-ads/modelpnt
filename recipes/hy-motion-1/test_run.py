"""python -B -m unittest discover -s recipes/hy-motion-1"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import anim_cases  # noqa: E402
import run as recipe_run  # noqa: E402


class HyMotionTest(anim_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ("Tencent HY-Motion 1.0 Community License", "European Union", "United Kingdom", "South Korea",
             "improve any other AI model", "one million monthly active users")
    PRODUCES = "motion"
    TERRITORY = True

    def test_it_refuses_until_the_territory_is_confirmed(self):
        self.assertEqual(self.recipe["params"]["eligible_territory"], "unconfirmed")
        with self.assertRaises(PermissionError) as refused:
            recipe_run.SCRIPT.refuse(self.recipe)
        self.assertIn("South Korea", str(refused.exception))
        confirmed = self.pinned()["recipe"]
        recipe_run.SCRIPT.refuse(confirmed)
        # Confirming the territory never makes the outputs releasable.
        self.assertEqual(confirmed["output_use"], "owner-accepted")

    def test_the_prompt_goes_to_upstream_in_a_file_never_on_the_command_line(self):
        self.assertEqual(self.recipe["inputs"], ["prompt.txt"])
        recipe = self.pinned()["recipe"]
        self.assertEqual(recipe_run.prompt_line(recipe, "A person waves."), "A person waves.#150#0\n")
        words = recipe_run.command(recipe, "prompts", "out")
        self.assertEqual(words[1:], [
            "local_infer.py", "--model_path", "ckpts/tencent/HY-Motion-1.0", "--input_text_dir", "prompts",
            "--output_dir", "out", "--disable_duration_est", "--disable_rewrite", "--num_seeds", "1",
            "--cfg_scale", "5"])
        self.assertNotIn("waves", " ".join(words))
        lite = self.pinned(variant="lite")["recipe"]
        self.assertIn("ckpts/tencent/HY-Motion-1.0-Lite", recipe_run.command(lite, "p", "o"))
        for params in ({"variant": "huge"}, {"frames": "5"}):
            with self.assertRaises(ValueError):
                recipe_run.SCRIPT.refuse(self.pinned(**params)["recipe"])

    def test_git_lfs_is_pulled_and_its_absence_is_said_plainly(self):
        calls = []
        recipe_run.lfs_pull("up", call=calls.append)
        self.assertEqual([words[3:] for words in calls], [
            ["config", "remote.origin.url", recipe_run.URL], ["lfs", "install", "--local"], ["lfs", "pull", "origin"]])

        def no_lfs(words):
            if "lfs" in words:
                raise OSError("no git-lfs")

        with self.assertRaises(RuntimeError) as refused:
            recipe_run.lfs_pull("up", call=no_lfs)
        self.assertIn("git-lfs", str(refused.exception))


if __name__ == "__main__":
    unittest.main()

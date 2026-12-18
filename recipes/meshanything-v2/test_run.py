"""python -B -m unittest discover -s recipes/meshanything-v2"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import retopo_cases  # noqa: E402
import run as recipe_run  # noqa: E402


class MeshAnythingV2Test(retopo_cases.Cases, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    WORDS = ("Non-commercial", "S-Lab License 1.0", "model card says MIT", "GPL-3.0")
    LIMIT, HARD = 1600, False

    def test_it_runs_upstreams_main_with_marching_cubes_at_the_default_level(self):
        words = recipe_run.command(self.recipe, "mesh.obj", "out")
        self.assertEqual(words[1:], ["main.py", "--input_path", "mesh.obj", "--out_dir", "out", "--input_type", "mesh",
                                     "--mc", "--mc_level", "7", "--seed", "0"])
        other = dict(self.recipe, params={"marching_cubes": "false", "mc_level": "8", "sampling": "true", "seed": "7"})
        self.assertEqual(recipe_run.command(other, "m", "o")[8:], ["--sampling", "--seed", "7"])
        for bad in ({"mc_level": "9"}, {"sampling": "yes"}, {"seed": "x"}):
            with self.assertRaises(ValueError):
                recipe_run.SCRIPT.refuse(self.pinned(**bad)["recipe"])

    def test_the_cache_is_laid_out_under_the_lower_case_name_main_py_asks_for(self):
        self.assertEqual(sorted(recipe_run.LAYOUT), sorted(self.recipe["inputs"][1:]))
        self.assertEqual({where[0] for where in recipe_run.LAYOUT.values()},
                         {"Yiwen-ntu/meshanythingv2", "facebook/opt-350m"})
        self.assertEqual(self.recipe["checkpoint"], "Yiwen-ntu/MeshAnythingV2")
        # The two licence statements that disagree are both on record.
        self.assertIn("weights_licence", self.recipe["unverified"])
        self.assertEqual(self.recipe["licence"], "LicenseRef-S-Lab-1.0 AND GPL-3.0 AND MIT")
        self.assertNotIn("numpy", self.recipe["pins"])
        self.assertNotIn("T4", self.recipe["accelerators"])


if __name__ == "__main__":
    unittest.main()

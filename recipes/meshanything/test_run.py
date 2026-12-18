"""python -B -m unittest discover -s recipes/meshanything"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import retopo_cases  # noqa: E402
import run as recipe_run  # noqa: E402


class MeshAnythingTest(retopo_cases.Cases, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    WORDS = ("Non-commercial", "S-Lab License 1.0", "GPL-3.0")
    LIMIT, HARD = 800, True

    def test_it_runs_upstreams_main_with_marching_cubes_by_default(self):
        words = recipe_run.command(self.recipe, "mesh.obj", "out")
        self.assertEqual(words[1:], ["main.py", "--input_path", "mesh.obj", "--out_dir", "out", "--input_type", "mesh",
                                     "--mc", "--seed", "0"])
        other = dict(self.recipe, params={"marching_cubes": "false", "sampling": "true", "seed": "7"})
        self.assertEqual(recipe_run.command(other, "m", "o")[8:], ["--sampling", "--seed", "7"])
        for bad in ({"marching_cubes": "yes"}, {"seed": "-1"}, {"fit_to_input": "maybe"}):
            with self.assertRaises(ValueError):
                recipe_run.SCRIPT.refuse(self.pinned(**bad)["recipe"])

    def test_the_cache_is_laid_out_under_the_names_main_py_asks_for(self):
        self.assertEqual(sorted(recipe_run.LAYOUT), sorted(self.recipe["inputs"][1:]))
        asked = {name: where[0] for name, where in recipe_run.LAYOUT.items()}
        # The old id without an owner is what the code spells; the [fetch]
        # line names the same repository in full.
        self.assertEqual(asked["bert/config.json"], "bert-base-uncased")
        fetched = {item["input"]: item["repo"] for item in self.recipe["fetch"]}
        self.assertEqual(fetched["bert/config.json"], "google-bert/bert-base-uncased")
        self.assertEqual(self.recipe["pins"]["torch_index"], "https://download.pytorch.org/whl/cu118")
        self.assertEqual((self.recipe["pins"]["torch"], self.recipe["pins"]["numpy"]), ("2.1.1", "1.26.4"))
        self.assertIn("numpy", recipe_run.needs(self.recipe))
        self.assertNotIn("T4", self.recipe["accelerators"])


if __name__ == "__main__":
    unittest.main()

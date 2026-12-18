"""python -B -m unittest discover -s recipes/hi3d-refine"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import recipe_cases  # noqa: E402
import run as recipe_run  # noqa: E402


class Hi3dTest(recipe_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ("Hi3D Open License 1.0", "Powered by Hi3D 1.0", "200,000 monthly active users", "USD 1 million")
    PRODUCES = "refiner"

    def test_it_takes_an_image_and_a_coarse_mesh_and_runs_the_model_cards_command(self):
        self.assertEqual(self.recipe["inputs"], ["source.png", "coarse.glb"])
        self.assertEqual(recipe_run.command(self.recipe, "i.png", "c.glb", "r.glb")[1:], [
            "demo/refine_mesh.py", "--image", "i.png", "--coarse-mesh", "c.glb", "--output", "r.glb",
            "--resolution", "1024"])
        with self.assertRaises(ValueError):
            recipe_run.SCRIPT.refuse(dict(self.recipe, params={"resolution": "8"}))

    def test_a_t4_is_ruled_out_by_capability_and_the_coarse_mesh_decides_the_run(self):
        self.assertEqual(recipe_run.MIN_CAPABILITY, (8, 0))
        self.assertNotIn("T4", self.recipe["accelerators"])
        job = self.pinned()
        self.run_once(job)
        (self.inputs / "coarse.glb").write_bytes(b"another coarse mesh")
        calls, _result = self.run_once(job)
        self.assertEqual(calls, ["gpu", "generate"])
        (self.inputs / "coarse.glb").unlink()
        with self.assertRaises(FileNotFoundError):
            self.run_once(job)


if __name__ == "__main__":
    unittest.main()

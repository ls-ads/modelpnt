"""python -B -m unittest discover -s recipes/bpt"""
import hashlib
from pathlib import Path
import sys
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import batch  # noqa: E402
import retopo_cases  # noqa: E402
import run as recipe_run  # noqa: E402
import stages  # noqa: E402


class BptTest(retopo_cases.Cases, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    WORDS = ("Tencent Hunyuan 3D 2.0 Community License", "European Union", "United Kingdom", "South Korea",
             "improve another AI model", "1 million monthly active users", "model card says MIT", "GPL-3.0")
    LIMIT, HARD = 8000, False
    FLASH, PYTHON = False, "3.9"
    OUT_FLAG, WRITES = "--output_path", "mesh_mesh.obj"

    def pinned(self, **params):
        """The stand-in checkpoint is the pinned one, as far as its hash."""
        job = super().pinned(**params)
        digest = hashlib.sha256(b"stand-in " + recipe_run.WEIGHTS.encode()).hexdigest()
        job["recipe"]["fetch"] = [dict(item, sha256=digest) for item in job["recipe"]["fetch"]]
        return job

    def test_it_refuses_until_the_territory_is_confirmed(self):
        self.assertEqual(self.recipe["params"]["eligible_territory"], "unconfirmed")
        with self.assertRaises(PermissionError) as refused:
            recipe_run.SCRIPT.refuse(self.recipe)
        self.assertIn("South Korea", str(refused.exception))
        with self.environment(self.job), self.assertRaises(PermissionError):
            recipe_run.main([])
        self.assertEqual(list(self.out.iterdir()), [])
        recipe_run.SCRIPT.refuse(self.pinned()["recipe"])

    def test_it_runs_upstreams_main_on_the_staged_checkpoint_and_asks_the_hub_for_nothing(self):
        words = recipe_run.command(self.recipe, "w.pt", "mesh.obj", "out")
        self.assertEqual(words[1:], [
            "main.py", "--config", "config/BPT-open-8k-8-16.yaml", "--model_path", "w.pt", "--output_path", "out",
            "--batch_size", "1", "--temperature", "0.5", "--input_type", "mesh", "--input_path", "mesh.obj"])
        self.assertNotIn("weights", recipe_run.SCRIPT.stages)
        # utils.py loads a loaded mesh again: only trimesh before 4.6 allows it.
        self.assertEqual(self.recipe["pins"]["trimesh"], "4.5.3")
        self.assertIn("trimesh", recipe_run.needs(self.recipe))
        installed = []
        upstream = Path("upstream")
        upstream.mkdir()
        (upstream / "main.py").write_text(
            "    model = model.half()\n    pc = data['pc_normal'].cuda().half(),\n", encoding="utf-8")
        with mock.patch.object(recipe_run.retopo, "install", side_effect=lambda *a, **k: installed.append(k)):
            recipe_run.stage_install(stages.Run(self.pinned(), self.out), self.inputs)
        self.assertEqual(installed[0]["held"], ("trimesh",))
        # fp16 sampling died on NaNs: main.py is run in full precision.
        self.assertEqual((upstream / "main.py").read_text(encoding="utf-8"),
                         "    model = model.float()\n    pc = data['pc_normal'].cuda().float(),\n")
        recipe_run.full_precision(upstream / "main.py")
        (upstream / "main.py").write_text("model = model.cuda()\n", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            recipe_run.full_precision(upstream / "main.py")
        self.assertEqual(recipe_run.SKIPPED, ("open3d-python",))
        self.assertIn("requirements", self.recipe["unverified"])
        self.assertEqual(self.recipe["pins"]["torch_index"], "https://download.pytorch.org/whl/cu121")
        for bad in ({"temperature": "hot"}, {"temperature": "3"}, {"fit_to_input": "maybe"}):
            with self.assertRaises(ValueError):
                recipe_run.SCRIPT.refuse(self.pinned(**bad)["recipe"])

    def test_a_checkpoint_that_is_not_the_pinned_one_is_never_loaded(self):
        run, commands, _facts = self.generated(100)
        self.assertEqual(Path(commands[0][0][commands[0][0].index("--model_path") + 1]),
                         (self.inputs / recipe_run.WEIGHTS).resolve())
        (self.inputs / recipe_run.WEIGHTS).write_bytes(b"another pickle")
        with mock.patch.object(batch, "run_measured", side_effect=AssertionError("ran")), \
                self.assertRaises(ValueError) as refused:
            recipe_run.stage_generate(stages.Run(self.pinned(), self.out), self.inputs)
        self.assertIn("wrong SHA-256", str(refused.exception))


if __name__ == "__main__":
    unittest.main()

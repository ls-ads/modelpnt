"""python -B -m unittest discover -s recipes/hunyuan3d-21"""
import json
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import recipe_job  # noqa: E402
import run as recipe_run  # noqa: E402
import stages  # noqa: E402


class HunyuanTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.job = recipe_job.job(HERE)
        self.recipe = self.job["recipe"]
        self.inputs = self.root / "inputs"
        self.inputs.mkdir()
        (self.inputs / "source.png").write_bytes(b"image")
        self.out = self.root / self.job["out_name"]
        self.out.mkdir()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)

    def test_arguments(self):
        self.assertIsNone(recipe_run.parse_args([]).stage)
        self.assertEqual(recipe_run.parse_args(["--stage", "install"]).stage, "install")
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            recipe_run.parse_args(["--stage", "weights"])

    def test_the_recipe_ships_unconfirmed_and_the_script_refuses_it(self):
        self.assertEqual(self.recipe["output_use"], "private-study")
        self.assertEqual(self.recipe["gated"], [])
        self.assertEqual(self.recipe["params"]["eligible_territory"], "unconfirmed")
        with self.assertRaises(PermissionError):
            recipe_run.check_eligible(self.recipe)
        confirmed = dict(self.recipe, params=dict(self.recipe["params"], eligible_territory="confirmed"))
        recipe_run.check_eligible(confirmed)
        # Confirming the territory never makes the outputs releasable.
        with self.assertRaises(PermissionError):
            recipe_run.check_eligible(dict(confirmed, output_use="releasable"))
        with mock.patch.dict(os.environ, {"MODELPNT_JOB": str(self.root / "job.json"),
                                          "MODELPNT_OUT_DIR": str(self.out),
                                          "MODELPNT_INPUT_DIR": str(self.inputs)}):
            (self.root / "job.json").write_text(json.dumps(self.job))
            with self.assertRaises(PermissionError):
                recipe_run.main([])
        self.assertEqual(list(self.out.iterdir()), [])

    def test_every_pin_the_script_asks_for_is_a_plain_value_in_the_recipe(self):
        source = (HERE / "run.py").read_text(encoding="utf-8")
        asked = set(re.findall(r"""pin\(recipe, ['"]([a-z0-9_]+)['"]\)""", source))
        self.assertGreaterEqual(len(asked), 6)
        for name in asked:
            recipe_run.pin(self.recipe, name)
        self.assertRegex(self.recipe["pins"]["code"], r"^[0-9a-f]{40}$")
        self.assertRegex(self.recipe["revision"], r"^[0-9a-f]{40}$")
        self.assertIn("vram_shape", self.recipe["unverified"])

    def test_outputs_are_quarantined_by_folder_and_by_name(self):
        with self.assertRaises(ValueError):
            stages.Run(self.job, self.root / "out")
        run = stages.Run(self.job, self.out)
        calls = []

        def child(stage):
            calls.append(stage)
            if stage == "generate":
                body = b"{}  "
                run.path("candidate.glb").write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body)
                return {"peak_vram_bytes": 9, "timings": {}, "gpu": "Test L4"}
            if stage == "install":
                Path("hunyuan").mkdir(exist_ok=True)
            return {"name": "Test L4"} if stage == "gpu" else {}

        with mock.patch.object(stages, "validate_glb", return_value={"header_ok": True}), \
                mock.patch.object(stages, "render_preview", return_value={"skipped": "none", "frames": []}):
            result = recipe_run.orchestrate(run, self.inputs, child=child)
        self.assertEqual(calls, ["gpu", "install", "generate"])
        written = [p.name for p in self.out.iterdir() if p.is_file() and p.name != "progress.json"]
        self.assertTrue(written and all(name.startswith("PRIVATE-study-") for name in written), written)
        self.assertTrue(result["private"])
        self.assertFalse(result["textured"])
        self.assertEqual(result["licence"], "LicenseRef-Tencent-Hunyuan-3D-2.1-Community")
        self.assertTrue(result["licence_url"].startswith("https://github.com/Tencent-Hunyuan/"))
        self.assertEqual(result["revisions"]["tencent/Hunyuan3D-2.1"], self.recipe["revision"])


if __name__ == "__main__":
    unittest.main()

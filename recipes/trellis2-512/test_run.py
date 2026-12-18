"""python -B -m unittest discover -s recipes/trellis2-512"""
import hashlib
import json
import os
from pathlib import Path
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


def write_glb(path):
    body = b"{}  "
    Path(path).write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body)


class TrellisTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.job = recipe_job.job(HERE)
        self.recipe = self.job["recipe"]
        self.inputs = self.root / "inputs"
        self.inputs.mkdir()
        (self.inputs / "source.png").write_bytes(b"image one")
        self.out = self.root / self.job["out_name"]
        self.out.mkdir()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)

    def test_arguments(self):
        self.assertIsNone(recipe_run.parse_args([]).stage)
        self.assertEqual(recipe_run.parse_args(["--stage", "generate"]).stage, "generate")
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            recipe_run.parse_args(["--stage", "result"])

    def test_the_recipe_carries_an_accepted_restriction_and_both_gated_repositories(self):
        self.assertEqual(self.recipe["output_use"], "owner-accepted")
        self.assertEqual(self.job["out_name"], "out")
        for word in ("RMBG-2.0", "CC BY-NC", "nvdiffrast", "nvdiffrec", "non-commercial"):
            self.assertIn(word, self.recipe["restriction"])
        self.assertEqual(self.recipe["gated"], ["facebook/dinov3-vitl16-pretrain-lvd1689m", "briaai/RMBG-2.0"])
        self.assertEqual(self.recipe["min_vram_gb"], 24)
        self.assertEqual(self.recipe["accelerators"], ["A100", "L4"])

    def test_every_pin_the_script_asks_for_is_a_plain_value_in_the_recipe(self):
        source = (HERE / "run.py").read_text(encoding="utf-8")
        import re
        asked = set(re.findall(r"""pin\(recipe, ['"]([a-z0-9_]+)['"]\)""", source))
        # The three DINOv3 file pins are [fetch] lines, not named pins.
        self.assertGreaterEqual(len(asked), 10)
        for name in asked:
            recipe_run.pin(self.recipe, name)
        for item in self.recipe["fetch"]:
            self.assertEqual((item["repo"], item["revision"]),
                             (self.recipe["pins"]["dino_repo"], self.recipe["pins"]["dino"]))
            self.assertRegex(item["sha256"] or item["blob"], r"^([0-9a-f]{40}|[0-9a-f]{64})$")
        for name in ("code", "decoder", "dino", "nvdiffrec", "cumesh", "flexgemm", "utils3d"):
            self.assertRegex(self.recipe["pins"][name], r"^[0-9a-f]{40}$")
        self.assertRegex(self.recipe["revision"], r"^[0-9a-f]{40}$")
        # What nobody has measured says so, and cannot be used as a pin.
        self.assertIn("vram_at_512", self.recipe["unverified"])
        with self.assertRaises(ValueError):
            recipe_run.pin(self.recipe, "vram_at_512")
        with self.assertRaises(ValueError):
            recipe_run.pin({"pins": {"code": "abc; rm -rf /"}}, "code")

    def test_params_are_checked(self):
        self.assertEqual(recipe_run.background(self.recipe), "alpha-only")
        self.assertEqual(recipe_run.attention(self.recipe), "flash_attn")
        self.assertEqual(recipe_run.number(self.recipe, "seed", 0, 100), 42)
        other = {"params": {"background": "ZhengPeng7/BiRefNet", "attn_backend": "sdpa", "seed": "-1"}}
        self.assertEqual(recipe_run.background(other), "ZhengPeng7/BiRefNet")
        self.assertEqual(recipe_run.attention(other), "sdpa")
        with self.assertRaises(ValueError):
            recipe_run.number(other, "seed", 0, 100)
        for bad in ({"params": {"background": "not a repo"}}, {"params": {"background": "../x/y"}}):
            with self.assertRaises(ValueError):
                recipe_run.background(bad)
        with self.assertRaises(ValueError):
            recipe_run.attention({"params": {"attn_backend": "xformers?"}})

    def test_dino_files_must_be_the_pinned_ones(self):
        dino = self.inputs / "dino"
        dino.mkdir()
        files = {"config.json": b"{}", "preprocessor_config.json": b"[]", "model.safetensors": b"weights"}
        for name, data in files.items():
            (dino / name).write_bytes(data)
        blob = lambda data: hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # noqa: E731
        pinned = {"fetch": [
            {"input": "dino/config.json", "blob": blob(b"{}"), "sha256": None},
            {"input": "dino/preprocessor_config.json", "blob": blob(b"[]")},
            {"input": "dino/model.safetensors", "sha256": hashlib.sha256(b"weights").hexdigest()},
        ]}
        recipe_run.check_dino(pinned, self.inputs)
        # A recipe that stopped pinning one of the three is refused, not trusted.
        with self.assertRaises(ValueError):
            recipe_run.check_dino({"fetch": pinned["fetch"][:2]}, self.inputs)
        with self.assertRaises(ValueError):
            recipe_run.check_dino({"fetch": [dict(pinned["fetch"][0], blob=None)] + pinned["fetch"][1:]}, self.inputs)
        (dino / "config.json").write_bytes(b"{ }")
        with self.assertRaises(ValueError):
            recipe_run.check_dino(pinned, self.inputs)
        (dino / "config.json").write_bytes(b"{}")
        (dino / "model.safetensors").write_bytes(b"other")
        with self.assertRaises(ValueError):
            recipe_run.check_dino(pinned, self.inputs)
        # The shipped recipe pins all three, and these stand-ins are not them.
        self.assertEqual(sorted(item["input"] for item in self.recipe["fetch"]), sorted(recipe_run.DINO_FILES))
        with self.assertRaises(ValueError):
            recipe_run.check_dino(self.recipe, self.inputs)

    def orchestrate(self, calls):
        run = stages.Run(self.job, self.out)

        def child(stage):
            calls.append(stage)
            if stage == "generate":
                write_glb(run.path("candidate.glb"))
                return {"peak_vram_bytes": 123, "timings": {"sample_s": 1.5}, "gpu": "Test A100"}
            if stage == "install":
                Path("trellis").mkdir(exist_ok=True)
            if stage == "weights":
                Path("weights").mkdir(exist_ok=True)
                Path("weights/pipeline.json").write_text("{}")
            return {"name": "Test A100", "total_vram_bytes": 42 * 10**9} if stage == "gpu" else {}

        geometry = {"header_ok": True, "geometry": {"vertices": 3, "faces": 1}}
        preview = {"skipped": "no headless renderer could run", "tried": [], "frames": []}
        with mock.patch.object(stages, "validate_glb", return_value=geometry), \
                mock.patch.object(stages, "render_preview", return_value=preview):
            return recipe_run.orchestrate(run, self.inputs, child=child)

    def test_a_run_writes_its_declared_outputs_and_a_complete_result(self):
        calls = []
        result = self.orchestrate(calls)
        self.assertEqual(calls, ["gpu", "install", "weights", "generate"])
        names = sorted(p.name for p in self.out.iterdir() if p.is_file() and p.name != "progress.json")
        self.assertEqual(names, ["candidate.glb", "result.json", "validation.json"])
        # Every file written is one the recipe declares.
        self.assertLessEqual(set(names), set(self.recipe["outputs"]))
        saved = json.loads((self.out / "result.json").read_text())
        self.assertEqual(saved, result)
        self.assertEqual(saved["peak_vram_bytes"], 123)
        self.assertEqual(saved["gpu"]["name"], "Test A100")
        self.assertEqual(saved["revisions"]["microsoft/TRELLIS.2-4B"], self.recipe["revision"])
        self.assertEqual(saved["revisions"]["code"], self.recipe["pins"]["code"])
        self.assertNotIn("vram_at_512", saved["revisions"])
        self.assertEqual(saved["licence"], self.recipe["licence"])
        self.assertEqual(saved["output_use"], "owner-accepted")
        self.assertEqual(saved["restriction"], self.recipe["restriction"])
        self.assertFalse(saved["private"])
        self.assertEqual(saved["produces"], "object-mesh")
        self.assertEqual(saved["generate_timings"], {"sample_s": 1.5})
        self.assertEqual(set(saved["stages"]), {"install", "weights", "generate", "validate", "preview"})
        self.assertIn("skipped", saved["preview"])
        self.assertEqual(saved["validation"]["geometry"]["faces"], 1)

    def test_a_rerun_skips_only_what_it_can_prove(self):
        self.orchestrate([])
        # Same folder, same image: nothing heavy runs, and the facts of
        # the original generate stage are carried, marked as restored.
        calls = []
        result = self.orchestrate(calls)
        self.assertEqual(calls, [])
        self.assertTrue(result["stages"]["generate"]["skipped"])
        self.assertEqual(result["peak_vram_bytes"], 123)
        self.assertIn("restored", result["gpu"]["note"])
        # Another image: what depends on it runs again. The install and
        # the staged weights are still proven, on this machine.
        (self.inputs / "source.png").write_bytes(b"image two")
        calls = []
        self.orchestrate(calls)
        self.assertEqual(calls, ["gpu", "generate"])


if __name__ == "__main__":
    unittest.main()

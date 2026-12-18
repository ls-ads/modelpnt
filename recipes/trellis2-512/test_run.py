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
import trellis_env  # noqa: E402

ENVIRONMENT = {"python": "3.10.19", "torch": "2.6.0+cu124", "cuda": "12.4", "flash_attn": "2.7.3"}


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
        # The three DINOv3 file pins are [fetch] lines, not named pins,
        # and the environment's pins are checked where it is built.
        self.assertEqual(asked, {"decoder_repo", "decoder"})
        for name in asked:
            recipe_run.pin(self.recipe, name)
        trellis_env.check_pins(self.recipe)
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
        self.assertEqual(recipe_run.number(self.recipe, "seed", 0, 100), 42)
        other = {"params": {"background": "ZhengPeng7/BiRefNet", "seed": "-1"}}
        self.assertEqual(recipe_run.background(other), "ZhengPeng7/BiRefNet")
        with self.assertRaises(ValueError):
            recipe_run.number(other, "seed", 0, 100)
        for bad in ({"params": {"background": "not a repo"}}, {"params": {"background": "../x/y"}}):
            with self.assertRaises(ValueError):
                recipe_run.background(bad)

    def test_there_is_no_attention_choice_because_sparse_attention_has_no_sdpa(self):
        self.assertNotIn("attn_backend", self.recipe["params"])
        self.assertFalse(hasattr(recipe_run, "attention"))
        for name in ("run.py", "recipe.ini", "README.md"):
            self.assertNotIn("sdpa", (HERE / name).read_text(encoding="utf-8"), name)
        self.assertEqual(self.recipe["pins"]["flash_attn"], "2.7.3")
        self.assertNotIn("flash_attn_wheel_sha256", self.recipe["unverified"])
        (self.root / "job.json").write_text(json.dumps(self.job))
        settings = {"MODELPNT_JOB": str(self.root / "job.json"), "MODELPNT_OUT_DIR": str(self.out),
                    "MODELPNT_INPUT_DIR": str(self.inputs), "ATTN_BACKEND": "sdpa"}
        with mock.patch.dict(os.environ, settings), \
                mock.patch.dict(recipe_run.BODIES, {"gpu": lambda run, inputs: {}}):
            recipe_run.main(["--stage", "gpu"])
            self.assertEqual((os.environ["ATTN_BACKEND"], os.environ["SPARSE_ATTN_BACKEND"]),
                             ("flash_attn", "flash_attn"))
            # No Hugging Face key is looked for inside the runtime.
            self.assertEqual(os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"], "1")

    def test_stages_after_install_run_on_the_environments_interpreter(self):
        env_python = str(self.root.resolve() / "env" / "bin" / "python")
        ran = []
        with mock.patch.object(recipe_run.subprocess, "check_call", side_effect=ran.append):
            for stage in recipe_run.CHILD_STAGES:
                recipe_run.child(stage)
            self.assertEqual([c[0] for c in ran[:2]], [sys.executable, sys.executable])
            self.assertEqual([c[0] for c in ran[2:4]], [env_python, env_python])
            # No environment on this machine yet: a restored GLB is still read.
            self.assertEqual([c[0] for c in ran[4:]], [sys.executable, sys.executable])
            Path(env_python).parent.mkdir(parents=True)
            Path(env_python).write_text("")
            del ran[:]
            for stage in ("validate", "preview"):
                recipe_run.child(stage)
            self.assertEqual([c[0] for c in ran], [env_python, env_python])
        self.assertEqual([c[-2:] for c in ran], [["--stage", "validate"], ["--stage", "preview"]])
        with mock.patch.object(trellis_env, "install", return_value={"environment": ENVIRONMENT}) as install:
            self.assertEqual(recipe_run.stage_install(stages.Run(self.job, self.out), self.inputs),
                             {"environment": ENVIRONMENT})
        install.assert_called_once_with(self.recipe)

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
                Path("env/bin").mkdir(parents=True, exist_ok=True)
                Path("env/bin/python").write_text("")
                return {"environment": ENVIRONMENT}
            if stage == "validate":
                return {"header_ok": True, "geometry": {"vertices": 3, "faces": 1}}
            if stage == "preview":
                return {"skipped": "no headless renderer could run", "tried": [], "frames": []}
            if stage == "weights":
                Path("weights").mkdir(exist_ok=True)
                Path("weights/pipeline.json").write_text("{}")
            if stage == "gpu":
                return {"name": "Test A100", "total_vram_bytes": 42 * 10**9, "environment": {"python": "3.13.1"}}
            return {}

        return recipe_run.orchestrate(run, self.inputs, child=child)

    def test_a_run_writes_its_declared_outputs_and_a_complete_result(self):
        calls = []
        result = self.orchestrate(calls)
        self.assertEqual(calls, ["gpu", "install", "weights", "generate", "validate", "preview"])
        names = sorted(p.name for p in self.out.iterdir() if p.is_file() and p.name != "progress.json")
        self.assertEqual(names, ["candidate.glb", "result.json", "validation.json"])
        # Every file written is one the recipe declares.
        self.assertLessEqual(set(names), set(self.recipe["outputs"]))
        saved = json.loads((self.out / "result.json").read_text())
        self.assertEqual(saved, result)
        self.assertEqual(saved["peak_vram_bytes"], 123)
        self.assertEqual(saved["gpu"]["name"], "Test A100")
        # What generated is the environment, not the image the check ran on.
        self.assertEqual(saved["environment"], ENVIRONMENT)
        self.assertEqual(saved["gpu"]["image"], {"python": "3.13.1"})
        self.assertNotIn("environment", saved["gpu"])
        for name in ("python", "torch", "torchvision", "torch_index", "cuda", "flash_attn", "flash_attn_wheel"):
            self.assertEqual(saved["revisions"][name], self.recipe["pins"][name])
        self.assertRegex(saved["revisions"]["flash_attn_wheel_sha256"], r"^[0-9a-f]{64}$")
        self.assertIn("native_build", saved["unverified"])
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

    def test_stopping_after_install_never_looks_like_a_model_run(self):
        self.assertEqual(recipe_run.stop_after(self.recipe), "none")
        with self.assertRaises(ValueError):
            recipe_run.stop_after({"params": {"stop_after": "generate"}})
        self.job["recipe"] = dict(self.recipe, params=dict(self.recipe["params"], stop_after="install"))
        # Not even the image is needed: nothing reads it.
        (self.inputs / "source.png").unlink()
        calls = []
        result = self.orchestrate(calls)
        self.assertEqual(calls, ["gpu", "install"])
        self.assertEqual(result, {"file": "install-check.json", "outputs": []})
        names = sorted(p.name for p in self.out.iterdir() if p.is_file() and p.name != "progress.json")
        self.assertEqual(names, ["install-check.json"])
        saved = json.loads((self.out / "install-check.json").read_text())
        self.assertIs(saved["model_run"], False)
        self.assertEqual(saved["stopped_after"], "install")
        self.assertEqual(saved["environment"], ENVIRONMENT)
        self.assertEqual(saved["gpu"]["name"], "Test A100")
        self.assertEqual(set(saved["stages"]), {"install"})
        for word in ("peak_vram_bytes", "generate_timings", "validation", "outputs", "textured"):
            self.assertNotIn(word, saved)
        # The stages that would make a model run refuse to start at all.
        (self.root / "job.json").write_text(json.dumps(self.job))
        settings = {"MODELPNT_JOB": str(self.root / "job.json"), "MODELPNT_OUT_DIR": str(self.out),
                    "MODELPNT_INPUT_DIR": str(self.inputs)}
        body = mock.Mock(return_value={})
        with mock.patch.dict(os.environ, settings), \
                mock.patch.dict(recipe_run.BODIES, {name: body for name in recipe_run.CHILD_STAGES}):
            for stage in ("weights", "generate", "validate", "preview"):
                with self.assertRaises(PermissionError):
                    recipe_run.main(["--stage", stage])
            body.assert_not_called()
            recipe_run.main(["--stage", "install"])
            body.assert_called_once()

    def test_a_rerun_skips_only_what_it_can_prove(self):
        self.orchestrate([])
        # Same folder, same image: nothing heavy runs, and the facts of
        # the original generate stage are carried, marked as restored.
        calls = []
        result = self.orchestrate(calls)
        # A preview is never proven, so it is drawn again; nothing else runs.
        self.assertEqual(calls, ["preview"])
        self.assertTrue(result["stages"]["generate"]["skipped"])
        self.assertEqual(result["environment"], ENVIRONMENT)
        self.assertEqual(result["peak_vram_bytes"], 123)
        self.assertIn("restored", result["gpu"]["note"])
        # Another image: what depends on it runs again. The install and
        # the staged weights are still proven, on this machine.
        (self.inputs / "source.png").write_bytes(b"image two")
        calls = []
        self.orchestrate(calls)
        self.assertEqual(calls, ["gpu", "generate", "validate", "preview"])
        # Without the environment the install is not finished, whatever its marker says.
        Path("env/bin/python").unlink()
        calls = []
        self.orchestrate(calls)
        self.assertEqual(calls, ["preview"])
        (self.inputs / "source.png").write_bytes(b"image three")
        calls = []
        self.orchestrate(calls)
        self.assertEqual(calls, ["gpu", "install", "generate", "validate", "preview"])


if __name__ == "__main__":
    unittest.main()

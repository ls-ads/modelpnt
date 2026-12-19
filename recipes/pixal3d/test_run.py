"""python -B -m unittest discover -s recipes/pixal3d"""
import hashlib
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import batch  # noqa: E402
import recipe_cases  # noqa: E402
import run as recipe_run  # noqa: E402
import trellis_env  # noqa: E402


class Pixal3dTest(recipe_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ("Non-commercial", "nvdiffrast", "nvdiffrec", "RMBG-2.0", "CC BY-NC", "MoGe-2", "European Union")
    CODE_PINNED = True
    GATED = ["facebook/dinov3-vitl16-pretrain-lvd1689m", "briaai/RMBG-2.0"]
    PARAM_SETS = ({}, {"background": "ZhengPeng7/BiRefNet"})

    def test_the_territory_must_be_confirmed_before_any_pin_matters(self):
        self.assertEqual(self.recipe["params"]["eligible_territory"], "unconfirmed")
        pinned = self.pinned()["recipe"]
        unconfirmed = dict(pinned, params=dict(pinned["params"], eligible_territory="unconfirmed"))
        with self.assertRaises(PermissionError) as refused:
            recipe_run.SCRIPT.refuse(unconfirmed)
        self.assertIn("European Union", str(refused.exception))

    def test_the_default_background_loads_no_model_and_another_needs_its_commit(self):
        self.assertEqual(recipe_run.background(self.recipe), "alpha-only")
        self.assertNotIn("background_revision", recipe_run.needs(self.recipe))
        other = dict(self.recipe, params=dict(self.recipe["params"], background="ZhengPeng7/BiRefNet"))
        self.assertIn("background_revision", recipe_run.needs(other))
        self.assertIn("background_revision", batch.waiting_pins(other, recipe_run.needs(other)))
        for bad in ("not a repo", "../x/y"):
            with self.assertRaises(ValueError):
                recipe_run.background({"params": {"background": bad}})

    def test_the_trellis_pins_are_trellis2_512s_but_utils3d_is_moges(self):
        trellis = recipe_cases.recipe_job.job(HERE.parent / "trellis2-512")["recipe"]["pins"]
        for name in ("dino", "nvdiffrast", "nvdiffrec", "cumesh", "flexgemm", "flash_attn", "transformers"):
            self.assertEqual(self.recipe["pins"][name], trellis[name], name)
        self.assertEqual(self.recipe["pins"]["trellis_code"], trellis["code"])
        self.assertEqual(self.recipe["pins"]["utils3d"], "c5daf6f6c244d251f252102d09e9b7bcef791a38")
        # The same three DINOv3 files, pinned the same way.
        self.assertEqual(self.recipe["fetch"], recipe_cases.recipe_job.job(HERE.parent / "trellis2-512")["recipe"]["fetch"])
        self.assertEqual(len(self.recipe["fetch"]), 3)
        for bad in ({"resolution": "2048"}, {"low_vram": "maybe"}, {"seed": "-1"}):
            with self.assertRaises(ValueError):
                recipe_run.SCRIPT.refuse(self.pinned(**bad)["recipe"])

    def test_it_builds_the_trellis_environment_and_runs_on_its_interpreter(self):
        from unittest import mock
        env_python = str(self.root.resolve() / "env" / "bin" / "python")
        self.assertEqual(self.script.stages, ("gpu", "install", "weights", "generate", "validate", "preview"))
        ran = []
        with mock.patch.object(batch.subprocess, "check_call", side_effect=ran.append):
            for stage in ("gpu", "install", "weights", "generate"):
                self.script.child(stage)
        self.assertEqual([c[0] for c in ran], [sys.executable, sys.executable, env_python, env_python])
        pinned = self.pinned()["recipe"]
        for name in ("python", "torch", "torchvision", "cuda", "flash_attn", "moge", "naf_code"):
            self.assertIn(name, recipe_run.needs(pinned))
        wrong = dict(pinned, pins=dict(pinned["pins"], python="3.13"))
        with self.assertRaises(ValueError):
            self.script.refuse(wrong)
        calls, built = [], []
        run = mock.Mock(recipe=pinned)
        with mock.patch.object(trellis_env, "install", return_value={"environment": {"torch": "2.6.0+cu124"}}) as install, \
                mock.patch.object(batch, "checkout") as checkout, \
                mock.patch.object(trellis_env, "pip", side_effect=lambda *a, **k: calls.append((a, k))), \
                mock.patch.object(trellis_env, "build_native", side_effect=built.append), \
                mock.patch.object(recipe_run, "import_check", return_value="IMPORTS-OK"), \
                mock.patch.dict(recipe_run.os.environ, {}):
            facts = recipe_run.stage_install(run, self.inputs, output=lambda *a, **k: "8.6\n")
            self.assertEqual(recipe_run.os.environ["NATTEN_CUDA_ARCH"], "8.6")
        install.assert_called_once_with(pinned, code="trellis_code")
        checkout.assert_called_once_with("upstream", recipe_run.URL, "f7cf38429b0bd264f1995f0f8743a88b1c728b94")
        self.assertEqual(built, ["natten==0.21.0"])
        self.assertEqual(calls[-1], ((f"moge @ git+{recipe_run.MOGE_URL}@0286b495230a074aadf1c76cc5c679e943e5d1c6",),
                                     {"options": ["--no-deps"]}))
        self.assertEqual(facts["environment"]["natten_cuda_arch"], "8.6")
        with self.assertRaises(RuntimeError):
            recipe_run.cuda_arch(lambda *a, **k: "N/A\n")

    def test_the_local_pipeline_never_names_the_background_model(self):
        import json
        snapshot = self.root / "snap"
        (snapshot / "ckpts").mkdir(parents=True)
        (snapshot / "pipeline.json").write_text(json.dumps(
            {"args": {"rembg_model": {"name": "BiRefNet", "args": {"model_name": "briaai/RMBG-2.0"}}}}))
        try:
            name = recipe_run.local_pipeline(snapshot, self.root / "weights", self.recipe)
        except OSError:
            self.skipTest("this system cannot make a folder link")
        self.assertEqual(name, "AlphaOnly")
        written = json.loads((self.root / "weights" / "pipeline.json").read_text())
        self.assertNotIn("RMBG", json.dumps(written))
        model = self.root / "model.pt"
        model.write_bytes(b"moge")
        with self.assertRaises(ValueError):
            recipe_run.check_moge(self.recipe, model)

    def test_dino_files_must_be_the_pinned_ones(self):
        dino = self.inputs / "dino"
        blob = lambda data: hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # noqa: E731
        config = (dino / "config.json").read_bytes()
        preprocessor = (dino / "preprocessor_config.json").read_bytes()
        pinned = {"fetch": [
            {"input": "dino/config.json", "blob": blob(config)},
            {"input": "dino/preprocessor_config.json", "blob": blob(preprocessor)},
            {"input": "dino/model.safetensors",
             "sha256": hashlib.sha256((dino / "model.safetensors").read_bytes()).hexdigest()},
        ]}
        recipe_run.check_dino(pinned, self.inputs)
        with self.assertRaises(ValueError):
            recipe_run.check_dino({"fetch": pinned["fetch"][1:]}, self.inputs)
        (dino / "model.safetensors").write_bytes(b"other")
        with self.assertRaises(ValueError):
            recipe_run.check_dino(pinned, self.inputs)
        with self.assertRaises(ValueError):
            recipe_run.check_dino(self.recipe, self.inputs)


if __name__ == "__main__":
    unittest.main()

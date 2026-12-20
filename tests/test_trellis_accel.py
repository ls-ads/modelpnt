"""Offline tests for the optional encoder pilot, without CUDA, network or model weights."""
import configparser
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile
from unittest.mock import patch

from tools.trellis_accel import generate, encoder_pilot as pilot


class TrialTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_generated_recipe_keeps_prebuilt_and_shared_pins(self):
        source = generate.SOURCE / "recipe.ini"
        original = source.read_bytes()
        base = configparser.ConfigParser(interpolation=None)
        base.read(source, encoding="utf-8")
        path = generate.generate(root=self.root)
        self.assertEqual(path.parent.name, "trt-compare")
        recipe = configparser.ConfigParser(interpolation=None)
        recipe.read(path, encoding="utf-8")
        self.assertEqual(base["pins"], recipe["pins"])
        self.assertEqual(base["fetch"], recipe["fetch"])
        for key in ("outputs", "entry", "runpod_image", "inputs"):
            self.assertEqual(base["batch"][key], recipe["batch"][key])
        for name in recipe["batch"]["support"].split(", "):
            self.assertTrue((path.parent / name).is_file())
        text = (path.parent / "run.py").read_text(encoding="utf-8")
        compile(text, "run.py", "exec")
        self.assertIn("image_cond_model, 'trt', False", text)
        self.assertIn("times['encoder']", text)
        self.assertEqual(original, source.read_bytes())
        with self.assertRaises(FileExistsError):
            generate.generate(root=self.root)

    def test_private_pack_needs_independent_digest_and_stock_image(self):
        pack = self.root / "native-pack.zip"
        config = configparser.ConfigParser(interpolation=None)
        config.read(generate.SOURCE / "recipe.ini", encoding="utf-8")
        target = dict(driver="555.30", gpu="NVIDIA GeForce RTX 4090", cc=[8, 9], libc=["glibc", "2.39"],
                      abi="cpython-310-x86_64-linux-gnu", platform="linux-x86_64", python="3.10.18",
                      cuda="12.4", cxx11=False, torch="2.6.0+cu124")
        pins = hashlib.sha256(json.dumps(dict(config["pins"]), sort_keys=True).encode()).hexdigest()
        with zipfile.ZipFile(pack, "w") as archive:
            archive.writestr("manifest.json", json.dumps(dict(fingerprint=dict(
                target=target, pins_sha256=pins, version=1))))
        sha = hashlib.sha256(pack.read_bytes()).hexdigest()
        with self.assertRaises(ValueError):
            generate.generate("onnx", True, "0"*64, pack, self.root)
        path = generate.generate("onnx", True, sha, pack, self.root)
        self.assertEqual(path.parent.name, "onnx-enable")
        recipe = configparser.ConfigParser(interpolation=None)
        recipe.read(path, encoding="utf-8")
        self.assertNotIn("runpod_image", recipe["batch"])
        self.assertEqual(recipe["pins"]["native_pack"], sha)
        self.assertEqual(recipe["params"]["native_python"], "3.10.18")
        self.assertIn("trellis_pack.py", recipe["batch"]["support"])
        self.assertEqual((path.parent / pack.name).read_bytes(), pack.read_bytes())
        self.assertIn("image_cond_model, 'onnx', True", (path.parent / "run.py").read_text("utf-8"))

        for name in ("NVIDIA A40", "NVIDIA H100"):
            with self.assertRaises(ValueError):
                generate.generate("trt", False, sha, pack, self.root, ada=name)
        with self.assertRaises(ValueError):
            generate.generate(root=self.root, ada="NVIDIA L40")
        path = generate.generate("trt", False, sha, pack, self.root, ada="NVIDIA L40")
        recipe.read(path, encoding="utf-8")
        self.assertEqual(recipe["batch"]["runpod_gpus"], "NVIDIA L40")
        self.assertEqual(recipe["params"]["native_gpu"], "NVIDIA L40")
        self.assertEqual(recipe["params"]["native_driver_policy"], "cuda124")
        self.assertEqual(recipe["params"]["native_install"], "parallel")
        self.assertTrue((path.parent / "native_driver.py").is_file())

    def test_unknown_mode_or_changed_hook_refused(self):
        with self.assertRaises(ValueError):
            generate.generate("injected", root=self.root)
        with self.assertRaises(ValueError):
            generate.instrument("changed", "onnx", False)

    def test_synthetic_job_requires_pins_and_creates_no_storage_client(self):
        from tools.trellis_accel import synthetic
        config = self.root / "config.json"
        config.write_bytes(b'{"hidden_size":1024,"num_register_tokens":4}')
        extractor = self.root / "extractor.py"
        extractor.write_bytes(b"pass")
        out = self.root / "test"
        with self.assertRaisesRegex(ValueError, "config"):
            synthetic.generate(config, extractor, out)
        raw = config.read_bytes()
        pin = hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()
        with patch.object(synthetic,"CONFIG_BLOB",pin):
            with self.assertRaisesRegex(ValueError, "extractor"):
                synthetic.generate(config, extractor, out)
            with patch.object(synthetic,"EXTRACTOR_SHA",hashlib.sha256(b"pass").hexdigest()):
                digest = synthetic.generate(config, extractor, out)
                with self.assertRaises(FileExistsError):
                    synthetic.generate(config, extractor, out)
        code = (out / "pilot.py").read_bytes()
        self.assertEqual(digest,hashlib.sha256(code).hexdigest())
        self.assertNotIn(b"storage.googleapis.com",code)
        self.assertIn(b"DINO_SYNTHETIC",code)

    def test_fixed_encoder_preserves_grid_and_normalizes_channels(self):
        from unittest.mock import Mock
        torch, model, pixels = Mock(), Mock(), Mock()
        model.layer = [Mock(), Mock()]
        grid = (object(), object())
        result = pilot.fixed_features(torch, model, pixels, grid)
        model.embeddings.assert_called_once_with(pixels.to.return_value, bool_masked_pos=None)
        model.layer[0].assert_called_once_with(model.embeddings.return_value, position_embeddings=grid)
        model.layer[1].assert_called_once_with(model.layer[0].return_value, position_embeddings=grid)
        norm = torch.nn.functional.layer_norm
        norm.assert_called_once_with(model.layer[1].return_value, (1024,))
        self.assertIs(result, norm.return_value)

    def test_full_precision_comparison(self):
        from unittest.mock import Mock, call
        config, trt = Mock(), Mock()
        self.assertEqual(pilot.configure_precision(config, trt, True), "fp32")
        config.set_flag.assert_not_called()
        self.assertEqual(config.clear_flag.call_args_list,
                         [call(trt.BuilderFlag.TF32), call(trt.BuilderFlag.FP16)])
        self.assertEqual(pilot.configure_precision(config, trt, False), "mixed-fp16")
        config.set_flag.assert_called_once_with(trt.BuilderFlag.FP16)
        path = generate.generate("trt-fp32", root=self.root)
        code = (path.parent / "run.py").read_text("utf-8")
        self.assertIn("'trt-fp32', False", code)
        self.assertIn("interpreter(), 'trt-fp32'", code)

    def test_matrix_requires_explicit_comparison_and_balances_jobs(self):
        from tools.trellis_accel.matrix import schedule
        for kwargs in (dict(enable=True, backend="trt-fp32"), dict(backend="trt")):
            with self.assertRaises(ValueError):
                generate.generate(root=self.root, matrix=True, **kwargs)
        path = generate.generate("trt-fp32", root=self.root, matrix=True)
        self.assertIn("encoder_pilot.Matrix(", (path.parent / "run.py").read_text("utf8"))
        self.assertEqual(len(list(schedule())), 17)
        for i, _, runtime in list(schedule())[1:]:
            self.assertEqual(runtime, pilot.Matrix.order[((i-1)//4+(i-1)%4)%4])

    def test_numeric_and_speed_gates(self):
        good = dict(relative_rmse=0.002, cosine=0.99999, max_abs=0.05)
        self.assertEqual(pilot.gate(good, 10, 9), "pass")
        for bad in ({"cosine": 0.999}, {"relative_rmse": 0.011}, {"max_abs": 0.11}):
            self.assertEqual(pilot.gate({**good, **bad}, 10, 6), "parity")
        for value in (float("nan"), float("inf")):
            self.assertEqual(pilot.gate({**good, "max_abs": value}, 10, 6), "nonfinite")
        for value in (0, 9.01, float("nan")):
            self.assertEqual(pilot.gate(good, 10, value), "latency")

    def test_addon_failure_is_bounded_and_sanitized(self):
        with patch.object(pilot.Path, "cwd", return_value=self.root), \
             patch.object(pilot.subprocess, "run", side_effect=subprocess.TimeoutExpired("sensitive", 1)) as run, \
             patch.object(pilot.Path, "write_text") as save:
            pilot.install("/test/python", "trt")
        self.assertEqual(run.call_count, 2)
        for item in run.call_args_list:
            args = item.args[0]
            self.assertIn("--target", args)
            self.assertIn("--no-deps", args)
            self.assertIn("--isolated", args)
            self.assertLessEqual(item.kwargs["timeout"], 420)
        text = save.call_args.args[0]
        self.assertNotIn("sensitive", text)
        self.assertEqual(json.loads(text)["status"]["trt"]["state"], "TimeoutExpired")

    def test_unexpected_tensor_keeps_torch(self):
        class Example:
            def extract_features(self, value):
                return value

            def contiguous(self):
                return self

            shape = (2, 3, 512, 512)

        model = Example()
        trial = pilot.Probe(model, "trt", True)
        with patch.dict(sys.modules, {"torch": object()}):
            self.assertIs(model.extract_features(model), model)
        self.assertEqual(trial.report()["status"], "unsupported_input")
        self.assertEqual(trial.report()["selected"], "torch")


if __name__ == "__main__":
    unittest.main()

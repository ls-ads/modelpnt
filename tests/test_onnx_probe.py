"""Offline tests of the compiled-encoder selection and output contract."""
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools.throughput import onnx_probe
from tools.trellis_accel import encoder_pilot


class Tensor:
    def __init__(self, items, features=False):
        self.items = list(items)
        self.shape = (len(self.items),) + ((1029, 1024) if features else (3, 512, 512))
        self.ndim = len(self.shape)
        self.device = SimpleNamespace(index=0)
        self.dtype = "float32"
        self.is_cuda = True

    def contiguous(self):
        return self

    def __getitem__(self, key):
        return Tensor(self.items[key])


class TestOnnxProbe(unittest.TestCase):
    def setUp(self):
        self.encoder = SimpleNamespace(extract_features=Mock())
        self.pipeline = SimpleNamespace(image_cond_model=self.encoder)
        self.output = Mock(side_effect=lambda x: Tensor(x.items, True))
        self.torch = SimpleNamespace(float32="float32", cuda=SimpleNamespace(current_device=lambda: 0),
                                     cat=lambda parts, dim: Tensor([p.items[0] for p in parts], True),
                                     isfinite=Mock())
        self.torch.isfinite.return_value.all.return_value.item.return_value = True
        modules = patch.dict(sys.modules, {"torch": self.torch, "encoder_pilot": encoder_pilot})
        modules.start()
        self.addCleanup(modules.stop)
        onnx_probe.attach(self.pipeline)
        self.adapter = self.encoder.extract_features
        self.probe = self.adapter.probe
        self.probe.runners["onnx"] = self.output
        self.probe.device = SimpleNamespace(index=0)
        self.facts = dict(precision="fp32", gate="latency", version="1.21.0")
        self.probe.data["candidates"]["onnx"] = self.facts
        self.probe.data["graph_sha256"] = "a"*64

    def test_install(self):
        with patch.object(encoder_pilot, "install") as install:
            onnx_probe.install("python")
            install.assert_called_once_with("python", "onnx")

    def test_actual_runtime_every_member(self):
        self.assertIsNone(self.encoder.report()["runtime"])
        with patch.object(encoder_pilot.Probe, "__call__", return_value=Tensor(["torch"], True)) as compare:
            self.assertEqual(self.adapter(Tensor(["warmup"])).items, ["warmup"])
            self.assertEqual(self.adapter(Tensor(range(8))).items, list(range(8)))
            compare.assert_called_once()
            self.assertEqual(compare.call_args.args[0].shape[0], 1)
        self.assertEqual(self.output.call_count, 9)
        report = self.encoder.report()
        self.assertEqual((report["runtime"], report["width"], report["encoder_width"]), ("onnx", 8, 1))
        self.assertEqual((report["calls"], report["version"], report["precision"]), (2, "1.21.0", "fp32"))

    def test_fail_closed(self):
        with patch.object(encoder_pilot.Probe, "__call__"):
            self.facts["gate"] = "parity"
            with self.assertRaises(RuntimeError):
                self.adapter(Tensor(["bad"]))
            self.output.assert_not_called()
            self.facts["gate"] = "pass"
            self.adapter(Tensor(["ok"]))
            self.torch.isfinite.return_value.all.return_value.item.return_value = False
            with self.assertRaises(ValueError):
                self.adapter(Tensor(["nan"]))
            self.assertIsNone(self.encoder.report()["runtime"])
            self.probe.runners.clear()
            with self.assertRaises(RuntimeError):
                self.adapter(Tensor(["missing"]))
        self.assertEqual(self.encoder.report()["calls"], 1)

    def test_contract(self):
        with patch.object(encoder_pilot.Probe, "__call__"):
            for count in [0, 65]:
                with self.assertRaises(ValueError):
                    self.adapter(Tensor(range(count)))
            self.output.side_effect = lambda x: Tensor(x.items)
            with self.assertRaises(ValueError):
                self.adapter(Tensor(["bad_shape"]))

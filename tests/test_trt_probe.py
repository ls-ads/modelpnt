"""Exercise the TensorRT adapter without importing CUDA or downloading packages."""
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

from tools.trellis_accel import encoder_pilot
from tools.throughput import trt_probe


class TrtProbeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(sys.modules, encoder_pilot=encoder_pilot))
        from tools.throughput import onnx_probe

        self.enterContext(patch.dict(sys.modules, onnx_probe=onnx_probe))

    def test_installs_trt_addons(self):
        with patch.object(encoder_pilot, "install") as install:
            trt_probe.install("interpreter")
        install.assert_called_once_with("interpreter", "trt-fp32")

    def test_selects_only_fp32_comparison(self):
        encoder = SimpleNamespace(extract_features=lambda x: x)
        pipeline = SimpleNamespace(image_cond_model=encoder)
        with patch.object(encoder_pilot, "Probe", wraps=encoder_pilot.Probe) as probe:
            trt_probe.attach(pipeline)
        probe.assert_called_once_with(encoder, "trt-fp32", False)
        self.assertTrue(callable(encoder.report))

    def test_failed_trt_cannot_use_qualified_onnx(self):
        from unittest.mock import Mock

        encoder = SimpleNamespace(extract_features=lambda x: x)
        trt_probe.attach(SimpleNamespace(image_cond_model=encoder))
        feature = encoder.extract_features
        feature.calls = 1  # warm-up completed
        probe = feature.probe
        probe.device = SimpleNamespace(index=0)
        probe.runners.update(onnx=Mock(), trt=Mock())
        probe.data["candidates"].update(onnx=dict(precision="fp32", gate="pass"),
                                        trt=dict(precision="fp32", gate="parity"))
        pixels = Mock(ndim=4, shape=(4, 3, 512, 512), device=probe.device, is_cuda=True, dtype="float32")
        pixels.contiguous.return_value = pixels
        torch = SimpleNamespace(float32="float32", cuda=SimpleNamespace(current_device=lambda: 0))
        with patch.dict(sys.modules, torch=torch), self.assertRaises(RuntimeError):
            feature(pixels)
        probe.runners["onnx"].assert_not_called()
        probe.runners["trt"].assert_not_called()
        self.assertIsNone(encoder.report()["runtime"])

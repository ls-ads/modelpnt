import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.throughput.generate import generate
from tools.throughput.saturate import check, search


class SaturationTests(unittest.TestCase):
    def test_fail_closed(self):
        facts = dict(runtime="onnx", width=8, encoder_width=1, calls=2, gate="pass",
                     precision="fp32", graph_sha256="a"*64)
        receipt = dict(width=8, backend=facts)
        check("onnx", receipt, 2)
        for runtime, seq in [("trt", 2), ("torch", 2), ("onnx", 3)]:
            with self.assertRaises(ValueError):
                check(runtime, receipt, seq)
        for key in list(facts):
            with self.assertRaises(ValueError):
                check("onnx", dict(width=8, backend={**facts, key: None}), 2)

    def test_stops(self):
        for pressure in (False, True):
            visited = []

            def trial(q, b, count, stage):
                visited.append((stage, q, b))
                self.assertLessEqual(q*b, count)
                self.assertEqual(count % b, 0)
                # Peak active speed at 8, rising delivery rate through depth four.
                duration = count*(abs(8-b)+2)
                receipt = dict(start=0, end=duration, peak_reserved_bytes=50 if pressure else 10,
                               device_free_before_bytes=100)
                return dict(records=[dict(receipt=receipt)], seconds=duration*(1+abs(q-4)))

            result = search(trial)
            self.assertEqual(result["selected"], 4 if pressure else 8)
            self.assertEqual(visited[-1], ("repeat", 4, result["selected"]))
            self.assertEqual([b for s, q, b in visited if s == "width"],
                             [4] if pressure else [4, 8, 16, 32])

    def test_compiled_recipe(self):
        with TemporaryDirectory() as root:
            for runtime in ("onnx", "trt"):
                p = Path(root)/runtime
                generate(p, runtime)
                self.assertTrue((p/"encoder_pilot.py").is_file())
                self.assertTrue((p/"onnx_probe.py").is_file())
                self.assertIn(f"import {runtime}_probe as backend", (p/"run.py").read_text("utf8"))

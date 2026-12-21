from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from tools.throughput import batch_probe as probe


class BatchWidth(unittest.TestCase):
    def test_all_widths_preserve_order(self):
        self.assertEqual(probe.WIDTHS, (1, 2, 4, 8, 16, 32, 64))
        for width in probe.WIDTHS:
            with self.subTest(width=width):
                strip = Image.new("RGBA", (512, 512*width))
                for i in range(width):
                    strip.putpixel((511, 512*i+511), (i, 0, 0, 255))
                self.assertEqual([p.getpixel((511, 511))[0] for p in probe.split(strip)],
                                 list(range(width)))

    def test_reject_malformed_or_unbounded(self):
        for mode, x, y in [("RGB", 512, 512), ("RGBA", 511, 512), ("RGBA", 512, 4097),
                           ("RGBA", 512, 512*3), ("RGBA", 512, 512*128)]:
            with self.assertRaises(ValueError):
                probe.split(SimpleNamespace(mode=mode, width=x, height=y))

    def test_oom_is_a_failed_batch(self):
        class OutOfMemoryError(Exception):
            pass

        cuda = SimpleNamespace(mem_get_info=lambda: (130, 200), max_memory_reserved=lambda: 190,
                               OutOfMemoryError=OutOfMemoryError)
        strip = Image.new("RGBA", (512, 4096))
        with TemporaryDirectory() as folder, patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=cuda)}):
            with patch.object(probe, "sample", side_effect=OutOfMemoryError("private diagnostic")):
                trace, _ = probe.generate({"params": {"seed": "42"}}, None, None, strip,
                                          Path(folder) / "meshes.tar", None, None)
        self.assertEqual(trace["width"], 8)
        self.assertEqual(trace["members"], [])
        self.assertTrue(trace["cuda_oom"])
        self.assertEqual(trace["phase"], "sample")
        self.assertEqual(trace["peak_reserved_bytes"], 190)
        self.assertEqual(trace["device_free_before_bytes"], 130)
        self.assertEqual(trace["device_total_bytes"], 200)
        self.assertNotIn("private diagnostic", str(trace))

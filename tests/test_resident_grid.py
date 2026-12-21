from collections import Counter
from concurrent.futures import Future
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest

from PIL import Image

from tools.throughput.generate import generate
from tools.throughput.grid import design, validate
from tools.throughput.resident_grid import options, dispatch
from tools.throughput.trellis import pack


class Grid(unittest.TestCase):
    def test_pairwise(self):
        profiles = [(q, *cfg) for q, cfg in design()[2:]]
        self.assertEqual(len(set(profiles)), 16)
        for i, j in combinations(range(6), 2):
            observed = Counter((p[i], p[j]) for p in profiles)
            self.assertEqual(len(observed), 4)
            self.assertEqual(set(observed.values()), {4})

    def test_generated(self):
        with TemporaryDirectory() as d:
            for runtime in ("torch", "onnx", "trt"):
                path = Path(d)/runtime
                generate(path, runtime, True)
                code = (path/"run.py").read_text("utf8")
                self.assertIn('args["low_vram"] = False', code)
                self.assertIn("return glb", code)
                self.assertIn("resident_grid.generate", code)
                self.assertTrue((path/"resident_grid.py").is_file())

    def test_config_roundtrip(self):
        with TemporaryDirectory() as d:
            path = Path(d)/"packet.png"
            im = Image.new("RGBA", (512, 512))
            config = (4, 2, 1, 0, 2)
            pack([im], path, config)
            with Image.open(path) as picture:
                self.assertEqual(config, options(picture.copy()))
            pack([im], path, (128, 2, 1, 0, 2))
            with Image.open(path) as picture, self.assertRaises(ValueError):
                options(picture)

    def test_concurrent_dispatch(self):
        for adaptive in (0, 1):
            seen, first = [], set()
            barrier = Barrier(2, timeout=5)

            def infer(slot, group):
                if slot not in first:
                    first.add(slot)
                    barrier.wait()
                return group

            def emit(group):
                seen.extend(group)
                finished = Future()
                finished.set_result(None)
                return [finished]

            items = list(range(16))
            dispatch(items if adaptive else [items[i:i+4] for i in range(0,16,4)],
                     4, 2, adaptive, True, infer, emit)
            self.assertEqual(sorted(seen), items)
            self.assertEqual(first, {0, 1})

    def test_mislabeled_lane(self):
        cfg = (8, 1, 1, 1, 2)
        row = dict(config=cfg, phase="complete", batches=[dict(slot=1, indices=[0])])
        with self.assertRaises(ValueError):
            validate(row, cfg, "torch", [])

    def test_grid_summary(self):
        from tools.throughput.grid_summary import summarize, RUNTIMES
        rows = []
        for runtime in RUNTIMES:
            cells = [dict(stage="control")]
            for i, (depth, cfg) in enumerate(design()[:2]):
                cells.append(dict(stage="sample", outputs=32, flagged=32*i, depth=depth, config=cfg,
                                  per_min=1+i, passing_per_min=1-i))
            rows.append(dict(runtime=runtime, device="A100", model="example", seed=42, inputs={}, rules={},
                             cells=cells))
        summary = summarize(rows)
        self.assertEqual(summary["shared"], 2)
        self.assertEqual(summary["raw_leader"], 2)
        self.assertEqual(summary["passing_leader"], 1)
        with self.assertRaises(ValueError):
            summarize(rows + [rows[0]])
        rows[-1]["device"] = "different"
        with self.assertRaises(ValueError):
            summarize(rows)

    def test_overlapping_periods(self):
        from tools.throughput.grid_report import timing
        r = dict(batches=[dict(slot=i, flow_start=i, flow_end=i+2, indices=[i]) for i in range(2)],
                 exports=[dict(start=2, cpu_start=3, end=4)], start=0, end=4, position=1,
                 peak=100, peak_reserved_bytes=200)
        stats = timing(r)
        self.assertEqual(stats["simultaneous_flow_s"], 1)
        self.assertTrue(stats["export_during_flow"])

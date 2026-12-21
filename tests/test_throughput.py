import configparser
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from tools.throughput.batch_probe import Noise, split
from tools.throughput.generate import generate
from tools.throughput.quality import rates, regressions
from tools.throughput.sweep import grid, measure
from tools.throughput.trellis import pack


class Throughput(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(set(grid(8)), {(q, b) for q in (1, 2, 4) for b in (1, 2, 4) if q*b <= 8})
        with self.assertRaises(ValueError):
            grid(7)

    def test_depth_and_fairness(self):
        for q, b in grid(8):
            pending, observed, sent = [], [], []

            def submit(group):
                observed.append(len(pending)+1)
                self.assertEqual(len(group), b)
                pending.append(group)
                sent.extend(group)
                return group

            def collect(ticket):
                self.assertEqual(ticket, pending.pop(0))

            cell = measure(list(range(8)), q, b, submit, collect, iter(range(100)).__next__)
            self.assertEqual(max(observed), q)
            self.assertEqual(sent, list(range(8)))
            self.assertFalse(pending)
            stats = rates(cell, [[]]*7+[["f"]])
            self.assertEqual(stats["flagged"], 1)
            self.assertAlmostEqual(stats["passing_per_min"]/stats["per_min"], 7/8)
            with self.assertRaises(ValueError):
                rates(cell, [])

    def test_latency_integrity(self):
        cell = measure(
            [1, 2], 1, 1, tuple, str, iter(range(10)).__next__)
        cell["records"][1]["sent"] = 1
        with self.assertRaises(ValueError):
            rates(cell, [[], []])

    def test_color_drift(self):
        import numpy as np
        from tools.throughput.appearance import drift
        xyz = np.array([[0., 0., 0.], [1., 1., 1.]])
        white = np.ones_like(xyz)
        self.assertEqual(drift((xyz, white), (xyz, white)), dict(rgb_mae=0, matched=1))
        self.assertEqual(drift((xyz, white), (xyz, white*0)), dict(rgb_mae=1, matched=1))
        with self.assertRaises(ValueError):
            drift((xyz, white), (xyz+3, white))

    def test_repeat_gate(self):
        controls = [dict(f=.9, defects=1), dict(f=.8, defects=2)]
        rules = dict(f=(1, .01), defects=(-1, 0))
        self.assertEqual(regressions(dict(f=.795, defects=2), controls, rules), [])
        self.assertEqual(regressions(dict(f=.78, defects=3), controls, rules), ["f", "defects"])
        for refs in [controls[:1], controls]:
            with self.assertRaises(ValueError):
                regressions(dict(f=float("nan"), defects=1), refs, rules)

    def test_generation(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "trial"
            generate(path)
            cfg = configparser.ConfigParser(interpolation=None)
            cfg.read(path / "recipe.ini")
            self.assertNotIn("many_product", cfg["batch"])
            self.assertEqual(cfg["batch"]["outputs"], "meshes.tar, result.json")
            for f in cfg["batch"]["support"].split(", "):
                self.assertTrue((path / f).is_file())
            pics = [Image.new("RGBA", (512, 512), (i, i, i, i)) for i in range(4)]
            pack(pics, path / "source.png")
            with Image.open(path / "source.png") as image:
                self.assertEqual(split(image), pics)
            with self.assertRaises(ValueError):
                split(Image.new("RGBA", (512, 513)))

    def test_noise(self):
        class Fake:
            def randn(self, n, size, generator):
                return [next(generator) for _ in range(n)]

            def cat(self, items):
                return sum(items, [])

            def sample(self, n):
                return torch.randn(n, 3)  # noqa: F821  scoped proxy

        streams = [iter(range(10)), iter(range(10))]
        fake = Fake()
        proxy = Noise(fake, streams, [1, 1])
        self.assertEqual(proxy.call(fake.sample, 2), [0, 0])
        with self.assertRaises(ValueError):
            proxy.call(fake.sample, 2)
        self.assertEqual(Noise(fake, streams, [2, 3]).call(fake.sample, 5), [1, 2, 1, 2, 3])
        with self.assertRaises(ValueError):
            Noise(fake, streams, [2, 1]).call(fake.sample, 4)

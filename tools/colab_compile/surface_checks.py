"""Colab tests for diagnostic meshes using the offline modelpnt evaluator."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from safetensors.numpy import save_file
import trimesh

from surfaces import pairs, score, surface


class Surfaces(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def add(self, name, mesh):
        path = self.folder/(name+".safetensors")
        save_file(dict(vertices=np.asarray(mesh.vertices).astype(np.float32),
                       faces=np.asarray(mesh.faces).astype(np.int64)), path)
        return path

    def test_pairs_and_fixed_axes(self):
        box = trimesh.creation.box(extents=[1, .25, .5])
        self.add("0-native_serial", box)
        self.add("0-trt_last1", box)
        self.add("1-native_serial", box)
        with self.assertRaises(ValueError):
            pairs(self.folder)
        self.add("1-trt_last1", trimesh.creation.box(extents=[.25, 1, .5]))
        rows = list(score(self.folder, self.folder))
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[1]["sha256"], rows[0]["sha256"])
        self.assertEqual(rows[1]["f_at_02"], 1.)
        self.assertEqual(rows[1]["boundary"], 0)
        self.assertLess(rows[3]["mean_iou"], .5)
        self.assertLess(rows[3]["f_at_02"], .5)

    def test_bad_index(self):
        path = self.folder/"bad.safetensors"
        save_file(dict(vertices=np.eye(3), faces=np.array([[0,1,3]])), path)
        with self.assertRaises(ValueError):
            surface(path, self.folder/"bad.ply")

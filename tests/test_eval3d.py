import json
from pathlib import Path
import tempfile
import unittest

from tools.eval3d.evaluate import evaluate, rotations, topology
from tools.trellis_accel.fixtures import objects


class QualityTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.ball, self.ring, self.steps, self.table = objects()

    def test_reference_and_missing_hole(self):
        self.assertEqual(len(list(rotations())), 24)
        self.ring.export(self.root / "ring.ply")
        self.ball.export(self.root / "wrong.stl")
        a = evaluate(self.root / "ring.ply", self.root / "ring.ply")
        b = evaluate(self.root / "wrong.stl", self.root / "ring.ply")
        self.assertAlmostEqual(a["shape"]["f_at_02"], 1)
        self.assertAlmostEqual(a["shape"]["mean_iou"], 1)
        self.assertLess(b["shape"]["mean_iou"], .8)
        self.assertLess(b["shape"]["f_at_02"], .5)
        self.assertEqual(a["topology"]["euler"], 0)
        self.assertEqual(b["topology"]["euler"], 2)
        json.dumps(a, allow_nan=False)

    def test_static_formats(self):
        for suffix in ["obj", "glb", "ply", "stl"]:
            path = self.root / ("part."+suffix)
            self.steps.export(path)
            result = evaluate(path)
            self.assertEqual(result["topology"]["boundary"], 0)
            self.assertEqual(result["topology"]["components"], 1)
            self.assertNotIn("shape", result)

    def test_open_duplicate_and_reversed(self):
        self.table.faces = self.table.faces[:-1]
        self.assertEqual(topology(self.table)["boundary"], 3)
        self.ball.faces = list(self.ball.faces) + [self.ball.faces[0]]
        self.assertEqual(topology(self.ball)["duplicates"], 1)
        self.steps.faces[0] = self.steps.faces[0][::-1]
        self.assertEqual(topology(self.steps)["inconsistent"], 3)

    def test_other_generator_balanced_series(self):
        from tools.eval3d.series import summarize
        self.steps.export(self.root / "asset.ply")
        manifest = self.root / "series.json"
        def run(backend):
            return dict(case="stairs", backend=backend, actual_backend=backend, seconds=1,
                        input="asset.ply", output="asset.ply", reference="asset.ply")
        cfg = dict(model="other", revision="1", hardware="cpu", baseline="native",
                   runs=[run("native"), run("native"), run("compiled")])
        manifest.write_text(json.dumps(cfg))
        report = summarize(manifest)
        self.assertEqual(report["summary"]["compiled"]["median_f"], 1)
        self.assertNotIn(str(self.root), json.dumps(report))
        for change in ({"actual_backend":"fallback"}, {"case":"unknown"}, {"output":"../outside"}):
            cfg["runs"][-1] = dict(run("compiled"), **change)
            manifest.write_text(json.dumps(cfg))
            with self.assertRaises(ValueError):
                summarize(manifest)

    def test_embedded_color_and_collapsed_uv(self):
        import numpy as np
        from PIL import Image
        import trimesh
        material = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.new("RGB", (16, 16)))
        self.steps.visual = trimesh.visual.TextureVisuals(uv=np.zeros((len(self.steps.vertices), 2)),
                                                        material=material)
        path = self.root / "bad-atlas.glb"
        self.steps.export(path)
        info = evaluate(path)["candidate"]["materials"]
        self.assertEqual(info["collapsed_uv_triangles"], len(self.steps.faces))
        self.assertEqual(info["base_color_sizes"], [[16, 16]])

    def test_points_with_mesh_and_cloud(self):
        from tools.eval3d.evaluate import evaluate_points
        import trimesh
        path = self.root / "points.xyz"
        path.write_text("0 0 0\n0 1 0\n1 1 1\n1 1 0\n")
        result = evaluate_points(path, path)
        self.assertEqual(result["shape"]["f_at_02"], 1)
        self.assertNotIn("topology", result)
        cloud = self.root / "points.ply"
        trimesh.points.PointCloud(self.steps.vertices).export(cloud)
        self.steps.export(self.root / "mesh.ply")
        self.assertEqual(evaluate_points(cloud, self.root / "mesh.ply")["candidate"]["points"], len(self.steps.vertices))
        path.write_text("0 0 0\n0 nan 0\n1 1 0\n")
        with self.assertRaises(ValueError):
            evaluate_points(path, cloud)

    def test_invalid_file(self):
        for ext in ("glb", "txt"):
            path = self.root / ("bad."+ext)
            path.write_bytes(bytes(32))
            with self.assertRaises(ValueError):
                evaluate(path)

"""python -B -m unittest discover -s recipes/batch_common"""
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stages  # noqa: E402


def recipe(output_use="releasable"):
    return {"name": "demo", "output_use": output_use, "licence": "MIT", "licence_url": "https://example.test/l",
            "restriction": "" if output_use == "releasable" else "A dependency is non-commercial.",
            "produces": "object-mesh", "gated": ["owner/gated"], "pins": {"code": "a" * 40}, "params": {"seed": "1"},
            "unverified": ["runtime"], "min_vram_gb": 24}


def glb(path, body=b"{}  "):
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body)


class FakeMesh:
    vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    faces = [[0, 1, 2], [0, 0, 1]]
    area_faces = [0.5, 0.0]
    bounds = [[0, 0, 0], [1, 1, 0]]
    extents = [1, 1, 0]
    is_watertight = False


class StagesTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)

    def run_in(self, name, output_use="releasable", machine="m1"):
        out = self.root / name
        out.mkdir(exist_ok=True)
        return stages.Run({"recipe": recipe(output_use), "colab_id": "c-1"}, out, machine=lambda: machine)

    def test_private_study_outputs_are_marked_in_folder_and_file_name(self):
        with self.assertRaises(ValueError):
            self.run_in("out", "private-study")
        run = self.run_in("PRIVATE-study", "private-study")
        self.assertEqual(run.name("candidate.glb"), "PRIVATE-study-candidate.glb")
        self.assertEqual(run.path("result.json").parent.name, "PRIVATE-study")
        self.assertEqual(self.run_in("out").name("candidate.glb"), "candidate.glb")
        # An accepted restriction is recorded, not enforced by renaming.
        accepted = self.run_in("out", "owner-accepted")
        self.assertEqual(accepted.name("candidate.glb"), "candidate.glb")
        result = accepted.result({}, {})
        self.assertEqual((result["output_use"], result["private"]), ("owner-accepted", False))
        self.assertEqual(result["restriction"], "A dependency is non-commercial.")
        self.assertTrue((accepted.out / "result.json").is_file())

    def test_a_stage_is_skipped_only_when_its_outputs_are_proven(self):
        run, calls = self.run_in("out"), []

        def work():
            calls.append(1)
            (run.out / "a.bin").write_bytes(b"one")
            return {"peak": 7}

        self.assertEqual(run.stage("make", work, outputs=["a.bin"], key="k"), {"peak": 7})
        again = self.run_in("out")
        self.assertEqual(again.stage("make", work, outputs=["a.bin"], key="k"), {"peak": 7})
        self.assertTrue(again.stages["make"]["skipped"])
        self.assertEqual(len(calls), 1)
        # Another input, a changed file or a missing file: it runs again.
        self.run_in("out").stage("make", work, outputs=["a.bin"], key="other")
        (run.out / "a.bin").write_bytes(b"tampered")
        self.assertIsNone(self.run_in("out").proven("make", "other"))
        self.run_in("out").stage("make", work, outputs=["a.bin"], key="other")
        (run.out / "a.bin").unlink()
        self.assertIsNone(self.run_in("out").proven("make", "other"))
        self.assertEqual(len(calls), 3)

    def test_local_products_do_not_count_on_another_machine(self):
        product = self.root / "installed"
        product.mkdir()
        run = self.run_in("out")
        run.stage("install", lambda: None, local=[product], key="k")
        self.assertIsNotNone(self.run_in("out").proven("install", "k"))
        self.assertIsNone(self.run_in("out", machine="m2").proven("install", "k"))
        product.rmdir()
        self.assertIsNone(self.run_in("out").proven("install", "k"))

    def test_a_stage_with_nothing_to_show_is_never_skipped(self):
        run = self.run_in("out")
        run.stage("preview", lambda: {"skipped": "why"}, key="k")
        self.assertIsNone(run.proven("preview", "k"))
        with self.assertRaises(RuntimeError):
            run.stage("make", lambda: None, outputs=["never.bin"])

    def test_result_carries_licence_revisions_and_output_hashes(self):
        run = self.run_in("PRIVATE-study", "private-study")
        glb(run.path("candidate.glb"))
        run.stage("generate", lambda: {"peak_vram_bytes": 5}, outputs=[run.name("candidate.glb")])
        value = run.result({"owner/model": "b" * 40}, {"peak_vram_bytes": 5, "gpu": {"name": "Test GPU"}})
        saved = json.loads((run.out / "PRIVATE-study-result.json").read_text())
        self.assertEqual(saved, value)
        for key in ("recipe", "output_use", "restriction", "produces", "private", "licence", "licence_url", "gated", "revisions",
                    "params", "unverified", "stages", "outputs", "peak_vram_bytes", "gpu"):
            self.assertIn(key, saved)
        self.assertTrue(saved["private"])
        self.assertEqual(saved["licence"], "MIT")
        self.assertEqual(list(saved["outputs"]), ["PRIVATE-study-candidate.glb"])
        self.assertEqual(len(saved["outputs"]["PRIVATE-study-candidate.glb"]["sha256"]), 64)
        self.assertFalse(saved["stages"]["generate"]["skipped"])

    def test_glb_validation_reads_geometry_or_says_why_not(self):
        path = self.root / "a.glb"
        glb(path)
        report = stages.validate_glb(path, load=lambda _: FakeMesh())
        self.assertEqual(report["geometry"], {
            "vertices": 3, "faces": 2, "bounds": [[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
            "extents": [1.0, 1.0, 0.0], "watertight": False, "degenerate_faces": 1})
        path.write_bytes(path.read_bytes() + b"extra")
        with self.assertRaises(ValueError):
            stages.validate_glb(path, load=lambda _: FakeMesh())

        class Empty(FakeMesh):
            vertices, faces, area_faces = [], [], []

        glb(path)
        with self.assertRaises(ValueError):
            stages.validate_glb(path, load=lambda _: Empty())

    def test_preview_falls_back_and_never_leaves_a_fake_image(self):
        targets = [(self.root / "p-030.png", 30)]

        def broken(_glb, targets, _size):
            Path(targets[0][0]).write_bytes(b"half")
            raise ImportError("no renderer")

        def works(_glb, targets, _size):
            Path(targets[0][0]).write_bytes(b"png")
            return {"renderer": "stand-in", "textured": False}

        report = stages.render_preview("a.glb", targets, renderers=(broken, works))
        self.assertEqual(report["frames"], ["p-030.png"])
        self.assertEqual(report["tried"], ["broken: ImportError"])
        report = stages.render_preview("a.glb", targets, renderers=(broken,))
        self.assertEqual(report["frames"], [])
        self.assertIn("skipped", report)
        self.assertFalse(targets[0][0].exists())

    def test_gpu_check_uses_nominal_gigabytes(self):
        class Properties:
            name = "Test L4"
            total_memory = 23034 * 2**20

        class Cuda:
            available = True

            def is_available(self):
                return self.available

            def get_device_properties(self, _index):
                return Properties()

        class Torch:
            cuda = Cuda()

        self.assertEqual(stages.check_gpu(24, Torch())["name"], "Test L4")
        with self.assertRaises(RuntimeError):
            stages.check_gpu(40, Torch())
        Torch.cuda.available = False
        with self.assertRaises(RuntimeError):
            stages.check_gpu(1, Torch())

    def test_a_script_run_by_hand_is_refused(self):
        job = self.root / "job.json"
        job.write_text("{}")
        with self.assertRaises(ValueError):
            stages.load_job({"MODELPNT_JOB": str(job), "MODELPNT_OUT_DIR": ".", "MODELPNT_INPUT_DIR": "."})


if __name__ == "__main__":
    unittest.main()

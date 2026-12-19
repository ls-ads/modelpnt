"""python -B -m unittest discover -s recipes/batch_common"""
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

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

    def shared_run(self, name, work, machine="m1", cache=lambda action, body, wait_s: None):
        out = self.root / name
        out.mkdir(exist_ok=True)
        return stages.Run({"recipe": recipe(), "colab_id": name}, out, machine=lambda: machine, work=work, cache=cache)

    def test_a_second_run_under_another_prefix_skips_an_install_that_is_still_on_the_disk(self):
        work = self.root / "work"
        work.mkdir()
        built = []

        def build():
            built.append(1)
            (work / "env").mkdir(exist_ok=True)
            return {"torch": "2.6.0"}

        first = self.shared_run("out-a", work)
        first.stage("install", build, local=[work / "env"], key="pins", shared=True)
        # The same work folder, an empty output folder: another prefix's run.
        second = self.shared_run("out-b", work)
        self.assertEqual(second.stage("install", build, local=[work / "env"], key="pins", shared=True),
                         {"torch": "2.6.0"})
        self.assertEqual((len(built), second.stages["install"]["skipped"]), (1, True))
        # This run's own folder says the stage is done, and how.
        marker = json.loads((second.out / "stages" / "install.json").read_text())
        self.assertEqual((marker["key"], marker["reused"]), ("pins", True))
        # Other pins, another machine, a missing product, or a stage that
        # did not say its products can be shared: it builds.
        for run, key, shared in (
            (self.shared_run("out-c", work), "other pins", True),
            (self.shared_run("out-d", work, machine="m2"), "pins", True),
            (self.shared_run("out-e", work), "pins", False),
        ):
            before = len(built)
            run.stage("install", build, local=[work / "env"], key=key, shared=shared)
            self.assertEqual(len(built), before + 1, run.out.name)
        self.shared_run("out-f", work).stage("install", build, local=[work / "env"], key="pins", shared=True)
        (work / "env").rmdir()
        before = len(built)
        self.shared_run("out-g", work).stage("install", build, local=[work / "env"], key="pins", shared=True)
        self.assertEqual(len(built), before + 1)
        # A stage with outputs is never shared: its products are the run's own.
        run = self.shared_run("out-h", work)
        run.stage("make", lambda: (run.out / "a.bin").write_bytes(b"1") and None, outputs=["a.bin"],
                  local=[work / "env"], key="k", shared=True)
        self.assertFalse((work / stages.LOCAL_MARKERS / "make.json").exists())

    def test_an_environment_is_built_while_holding_the_machines_install_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder) / "work"
            events, now = [], [1000.0]

            class Held:
                def __init__(self, path):
                    events.append(("asked", path))

                def __enter__(self):
                    now[0] += 40  # another run's build had it
                    events.append("held")

                def __exit__(self, *_):
                    events.append("let go")

            def build():
                events.append("build")
                (work / "env").mkdir(parents=True)

            def run_in(name):
                run = self.shared_run(name, work)
                run.clock, run.lock = (lambda: now[0]), "/w/.install.lock"
                return run

            with mock.patch.object(stages, "held", Held):
                run = run_in("out-a")
                run.stage("install", build, local=[work / "env"], key="k", shared=True)
                self.assertEqual(events, [("asked", "/w/.install.lock"), "held", "build", "let go"])
                self.assertEqual(stages.stage_summary(run.stages["install"])["waited_s"], 40)
                # A stage that builds nothing shared takes no lock.
                events.clear()
                (run.out / "made.txt").write_text("x")
                run.stage("generate", lambda: events.append("generate"), outputs=["made.txt"], key="k")
                self.assertEqual(events, ["generate"])
                # Built by whoever held the lock meanwhile: found, not built again.
                events.clear()
                other = run_in("out-b")
                first_look = other.proven
                looks = []

                def proven(stage, key="", shared=False):
                    looks.append(1)
                    return first_look(stage, key, shared) if len(looks) > 1 else None

                other.proven = proven
                other.stage("install", build, local=[work / "env"], key="k", shared=True)
                self.assertEqual(events, [("asked", "/w/.install.lock"), "held", "let go"])
                self.assertTrue(other.stages["install"]["skipped"])
        # The real lock holds nothing when no path is named, and is a file lock where there is one.
        with stages.held(""):
            pass
        with tempfile.TemporaryDirectory() as folder:
            with stages.held(str(Path(folder) / "locks" / "install.lock")) as lock:
                self.assertEqual(lock.file is not None, os.name == "posix")

    def test_an_environment_is_restored_from_the_cache_or_built_and_stored(self):
        work = self.root / "work"
        work.mkdir()
        asked, built = [], []

        def build():
            built.append(1)
            (work / "env").mkdir(exist_ok=True)
            return {"torch": "2.6.0"}

        def cache_with(restore, save=None):
            def cache(action, body, wait_s):
                asked.append((action, body["paths"], body["key"]))
                if isinstance(save, Exception) and action == "save":
                    raise save
                if action == "restore" and restore and restore.get("state") == "hit" and restore.get("unpacks", True):
                    (work / "env").mkdir(exist_ok=True)
                return restore if action == "restore" else save
            return cache

        def stage(name, cache):
            run = self.shared_run(name, work, cache=cache)
            info = run.stage("install", build, local=[work / "env"], key="pins", cache=["env"])
            return run, info

        # Nothing cached: it builds, and the result is offered to the cache.
        run, info = stage("out-a", cache_with({"state": "miss"}, {"state": "saved"}))
        self.assertEqual((len(built), info), (1, {"torch": "2.6.0"}))
        self.assertEqual([a[0] for a in asked], ["restore", "save"])
        self.assertEqual(run.stages["install"]["cache"], "saved")
        self.assertEqual(stages.stage_summary(run.stages["install"]),
                         {"seconds": run.stages["install"]["seconds"], "skipped": False, "cache": "saved"})
        # The key names the recipe and the stage as well as the pins.
        self.assertRegex(asked[0][2], "^[0-9a-f]{64}$")
        self.assertNotEqual(asked[0][2], run._cache_key("other", "pins"))
        # A new machine and a hit: nothing is built, and nothing stored again.
        (work / "env").rmdir()
        del asked[:]
        hit = {"state": "hit", "info": {"torch": "2.6.0", "from": "cache"}}
        run, info = stage("out-b", cache_with(hit))
        self.assertEqual((len(built), info["from"]), (1, "cache"))
        self.assertEqual([a[0] for a in asked], ["restore"])
        self.assertTrue(run.stages["install"]["skipped"] and run.stages["install"]["restored"])
        self.assertTrue(json.loads((run.out / "stages" / "install.json").read_text())["restored"])
        # Every way a restore can go wrong ends in a normal build: no
        # reply, a damaged archive, a reply without facts, a hit that left
        # the stage's products missing.
        for number, reply in enumerate((None, {"state": "miss", "reason": "the archive is not the one its record describes"},
                                        {"state": "hit"}, dict(hit, unpacks=False))):
            (work / "env").rmdir()
            (work / stages.LOCAL_MARKERS / "install.json").unlink()
            before = len(built)
            run, info = stage(f"out-x{number}", cache_with(reply, None))
            self.assertEqual((len(built), info), (before + 1, {"torch": "2.6.0"}), reply)
            self.assertFalse(run.stages["install"]["skipped"])
            self.assertEqual(run.stages["install"]["cache"], "off")
        # Storing that never answers costs the next runtime a build, not this run.
        (work / "env").rmdir()
        (work / stages.LOCAL_MARKERS / "install.json").unlink()
        run, info = stage("out-slow", cache_with({"state": "miss"}, TimeoutError("slow")))
        self.assertEqual((info, run.stages["install"]["cache"]), ({"torch": "2.6.0"}, "timeout"))
        # A restore that never answers ends the stage: nothing is built over half an archive.
        (work / "env").rmdir()
        (work / stages.LOCAL_MARKERS / "install.json").unlink()

        def silent(action, body, wait_s):
            self.assertEqual(wait_s, stages.RESTORE_WAIT_S)
            raise TimeoutError("no reply")

        before = len(built)
        with self.assertRaises(TimeoutError):
            stage("out-silent", silent)
        self.assertEqual(len(built), before)
        # A run with no cache at all asks nobody.
        self.assertIsNone(stages.ask_cache("restore", {}, environment={}))

    def test_asking_the_cache_waits_for_a_reply_and_cancels_when_none_comes(self):
        folder = self.root / "cache"
        folder.mkdir()
        now = [100.0]

        def answer(seconds):
            now[0] += seconds
            request = json.loads((folder / "request.json").read_text())
            if request["action"] == "restore":
                (folder / f"reply-{request['id']}.json").write_text(json.dumps({"state": "miss"}))

        environment = {"MODELPNT_CACHE_DIR": str(folder)}
        reply = stages.ask_cache("restore", {"key": "k", "paths": ["env"]}, 60, environment, lambda: now[0], answer)
        self.assertEqual(reply, {"state": "miss"})
        request = json.loads((folder / "request.json").read_text())
        self.assertEqual((request["action"], request["key"], request["paths"]), ("restore", "k", ["env"]))
        with self.assertRaises(TimeoutError):
            stages.ask_cache("save", {"key": "k", "paths": ["env"]}, 60, environment, lambda: now[0], answer)
        self.assertEqual(json.loads((folder / "cancel.json").read_text())["id"],
                         json.loads((folder / "request.json").read_text())["id"])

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

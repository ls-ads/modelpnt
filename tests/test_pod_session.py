"""python -B -m unittest discover -s tests -p "test_*.py"

A RunPod session's supervisor (src/pod_session.py): the preparation before
the queue, and the Pod's own way of ending after it. The queue itself is
the Colab session's and is tested in test_colab_session.py. Nothing
reaches the network.
"""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from colab_standin import TOKEN, launcher, load, session

pod = load("pod_session", "pod_session.py")


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


RECIPE = {"name": "clip", "output_use": "owner-accepted", "params": {"seed": "10"}}


class PodSessionTest(unittest.TestCase):
    def setUp(self):
        offline = mock.patch.object(launcher.urllib.request, "urlopen", side_effect=AssertionError("network"))
        offline.start()
        self.addCleanup(offline.stop)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name) / "sessions" / "s-1"
        (self.dir / "scripts").mkdir(parents=True)
        (self.dir / "scripts" / "run.py").write_text("print('entry')\n")
        self.clock = Clock()
        info = {"session_id": "s-1", "idle_s": 600, "max_life_s": 3600, "stop_at_unix": self.clock.now + 3600,
                "bucket": "b", "prefix": "art/s", "weights_prefix": "art/w", "entry": "run.py",
                "weights": ["w/model.bin"], "recipe": RECIPE, "first_job_grace_s": 0}
        (self.dir / "session.json").write_text(json.dumps(info))
        self.recorded = []

    def record(self, folder, info, tokens):
        self.recorded.append(json.loads((Path(folder) / "status.json").read_text())["state"])
        return "ok"

    class Store:
        def __init__(self, bucket, prefix, tokens, held=("w/model.bin",)):
            self.prefix, self.tokens, self.held = prefix, tokens, held

        def names(self, folder):
            return [(name, 7) for name in self.held]

    def supervise(self, **options):
        options.setdefault("store", self.Store)
        options.setdefault("record", self.record)
        return pod.supervise(self.dir, TOKEN, clock=self.clock, sleep=self.clock.sleep, **options)

    def test_ssh_weights_prepare_without_a_store_or_token(self):
        info = pod.read(self.dir)
        info.update(ssh_files=True, bucket="")
        launcher.write_json(self.dir / "session.json", info)
        path = self.dir / "weights/w/model.bin"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"weights")

        def run_queue(folder, clock, sleep, ask, tokens):
            self.assertFalse(tokens())
            return ask()

        result = pod.supervise(self.dir, "", clock=self.clock, sleep=self.clock.sleep,
                               store=mock.Mock(side_effect=AssertionError("bucket")),
                               prepare=lambda *args: {}, run_queue=run_queue)
        self.assertIn("record local", result)
        self.assertEqual(pod.report(self.dir)["prepare"]["restore"]["bytes"], 7)

    def test_the_weights_are_fetched_once_the_recipe_prepares_and_then_the_queue_runs(self):
        fetched, steps = [], []

        def fetch(store, wanted, report):
            fetched.append((store.prefix, wanted))
            report({"bytes": 7, "of_bytes": 7})
            return {"bytes": 7, "of_bytes": 7, "mb_per_s": 300.0}

        def prepare(folder, info, deadline):
            steps.append(json.loads((Path(folder) / "prepare.json").read_text())["step"])
            # A job may be queued while the session prepares.
            self.assertEqual(pod.report(folder)["state"], "preparing")
            return {"gpu": {"name": "card"}, "stages": {"install": 139}, "serving": {"pid": 9}}

        def run_queue(folder, clock, sleep, ask, tokens):
            self.assertEqual(tokens(), TOKEN)
            launcher.write_json(Path(folder) / "status.json", {"state": "released", "reason": "idle"})
            return ask()

        said = self.supervise(fetch=fetch, prepare=prepare, run_queue=run_queue)
        self.assertEqual(fetched, [("art/w", [("inputs/w/model.bin", self.dir / "weights" / "w/model.bin", 7)])])
        self.assertEqual(steps, ["prepare"])
        prepared = json.loads((self.dir / "prepare.json").read_text())
        self.assertEqual(prepared["step"], "ready")
        self.assertEqual(prepared["restore"]["mb_per_s"], 300.0)
        self.assertEqual(prepared["prepared"]["serving"], {"pid": 9})
        # The queue's end is the Pod's: the record goes to the bucket, then
        # the file the Pod's own command waits for is written.
        self.assertEqual((self.dir / "release").read_text(), "idle")
        self.assertEqual(self.recorded, ["released"])
        self.assertIn("released by the Pod's own command", said)
        # No token in any file the session wrote.
        for path in self.dir.rglob("*"):
            if path.is_file():
                self.assertNotIn(TOKEN.encode(), path.read_bytes(), path)

    def test_weights_not_staged_end_the_session_before_anything_is_fetched_or_queued_runs_ran(self):
        run = self.dir / "jobs" / "j-1"
        run.mkdir(parents=True)
        (self.dir / "queue").mkdir()
        launcher.write_json(self.dir / "queue" / "000001.json", {"run": str(run), "run_id": "j-1"})
        store = lambda bucket, prefix, tokens: self.Store(bucket, prefix, tokens, held=())  # noqa: E731
        said = self.supervise(store=store, fetch=lambda *a: self.fail("fetched"),
                              prepare=lambda *a: self.fail("prepared"), run_queue=lambda *a, **k: self.fail("ran"))
        self.assertIn("not staged under the weights prefix: w/model.bin", said)
        self.assertEqual((self.dir / "release").read_text(), "failed")
        self.assertEqual(json.loads((run / "status.json").read_text())["state"], "interrupted")
        self.assertEqual(list((self.dir / "queue").iterdir()), [])
        self.assertEqual(self.recorded, ["released"])

    def test_a_refused_restore_or_a_failed_preparation_ends_the_pod_with_the_reason(self):
        def refused(store, wanted, report):
            raise launcher.StoreError(401)

        said = self.supervise(fetch=refused, prepare=lambda *a: self.fail("prepared"))
        self.assertEqual(said, "weights restore failed (401)")
        self.assertTrue((self.dir / "release").exists())
        (self.dir / "release").unlink()

        def broken(folder, info, deadline):
            raise RuntimeError("the recipe's preparation ended with exit code 1: see prepare.log")

        said = self.supervise(fetch=lambda *a: {}, prepare=broken)
        self.assertIn("exit code 1", said)
        status = json.loads((self.dir / "status.json").read_text())
        self.assertEqual((status["state"], status["record"]), ("released", "ok"))
        self.assertEqual(json.loads((self.dir / "prepare.json").read_text())["step"], "failed")

    def test_the_recipe_prepares_in_the_shared_work_folder_with_its_weights_as_inputs(self):
        (self.dir / "scripts" / "run.py").write_text(
            "import json, os, pathlib, sys\n"
            "assert sys.argv[1:] == ['--prepare']\n"
            "job = json.loads(pathlib.Path(os.environ['MODELPNT_JOB']).read_text())\n"
            "out = pathlib.Path(os.environ['MODELPNT_OUT_DIR'])\n"
            "(out / 'prepared.json').write_text(json.dumps({'inputs': job['inputs'], 'cwd': os.getcwd(),\n"
            "    'in': os.environ['MODELPNT_INPUT_DIR']}))\n")
        info = pod.read(self.dir)
        prepared = pod.run_prepare(self.dir, info, self.clock.now + 600, clock=self.clock, sleep=lambda _s: None)
        self.assertEqual(prepared["inputs"], ["w/model.bin"])
        self.assertEqual(Path(prepared["cwd"]).resolve(), (self.dir / "work").resolve())
        self.assertEqual(Path(prepared["in"]), self.dir / "weights")
        # A preparation that fails, or writes nothing, says so.
        (self.dir / "scripts" / "run.py").write_text("import sys\nsys.exit(3)\n")
        with self.assertRaises(RuntimeError) as raised:
            pod.run_prepare(self.dir, info, self.clock.now + 600, clock=self.clock, sleep=lambda _s: None)
        self.assertIn("exit code 3", str(raised.exception))
        self.assertEqual(pod.report(self.dir)["prepare"]["exit_code"], 3)

    def test_a_job_is_given_the_sessions_scripts_and_weights_by_link_and_nothing_outside_its_jobs(self):
        if sys.platform == "win32":
            self.skipTest("symbolic links need a privilege Windows does not give by default")
        (self.dir / "weights" / "w").mkdir(parents=True)
        (self.dir / "weights" / "w" / "model.bin").write_bytes(b"weights")
        run = self.dir / "jobs" / "j-1"
        run.mkdir(parents=True)
        pod.link_job(self.dir, run)
        self.assertEqual((run / "inputs" / "w" / "model.bin").read_bytes(), b"weights")
        self.assertEqual((run / "run.py").read_text(), "print('entry')\n")
        pod.link_job(self.dir, run)  # twice is once
        with self.assertRaises(ValueError):
            pod.link_job(self.dir, self.dir.parent / "elsewhere")

    def test_resident_pipeline_must_be_alive_for_readiness(self):
        info = pod.read(self.dir)
        info.update(ssh_files=True, bucket="", resident=True, slots=1)
        launcher.write_json(self.dir / "session.json", info)
        self.assertTrue(pod.prepare_job(self.dir, info)["resident"])
        self.assertFalse(pod.prepare_job(self.dir, dict(info, bucket="unexpected"))["resident"])
        ready = {"pid": 42, "state": "ready"}
        launcher.write_json(self.dir / "prepare.json", {"step": "ready", "prepared": {"serving": ready}})
        launcher.write_json(self.dir / "resident.json", ready)
        with mock.patch.object(session, "report", return_value={"state": "idle"}), \
                mock.patch.object(launcher, "alive", return_value=True) as alive:
            self.assertEqual(pod.report(self.dir)["prepare"]["step"], "ready")
            alive.return_value = False
            self.assertEqual(pod.report(self.dir)["prepare"]["step"], "failed")
            alive.return_value = True
            launcher.write_json(self.dir / "resident.json", dict(ready, pid=43))
            self.assertEqual(pod.report(self.dir)["prepare"]["step"], "failed")

    def test_install_phase_is_bounded_and_cannot_claim_readiness(self):
        launcher.write_json(self.dir / "status.json", {"state": "preparing", "pid": os.getpid()})
        launcher.write_json(self.dir / "prepare.json", {"step": "prepare"})
        phase = self.dir / "prepare" / "out" / "native-phase.json"
        phase.parent.mkdir(parents=True)
        for name in ("torch", "packages", "flash", "native", "verify"):
            launcher.write_json(phase, {"phase": name, "unrelated": "ignored"})
            self.assertEqual(pod.report(self.dir)["prepare"], {"step": "prepare", "phase": name})
        launcher.write_json(phase, {"phase": "ready"})
        self.assertEqual(pod.report(self.dir)["prepare"], {"step": "prepare"})
        launcher.write_json(self.dir / "resident.json", {"state": "loading"})
        self.assertEqual(pod.report(self.dir)["prepare"], {"step": "prepare", "phase": "load"})

    def test_a_job_queued_while_the_session_prepares_waits_in_the_queue(self):
        launcher.write_json(self.dir / "status.json", {"state": "preparing", "pid": os.getpid()})
        run = self.dir / "jobs" / "j-1"
        run.mkdir(parents=True)
        (run / "job.json").write_text(json.dumps({"colab_id": "j-1", "entry": "run.py", "out_name": "out"}))
        (self.dir / "queue").mkdir()
        queued = session.enqueue(self.dir, run, clock=self.clock, deliver=lambda *_: None)
        self.assertEqual((queued["queued"], queued["queue_position"]), (True, 1))
        (self.dir / "prepare.log").write_bytes(b"x" * 5000 + b"installing torch")
        seen = pod.report(self.dir, clock=self.clock)
        self.assertEqual((seen["state"], seen["queued"], seen["released"]), ("preparing", ["000001.json"], False))
        # The end of the preparation's own log, so a caller can see it go.
        self.assertTrue(seen["prepare_log"].endswith("installing torch"))
        self.assertEqual(len(seen["prepare_log"]), pod.LOG_TAIL)


if __name__ == "__main__":
    unittest.main()

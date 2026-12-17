"""Offline unit and CPU subprocess checks for the grip task."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_job as job


PAYLOAD = hashlib.sha256(b"fixture").hexdigest()
REPORT = {
    "payload": PAYLOAD,
    "device": "NVIDIA L4",
    "cases": {"thumb_L": [[[0, -1], [0.0, 1.1, 2.0, 0.5]]]},
}


class JobTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.worker = Path(folder.name) / "worker.py"
        self.output = self.worker.with_name("result.json")
        self.source = ("print(" + repr(json.dumps(REPORT)) + ")\n").encode()
        self.worker.write_bytes(self.source)
        self.sha = hashlib.sha256(self.source).hexdigest()

    def run_source(self, code):
        self.worker.write_bytes(code)
        job.run(self.worker, self.output, hashlib.sha256(code).hexdigest(), PAYLOAD)

    def test_cpu_fixture_produces_one_replayable_report(self):
        job.run(self.worker, self.output, self.sha, PAYLOAD)
        self.assertEqual(json.loads(self.output.read_bytes()), REPORT)
        with patch.object(job, "execute") as execute, self.assertRaises(FileExistsError):
            job.run(self.worker, self.output, self.sha)
        execute.assert_not_called()

    def test_authorization_before_execution(self):
        with patch.object(job, "execute") as execute:
            for token in (None, "", "bad", "0" * 64, self.sha + "\n"):
                with self.subTest(token=token), self.assertRaises(ValueError):
                    job.run(self.worker, self.output, token)
            self.worker.write_bytes(self.source + b"print(1)")
            with self.assertRaises(ValueError):
                job.run(self.worker, self.output, self.sha)
            with patch.object(job, "MAX_WORKER", 5), self.assertRaises(ValueError):
                self.run_source(self.source)
            execute.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_mount_changes_do_not_replace_verified_code(self):
        original = job.execute

        def replace(source):
            self.worker.write_bytes(b"raise SystemExit(99)")
            return original(source)

        with patch.object(job, "execute", side_effect=replace):
            job.run(self.worker, self.output, self.sha)
        self.assertEqual(json.loads(self.output.read_bytes()), REPORT)

    def test_racing_result_is_never_overwritten(self):
        def competing_writer(_):
            self.output.write_bytes(b"first")
            return json.dumps(REPORT).encode()

        with patch.object(job, "execute", side_effect=competing_writer), self.assertRaises(FileExistsError):
            job.run(self.worker, self.output, self.sha)
        self.assertEqual(self.output.read_bytes(), b"first")

    def test_failed_and_malformed_workers_publish_nothing(self):
        for source in (self.source + b"raise SystemExit(2)", self.source * 2, b"print('oops')", b"pass"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                self.run_source(source)
            self.assertFalse(self.output.exists())

    def test_bounded_output_and_timeout(self):
        with patch.object(job, "MAX_RESULT", 128), self.assertRaises(ValueError):
            self.run_source(b"print('x' * 500000)")
        with patch.object(job, "TIMEOUT", 0.15), self.assertRaises(ValueError):
            self.run_source(b"import time; time.sleep(10)")
        self.assertFalse(self.output.exists())

    def test_reject_invalid_reports(self):
        row = REPORT["cases"]["thumb_L"]
        for change in [
            {"device": "cpu"}, {"payload": "bad"}, {"payload": "a" * 64},
            {"cases": {}}, {"cases": []}, {"cases": {"": row}},
            {"cases": {"thumb_L": []}}, {"cases": {"thumb_L": [[[], []]]}},
            {"cases": {"thumb_L": [[[1, 2], [3, 4, 5, True]]]}},
            {"cases": {"thumb_L": [[[1, 2], [3, 4, 5, float("nan")]]]}},
            {"cases": {"thumb_L": [[[1, 2], [3, 4, 5, float("inf")]]]}},
            {"extra": "unsupported"},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                job.validate(json.dumps({**REPORT, **change}).encode(), PAYLOAD)
        for data in (b"[]", b"{}", b"\xff", b'{"device":"L4","device":"cpu"}'):
            with self.assertRaises(ValueError):
                job.validate(data, PAYLOAD)
        job.validate(json.dumps(dict(REPORT, device="L4")).encode(), PAYLOAD)


if __name__ == "__main__":
    unittest.main()

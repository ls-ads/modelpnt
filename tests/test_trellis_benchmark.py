"""Exercise the pilot benchmark only on loopback with synthetic data."""

import json
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.trellis_pilot import benchmark


class BenchmarkTests(unittest.TestCase):
    def test_comparison_measures_reuse_and_verifies_unique_blobs(self):
        with mock.patch.object(benchmark.secrets, "token_hex", return_value="a" * 64):
            report = benchmark.benchmark(samples=2, sizes=[512])
        self.assertNotIn("a" * 64, json.dumps(report))
        fresh, persistent = report["results"]
        self.assertEqual((fresh["mode"], fresh["connections"]), ("fresh", 4))
        self.assertEqual((persistent["mode"], persistent["connections"]), ("persistent", 1))
        hashes = set()
        for row in report["results"]:
            self.assertEqual(row["uploaded_bytes"], 1024)
            self.assertEqual(row["downloaded_bytes"], 1024)
            self.assertEqual(row["samples"], 2)
            self.assertEqual(len(row["raw"]), 2)
            for sample in row["raw"]:
                self.assertTrue(sample["verified"])
                self.assertGreaterEqual(sample["total_ns"], sample["put_ns"] + sample["get_ns"])
                hashes.add(sample["sha256"])
        self.assertEqual(len(hashes), 4)

    def test_corrupt_download_aborts_comparison(self):
        with mock.patch.object(benchmark.Echo, "handle", side_effect=[
            (201, {}, b"{}"), (200, {}, b"x" * 512)
        ]):
            with self.assertRaisesRegex(RuntimeError, "integrity"):
                benchmark.benchmark(1, [512])

    def test_invalid_workloads_do_not_start_server(self):
        with mock.patch.object(benchmark.transport, "serve") as serve:
            for samples, sizes in [(0, [512]), (2, []), (1, [512, 512]), (1, [2**25])]:
                with self.assertRaises(ValueError):
                    benchmark.benchmark(samples, sizes)
            serve.assert_not_called()

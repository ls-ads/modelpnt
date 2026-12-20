"""No driver, third-party libraries, provider access or inference required."""

from argparse import Namespace
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("runtime", ROOT / "tools/runtime/bootstrap.py")
runtime = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runtime)


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.work = self.base / "work"
        for name in runtime.REQUIRED:
            path = self.work / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"test")
        (self.work / runtime.CHECKS).write_bytes(
            (ROOT / "recipes/trellis2-512/trellis_pack.py").read_bytes())
        self.target = dict(platform="linux-x86_64", gpu="NVIDIA GeForce RTX 4090",
                           cc=[8, 9], driver="555.30", abi="cpython-310-x86_64-linux-gnu",
                           libc=["glibc", "2.39"], torch="2.6.0+cu124", cuda="12.4",
                           python="3.10.19", cxx11=False)
        self.fp = dict(version=1, target=self.target, pins_sha256=hashlib.sha256(b"{}").hexdigest())
        receipt = self.base / "receipt.json"
        pack = dict(smoke="passed", fingerprint=self.fp)
        receipt.write_bytes(runtime.encoded(dict(environment=dict(native_pack=pack))))
        self.manifest = self.base / "runtime.json"
        self.pin = runtime.seal(self.work, receipt, self.manifest)
        self.args = Namespace(root=self.work, manifest=self.manifest, sha256=self.pin, action="smoke")

    def events(self, code):
        capture = io.StringIO()
        with redirect_stdout(capture):
            self.assertEqual(runtime.run(self.args), code)
        return [json.loads(line) for line in capture.getvalue().splitlines()]

    def test_cpu_verifies_without_importing_torch(self):
        cmd = [sys.executable, "-I", "-B", str(SPEC.origin), "verify", "--root",
               str(self.work), "--manifest", str(self.manifest), "--sha256", self.pin]
        run = subprocess.run(cmd, capture_output=True, check=True)
        result = json.loads(run.stdout.splitlines()[-1])
        self.assertEqual(result["stage"], "verified")
        self.assertFalse(result["inference"])
        self.assertEqual(runtime.inventory(self.work), json.loads(self.manifest.read_bytes())["inventory"])

    def test_modified_manifest_rejected_before_probe(self):
        self.manifest.write_bytes(self.manifest.read_bytes() + b" ")
        with patch.object(runtime, "probe") as probe:
            self.assertEqual(self.events(1)[-1]["stage"], "manifest")
            probe.assert_not_called()

    def test_same_size_mutation_extra_and_missing_files(self):
        entry = self.work / runtime.ENTRY
        entry.write_bytes(b"evil")
        self.assertEqual(self.events(1)[-1]["stage"], "integrity")
        entry.write_bytes(b"test")
        extra = self.work / "new.py"
        extra.write_bytes(b"")
        self.assertEqual(self.events(1)[-1]["stage"], "integrity")
        extra.unlink()
        entry.unlink()
        self.assertEqual(self.events(1)[-1]["stage"], "integrity")

    def test_external_link_rejected(self):
        try:
            (self.work / "external").symlink_to(self.manifest)
        except OSError:
            self.skipTest("symlink unavailable")
        self.assertRaises(ValueError, runtime.inventory, self.work)

    def test_mismatch_prevents_smoke_and_handoff(self):
        for key, wrong in (("driver", "560.0"), ("gpu", "Other"), ("cuda", "12.5"),
                           ("abi", "cp311"), ("cc", [8, 6]), ("cxx11", True)):
            with self.subTest(key=key), patch.object(runtime, "probe") as probe:
                probe.return_value = runtime.encoded({**self.target, key: wrong})
                self.assertEqual(self.events(1)[-1]["stage"], "compatibility")
                probe.assert_called_once()

    def test_operator_failure_is_sanitized(self):
        with patch.object(runtime, "probe", side_effect=[runtime.encoded(self.target),
                                                        RuntimeError("hidden diagnostic")]):
            rows = self.events(1)
        self.assertEqual(rows[-1]["stage"], "operators")
        self.assertNotIn("hidden diagnostic", str(rows))

    def session(self):
        path = self.base / "ps-0123456789ab"
        (path / "prepare").mkdir(parents=True)
        self.args.action = "serve"
        self.args.session = path
        recipe = dict(name="trellis2-512", params=dict(background="alpha-only", session_pipeline="resident"),
                      pins={})
        job = dict(recipe=recipe, work_dir=str(self.work), resident=True, stop_at_unix=time.time()+120,
                   session_id=path.name, session_dir=str(path), output_use="owner-accepted")
        (path / "session.json").write_bytes(runtime.encoded(dict(job, ssh_files=True, slots=1)))
        location = path / "prepare/job.json"
        location.write_bytes(runtime.encoded(job))
        return location, job

    def test_handoff_uses_recipe_smoke_and_fixed_command(self):
        self.session()
        with patch.object(runtime, "probe", side_effect=[runtime.encoded(self.target), b""]) as probe, \
                patch.object(runtime.os, "chdir"), patch.object(runtime.os, "execve") as execute:
            rows = self.events(0)
        self.assertEqual(rows[-1]["smoke"], "passed")
        self.assertIn("grid_sample_3d", probe.call_args.args[1])
        execute.assert_called_once()
        binary, command, settings = execute.call_args.args
        self.assertEqual(binary, str(self.work / runtime.INTERPRETER))
        self.assertEqual(command, [binary, "-B", "-u", str(self.work / runtime.ENTRY), "--serve"])
        self.assertEqual(settings["HF_HUB_OFFLINE"], "1")

    def test_bad_deadline_wrong_recipe_and_nonresident_session_rejected(self):
        path, job = self.session()
        for changed in (dict(stop_at_unix=0), dict(resident=False), dict(bucket="unexpected"),
                        dict(recipe=dict(job["recipe"], name="other"))):
            path.write_bytes(runtime.encoded(dict(job, **changed)))
            with patch.object(runtime, "probe", side_effect=[runtime.encoded(self.target), b""]), \
                    patch.object(runtime.os, "execve") as execute:
                self.assertEqual(self.events(1)[-1]["stage"], "handoff")
                execute.assert_not_called()

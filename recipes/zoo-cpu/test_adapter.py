"""Run offline with Python unittest. Set ZOO_CHECKOUT for the real staging tests."""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import plan


class AdapterTests(unittest.TestCase):
    def test_allowlist(self):
        for bad in ("../Cargo.lock", "/Cargo.toml", "crates/.private/key.rs", "tools/other.rs",
                    "packs/private.glb", "packs/../key.jsonc", "crates/a\\b.rs", "crates/a\nb.rs",
                    "packs/zoo/audio/weapons/other.ogg", "modelpnt-build.sh", "passed.txt"):
            self.assertFalse(plan.allowed(bad, "playtest"), bad)
        for name in ("Cargo.lock", "crates/game/src/lib.rs", "crates/gfx/src/shaders/fx.wesl",
                     "packs/base/pack.jsonc", "assets/fonts/foo.ttf"):
            self.assertTrue(plan.allowed(name, "rules"))
        sound = "packs/base/audio/player/hurt_1.ogg"
        self.assertTrue(plan.allowed(sound, "playtest"))
        self.assertFalse(plan.allowed(sound, "gfx"))

    def test_reject_unapproved_code(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            (root / "tools").mkdir()
            for name in plan.PINS:
                (root / "tools" / name).write_bytes(b"unreviewed")
                with self.assertRaises(ValueError):
                    plan.approved(root, name)
            with self.assertRaises(ValueError):
                plan.recipe(root, "client")

    def test_reject_stale_digest_and_bad_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            names = ["Cargo.lock", "Cargo.toml"]
            for name in names:
                (root / name).write_bytes(b"updated")
            with patch.object(plan, "recipe", return_value=b"config"), \
                    patch.object(plan, "dry_run", return_value=("0" * 64, names)):
                with self.assertRaisesRegex(ValueError, "changed"):
                    plan.bundle(root, "rules", "demo-project", "demo-bucket")
            for invalid in ("", "-1", "1.5", "01", "18446744073709551616"):
                with self.assertRaisesRegex(ValueError, "generation"):
                    plan.prepare(root, "rules", root / "tmp", "demo-project", "demo-bucket", invalid)
            with self.assertRaisesRegex(ValueError, "outside"):
                plan.prepare(root, "rules", root / "tmp", "demo-project", "demo-bucket")

    def test_generation_binds_exact_archive(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(plan, "bundle", return_value=("b"*64, b"data")):
            root = Path(tmp) / "project"
            root.mkdir()
            path = Path(tmp) / "bundle.tar.gz"
            args = (root, "gfx", path, "demo-project", "demo-bucket")
            receipt = plan.prepare(*args)
            with self.assertRaises(FileExistsError):
                plan.prepare(*args)
            payload = plan.prepare(*args, "9007199254740993")
            self.assertEqual(payload["source_generation"], "9007199254740993")
            self.assertEqual(payload["source_sha256"], hashlib.sha256(b"data").hexdigest())
            self.assertEqual(payload["source_object"], receipt["source_object"])
            self.assertEqual(payload["name"], "mp-gfx-" + "b"*16)
            self.assertEqual(payload["entrypoint"], "bash")
            self.assertEqual(json.loads(payload["args"]), ["modelpnt-build.sh"])
            self.assertEqual(json.loads(payload["artifacts"]), ["passed.txt"])
            self.assertEqual(payload["machine"], "e2-standard-2")
            self.assertEqual(payload["timeout_s"], 1200)
            self.assertNotIn("confirm", payload)
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "no longer matches"):
                plan.prepare(*args, "42")

    @unittest.skipUnless(os.environ.get("ZOO_CHECKOUT"), "requires trusted Zoo checkout")
    def test_real_bundles(self):
        root = Path(os.environ["ZOO_CHECKOUT"]).resolve()
        for kind in plan.KINDS:
            with self.subTest(kind=kind):
                args = (root, kind, "demo-project", "demo-bucket")
                digest, data = plan.bundle(*args)
                self.assertEqual(plan.bundle(*args), (digest, data))
                with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
                    names = archive.getnames()
                    self.assertEqual(len(set(names)), len(names))
                    self.assertEqual(names[-1], plan.SCRIPT)
                    for member in archive:
                        self.assertTrue(member.isfile() and member.mtime == 0)
                    body = archive.extractfile(plan.SCRIPT).read().decode()
                    self.assertNotIn("gsutil", body)
                    self.assertNotIn("${_", body)
                    self.assertNotIn("$$", body)
                    self.assertIn(f'echo "{digest} {kind}" > passed.txt', body)
                    self.assertIn("CARGO_BUILD_JOBS=2 RUST_TEST_THREADS=2", body)
                    self.assertIn("set -o pipefail", body)
                    self.assertIn("grep -Fx", body)
                    self.assertEqual(any(p.endswith(".ogg") for p in names), kind == "playtest")
                    bash = Path("C:/Program Files/Git/bin/bash.exe") if os.name == "nt" else shutil.which("bash")
                    if bash and Path(bash).is_file():
                        subprocess.run([str(bash), "-n"], input=body.encode(), check=True)


if __name__ == "__main__":
    unittest.main()

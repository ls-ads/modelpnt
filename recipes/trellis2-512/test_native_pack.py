"""Offline native pack tests. No GPU, pip downloads or external services."""

import configparser
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock
import zipfile

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import native_recipe
import recipe_job
import run
import stages
import trellis_env
import trellis_pack as pack

TARGET = dict(platform="linux-x86_64", gpu=pack.TARGET, cc=[8, 9], driver="555.30", abi="cp310",
              libc=["glibc", "2.39"], torch="2.6.0", cuda="12.4", python="3.10.19", cxx11=False)


class TestNative(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.job = recipe_job.job(HERE)
        self.recipe = self.job["recipe"]
        self.recipe["pins"]["native_pack"] = "build"
        self.run = types.SimpleNamespace(recipe=self.recipe, out=self.root)
        self.bundle = self.root / pack.NAME
        self.calls = []
        self.probe = lambda _: json.dumps(TARGET).encode()

    def fake_call(self, command):
        self.calls.append(command)
        if "--wheel-dir" in command:
            path = Path(command[command.index("--wheel-dir") + 1])
            with zipfile.ZipFile(path / (path.name + "-1-py3-none-any.whl"), "w") as wheel:
                wheel.writestr(path.name + "/module.py", b"# fixture")

    def build(self):
        with mock.patch.object(trellis_env, "activate"):
            facts = pack.Pack(self.run, self.root).install(pack.ROLES, self.fake_call, self.probe)
        self.assertEqual(facts["sha256"], stages.sha256(self.bundle))
        self.assertEqual(sum("--wheel-dir" in cmd for cmd in self.calls), len(pack.ROLES))
        self.calls.clear()
        self.recipe["pins"]["native_pack"] = facts["sha256"]
        return pack.Pack(self.run, self.root)

    def test_build_restore(self):
        candidate = self.build()
        facts = candidate.install(pack.ROLES, self.fake_call, self.probe)
        self.assertEqual(facts["mode"], "restore")
        self.assertEqual(facts["smoke"], "passed")
        self.assertEqual(len(self.calls), 2)
        self.assertIn("--only-binary=:all:", self.calls[0])
        self.assertIn("--no-deps", self.calls[0])
        self.assertIn("--no-index", self.calls[0])
        self.assertEqual(len([word for word in self.calls[0] if word.endswith(".whl")]), len(pack.ROLES))
        self.assertEqual(self.calls[1][-1], pack.SMOKE)
        compile(pack.SMOKE, "<smoke>", "exec")
        compile(pack.PROBE, "<probe>", "exec")

    def test_incompatible_packs_never_install(self):
        candidate = self.build()
        for changes in [dict(gpu="Other"), dict(abi="cp311"), dict(driver="556.0"), dict(torch="2.7")]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                candidate.install(pack.ROLES, self.fake_call, lambda _: json.dumps({**TARGET, **changes}).encode())
        self.recipe["pins"]["cumesh"] = "0" * 40
        with self.assertRaisesRegex(ValueError, "runtime or pins"):
            candidate.install(pack.ROLES, self.fake_call, self.probe)
        self.bundle.write_bytes(b"untrusted")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            candidate.install(pack.ROLES, self.fake_call, self.probe)
        self.assertFalse(self.calls)

    def test_no_extraction_of_arbitrary_members(self):
        candidate = self.build()
        with zipfile.ZipFile(self.bundle, "a") as output:
            output.writestr("../danger", b"bad")
        candidate.pin = stages.sha256(self.bundle)
        with self.assertRaisesRegex(ValueError, "inventory"):
            candidate.install(pack.ROLES, self.fake_call, self.probe)
        self.assertFalse(self.calls)
        with zipfile.ZipFile(self.bundle, "w") as output:
            output.writestr("pkg/../../danger", b"bad")
        with self.assertRaisesRegex(ValueError, "unsafe"):
            pack.check_wheel(self.bundle)

    def test_build_session_is_install_only(self):
        self.recipe["params"]["stop_after"] = "install"
        self.job["out_name"] = "out"
        out = self.root / "out"
        out.mkdir()
        calls = []

        def child(stage):
            calls.append(stage)
            if stage == "install":
                (out / pack.NAME).write_bytes(b"pack")
            return {}

        with mock.patch("pathlib.Path.cwd", return_value=self.root):
            result = run.orchestrate(stages.Run(self.job, out), self.root, child)
        self.assertEqual(calls, ["gpu", "install"])
        self.assertEqual(result["outputs"], [pack.NAME])
        self.assertFalse(json.loads((out / "install-check.json").read_text())["model_run"])

    def test_generator(self):
        for pin in ["build", "1" * 64]:
            folder = native_recipe.generate(pin, self.root)
            cfg = configparser.ConfigParser(interpolation=None)
            cfg.read(folder / "recipe.ini")
            self.assertNotIn("runpod_image", cfg["batch"])
            self.assertEqual(cfg["pins"]["native_pack"], pin)
            self.assertEqual("fetch" in cfg, pin != "build")
            self.assertIn("trellis_pack.py", cfg["batch"]["support"])
            for script in cfg["batch"]["support"].split(", "):
                self.assertTrue((folder / script).is_file())
        with self.assertRaises(ValueError):
            native_recipe.generate("../../x", self.root)

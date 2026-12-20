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
import native_driver
import recipe_job
import run
import stages
import trellis_env
import trellis_pack as pack

TARGET = dict(platform="linux-x86_64", gpu=pack.TARGET, cc=[8, 9], driver="555.30", abi="cpython-310-x86_64-linux-gnu",
              libc=["glibc", "2.39"], torch="2.6.0+cu124", cuda="12.4", python="3.10.19", cxx11=False)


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

    def test_cuda124_driver_gate(self):
        for version in ("550.54.15", "555.30", "595.112.07"):
            self.assertTrue(native_driver.compatible(version, 12040, "8.9"))
        for version in ("550.54.14", "549.100", "550.54", "555.x", "0000.555"):
            self.assertFalse(native_driver.compatible(version, 13000, "8.9"))
        self.assertFalse(native_driver.compatible("595.112.07", 12030, "8.9"))
        self.assertFalse(native_driver.compatible("595.112.07", 13000, "9.0"))
        with mock.patch.object(native_driver.subprocess, "check_output", return_value=b"GPU, 595.112.07, 8.9"), \
                mock.patch.object(native_driver.platform, "libc_ver", return_value=("glibc", "2.39")), \
                mock.patch.object(native_driver.platform, "machine", return_value="x86_64"), \
                mock.patch.object(native_driver.ctypes, "CDLL") as library:
            library.return_value.cuInit.return_value = 1
            self.assertRaises(RuntimeError, native_driver.probe)
            library.return_value.cuInit.return_value = 0
            versions = iter((12030, 12040))

            def get_version(pointer):
                native_driver.ctypes.cast(pointer, native_driver.ctypes.POINTER(native_driver.ctypes.c_int))[0] = next(versions)
                return 0

            library.return_value.cuDriverGetVersion.side_effect = get_version
            self.assertFalse(native_driver.probe()["qualified"])
            result = native_driver.probe()
            self.assertEqual(result["driver_api"], 12040)
            self.assertTrue(result["qualified"])

    def test_qualified_host_still_checks_all_other_pins_and_runs_smoke(self):
        pin = self.build().pin
        path = native_recipe.generate(pin, self.root, pack=self.bundle, qualify_cuda124=True)
        cfg = configparser.ConfigParser(interpolation=None)
        cfg.read(path / "recipe.ini")
        self.assertIn("native_driver.py", cfg["batch"]["support"])
        self.assertTrue((path / "native_driver.py").is_file())
        exact = run.install_key(self.recipe)
        self.recipe["params"].update(cfg["params"])
        self.assertNotEqual(exact, run.install_key(self.recipe))
        candidate = pack.Pack(self.run, self.root)
        host = dict(driver="580.10", arch="x86_64", gpu=TARGET["gpu"], libc=TARGET["libc"],
                    driver_api=13000, qualified=True)
        target = dict(TARGET, driver=host["driver"])
        with mock.patch.object(native_driver, "probe", return_value=host):
            for change in ({"python": "3.10.18"}, {"torch": "2.7.0"}, {"cuda": "12.5"}, {"cc": [9, 0]},
                           {"driver": "555.30"}, {"abi": "other"}, {"cxx11": True}):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    candidate.install(pack.ROLES, self.fake_call, lambda _: json.dumps(dict(target, **change)).encode())
            self.assertFalse(self.calls)
            receipt = candidate.install(pack.ROLES, self.fake_call, lambda _: json.dumps(target).encode())
        self.assertEqual(self.calls[-1][-1], pack.SMOKE)
        self.assertEqual(receipt["fingerprint"]["target"], target)
        self.assertEqual(receipt["driver_qualification"], dict(policy="cuda124", archive_driver=TARGET["driver"],
                                                               runtime_driver="580.10", driver_api=13000))
        with self.assertRaises(ValueError):
            native_recipe.generate("build", self.root, qualify_cuda124=True)

    def test_ada_restore_needs_explicit_device_and_matching_host(self):
        pin = self.build().pin
        for gpu in native_recipe.ADA:
            with self.assertRaises(ValueError):
                native_recipe.generate(pin, self.root, pack=self.bundle, ada=gpu)
            path = native_recipe.generate(pin, self.root, pack=self.bundle, qualify_cuda124=True, ada=gpu)
            cfg = configparser.ConfigParser(interpolation=None)
            cfg.read(path / "recipe.ini")
            self.assertEqual(cfg["batch"]["runpod_gpus"], gpu)
            self.recipe["params"].update(cfg["params"])
            candidate = pack.Pack(self.run, self.root)
            host = dict(driver="580.10", arch="x86_64", gpu=gpu, libc=TARGET["libc"],
                        driver_api=13000, qualified=True)
            target = dict(TARGET, driver=host["driver"], gpu=gpu)
            with mock.patch.object(native_driver, "probe", return_value=host):
                with self.assertRaises(ValueError):
                    candidate.install(pack.ROLES, self.fake_call, lambda _: json.dumps(TARGET).encode())
                receipt = candidate.install(pack.ROLES, self.fake_call, lambda _: json.dumps(target).encode())
            self.assertEqual(receipt["archive_gpu"], TARGET["gpu"])
            self.assertEqual(receipt["fingerprint"]["target"], target)
            self.assertEqual(self.calls[-1][-1], pack.SMOKE)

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

    def test_patch_provisioning_does_not_change_the_native_fingerprint(self):
        candidate = self.build()
        self.recipe["params"]["native_python"] = TARGET["python"]
        with mock.patch.object(trellis_env, "make_venv", side_effect=RuntimeError("stop")) as make, \
                mock.patch.object(trellis_env.os, "environ", {}), self.assertRaisesRegex(RuntimeError, "stop"):
            trellis_env.install(self.recipe, pack=candidate)
        self.assertEqual(make.call_args.args[0]["pins"]["python"], TARGET["python"])
        self.assertEqual(self.recipe["pins"]["python"], "3.10")
        self.recipe["params"]["native_python"] = "3.11.0"
        with mock.patch.object(trellis_env.os, "environ", {}), self.assertRaisesRegex(ValueError, "Python patch"):
            trellis_env.install(self.recipe, pack=candidate)

    def test_restore_checks_manifest_before_creating_recipe(self):
        self.build()
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            native_recipe.generate("0"*64, self.root, pack=self.bundle)
        self.assertFalse((self.root / ("0"*64)).exists())
        with zipfile.ZipFile(self.bundle, "w") as archive:
            archive.writestr("manifest.json", b"{}")
        pin = stages.sha256(self.bundle)
        with self.assertRaisesRegex(ValueError, "manifest"):
            native_recipe.generate(pin, self.root, pack=self.bundle)
        self.assertFalse((self.root / pin).exists())

    def test_generator(self):
        candidate = self.build()
        for pin in ["build", candidate.pin]:
            folder = native_recipe.generate(pin, self.root, pack=None if pin == "build" else self.bundle)
            cfg = configparser.ConfigParser(interpolation=None)
            cfg.read(folder / "recipe.ini")
            self.assertNotIn("runpod_image", cfg["batch"])
            self.assertEqual(cfg["pins"]["native_pack"], pin)
            self.assertEqual("fetch" in cfg, pin != "build")
            if pin != "build":
                self.assertEqual(cfg["params"]["native_python"], TARGET["python"])
                self.assertEqual(cfg["params"]["native_driver"], TARGET["driver"])
                self.assertEqual(cfg["params"]["native_glibc"], TARGET["libc"][1])
            self.assertIn("trellis_pack.py", cfg["batch"]["support"])
            for script in cfg["batch"]["support"].split(", "):
                self.assertTrue((folder / script).is_file())
        with self.assertRaises(ValueError):
            native_recipe.generate("../../x", self.root)

    def test_parallel_is_restore_only_and_has_a_distinct_install_key(self):
        with self.assertRaisesRegex(ValueError, "only for restore"):
            native_recipe.generate("build", self.root, parallel=True)
        self.recipe["params"]["native_install"] = "parallel"
        with self.assertRaisesRegex(ValueError, "requires a native restore"):
            pack.Pack(self.run, self.root)
        del self.recipe["params"]["native_install"]
        candidate = self.build()
        self.recipe["params"]["native_install"] = "parallel"
        folder = native_recipe.generate(candidate.pin, self.root, parallel=True, pack=self.bundle)
        cfg = configparser.ConfigParser(interpolation=None)
        cfg.read(folder / "recipe.ini")
        self.assertEqual(cfg["params"]["native_install"], "parallel")
        self.assertTrue(pack.Pack(self.run, self.root).parallel)
        key = run.install_key(self.recipe)
        del self.recipe["params"]["native_install"]
        self.assertNotEqual(key, run.install_key(self.recipe))
        self.assertFalse(pack.Pack(self.run, self.root).parallel)

    def test_parallel_overlaps_transfers_but_serializes_installs(self):
        import hashlib
        import threading
        barrier = threading.Barrier(3, timeout=5)
        self.recipe["pins"]["flash_attn_wheel_sha256"] = hashlib.sha256(b"wheel").hexdigest()

        def fetch(url, path):
            barrier.wait()
            path.write_bytes(b"wheel")

        def call(cmd):
            if cmd[0] == "git":
                if "fetch" in cmd:
                    self.assertEqual(cmd[-1], self.recipe["pins"]["code"])
                    barrier.wait()
                return
            if "--index-url" in cmd:
                barrier.wait()
            self.calls.append(cmd)

        with mock.patch.object(Path, "cwd", return_value=self.root):
            phases = []
            facts = pack.parallel_dependencies(self.recipe, "uv", "code", ["pillow"], call, fetch, phases.append)
        self.assertEqual(phases, ["torch", "packages", "flash"])
        torch, deps, flash = self.calls
        self.assertEqual(torch[-2:], ["torch==2.6.0+cu124", "torchvision==0.21.0+cu124"])
        self.assertIn(self.recipe["pins"]["torch_index"], torch)
        for cmd in (torch, deps):
            self.assertIn("--only-binary=:all:", cmd)
            self.assertIn("--constraints", cmd)
            self.assertIn("--no-python-downloads", cmd)
        self.assertNotIn("--index-url", deps)
        self.assertEqual(deps[-1], "pillow")
        self.assertIn("--no-index", flash)
        self.assertIn("--no-deps", flash)
        self.assertTrue(facts["flash_attn_wheel_sha256_pinned"])
        self.assertEqual(set(facts["parallel_restore"]), {"torch_s", "packages_s", "checkout_s",
                         "flash_download_s", "flash_install_s", "wall_s"})

    def test_parallel_rejects_corrupt_flash_without_pip_fallback(self):
        with mock.patch.object(Path, "cwd", return_value=self.root), self.assertRaisesRegex(ValueError, "SHA-256"):
            pack.parallel_dependencies(self.recipe, "uv", "code", ["pillow"], self.fake_call,
                                       lambda url, path: path.write_bytes(b"wrong"), lambda stage: None)
        self.assertFalse(any("-m" in cmd for cmd in self.calls))
        self.assertFalse(list((self.root / "wheels").iterdir()))

    def test_binary_installer_with_real_uv_and_local_wheel(self):
        import shutil
        import subprocess
        import venv
        uv = shutil.which("uv")
        if not uv:
            self.skipTest("uv not installed")
        venv.EnvBuilder(with_pip=False).create(self.root / "sandbox")
        python = self.root / "sandbox" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        wheel = self.root / "fixture-1.0+cu124-py3-none-any.whl"
        info = "fixture-1.0+cu124.dist-info/"
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr("fixture.py", "VALUE = 42")
            archive.writestr(info+"METADATA", "Metadata-Version: 2.1\nName: fixture\nVersion: 1.0+cu124\n")
            archive.writestr(info+"WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
            archive.writestr(info+"RECORD", "".join(name+",,\n" for name in archive.namelist()+[info+"RECORD"]))
        constraints = self.root / "constraints.txt"
        constraints.write_text("fixture==1.0\n")

        def offline(cmd):
            subprocess.run([cmd[0], "--offline", "--no-cache", *cmd[1:], "--no-index", "--find-links",
                            str(self.root)], check=True, capture_output=True, timeout=20)

        pack.binary_install(uv, python, constraints, ["fixture==1.0+cu124"], offline)
        subprocess.run([str(python), "-I", "-B", "-c", "import fixture; assert fixture.VALUE == 42"],
                       check=True, capture_output=True, timeout=10)
        constraints.write_text("fixture==2.0\n")
        with self.assertRaises(subprocess.CalledProcessError):
            pack.binary_install(uv, python, constraints, ["fixture==1.0+cu124"], offline)

"""python -B -m unittest discover -s recipes/headless-app"""
import io
import json
import os
from pathlib import Path
import socket
import stat
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import recipe_job  # noqa: E402
import run as recipe_run  # noqa: E402
import stages  # noqa: E402

BEVY_LOG = (
    "\x1b[32m INFO\x1b[0m bevy_render::renderer: AdapterInfo { name: \"NVIDIA GeForce RTX 3070\", vendor: 4318, "
    "device: 9348, device_type: DiscreteGpu, driver: \"NVIDIA\", driver_info: \"550.54\", backend: Vulkan }\n"
    "frame times (high 1280x720, 1800 frames): mean 4.00 ms, median 3.9, p95 5.1, p99 6.0, worst 9.0\n"
)
SETTINGS = {"command": ["./my-game", "--frames", "60"], "timeout_s": 600, "collect": ["shots/*.png"]}


def archive(path, files, extra=None):
    """A tar.gz of name -> bytes, executable when the name has no dot."""
    with tarfile.open(path, "w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), 0o755 if "." not in name else 0o644
            tar.addfile(info, io.BytesIO(data))
        if extra:
            tar.addfile(extra)


class FakeProcess:
    """A program that prints the given lines and ends with `code`."""

    def __init__(self, lines, code=0):
        self.stdout = io.BytesIO("".join(lines).encode())
        self.code, self.pid = code, 4242

    def wait(self, timeout=None):
        return self.code


class HeadlessAppTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.job = recipe_job.job(HERE)
        self.recipe = self.job["recipe"]
        self.inputs = self.root / "inputs"
        self.inputs.mkdir()
        self.out = self.root / "out"
        self.out.mkdir()
        self.work = self.root / "work"
        self.work.mkdir()
        done = mock.patch.object(recipe_run, "GRAPHICS_DONE", self.root / "graphics-done")
        done.start()
        self.addCleanup(done.stop)
        for name, value in (("EGL_ICD", self.root / "icd.d" / "nvidia_egl_icd.json"),
                            ("EGL_VENDOR", self.root / "egl_vendor.d" / "10_nvidia.json"),
                            ("NEW_LOADER", self.root / "loader")):
            patch = mock.patch.object(recipe_run, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        # No test reaches Ubuntu's archive.
        loader = mock.patch.object(recipe_run, "newer_loader", return_value=(None, {"error": "stand-in"}))
        loader.start()
        self.addCleanup(loader.stop)
        # A test that forgets its stand-in fails here, not on the network.
        for target, name in ((socket, "socket"), (socket, "create_connection"), (subprocess, "Popen"),
                             (subprocess, "run")):
            patch = mock.patch.object(target, name, side_effect=AssertionError("network or process"))
            patch.start()
            self.addCleanup(patch.stop)

    def run_dir(self):
        return stages.Run(self.job, self.out, machine=lambda: "this machine", work=self.work)

    def stage_inputs(self, settings=SETTINGS, files=None):
        archive(self.inputs / "app.tar.gz", files or {"my-game": b"\x7fELF", "packs/base/a.json": b"{}"})
        (self.inputs / "run.json").write_text(json.dumps(settings))

    def test_the_recipe_runs_no_model_and_restricts_nothing(self):
        recipe = self.recipe
        self.assertEqual((recipe["checkpoint"], recipe["revision"]), ("none", "none"))
        self.assertEqual((recipe["licence"], recipe["output_use"], recipe["restriction"]), ("MIT", "releasable", ""))
        self.assertEqual(recipe["produces"], "playtest")
        self.assertEqual(recipe["inputs"], ["app.tar.gz", "run.json"])
        self.assertEqual(recipe["gated"], [])
        self.assertIn("report.json", recipe["outputs"])
        self.assertIn("result.json", recipe["outputs"])
        # The program is the caller's: nothing claims it pinned or timed.
        self.assertEqual(recipe["unverified"], ["code", "runtime"])

    def test_run_json_is_checked_before_anything_runs(self):
        path = self.root / "run.json"
        for bad in ({}, {"command": "./game", "timeout_s": 60}, {"command": [], "timeout_s": 60},
                    {"command": ["./game"], "timeout_s": 5}, {"command": ["./game"], "timeout_s": True},
                    {"command": ["./game"], "timeout_s": 60, "collect": ["../secret"]},
                    {"command": ["./game"], "timeout_s": 60, "collect": ["/etc/passwd"]},
                    {"command": ["./game"], "timeout_s": 60, "env": {"MODELPNT_JOB": "x"}},
                    {"command": ["./game"], "timeout_s": 60, "shell": True}):
            path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError, msg=bad):
                recipe_run.read_settings(path)
        path.write_text(json.dumps(dict(SETTINGS, env={"RUST_LOG": "info"})))
        self.assertEqual(recipe_run.read_settings(path)["env"], {"RUST_LOG": "info"})

    def test_the_app_unpacks_executable_and_nothing_leaves_its_folder(self):
        good = self.root / "good.tar.gz"
        archive(good, {"my-game": b"\x7fELF", "packs/base/a.json": b"{}"})
        self.assertEqual(recipe_run.unpack(good, self.root / "app"), 2)
        if os.name == "posix":
            self.assertTrue((self.root / "app" / "my-game").stat().st_mode & stat.S_IXUSR)
        for name, extra in (("escape", None), ("link", "link")):
            bad = self.root / f"{name}.tar.gz"
            if extra:
                link = tarfile.TarInfo("packs/link")
                link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"
                archive(bad, {"my-game": b"x"}, extra=link)
            else:
                archive(bad, {"../outside": b"x"})
            with self.assertRaises(ValueError):
                recipe_run.unpack(bad, self.root / "app")
        self.assertFalse((self.root / "outside").exists())

    def fake_system(self, summary, calls):
        def run(command, **_options):
            calls.append(command[:2])
            text = summary.pop(0) if command[0] == "vulkaninfo" else ""
            return subprocess.CompletedProcess(command, 0, stdout=text)
        return run

    def test_graphics_writes_the_missing_nvidia_manifest_when_the_driver_is_there(self):
        icd, libs = self.root / "icd.d", self.root / "lib"
        libs.mkdir()
        (libs / "libGLX_nvidia.so.0").write_bytes(b"")
        calls = []
        run = self.fake_system(["deviceName = NVIDIA GeForce RTX 3070\n"], calls)
        facts = recipe_run.stage_graphics(self.run_dir(), run=run, icd_folders=(str(icd),), lib_folders=(str(libs),))
        manifest = json.loads((icd / "nvidia_icd.json").read_text())
        self.assertEqual(manifest["ICD"]["library_path"], "libGLX_nvidia.so.0")
        self.assertTrue(facts["nvidia_listed"])
        self.assertIsNone(facts["fallback"])
        self.assertIn(["apt-get", "install"], calls)
        self.assertNotIn("mesa-vulkan-drivers", json.dumps(calls))
        self.assertEqual(json.loads((self.out / "graphics.json").read_text()), facts)

    def test_without_the_nvidia_driver_software_vulkan_is_installed_and_said(self):
        calls = []
        run = self.fake_system(["deviceName = llvmpipe (LLVM 17.0.6, 256 bits)\n"] * 2, calls)
        empty = self.root / "none"
        facts = recipe_run.stage_graphics(self.run_dir(), run=run, icd_folders=(str(empty / "icd"),),
                                          lib_folders=(str(empty),))
        self.assertFalse(facts["nvidia_listed"])
        self.assertEqual(facts["fallback"]["vulkan"], "lavapipe")
        self.assertIn("no NVIDIA graphics libraries", facts["fallback"]["why"])
        self.assertNotIn("icd_written", facts)
        self.assertIn("after installing Mesa", (self.out / "vulkaninfo.txt").read_text())

    def test_when_the_driver_is_there_but_vulkan_fails_the_gap_is_recorded(self):
        libs = self.root / "lib"
        libs.mkdir()
        for name in ("libGLX_nvidia.so.0", "libnvidia-glcore.so.595.99", "libnvidia-tls.so.595.99"):
            (libs / name).write_bytes(b"")
        calls = []

        def run(command, **options):
            calls.append((command[0], (options.get("env") or {}).get("VK_LOADER_DEBUG")))
            if command[0] == "ldd":
                return subprocess.CompletedProcess(command, 0, stdout="\tlibnvidia-gpucomp.so.595.99 => not found\n")
            text = "deviceName = llvmpipe (LLVM 20.1.2, 256 bits)\n" if command[0] == "vulkaninfo" else ""
            return subprocess.CompletedProcess(command, 0, stdout=text)

        facts = recipe_run.stage_graphics(self.run_dir(), run=run, icd_folders=(str(self.root / "icd"),),
                                          lib_folders=(str(libs),))
        diagnosis = facts["diagnosis"]
        self.assertIn("libnvidia-glcore.so.595.99", diagnosis["driver_libs"])
        self.assertIn("libnvidia-gpucomp.so", diagnosis["companions_missing"])
        self.assertNotIn("libnvidia-tls.so", diagnosis["companions_missing"])
        self.assertEqual(diagnosis["unresolved"], ["libnvidia-gpucomp.so.595.99 => not found"])
        self.assertIn(("vulkaninfo", "error,warn,driver"), calls)

    def test_the_egl_manifest_reaches_the_card_and_the_program_gets_its_environment(self):
        libs = self.root / "lib"
        libs.mkdir()
        for name in ("libGLX_nvidia.so.0", "libEGL_nvidia.so.0", "libnvidia-glcore.so.595"):
            (libs / name).write_bytes(b"")
        calls = []

        def run(command, **options):
            env = options.get("env") or {}
            calls.append(command[:2])
            if command[0] == "vulkaninfo" and env.get("VK_DRIVER_FILES"):
                return subprocess.CompletedProcess(command, 0, stdout="deviceName = NVIDIA GeForce RTX 3070\n")
            if command[0] == "vulkaninfo":
                return subprocess.CompletedProcess(command, 1, stdout=(
                    "ERROR: loader_scanned_icd_add: Could not get 'vkCreateInstance' via "
                    "'vk_icdGetInstanceProcAddr' for ICD libGLX_nvidia.so.0\n"))
            return subprocess.CompletedProcess(command, 0, stdout="")

        facts = recipe_run.stage_graphics(self.run_dir(), run=run, icd_folders=(str(self.root / "icd"),),
                                          lib_folders=(str(libs),))
        self.assertEqual(facts["repaired_by"], "egl-icd")
        self.assertTrue(facts["nvidia_listed"])
        self.assertIsNone(facts["fallback"])
        self.assertIn("vk_icdGetInstanceProcAddr", facts["attempts"][0]["loader_errors"][0])
        manifest = json.loads(recipe_run.EGL_ICD.read_text())
        self.assertEqual(manifest["ICD"]["library_path"], "libEGL_nvidia.so.0")
        self.assertTrue(recipe_run.EGL_VENDOR.is_file())
        self.assertEqual(facts["vulkan_env"]["VK_DRIVER_FILES"], str(recipe_run.EGL_ICD))
        self.assertNotIn("mesa-vulkan-drivers", json.dumps(calls))
        recipe_run.newer_loader.assert_not_called()
        # The program is started with that environment, the caller's own on top.
        self.stage_inputs(dict(SETTINGS, env={"RUST_LOG": "warn"}))
        started = []

        def start(command, **options):
            started.append(options["env"])
            return FakeProcess([BEVY_LOG])

        with mock.patch.object(sys, "stdout", io.StringIO()):
            recipe_run.stage_run(self.run_dir(), self.inputs, self.pinned_job(), sample=lambda: None, start=start)
        self.assertEqual(started[0]["VK_DRIVER_FILES"], str(recipe_run.EGL_ICD))
        self.assertEqual(started[0]["RUST_LOG"], "warn")

    def test_the_newest_loader_package_is_picked_from_the_pool_page(self):
        page = ('<a href="libvulkan1_1.3.275.0-1build1_amd64.deb">x</a>'
                '<a href="libvulkan1_1.4.321.0-1_amd64.deb">x</a><a href="libvulkan1_1.4.321.0-1_arm64.deb">x</a>'
                '<a href="libvulkan-dev_1.4.321.0-1_amd64.deb">x</a>')
        self.assertEqual(recipe_run.newest_loader_deb(page), "libvulkan1_1.4.321.0-1_amd64.deb")
        self.assertIsNone(recipe_run.newest_loader_deb("nothing"))

    def test_the_log_says_which_adapter_drew_and_how_fast(self):
        found = recipe_run.read_log(BEVY_LOG)
        self.assertEqual(found["adapter"]["name"], "NVIDIA GeForce RTX 3070")
        self.assertEqual((found["adapter"]["backend"], found["adapter"]["software"]), ("Vulkan", False))
        self.assertEqual((found["frames"], found["mean_frame_ms"], found["fps"]), (1800, 4.0, 250.0))
        software = BEVY_LOG.replace("NVIDIA GeForce RTX 3070", "llvmpipe (LLVM 17.0.6, 256 bits)")
        self.assertTrue(recipe_run.read_log(software.replace("DiscreteGpu", "Cpu"))["adapter"]["software"])
        self.assertEqual(recipe_run.read_log("ran at 59.9 fps\n")["fps"], 59.9)
        self.assertIsNone(recipe_run.read_log("nothing here\n")["adapter"])

    def test_a_run_plays_the_program_samples_the_card_and_reports(self):
        self.stage_inputs()
        started = []

        def start(command, **options):
            started.append((command, options))
            (Path(options["cwd"]) / "shots").mkdir(exist_ok=True)
            (Path(options["cwd"]) / "shots" / "end.png").write_bytes(b"png")
            return FakeProcess([BEVY_LOG])

        samples = iter([(10, 500), (97, 1800), (60, 1700)])
        job = self.pinned_job()
        run_dir = self.run_dir()
        with mock.patch.dict(os.environ, {"MODELPNT_JOB": "secret-path", "PATH": "/usr/bin"}), \
                mock.patch.object(sys, "stdout", io.StringIO()):
            played = recipe_run.stage_run(run_dir, self.inputs, job, sample=lambda: next(samples, None), start=start)
        command, options = started[0]
        self.assertEqual(command, SETTINGS["command"])
        self.assertEqual(Path(options["cwd"]), self.work / "app")
        self.assertNotIn("MODELPNT_JOB", options["env"])
        self.assertEqual((played["exit_code"], played["timed_out"]), (0, False))
        self.assertEqual(played["files_unpacked"], 2)
        self.assertIn("AdapterInfo", (self.out / "app.log").read_text())
        rows = (self.out / "gpu-samples.csv").read_text().splitlines()
        self.assertEqual(rows[0], "t_s,gpu_util_pct,gpu_memory_mib")
        report = recipe_run.stage_collect(run_dir, self.inputs, played)
        self.assertEqual(report["collected"], {"shots/end.png": 3})
        self.assertTrue((self.out / "files" / "shots" / "end.png").is_file())
        self.assertTrue(report["on_nvidia_gpu"])
        self.assertEqual(report["fps"], 250.0)

    def pinned_job(self):
        return dict(self.job, stop_at_unix=10**12)

    def test_the_timeout_leaves_time_to_upload(self):
        settings = dict(SETTINGS, timeout_s=1800)
        self.assertEqual(recipe_run.allowed_s(settings, {"stop_at_unix": 1000 + 600}, clock=lambda: 1000), 480)
        self.assertEqual(recipe_run.allowed_s(settings, {}, clock=lambda: 1000), 1800)

    def test_the_stages_run_in_order_and_a_rerun_skips_what_is_proven(self):
        self.stage_inputs()
        calls = []

        def body(name, writes=()):
            def work(*_):
                calls.append(name)
                for file in writes:
                    (self.out / file).write_text(name)
                if name == "run":
                    (self.work / "app").mkdir(exist_ok=True)
                if name == "graphics":
                    recipe_run.GRAPHICS_DONE.write_text("{}")
                return {"exit_code": 0, "timed_out": False, "adapter": None} if name in ("run", "collect") else {}
            return work

        steps = {"gpu": body("gpu"), "graphics": body("graphics"), "run": body("run", ("app.log", "gpu-samples.csv")),
                 "collect": body("collect", ("report.json",))}
        result = recipe_run.orchestrate(self.run_dir(), self.inputs, self.job, steps=steps)
        self.assertEqual(calls, ["gpu", "graphics", "run", "collect"])
        self.assertEqual(result["revisions"]["app.tar.gz"], stages.sha256(self.inputs / "app.tar.gz"))
        self.assertEqual((result["licence"], result["produces"]), ("MIT", "playtest"))
        saved = json.loads((self.out / "result.json").read_text())
        self.assertEqual(saved, result)
        calls.clear()
        recipe_run.orchestrate(self.run_dir(), self.inputs, self.job, steps=steps)
        # Only the card is asked again; the rest is proven on this machine.
        self.assertEqual(calls, ["gpu"])
        # A bad run.json stops it before any stage.
        (self.inputs / "run.json").write_text("{}")
        calls.clear()
        with self.assertRaises(ValueError):
            recipe_run.orchestrate(self.run_dir(), self.inputs, self.job, steps=steps)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()

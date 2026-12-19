"""python -B -m unittest discover -s recipes/headless-app"""
import gzip
import io
import json
import os
from pathlib import Path
import shutil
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
MATRIX = {"runs": [
    {"name": "low", "command": ["./my-game", "--quality", "low"], "timeout_s": 300, "collect": ["shots/low-*.png"],
     "env": {"QUALITY": "low"}},
    {"name": "crash", "command": ["./my-game", "--crash"], "timeout_s": 300, "collect": ["shots/crash-*.png"]},
    {"name": "absent", "command": ["bin/not-there"], "timeout_s": 300},
    {"name": "high", "command": ["./my-game", "--quality", "high"], "timeout_s": 300, "collect": ["shots/high-*.png"]},
]}
REPAIRED = {
    "nvidia_listed": True, "repaired_by": "egl-icd", "devices": ["NVIDIA RTX 2000 Ada Generation"], "fallback": None,
    "vulkan_env": {"VK_DRIVER_FILES": "/icd/nvidia_egl_icd.json"},
    "attempts": [{"name": "as the image is", "devices": [], "loader_errors": ["ERROR: Found no drivers!"]},
                 {"name": "egl-icd", "devices": ["NVIDIA RTX 2000 Ada Generation"], "loader_errors": []}],
}


def archive(path, files, extra=None):
    """A tar.gz of name -> bytes, executable when the name has no dot.
    The same files give the same bytes whenever it is written: gzip would
    otherwise stamp the second into its header, and a run's key is the
    SHA-256 of its inputs, so staging the same app twice would look like
    a new build whenever the clock ticked in between."""
    with gzip.GzipFile(path, "wb", mtime=0) as packed, tarfile.open(fileobj=packed, mode="w") as tar:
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

    machine = "this machine"

    def run_dir(self):
        return stages.Run(self.job, self.out, machine=lambda: self.machine, work=self.work)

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
        # run.json is the one input that may name a shared data archive.
        self.assertEqual(recipe["shared_from"], "run.json")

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

    def test_runs_are_checked_like_a_single_command_and_named_once(self):
        path = self.root / "run.json"
        one = {"name": "a", "command": ["./game"], "timeout_s": 60}
        for bad in ({"runs": []}, {"runs": "a"}, {"runs": [["./game"]]},
                    {"runs": [dict(one, name="")]}, {"runs": [dict(one, name="../a")]},
                    {"runs": [dict(one, name="a/b")]}, {"runs": [dict(one, name=".a")]},
                    {"runs": [one, dict(one)]}, {"runs": [one, dict(one, name="A")]},
                    {"runs": [dict(one, command="./game")]}, {"runs": [dict(one, timeout_s=5)]},
                    {"runs": [dict(one, collect=["../x"])]}, {"runs": [dict(one, env={"MODELPNT_JOB": "x"})]},
                    {"runs": [dict(one, shell=True)]},
                    # The two forms are not mixed: what would the top-level command be?
                    {"runs": [one], "command": ["./game"], "timeout_s": 60}, {"runs": [one], "env": {}},
                    {"runs": [dict(one, name=f"r{n}") for n in range(recipe_run.MAX_RUNS + 1)]}):
            path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError, msg=bad):
                recipe_run.read_settings(path)
        path.write_text(json.dumps(MATRIX))
        settings = recipe_run.read_settings(path)
        self.assertTrue(settings["matrix"])
        self.assertEqual([r["name"] for r in settings["runs"]], ["low", "crash", "absent", "high"])
        self.assertEqual((settings["runs"][0]["env"], settings["runs"][2]["collect"]), ({"QUALITY": "low"}, []))
        # The single form reads as before, and as one unnamed run.
        path.write_text(json.dumps(SETTINGS))
        single = recipe_run.read_settings(path)
        self.assertEqual((single["matrix"], single["command"], len(single["runs"]), single["data"]),
                         (False, SETTINGS["command"], 1, None))

    def test_the_shared_data_archive_is_named_by_prefix_and_sha256_and_nothing_else(self):
        path = self.root / "run.json"
        good = {"prefix": "playtest/data-3f2a", "sha256": "a" * 64}
        for bad in ({"data.tar.gz": dict(good, prefix="../x")}, {"data.tar.gz": dict(good, prefix="/x")},
                    {"data.tar.gz": dict(good, prefix="a//b")}, {"data.tar.gz": dict(good, prefix=".x")},
                    {"data.tar.gz": dict(good, prefix="gs://bucket/x")}, {"data.tar.gz": dict(good, sha256="abc")},
                    {"data.tar.gz": dict(good, sha256="A" * 64)}, {"data.tar.gz": {"prefix": "x"}},
                    {"data.tar.gz": dict(good, bucket="other")}, {"other.tar.gz": good},
                    {"data.tar.gz": good, "more.tar.gz": good}, {}, "playtest/data", [good]):
            for form in (SETTINGS, MATRIX):
                path.write_text(json.dumps(dict(form, shared=bad)))
                with self.assertRaises(ValueError, msg=bad):
                    recipe_run.read_settings(path)
        for form in (SETTINGS, MATRIX):
            path.write_text(json.dumps(dict(form, shared={"data.tar.gz": good})))
            self.assertEqual(recipe_run.read_settings(path)["data"], good)

    def stage_data(self, settings=SETTINGS, digest=None):
        """A data archive as the launcher leaves it, and a run.json naming it."""
        archive(self.inputs / "data.tar.gz", {"packs/base/a.json": b"{\"from\": \"data\"}", "packs/big.bin": b"0" * 64,
                                              "notes.txt": b"data's"})
        digest = digest or stages.sha256(self.inputs / "data.tar.gz")
        shared = {"data.tar.gz": {"prefix": "playtest/data-1", "sha256": digest}}
        self.stage_inputs(dict(settings, shared=shared), files={"my-game": b"\x7fELF", "notes.txt": b"app's"})
        return digest

    def test_the_data_archive_is_unpacked_first_and_the_app_over_it(self):
        digest = self.stage_data()
        started = []

        def start(command, **options):
            started.append(Path(options["cwd"]))
            return FakeProcess(["ok\n"])

        with mock.patch.object(sys, "stdout", io.StringIO()):
            played = recipe_run.stage_run(self.run_dir(), self.inputs, self.pinned_job(), sample=lambda: None,
                                          start=start)
        app = self.work / "app"
        self.assertEqual(started, [app])
        self.assertEqual((played["data_files_unpacked"], played["files_unpacked"]), (3, 2))
        self.assertEqual((app / "packs" / "big.bin").read_bytes(), b"0" * 64)
        # Where both hold a file, the app's own wins.
        self.assertEqual((app / "notes.txt").read_bytes(), b"app's")
        self.assertTrue((app / "my-game").is_file())
        # result.json says which data the run had.
        steps = {"gpu": lambda: {}, "graphics": lambda: recipe_run.GRAPHICS_DONE.write_text("{}") and {},
                 "run": lambda: played,
                 "collect": lambda _played: (self.out / "report.json").write_text("{}") and {"result": "passed"}}
        for name in ("app.log", "gpu-samples.csv"):
            (self.out / name).write_text("")
        result = recipe_run.orchestrate(self.run_dir(), self.inputs, self.job, steps=steps)
        self.assertEqual(result["revisions"]["data.tar.gz"], digest)

    def test_a_data_archive_that_is_missing_wrong_or_unsafe_stops_the_run(self):
        self.stage_data(digest="0" * 64)
        with self.assertRaisesRegex(ValueError, "wrong SHA-256 for data.tar.gz"):
            recipe_run.stage_run(self.run_dir(), self.inputs, self.pinned_job(), sample=lambda: None, start=None)
        self.assertFalse((self.work / "app").exists())
        self.stage_data()
        (self.inputs / "data.tar.gz").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "none was fetched"):
            recipe_run.stage_run(self.run_dir(), self.inputs, self.pinned_job(), sample=lambda: None, start=None)
        # The data archive is held to the same rules as the app.
        archive(self.inputs / "data.tar.gz", {"../outside": b"x"})
        digest = stages.sha256(self.inputs / "data.tar.gz")
        self.stage_inputs(dict(SETTINGS, shared={"data.tar.gz": {"prefix": "p", "sha256": digest}}))
        with self.assertRaisesRegex(ValueError, "data.tar.gz holds something other"):
            recipe_run.stage_run(self.run_dir(), self.inputs, self.pinned_job(), sample=lambda: None, start=None)
        self.assertFalse((self.root / "outside").exists())

    def matrix_start(self, started):
        """A game that writes a shot named for its quality, or crashes."""
        def start(command, **options):
            started.append((command, options))
            if "--crash" in command:
                return FakeProcess(["panicked at src/main.rs\n"], code=101)
            if command[0] != "./my-game":
                raise FileNotFoundError(command[0])
            shots = Path(options["cwd"]) / "shots"
            shots.mkdir(exist_ok=True)
            (shots / f"{command[-1]}-end.png").write_bytes(command[-1].encode())
            return FakeProcess([BEVY_LOG, f"quality {command[-1]}\n"])
        return start

    def run_matrix(self, settings=MATRIX, job=None, samples=None, started=None, graphics=REPAIRED, files=None):
        self.stage_inputs(settings, files)
        if graphics is not None:
            stages.write_json(self.out / "graphics.json", graphics)
        run_dir = self.run_dir()
        started = [] if started is None else started
        feed = iter(samples or [])
        steps = {"gpu": lambda: {"cards": ["card"]},
                 "graphics": lambda: recipe_run.GRAPHICS_DONE.write_text("{}") and {},
                 "one": lambda spec: recipe_run.stage_one(run_dir, spec, job or self.pinned_job(),
                                                          sample=lambda: next(feed, None),
                                                          start=self.matrix_start(started))}
        with mock.patch.object(sys, "stdout", io.StringIO()) as said:
            result = recipe_run.orchestrate(run_dir, self.inputs, job or self.pinned_job(), steps=steps)
        return result, started, said.getvalue()

    def test_a_matrix_runs_every_command_in_one_folder_and_one_failure_stops_nothing(self):
        result, started, said = self.run_matrix()
        # One unpack, then the four in order, all in the same folder.
        self.assertEqual([c for c, _ in started], [r["command"] for r in MATRIX["runs"] if r["name"] != "absent"])
        self.assertEqual({Path(o["cwd"]) for _, o in started}, {self.work / "app"})
        self.assertEqual(list(result["stages"]), ["gpu", "graphics", "unpack", "run-low", "run-crash", "run-absent",
                                                  "run-high", "collect"])
        # Each run gets the caller's variables and what the graphics stage found.
        self.assertEqual(started[0][1]["env"]["QUALITY"], "low")
        self.assertNotIn("QUALITY", started[1][1]["env"])
        self.assertEqual(started[2][1]["env"]["VK_DRIVER_FILES"], "/icd/nvidia_egl_icd.json")
        report = json.loads((self.out / "report.json").read_text())
        self.assertEqual(report, result["report"])
        self.assertEqual((report["result"], report["passed"], report["failed"], report["not_started"]),
                         ("failed", 2, 2, 0))
        low, crash, absent, high = report["runs"]
        self.assertEqual([r["name"] for r in report["runs"]], ["low", "crash", "absent", "high"])
        self.assertEqual((low["exit_code"], low["result"], low["on_nvidia_gpu"], low["fps"]), (0, "passed", True, 250.0))
        self.assertIn("peak_gpu_util_pct", low)
        self.assertEqual((crash["exit_code"], crash["result"], crash["collected"]), (101, "failed", {}))
        # A run that could not start is a failed entry with its reason.
        self.assertEqual((absent["exit_code"], absent["result"]), (None, "failed"))
        self.assertIn("bin/not-there is not in app.tar.gz", absent["error"])
        self.assertEqual((high["exit_code"], high["result"]), (0, "passed"))
        # Its own log, samples, report and files, each under the run's name.
        self.assertIn("quality low", (self.out / "runs" / "low" / "app.log").read_text())
        self.assertNotIn("quality low", (self.out / "runs" / "high" / "app.log").read_text())
        self.assertIn("panicked", (self.out / "runs" / "crash" / "app.log").read_text())
        self.assertEqual((self.out / "runs" / "low" / "gpu-samples.csv").read_text().splitlines()[0],
                         "t_s,gpu_util_pct,gpu_memory_mib")
        self.assertEqual((self.out / "runs" / "absent" / "app.log").read_text(), "")
        self.assertEqual(json.loads((self.out / "runs" / "high" / "report.json").read_text()), high)
        self.assertEqual((low["collected"], high["collected"]), ({"shots/low-end.png": 3}, {"shots/high-end.png": 4}))
        self.assertEqual((self.out / "files" / "low" / "shots" / "low-end.png").read_bytes(), b"low")
        self.assertEqual((self.out / "files" / "high" / "shots" / "high-end.png").read_bytes(), b"high")
        self.assertFalse((self.out / "files" / "crash").exists())
        self.assertEqual((low["log"], low["samples"], low["files"]),
                         ("runs/low/app.log", "runs/low/gpu-samples.csv", "files/low/"))
        # The single form's files are not written.
        self.assertFalse((self.out / "app.log").exists())
        self.assertIn("== run crash: failed, exit code 101", said)
        self.assertEqual(report["vulkan"]["repaired_by"], "egl-icd")
        # Every run's files are among result.json's outputs' stage markers.
        marker = json.loads((self.out / "stages" / "run-low.json").read_text())
        self.assertEqual(sorted(marker["files"]), ["runs/low/app.log", "runs/low/gpu-samples.csv",
                                                   "runs/low/report.json"])

    def test_a_matrix_where_every_run_passes_passes_and_a_rerun_here_skips_them(self):
        both = {"runs": [MATRIX["runs"][0], MATRIX["runs"][3]]}
        result, started, _ = self.run_matrix(both)
        self.assertEqual((result["report"]["result"], result["report"]["failed"], len(started)), ("passed", 0, 2))
        self.assertTrue(result["report"]["on_nvidia_gpu"])
        # The same inputs staged again later are the same inputs, whatever
        # the clock says: the rerun is recognised by their bytes.
        digest = stages.sha256(self.inputs / "app.tar.gz")
        with mock.patch("time.time", return_value=4_000_000_000.0):
            self.stage_inputs(both)
        self.assertEqual(stages.sha256(self.inputs / "app.tar.gz"), digest)
        again, started, _ = self.run_matrix(both)
        # Commands only: what a run was started with holds the environment.
        self.assertEqual([command for command, _ in started], [])
        self.assertEqual(again["report"], result["report"])
        self.assertTrue(all(again["stages"][name]["skipped"] for name in ("unpack", "run-low", "run-high", "collect")))
        # A different app under the same names is a new build, and runs.
        _, started, _ = self.run_matrix(both, files={"my-game": b"\x7fELF2"})
        self.assertEqual(len(started), 2)

    def new_pod(self):
        """Another machine, with nothing of the last one's disk."""
        self.machine += "+1"
        shutil.rmtree(self.work)
        self.work.mkdir()
        recipe_run.GRAPHICS_DONE.unlink(missing_ok=True)

    def test_a_rerun_on_another_machine_reports_its_own_runs_not_the_earlier_ones(self):
        # A rerun under the same prefix finds the earlier report in its
        # output folder, restored from the bucket, with the same inputs.
        both = {"runs": [MATRIX["runs"][0], MATRIX["runs"][3]]}
        first, _, _ = self.run_matrix(both)
        self.assertEqual(first["report"]["result"], "passed")
        self.new_pod()
        crashing = mock.patch.object(self, "matrix_start", lambda started: lambda command, **options: (
            started.append((command, options)) or FakeProcess(["boom\n"], code=9)))
        with crashing:
            again, started, _ = self.run_matrix(both)
        self.assertEqual(len(started), 2)
        self.assertEqual((again["report"]["result"], again["report"]["failed"]), ("failed", 2))
        self.assertEqual(json.loads((self.out / "report.json").read_text())["runs"][0]["exit_code"], 9)
        self.assertFalse(again["stages"]["collect"]["skipped"])
        # The single form too: its report is of the run that just happened.
        self.stage_inputs()
        logs = iter([BEVY_LOG, "crashed\n"])
        codes = iter([0, 7])

        def start(command, **options):
            return FakeProcess([next(logs)], code=next(codes))

        for expected in (0, 7):
            self.new_pod()
            run_dir = self.run_dir()
            steps = {"gpu": lambda: {}, "graphics": lambda: recipe_run.GRAPHICS_DONE.write_text("{}") and {},
                     "run": lambda: recipe_run.stage_run(run_dir, self.inputs, self.pinned_job(),
                                                         sample=lambda: None, start=start)}
            with mock.patch.object(sys, "stdout", io.StringIO()):
                result = recipe_run.orchestrate(run_dir, self.inputs, self.pinned_job(), steps=steps)
            self.assertEqual(result["report"]["exit_code"], expected)

    def test_a_matrix_stays_inside_the_batchs_hard_stop_and_says_what_it_did_not_start(self):
        # 120 s are kept for the upload: 400 s before the stop leaves 280.
        now = [1000.0]
        runs = [{"name": n, "command": ["./my-game", n], "timeout_s": 300} for n in ("a", "b", "c")]
        self.stage_inputs({"runs": runs})
        recipe_run.unpack(self.inputs / "app.tar.gz", self.work / "app")
        run_dir, job, allowed = self.run_dir(), dict(self.job, stop_at_unix=1400), []

        def start(command, **options):
            return FakeProcess(["ok\n"])

        def play(command, cwd, environment, log_path, timeout_s, start=None, echo=None):
            allowed.append(timeout_s)
            Path(log_path).write_text("ok\n")
            now[0] += 265  # each run takes this long
            return {"exit_code": 0, "timed_out": False, "wall_s": 265.0}

        with mock.patch.object(recipe_run, "play", play), mock.patch.object(sys, "stdout", io.StringIO()):
            entries = [recipe_run.stage_one(run_dir, dict(spec, collect=[], env={}), job, sample=lambda: None,
                                            start=start, clock=lambda: now[0]) for spec in runs]
        # The first has its 280 s; the second is cut to the 15 s left; the
        # third is not started with less than 10 s to go.
        self.assertEqual(allowed, [280, 15])
        self.assertEqual([e["allowed_s"] for e in entries[:2]], [280, 15])
        self.assertEqual((entries[2]["not_started"], entries[2]["result"], entries[2]["exit_code"]),
                         (True, "failed", None))
        self.assertIn("hard stop", entries[2]["error"])
        self.assertTrue((self.out / "runs" / "c" / "report.json").is_file())
        report = recipe_run.stage_matrix_report(run_dir, entries)
        self.assertEqual((report["result"], report["passed"], report["failed"], report["not_started"]),
                         ("failed", 2, 1, 1))
        self.assertEqual(report["wall_s"], 530.0)

    def collect_with(self, log, graphics):
        self.stage_inputs()
        stages.write_json(self.out / "graphics.json", graphics)
        (self.out / "app.log").write_text(log)
        (self.work / "app").mkdir(exist_ok=True)
        played = {"exit_code": 2, "timed_out": False, "wall_s": 0.02}
        return recipe_run.stage_collect(self.run_dir(), self.inputs, played)

    def test_a_program_that_drew_nothing_is_not_said_to_have_missed_the_card(self):
        # It refused a flag and exited at once: no adapter in its log,
        # though the graphics stage had reached the card.
        report = self.collect_with("unknown flag --frobnicate\n", REPAIRED)
        self.assertIsNone(report["adapter"])
        self.assertIsNone(report["on_nvidia_gpu"])
        self.assertIn("logged no adapter", report["on_nvidia_gpu_basis"])
        self.assertIn("lists the NVIDIA card", report["on_nvidia_gpu_basis"])
        # The report agrees with graphics.json: the repair worked, and the
        # first attempt's errors are not repeated as this run's condition.
        self.assertEqual((report["vulkan"]["nvidia_listed"], report["vulkan"]["repaired_by"]), (True, "egl-icd"))
        self.assertEqual(report["loader_errors"], [])
        self.assertEqual((report["exit_code"], report["result"]), (2, "failed"))
        # A program that did draw is answered from its own log.
        self.assertTrue(self.collect_with(BEVY_LOG, REPAIRED)["on_nvidia_gpu"])
        # Where the card was not reached, the errors are the explanation.
        lost = dict(REPAIRED, nvidia_listed=False, repaired_by=None, fallback={"vulkan": "lavapipe"},
                    attempts=REPAIRED["attempts"][:1])
        software = BEVY_LOG.replace("NVIDIA GeForce RTX 3070", "llvmpipe (LLVM 17.0.6, 256 bits)")
        report = self.collect_with(software, lost)
        self.assertIs(report["on_nvidia_gpu"], False)
        self.assertEqual(report["loader_errors"], [{"tried": "as the image is", "errors": ["ERROR: Found no drivers!"]}])
        report = self.collect_with("nothing\n", lost)
        self.assertIsNone(report["on_nvidia_gpu"])
        self.assertIn("does not list the NVIDIA card", report["on_nvidia_gpu_basis"])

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

"""Run offline with `python -B -m unittest -v test_runner.py`. Nothing here reaches a network."""
import hashlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path
import tarfile
import tempfile
import time
import unittest
from unittest.mock import patch

import runner

WORKER = "build-1"
TASK = "t-20261218T201500Z-3f9c2a1b"
LINUX = "x86_64-unknown-linux-gnu"


class FakeClock:
    def __init__(self):
        self.t = 1_800_000_000.0

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


class FakeStorage:
    """Objects in a dict. `writes` keeps the order of every object written."""

    def __init__(self):
        self.objects, self.writes, self.on_put = {}, [], None

    def list(self, prefix):
        return sorted(name for name in self.objects if name.startswith(prefix))

    def get(self, name):
        return self.objects.get(name)

    def exists(self, name):
        return name in self.objects

    def put(self, name, data, content_type):
        self.objects[name] = bytes(data)
        self.writes.append(name)
        if self.on_put:
            self.on_put(name)

    def copy(self, source, dest, if_generation_match=None):
        if if_generation_match == 0 and dest in self.objects:
            return False
        self.objects[dest] = self.objects[source]
        return True

    def delete(self, name):
        self.objects.pop(name, None)

    def download(self, name, path):
        if name not in self.objects:
            return False
        Path(path).write_bytes(self.objects[name])
        return True

    def upload(self, name, path):
        self.put(name, Path(path).read_bytes(), "application/octet-stream")


class FakeProcess:
    def __init__(self, clock, seconds, code):
        self.clock, self.ends, self.code, self.terminated = clock, clock.now() + seconds, code, False

    def poll(self):
        return self.code if self.clock.now() >= self.ends and not self.terminated else None

    def terminate(self):
        self.terminated = True


class FakeLauncher:
    """Records every start. `output` lands in the log; `produce` are files made under target/."""

    def __init__(self, clock):
        self.clock, self.started, self.processes = clock, [], []
        self.seconds, self.code, self.output, self.produce = 20, 0, "   Compiling game\n", []
        self.blender_codes, self.blender_version = {}, 0
        # Files a command writes, relative to its working folder.
        self.writes = {}
        # Every argv as given, before a command user's wrapping is taken off; and what the
        # metadata probe exits with (3: the server could not be reached).
        self.raw, self.probe_code = [], 3

    def unwrap(self, argv, env):
        """A command started through sudo as the command user: its own argv and environment."""
        self.raw.append(list(argv))
        if argv[:3] != ["sudo", "-n", runner.RUN_AS_COMMAND_USER]:
            return argv, env
        assert env is None, "the runner's environment must not be handed to sudo"
        rest, own = argv[3:], {}
        while rest and "=" in rest[0]:
            key, value = rest.pop(0).split("=", 1)
            own[key] = value
        return rest, own

    def start(self, argv, cwd, env, log_path):
        argv, env = self.unwrap(argv, env)
        self.started.append((argv, Path(cwd), env))
        with open(log_path, "ab") as log:
            log.write(self.output.encode())
        if "--python" in argv:
            script = Path(argv[argv.index("--python") + 1]).name
            return self.decimate(argv) if script == "decimate_glb.py" else self.render(argv)
        for relative, body in self.writes.items():
            path = Path(cwd) / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
        for relative in self.produce:
            path = Path(env["CARGO_TARGET_DIR"]) / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"binary " + relative.encode())
        self.processes.append(FakeProcess(self.clock, self.seconds, self.code))
        return self.processes[-1]

    def render(self, argv):
        """What render_glb.py makes: one image per view, and facts.json."""
        rest = argv[argv.index("--") + 1:]
        out, name, views = Path(rest[1]), rest[2], int(rest[3])
        code = self.blender_codes.get(name, 0)
        if code == 0:
            for view in range(views):
                (out / f"{name}-shaded-{view}.png").write_bytes(f"png {name} {view}".encode())
            (out / "facts.json").write_text(json.dumps({"faces": 12, "joints": 0}))
            (out / "stray.png").write_bytes(b"not named after the file")
        self.processes.append(FakeProcess(self.clock, self.seconds, code))
        return self.processes[-1]

    def decimate(self, argv):
        """What decimate_glb.py makes: the smaller file and facts.json. Exit 4 means it was
        written but lost something; exit 3 means it was not written."""
        rest = argv[argv.index("--") + 1:]
        out, name = Path(rest[1]), rest[2]
        code = self.blender_codes.get(name, 0)
        if code in (0, 4):
            (out / f"{name}.glb").write_bytes(f"glTF small {name}".encode())
            (out / "facts.json").write_text(json.dumps({"kept": {"uvs": code == 0}}))
            (out / "stray.glb").write_bytes(b"not named after the file")
        self.processes.append(FakeProcess(self.clock, self.seconds, code))
        return self.processes[-1]

    def capture(self, argv, cwd, env):
        argv, env = self.unwrap(argv, env)
        if argv[:2] == ["python3", "-I"]:
            return self.probe_code, ""
        if argv[0].endswith("blender"):
            return self.blender_version, "Blender 4.5.18\n"
        if argv[0] == "ldd":
            return 0, "\tlibXi.so.6 => not found\n\tlibc.so.6 => /lib/libc.so.6\n"
        if argv[1] == "--version":
            return 0, f"{argv[0]} 1.100.1 (abc123 2026-11-01)\n"
        return 0, '{"stats": {"cache_hits": {"counts": {"Rust": 7}}, "cache_misses": {"counts": {"Rust": 2}}}}'


class FakeHost:
    def __init__(self):
        self.shutdowns, self.sccache = 0, None
        self.calls = []
        # Blender versions asked for, and those whose install fails; the runner pin in metadata.
        self.blenders, self.broken_blenders, self.pin = [], set(), "a" * 64

    def machine_type(self):
        return "c2d-highcpu-16"

    def vcpus(self):
        return 16

    def disk_free_gb(self, path):
        return 71

    def sccache_path(self):
        return self.sccache

    def blender(self, home, note, version=runner.BLENDER_DEFAULT):
        self.blenders.append(version)
        if version in self.broken_blenders:
            raise runner.RenderSetupError(f"Blender {version} could not be fetched with its pinned SHA-256")
        note("Blender is ready")
        return Path(home) / f"blender-{version}-test" / "blender"

    def runner_pin(self):
        return self.pin

    def runner_sha256(self):
        return "a" * 64

    def shutdown(self):
        self.shutdowns += 1

    def platform(self):
        return "linux-x86_64"

    def stop_command_user(self):
        self.calls.append(("stop",))

    def reclaim(self, path):
        self.calls.append(("reclaim", Path(path)))

    def share(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        self.calls.append(("share", Path(path)))


def snapshot(files=None, extra=None):
    """A gzip tar of `files`; `extra` is a list of ready TarInfo members to append."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, body in (files or {"Cargo.toml": b"[workspace]\n", "src/main.rs": b"fn main() {}\n"}).items():
            info = tarfile.TarInfo(name)
            info.size = len(body)
            tar.addfile(info, io.BytesIO(body))
        for info in extra or []:
            tar.addfile(info, io.BytesIO(b"x" * info.size))
    return buffer.getvalue()


class RunnerCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.work = Path(folder.name)
        patcher = patch.object(runner, "log", lambda message: None)   # keep test output quiet
        patcher.start()
        self.addCleanup(patcher.stop)
        self.clock, self.storage, self.host = FakeClock(), FakeStorage(), FakeHost()
        self.launcher = FakeLauncher(self.clock)
        self.config = runner.Config("demo-bucket", WORKER, "mp", 900, self.work)
        self.runner = runner.Runner(self.config, self.storage, self.launcher, self.clock, self.host)

    def queue(self, task_id=TASK, archive=None, **changes):
        archive = snapshot() if archive is None else archive
        digest = hashlib.sha256(archive).hexdigest()
        self.storage.objects[f"mp/source/{digest}.tar.gz"] = archive
        manifest = {"protocol": 1, "task_id": task_id, "workspace": "my-game",
                    "recipe": "rust-build", "source_sha256": digest,
                    "params": {"packages": ["game"], "bin": "game", "profile": "measure",
                               "target": LINUX, "features": [], "jobs": 0},
                    "timeout_s": 1800, "submitted_at": "2026-12-18T20:15:00Z",
                    "owner": "mcp:claude-code"}
        manifest.update(changes)
        self.storage.objects[f"mp/queue/{WORKER}/{task_id}.json"] = json.dumps(manifest).encode()
        return manifest

    def read(self, name, task_id=TASK):
        return json.loads(self.storage.objects[f"mp/tasks/{task_id}/{name}"])

    def refused(self, pattern):
        self.assertFalse(self.runner.tick())
        result = self.read("result.json")
        self.assertEqual((result["state"], result["exit_code"]), ("refused", None))
        self.assertRegex(result["refusal"], pattern)
        self.assertEqual(self.read("status.json")["state"], "refused")
        self.assertEqual(self.launcher.started, [])
        return result

    def test_happy_path_build(self):
        manifest = self.queue()
        self.launcher.produce = [f"{LINUX}/measure/game"]
        self.assertFalse(self.runner.tick())
        argv, cwd, env = self.launcher.started[0]
        self.assertEqual(argv, ["cargo", "build", "--locked", "--package=game", "--bin=game",
                                f"--target={LINUX}", "--profile=measure"])
        self.assertEqual(cwd, self.work / "my-game" / "src")
        self.assertTrue((cwd / "src" / "main.rs").is_file())
        self.assertEqual(env["CARGO_TARGET_DIR"], str(self.work / "my-game" / "target"))
        self.assertEqual(env["CARGO_HOME"], str(self.work / "_cargo"))
        self.assertNotIn("RUSTC_WRAPPER", env)
        result = self.read("result.json")
        binary = b"binary " + f"{LINUX}/measure/game".encode()
        self.assertEqual(result["artifacts"], [{"name": "game", "bytes": len(binary),
                                                "sha256": hashlib.sha256(binary).hexdigest()}])
        self.assertEqual(self.storage.objects[f"mp/tasks/{TASK}/artifacts/game"], binary)
        self.assertEqual((result["state"], result["exit_code"]), ("passed", 0))
        self.assertEqual(result["duration_s"], 20.0)
        self.assertEqual(result["params"], manifest["params"])
        self.assertIn(b"Compiling game", self.storage.objects[f"mp/tasks/{TASK}/log.txt"])
        # Claimed, not queued; and the order is artifact, result, final status.
        self.assertIn(f"mp/claimed/{WORKER}/{TASK}.json", self.storage.objects)
        self.assertNotIn(f"mp/queue/{WORKER}/{TASK}.json", self.storage.objects)
        tail = [name.rsplit("/", 1)[-1] for name in self.storage.writes
                if "/tasks/" in name][-4:]
        self.assertEqual(tail, ["game", "log.txt", "result.json", "status.json"])
        self.assertEqual(self.read("status.json")["state"], "passed")

    def test_result_shape(self):
        self.queue()
        self.host.sccache = "/usr/local/bin/sccache"
        self.launcher.produce = [f"{LINUX}/measure/game"]
        self.runner.tick()
        result = self.read("result.json")
        self.assertEqual(set(result), {
            "protocol", "task_id", "state", "exit_code", "worker", "machine_type",
            "source_sha256", "recipe", "params", "started_at", "finished_at", "duration_s",
            "toolchain", "cache", "artifacts", "refusal"})
        self.assertEqual(result["toolchain"], {"rustc": "1.100.1", "cargo": "1.100.1"})
        self.assertEqual(result["cache"], {"target_dir_warm": False, "sccache_hits": 7,
                                           "sccache_misses": 2})
        self.assertEqual(set(result["artifacts"][0]), {"name", "sha256", "bytes"})
        self.assertEqual((result["protocol"], result["worker"], result["machine_type"],
                          result["refusal"]), (1, WORKER, "c2d-highcpu-16", None))
        self.assertRegex(result["started_at"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
        self.assertEqual(self.launcher.started[0][2]["RUSTC_WRAPPER"], "/usr/local/bin/sccache")
        self.assertEqual(set(self.read("status.json")), {
            "protocol", "task_id", "state", "worker", "step", "started_at", "updated_at",
            "log_bytes"})
        # A second task in the same workspace finds the target directory warm.
        second = "t-20261218T202000Z-00000002"
        self.queue(second)
        self.runner.tick()
        self.assertTrue(self.read("result.json", second)["cache"]["target_dir_warm"])

    def test_running_status_and_log_are_refreshed(self):
        self.queue()
        self.launcher.seconds = 60
        seen = []
        self.storage.on_put = lambda name: seen.append(
            (self.clock.now(), json.loads(self.storage.objects[name])["state"])
        ) if name.endswith("status.json") else None
        self.runner.tick()
        running = [when for when, state in seen if state == "running"]
        self.assertGreaterEqual(len(running), 5)
        self.assertLessEqual(max(b - a for a, b in zip(running, running[1:])), 15)

    def test_windows_gnu_binary_gets_exe(self):
        params = runner.validate_params("rust-build", {"packages": ["game"], "bin": "game",
                                                       "target": "x86_64-pc-windows-gnu"})
        self.assertEqual(runner.binary_candidates(params),
                         [("game.exe", "x86_64-pc-windows-gnu/debug/game.exe", True)])
        self.assertIn("--target=x86_64-pc-windows-gnu", runner.build_argv("rust-build", params))

    def test_test_summary(self):
        output = (
            "     Running unittests src/lib.rs (target/debug/deps/game-0a1b)\n"
            "running 3 tests\n"
            "test rules::spawn ... ok\n"
            "test rules::wave ... FAILED\n"
            "test rules::slow ... ignored\n"
            "failures:\n    rules::wave\n"
            "test result: FAILED. 1 passed; 1 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.02s\n"
            "     Running tests/net.rs (target/debug/deps/net-9f)\n"
            "test join - should panic ... FAILED\n"
            "test result: FAILED. 4 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 1.00s\n"
            "   Doc-tests game\n"
            "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.10s\n")
        self.assertEqual(runner.summarize_tests(output), {
            "suites": 3, "passed": 7, "failed": 2, "ignored": 1,
            "failures": ["unittests src/lib.rs: rules::wave", "tests/net.rs: join"]})
        self.queue(recipe="rust-test", params={"packages": ["game"], "test_args": ["--test-threads=2"]})
        self.launcher.output, self.launcher.code = output, 101
        self.runner.tick()
        self.assertEqual(self.launcher.started[0][0], ["cargo", "test", "--locked", "--package=game", "--no-fail-fast",
                                                      "--", "--test-threads=2"])
        result = self.read("result.json")
        self.assertEqual((result["state"], result["exit_code"]), ("failed", 101))
        self.assertEqual([a["name"] for a in result["artifacts"]], ["tests.json"])
        summary = json.loads(self.storage.objects[f"mp/tasks/{TASK}/artifacts/tests.json"])
        self.assertEqual((summary["failed"], summary["suites"], summary["task_id"]), (2, 3, TASK))

    def test_clippy_argv(self):
        params = runner.validate_params("rust-clippy", {"packages": ["game", "net"],
                                                        "features": ["dev", "trace"], "jobs": 8})
        self.assertEqual(runner.build_argv("rust-clippy", params), [
            "cargo", "clippy", "--locked", "--package=game", "--package=net", "--all-targets",
            "--features=dev,trace", "--jobs=8", "--", "-D", "warnings"])

    def test_refused_recipe(self):
        self.queue(recipe="shell")
        result = self.refused("unknown recipe 'shell'")
        self.assertEqual(result["recipe"], "shell")

    def test_refused_params(self):
        bad = [({"packages": ["game"], "command": "rm -rf /"}, "unknown param 'command'"),
               ({"packages": ["game"], "test_args": ["x"]}, "unknown param 'test_args'"),
               ({}, "packages is required"),
               ({"packages": []}, "must not be empty"),
               ({"packages": ["game; id"]}, "packages"),
               ({"packages": ["--config=x"]}, "packages"),
               ({"packages": "game"}, "packages"),
               ({"packages": ["game"], "bin": "../game"}, "bin"),
               ({"packages": ["game"], "profile": "Release"}, "profile"),
               ({"packages": ["game"], "features": ["a b"]}, "features"),
               ({"packages": ["game"], "jobs": -1}, "jobs"),
               ({"packages": ["game"], "jobs": True}, "jobs"),
               ({"packages": ["game"], "target": "wasm32-unknown-unknown"}, "target")]
        for params, pattern in bad:
            with self.assertRaisesRegex(runner.Refusal, pattern, msg=params):
                runner.validate_params("rust-build", params)
        with self.assertRaisesRegex(runner.Refusal, "test_args"):
            runner.validate_params("rust-test", {"packages": ["game"], "test_args": ["a b"]})
        self.queue(params={"packages": ["game"], "command": "rm -rf /"})
        self.refused("unknown param 'command'")

    def test_refused_manifest_fields(self):
        good = self.queue()
        for change, pattern in (({"protocol": 2}, "protocol"), ({"workspace": "../etc"}, "workspace"),
                                ({"timeout_s": 0}, "timeout_s"), ({"argv": ["sh"]}, "unknown manifest field"),
                                ({"task_id": "t-20261218T201500Z-ffffffff"}, "task_id"),
                                ({"source_sha256": "AB" * 32}, "source_sha256")):
            with self.assertRaisesRegex(runner.Refusal, pattern):
                runner.parse_manifest(json.dumps({**good, **change}).encode(), TASK)
        self.storage.objects[f"mp/queue/{WORKER}/{TASK}.json"] = b"{not json"
        self.refused("not valid JSON")

    def test_msvc_target_refused(self):
        self.queue(params={"packages": ["game"], "target": "x86_64-pc-windows-msvc"})
        self.refused("x86_64-pc-windows-msvc is reserved.*licence")

    def test_bad_sha(self):
        manifest = self.queue()
        self.storage.objects[f"mp/source/{manifest['source_sha256']}.tar.gz"] += b"tampered"
        self.refused("does not match source_sha256")
        self.assertFalse((self.work / "my-game" / "src").exists())

    def test_missing_source(self):
        manifest = self.queue()
        del self.storage.objects[f"mp/source/{manifest['source_sha256']}.tar.gz"]
        self.refused("not in the bucket")

    def test_unsafe_tar_members(self):
        def member(name, kind=tarfile.REGTYPE, link=""):
            info = tarfile.TarInfo(name)
            info.type, info.linkname, info.size = kind, link, 1 if kind == tarfile.REGTYPE else 0
            return info
        unsafe = [member("../escape.rs"), member("/etc/passwd"), member("a/../../b"),
                  member("C:/x"), member("a\\..\\b"), member("link", tarfile.SYMTYPE, "/etc"),
                  member("hard", tarfile.LNKTYPE, "Cargo.toml"), member("dev", tarfile.CHRTYPE),
                  member("pipe", tarfile.FIFOTYPE)]
        for info in unsafe:
            archive = self.work / "bad.tar.gz"
            archive.write_bytes(snapshot(extra=[info]))
            dest = self.work / "out"
            dest.mkdir()
            with self.assertRaises(runner.Refusal, msg=info.name):
                runner.unpack_snapshot(archive, dest)
            self.assertEqual(list(dest.iterdir()), [], info.name)   # nothing written at all
            dest.rmdir()
        (self.work / "junk.tar.gz").write_bytes(b"not a tar")
        with self.assertRaisesRegex(runner.Refusal, "readable"):
            runner.unpack_snapshot(self.work / "junk.tar.gz", self.work)
        self.queue(archive=snapshot(extra=[member("../escape.rs")]))
        self.refused("unsafe path")
        self.assertFalse((self.work / "escape.rs").exists())

    def test_source_tree_is_replaced(self):
        self.queue(archive=snapshot({"old.rs": b"1"}))
        self.runner.tick()
        second = "t-20261218T202000Z-00000002"
        self.queue(second, archive=snapshot({"new.rs": b"2"}))
        self.runner.tick()
        self.assertEqual([p.name for p in (self.work / "my-game" / "src").iterdir()], ["new.rs"])

    def test_claim_race_lost(self):
        self.queue()
        self.storage.objects[f"mp/claimed/{WORKER}/{TASK}.json"] = b"{}"
        self.assertFalse(self.runner.tick())
        self.assertEqual(self.launcher.started, [])
        self.assertNotIn(f"mp/tasks/{TASK}/result.json", self.storage.objects)
        self.assertEqual(self.storage.objects[f"mp/claimed/{WORKER}/{TASK}.json"], b"{}")

    def test_oldest_first(self):
        later, sooner = "t-20261218T201500Z-00000001", "t-20261218T201500Z-00000002"
        self.queue(later, submitted_at="2026-12-18T20:16:00Z")
        self.queue(sooner, submitted_at="2026-12-18T20:15:00Z")
        self.runner.tick()
        self.assertIn(f"mp/tasks/{sooner}/result.json", self.storage.objects)
        self.assertNotIn(f"mp/tasks/{later}/result.json", self.storage.objects)

    def test_cancel(self):
        self.queue()
        self.launcher.seconds = 600
        self.launcher.produce = [f"{LINUX}/measure/game"]
        self.storage.on_put = lambda name: self.clock.now() > 1_800_000_012 and \
            self.storage.objects.setdefault(f"mp/tasks/{TASK}/cancel", b"")
        self.runner.tick()
        self.assertTrue(self.launcher.processes[0].terminated)
        result = self.read("result.json")
        self.assertEqual((result["state"], result["exit_code"], result["artifacts"]),
                         ("cancelled", None, []))
        self.assertLess(result["duration_s"], 40)
        self.assertIn(b"cancel request", self.storage.objects[f"mp/tasks/{TASK}/log.txt"])

    def test_cancel_before_start(self):
        self.queue()
        self.storage.objects[f"mp/tasks/{TASK}/cancel"] = b""
        self.runner.tick()
        self.assertEqual(self.read("result.json")["state"], "cancelled")
        self.assertEqual(self.launcher.started, [])

    def test_timeout(self):
        self.queue(timeout_s=30)
        self.launcher.seconds = 600
        self.runner.tick()
        self.assertTrue(self.launcher.processes[0].terminated)
        result = self.read("result.json")
        self.assertEqual((result["state"], result["exit_code"]), ("timed_out", None))
        self.assertEqual(result["duration_s"], 30.0)

    def test_interrupted_marking(self):
        done = "t-20261218T190000Z-00000001"
        manifest = self.queue()
        self.storage.objects[f"mp/claimed/{WORKER}/{TASK}.json"] = \
            self.storage.objects.pop(f"mp/queue/{WORKER}/{TASK}.json")
        self.storage.objects[f"mp/tasks/{TASK}/status.json"] = json.dumps(
            {"state": "running", "started_at": "2026-12-18T20:15:05Z"}).encode()
        self.storage.objects[f"mp/claimed/{WORKER}/{done}.json"] = b"{}"
        self.storage.objects[f"mp/tasks/{done}/result.json"] = b"kept"
        self.runner.mark_interrupted()
        self.assertEqual(self.storage.objects[f"mp/tasks/{done}/result.json"], b"kept")
        result, status = self.read("result.json"), self.read("status.json")
        self.assertEqual((result["state"], status["state"]), ("interrupted", "interrupted"))
        self.assertEqual((result["started_at"], result["exit_code"], result["recipe"]),
                         ("2026-12-18T20:15:05Z", None, "rust-build"))
        self.assertEqual(result["source_sha256"], manifest["source_sha256"])
        self.assertEqual(self.launcher.started, [])      # never rerun

    def test_idle_shutdown_needs_the_full_empty_period(self):
        for _ in range(100):                             # 500 s with nothing queued
            self.assertFalse(self.runner.tick())
        self.queue()                                     # work arrives: the period starts again
        self.assertFalse(self.runner.tick())
        restarted = self.clock.now()
        while not self.runner.tick():
            self.assertEqual(self.host.shutdowns, 0)
        self.assertEqual(self.host.shutdowns, 1)
        self.assertGreaterEqual(self.clock.now() - restarted, 900)
        self.assertLess(self.clock.now() - restarted, 910)
        beat = json.loads(self.storage.objects[f"mp/workers/{WORKER}/heartbeat.json"])
        self.assertEqual(beat["state"], "stopping")

    def test_idle_shutdown_can_be_turned_off(self):
        self.runner.config.idle_shutdown_s = 0
        for _ in range(400):
            self.assertFalse(self.runner.tick())
        self.assertEqual(self.host.shutdowns, 0)

    # A new runner pinned in metadata is taken only between tasks.

    def test_a_new_pin_powers_the_host_off_only_when_idle(self):
        self.host.pin = "b" * 64                         # the metadata pins another runner
        manifest = self.queue()
        self.launcher.seconds = 300                      # a task that runs five minutes
        self.launcher.produce = [f"{LINUX}/measure/game"]
        self.assertFalse(self.runner.tick())             # the task runs to its end first
        self.assertEqual(self.host.shutdowns, 0)
        self.assertEqual(self.read("result.json")["state"], "passed")
        self.assertEqual(manifest["task_id"], TASK)
        self.assertTrue(self.runner.tick())              # then, idle, it powers off
        self.assertEqual(self.host.shutdowns, 1)
        beat = json.loads(self.storage.objects[f"mp/workers/{WORKER}/heartbeat.json"])
        self.assertEqual(beat["state"], "stopping")

    def test_a_queued_task_is_run_before_a_new_pin_is_acted_on(self):
        self.host.pin = "b" * 64
        self.queue()
        self.launcher.produce = [f"{LINUX}/measure/game"]
        self.assertFalse(self.runner.tick())
        self.assertEqual(self.host.shutdowns, 0)
        self.assertEqual(self.read("result.json")["state"], "passed")

    def test_the_same_or_no_pin_keeps_the_runner_going(self):
        for pin in ("a" * 64, None, "", "not a hash"):
            self.host.pin = pin
            self.runner.next_runner_check = 0.0
            for _ in range(30):                          # 150 s, well inside the idle period
                self.assertFalse(self.runner.tick())
        self.assertEqual(self.host.shutdowns, 0)

    def test_a_worker_that_never_powers_off_keeps_its_runner(self):
        self.runner.config.idle_shutdown_s = 0
        self.host.pin = "b" * 64
        for _ in range(30):
            self.assertFalse(self.runner.tick())
        self.assertEqual(self.host.shutdowns, 0)

    def test_heartbeat_shape(self):
        self.runner.tick()
        beat = json.loads(self.storage.objects[f"mp/workers/{WORKER}/heartbeat.json"])
        self.assertEqual(set(beat), {"protocol", "worker", "updated_at", "state", "task_id",
                                     "idle_since", "runner_version", "recipes", "machine_type",
                                     "vcpus", "disk_free_gb", "blender_versions"})
        self.assertEqual(beat["blender_versions"], ["4.5.18", "5.3.0"])
        self.assertEqual((beat["state"], beat["task_id"], beat["runner_version"], beat["vcpus"],
                          beat["disk_free_gb"]), ("idle", None, "1", 16, 71))
        self.assertEqual(beat["recipes"],
                         ["decimate-glb", "render-glb", "rust-build", "rust-clippy", "rust-test"])
        # While a task runs the heartbeat names it, at least every 30 s.
        self.queue()
        self.launcher.seconds = 100
        beats = []
        self.storage.on_put = lambda name: beats.append(
            (self.clock.now(), json.loads(self.storage.objects[name]))
        ) if name.endswith("heartbeat.json") else None
        self.runner.tick()
        busy = [when for when, value in beats if value["state"] == "running"]
        self.assertTrue(all(value["task_id"] == TASK and value["idle_since"] is None
                            for _, value in beats if value["state"] == "running"))
        self.assertGreaterEqual(len(busy), 4)
        self.assertLessEqual(max(b - a for a, b in zip(busy, busy[1:])), 30)
        self.assertEqual(beats[-1][1]["state"], "idle")

    def test_config(self):
        attributes = {"mp-bucket": "demo-bucket", "mp-worker": WORKER, "mp-idle-shutdown-s": "60"}
        config = runner.load_config({}, attributes.get)
        self.assertEqual((config.bucket, config.worker, config.prefix, config.idle_shutdown_s),
                         ("demo-bucket", WORKER, "mp", 60))
        config = runner.load_config({"MP_PREFIX": "dev/mp", "MP_IDLE_SHUTDOWN_S": "5",
                                     "MP_WORK_DIR": "work"}, attributes.get)
        self.assertEqual((config.prefix, config.idle_shutdown_s, config.work_dir),
                         ("dev/mp", 5, Path("work")))
        for bad in ({"MP_BUCKET": "Bad Bucket"}, {"MP_WORKER": "../x"}, {"MP_PREFIX": "a/../b"}):
            with self.assertRaises(ValueError):
                runner.load_config(bad, attributes.get)


SCRIPT = Path(__file__).with_name("render_glb.py")
GLBS = {"models/rock.glb": b"glTF rock", "models-rock.GLB": b"glTF rock 2", "tree (1).glb": b"glTF tree",
        "notes.txt": b"not a model"}


class RenderCase(RunnerCase):
    def queue_render(self, files=None, **params):
        self.storage.objects["mp/runner/render_glb.py"] = SCRIPT.read_bytes()
        return self.queue(archive=snapshot(files or GLBS), recipe="render-glb", params=params)

    def test_the_render_script_is_pinned(self):
        self.assertEqual(hashlib.sha256(SCRIPT.read_bytes()).hexdigest(), runner.RENDER_SCRIPT_SHA256)

    def test_params(self):
        self.assertEqual(runner.validate_params("render-glb", {}),
                         {"views": 4, "size": 1024, "samples": 32, "wireframe": False})
        self.assertEqual(runner.validate_params("render-glb", {"views": 8, "size": 2048, "samples": 1,
                                                              "wireframe": True}),
                         {"views": 8, "size": 2048, "samples": 1, "wireframe": True})
        bad = [({"views": 0}, "views"), ({"views": 9}, "views"), ({"size": 255}, "size"),
               ({"size": 4096}, "size"), ({"samples": 257}, "samples"), ({"samples": True}, "samples"),
               ({"views": "4"}, "views"), ({"wireframe": 1}, "wireframe"),
               ({"packages": ["game"]}, "unknown param 'packages'"),
               ({"argv": "blender --python-expr x"}, "unknown param 'argv'")]
        for params, pattern in bad:
            with self.assertRaisesRegex(runner.Refusal, pattern, msg=params):
                runner.validate_params("render-glb", params)
        with self.assertRaisesRegex(runner.Refusal, "unknown param 'views'"):
            runner.validate_params("rust-build", {"packages": ["game"], "views": 4})

    def test_stems_are_plain_and_distinct(self):
        self.assertEqual(runner.artifact_stems(["models/rock.glb", "models/rock.GLB", "a b/c.d.glb",
                                                "-x.glb", "...glb", "models-rock.glb"]),
                         ["models-rock", "models-rock-2", "a-b-c-d", "x", "model", "models-rock-3"])

    def test_happy_path(self):
        manifest = self.queue_render(views=2, wireframe=True)
        self.assertFalse(self.runner.tick())
        result = self.read("result.json")
        self.assertEqual((result["state"], result["exit_code"]), ("passed", 0))
        self.assertEqual(result["toolchain"], {"rustc": None, "cargo": None, "blender": "4.5.18"})
        self.assertEqual(result["params"], manifest["params"])
        renders = [argv for argv, _, _ in self.launcher.started]
        self.assertEqual(len(renders), 3)
        argv, cwd, env = self.launcher.started[0]
        home = self.work / "_blender"
        self.assertEqual(argv, [str(home / "blender-4.5.18-test" / "blender"), "-b", "--factory-startup",
                                "-noaudio", "--python-exit-code", "3", "--python",
                                str(home / "render_glb.py"), "--", str(cwd / "source.glb"), str(cwd),
                                "models-rock", "2", "1024", "32", "1"])
        self.assertEqual(set(env), {"PATH", "HOME", "LANG", "TMPDIR"})
        # Nothing from the snapshot reaches a command line: a file is copied in as source.glb.
        self.assertFalse(any("tree (1)" in word for argv in renders for word in argv))
        names = [a["name"] for a in result["artifacts"]]
        self.assertEqual(names, ["models-rock-shaded-0.png", "models-rock-shaded-1.png",
                                 "models-rock-2-shaded-0.png", "models-rock-2-shaded-1.png",
                                 "tree-1-shaded-0.png", "tree-1-shaded-1.png", "render.json"])
        self.assertEqual(self.storage.objects[f"mp/tasks/{TASK}/artifacts/tree-1-shaded-1.png"],
                         b"png tree-1 1")
        report = json.loads(self.storage.objects[f"mp/tasks/{TASK}/artifacts/render.json"])
        self.assertEqual((report["task_id"], report["blender"], report["params"]["wireframe"]),
                         (TASK, "4.5.18", True))
        self.assertEqual([(f["source"], f["name"], f["state"], f["facts"]) for f in report["files"]], [
            ("models-rock.GLB", "models-rock", "passed", {"faces": 12, "joints": 0}),
            ("models/rock.glb", "models-rock-2", "passed", {"faces": 12, "joints": 0}),
            ("tree (1).glb", "tree-1", "passed", {"faces": 12, "joints": 0})])
        self.assertIn(b"render 3/3: tree (1).glb", self.storage.objects[f"mp/tasks/{TASK}/log.txt"])
        self.assertEqual(list(self.tmp_files()), [])

    def tmp_files(self):
        return (self.work / "_tmp").iterdir()

    def test_one_file_failing_fails_the_task_but_keeps_the_others(self):
        self.queue_render()
        self.launcher.blender_codes = {"models-rock-2": 3}
        self.runner.tick()
        result = self.read("result.json")
        self.assertEqual((result["state"], result["exit_code"]), ("failed", 3))
        self.assertEqual(len([a for a in result["artifacts"] if a["name"].endswith(".png")]), 8)
        report = json.loads(self.storage.objects[f"mp/tasks/{TASK}/artifacts/render.json"])
        self.assertEqual([f["state"] for f in report["files"]], ["passed", "failed", "passed"])

    def test_timeout_covers_every_file(self):
        self.queue_render()
        self.storage.objects[f"mp/queue/{WORKER}/{TASK}.json"] = json.dumps(
            {**json.loads(self.storage.objects[f"mp/queue/{WORKER}/{TASK}.json"]), "timeout_s": 50}).encode()
        self.runner.tick()
        result = self.read("result.json")
        self.assertEqual((result["state"], result["exit_code"]), ("timed_out", None))
        self.assertEqual(len(self.launcher.started), 3)
        self.assertTrue(self.launcher.processes[2].terminated)

    def test_no_glb_is_refused(self):
        self.queue_render(files={"notes.txt": b"x"})
        self.refused("no .glb file")

    def test_a_render_script_off_its_pin_is_not_run(self):
        self.queue_render()
        self.storage.objects["mp/runner/render_glb.py"] += b"\nimport os\n"
        self.runner.tick()
        self.assertEqual(self.read("result.json")["state"], "failed")
        self.assertEqual(self.launcher.started, [])
        self.assertIn(b"does not match", self.storage.objects[f"mp/tasks/{TASK}/log.txt"])
        self.assertFalse((self.work / "_blender" / "render_glb.py").exists())

    def test_a_blender_that_does_not_start_names_missing_libraries(self):
        self.queue_render()
        self.launcher.blender_version = 127
        self.runner.tick()
        self.assertEqual(self.read("result.json")["state"], "failed")
        self.assertEqual(self.launcher.started, [])
        self.assertIn(b"missing system libraries: libXi.so.6",
                      self.storage.objects[f"mp/tasks/{TASK}/log.txt"])


DECIMATE = Path(__file__).with_name("decimate_glb.py")


class DecimateCase(RunnerCase):
    def queue_decimate(self, files=None, **params):
        self.storage.objects["mp/runner/decimate_glb.py"] = DECIMATE.read_bytes()
        return self.queue(archive=snapshot(files or GLBS), recipe="decimate-glb",
                          params=params or {"faces": 5000})

    def artifact(self, name):
        return self.storage.objects[f"mp/tasks/{TASK}/artifacts/{name}"]

    def test_the_decimate_script_is_pinned(self):
        self.assertEqual(hashlib.sha256(DECIMATE.read_bytes()).hexdigest(),
                         runner.DECIMATE_SCRIPT_SHA256)

    def test_params(self):
        self.assertEqual(runner.validate_params("decimate-glb", {"faces": 5000}), {"faces": 5000})
        self.assertEqual(runner.validate_params("decimate-glb", {"percent": 25, "faces": None}),
                         {"percent": 25})
        for key, (low, high) in runner.DECIMATE_RANGES.items():
            for good in (low, high):
                self.assertEqual(runner.validate_params("decimate-glb", {key: good}), {key: good})
            for bad in (low - 1, high + 1, 0.5, "10", True):
                with self.assertRaisesRegex(runner.Refusal, f"{key} must be an integer", msg=bad):
                    runner.validate_params("decimate-glb", {key: bad})
        bad = [({}, "exactly one"), ({"faces": 5000, "percent": 25}, "exactly one"),
               ({"faces": 5000, "views": 4}, "unknown param 'views'"),
               ({"faces": 5000, "packages": ["game"]}, "unknown param 'packages'"),
               ({"faces": 5000, "argv": "x"}, "unknown param 'argv'")]
        for params, pattern in bad:
            with self.assertRaisesRegex(runner.Refusal, pattern, msg=params):
                runner.validate_params("decimate-glb", params)
        with self.assertRaisesRegex(runner.Refusal, "unknown param 'faces'"):
            runner.validate_params("render-glb", {"faces": 5000})

    def test_happy_path(self):
        manifest = self.queue_decimate(percent=25)
        self.assertFalse(self.runner.tick())
        result = self.read("result.json")
        self.assertEqual((result["state"], result["exit_code"]), ("passed", 0))
        self.assertEqual(result["toolchain"], {"rustc": None, "cargo": None, "blender": "4.5.18"})
        self.assertEqual(result["params"], manifest["params"])
        self.assertEqual(len(self.launcher.started), 3)
        argv, cwd, env = self.launcher.started[0]
        home = self.work / "_blender"
        self.assertEqual(argv, [str(home / "blender-4.5.18-test" / "blender"), "-b", "--factory-startup",
                                "-noaudio", "--python-exit-code", "3", "--python",
                                str(home / "decimate_glb.py"), "--", str(cwd / "source.glb"),
                                str(cwd), "models-rock", "percent", "25"])
        self.assertEqual(set(env), {"PATH", "HOME", "LANG", "TMPDIR"})
        # Nothing from the snapshot reaches a command line: a file is copied in as source.glb.
        self.assertFalse(any("tree (1)" in word for argv, _, _ in self.launcher.started
                             for word in argv))
        # The copied-in source and a stray file are not taken for results.
        self.assertEqual([a["name"] for a in result["artifacts"]],
                         ["models-rock.glb", "models-rock-2.glb", "tree-1.glb", "decimate.json"])
        self.assertEqual(self.artifact("tree-1.glb"), b"glTF small tree-1")
        report = json.loads(self.artifact("decimate.json"))
        self.assertEqual((report["task_id"], report["blender"], report["params"]),
                         (TASK, "4.5.18", {"percent": 25}))
        self.assertEqual(
            [(f["source"], f["name"], f["state"], f["output"], f["facts"]) for f in report["files"]],
            [("models-rock.GLB", "models-rock", "passed", "models-rock.glb", {"kept": {"uvs": True}}),
             ("models/rock.glb", "models-rock-2", "passed", "models-rock-2.glb", {"kept": {"uvs": True}}),
             ("tree (1).glb", "tree-1", "passed", "tree-1.glb", {"kept": {"uvs": True}})])
        self.assertIn(b"decimate 3/3: tree (1).glb", self.storage.objects[f"mp/tasks/{TASK}/log.txt"])
        self.assertEqual(list((self.work / "_tmp").iterdir()), [])

    def test_faces_reach_the_command_line_as_a_number(self):
        self.queue_decimate(files={"a.glb": b"glTF"}, faces=5000)
        self.runner.tick()
        self.assertEqual(self.launcher.started[0][0][-2:], ["faces", "5000"])

    def test_one_file_failing_fails_the_task_but_keeps_the_others(self):
        self.queue_decimate()
        self.launcher.blender_codes = {"models-rock-2": 3}
        self.runner.tick()
        result = self.read("result.json")
        self.assertEqual((result["state"], result["exit_code"]), ("failed", 3))
        self.assertEqual([a["name"] for a in result["artifacts"]],
                         ["models-rock.glb", "tree-1.glb", "decimate.json"])
        report = json.loads(self.artifact("decimate.json"))
        self.assertEqual([(f["state"], f["output"]) for f in report["files"]],
                         [("passed", "models-rock.glb"), ("failed", None), ("passed", "tree-1.glb")])

    def test_a_file_that_lost_something_fails_but_is_kept_to_look_at(self):
        self.queue_decimate()
        self.launcher.blender_codes = {"tree-1": 4}
        self.runner.tick()
        result = self.read("result.json")
        self.assertEqual((result["state"], result["exit_code"]), ("failed", 4))
        self.assertIn("tree-1.glb", [a["name"] for a in result["artifacts"]])
        entry = json.loads(self.artifact("decimate.json"))["files"][2]
        self.assertEqual((entry["state"], entry["output"], entry["facts"]),
                         ("failed", "tree-1.glb", {"kept": {"uvs": False}}))

    def test_timeout_covers_every_file(self):
        self.queue_decimate()
        self.storage.objects[f"mp/queue/{WORKER}/{TASK}.json"] = json.dumps(
            {**json.loads(self.storage.objects[f"mp/queue/{WORKER}/{TASK}.json"]), "timeout_s": 50}).encode()
        self.runner.tick()
        result = self.read("result.json")
        self.assertEqual((result["state"], result["exit_code"]), ("timed_out", None))
        self.assertTrue(self.launcher.processes[2].terminated)

    def test_no_glb_is_refused(self):
        self.queue_decimate(files={"notes.txt": b"x"})
        self.refused("no .glb file")

    def test_a_decimate_script_off_its_pin_is_not_run(self):
        self.queue_decimate()
        self.storage.objects["mp/runner/decimate_glb.py"] += b"\nimport os\n"
        self.runner.tick()
        self.assertEqual(self.read("result.json")["state"], "failed")
        self.assertEqual(self.launcher.started, [])
        self.assertIn(b"decimate_glb.py in the bucket does not match",
                      self.storage.objects[f"mp/tasks/{TASK}/log.txt"])
        self.assertFalse((self.work / "_blender" / "decimate_glb.py").exists())

    def test_a_missing_script_fails_the_task_and_leaves_render_alone(self):
        # A bucket updated with the runner but not the new script: only this recipe fails.
        self.queue(archive=snapshot(GLBS), recipe="decimate-glb", params={"faces": 5000})
        self.runner.tick()
        self.assertEqual(self.read("result.json")["state"], "failed")
        self.assertIn(b"decimate_glb.py is not in the bucket",
                      self.storage.objects[f"mp/tasks/{TASK}/log.txt"])


class DecimateScriptCase(unittest.TestCase):
    """The parts of decimate_glb.py that need no Blender, read from its source."""

    def functions(self, *names):
        import ast
        tree = ast.parse(DECIMATE.read_text(encoding="utf-8"))
        wanted = [node for node in tree.body
                  if isinstance(node, ast.FunctionDef) and node.name in names]
        self.assertEqual(len(wanted), len(names))
        scope = {"math": __import__("math"), "JOINT_MOVE": 1e-4, "JOINT_TURN": 0.1}
        exec(compile(ast.Module(wanted, []), str(DECIMATE), "exec"), scope)
        return [scope[name] for name in names]

    def test_the_target_never_exceeds_the_file(self):
        target, = self.functions("target_triangles")
        self.assertEqual(target("faces", 5000, 49167), 5000)
        self.assertEqual(target("faces", 5000, 1200), 1200)
        self.assertEqual(target("percent", 20, 49167), 9834)
        self.assertEqual(target("percent", 1, 10), 1)
        self.assertEqual(target("percent", 99, 100), 99)

    def test_what_counts_as_kept(self):
        kept, = self.functions("kept")
        before = {"meshes": 1, "meshes_with_uvs": 1, "materials": 1, "textured_materials": 1,
                  "images": 2, "image_pixels": [16, 16], "joints": 26, "skinned_meshes": 1,
                  "unweighted_vertices": 0, "animations": 0}
        still = {"moved": 0.0, "turned_degrees": 0.0}
        self.assertTrue(all(kept(before, dict(before), still).values()))
        losses = [("uvs", {"meshes_with_uvs": 0}, still), ("materials", {"textured_materials": 0}, still),
                  ("images", {"image_pixels": [16, 4]}, still), ("joints", {"joints": 25}, still),
                  ("joints", {}, None), ("joints", {}, {"moved": 0.01, "turned_degrees": 0.0}),
                  ("joints", {}, {"moved": 0.0, "turned_degrees": 5.0}),
                  ("skin", {"unweighted_vertices": 3}, still), ("skin", {"skinned_meshes": 0}, still)]
        for lost, change, joints in losses:
            found = kept(before, {**before, **change}, joints)
            self.assertEqual([key for key, ok in found.items() if not ok], [lost], msg=change)
        # A file with no rig and no texture has nothing of the kind to lose.
        bare = {**before, "meshes_with_uvs": 0, "materials": 0, "textured_materials": 0, "images": 0,
                "image_pixels": [], "joints": 0, "skinned_meshes": 0}
        self.assertTrue(all(kept(bare, dict(bare), still).values()))


class EnsureBlenderCase(unittest.TestCase):
    """Blender is installed by the runner, one folder per version, whole or not at all."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name) / "_blender"
        self.good = b"blender archive"
        self.fetched, self.notes = [], []

    def unpack(self, archive, dest, version="5.3.0"):
        self.assertEqual(Path(archive).read_bytes(), self.good)
        folder = Path(dest) / f"blender-{version}-linux-x64"
        (folder / "lib").mkdir(parents=True)
        (folder / "blender").write_bytes(b"elf")
        (folder / "lib" / "libx.so").write_bytes(b"so")

    def pins(self, **versions):
        return patch.dict(runner.BLENDER_VERSIONS, versions)

    def test_fetched_checked_unpacked_once(self):
        def fetch(url, path):
            self.fetched.append(url)
            if len(self.fetched) == 1:
                return False                        # the first host refuses
            Path(path).write_bytes(b"tampered" if len(self.fetched) == 2 else self.good)
            return True

        with self.pins(**{"5.3.0": sha(self.good)}):
            binary = runner.ensure_blender(self.home, fetch, self.unpack, self.notes.append, "5.3.0")
            self.assertEqual(self.fetched, list(runner.blender_urls("5.3.0")))
            self.assertEqual(binary, self.home / "blender-5.3.0-linux-x64" / "blender")
            self.assertTrue(binary.is_file())
            self.assertEqual(runner.ensure_blender(self.home, fetch, self.unpack, self.notes.append, "5.3.0"),
                             binary)
            self.assertEqual(len(self.fetched), 3)       # the second call fetched nothing
        # Nothing but the version's folder and its marker is left beside it.
        self.assertEqual(sorted(p.name for p in self.home.iterdir()),
                         [".blender-5.3.0.ok", "blender-5.3.0-linux-x64"])

    def test_each_version_has_its_own_folder_and_the_default_is_untouched(self):
        old = self.home / "blender-4.5.18-linux-x64"
        old.mkdir(parents=True)
        (old / "blender").write_bytes(b"old elf")
        (self.home / ".blender-4.5.18.ok").write_text(runner.BLENDER_VERSIONS["4.5.18"])
        never = lambda url, path: self.fail("an installed version is not fetched again")
        self.assertEqual(runner.ensure_blender(self.home, never, self.unpack, self.notes.append), old / "blender")
        with self.pins(**{"5.3.0": sha(self.good)}):
            fetch = lambda url, path: Path(path).write_bytes(self.good) > 0
            new = runner.ensure_blender(self.home, fetch, self.unpack, self.notes.append, "5.3.0")
        self.assertNotEqual(new.parent, old)
        self.assertEqual((old / "blender").read_bytes(), b"old elf")

    def test_a_checksum_mismatch_leaves_nothing(self):
        unpacked = []
        fetch = lambda url, path: Path(path).write_bytes(b"not what was pinned") > 0
        with self.assertRaisesRegex(runner.RenderSetupError, "pinned SHA-256"):
            runner.ensure_blender(self.home, fetch, lambda a, d: unpacked.append(a), self.notes.append, "5.3.0")
        self.assertEqual(unpacked, [], "a wrong archive is never unpacked")
        self.assertEqual(list(self.home.iterdir()), [], "no archive, no folder, no marker")
        self.assertEqual(len(self.notes), 2 * len(runner.BLENDER_HOSTS))

    def test_a_failed_unpack_leaves_nothing(self):
        def broken(archive, dest):
            (Path(dest) / "blender-5.3.0-linux-x64").mkdir()
            (Path(dest) / "blender-5.3.0-linux-x64" / "half").write_bytes(b"x")
            raise runner.RenderSetupError("the Blender archive could not be unpacked")

        with self.pins(**{"5.3.0": sha(self.good)}):
            fetch = lambda url, path: Path(path).write_bytes(self.good) > 0
            with self.assertRaises(runner.RenderSetupError):
                runner.ensure_blender(self.home, fetch, broken, self.notes.append, "5.3.0")
            self.assertEqual(list(self.home.iterdir()), [])
            # An archive without the executable is refused the same way.
            with self.assertRaisesRegex(runner.RenderSetupError, "expected executable"):
                runner.ensure_blender(self.home, fetch, lambda a, d: None, self.notes.append, "5.3.0")
            self.assertEqual(list(self.home.iterdir()), [])

    def test_an_unknown_version_is_refused_without_a_download(self):
        never = lambda url, path: self.fail("nothing is fetched for an unknown version")
        with self.assertRaisesRegex(runner.RenderSetupError, "not a version this runner knows"):
            runner.ensure_blender(self.home, never, self.unpack, self.notes.append, "9.9.9")

    def test_the_install_is_sealed_against_the_command_user(self):
        """Folders 0755 and files without group or other write: the command user, who is not
        the runner and is not in its group, can read and run Blender but change nothing."""
        modes = {}
        real_chmod = os.chmod

        def chmod(path, mode):
            modes[Path(path)] = mode
            real_chmod(path, mode)

        with self.pins(**{"5.3.0": sha(self.good)}), patch.object(runner.os, "chmod", chmod):
            fetch = lambda url, path: Path(path).write_bytes(self.good) > 0
            binary = runner.ensure_blender(self.home, fetch, self.unpack, self.notes.append, "5.3.0")
        folder = binary.parent
        self.assertEqual(modes[self.home], 0o755)
        self.assertEqual(modes[self.home / ".blender-5.3.0.ok"], 0o644)
        sealed = {path.name: mode for path, mode in modes.items() if folder.name in path.parts}
        self.assertEqual(sorted(sealed), ["blender", "blender-5.3.0-linux-x64", "lib", "libx.so"])
        for name in ("blender-5.3.0-linux-x64", "lib"):
            self.assertEqual(sealed[name], 0o755, f"{name}: others may enter and list, not write")
        for name in ("blender", "libx.so"):
            self.assertEqual(sealed[name] & 0o022, 0, f"{name} must not be writable by group or others")
        if os.name == "posix":
            for path in [folder, *folder.rglob("*")]:
                self.assertEqual(path.stat().st_mode & 0o022, 0, path)

    def test_the_seal_takes_group_write_away_from_what_the_archive_gave(self):
        if os.name != "posix":
            self.skipTest("file modes are POSIX")
        root = self.home / "x"
        (root / "sub").mkdir(parents=True)
        (root / "sub" / "tool").write_bytes(b"#!")
        os.chmod(root / "sub" / "tool", 0o777)
        os.chmod(root / "sub", 0o777)
        runner.seal(root)
        self.assertEqual(os.stat(root / "sub" / "tool").st_mode & 0o777, 0o755)
        self.assertEqual(os.stat(root / "sub").st_mode & 0o777, 0o755)

    def test_the_table_pins_every_version_and_the_urls_follow_the_series(self):
        self.assertIn(runner.BLENDER_DEFAULT, runner.BLENDER_VERSIONS)
        self.assertEqual(runner.BLENDER_DEFAULT, "4.5.18", "callers that name no version keep 4.5.18")
        self.assertEqual(runner.BLENDER_VERSIONS["5.3.0"],
                         "dacb8264197a3f7fda6001285a5a506fc97ee943881261c2c3bd63c882f22e05")
        for version, pin in runner.BLENDER_VERSIONS.items():
            self.assertRegex(version, r"^[0-9]+\.[0-9]+\.[0-9]+$")
            self.assertRegex(pin, r"^[0-9a-f]{64}$")
        self.assertEqual(runner.blender_urls("5.3.0")[1],
                         "https://ftp.nluug.nl/pub/graphics/blender/release/Blender5.3/blender-5.3.0-linux-x64.tar.xz")
        self.assertTrue(runner.blender_urls("4.5.18")[0].startswith("https://download.blender.org/release/Blender4.5/"))
        # modelpnt reads the table from this file, one entry a line: keep that shape.
        text = Path(runner.__file__).read_text(encoding="utf-8")
        block = text[text.index("BLENDER_VERSIONS = {"):]
        block = block[:block.index("}")]
        self.assertEqual(len([line for line in block.splitlines()[1:] if line.strip()]), len(runner.BLENDER_VERSIONS))


class SyncTreeCase(unittest.TestCase):
    def test_only_what_differs_is_touched(self):
        import os
        with tempfile.TemporaryDirectory() as folder:
            old, fresh = Path(folder, "src"), Path(folder, "src.new")
            for root in (old, fresh):
                (root / "crates").mkdir(parents=True)
            (old / "crates" / "same.rs").write_text("fn a() {}")
            (old / "crates" / "edited.rs").write_text("fn b() {}")
            (old / "gone").mkdir()
            (old / "gone" / "removed.rs").write_text("fn x() {}")
            for path in (old / "crates" / "same.rs", old / "crates" / "edited.rs", old / "crates"):
                os.utime(path, ns=(10**18, 10**18))
            (fresh / "crates" / "same.rs").write_text("fn a() {}")
            (fresh / "crates" / "edited.rs").write_text("fn c() {}")
            self.assertEqual(runner.sync_tree(fresh, old), (1, 1))
            self.assertEqual((old / "crates" / "same.rs").stat().st_mtime_ns, 10**18)
            self.assertEqual((old / "crates").stat().st_mtime_ns, 10**18)
            self.assertEqual((old / "crates" / "edited.rs").read_text(), "fn c() {}")
            self.assertNotEqual((old / "crates" / "edited.rs").stat().st_mtime_ns, 10**18)
            self.assertFalse((old / "gone").exists())

    def test_a_first_unpack_copies_everything(self):
        with tempfile.TemporaryDirectory() as folder:
            fresh, dest = Path(folder, "src.new"), Path(folder, "src")
            (fresh / "a").mkdir(parents=True)
            (fresh / "a" / "x.rs").write_text("fn a() {}")
            self.assertEqual(runner.sync_tree(fresh, dest), (1, 0))
            self.assertEqual((dest / "a" / "x.rs").read_text(), "fn a() {}")


def sha(data):
    return hashlib.sha256(data).hexdigest()


class CommandCase(RunnerCase):
    """run-command on an exec host: a synced tree, a command line, output folders back."""

    def exec_host(self):
        """These tests' runner is an exec host; the inherited ones run on a plain worker."""
        self.config = runner.Config("demo-bucket", WORKER, "mp", 900, self.work, "exec-host")
        self.runner = runner.Runner(self.config, self.storage, self.launcher, self.clock, self.host)

    def sync(self, files, executable=(), files_at=None):
        """Store files and their tree as modelpnt's sync does; returns the tree's hash. The files
        go under the prefix, or at the top of the bucket with files_at "bucket"."""
        entries = []
        folder = "sync/files" if files_at == "bucket" else "mp/sync/files"
        for path, body in sorted(files.items()):
            self.storage.objects[f"{folder}/{sha(body)}"] = body
            entries.append([path, sha(body), len(body), path in executable])
        tree = json.dumps({"protocol": 1, "files": entries}).encode()
        self.storage.objects[f"mp/sync/trees/{sha(tree)}.json"] = tree
        return sha(tree)

    def queue_command(self, files, command=("cargo", "build", "--release"), outputs=(), task_id=TASK,
                      executable=(), blender=None, files_at=None):
        digest = self.sync(files, executable, files_at)
        if not self.config.exec_host and task_id == TASK:
            self.exec_host()
        params = {"command": list(command), "outputs": list(outputs)}
        if blender is not None:
            params["blender"] = blender
        manifest = {"protocol": 1, "task_id": task_id, "workspace": "my-game", "recipe": "run-command",
                    "source_sha256": digest, "params": params,
                    "timeout_s": 600, "submitted_at": "2026-12-18T20:15:00Z", "owner": "mcp:claude-code"}
        if files_at is not None:
            manifest["files_at"] = files_at
        self.storage.objects[f"mp/queue/{WORKER}/{task_id}.json"] = json.dumps(manifest).encode()
        return manifest

    def tree(self):
        return self.work / "my-game" / "tree"

    def test_a_command_runs_in_the_synced_tree_without_a_shell(self):
        self.queue_command({"Cargo.toml": b"[workspace]\n", "tools/run.sh": b"#!/bin/sh\n"},
                           command=["blender", "-b", "--python-expr", "print(1); import os"],
                           executable={"tools/run.sh"})
        self.assertFalse(self.runner.tick())
        argv, cwd, env = self.launcher.started[0]
        self.assertEqual(argv, ["blender", "-b", "--python-expr", "print(1); import os"])
        self.assertEqual(cwd, self.tree())
        self.assertEqual((cwd / "Cargo.toml").read_bytes(), b"[workspace]\n")
        self.assertEqual(os.stat(cwd / "tools" / "run.sh").st_mode & 0o111 != 0, os.name != "nt")
        self.assertEqual(env["VK_ICD_FILENAMES"], runner.LAVAPIPE_ICD)
        self.assertEqual(env["CARGO_TARGET_DIR"], str(self.work / "my-game" / "target"))
        self.assertEqual(env["MODELPNT_TASK_ID"], TASK)
        self.assertTrue(env["PATH"].startswith(str(self.work / "_blender" / "blender-4.5.18-test")))
        result = self.read("result.json")
        self.assertEqual((result["state"], result["exit_code"]), ("passed", 0))
        self.assertEqual(result["toolchain"]["blender"], runner.BLENDER_DEFAULT)
        self.assertIn(b"synced tree: 2 files written, 0 deleted", self.storage.objects[f"mp/tasks/{TASK}/log.txt"])

    # Blender versions: the default unless one is named; a named one is installed, used, recorded.

    def test_without_a_version_the_default_is_offered_as_before(self):
        self.queue_command({"a.txt": b"a"}, command=["blender", "-b"], outputs=["out"])
        self.launcher.writes = {"out/a.glb": b"glb"}
        self.runner.tick()
        self.assertEqual(self.host.blenders, ["4.5.18"])
        _, _, env = self.launcher.started[0]
        self.assertNotIn("BLENDER", env, "a caller that names no version sees the environment it always had")
        self.assertTrue(env["PATH"].startswith(str(self.work / "_blender" / "blender-4.5.18-test")))
        self.assertEqual(self.read("result.json")["toolchain"]["blender"], "4.5.18")
        listing = json.loads(self.storage.objects[f"mp/tasks/{TASK}/artifacts/outputs.json"])
        self.assertEqual((listing["platform"], listing["blender"]), ("linux-x86_64", "4.5.18"))

    def test_a_named_version_is_installed_used_and_recorded(self):
        self.queue_command({"a.txt": b"a"}, command=["blender", "-b"], outputs=["out"], blender="5.3.0")
        self.launcher.writes = {"out/a.glb": b"glb"}
        self.runner.tick()
        result = self.read("result.json")
        self.assertEqual((result["state"], result["params"]["blender"]), ("passed", "5.3.0"))
        self.assertEqual(self.host.blenders, ["5.3.0"])
        _, _, env = self.launcher.started[0]
        binary = self.work / "_blender" / "blender-5.3.0-test" / "blender"
        self.assertEqual(env["BLENDER"], str(binary))
        self.assertTrue(env["PATH"].startswith(str(binary.parent) + os.pathsep))
        self.assertNotIn("4.5.18", env["PATH"])
        self.assertEqual(result["toolchain"]["blender"], "5.3.0")
        listing = json.loads(self.storage.objects[f"mp/tasks/{TASK}/artifacts/outputs.json"])
        self.assertEqual((listing["platform"], listing["blender"]), ("linux-x86_64", "5.3.0"))
        self.assertIn(b"Blender 5.3.0 is on PATH", self.storage.objects[f"mp/tasks/{TASK}/log.txt"])
        # The install is the runner's own step: nothing about it went through the command user.
        wrapped = [argv for argv in self.launcher.raw if argv[:3] == ["sudo", "-n", runner.RUN_AS_COMMAND_USER]]
        self.assertFalse(any("tar" in argv or "curl" in argv for argv in wrapped))

    def test_an_unknown_version_is_refused(self):
        self.queue_command({"a.txt": b"a"}, blender="9.9.9")
        result = self.refused("param blender must be a Blender version this runner knows: 4.5.18, 5.3.0")
        self.assertEqual(self.host.blenders, [])
        for bad in (5, "", "5.3", "latest"):
            with self.assertRaises(runner.Refusal):
                runner.validate_command({"command": ["x"], "blender": bad})
        self.assertIsNone(result["exit_code"])

    def test_a_named_version_that_cannot_be_installed_refuses_the_run(self):
        self.host.broken_blenders = {"5.3.0"}
        self.queue_command({"a.txt": b"a"}, blender="5.3.0")
        self.refused("Blender 5.3.0 could not be installed: .*pinned SHA-256")
        # Without a version named, a missing Blender only takes Blender off PATH.
        self.host.broken_blenders = {"4.5.18"}
        later = "t-20261218T201600Z-3f9c2a1c"
        self.queue_command({"a.txt": b"a"}, task_id=later)
        self.runner.tick()
        result = self.read("result.json", later)
        self.assertEqual((result["state"], result["toolchain"]["blender"]), ("passed", None))

    def test_a_failing_command_is_failed_with_its_exit_code(self):
        self.queue_command({"a.txt": b"a"})
        self.launcher.code = 3
        self.runner.tick()
        result = self.read("result.json")
        self.assertEqual((result["state"], result["exit_code"]), ("failed", 3))

    def test_a_plain_worker_refuses_a_command(self):
        self.queue_command({"a.txt": b"a"})
        self.config.exec_host = False
        self.refused("only on a VM provisioned as an exec host")

    def test_the_profile_comes_from_instance_metadata_only(self):
        attributes = {"mp-bucket": "demo-bucket", "mp-worker": WORKER, "mp-profile": "exec-host"}
        self.assertTrue(runner.load_config({}, attributes.get).exec_host)
        # The environment cannot make a runner an exec host, and no metadata means not one.
        self.assertFalse(runner.load_config({"MP_PROFILE": "exec-host"},
                                            {"mp-bucket": "demo-bucket", "mp-worker": WORKER}.get).exec_host)
        self.assertFalse(runner.load_config({}, {"mp-bucket": "demo-bucket", "mp-worker": WORKER,
                                                 "mp-profile": None}.get).exec_host)

    def test_only_what_changed_is_written_and_what_was_removed_is_deleted(self):
        files = {"src/main.rs": b"fn main() {}", "src/lib.rs": b"pub fn a() {}", "gone.txt": b"x"}
        self.queue_command(files)
        self.runner.tick()
        tree = self.tree()
        (tree / "target-made.txt").write_bytes(b"a build made this")
        for name in ("src/main.rs", "src/lib.rs"):
            os.utime(tree / name, ns=(10 ** 18, 10 ** 18))
        later = "t-20261218T201600Z-3f9c2a1c"
        self.queue_command({"src/main.rs": b"fn main() { run() }", "src/lib.rs": b"pub fn a() {}"},
                           task_id=later)
        self.runner.tick()
        self.assertEqual((tree / "src" / "lib.rs").stat().st_mtime_ns, 10 ** 18, "unchanged: untouched")
        self.assertNotEqual((tree / "src" / "main.rs").stat().st_mtime_ns, 10 ** 18)
        self.assertEqual((tree / "src" / "main.rs").read_bytes(), b"fn main() { run() }")
        self.assertFalse((tree / "gone.txt").exists())
        self.assertTrue((tree / "target-made.txt").exists(), "a file the tree never held is left alone")
        self.assertIn(b"1 files written, 1 deleted", self.storage.objects[f"mp/tasks/{later}/log.txt"])
        # The record of what was applied lives beside the tree, not in it.
        self.assertTrue((self.work / "my-game" / ".mp-tree.json").is_file())
        self.assertFalse((self.work / "my-game" / ".mp-tree.dirty").exists())

    def test_after_a_crash_every_file_is_checked_by_hash(self):
        self.queue_command({"a.txt": b"one"})
        self.runner.tick()
        (self.tree() / "a.txt").write_bytes(b"two")     # same size, other bytes
        (self.work / "my-game" / ".mp-tree.dirty").touch()
        self.queue_command({"a.txt": b"one"}, task_id="t-20261218T201600Z-3f9c2a1c")
        self.runner.tick()
        self.assertEqual((self.tree() / "a.txt").read_bytes(), b"one")

    def test_a_missing_file_is_refused_in_words_modelpnt_recognises(self):
        self.queue_command({"a.txt": b"one"})
        del self.storage.objects[f"mp/sync/files/{sha(b'one')}"]
        result = self.refused("^" + runner.MISSING)
        self.assertIn("a.txt", result["refusal"])

    def test_an_unsafe_tree_is_refused(self):
        for bad in (["../x", sha(b"x"), 1, False], ["/etc/x", sha(b"x"), 1, False],
                    ["a\\b", sha(b"x"), 1, False], ["a", "ABC", 1, False], ["a", sha(b"x"), -1, False]):
            tree = json.dumps({"protocol": 1, "files": [bad]}).encode()
            with self.assertRaises(runner.Refusal):
                runner.parse_tree(tree, sha(tree))
        tree = json.dumps({"protocol": 1, "files": [["a", sha(b"x"), 1, False],
                                                    ["a/b", sha(b"x"), 1, False]]}).encode()
        with self.assertRaisesRegex(runner.Refusal, "both a file and a folder"):
            runner.parse_tree(tree, sha(tree))
        with self.assertRaisesRegex(runner.Refusal, "does not match"):
            runner.parse_tree(tree, "0" * 64)

    def test_command_params_are_checked(self):
        ok = runner.validate_command({"command": ["cargo", "build"], "outputs": ["captures/run-1"]})
        self.assertEqual(ok, {"command": ["cargo", "build"], "outputs": ["captures/run-1"]})
        for bad in ({"command": []}, {"command": "cargo build"}, {"command": ["-rf"]},
                    {"command": ["a\nb"]}, {"command": ["x"] * 65}, {"command": ["x"], "outputs": ["../up"]},
                    {"command": ["x"], "outputs": ["/abs"]}, {"command": ["x"], "outputs": ["c:/x"]}):
            with self.assertRaises(runner.Refusal):
                runner.validate_command(bad)
        with self.assertRaises(runner.Refusal):
            runner.validate_params("run-command", {"command": ["x"], "packages": ["game"]})

    def test_outputs_come_back_stored_once_and_stale_ones_are_cleared(self):
        self.queue_command({"Cargo.toml": b"[workspace]\n", "captures/keep.txt": b"synced"},
                           outputs=["captures"])
        stale = self.tree() / "captures" / "old.png"
        stale.parent.mkdir(parents=True)
        stale.write_bytes(b"from an earlier run")
        self.launcher.writes = {"captures/shot.png": b"png bytes", "captures/sub/frames.json": b"{}"}
        self.runner.tick()
        result = self.read("result.json")
        self.assertEqual([a["name"] for a in result["artifacts"]], ["outputs.json"])
        listing = json.loads(self.storage.objects[f"mp/tasks/{TASK}/artifacts/outputs.json"])
        self.assertEqual(listing["task_id"], TASK)
        self.assertFalse(listing["truncated"])
        names = [entry[0] for entry in listing["files"]]
        self.assertEqual(names, ["captures/keep.txt", "captures/shot.png", "captures/sub/frames.json"])
        self.assertFalse(stale.exists(), "an earlier run's output is not passed off as this run's")
        for path, digest, size in listing["files"]:
            self.assertEqual(len(self.storage.objects[f"mp/sync/files/{digest}"]), size)

    def test_a_cancel_before_the_start_runs_nothing(self):
        self.queue_command({"a.txt": b"a"})
        self.storage.objects[f"mp/tasks/{TASK}/cancel"] = b""
        self.runner.tick()
        self.assertEqual(self.launcher.started, [])
        self.assertEqual(self.read("result.json")["state"], "cancelled")

    def test_an_exec_host_polls_quickly_after_work_and_slowly_later(self):
        self.exec_host()
        start = self.clock.now()
        self.runner.idle_since = start
        self.runner.tick()
        self.assertEqual(self.clock.now() - start, runner.HOT_POLL_S)
        self.runner.idle_since = self.clock.now() - runner.HOT_FOR_S
        before = self.clock.now()
        self.runner.tick()
        self.assertEqual(self.clock.now() - before, runner.POLL_S)

    def test_the_heartbeat_offers_run_command_only_on_an_exec_host(self):
        self.exec_host()
        self.runner.heartbeat(force=True)
        beat = json.loads(self.storage.objects[f"mp/workers/{WORKER}/heartbeat.json"])
        self.assertIn("run-command", beat["recipes"])
        self.config.exec_host = False
        self.runner.heartbeat(force=True)
        beat = json.loads(self.storage.objects[f"mp/workers/{WORKER}/heartbeat.json"])
        self.assertNotIn("run-command", beat["recipes"])

    # A command runs as its own user: no metadata server, no runner files, nothing left over.

    def test_the_command_runs_as_the_command_user_with_only_its_own_environment(self):
        self.queue_command({"a.txt": b"a"}, command=["cargo", "build"])
        self.runner.tick()
        raw = next(argv for argv in self.launcher.raw if argv[-2:] == ["cargo", "build"])
        self.assertEqual(raw[:3], ["sudo", "-n", runner.RUN_AS_COMMAND_USER])
        _, _, env = self.launcher.started[0]
        own = self.work / "_cmd"
        self.assertEqual((env["HOME"], env["CARGO_HOME"], env["TMPDIR"]),
                         (str(own / "home"), str(own / "cargo"), str(own / "tmp")))
        self.assertNotIn("RUSTC_WRAPPER", env)
        # Every key the command sees is one the runner chose.
        self.assertEqual(set(env), {"PATH", "HOME", "LANG", "CARGO_HOME", "RUSTUP_HOME", "CARGO_TARGET_DIR",
                                    "CARGO_TERM_COLOR", "TMPDIR", "VK_ICD_FILENAMES", "MODELPNT_TASK_ID"})
        tree = self.tree()
        # The tree is the runner's before and after the sync and again after the command.
        self.assertEqual(self.host.calls, [("reclaim", tree), ("reclaim", tree),
                                           ("share", self.work / "my-game" / "target"), ("stop",), ("reclaim", tree)])

    def test_no_command_runs_where_its_user_can_reach_the_metadata_server(self):
        self.launcher.probe_code = 0
        self.queue_command({"a.txt": b"a"})
        result = self.refused("can reach the metadata server")
        self.assertIn("startup script", result["refusal"])
        # Looked at again for the next command, and still refused.
        self.queue_command({"a.txt": b"b"}, task_id="t-20261218T201600Z-3f9c2a1c")
        self.runner.tick()
        again = self.read("result.json", "t-20261218T201600Z-3f9c2a1c")
        self.assertIn("can reach the metadata server", again["refusal"])
        probes = [argv for argv in self.launcher.raw if "python3" in argv]
        self.assertEqual(len(probes), 2)
        self.assertEqual(self.launcher.started, [], "no command ran")

    def test_no_command_runs_where_its_user_cannot_look_up_names(self):
        """The firewall rule once blocked DNS too, as the metadata server is the resolver: every
        cargo call then failed to resolve its index. The runner now refuses that, naming DNS."""
        self.launcher.probe_code = runner.PROBE_NO_DNS
        self.queue_command({"a.txt": b"a"})
        result = self.refused("cannot look up names")
        self.assertIn("DNS", result["refusal"])
        self.assertEqual(self.launcher.started, [])
        # Once DNS works, the next command runs, and the check is not repeated after that.
        self.launcher.probe_code = runner.PROBE_READY
        later = "t-20261218T201600Z-3f9c2a1c"
        self.queue_command({"a.txt": b"b"}, task_id=later)
        self.runner.tick()
        self.assertEqual(self.read("result.json", later)["state"], "passed")
        self.queue_command({"a.txt": b"c"}, task_id="t-20261218T201700Z-3f9c2a1d")
        self.runner.tick()
        probes = [argv for argv in self.launcher.raw if "python3" in argv]
        self.assertEqual(len(probes), 2)

    def test_the_probe_needs_both_no_metadata_and_a_name_looked_up(self):
        """The probe itself, run here with the network replaced: exit 3 only when the metadata
        server refuses and a public name resolves in time."""
        def outcome(connects, resolves, dns_s=runner.PROBE_DNS_S):
            def connect(address, timeout):
                if not connects:
                    raise ConnectionRefusedError
                return io.BytesIO()
            def lookup(name, port, **kwargs):
                self.assertEqual(name, runner.PROBE_NAME)
                if resolves == "hangs":
                    time.sleep(1)
                if not resolves:
                    raise socket.gaierror("no name")
                return [("addr",)]
            with patch.object(socket, "create_connection", connect), patch.object(socket, "getaddrinfo", lookup):
                with self.assertRaises(SystemExit) as ended:
                    exec(compile(runner.command_probe(dns_s), "probe", "exec"), {"__name__": "__main__"})
            return ended.exception.code
        self.assertEqual(outcome(connects=False, resolves=True), runner.PROBE_READY)
        self.assertEqual(outcome(connects=False, resolves=False), runner.PROBE_NO_DNS)
        self.assertEqual(outcome(connects=False, resolves="hangs", dns_s=0.1), runner.PROBE_NO_DNS)
        self.assertEqual(outcome(connects=True, resolves=True), 0)

    def test_files_shared_across_hosts_are_read_and_written_at_the_top_of_the_bucket(self):
        """With files_at "bucket" the tree's files are read from sync/files at the top of the
        bucket, shared by every host, and outputs go there too; without it, under the prefix."""
        self.queue_command({"a.txt": b"shared"}, outputs=["captures"], files_at="bucket")
        self.launcher.writes = {"captures/shot.png": b"png bytes"}
        self.assertNotIn(f"mp/sync/files/{sha(b'shared')}", self.storage.objects)
        self.runner.tick()
        self.assertEqual(self.read("result.json")["state"], "passed")
        self.assertEqual((self.tree() / "a.txt").read_bytes(), b"shared")
        listing = json.loads(self.storage.objects[f"mp/tasks/{TASK}/artifacts/outputs.json"])
        self.assertEqual(listing["files_at"], "bucket")
        self.assertIn(f"sync/files/{sha(b'png bytes')}", self.storage.objects)
        self.assertNotIn(f"mp/sync/files/{sha(b'png bytes')}", self.storage.objects)
        # A file missing from there is refused in the words modelpnt recognises.
        later = "t-20261218T201600Z-3f9c2a1c"
        self.queue_command({"b.txt": b"gone"}, task_id=later, files_at="bucket")
        del self.storage.objects[f"sync/files/{sha(b'gone')}"]
        self.runner.tick()
        self.assertRegex(self.read("result.json", later)["refusal"], "^" + runner.MISSING)
        # Any other value is refused before anything is read.
        good = {"protocol": 1, "task_id": TASK, "workspace": "my-game", "recipe": "run-command",
                "source_sha256": "a" * 64, "params": {"command": ["x"]}, "timeout_s": 60}
        with self.assertRaisesRegex(runner.Refusal, "files_at"):
            runner.parse_manifest(json.dumps({**good, "files_at": "elsewhere"}).encode(), TASK)
        self.assertEqual(runner.parse_manifest(json.dumps(good).encode(), TASK)["files_at"], None)

    def test_a_stopped_command_leaves_nothing_running(self):
        self.queue_command({"a.txt": b"a"})
        self.launcher.seconds = 10_000      # past timeout_s
        self.runner.tick()
        self.assertEqual(self.read("result.json")["state"], "timed_out")
        self.assertTrue(self.launcher.processes[-1].terminated)
        self.assertEqual(self.host.calls[-2:], [("stop",), ("reclaim", self.tree())])

    def test_a_run_for_another_platform_is_refused_and_the_platform_is_recorded(self):
        self.queue_command({"a.txt": b"a"}, outputs=["out"])
        manifest = json.loads(self.storage.objects[f"mp/queue/{WORKER}/{TASK}.json"])
        manifest["params"]["platform"] = "windows-x86_64"
        self.storage.objects[f"mp/queue/{WORKER}/{TASK}.json"] = json.dumps(manifest).encode()
        self.refused("this host is linux-x86_64, and the run asked for windows-x86_64")
        later = "t-20261218T201600Z-3f9c2a1c"
        self.queue_command({"a.txt": b"a"}, outputs=["out"], task_id=later)
        manifest = json.loads(self.storage.objects[f"mp/queue/{WORKER}/{later}.json"])
        manifest["params"]["platform"] = "linux-x86_64"
        self.storage.objects[f"mp/queue/{WORKER}/{later}.json"] = json.dumps(manifest).encode()
        self.launcher.writes = {"out/a.glb": b"glb"}
        self.runner.tick()
        result = self.read("result.json", later)
        self.assertEqual(result["state"], "passed")
        self.assertEqual(result["toolchain"]["platform"], "linux-x86_64")
        listing = json.loads(self.storage.objects[f"mp/tasks/{later}/artifacts/outputs.json"])
        self.assertEqual(listing["platform"], "linux-x86_64")
        for bad in ("Windows", "x86_64", "linux x86", "a" * 41 + "-b", 7):
            with self.assertRaises(runner.Refusal):
                runner.validate_command({"command": ["x"], "platform": bad})
        with self.assertRaises(runner.Refusal):
            runner.validate_command({"command": ["FOO=bar"]})

    def test_the_platform_name_is_lowercase_system_and_machine(self):
        with patch.object(runner.platform, "system", lambda: "Linux"), \
                patch.object(runner.platform, "machine", lambda: "AMD64"):
            self.assertEqual(runner.host_platform(), "linux-x86_64")

    def test_tree_files_are_writable_by_the_command_users_group(self):
        self.assertEqual((self.runner.file_mode(False), self.runner.file_mode(True)), (0o644, 0o755))
        self.exec_host()
        self.assertEqual((self.runner.file_mode(False), self.runner.file_mode(True)), (0o664, 0o775))


STARTUP = Path(__file__).with_name("startup.sh").read_text(encoding="utf-8")


def section(start, end):
    """The text of startup.sh from the line starting `start` to the next starting `end`."""
    head = STARTUP.index(start)
    return STARTUP[head:STARTUP.index(end, head + len(start))]


class StartupCase(unittest.TestCase):
    """What startup.sh sets up for the command user, read as text: the parts a test can check
    without a VM. The rules themselves are tried where nft runs."""

    def test_the_metadata_server_is_blocked_for_the_command_user_only(self):
        rules = section("guard_rules()", "\n}\n")
        lines = [line.strip() for line in rules.splitlines() if "skuid" in line]
        # The metadata server is also the resolver: DNS to it goes through, nothing else does.
        self.assertEqual(lines, [
            "meta skuid $1 ip daddr 169.254.169.254 udp dport 53 accept",
            "meta skuid $1 ip daddr 169.254.169.254 tcp dport 53 accept",
            "meta skuid $1 ip daddr 169.254.169.254 reject",
            "meta skuid $1 ip6 daddr fd20:ce::254 udp dport 53 accept",
            "meta skuid $1 ip6 daddr fd20:ce::254 tcp dport 53 accept",
            "meta skuid $1 ip6 daddr fd20:ce::254 reject",
        ], "nothing else is blocked or let through, and no other user is touched")
        guard = section("# --- command user", "# --- service")
        # Loaded, then checked, at every boot, before the runner is started; a failure stops the script.
        self.assertIn('guard_rules "$(id -u mpcmd)" | nft -f -', guard)
        self.assertIn("nft list table inet mp_guard", guard)
        self.assertLess(STARTUP.index("guard_rules \"$(id -u mpcmd)\""),
                        STARTUP.index("systemctl restart mp-runner.service"))

    def test_the_command_user_cannot_read_the_runner_and_runs_nothing_else(self):
        self.assertIn('install -o root -g mp -m 0640 "$RUNNER_DIR/runner.py.new" "$RUNNER_DIR/runner.py"', STARTUP)
        self.assertIn('install -d -o root -g mp -m 0750 "$RUNNER_DIR"', STARTUP)
        guard = section("# --- command user", "# --- service")
        self.assertIn("--shell /usr/sbin/nologin", guard)
        self.assertIn("--reuid=mpcmd --regid=mpwork --clear-groups --no-new-privs", guard)
        self.assertIn('-- /usr/bin/env -i "$@"', guard)
        self.assertIn("mp ALL=(root) NOPASSWD: /usr/local/sbin/mp-run-command, "
                      "/usr/local/sbin/mp-command-stop, /usr/local/sbin/mp-work-reclaim", guard)
        self.assertIn("pkill -KILL -u mpcmd", guard)
        # The reclaim helper acts only under /work, and changes links themselves, never what they name.
        self.assertIn("chown -R -h -P mp:mpwork", guard)
        self.assertIn('/work/?*', guard)
        for name in (runner.RUN_AS_COMMAND_USER, runner.STOP_COMMAND_USER, runner.RECLAIM):
            self.assertIn(name, guard)
        self.assertIn(runner.COMMAND_USER, guard)
        self.assertIn(runner.COMMAND_GROUP, guard)

    def test_no_agent_or_credential_is_installed(self):
        lowered = STARTUP.lower()
        for word in ("opencode", "agy", "anthropic", "gemini", "claude", "api_key", "apikey"):
            self.assertNotIn(word, lowered)

    @unittest.skipUnless(sys.platform == "linux" and all(shutil.which(t) for t in ("nft", "unshare", "ip", "python3")),
                         "needs Linux with nft, unshare, ip and python3")
    def test_guard_rejects_only_the_guarded_uid(self):
        """In a private network namespace, where this user is uid 0 and nothing outside changes:
        the metadata addresses on a dummy interface with listeners, reached with no guard, with
        the guard for another uid, and with the guard for this one. Under its own guard the uid
        still reaches DNS (UDP and TCP port 53) and nothing else: HTTP on port 80 is refused."""
        rules = section("guard_rules()", "\n}\n") + "\n}\n"
        script = rules + GUARD_BEHAVIOUR
        done = subprocess.run(["unshare", "-Urn", "bash", "-c", script], capture_output=True, text=True,
                              timeout=120)
        everything = ["udp53 open", "tcp53 open", "tcp80 open", "tcp443 open"]
        dns_only = ["udp53 open", "tcp53 open", "tcp80 shut", "tcp443 shut"]
        self.assertEqual(done.stdout.splitlines(), (
            ["no guard"] + [f"v4 {t}" for t in everything] + [f"v6 {t}" for t in everything]
            + ["guard for another uid"] + [f"v4 {t}" for t in everything] + [f"v6 {t}" for t in everything]
            + ["guard for this uid"] + [f"v4 {t}" for t in dns_only] + [f"v6 {t}" for t in dns_only]),
            done.stderr)


# Each probe binds its client to another local address, so the listener's own answers (sent by
# the same uid) go there and not to the metadata address: only what the client sends is judged.
# A TCP probe is open when the connection is made; a UDP one when the listener gets the datagram.
GUARD_BEHAVIOUR = """
set -u
ip link set lo up
ip link add d0 type dummy
ip addr add 169.254.169.254/32 dev d0
ip addr add 10.9.9.9/32 dev d0
ip addr add fd20:ce::254/128 dev d0 nodad
ip addr add fd00::9/128 dev d0 nodad
ip link set d0 up
probes() {
  python3 -I - <<'PY'
import socket
for family, server, client, name in ((socket.AF_INET, "169.254.169.254", "10.9.9.9", "v4"),
                                     (socket.AF_INET6, "fd20:ce::254", "fd00::9", "v6")):
    for kind, port in (("udp", 53), ("tcp", 53), ("tcp", 80), ("tcp", 443)):
        stream = kind == "tcp"
        style = socket.SOCK_STREAM if stream else socket.SOCK_DGRAM
        listener, sender = socket.socket(family, style), socket.socket(family, style)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((server, port))
        sender.bind((client, 0))
        listener.settimeout(1)
        sender.settimeout(1)
        try:
            if stream:
                listener.listen(1)
                sender.connect((server, port))
            else:
                sender.sendto(b"hi", (server, port))
                listener.recv(16)
            print(f"{name} {kind}{port} open")
        except OSError:
            print(f"{name} {kind}{port} shut")
        finally:
            sender.close()
            listener.close()
PY
}
echo "no guard"
probes
guard_rules 4242 | nft -f -
echo "guard for another uid"
probes
nft delete table inet mp_guard
guard_rules 0 | nft -f -
echo "guard for this uid"
probes
"""

if __name__ == "__main__":
    unittest.main()

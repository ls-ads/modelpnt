"""python -B -m unittest discover -s recipes/batch_common

No network, no GPU, no process: every command is recorded by a stand-in.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import recipe_job  # noqa: E402
import trellis_env  # noqa: E402

NVCC = b"nvcc: NVIDIA (R) Cuda compiler driver\nCuda compilation tools, release 12.4, V12.4.131\nBuild cuda_12.4.r12.4\n"
PROBE = {"python": "3.10.19", "torch": "2.6.0+cu124", "cuda": "12.4", "torchvision": "0.21.0+cu124",
         "flash_attn": "2.7.3", "transformers": "4.57.3"}
PARTS = {"cuda_nvcc": "bin/nvcc", "cuda_cudart": "include/cuda_runtime.h", "cuda_cccl": "include/thrust/version.h"}


def archive(top, files):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:xz") as tar:
        for name in files:
            member = tarfile.TarInfo(f"{top}/{name}")
            member.size = 1
            tar.addfile(member, io.BytesIO(b"x"))
    return data.getvalue()


ARCHIVES = {
    "cuda_nvcc": archive("cuda_nvcc-archive", ["bin/nvcc"]),
    "cuda_cudart": archive("cuda_cudart-archive", ["include/cuda_runtime.h", "lib/libcudart.so"]),
    "cuda_cccl": archive("cuda_cccl-archive", ["include/thrust/version.h"]),
}
WHEEL = b"a prebuilt wheel"


class World:
    """Stand-ins for the four ways the install reaches outside itself."""

    def __init__(self, uv="/usr/bin/uv", gcc=b"11.4.0\n", nvcc=NVCC, probe=PROBE, wheel=WHEEL):
        self.uv, self.gcc, self.nvcc, self.probe, self.wheel = uv, gcc, nvcc, probe, wheel
        self.calls, self.fetched, self.broken = [], [], None

    def call(self, command, **_):
        # What the command would have found in its environment.
        self.calls.append((list(command), os.environ.get("CUDA_HOME")))
        if "venv" in command:
            (Path(command[-1]) / "bin").mkdir(parents=True)
        if self.broken and any(self.broken in word for word in command):
            raise subprocess.CalledProcessError(1, command)

    def which(self, name):
        return self.uv if name == "uv" else None

    def fetch(self, url, target):
        self.fetched.append(url)
        name = next((key for key in ARCHIVES if f"/{key}/" in url), None)
        Path(target).write_bytes(ARCHIVES[name] if name else self.wheel)

    def output(self, command, **_):
        if command[0] == "/usr/local/cuda/bin/nvcc":
            raise FileNotFoundError(command[0])
        if command[0] == "gcc":
            return self.gcc
        if command[0].endswith("nvcc"):
            return self.nvcc
        if command[0] == "ninja":
            return b"1.13.2\n"
        if command[-1] == "--version":
            return b"uv 0.9.9\n"
        if command[-1] == trellis_env.BUILD_PROBE:
            return json.dumps({"setuptools": "75.8.0", "wheel": "0.45.1", "CC": "cc", "CXX": "c++",
                               "include": "/work/python/include/python3.10"}).encode()
        return b"a warning on the way\n" + json.dumps(self.probe).encode()

    def install(self, recipe, **more):
        return trellis_env.install(recipe, call=self.call, output=self.output, which=self.which,
                                   fetch=self.fetch, **more)

    def commands(self):
        return [command for command, _ in self.calls]


class TrellisEnvTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)
        patch = mock.patch.dict(os.environ)
        patch.start()
        self.addCleanup(patch.stop)
        os.environ.pop("CUDA_HOME", None)
        # A symbolic link needs a privilege on Windows that tests lack.
        link = mock.patch.object(Path, "symlink_to")
        link.start()
        self.addCleanup(link.stop)
        shipped = recipe_job.job(HERE.parent / "trellis2-512")["recipe"]
        # The shipped recipe, with the stand-in archives' own hashes.
        pins = dict(shipped["pins"])
        for name, data in ARCHIVES.items():
            pins[name + "_sha256"] = hashlib.sha256(data).hexdigest()
        pins["flash_attn_wheel_sha256"] = hashlib.sha256(WHEEL).hexdigest()
        self.shipped, self.recipe = shipped, dict(shipped, pins=pins)
        self.env_python = str(self.root / "env" / "bin" / "python")

    def test_the_shipped_pins_are_upstreams_environment_and_agree_with_each_other(self):
        for name in ("trellis2-512", "pixal3d"):
            pins = recipe_job.job(HERE.parent / name)["recipe"]["pins"]
            trellis_env.check_pins({"pins": pins})
            self.assertEqual((pins["python"], pins["torch"], pins["torchvision"], pins["cuda"], pins["flash_attn"]),
                             ("3.10", "2.6.0", "0.21.0", "12.4", "2.7.3"), name)
            self.assertEqual(pins["torch_index"], "https://download.pytorch.org/whl/cu124")
            self.assertTrue(pins["flash_attn_wheel"].startswith(
                "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.3/flash_attn-2.7.3+cu12torch2.6"))
            self.assertIn("-cp310-cp310-linux_x86_64.whl", pins["flash_attn_wheel"])
            # The hash a real run observed from the real download.
            self.assertEqual(pins["flash_attn_wheel_sha256"],
                             "64ba4ed4a8c4c9b79d8a0959ebe3ffd6f7ea707ae222dbebe6a864237ac0e475")
            self.assertEqual((pins["setuptools"], pins["wheel"]), ("75.8.0", "0.45.1"))
            for part in trellis_env.TOOLKIT_PINS:
                self.assertRegex(pins[part + "_sha256"], r"^[0-9a-f]{64}$")
                self.assertTrue(pins[part].startswith("https://developer.download.nvidia.com/compute/cuda/redist/"))
        # The same environment in both recipes, but for the utils3d MoGe-2
        # needs in pixal3d: a later commit of the same API.
        both = [recipe_job.job(HERE.parent / name)["recipe"]["pins"] for name in ("trellis2-512", "pixal3d")]
        for name in trellis_env.PLAIN_PINS + trellis_env.URL_PINS:
            if name != "utils3d":
                self.assertEqual(both[0][name], both[1][name], name)

    def test_pins_that_disagree_are_refused(self):
        def with_pin(**changed):
            return dict(self.recipe, pins=dict(self.recipe["pins"], **changed))

        for changed in (
            {"python": "3.11"}, {"torch": "2.7.0"}, {"flash_attn": "2.8.3"}, {"cuda": "13.0"},
            {"torch_index": "https://download.pytorch.org/whl/cu130"},
            {"torch_index": "http://download.pytorch.org/whl/cu124"},
            {"flash_attn_wheel": "https://example.com/x.whl; rm -rf /"},
            {"flash_attn_wheel_sha256": "abc"},
            {"cuda_nvcc_sha256": "UNVERIFIED: later"},
            {"cuda_nvcc": "https://developer.download.nvidia.com/x/cuda_nvcc-linux-x86_64-13.0.48-archive.tar.xz"},
            {"nvdiffrast": "UNVERIFIED: later"}, {"setuptools": "UNVERIFIED: newest"}, {"wheel": ">=0.45"},
        ):
            with self.assertRaises(ValueError, msg=changed):
                trellis_env.check_pins(with_pin(**changed))
        world = World()
        with self.assertRaises(ValueError):
            world.install(with_pin(python="3.13"))
        self.assertEqual(world.calls, [])

    def test_each_stage_runs_on_the_interpreter_it_belongs_to(self):
        for stage in ("gpu", "install"):
            self.assertEqual(trellis_env.python_for(stage), sys.executable)
        for stage in ("weights", "generate"):
            self.assertEqual(trellis_env.python_for(stage), self.env_python)
        # Reading a restored GLB on a runtime that built no environment.
        for stage in ("validate", "preview"):
            self.assertEqual(trellis_env.python_for(stage), sys.executable)
        Path(self.env_python).parent.mkdir(parents=True)
        Path(self.env_python).write_text("")
        for stage in ("validate", "preview"):
            self.assertEqual(trellis_env.python_for(stage), self.env_python)

    def test_with_uv_on_the_runtime_the_environment_is_built_in_the_runs_folder(self):
        world = World()
        facts = world.install(self.recipe)["environment"]
        commands = world.commands()
        self.assertEqual(commands[0], ["/usr/bin/uv", "venv", "--seed", "--python", "3.10", str(self.root / "env")])
        self.assertEqual(os.environ["UV_PYTHON_INSTALL_DIR"], str(self.root / "python"))
        self.assertEqual(os.environ["UV_PYTHON_PREFERENCE"], "only-managed")
        # Nothing is installed into the runtime's own Python.
        self.assertFalse([c for c in commands if c[0] == sys.executable])
        installs = [c for c in commands if c[1:4] == ["-m", "pip", "install"]]
        self.assertTrue(installs and all(c[0] == self.env_python for c in installs))
        # The build tools first, pinned: uv's seed is whatever is newest.
        self.assertEqual(installs[0][-3:], ["setuptools==75.8.0", "wheel==0.45.1", "ninja"])
        torch = installs[1]
        self.assertEqual(torch[-4:], ["--index-url", "https://download.pytorch.org/whl/cu124",
                                      "torch==2.6.0", "torchvision==0.21.0"])
        # Everything after torch is held to it.
        self.assertEqual((self.root / "env-constraints.txt").read_text(),
                         "torch==2.6.0\ntorchvision==0.21.0\nsetuptools==75.8.0\nwheel==0.45.1\n")
        self.assertTrue(all("-c" in c for c in installs))
        for command in installs[2:]:
            self.assertFalse([w for w in command if w in ("setuptools", "wheel", "ninja")], command)
        # The environment is used as an activated one, as upstream's is.
        self.assertEqual(os.environ["VIRTUAL_ENV"], str(self.root / "env"))
        self.assertIn(str(self.root / "env" / "bin"), os.environ["PATH"].split(os.pathsep)[:2])
        self.assertEqual((os.environ["CC"], os.environ["CXX"]), ("gcc", "g++"))
        self.assertEqual(facts["uv"], "uv 0.9.9")
        self.assertEqual(facts["interpreter"], self.env_python)
        self.assertTrue(any(c[:3] == ["git", "-C", "trellis"] and c[-1] == self.recipe["pins"]["code"] for c in commands))

    def test_without_uv_it_is_installed_beside_the_run_not_into_the_image(self):
        world = World(uv=None)
        world.install(self.recipe)
        commands = world.commands()
        target = str(self.root / "uv-tool")
        self.assertEqual(commands[0], [sys.executable, "-m", "pip", "install", "--no-input", "--target", target, "uv"])
        self.assertEqual(commands[1][:2], [str(self.root / "uv-tool" / "bin" / "uv"), "venv"])
        self.assertEqual(len([c for c in commands if c[0] == sys.executable]), 1)

    def test_flash_attn_is_the_prebuilt_wheel_by_url_and_never_built(self):
        world = World()
        facts = world.install(self.recipe)["environment"]
        url = self.recipe["pins"]["flash_attn_wheel"]
        self.assertEqual(world.fetched.count(url), 1)
        wheel = self.root / "wheels" / "flash_attn-2.7.3+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
        mentions = [c for c in world.commands() if any("flash" in word.lower() for word in c)]
        self.assertEqual(len(mentions), 1)
        self.assertEqual(mentions[0][0], self.env_python)
        self.assertEqual(mentions[0][-2:], ["--no-deps", str(wheel)])
        # No requirement by name anywhere: pip has nothing to build it from.
        for command in world.commands():
            self.assertFalse([w for w in command if w.replace("_", "-").startswith("flash-attn")], command)
        self.assertEqual(facts["flash_attn_wheel_sha256"], hashlib.sha256(WHEEL).hexdigest())
        self.assertTrue(facts["flash_attn_wheel_sha256_pinned"])
        # A recipe whose hash nobody has observed yet says what the run saw.
        unpinned = dict(self.recipe, pins=dict(self.recipe["pins"], flash_attn_wheel_sha256="UNVERIFIED: not yet"))
        facts = World(wheel=b"whatever arrived").install(unpinned)["environment"]
        self.assertEqual(facts["flash_attn_wheel_sha256"], hashlib.sha256(b"whatever arrived").hexdigest())
        self.assertFalse(facts["flash_attn_wheel_sha256_pinned"])

    def test_a_pinned_wheel_hash_is_enforced(self):
        def pinned(digest):
            return dict(self.recipe, pins=dict(self.recipe["pins"], flash_attn_wheel_sha256=digest))

        world = World()
        facts = world.install(pinned(hashlib.sha256(WHEEL).hexdigest()))["environment"]
        self.assertTrue(facts["flash_attn_wheel_sha256_pinned"])
        world = World(wheel=b"another file")
        with self.assertRaises(ValueError) as refused:
            world.install(pinned(hashlib.sha256(WHEEL).hexdigest()))
        self.assertIn("wrong SHA-256", str(refused.exception))
        self.assertFalse([c for c in world.commands() if "--no-deps" in c])
        self.assertEqual(list((self.root / "wheels").iterdir()), [])

    def test_the_native_extensions_compile_with_the_pinned_toolkit(self):
        world = World()
        facts = world.install(self.recipe)["environment"]
        cuda = self.root / "cuda"
        for part in ("bin/nvcc", "include/cuda_runtime.h", "include/thrust/version.h", "lib/libcudart.so"):
            self.assertTrue((cuda / part).is_file(), part)
        for name in trellis_env.TOOLKIT_PINS:
            self.assertIn(self.recipe["pins"][name], world.fetched)
        native = [(c, home) for c, home in world.calls if "--no-build-isolation" in c]
        self.assertEqual([c[-1].split("@")[0].rsplit("/", 1)[-1] for c, _ in native],
                         ["nvdiffrast.git", "nvdiffrec.git", "CuMesh.git", "FlexGEMM.git", "o-voxel"])
        self.assertTrue(all(home == str(cuda) for _, home in native))
        # Verbose, so the compiler's output reaches the log whatever happens.
        self.assertTrue(all(c[-3:-1] == ["-v", "--no-build-isolation"] for c, _ in native))
        self.assertEqual(facts["build"], {"ninja": "1.13.2", "setuptools": "75.8.0", "wheel": "0.45.1", "CC": "cc",
                                          "CXX": "c++", "include": "/work/python/include/python3.10"})
        broken = World()
        broken.broken = "nvdiffrast.git"
        with self.assertRaises(RuntimeError) as refused:
            broken.install(self.recipe)
        self.assertIn("nvdiffrast.git@v0.4.0 did not build", str(refused.exception))
        self.assertNotIn("\n", str(refused.exception))
        self.assertFalse([c for c in broken.commands() if any("nvdiffrec" in w for w in c)])
        self.assertTrue(os.environ["PATH"].startswith(str(cuda / "bin") + os.pathsep))
        self.assertIn("release 12.4", facts["nvcc"])
        self.assertEqual(facts["gcc"], "11.4.0")
        self.assertIn("not available", facts["image_nvcc"])

    def test_a_toolkit_that_cannot_work_stops_the_install_before_torch(self):
        cases = (
            (World(gcc=b"14.2.0\n"), "gcc 14.2.0 is newer"),
            (World(nvcc=b"Cuda compilation tools, release 13.0, V13.0.48\n"), "not usable"),
        )
        for world, reason in cases:
            with self.assertRaises(RuntimeError) as refused:
                world.install(self.recipe)
            self.assertIn(reason, str(refused.exception))
            self.assertNotIn("\n", str(refused.exception))
            self.assertFalse([c for c in world.commands() if "torch==2.6.0" in c])
        world = World()
        world.output = mock.Mock(side_effect=FileNotFoundError("gcc"))
        with self.assertRaises(RuntimeError) as refused:
            world.install(self.recipe)
        self.assertIn("no gcc", str(refused.exception))
        # An archive that is not NVIDIA's published one is refused.
        with self.assertRaises(ValueError):
            World().install(self.shipped)

    def test_the_versions_recorded_are_the_ones_measured_and_must_be_the_pinned_ones(self):
        facts = World().install(self.recipe)["environment"]
        for name, value in PROBE.items():
            self.assertEqual(facts[name], value)
        image = dict(PROBE, python="3.13.1", torch="2.14.1+cu130", cuda="13.0")
        with self.assertRaises(RuntimeError) as refused:
            World(probe=image).install(self.recipe)
        for word in ("python 3.13.1 (pinned 3.10)", "torch 2.14.1+cu130 (pinned 2.6.0)", "cuda 13.0 (pinned 12.4)"):
            self.assertIn(word, str(refused.exception))
        # 3.1 is not 3.10, and 2.6.01 is not 2.6.0.
        with self.assertRaises(RuntimeError):
            World(probe=dict(PROBE, python="3.1.9")).install(self.recipe)

    def test_every_stage_gets_the_one_attention_backend_both_paths_accept(self):
        os.environ["ATTN_BACKEND"] = "sdpa"
        trellis_env.activate()
        self.assertEqual((os.environ["ATTN_BACKEND"], os.environ["SPARSE_ATTN_BACKEND"]), ("flash_attn", "flash_attn"))
        self.assertNotIn("CUDA_HOME", os.environ)
        (self.root / "cuda" / "bin").mkdir(parents=True)
        trellis_env.activate()
        self.assertEqual(os.environ["CUDA_HOME"], str(self.root / "cuda"))


if __name__ == "__main__":
    unittest.main()

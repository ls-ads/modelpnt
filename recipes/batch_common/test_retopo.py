"""python -B -m unittest discover -s recipes/batch_common

No network, no GPU, no process: every command is recorded by a stand-in.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import pinned_env  # noqa: E402
import recipe_job  # noqa: E402
import retopo  # noqa: E402
from retopo_cases import Mesh, fake_trimesh  # noqa: E402

WHEEL = b"a prebuilt wheel"
REQUIREMENTS = "trimesh==4.2.3\nopen3d-python\nmesh2sdf==1.1.0\n"


class World:
    """Stand-ins for the ways the install reaches outside itself."""

    def __init__(self, probe, requirements=REQUIREMENTS):
        self.probe, self.requirements, self.calls, self.fetched, self.broken = probe, requirements, [], [], None

    def call(self, command, **_):
        self.calls.append(list(command))
        if "venv" in command:
            (Path(command[-1]) / "bin").mkdir(parents=True)
        if self.broken and any(self.broken in word for word in command):
            raise subprocess.CalledProcessError(1, command)
        if command[:3] == ["git", "-C", "upstream"] and "checkout" in command and self.requirements is not None:
            Path("upstream").mkdir(exist_ok=True)
            Path("upstream/requirements.txt").write_text(self.requirements)

    def fetch(self, url, target):
        self.fetched.append(url)
        Path(target).write_bytes(WHEEL)

    def output(self, command, **_):
        if command[0] == "gcc":
            return b"11.4.0\n"
        if command[0] == "ninja":
            return b"1.13.2\n"
        if command[-1] == "--version":
            return b"uv 0.9.9\n"
        if command[-1] == pinned_env.BUILD_PROBE:
            return json.dumps({"setuptools": "75.8.0", "wheel": "0.45.1"}).encode()
        return json.dumps(self.probe).encode()

    def install(self, recipe, **more):
        return retopo.install(recipe, "https://example.com/upstream.git", call=self.call, output=self.output,
                              which=lambda name: "/usr/bin/uv", fetch=self.fetch, **more)


class RetopoTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)
        patch = mock.patch.dict(os.environ)
        patch.start()
        self.addCleanup(patch.stop)
        self.old = recipe_job.job(HERE.parent / "meshanything")["recipe"]
        self.bpt = recipe_job.job(HERE.parent / "bpt")["recipe"]
        self.env_python = str(self.root / "env" / "bin" / "python")

    def test_an_older_torch_and_its_flash_attn_wheel_are_built_in_the_runs_folder(self):
        probe = {"python": "3.10.19", "torch": "2.1.1+cu118", "cuda": "11.8", "torchvision": "0.16.1+cu118",
                 "flash_attn": "2.6.3", "trimesh": "4.2.3", "numpy": "1.26.4"}
        world = World(probe)
        facts = world.install(self.old, flash_attn=True, held=("numpy",))["environment"]
        self.assertEqual(world.calls[0], ["/usr/bin/uv", "venv", "--seed", "--python", "3.10", str(self.root / "env")])
        installs = [c for c in world.calls if c[1:4] == ["-m", "pip", "install"]]
        self.assertTrue(all(c[0] == self.env_python for c in installs))
        self.assertFalse([c for c in world.calls if c[0] == sys.executable])
        # The build tools first, pinned, then torch from its own index.
        self.assertEqual(installs[0][-3:], ["setuptools==75.8.0", "wheel==0.45.1", "ninja"])
        self.assertEqual(installs[1][-4:], ["--index-url", "https://download.pytorch.org/whl/cu118",
                                            "torch==2.1.1", "torchvision==0.16.1"])
        # Every install is held to torch and the build tools, and numpy to its pin.
        self.assertEqual((self.root / "env-constraints.txt").read_text(),
                         "torch==2.1.1\ntorchvision==0.16.1\nsetuptools==75.8.0\nwheel==0.45.1\nnumpy==1.26.4\n")
        self.assertTrue(all("-c" in c for c in installs))
        # Upstream's requirements verbosely, so a failed compile is in the
        # log, and with pip's build isolation, as upstream installs them.
        self.assertEqual(installs[2][-3:], ["-v", "-r", str(Path("upstream") / "requirements.txt")])
        self.assertNotIn("--no-build-isolation", installs[2])
        self.assertEqual(facts["build"], {"ninja": "1.13.2", "setuptools": "75.8.0", "wheel": "0.45.1"})
        # The environment is used as an activated one.
        self.assertEqual(os.environ["VIRTUAL_ENV"], str(self.root / "env"))
        self.assertEqual(os.environ["PATH"].split(os.pathsep)[0], str(self.root / "env" / "bin"))
        self.assertEqual((os.environ["CC"], os.environ["CXX"]), ("gcc", "g++"))
        self.assertTrue(any(c[-1] == self.old["pins"]["code"] and "fetch" in c for c in world.calls))
        # flash-attn: the pinned wheel by file, never a requirement by name.
        wheel = self.root / "wheels" / "flash_attn-2.6.3+cu118torch2.1cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
        self.assertEqual(world.fetched, [self.old["pins"]["flash_attn_wheel"]])
        self.assertEqual(installs[3][-2:], ["--no-deps", str(wheel)])
        self.assertEqual(facts["flash_attn_wheel_sha256"], hashlib.sha256(WHEEL).hexdigest())
        self.assertFalse(facts["flash_attn_wheel_sha256_pinned"])
        self.assertEqual((facts["torch"], facts["gcc"], facts["uv"]), ("2.1.1+cu118", "11.4.0", "uv 0.9.9"))
        self.assertEqual((facts["interpreter"], facts["requirements_skipped"]), (self.env_python, []))
        broken = World(probe)
        broken.broken = "requirements.txt"
        with self.assertRaises(RuntimeError) as refused:
            broken.install(self.old, flash_attn=True, held=("numpy",))
        self.assertIn("did not build", str(refused.exception))
        self.assertEqual(broken.fetched, [])
        # The Colab image's own versions are not the pinned ones.
        with self.assertRaises(RuntimeError) as refused:
            World(dict(probe, python="3.13.1", torch="2.14.1+cu130", cuda="13.0")).install(self.old, flash_attn=True)
        self.assertIn("torch 2.14.1+cu130 (pinned 2.1.1)", str(refused.exception))

    def test_a_recipe_without_flash_attn_fetches_no_wheel_and_can_leave_a_requirement_out(self):
        probe = {"python": "3.9.21", "torch": "2.1.2+cu121", "cuda": "12.1", "torchvision": "0.16.2+cu121",
                 "trimesh": "4.5.3", "numpy": "1.26.4"}
        world = World(probe)
        facts = world.install(self.bpt, flash_attn=False, skip=("open3d-python",))["environment"]
        self.assertEqual(world.fetched, [])
        self.assertFalse([c for c in world.calls if any("flash" in word for word in c)])
        self.assertNotIn("flash_attn_wheel_sha256", facts)
        kept = self.root / "requirements-kept.txt"
        self.assertEqual(kept.read_text(), "trimesh==4.2.3\nmesh2sdf==1.1.0\n")
        self.assertEqual(facts["requirements_skipped"], ["open3d-python"])
        self.assertIn(["-r", str(kept)], [c[-2:] for c in world.calls])
        # A requirements file that is not the one the recipe was written against.
        for changed in ("trimesh\n", None):
            with self.assertRaises(RuntimeError):
                World(probe, requirements=changed).install(self.bpt, flash_attn=False, skip=("open3d-python",))

    def test_pins_that_disagree_stop_the_install_before_anything_runs(self):
        def with_pin(**changed):
            return dict(self.old, pins=dict(self.old["pins"], **changed))

        for changed in ({"python": "3.11"}, {"torch": "2.2.0"}, {"cuda": "12.1"}, {"flash_attn": "2.7.3"},
                        {"torch_index": "https://download.pytorch.org/whl/cu121"},
                        {"flash_attn_wheel": "https://example.com/x.whl; rm -rf /"},
                        {"flash_attn_wheel_sha256": "abc"}, {"code": "main"}, {"numpy": "UNVERIFIED: later"}, {"setuptools": ">=75"}):
            world = World({})
            with self.assertRaises(ValueError, msg=changed):
                world.install(with_pin(**changed), flash_attn=True, held=("numpy",))
            self.assertEqual(world.calls, [], changed)
        # Both spellings of the CUDA build in a wheel's name are the pinned one's.
        self.assertEqual([name.split("+")[1][:5] for name in pinned_env.flash_wheels(self.old)], ["cu11t", "cu118"])

    def test_native_builds_find_the_cuda_headers_torchs_wheels_carry(self):
        packages = self.root / "env" / "lib" / "python3.10" / "site-packages" / "nvidia"
        (self.root / "env" / "bin").mkdir(parents=True)
        os.environ.pop("CPATH", None)
        os.environ["LIBRARY_PATH"] = "/already/there"
        pinned_env.activate()
        self.assertNotIn("CPATH", os.environ)
        # The folders appear when torch is installed: activated again, they are found.
        for part in ("cusparse/include", "cusparse/lib", "cublas/include"):
            (packages / part).mkdir(parents=True)
        calls = []
        pinned_env.build_native("some-extension", call=lambda command, **_: calls.append(
            (command, os.environ.get("CPATH"))))
        self.assertEqual(calls[0][1].split(os.pathsep),
                         [str(packages / "cublas" / "include"), str(packages / "cusparse" / "include")])
        self.assertEqual(calls[0][0][-3:], ["-v", "--no-build-isolation", "some-extension"])
        self.assertEqual(os.environ["LIBRARY_PATH"].split(os.pathsep),
                         [str(packages / "cusparse" / "lib"), str(packages.parents[3] / "cuda-link-names"),
                          "/already/there"])
        pinned_env.activate()
        self.assertEqual(len(os.environ["CPATH"].split(os.pathsep)), 2)

    def test_staged_files_are_checked_and_cached_under_the_id_upstream_asks_for(self):
        inputs = self.root / "inputs"
        (inputs / "w").mkdir(parents=True)
        (inputs / "w" / "model.pth").write_bytes(b"weights")
        (inputs / "w" / "config.json").write_bytes(b"{}")
        blob = hashlib.sha1(b"blob 2\0{}").hexdigest()
        recipe = {"fetch": [
            {"input": "w/model.pth", "repo": "Owner/Model", "revision": "a" * 40,
             "sha256": hashlib.sha256(b"weights").hexdigest(), "blob": None},
            {"input": "w/config.json", "repo": "google-bert/bert-base-uncased", "revision": "b" * 40,
             "sha256": None, "blob": blob},
        ]}
        layout = {"w/model.pth": ("Owner/model", "model.pth"), "w/config.json": ("bert-base-uncased", "config.json")}
        self.assertEqual(retopo.seed(recipe, inputs, layout),
                         {"cache": {"Owner/model": "a" * 40, "bert-base-uncased": "b" * 40}})
        hub = self.root / "hf" / "hub"
        self.assertEqual((hub / "models--Owner--model" / "snapshots" / ("a" * 40) / "model.pth").read_bytes(), b"weights")
        self.assertEqual((hub / "models--Owner--model" / "refs" / "main").read_text(), "a" * 40)
        self.assertTrue((hub / "models--bert-base-uncased" / "snapshots" / ("b" * 40) / "config.json").is_file())
        (inputs / "w" / "model.pth").write_bytes(b"other weights")
        with self.assertRaises(ValueError) as refused:
            retopo.seed(recipe, inputs, layout)
        self.assertIn("wrong SHA-256", str(refused.exception))
        with self.assertRaises(ValueError):
            retopo.seed({"fetch": recipe["fetch"][:1]}, inputs, layout)
        for asked in ("../x", "a/b/c", ""):
            with self.assertRaises(ValueError):
                retopo.cache_folder(asked, "a" * 40)

    def test_the_input_is_stripped_to_one_bare_mesh_and_the_output_put_back_over_it(self):
        dense = Mesh(9000, low=(10.0, 0.0, -1.0), high=(12.0, 1.0, 1.0))
        facts = retopo.bare_mesh("in.glb", self.root / "work" / "mesh.obj", fake_trimesh({".glb": dense}))
        self.assertEqual(facts, {"vertices": 9002, "faces": 9000, "bounds": [[10.0, 0.0, -1.0], [12.0, 1.0, 1.0]]})
        self.assertEqual((self.root / "work" / "mesh.obj").read_text(), "9000 faces")
        with self.assertRaises(ValueError):
            retopo.bare_mesh("in.glb", self.root / "x.obj", fake_trimesh({".glb": Mesh(0)}))
        self.assertEqual(retopo.placement([[-1.0, -0.5, -1.0], [1.0, 0.5, 1.0]], facts["bounds"]),
                         ([0.0, 0.0, 0.0], 1.0, [11.0, 0.5, 0.0]))
        with self.assertRaises(ValueError):
            retopo.placement([[0.0] * 3, [0.0] * 3], facts["bounds"])
        with self.assertRaises(RuntimeError):
            retopo.collect("made.obj", self.root / "r.glb", 800, True, facts["bounds"], True,
                           fake_trimesh({".obj": Mesh(0)}))
        self.assertEqual(retopo.face_limit(None, 800, True)["skipped"], "the geometry was not read")
        self.assertEqual(retopo.decimal({"params": {"t": "0.5"}}, "t", 0, 2), "0.5")
        for bad in ("", "-1", "2.5", "0.5; rm", "1e3"):
            with self.assertRaises(ValueError):
                retopo.decimal({"params": {"t": bad}}, "t", 0, 2)


if __name__ == "__main__":
    unittest.main()

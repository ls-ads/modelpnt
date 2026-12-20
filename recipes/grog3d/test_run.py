"""python -B -m unittest discover -s recipes/grog3d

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
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import batch  # noqa: E402
import grog3d_env  # noqa: E402
import pinned_env  # noqa: E402
import recipe_cases  # noqa: E402
import recipe_job  # noqa: E402
import run as recipe_run  # noqa: E402

NVCC = b"nvcc: NVIDIA (R) Cuda compiler driver\nCuda compilation tools, release 12.8, V12.8.93\n"
PROBE = {"python": "3.11.14", "torch": "2.8.0+cu128", "cuda": "12.8", "torchvision": "0.23.0+cu128",
         "xformers": "0.0.32.post2", "flash_attn": "2.8.2", "transformers": "4.57.1"}


def archive(top, files, mode="w:xz"):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode=mode) as tar:
        for name in files:
            member = tarfile.TarInfo(f"{top}/{name}")
            member.size = 1
            tar.addfile(member, io.BytesIO(b"x"))
    return data.getvalue()


ARCHIVES = {
    "cuda_nvcc": archive("cuda_nvcc-archive", ["bin/nvcc"]),
    "cuda_cudart": archive("cuda_cudart-archive", ["include/cuda_runtime.h", "lib/libcudart.so"]),
    "cuda_cccl": archive("cuda_cccl-archive", ["include/thrust/version.h"]),
    "eigen": archive("eigen-3.4.0", ["Eigen/Dense"], "w:gz"),
}


class World:
    """Stand-ins for the ways the install reaches outside itself."""

    def __init__(self, probe=PROBE, imports=b"nvdiffrast loaded\ngrog3d environment OK\n"):
        self.probe, self.imports = probe, imports
        self.calls, self.fetched, self.broken = [], [], None

    def call(self, command, **_):
        self.calls.append((list(command), dict(os.environ)))
        if "venv" in command:
            (Path(command[-1]) / "bin").mkdir(parents=True)
        if self.broken and any(self.broken in word for word in command):
            raise subprocess.CalledProcessError(1, command)

    def which(self, name):
        return "/usr/bin/uv" if name == "uv" else None

    def fetch(self, url, target):
        self.fetched.append(url)
        name = next(key for key in ARCHIVES if f"/{key}" in url)
        Path(target).write_bytes(ARCHIVES[name])

    def output(self, command, **_):
        if command[0] == "/usr/local/cuda/bin/nvcc":
            raise FileNotFoundError(command[0])
        if command[0] == "gcc":
            return b"13.3.0\n"
        if command[0].endswith("nvcc"):
            return NVCC
        if command[0] == "ninja":
            return b"1.13.0\n"
        if command[-1] == "--version":
            return b"uv 0.9.9\n"
        if command[-1] == pinned_env.BUILD_PROBE:
            return json.dumps({"setuptools": "80.9.0", "wheel": "0.45.1", "CC": "cc", "CXX": "c++",
                               "include": "/work/python/include/python3.11"}).encode()
        if command[-1] == grog3d_env.IMPORT_CHECK:
            return self.imports
        return json.dumps(self.probe).encode()

    def install(self, recipe):
        return grog3d_env.install(recipe, call=self.call, output=self.output, which=self.which, fetch=self.fetch)

    def commands(self):
        return [command for command, _ in self.calls]


class Grog3dTest(recipe_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ("Non-commercial research", "FAIR Noncommercial Research License", "nvdiffrast")
    GATED = []
    PRODUCES = "scene"
    CODE_PINNED = True

    def setUp(self):
        super().setUp()
        patch = mock.patch.object(os, "environ", {})
        patch.start()
        self.addCleanup(patch.stop)
        # load_job binds its default at import time. Use the test mapping.
        load = batch.stages.load_job
        reader = mock.patch.object(batch.stages, "load_job", lambda: load(os.environ))
        reader.start()
        self.addCleanup(reader.stop)

    def test_generate_uses_the_local_snapshot_even_from_the_checkout(self):
        run = mock.Mock(recipe=self.recipe)
        with mock.patch.object(grog3d_env, "activate"), mock.patch.object(recipe_run, "same_size"), \
                mock.patch.object(batch, "upstream_command", return_value={}) as launch:
            recipe_run.stage_generate(run, self.inputs)
        command = launch.call_args.args[1]
        snapshot = self.root / "hf/hub/models--facebook--grog3d/snapshots" / self.recipe["revision"]
        self.assertEqual(Path(command[command.index("--weights") + 1]), snapshot.resolve())
        self.assertEqual(command[1:3], [str((self.inputs / name).resolve()) for name in self.recipe["inputs"]])

    def test_the_command_is_upstreams_for_two_views_or_more(self):
        words = recipe_run.command(self.recipe, ["v0.png", "v1.png"], "made", "w")
        self.assertEqual(words, ["grog3d", "v0.png", "v1.png", "--out", "made", "--weights", "w", "--seed", "0",
                                 "--texture", "--bake-kernels", "trellis2-cuda"])
        plain = dict(self.recipe, params=dict(self.recipe["params"], texture="false", seed="7"))
        self.assertEqual(recipe_run.command(plain, ["a", "b", "c", "d"], "m", "w")[1:],
                         ["a", "b", "c", "d", "--out", "m", "--weights", "w", "--seed", "7"])
        with self.assertRaises(ValueError):
            recipe_run.command(dict(self.recipe, params=dict(self.recipe["params"], bake_kernels="x")), [], "m", "w")

    def test_the_views_are_the_inputs_in_order_and_at_least_two(self):
        self.assertEqual(recipe_run.views(self.recipe), ["view-0.png", "view-1.png"])
        four = dict(self.recipe, inputs=["view-2.png", "view-0.png", "view-3.png", "view-1.png"])
        self.assertEqual(recipe_run.views(four), ["view-0.png", "view-1.png", "view-2.png", "view-3.png"])
        for inputs in (["view-0.png"], ["view-0.png", "view-2.png"], ["view-1.png", "view-2.png"], []):
            with self.assertRaises(ValueError):
                recipe_run.views(dict(self.recipe, inputs=inputs))
        # A four-view recipe is a run of four views, nothing else changed.
        recipe_run.check(four)

    def test_the_gpu_is_a_48_gb_card_of_the_compiled_generation(self):
        def smi(line):
            return lambda command, **_: line

        found = grog3d_env.gpu(48, smi(b"NVIDIA A40, 46068, 8.6\n"))
        self.assertEqual(found, {"name": "NVIDIA A40", "total_vram_bytes": 46068 * 2**20,
                                 "compute_capability": "8.6"})
        grog3d_env.gpu(48, smi(b"NVIDIA L40S, 46068, 8.9\n"))
        # Colab's A100 is the reason the Colab path refuses.
        with self.assertRaises(RuntimeError) as refused:
            grog3d_env.gpu(48, smi(b"NVIDIA A100-SXM4-40GB, 40960, 8.0\n"))
        self.assertIn("needs 48 GB", str(refused.exception))
        with self.assertRaises(RuntimeError) as refused:
            grog3d_env.gpu(48, smi(b"NVIDIA H100 80GB HBM3, 81559, 9.0\n"))
        self.assertIn("compiled for CUDA compute capability 8.x", str(refused.exception))
        with self.assertRaises(RuntimeError):
            grog3d_env.gpu(48, mock.Mock(side_effect=FileNotFoundError("nvidia-smi")))

    def test_the_recipe_places_runs_on_the_cards_its_build_runs_on(self):
        text = (HERE / "recipe.ini").read_text(encoding="utf-8")
        self.assertIn("max_cuda_capability = 8.9", text)
        self.assertEqual(grog3d_env.GENERATION, 8)
        self.assertEqual(grog3d_env.FLASH_ATTN_CUDA_ARCHS, "80")
        self.assertTrue(all(arch.startswith("8.") for arch in grog3d_env.TORCH_CUDA_ARCH_LIST.split(";")))
        self.assertEqual(self.recipe["min_vram_gb"], 48)
        self.assertEqual(self.recipe["accelerators"], ["A100"])

    def test_upstreams_files_are_packed_by_name_and_a_missing_one_is_an_error(self):
        made = self.root / "made"
        (made / "single_texture").mkdir(parents=True)
        for name in (*recipe_run.WRITES, recipe_run.TEXTURED, "single_texture/piece.npz"):
            (made / name).write_bytes(b"x")
        names = recipe_run.expected(self.recipe)
        facts = recipe_run.pack(made, names, self.root / "scene.tar")
        self.assertEqual(sorted(facts["packed"]), sorted(names))
        with tarfile.open(self.root / "scene.tar") as packed:
            self.assertEqual(sorted(packed.getnames()), sorted(names))
        (made / recipe_run.TEXTURED).write_bytes(b"")
        with self.assertRaises(RuntimeError):
            recipe_run.pack(made, names, self.root / "empty.tar")
        (made / recipe_run.TEXTURED).unlink()
        with self.assertRaises(RuntimeError) as refused:
            recipe_run.pack(made, names, self.root / "again.tar")
        self.assertIn(recipe_run.TEXTURED, str(refused.exception))
        plain = dict(self.recipe, params=dict(self.recipe["params"], texture="false"))
        self.assertNotIn(recipe_run.TEXTURED, recipe_run.expected(plain))

    def test_the_weights_are_held_to_huggingfaces_digests(self):
        folder = self.root / "snapshot"
        folder.mkdir()
        (folder / "a.pt").write_bytes(b"right")
        digests = {"a.pt": hashlib.sha256(b"right").hexdigest()}
        self.assertEqual(recipe_run.check_weights(folder, digests), 1)
        (folder / "a.pt").write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            recipe_run.check_weights(folder, digests)
        self.assertEqual(self.recipe["revision"], recipe_run.WEIGHTS_REVISION)
        self.assertEqual(len(recipe_run.WEIGHTS), 9)
        with self.assertRaises(ValueError):
            recipe_run.check(dict(self.recipe, revision="b" * 40))

    def test_views_of_different_sizes_are_refused_before_the_model_loads(self):
        from PIL import Image

        paths = []
        for index, size in enumerate(((64, 48), (64, 48), (32, 32))):
            paths.append(self.root / f"view-{index}.png")
            Image.new("RGB", size).save(paths[-1])
        self.assertEqual(recipe_run.same_size(paths[:2]), [64, 48])
        with self.assertRaises(ValueError):
            recipe_run.same_size(paths)


class Grog3dEnvTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)
        patch = mock.patch.object(os, "environ", {})
        patch.start()
        self.addCleanup(patch.stop)
        # A symbolic link needs a privilege on Windows that tests lack.
        link = mock.patch.object(Path, "symlink_to")
        link.start()
        self.addCleanup(link.stop)
        self.shipped = recipe_job.job(HERE)["recipe"]
        pins = dict(self.shipped["pins"])
        for name, data in ARCHIVES.items():
            pins[name + "_sha256"] = hashlib.sha256(data).hexdigest()
        self.recipe = dict(self.shipped, pins=pins)
        self.env_python = str(self.root / "env" / "bin" / "python")

    def test_the_shipped_pins_are_upstreams_and_agree(self):
        pins = self.shipped["pins"]
        self.assertEqual((pins["python"], pins["torch"], pins["torchvision"], pins["cuda"]),
                         ("3.11", "2.8.0", "0.23.0", "12.8"))
        self.assertEqual((pins["xformers"], pins["transformers"], pins["flash_attn"]),
                         ("0.0.32.post2", "4.57.1", "2.8.2"))
        grog3d_env.check_pins(self.shipped)
        for name, value in (("cuda_nvcc_sha256", "UNVERIFIED: not read"), ("eigen_sha256", "UNVERIFIED: x"),
                            ("torch_index", "https://download.pytorch.org/whl/cu126"),
                            ("cuda_cccl", self.shipped["pins"]["cuda_cccl"].replace("12.8.90", "12.4.127")),
                            ("xformers", "UNVERIFIED: x")):
            with self.assertRaises(ValueError, msg=name):
                grog3d_env.check_pins(dict(self.shipped, pins=dict(pins, **{name: value})))

    def test_the_environment_is_built_as_upstreams_install_sh_builds_it(self):
        world = World()
        facts = world.install(self.recipe)["environment"]
        commands = world.commands()
        self.assertEqual(commands[0], ["/usr/bin/uv", "venv", "--seed", "--python", "3.11", str(self.root / "env")])
        self.assertFalse([c for c in commands if c[0] == sys.executable])
        installs = [c for c in commands if c[1:4] == ["-m", "pip", "install"]]
        self.assertTrue(installs and all(c[0] == self.env_python for c in installs))
        self.assertEqual(installs[1][-4:], ["--index-url", "https://download.pytorch.org/whl/cu128",
                                            "torch==2.8.0", "torchvision==0.23.0"])
        self.assertIn("xformers==0.0.32.post2", installs[2])
        self.assertIn("numpy<2", (self.root / "env-constraints.txt").read_text().splitlines())
        # flash-attn first and compiled, then the vendored packages, then grog3d.
        native = [c for c in commands if "--no-build-isolation" in c]
        self.assertEqual([c[-1] for c in native], [
            "flash-attn==2.8.2", "./upstream/third_party/vggt-omega", "./upstream/third_party/FlexGEMM",
            "./upstream/third_party/CuMesh", "./upstream/third_party/trellis2_cuda",
            "./upstream/third_party/nvdiffrast", "./upstream"])
        self.assertIn("-e", native[-1])
        self.assertIn("--no-deps", native[1])
        built = [env for command, env in world.calls if "--no-build-isolation" in command]
        for env in built:
            self.assertEqual(env["CUDA_HOME"], str(self.root / "cuda"))
            self.assertEqual(env["EIGEN_INCLUDE_DIR"], str(self.root / "eigen"))
            self.assertEqual(env["FLASH_ATTN_CUDA_ARCHS"], "80")
            self.assertEqual(env["TORCH_CUDA_ARCH_LIST"], "8.0;8.6;8.9")
            self.assertEqual(env["FLASH_ATTENTION_FORCE_BUILD"], "TRUE")
        self.assertTrue((self.root / "eigen" / "Eigen" / "Dense").is_file())
        self.assertTrue(any(c[:3] == ["git", "-C", "upstream"] and c[-1] == self.recipe["pins"]["code"]
                            for c in commands))
        for name, value in PROBE.items():
            self.assertEqual(facts[name], value)
        self.assertTrue(facts["import_check"].endswith("grog3d environment OK"))

    def test_a_failed_build_or_import_or_version_stops_the_install(self):
        world = World()
        world.broken = "CuMesh"
        with self.assertRaises(RuntimeError) as refused:
            world.install(self.recipe)
        self.assertIn("CuMesh did not build", str(refused.exception))
        self.assertFalse([c for c in world.commands() if "./upstream/third_party/trellis2_cuda" in c])
        with self.assertRaises(RuntimeError) as refused:
            World(imports=b"ImportError: libcudart.so.12\n").install(self.recipe)
        self.assertIn("does not import", str(refused.exception))
        with self.assertRaises(RuntimeError) as refused:
            World(probe=dict(PROBE, xformers="0.0.33")).install(self.recipe)
        self.assertIn("xformers 0.0.33", str(refused.exception))
        # The shipped archive digests are NVIDIA's: the stand-ins are not.
        with self.assertRaises(ValueError):
            World().install(self.shipped)

    def test_compile_jobs_fit_the_memory(self):
        gib = 2**30
        self.assertEqual(grog3d_env.compile_jobs(cpus=32, memory=64 * gib), 8)
        self.assertEqual(grog3d_env.compile_jobs(cpus=4, memory=256 * gib), 4)
        self.assertEqual(grog3d_env.compile_jobs(cpus=16, memory=4 * gib), 1)

    def test_compile_jobs_respect_a_smaller_container(self):
        with mock.patch.object(os, "sysconf", create=True, side_effect=[4096, 2**26]), \
                mock.patch.object(Path, "read_text", side_effect=[str(16 * 2**30), FileNotFoundError()]):
            self.assertEqual(grog3d_env.compile_jobs(cpus=32), 2)

    def test_stages_after_install_run_on_the_built_environment(self):
        self.assertIs(recipe_run.SCRIPT.python, pinned_env.python_for)
        self.assertEqual(pinned_env.python_for("install"), sys.executable)
        self.assertEqual(pinned_env.python_for("generate"), self.env_python)
        self.assertEqual(grog3d_env.command_path(), self.root / "env" / "bin" / "grog3d")
        self.assertEqual(recipe_run.needs(self.recipe)[0], "code")
        self.assertEqual(batch.waiting_pins(self.shipped, recipe_run.needs(self.shipped)), [])


if __name__ == "__main__":
    unittest.main()

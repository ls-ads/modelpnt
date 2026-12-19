"""python -B -m unittest discover -s recipes/batch_common"""
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import anim  # noqa: E402
import py_env  # noqa: E402

BVH = """HIERARCHY
ROOT Hips
{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Spine
  {
    OFFSET 0 1 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    End Site
    {
      OFFSET 0 1 0
    }
  }
}
MOTION
Frames: 2
Frame Time: 0.05
0 0 0 0 0 0 1 2 3
0 1 0 0 0 0 4 5 6
"""


def glb(document):
    body = json.dumps(document).encode()
    body += b" " * (-len(body) % 4)
    return struct.pack("<4sII", b"glTF", 2, 20 + len(body)) + struct.pack("<I4s", len(body), b"JSON") + body


class Folder(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def write(self, name, data):
        path = self.root / name
        path.write_bytes(data) if isinstance(data, bytes) else path.write_text(data, encoding="utf-8")
        return path


class PromptTest(Folder):
    def test_a_prompt_is_one_plain_line(self):
        self.assertEqual(anim.read_prompt(self.write("p.txt", "\n  A person waves.  \n\n")), "A person waves.")
        for text in ("", "one\ntwo\n", "walks#60", "x" * 401, "bell\x07"):
            with self.assertRaises(ValueError):
                anim.read_prompt(self.write("p.txt", text))
        with self.assertRaises(ValueError):
            anim.read_prompt(self.write("p.txt", b"\xff\xfe\x00"))


class RigTest(Folder):
    RIG = {"skins": [{"joints": [1, 2, 3]}], "accessors": [{"count": 8}, {"count": 8}],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "JOINTS_0": 0, "WEIGHTS_0": 1}}]}]}

    def test_a_rig_has_joints_and_a_mesh_weighted_to_them(self):
        report = anim.validate_rig(self.write("r.glb", glb(self.RIG)))
        self.assertEqual((report["rig"]["joints"], report["rig"]["weighted_vertices"]), (3, 8))

    def test_a_mesh_without_a_skin_or_without_weights_is_not_a_rig(self):
        static = {"meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}]}
        bones_only = dict(static, skins=[{"joints": [1]}])
        empty = dict(self.RIG, accessors=[{"count": 0}, {"count": 0}])
        for document, words in ((static, "no skin"), (bones_only, "nothing is skinned"), (empty, "empty")):
            with self.assertRaises(ValueError) as refused:
                anim.validate_rig(self.write("r.glb", glb(document)))
            self.assertIn(words, str(refused.exception))
        with self.assertRaises(ValueError):
            anim.validate_rig(self.write("r.glb", glb(self.RIG)[:-4]))


class MotionTest(Folder):
    def test_a_bvh_is_read_back_for_joints_frames_and_finite_values(self):
        motion = anim.validate_bvh(self.write("m.bvh", BVH))["motion"]
        self.assertEqual((motion["frames"], motion["joints"], motion["channels"]), (2, 2, 9))
        self.assertEqual(motion["frame_time_s"], 0.05)

    def test_a_bvh_that_lies_about_its_frames_or_holds_a_nan_is_refused(self):
        for text in (BVH.replace("Frames: 2", "Frames: 3"), BVH.replace("4 5 6", "4 nan 6"),
                     BVH.replace("Frames: 2", "Frames: 0").split("0 0 0 0")[0], "not a motion"):
            with self.assertRaises(ValueError):
                anim.validate_bvh(self.write("m.bvh", text))

    def test_arrays_must_agree_on_frames_and_be_finite(self):
        path = self.write("m.pt", b"x")
        good = [("body_pose", (30, 63), True), ("transl", (30, 3), True)]
        self.assertEqual(anim.validate_arrays(path, good, 22)["motion"]["frames"], 30)
        for arrays, joints in (([], 22), (good + [("betas", (29, 10), True)], 22),
                               ([("body_pose", (30, 63), False)], 22), (good, 0)):
            with self.assertRaises(ValueError):
                anim.validate_arrays(path, arrays, joints)

    def test_an_fbx_is_known_by_its_header_and_the_report_says_what_was_not_checked(self):
        report = anim.validate_fbx(self.write("m.fbx", b"Kaydara FBX Binary  \x00\x1a\x00" + b"\0" * 2000))
        self.assertTrue(report["motion"]["binary"])
        self.assertIn("frame count", report["motion"]["not_checked"])
        for data in (b"glTF" + b"\0" * 2000, b"Kaydara FBX Binary  \x00\x1a\x00"):
            with self.assertRaises(ValueError):
                anim.validate_fbx(self.write("m.fbx", data))


class LicensedTest(Folder):
    def test_a_missing_body_model_is_refused_with_how_to_get_it(self):
        licensed = {"body_models/smpl/SMPL_NEUTRAL.pkl": "the neutral SMPL body model"}
        with self.assertRaises(FileNotFoundError) as refused:
            anim.missing_licensed({"name": "demo"}, self.root, licensed)
        message = str(refused.exception)
        for words in ("recipe demo", "SMPL_NEUTRAL.pkl", "smpl.is.tue.mpg.de", "non-commercial", "never downloads it"):
            self.assertIn(words, message)
        (self.root / "body_models" / "smpl").mkdir(parents=True)
        (self.root / "body_models" / "smpl" / "SMPL_NEUTRAL.pkl").write_bytes(b"x")
        anim.missing_licensed({"name": "demo"}, self.root, licensed)


class EnvironmentTest(Folder):
    RECIPE = {"pins": {"python": "3.10", "torch": "2.3.0", "torchvision": "0.18.0",
                       "torch_index": "https://download.pytorch.org/whl/cu121",
                       "drive": "1vXS7SHJBgWPt59wupQ5UUzhFObrnGkQ0",
                       "drive_sha256": "UNVERIFIED: nobody has hashed it",
                       "wheel": "https://example.org/w/a-1.0+cu12-cp310-linux_x86_64.whl"}}

    def test_only_gpu_and_install_run_on_the_images_python(self):
        self.assertEqual(py_env.python_for("gpu"), sys.executable)
        self.assertEqual(py_env.python_for("install"), sys.executable)
        for stage in ("weights", "generate"):
            self.assertEqual(py_env.python_for(stage), str(py_env.interpreter()))

    def test_the_gpu_is_read_from_nvidia_smi_and_held_to_the_minimum(self):
        card = lambda *_a, **_k: b"NVIDIA L4, 23034\n"  # noqa: E731
        self.assertEqual(py_env.gpu(8, output=card)["name"], "NVIDIA L4")
        with self.assertRaises(RuntimeError) as refused:
            py_env.gpu(48, output=card)
        self.assertIn("48 GB", str(refused.exception))

        def none(*_a, **_k):
            raise OSError("no nvidia-smi")

        with self.assertRaises(RuntimeError):
            py_env.gpu(8, output=none)

    def test_torch_is_installed_from_its_index_and_then_held(self):
        calls = []
        cwd = Path.cwd()
        self.addCleanup(__import__("os").chdir, cwd)
        __import__("os").chdir(self.root)
        py_env.install_torch(self.RECIPE, extra=("torchvision",), call=lambda words, **_k: calls.append(words))
        self.assertEqual(calls[0][-4:], ["--index-url", "https://download.pytorch.org/whl/cu121",
                                         "torch==2.3.0", "torchvision==0.18.0"])
        self.assertEqual((self.root / "env-constraints.txt").read_text(), "torch==2.3.0\ntorchvision==0.18.0\n")
        py_env.pip("numpy", call=lambda words, **_k: calls.append(words))
        self.assertIn("-c", calls[1])
        py_env.held(self.RECIPE, {"python": "3.10.14", "torch": "2.3.0+cu121"})
        with self.assertRaises(RuntimeError):
            py_env.held(self.RECIPE, {"python": "3.13.1", "torch": "2.3.0+cu121"})

    def test_a_digest_is_checked_when_pinned_and_reported_when_not(self):
        path = self.write("w.bin", b"weights")
        digest = py_env.stages.sha256(path)
        self.assertEqual(py_env.check_digest(self.RECIPE, "drive_sha256", path), {"sha256": digest, "pinned": False})
        pinned = {"pins": {"x_sha256": digest}}
        self.assertTrue(py_env.check_digest(pinned, "x_sha256", path)["pinned"])
        with self.assertRaises(ValueError):
            py_env.check_digest({"pins": {"x_sha256": "0" * 64}}, "x_sha256", path)
        self.assertFalse(path.exists())
        with self.assertRaises(ValueError):
            py_env.digest_pin({"pins": {"x_sha256": "latest"}}, "x_sha256")

    def test_drive_and_url_files_are_named_by_pins_only(self):
        calls = []

        def gdown(words):
            calls.append(words)
            target = Path(words[words.index("-O") + 1])
            if "--folder" in words:
                (target / "a").mkdir(parents=True)
                (target / "a" / "model.ckpt").write_bytes(b"m")
            else:
                target.write_bytes(b"zip")

        facts = py_env.fetch_drive(self.RECIPE, "drive", self.root / "d" / "w.zip", call=gdown)
        self.assertFalse(facts["pinned"])
        self.assertEqual(calls[0][1:4], ["-m", "gdown", "1vXS7SHJBgWPt59wupQ5UUzhFObrnGkQ0"])
        found = py_env.fetch_drive_folder(self.RECIPE, "drive", self.root / "f", ["a/model.ckpt"], call=gdown)
        self.assertEqual(list(found), ["a/model.ckpt"])
        with self.assertRaises(RuntimeError):
            py_env.fetch_drive_folder(self.RECIPE, "drive", self.root / "g", ["b/other.ckpt"], call=gdown)
        with self.assertRaises(ValueError):
            py_env.fetch_drive({"pins": {"drive": "https://evil.example/x"}}, "drive", self.root / "x", call=gdown)
        self.assertEqual(py_env.file_name(self.RECIPE, "wheel"), "a-1.0+cu12-cp310-linux_x86_64.whl")
        with self.assertRaises(ValueError):
            py_env.pin({"pins": {"wheel": "http://example.org/w.whl"}}, "wheel", py_env.URL)

    def test_missing_system_libraries_are_installed_or_named_in_one_line(self):
        have = {"libGL.so.1"}
        calls = []

        def apt(words):
            calls.append(words)
            if "install" in words:
                have.add("libEGL.so.1")

        wanted = ("libEGL.so.1", "libGL.so.1")
        done = py_env.system_libraries(wanted, call=apt, present=have.__contains__, which=lambda _n: "/usr/bin/apt-get",
                                       root=True)
        self.assertEqual(done, {"missing": ["libEGL.so.1"], "installed": ["libegl1"]})
        self.assertEqual(calls[1][-1], "libegl1")
        # Everything present: apt is not touched.
        calls.clear()
        self.assertEqual(py_env.system_libraries(wanted, call=apt, present=have.__contains__)["installed"], [])
        self.assertEqual(calls, [])
        for root, which in ((False, lambda _n: "/usr/bin/apt-get"), (True, lambda _n: None)):
            with self.assertRaises(RuntimeError) as refused:
                py_env.system_libraries(wanted, call=apt, present=lambda _n: False, which=which, root=root)
            self.assertIn("libegl1", str(refused.exception))
            self.assertNotIn("\n", str(refused.exception))
        with self.assertRaises(RuntimeError) as refused:
            py_env.system_libraries(wanted, call=lambda _w: None, present=lambda _n: False,
                                    which=lambda _n: "/usr/bin/apt-get", root=True)
        self.assertIn("even after installing", str(refused.exception))

    def test_a_missing_program_is_installed_with_apt(self):
        have, calls = {"apt-get"}, []

        def apt(words):
            calls.append(words)
            if "install" in words:
                have.add("git-lfs")

        found = lambda name: "/usr/bin/" + name if name in have else None  # noqa: E731
        self.assertEqual(py_env.system_programs(("git-lfs",), call=apt, which=found, root=True),
                         {"missing": ["git-lfs"], "installed": ["git-lfs"]})
        self.assertEqual(calls[1][-1], "git-lfs")
        calls.clear()
        self.assertEqual(py_env.system_programs(("git-lfs",), call=apt, which=found)["installed"], [])
        self.assertEqual(calls, [])

    def test_a_module_that_does_not_import_fails_the_install_stage(self):
        found = {"torch": "2.6.0", "open3d": "not importable: ImportError: libEGL.so.1: cannot open"}
        py_env.importable(found, ("torch",))
        with self.assertRaises(RuntimeError) as refused:
            py_env.importable(found, ("torch", "open3d"))
        self.assertIn("libEGL.so.1", str(refused.exception))

    def test_only_a_checkpoint_with_a_pinned_matching_digest_is_unpickled_in_full(self):
        import os
        from unittest import mock
        path = self.write("model.ckpt", b"checkpoint")
        digest = py_env.stages.sha256(path)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
            with self.assertRaises(PermissionError):
                py_env.trust_checkpoints({"pins": {"m_sha256": "UNVERIFIED: not hashed"}}, {"m_sha256": path})
            with self.assertRaises(ValueError):
                py_env.trust_checkpoints({"pins": {"m_sha256": "0" * 64}}, {"m_sha256": self.write("o.ckpt", b"x")})
            self.assertNotIn("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", os.environ)
            self.assertEqual(py_env.trust_checkpoints({"pins": {"m_sha256": digest}}, {"m_sha256": path}), ["m_sha256"])
            self.assertEqual(os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"], "1")

    def test_a_step_that_exits_zero_without_its_file_is_the_failure_reported(self):
        from unittest import mock
        ran = []

        def measured(words, cwd=None):
            ran.append(words[0])
            if words[0] != "skin":
                (self.root / f"{words[0]}.out").write_bytes(b"made")
            return {"peak_vram_bytes": 5, "peak_vram_source": "nvidia-smi", "timings": {"command_s": 1.0}}

        steps = [(name, [name], self.root / f"{name}.out") for name in ("skeleton", "skin", "merge")]
        with mock.patch.object(anim.batch, "run_measured", measured), \
                mock.patch.object(anim.batch, "gpu_name", return_value="Test GPU"):
            with self.assertRaises(RuntimeError) as refused:
                anim.run_commands(steps, self.root)
            self.assertIn("`skin` step ended without writing skin.out", str(refused.exception))
            self.assertEqual(ran, ["skeleton", "skin"])
            # A stale file from an earlier attempt does not pass for this one's.
            (self.root / "skin.out").write_bytes(b"stale")
            with self.assertRaises(RuntimeError):
                anim.run_commands(steps[1:2], self.root)
            facts = anim.run_commands(steps[:1] + [("plain", ["plain"])], self.root)
        self.assertEqual(facts["timings"], {"skeleton_s": 1.0, "plain_s": 1.0})

    def test_upstreams_imports_are_tried_in_the_environment_and_a_missing_one_named(self):
        import types
        seen = []

        def ran(answer, code=0):
            def run(words, cwd=None, stdout=None):
                seen.append((words, cwd))
                return types.SimpleNamespace(stdout=answer, returncode=code)
            return run

        self.assertEqual(py_env.import_check(("demo", "scipy"), cwd="upstream", run=ran(b"noise\nIMPORT-CHECK {}\n")),
                         ["demo", "scipy"])
        self.assertEqual(seen[0][0][0], str(py_env.interpreter()))
        self.assertEqual(seen[0][1], "upstream")
        self.assertIn("'demo', 'scipy'", seen[0][0][2])
        missing = b'IMPORT-CHECK {"demo": "ModuleNotFoundError: No module named \'scipy\'"}\n'
        with self.assertRaises(RuntimeError) as refused:
            py_env.import_check(("demo",), run=ran(missing))
        self.assertIn("demo (ModuleNotFoundError: No module named 'scipy')", str(refused.exception))
        # A crash while importing is a failure too, not a pass.
        with self.assertRaises(RuntimeError):
            py_env.import_check(("demo",), run=ran(b"Segmentation fault\n", code=139))

    def test_the_import_probe_itself_runs(self):
        import subprocess
        import types

        def here(words, cwd=None, stdout=None):
            done = subprocess.run([sys.executable, *words[1:]], cwd=cwd, stdout=stdout)
            return types.SimpleNamespace(stdout=done.stdout, returncode=done.returncode)

        self.assertEqual(py_env.import_check(("json",), run=here), ["json"])
        with self.assertRaises(RuntimeError) as refused:
            py_env.import_check(("json", "no_such_module_here"), run=here)
        self.assertIn("no_such_module_here (ModuleNotFoundError", str(refused.exception))

    def test_an_old_torch_is_not_handed_an_allocator_option_it_refuses(self):
        old = {"pins": {"torch": "1.12.0"}}
        environment = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "OTHER": "kept"}
        self.assertTrue(py_env.fit_allocator(old, environment))
        self.assertEqual(environment, {"OTHER": "kept"})
        self.assertFalse(py_env.fit_allocator(old, environment))
        for version in ("2.3.0", "2.5.1", "2.6.0", "2.7.0"):
            environment = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
            self.assertFalse(py_env.fit_allocator({"pins": {"torch": version}}, environment))
            self.assertIn("PYTORCH_CUDA_ALLOC_CONF", environment)

    def test_open_ended_requirements_are_held_at_pins_for_every_later_install(self):
        import os
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)
        (self.root / "env-constraints.txt").write_text("torch==2.7.0\n")
        recipe = {"pins": {"diffusers": "0.37.1", "transformers": "4.57.6"}}
        py_env.constrain(recipe, {"diffusers": "diffusers", "transformers": "transformers"})
        self.assertEqual((self.root / "env-constraints.txt").read_text(),
                         "torch==2.7.0\ndiffusers==0.37.1\ntransformers==4.57.6\n")
        with self.assertRaises(ValueError):
            py_env.constrain({"pins": {"diffusers": ">=0.35.0"}}, {"diffusers": "diffusers"})

    def test_nothing_here_names_a_token(self):
        for name in ("py_env.py", "anim.py"):
            source = (HERE / name).read_text(encoding="utf-8")
            self.assertNotIn("HF_TOKEN", source)
            self.assertNotIn("token=True", source)


if __name__ == "__main__":
    unittest.main()

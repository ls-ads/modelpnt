"""python -B -m unittest discover -s recipes/momask"""
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import anim_cases  # noqa: E402
import run as recipe_run  # noqa: E402


class MoMaskTest(anim_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ("MIT licence covers upstream's code only", "HumanML3D", "AMASS")
    PRODUCES = "motion"

    def test_the_prompt_goes_to_upstream_in_a_file_never_on_the_command_line(self):
        self.assertEqual(self.recipe["inputs"], ["prompt.txt"])
        self.assertEqual(recipe_run.prompt_line(self.recipe, "A person waves."), "A person waves.#NA\n")
        timed = dict(self.recipe, params={"frames": "120", "foot_ik": "false"})
        self.assertEqual(recipe_run.prompt_line(timed, "A person waves."), "A person waves.#120\n")
        words = recipe_run.command("p.txt")
        self.assertEqual(words[1:], ["gen_t2m.py", "--gpu_id", "0", "--ext", "modelpnt", "--text_path", "p.txt",
                                     "--repeat_times", "1"])
        for frames in ("12", "500", "long"):
            with self.assertRaises(ValueError):
                recipe_run.SCRIPT.refuse(dict(self.recipe, params={"frames": frames, "foot_ik": "false"}))

    def test_the_drive_file_is_named_by_upstreams_id_and_its_digest_is_not_invented(self):
        pins = self.recipe["pins"]
        self.assertEqual(pins["weights_drive"], "1vXS7SHJBgWPt59wupQ5UUzhFObrnGkQ0")
        self.assertTrue(pins["weights_drive_sha256"].startswith("UNVERIFIED"))
        # The repository pinned as `checkpoint` is the code: Drive has no revision.
        self.assertEqual(self.recipe["revision"], pins["code"])

    def test_the_install_is_what_inference_imports_not_upstreams_requirements_file(self):
        wanted = recipe_run.packages(self.recipe)
        # chumpy's setup.py imports pip and cannot build; nothing imports it.
        self.assertFalse([word for word in wanted if "chumpy" in word or "smplx" in word])
        self.assertIn("clip @ git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6", wanted)
        self.assertIn("numpy==1.21.5", wanted)
        self.assertIn("matplotlib==3.3.4", wanted)
        self.assertEqual(self.recipe["pins"]["python"], "3.9")
        source = (HERE / "run.py").read_text(encoding="utf-8")
        self.assertNotIn('"-r", "requirements.txt"', source)
        self.assertIn('py_env.import_check(("gen_t2m",), cwd="upstream")', source)
        # torch 1.12 must not inherit the allocator option newer torch takes.
        self.assertLess(source.index("py_env.fit_allocator(recipe)"), source.index("anim.run_commands("))

    def test_one_bvh_is_chosen_and_an_archive_cannot_write_outside_its_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for name in ("sample0_repeat0_len96.bvh", "sample0_repeat0_len96_ik.bvh"):
                (folder / name).write_text("")
            self.assertEqual(recipe_run.chosen(folder, False).name, "sample0_repeat0_len96.bvh")
            self.assertEqual(recipe_run.chosen(folder, True).name, "sample0_repeat0_len96_ik.bvh")
            (folder / "sample0_repeat0_len80.bvh").write_text("")
            with self.assertRaises(RuntimeError):
                recipe_run.chosen(folder, False)
            with zipfile.ZipFile(folder / "bad.zip", "w") as archive:
                archive.writestr("../escape.txt", "x")
            with self.assertRaises(ValueError):
                recipe_run.unpack(folder / "bad.zip", folder / "out")
            with zipfile.ZipFile(folder / "good.zip", "w") as archive:
                archive.writestr("rvq/model/net.tar", "x")
            self.assertEqual(recipe_run.unpack(folder / "good.zip", folder / "out"), 1)


if __name__ == "__main__":
    unittest.main()

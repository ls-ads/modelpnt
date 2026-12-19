"""python -B -m unittest discover -s recipes/batch_common"""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prebuilt  # noqa: E402
import recipe_job  # noqa: E402
import stages  # noqa: E402

IMAGE = "registry.example/env-demo@sha256:" + "a" * 64
PINS = {"owner/model": "b" * 40, "code": "c" * 40, "torch": "2.6.0"}
INFO = {"environment": {"torch": "2.6.0+cu124"}}


class PrebuiltTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.work = self.root / "work"
        self.work.mkdir()
        self.local = [self.work / "env"]
        self.built = []

    def run_on(self, image=IMAGE, out="out"):
        (self.root / out).mkdir(exist_ok=True)
        recipe = {"name": "demo", "output_use": "releasable", "licence": "MIT", "licence_url": "https://example.test/l",
                  "gated": [], "pins": {}}
        job = {"recipe": recipe, "colab_id": "b-1"}
        if image:
            job[prebuilt.JOB_KEY] = image
        return stages.Run(job, self.root / out, machine=lambda: "pod-1", work=self.work, cache=lambda *_: None)

    def image_built(self, pins=PINS, recipe="demo", scripts=None):
        """What the image build leaves in the work folder."""
        self.local[0].mkdir(exist_ok=True)
        prebuilt.write_marker(self.work, recipe, "install", pins, INFO, scripts, clock=lambda: 1700000000.0)

    def install(self, run, pins=PINS, verify=lambda: None):
        """The stage as a recipe runs it, and what its result would say."""
        def work():
            self.built.append("install")
            self.local[0].mkdir(exist_ok=True)
            return {"environment": {"torch": "built here"}}

        image = prebuilt.adopt(run, "install", "k1", pins, self.local, verify)
        info = run.stage("install", work, local=self.local, key="k1", cache=["env"])
        prebuilt.note(run, "install", image)
        return info, run.result(pins, prebuilt.result_fact(run, "install"))

    def test_a_run_that_was_told_of_no_image_never_looks_for_a_marker(self):
        # Even with a matching marker in place: the base image's behaviour.
        self.image_built()
        info, result = self.install(self.run_on(image=None))
        self.assertEqual(self.built, ["install"])
        self.assertEqual(info, {"environment": {"torch": "built here"}})
        self.assertNotIn("image", result)
        self.assertEqual(set(result["stages"]["install"]), {"seconds", "skipped", "cache"})
        self.assertFalse(result["stages"]["install"]["skipped"])

    def test_a_marker_that_matches_the_recipes_pins_skips_the_stage_and_the_result_says_so(self):
        self.image_built()
        checked = []
        info, result = self.install(self.run_on(), verify=lambda: checked.append(1))
        self.assertEqual((self.built, checked), ([], [1]))
        # The facts are the ones the build reported.
        self.assertEqual(info, INFO)
        self.assertTrue(result["stages"]["install"]["skipped"])
        self.assertEqual(result["image"], result["stages"]["install"]["image"])
        self.assertEqual(result["image"]["reference"], IMAGE)
        self.assertIs(result["image"]["install_skipped"], True)
        self.assertEqual(result["image"]["pins_key"], prebuilt.pins_key(PINS))
        self.assertNotIn("fallback", result["image"])
        # The marker it left is an ordinary one: a product that goes
        # missing afterwards means the stage runs after all.
        self.local[0].rmdir()
        self.install(self.run_on(image=None))
        self.assertEqual(self.built, ["install"])

    def test_any_mismatch_falls_back_to_the_normal_install_and_says_why(self):
        cases = {
            "no marker": (lambda: None, PINS, "has no .modelpnt-prebuilt.json"),
            "another code commit": (lambda: self.image_built(dict(PINS, code="d" * 40)), PINS, "other pins: code"),
            "a pin the image lacks": (lambda: self.image_built(), dict(PINS, wheel="0.45.1"), "other pins: wheel"),
            "a pin the recipe dropped": (lambda: self.image_built(dict(PINS, extra="1")), PINS, "other pins: extra"),
            "another recipe": (lambda: self.image_built(recipe="other"), PINS, "is for other install, not demo"),
        }
        for number, (name, (prepare, pins, reason)) in enumerate(cases.items()):
            with self.subTest(name):
                (self.work / prebuilt.MARKER).unlink(missing_ok=True)
                self.built = []
                prepare()
                # A fresh output folder each time: nothing proven carries over.
                for marker in (self.work / stages.LOCAL_MARKERS).glob("*.json"):
                    marker.unlink()
                with mock.patch("sys.stdout", io.StringIO()) as said:
                    info, result = self.install(self.run_on(out=f"out{number}"), pins=pins)
                self.assertEqual(self.built, ["install"])
                self.assertEqual(info, {"environment": {"torch": "built here"}})
                self.assertIs(result["image"]["install_skipped"], False)
                self.assertIn(reason, result["image"]["fallback"])
                self.assertEqual(result["image"]["reference"], IMAGE)
                self.assertFalse(result["stages"]["install"]["skipped"])
                self.assertIn("runs as usual", said.getvalue())
                # Pins are named and their values are not repeated.
                self.assertNotIn("d" * 40, result["image"]["fallback"])

    def test_scripts_that_differ_from_the_images_are_named_but_do_not_refuse_it(self):
        # The pins decide; a script the image was built with that differs
        # from the run's own copy is only reported.
        same = hashlib.sha256((HERE / "stages.py").read_bytes()).hexdigest()
        self.image_built(scripts={"stages.py": same})
        _info, result = self.install(self.run_on())
        self.assertTrue(result["image"]["install_skipped"])
        self.assertNotIn("scripts_differ", result["image"])
        for marker in (self.work / stages.LOCAL_MARKERS).glob("*.json"):
            marker.unlink()
        self.image_built(scripts={"stages.py": "0" * 64, "prebuilt.py": prebuilt.script_digests([HERE],
                                                                                              ["prebuilt.py"])["prebuilt.py"]})
        with mock.patch("sys.stdout", io.StringIO()) as said:
            _info, result = self.install(self.run_on(out="out2"))
        self.assertEqual(self.built, [])
        self.assertTrue(result["image"]["install_skipped"])
        self.assertEqual(result["image"]["scripts_differ"], ["stages.py"])
        self.assertIn("other copies of: stages.py", said.getvalue())

    def test_a_matching_marker_is_not_enough_when_the_environment_is_not_what_it_says(self):
        self.image_built()

        def wrong():
            raise RuntimeError("the environment is not the pinned one: torch 2.8.0 (pinned 2.6.0)")

        with mock.patch("sys.stdout", io.StringIO()):
            _info, result = self.install(self.run_on(), verify=wrong)
        self.assertEqual(self.built, ["install"])
        self.assertIn("did not pass its check: RuntimeError: the environment is not", result["image"]["fallback"])
        # Nor when a folder the stage is finished by is not in the image.
        self.built = []
        self.local[0].rmdir()
        for marker in (self.work / stages.LOCAL_MARKERS).glob("*.json"):
            marker.unlink()
        prebuilt.write_marker(self.work, "demo", "install", PINS, INFO)
        with mock.patch("sys.stdout", io.StringIO()):
            _info, result = self.install(self.run_on(out="out2"))
        self.assertEqual(self.built, ["install"])
        self.assertIn("lacks env", result["image"]["fallback"])

    def write_recipe(self, pins="code = " + "c" * 40):
        """A recipe folder with an entry script and one shared file."""
        folder = self.root / "recipes" / "demo"
        folder.mkdir(parents=True)
        (self.root / "recipes" / "shared").mkdir()
        (self.root / "recipes" / "shared" / "demo_shared.py").write_text("WORD = 'built'\n")
        (folder / "demo_entry.py").write_text(
            "import demo_shared\n"
            "def revisions(recipe):\n"
            "    return {recipe['checkpoint']: recipe['revision'], **recipe['pins']}\n"
            "BODIES = {'install': lambda run, inputs: {'environment': {'word': demo_shared.WORD, "
            "'pins': sorted(run.recipe['pins'])}}}\n")
        (folder / "recipe.ini").write_text(
            "; a comment\n[recipe]\nkind = batch\nname = demo\ncheckpoint = owner/model\nrevision = " + "b" * 40 + "\n"
            "[batch]\nentry = demo_entry.py\nsupport = ../shared/demo_shared.py\n# another\n"
            f"[pins]\n{pins}\nurl = https://example.test/a=b ; not a comment\n")
        return folder / "recipe.ini"

    def test_the_image_build_runs_the_recipes_own_stage_and_marks_what_it_was_built_from(self):
        path = self.write_recipe()
        self.addCleanup(os.chdir, os.getcwd())
        self.addCleanup(sys.modules.pop, "demo_entry", None)
        self.addCleanup(sys.modules.pop, "demo_shared", None)
        saved = list(sys.path)
        self.addCleanup(lambda: sys.path.__setitem__(slice(None), saved))
        os.chdir(self.work)
        settings = {"TORCH_CUDA_ARCH_LIST": "8.0 8.9", prebuilt.SOURCE_COMMIT: "e" * 40}
        with mock.patch.dict(os.environ, settings), mock.patch("sys.stdout", io.StringIO()) as said:
            self.assertEqual(prebuilt.main(["build", str(path)]), 0)
            printed = json.loads(said.getvalue())
            said.truncate(0), said.seek(0)
            self.assertEqual(prebuilt.main(["labels", str(path)]), 0)
            self.assertEqual(said.getvalue().splitlines(), [
                "modelpnt.recipe=demo", "modelpnt.prebuilt.stage=install", "modelpnt.code=" + "c" * 40,
                "modelpnt.prebuilt.pins_key=" + printed["pins_key"]])
        marker = json.loads((self.work / prebuilt.MARKER).read_text())
        pins = {"owner/model": "b" * 40, "code": "c" * 40, "url": "https://example.test/a=b ; not a comment"}
        self.assertEqual((marker["recipe"], marker["stage"], marker["pins"]), ("demo", "install", pins))
        self.assertEqual(marker["pins_key"], prebuilt.pins_key(pins))
        self.assertEqual(marker["info"], {"environment": {"word": "built", "pins": ["code", "url"]}})
        self.assertEqual(marker["build_settings"], {"TORCH_CUDA_ARCH_LIST": "8.0 8.9"})
        self.assertEqual(marker["source_commit"], "e" * 40)
        # Every script the build ran, the entry's and the shared ones.
        digest = hashlib.sha256((path.parent / "demo_entry.py").read_bytes()).hexdigest()
        self.assertEqual(sorted(marker["scripts"]), ["demo_entry.py", "demo_shared.py"])
        self.assertEqual(marker["scripts"]["demo_entry.py"], digest)
        # A run given the same pins takes it; nothing else is asked of a
        # caller. Its own copies of the scripts are not these, and it says so.
        self.local[0].mkdir()
        with mock.patch("sys.stdout", io.StringIO()):
            _info, result = self.install(self.run_on(), pins=pins)
        self.assertEqual(self.built, [])
        self.assertTrue(result["image"]["install_skipped"])
        self.assertEqual(result["image"]["source_commit"], "e" * 40)
        self.assertEqual(result["image"]["scripts_differ"], ["demo_entry.py", "demo_shared.py"])
        with mock.patch("sys.stderr", io.StringIO()):
            self.assertEqual(prebuilt.main(["push", str(path)]), 2)

    def test_the_build_reads_a_recipe_file_as_a_run_is_given_it(self):
        for folder in sorted(HERE.parent.glob("*/recipe.ini")):
            if "kind = batch" not in folder.read_text(encoding="utf-8"):
                continue
            with self.subTest(folder.parent.name):
                read, given = prebuilt.read_recipe(folder), recipe_job.job(folder.parent)["recipe"]
                for name in ("name", "checkpoint", "revision", "pins", "params"):
                    self.assertEqual(read[name], given[name], name)


if __name__ == "__main__":
    unittest.main()

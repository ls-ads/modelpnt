"""Tests every rigging and motion recipe passes, written once, on top of
recipe_cases.py. They differ from the image-to-3D ones in one way: the
upstream commit of each was read from GitHub and is pinned, so a recipe
does not ship waiting for `code`.

    class UniRigTest(anim_cases.Runs, unittest.TestCase):
        HERE, MODULE = HERE, recipe_run
        USE, PRODUCES = "releasable", "rig"

Nothing here reaches a network or starts a process: a test that tries fails.
"""
import json
from pathlib import Path
import re

import batch
import recipe_cases

COMMIT = r"^[0-9a-f]{40}$"


class PinnedCode:
    """Replaces the check that `code` is still waiting to be pinned."""

    def test_the_recipe_states_its_licence_use_and_gates(self):
        recipe = self.recipe
        self.assertRegex(recipe["revision"], COMMIT)
        self.assertRegex(recipe["pins"]["code"], COMMIT)
        self.assertTrue(recipe["licence"])
        self.assertTrue(recipe["licence_url"].startswith("https://"))
        self.assertEqual(recipe["output_use"], self.USE)
        self.assertEqual(self.job["out_name"], "out")
        if self.USE == "releasable":
            self.assertEqual(recipe["restriction"], "")
        else:
            self.assertTrue(recipe["restriction"].endswith("."))
            for word in self.WORDS:
                self.assertIn(word, recipe["restriction"])
        self.assertEqual(recipe["gated"], self.GATED)
        self.assertEqual(recipe["produces"], self.PRODUCES)
        self.assertIn("result.json", recipe["outputs"])
        # Nothing has been measured, and the recipe says so.
        self.assertIn("runtime", recipe["unverified"])
        # No Hugging Face token is asked for, and none is in the recipe.
        text = (Path(self.HERE) / "recipe.ini").read_text(encoding="utf-8")
        self.assertNotRegex(text, r"hf_[A-Za-z0-9]{20,}")
        self.assertNotIn("[fetch]", text)


class Refuses(PinnedCode, recipe_cases.Refuses):
    """A complete description with no inference path."""


class Runs(PinnedCode, recipe_cases.Runs):
    """A recipe with an inference path written."""
    BLOCKED = ()       # the pins it ships waiting for, if any
    LICENSED = ()      # inputs only the person may obtain
    TERRITORY = False  # whether it refuses until eligible_territory is confirmed

    def test_arguments(self):
        super().test_arguments()
        self.assertEqual(self.script.stages, ("gpu", "install", "weights", "generate"))
        self.assertFalse(self.script.mesh)
        self.assertIn("validation.json", self.recipe["outputs"])
        self.assertIn(self.script.product, self.recipe["outputs"])
        # Only gpu and install run on the image's own Python.
        self.assertNotEqual(self.script.python("generate"), self.script.python("install"))
        self.assertEqual(self.script.python("weights"), self.script.python("generate"))

    def test_as_shipped_it_refuses_to_start_and_writes_nothing(self):
        waiting = batch.waiting_pins(self.recipe, self.script.needs(self.recipe))
        self.assertEqual(waiting, sorted(self.BLOCKED))
        if self.BLOCKED or self.TERRITORY:
            with self.assertRaises(PermissionError):
                self.script.refuse(self.recipe)
            with self.environment(self.job), self.assertRaises(PermissionError):
                self.MODULE.main([])
            self.assertEqual(list(self.out.iterdir()), [])
        else:
            self.script.refuse(self.recipe)
        self.script.refuse(self.pinned()["recipe"])
        # Every pin the source asks for by name is one the recipe declares.
        source = (Path(self.HERE) / "run.py").read_text(encoding="utf-8")
        asked = set(re.findall(r"""(?:pin|commit|fetch_url|fetch_drive)\(recipe, ['"]([a-z0-9_]+)['"]""", source))
        self.assertLessEqual(asked, set(self.recipe["pins"]))
        self.assertLessEqual(set(self.script.needs(self.recipe)), set(self.recipe["pins"]))

    def test_a_run_writes_its_declared_outputs_and_a_complete_result(self):
        job = self.pinned()
        recipe = job["recipe"]
        calls, result = self.run_once(job)
        self.assertEqual(calls, ["gpu", "install", "weights", "generate"])
        names = sorted(p.name for p in self.out.iterdir() if p.is_file() and p.name != "progress.json")
        self.assertIn(self.script.product, names)
        self.assertLessEqual(set(names), set(recipe["outputs"]))
        saved = json.loads((self.out / "result.json").read_text())
        self.assertEqual(saved, result)
        self.assertEqual(saved["recipe"], recipe["name"])
        self.assertEqual(saved["revisions"][recipe["checkpoint"]], recipe["revision"])
        self.assertEqual(saved["revisions"]["code"], self.recipe["pins"]["code"])
        self.assertNotIn("runtime", saved["revisions"])
        self.assertEqual((saved["licence"], saved["licence_url"]), (recipe["licence"], recipe["licence_url"]))
        self.assertEqual((saved["output_use"], saved["restriction"]), (self.USE, recipe["restriction"]))
        self.assertFalse(saved["private"])
        self.assertEqual(saved["produces"], self.PRODUCES)
        self.assertEqual(saved["gpu"]["name"], "Test GPU")
        self.assertEqual(saved["peak_vram_bytes"], 9)
        self.assertEqual(saved["generate_timings"], {"command_s": 1.5})
        self.assertIn("runtime", saved["unverified"])
        self.assertEqual(saved.get("licensed_inputs", []), sorted(self.LICENSED))
        # The inputs are the caller's own: no prompt, path or file of
        # theirs is repeated in the result.
        for name in recipe["inputs"]:
            self.assertNotIn((self.inputs / name).read_text(), json.dumps(saved))
        calls, again = self.run_once(job)
        self.assertEqual(calls, [])
        self.assertTrue(again["stages"]["generate"]["skipped"])

    def test_a_run_without_a_licensed_input_says_how_to_get_it(self):
        if not self.LICENSED:
            self.assertEqual(self.script.licensed, {})
            return
        self.assertEqual(sorted(self.script.licensed), sorted(self.LICENSED))
        for name in self.LICENSED:
            self.assertIn(name, self.recipe["inputs"])
        (self.inputs / self.LICENSED[0]).unlink()
        with self.assertRaises(FileNotFoundError) as refused:
            self.run_once(self.pinned())
        message = str(refused.exception)
        self.assertIn(self.LICENSED[0], message)
        self.assertIn("never downloads it", message)
        self.assertEqual([p.name for p in self.out.iterdir()], [])

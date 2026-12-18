"""Tests every image-to-3D recipe passes, written once. A recipe's
test_run.py mixes one of these into a TestCase and states what is its own:

    class Pixal3dTest(recipe_cases.Runs, unittest.TestCase):
        HERE, MODULE = HERE, recipe_run
        USE, WORDS, GATED, PRODUCES = "owner-accepted", ("RMBG-2.0",), [...], "object-mesh"

Nothing here reaches a network or starts a process: a test that tries fails.
"""
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import tempfile
from unittest import mock

import batch
import recipe_job
import stages


def write_glb(path):
    body = b"{}  "
    Path(path).write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body)


class Cases:
    HERE = None        # the recipe's folder
    MODULE = None      # its run.py, imported
    USE = "releasable"
    WORDS = ()         # what the restriction sentence must name
    GATED = []
    PRODUCES = "object-mesh"
    # Most recipes were written from a model card: no upstream commit was
    # read, so `code` is UNVERIFIED and the recipe cannot start. One whose
    # commit was read from upstream's repository says True.
    CODE_PINNED = False

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.job = recipe_job.job(self.HERE)
        self.recipe = self.job["recipe"]
        self.script = self.MODULE.SCRIPT
        self.inputs = self.root / "inputs"
        for name in self.recipe["inputs"]:
            (self.inputs / name).parent.mkdir(parents=True, exist_ok=True)
            (self.inputs / name).write_bytes(b"stand-in " + name.encode())
        self.inputs.mkdir(exist_ok=True)
        self.out = self.root / self.job["out_name"]
        self.out.mkdir()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)
        # A test that forgets its stand-in fails here, not on the network.
        for target, name in ((socket, "socket"), (socket, "create_connection"), (subprocess, "Popen")):
            patch = mock.patch.object(target, name, side_effect=AssertionError("network or process"))
            patch.start()
            self.addCleanup(patch.stop)

    def environment(self, job):
        (self.root / "job.json").write_text(json.dumps(job))
        return mock.patch.dict(os.environ, {"MODELPNT_JOB": str(self.root / "job.json"),
                                            "MODELPNT_OUT_DIR": str(self.out),
                                            "MODELPNT_INPUT_DIR": str(self.inputs)})

    def test_the_recipe_states_its_licence_use_and_gates(self):
        recipe = self.recipe
        self.assertRegex(recipe["revision"], r"^[0-9a-f]{40}$")
        self.assertTrue(recipe["licence"])
        self.assertTrue(recipe["licence_url"].startswith("https://"))
        self.assertEqual(recipe["output_use"], self.USE)
        self.assertNotEqual(recipe["output_use"], "private-study")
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
        # Nothing has been measured, and the recipe says so. The upstream
        # commit is one full commit or says plainly that nobody read it.
        if self.CODE_PINNED:
            self.assertRegex(recipe["pins"]["code"], r"^[0-9a-f]{40}$")
            self.assertNotIn("code", recipe["unverified"])
        else:
            self.assertTrue(recipe["pins"]["code"].startswith(stages.UNVERIFIED))
            self.assertIn("code", recipe["unverified"])
        self.assertIn("runtime", recipe["unverified"])

    def test_a_script_run_by_hand_is_refused(self):
        (self.root / "job.json").write_text("{}")
        with self.environment({}), self.assertRaises(ValueError):
            self.MODULE.main([])


class Runs(Cases):
    """A recipe with an inference path written."""
    STAND_INS = {}     # plain values for pins that are not commits

    def pinned(self, **params):
        """The job as it will be once everything it needs is pinned."""
        recipe = dict(self.recipe, params=dict(self.recipe["params"], **params))
        if "eligible_territory" in recipe["params"]:
            recipe["params"]["eligible_territory"] = "confirmed"
        pins = dict(recipe["pins"])
        recipe["pins"] = pins
        for name in batch.waiting_pins(recipe, self.script.needs(recipe)):
            pins[name] = self.STAND_INS.get(name, "owner/name" if name.endswith("_repo") else "a" * 40)
        return dict(self.job, recipe=recipe)

    def test_arguments(self):
        self.assertIsNone(self.script.parse_args([]).stage)
        for stage in self.script.stages:
            self.assertEqual(self.script.parse_args(["--stage", stage]).stage, stage)
        self.assertIn("generate", self.script.stages)
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            self.script.parse_args(["--stage", "result"])

    def test_as_shipped_it_refuses_to_start_and_writes_nothing(self):
        needs = self.script.needs(self.recipe)
        waiting = batch.waiting_pins(self.recipe, needs)
        shipped = self.job
        if self.CODE_PINNED:
            # Every pin it needs was read upstream. Take one away and it
            # is the recipe the rest of this test is about.
            self.assertEqual(waiting, [])
            pins = dict(self.recipe["pins"], code=stages.UNVERIFIED + ": nobody has read it")
            shipped = dict(self.job, recipe=dict(self.pinned()["recipe"], pins=pins))
        else:
            self.assertIn("code", waiting)
        with self.assertRaises(PermissionError) as refused:
            self.script.refuse(shipped["recipe"])
        if self.CODE_PINNED:
            self.assertIn("code", str(refused.exception))
        with self.environment(shipped), self.assertRaises(PermissionError):
            self.MODULE.main([])
        self.assertEqual(list(self.out.iterdir()), [])
        # Pinned, the only thing left between it and a runtime is gone.
        pinned = self.pinned()["recipe"]
        self.script.refuse(pinned)
        # And every pin the source asks for by name is one it declared.
        import re
        source = (Path(self.HERE) / "run.py").read_text(encoding="utf-8")
        asked = set(re.findall(r"""(?:pin|commit)\(recipe, ['"]([a-z0-9_]+)['"]\)""", source))
        every = set()
        for params in self.PARAM_SETS:
            every |= set(self.script.needs(self.pinned(**params)["recipe"]))
        self.assertLessEqual(asked, every)

    PARAM_SETS = ({},)  # the choices that change which pins are needed

    def run_once(self, job):
        run = stages.Run(job, self.out, machine=lambda: "this machine")
        calls = []

        geometry = {"header_ok": True, "geometry": {"vertices": 3, "faces": 1}}
        preview = {"skipped": "no headless renderer could run", "tried": [], "frames": []}

        def child(stage):
            calls.append(stage)
            if stage == "generate":
                target = run.path(self.script.product)
                write_glb(target) if self.script.mesh else target.write_bytes(b"product")
                return {"peak_vram_bytes": 9, "timings": {"command_s": 1.5}, "gpu": "Test GPU"}
            if stage == "install":
                Path(self.script.local).mkdir(exist_ok=True)
                if self.script.python:
                    built = Path(self.script.python("generate"))
                    built.parent.mkdir(parents=True, exist_ok=True)
                    built.write_text("")
            if stage == "validate":
                return geometry
            if stage == "preview":
                return preview
            if stage == "weights":
                Path("hf").mkdir(exist_ok=True)
            return {"name": "Test GPU", "total_vram_bytes": 42 * 10**9} if stage == "gpu" else {}

        with mock.patch.object(stages, "validate_glb", return_value=geometry), \
                mock.patch.object(stages, "render_preview", return_value=preview):
            result = self.script.orchestrate(run, self.inputs, child=child)
        return calls, result

    def test_a_run_writes_its_declared_outputs_and_a_complete_result(self):
        job = self.pinned()
        recipe = job["recipe"]
        calls, result = self.run_once(job)
        self.assertEqual(calls, ["gpu", *[s for s in self.script.stages if s != "gpu"]])
        names = sorted(p.name for p in self.out.iterdir() if p.is_file() and p.name != "progress.json")
        self.assertIn(self.script.product, names)
        self.assertLessEqual(set(names), set(recipe["outputs"]))
        saved = json.loads((self.out / "result.json").read_text())
        self.assertEqual(saved, result)
        self.assertEqual(saved["recipe"], recipe["name"])
        self.assertEqual(saved["revisions"][recipe["checkpoint"]], recipe["revision"])
        self.assertEqual(saved["revisions"]["code"], recipe["pins"]["code"])
        self.assertRegex(saved["revisions"]["code"], r"^[0-9a-f]{40}$")
        self.assertNotIn("runtime", saved["revisions"])
        self.assertEqual((saved["licence"], saved["licence_url"]), (recipe["licence"], recipe["licence_url"]))
        self.assertEqual((saved["output_use"], saved["restriction"]), (self.USE, recipe["restriction"]))
        self.assertFalse(saved["private"])
        self.assertEqual(saved["produces"], self.PRODUCES)
        self.assertEqual(saved["gated"], self.GATED)
        self.assertEqual(saved["gpu"]["name"], "Test GPU")
        self.assertEqual(saved["peak_vram_bytes"], 9)
        self.assertEqual(saved["generate_timings"], {"command_s": 1.5})
        self.assertIn("generate", saved["stages"])
        self.assertIn("runtime", saved["unverified"])
        self.assertEqual("validation" in saved, self.script.mesh)
        # Same folder, same inputs: nothing heavy runs again.
        calls, again = self.run_once(job)
        # A preview is never proven; where it is a child, it is drawn again.
        self.assertEqual(calls, ["preview"] if self.script.python and self.script.mesh else [])
        self.assertTrue(again["stages"]["generate"]["skipped"])


class Refuses(Cases):
    """A recipe that is a complete description with no inference path."""
    WHY = ""           # a phrase its refusal must contain

    def test_it_says_it_is_not_implemented_and_writes_nothing(self):
        self.script.parse_args([])
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            self.script.parse_args(["--stage", "generate"])
        with self.environment(self.job), self.assertRaises(NotImplementedError) as refused:
            self.MODULE.main([])
        message = str(refused.exception)
        self.assertIn("not implemented", message)
        self.assertIn(self.WHY, message)
        self.assertIn(self.recipe["name"], message)
        self.assertEqual(list(self.out.iterdir()), [])

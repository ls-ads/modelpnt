"""python -B -m unittest discover -s recipes/unirig"""
import io
import json
from pathlib import Path
import sys
import tarfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import anim  # noqa: E402
import anim_cases  # noqa: E402
import batch  # noqa: E402
import many  # noqa: E402
import recipe_cases  # noqa: E402
import run as recipe_run  # noqa: E402
import stages  # noqa: E402


class UniRigTest(anim_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "releasable"
    PRODUCES = "rig"

    def test_it_takes_a_mesh_and_runs_upstreams_three_commands_in_order(self):
        self.assertEqual(self.recipe["inputs"], ["mesh.glb"])
        labels, words, products = zip(*recipe_run.commands(self.recipe, Path("m.glb"), Path("w")))
        self.assertEqual(labels, ("skeleton", "skin", "merge"))
        # Upstream's scripts exit 0 whatever happened: each step is held to its file.
        self.assertEqual([path.name for path in products], ["skeleton.fbx", "skin.fbx", "rigged.glb"])
        self.assertEqual(words[0][:2], ["bash", "launch/inference/generate_skeleton.sh"])
        self.assertEqual(words[0][-2:], ["--seed", "12345"])
        # The skin stage reads the skeleton stage's file; the merge puts
        # the skinned result, not the bare skeleton, onto the caller's mesh.
        self.assertEqual(words[1][3], words[0][5])
        self.assertEqual(words[2][2:6], ["--source", words[1][5], "--target", "m.glb"])
        with self.assertRaises(ValueError):
            recipe_run.SCRIPT.refuse(dict(self.recipe, params={"seed": "-1"}))

    def test_the_checkpoints_are_the_ones_hugging_face_lists(self):
        pins = self.recipe["pins"]
        for name in ("skeleton_sha256", "skin_sha256"):
            self.assertRegex(pins[name], r"^[0-9a-f]{64}$")
        self.assertIn("cp311", pins["flash_attn_wheel"])
        self.assertIn("torch2.6", pins["flash_attn_wheel"])
        with self.assertRaises(ValueError):
            recipe_run.check(dict(self.recipe, pins=dict(pins, skin_sha256="abc")))

    def test_the_live_runs_failures_are_met_before_generate(self):
        # open3d needs libEGL to import, and merge.py imports open3d.
        self.assertIn("libEGL.so.1", recipe_run.LIBRARIES)
        source = (HERE / "run.py").read_text(encoding="utf-8")
        self.assertIn("py_env.system_libraries(LIBRARIES)", source)
        self.assertIn('"open3d"', source)
        # The full unpickle is allowed for the two hash-pinned checkpoints only.
        self.assertIn('{"skeleton_sha256": snapshot / SKELETON, "skin_sha256": snapshot / SKIN}', source)
        self.assertNotIn("weights_only=False", source)
        # The files the three scripts run are imported in the install stage.
        for name in ("run", "src.data.extract", "src.inference.merge"):
            self.assertIn(name, recipe_run.IMPORTS)
        self.assertIn('py_env.import_check(IMPORTS, cwd="upstream")', source)

    # --- the many-items form ---------------------------------------------

    def stage_meshes(self, names):
        """meshes.tar in place of mesh.glb, as the step before writes it."""
        (self.inputs / "mesh.glb").unlink(missing_ok=True)
        with tarfile.open(self.inputs / "meshes.tar", "w") as archive:
            for name in names:
                member = tarfile.TarInfo(f"{name}.glb")
                member.size = len(name)
                archive.addfile(member, io.BytesIO(name.encode()))

    def run_many(self, job):
        run = stages.Run(job, self.out, machine=lambda: "this machine")
        calls, rigged = [], []

        def rig(_recipe, mesh, work):
            rigged.append(mesh.stem)
            if mesh.stem.startswith("bad"):
                raise RuntimeError("upstream's `skin` step ended without writing skin.fbx")
            work.mkdir(parents=True, exist_ok=True)
            recipe_cases.write_glb(work / "rigged.glb")
            return {"peak_vram_bytes": 7, "peak_vram_source": "nvidia-smi samples of the whole card",
                    "timings": {"skeleton_s": 1.0, "skin_s": 2.0, "merge_s": 3.0}, "gpu": "Test GPU"}, work / "rigged.glb"

        def child(stage):
            calls.append(stage)
            if stage == "generate":
                with mock.patch.object(recipe_run, "rig", rig), mock.patch("traceback.print_exc"), \
                        mock.patch.object(anim, "validate_rig", return_value={"rig": {"joints": 3}}), \
                        mock.patch.object(batch, "gpu_name", return_value="Test GPU"):
                    return recipe_run.generate_many(run, self.inputs, many.form(run.recipe))
            if stage == "install":
                Path("upstream").mkdir(exist_ok=True)
                built = Path(self.script.python("generate"))
                built.parent.mkdir(parents=True, exist_ok=True)
                built.write_text("")
            if stage == "weights":
                Path("hf").mkdir(exist_ok=True)
            return {"name": "Test GPU", "total_vram_bytes": 8 * 10**9} if stage == "gpu" else {}

        return calls, rigged, self.script.orchestrate(run, self.inputs, child=child)

    def test_the_recipe_states_a_many_items_form_that_takes_a_mesh_archive(self):
        self.assertEqual(self.recipe["many"],
                         {"takes": {"kind": "mesh", "file": "meshes.tar", "replaces": "mesh.glb"},
                          "product": {"kind": "rig", "file": "rigs.tar", "of": "rigged.glb"}})
        text = (HERE / "recipe.ini").read_text(encoding="utf-8")
        self.assertIn("../batch_common/many.py", text)
        # The single form's own lists are what they were.
        self.assertEqual(self.recipe["inputs"], ["mesh.glb"])
        self.assertNotIn("rigs.tar", self.recipe["outputs"])

    def test_many_meshes_are_rigged_in_one_run_each_into_its_own_folder(self):
        self.stage_meshes(["owl", "fox", "bad-one"])
        job = self.pinned()
        calls, rigged, result = self.run_many(job)
        # Install and weights once, then one generate for every mesh.
        self.assertEqual(calls, ["gpu", "install", "weights", "generate"])
        self.assertEqual(rigged, ["bad-one", "fox", "owl"])
        self.assertEqual([(e["name"], e["state"]) for e in result["items"]],
                         [("bad-one", "failed"), ("fox", "finished"), ("owl", "finished")])
        self.assertEqual((result["form"], result["result"], result["finished"], result["failed"]),
                         ("many", "partial", 2, 1))
        self.assertIn("skin.fbx", result["items"][0]["error"])
        fox = result["items"][1]
        self.assertNotIn("gpu", fox)
        self.assertEqual((fox["peak_vram_bytes"], fox["timings"]["skin_s"]), (7, 2.0))
        self.assertEqual(result["peak_vram_bytes"], 7)
        for name in ("fox", "owl"):
            folder = self.out / "items" / name
            self.assertEqual(sorted(p.name for p in folder.iterdir()), ["result.json", "rigged.glb", "validation.json"])
            saved = json.loads((folder / "result.json").read_text())
            self.assertEqual((saved["item"], saved["state"], saved["licence"], saved["output_use"]),
                             (name, "finished", "MIT", "releasable"))
            self.assertEqual(saved["revisions"]["code"], job["recipe"]["pins"]["code"])
            self.assertEqual(saved["validation"], {"rig": {"joints": 3}})
            # The card as the single form gives it: an object, not a name.
            self.assertEqual(saved["gpu"], {"name": "Test GPU"})
        # The run's own files: the result and the archive the next step takes.
        names = sorted(p.name for p in self.out.iterdir() if p.is_file() and p.name != "progress.json")
        self.assertEqual(names, ["result.json", "rigs.tar"])
        with tarfile.open(self.out / "rigs.tar") as archive:
            self.assertEqual(archive.getnames(), ["items.json", "fox.glb", "owl.glb"])
        saved = json.loads((self.out / "result.json").read_text())
        self.assertEqual(saved, result)
        self.assertEqual((saved["recipe"], saved["licence"], saved["produces"]), ("unirig", "MIT", "rig"))
        self.assertEqual(saved["gpu"]["name"], "Test GPU")
        self.assertNotIn("validation", saved)
        # Again in the same folder: only the one that failed is tried.
        calls, rigged, again = self.run_many(job)
        self.assertEqual((calls, rigged), (["gpu", "generate"], ["bad-one"]))
        self.assertEqual([e.get("reused", False) for e in again["items"]], [False, True, True])

    def test_a_many_items_run_with_everything_restored_needs_no_gpu(self):
        self.stage_meshes(["fox"])
        job = self.pinned()
        self.run_many(job)
        calls, rigged, result = self.run_many(job)
        self.assertEqual((calls, rigged), ([], []))
        self.assertEqual((result["result"], result["items"][0]["reused"]), ("passed", True))
        self.assertIn("restored", result["gpu"]["note"])

    def test_a_many_items_run_where_nothing_was_rigged_ends_as_failed(self):
        self.stage_meshes(["bad"])
        job = self.pinned()
        _calls, _rigged, result = self.run_many(job)
        self.assertEqual((result["result"], result["product_archive"]), ("failed", None))
        self.assertFalse((self.out / "rigs.tar").exists())
        # What main returns is what the launcher records the run as.
        with self.environment(job), mock.patch.object(self.script, "orchestrate", return_value=result), \
                mock.patch("builtins.print"):
            self.assertEqual(self.MODULE.main([]), 1)
        with self.environment(job), mock.patch("builtins.print"), \
                mock.patch.object(self.script, "orchestrate", return_value=dict(result, result="partial")):
            self.assertEqual(self.MODULE.main([]), 0)

    def test_the_mesh_archive_takes_only_named_glbs(self):
        (self.inputs / "mesh.glb").unlink()
        with tarfile.open(self.inputs / "meshes.tar", "w") as archive:
            member = tarfile.TarInfo("../fox.glb")
            archive.addfile(member, io.BytesIO(b""))
        with self.assertRaisesRegex(ValueError, "NAME.glb"):
            self.run_many(self.pinned())
        self.assertFalse((self.out / "items").exists())


if __name__ == "__main__":
    unittest.main()

"""python -B -m unittest discover -s recipes/batch_common -p "test_many.py"

The many-items form: what an archive may hold, how the items are worked
through, and what the run says of them. No network and no process.
"""
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import many  # noqa: E402
import stages  # noqa: E402

DESCRIBED = {"takes": {"kind": "image", "file": "items.tar", "replaces": "source.png"},
             "product": {"kind": "mesh", "file": "meshes.tar", "of": "candidate.glb"}}
RECIPE = {
    "name": "demo", "checkpoint": "owner/model", "revision": "a" * 40, "pins": {"code": "b" * 40},
    "params": {"seed": "1"}, "output_use": "owner-accepted", "restriction": "Non-commercial use only.",
    "licence": "MIT", "licence_url": "https://example.test/licence", "gated": ["owner/gated"],
    "produces": "object-mesh", "unverified": ["runtime"], "many": DESCRIBED,
}
REVISIONS = {"owner/model": "a" * 40}
FILES = ("candidate.glb", "validation.json", "result.json")


def write_tar(path, members):
    """A tar of (name, bytes); bytes None makes a folder, a str a link."""
    with tarfile.open(path, "w") as archive:
        for name, data in members:
            member = tarfile.TarInfo(name)
            if data is None:
                member.type = tarfile.DIRTYPE
                archive.addfile(member)
            elif isinstance(data, str):
                member.type, member.linkname = tarfile.SYMTYPE, data
                archive.addfile(member)
            else:
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))


class Clock:
    """Time that moves only when a test moves it."""

    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


class ManyTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.inputs = self.root / "inputs"
        self.inputs.mkdir()
        self.out = self.root / "out"
        self.out.mkdir()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)
        self.form = many.form(RECIPE)

    def run_(self, **job):
        return stages.Run({"recipe": RECIPE, "colab_id": "b-test", **job}, self.out, machine=lambda: "here")

    def archive(self, members):
        write_tar(self.inputs / "items.tar", members)
        return self.form.unpack(self.inputs, self.root / "items")

    def test_a_recipe_without_the_form_has_none_and_the_form_names_plain_files(self):
        self.assertIsNone(many.form(dict(RECIPE, many=None)))
        self.assertIsNone(many.form({}))
        self.assertEqual((self.form.archive, self.form.single), ("items.tar", "source.png"))
        self.assertEqual((self.form.product_archive, self.form.product), ("meshes.tar", "candidate.glb"))
        self.assertFalse(self.form.staged(self.inputs))
        (self.inputs / "items.tar").write_bytes(b"")
        self.assertTrue(self.form.staged(self.inputs))
        for takes in ({"file": "../items.tar"}, {"file": "in/items.tar"}, {"replaces": ".."}):
            described = dict(DESCRIBED, takes=dict(DESCRIBED["takes"], **takes))
            with self.assertRaises(ValueError):
                many.form(dict(RECIPE, many=described))

    def test_an_archive_is_unpacked_into_named_items_in_name_order(self):
        items, missing = self.archive([("./", None), ("./owl.png", b"owl"), ("fox-2.png", b"fox"), ("a.b_c.png", b"x")])
        self.assertEqual([name for name, _ in items], ["a.b_c", "fox-2", "owl"])
        self.assertEqual(items[1][1].read_bytes(), b"fox")
        self.assertEqual(items[1][1].parent, self.root / "items")
        self.assertEqual(missing, [])
        # Unpacked again, what an earlier archive left is gone.
        items, _ = self.archive([("cat.png", b"cat")])
        self.assertEqual(sorted(p.name for p in (self.root / "items").iterdir()), ["cat.png"])

    def test_names_are_confined_and_only_plain_files_at_the_top_are_taken(self):
        for members in (
            [("../escape.png", b"x")],
            [("/abs.png", b"x")],
            [("sub/fox.png", b"x")],
            [("sub", None), ("fox.png", b"x")],
            [("fox.png", "owl.png")],
            [(".hidden.png", b"x")],
            [("fox y.png", b"x")],
            [("fox.PNG", b"x")],
            [("fox.jpg", b"x")],
            [("Thumbs.db", b"x")],
            [("-fox.png", b"x")],
            [("x" * 65 + ".png", b"x")],
            [(".png", b"x")],
        ):
            with self.assertRaises(ValueError, msg=members) as refused:
                self.archive(members)
            self.assertIn("NAME.png", str(refused.exception), members)
            self.assertFalse((self.root / "escape.png").exists())
        with self.assertRaisesRegex(ValueError, "twice"):
            self.archive([("fox.png", b"1"), ("./fox.png", b"2")])
        with self.assertRaisesRegex(ValueError, "holds no NAME.png"):
            self.archive([("./", None)])
        with self.assertRaisesRegex(ValueError, "more than 64"):
            self.archive([(f"i{n}.png", b"x") for n in range(65)])
        (self.inputs / "items.tar").write_bytes(b"not a tar at all")
        with self.assertRaisesRegex(ValueError, "not a tar archive"):
            self.form.unpack(self.inputs, self.root / "items")

    def test_the_archives_own_list_says_what_the_step_before_did_not_finish(self):
        listed = {"recipe": "before", "items": [{"name": "fox", "state": "finished"},
                                                 {"name": "owl", "state": "failed"},
                                                 {"name": "cat", "state": "not started"},
                                                 {"name": "bat", "state": "<script>"}]}
        items, missing = self.archive([("items.json", json.dumps(listed).encode()), ("fox.png", b"fox")])
        self.assertEqual([name for name, _ in items], ["fox"])
        self.assertEqual([(entry["name"], entry["state"]) for entry in missing],
                         [("bat", "not supplied"), ("cat", "not supplied"), ("owl", "not supplied")])
        self.assertIn("(failed)", missing[2]["reason"])
        # A state that is not one of ours is not repeated.
        self.assertIn("(unknown)", missing[0]["reason"])
        for bad in (b"[]", b"{", json.dumps({"items": [{"name": "../x", "state": "failed"}]}).encode(),
                    json.dumps({"items": [{"state": "failed"}]}).encode()):
            with self.assertRaisesRegex(ValueError, "not a list of items"):
                self.archive([("items.json", bad), ("fox.png", b"fox")])

    def make(self, fail=(), clock=None, seconds=10):
        made = []

        def make(name, source, folder):
            made.append(name)
            if clock:
                clock.now += seconds
            if name in fail:
                raise RuntimeError(f"no mesh\nfor {name} " + "x" * 400)
            (folder / "candidate.glb").write_bytes(source.read_bytes() + b" mesh")
            stages.write_json(folder / "validation.json", {"faces": 1})
            return {"peak_vram_bytes": 5 if name == "fox" else 9, "timings": {"sample_s": 1.5},
                    "validation": {"faces": 1}}

        return made, make

    def each(self, run, items, make, budget=None, clock=None):
        return many.each(run, items, many.key_for(RECIPE), make, budget or many.Budget(None, 0), FILES, REVISIONS,
                         clock=clock or Clock())

    def test_each_item_gets_its_own_outputs_and_one_failing_does_not_stop_the_next(self):
        items, _ = self.archive([("fox.png", b"fox"), ("owl.png", b"owl"), ("cat.png", b"cat")])
        run, clock = self.run_(), Clock()
        made, make = self.make(fail=("fox",), clock=clock)
        with unittest.mock.patch("traceback.print_exc"):
            entries = self.each(run, items, make, clock=clock)
        self.assertEqual(made, ["cat", "fox", "owl"])
        self.assertEqual([(e["name"], e["state"], e["seconds"]) for e in entries],
                         [("cat", "finished", 10), ("fox", "failed", 10), ("owl", "finished", 10)])
        for name in ("cat", "owl"):
            folder = self.out / "items" / name
            self.assertEqual(sorted(p.name for p in folder.iterdir()), sorted(FILES))
            saved = json.loads((folder / "result.json").read_text())
            # An item's own result carries what a single run's would.
            self.assertEqual((saved["item"], saved["state"], saved["recipe"]), (name, "finished", "demo"))
            self.assertEqual((saved["output_use"], saved["restriction"]),
                             ("owner-accepted", "Non-commercial use only."))
            self.assertEqual((saved["licence"], saved["gated"]), ("MIT", ["owner/gated"]))
            self.assertEqual(saved["revisions"], REVISIONS)
            self.assertEqual(saved["validation"], {"faces": 1})
            self.assertEqual(saved["peak_vram_bytes"], 9)
            self.assertTrue((self.out / "stages" / f"item-{name}.json").is_file())
        # The failure is the item's own: one line, and no product.
        failed = json.loads((self.out / "items" / "fox" / "result.json").read_text())
        self.assertEqual(failed["state"], "failed")
        self.assertTrue(failed["error"].startswith("RuntimeError: no mesh for fox"))
        self.assertLessEqual(len(failed["error"]), 300)
        self.assertEqual(failed["restriction"], "Non-commercial use only.")
        self.assertEqual(sorted(p.name for p in (self.out / "items" / "fox").iterdir()), ["result.json"])
        self.assertFalse((self.out / "stages" / "item-fox.json").exists())
        # The list is without each item's validation: that is its own file.
        self.assertNotIn("validation", entries[0])
        self.assertEqual(entries[1]["error"], failed["error"])

    def test_a_rerun_makes_only_what_is_not_proven_finished(self):
        items, _ = self.archive([("fox.png", b"fox"), ("owl.png", b"owl")])
        made, make = self.make(fail=("fox",))
        with unittest.mock.patch("traceback.print_exc"):
            self.each(self.run_(), items, make)
        self.assertEqual(many.pending(self.run_(), items, many.key_for(RECIPE)), ["fox"])
        made, make = self.make()
        entries = self.each(self.run_(), items, make)
        self.assertEqual(made, ["fox"])
        self.assertEqual([(e["name"], e["state"], e.get("reused", False)) for e in entries],
                         [("fox", "finished", False), ("owl", "finished", True)])
        self.assertEqual(many.pending(self.run_(), items, many.key_for(RECIPE)), [])
        # Another picture under the same name, or another setting, is another item.
        items, _ = self.archive([("fox.png", b"fox two"), ("owl.png", b"owl")])
        self.assertEqual(many.pending(self.run_(), items, many.key_for(RECIPE)), ["fox"])
        other = dict(RECIPE, params={"seed": "2"})
        self.assertEqual(many.pending(self.run_(), items, many.key_for(other)), ["fox", "owl"])
        # A product that is no longer what was recorded is made again.
        (self.out / "items" / "owl" / "candidate.glb").write_bytes(b"changed")
        self.assertEqual(many.pending(self.run_(), items, many.key_for(RECIPE)), ["fox", "owl"])
        # With nothing to make with, only the proven is reported finished.
        entries = self.each(self.run_(), items, None)
        self.assertEqual([e["state"] for e in entries], ["not started", "not started"])

    def test_an_items_result_gives_the_gpu_as_the_single_form_does(self):
        items, _ = self.archive([("fox.png", b"fox"), ("owl.png", b"owl")])
        run = self.run_()

        def make(name, source, folder):
            if name == "owl":
                raise RuntimeError("no mesh")
            (folder / "candidate.glb").write_bytes(b"mesh")
            stages.write_json(folder / "validation.json", {"faces": 1})
            # Some recipes' own work reports the card by its bare name.
            return {"peak_vram_bytes": 5, "gpu": "Test GPU"}

        def saved(name):
            return json.loads((self.out / "items" / name / "result.json").read_text())

        # What the gpu stage left in the working folder, as a single run
        # reads it: one recipe calls the image's Python `environment`.
        stages.write_json(Path("gpu.info.json"),
                          {"name": "Test GPU", "total_vram_bytes": 24 * 10**9, "environment": {"python": "3.12.3"}})
        with unittest.mock.patch("traceback.print_exc"):
            entries = self.each(run, items, make)
        card = {"name": "Test GPU", "total_vram_bytes": 24 * 10**9, "image": {"python": "3.12.3"}}
        # An object, for the item that finished and the one that failed.
        self.assertEqual(saved("fox")["gpu"], card)
        self.assertEqual((saved("owl")["state"], saved("owl")["gpu"]), ("failed", card))
        # The run's result names the card once, so its list of items does not.
        self.assertTrue(all("gpu" not in entry for entry in entries))
        self.assertEqual(entries[0]["peak_vram_bytes"], 5)
        # With no report to read, still an object, from what the work said.
        Path("gpu.info.json").unlink()
        self.assertEqual(many.card("Test GPU"), {"name": "Test GPU"})
        self.assertEqual(many.card(), {"name": ""})
        self.assertEqual(many.item_result(run, "fox", "finished", {"gpu": "Bare"}, REVISIONS)["gpu"], {"name": "Bare"})

    def test_an_item_that_cannot_finish_before_the_hard_stop_is_not_started(self):
        items, _ = self.archive([(f"{name}.png", name.encode()) for name in ("a", "b", "c", "d")])
        clock = Clock(1000.0)
        # 300 s to the stop, 90 kept back: 210 s of work. Each item takes 80.
        budget = many.Budget(1300.0, 100, clock=clock)
        made, make = self.make(clock=clock, seconds=80)
        entries = self.each(self.run_(), items, make, budget=budget, clock=clock)
        # a: 210 left, 100 allowed. b: 130 left, 80 * 1.25 = 100 needed.
        # c: 50 left, 100 needed: not started, and nor is d.
        self.assertEqual(made, ["a", "b"])
        self.assertEqual([e["state"] for e in entries], ["finished", "finished", "not started", "not started"])
        self.assertIn("50 s were left", entries[2]["reason"])
        self.assertIn("may take 100 s", entries[2]["reason"])
        self.assertFalse((self.out / "items" / "c").exists())
        # A slow item raises what the next is allowed, a failed one too.
        budget = many.Budget(None, 100)
        self.assertTrue(budget.allows())
        budget.took(40)
        budget.took(10)
        self.assertEqual(budget.needs(), 50)
        # With the first item's estimate longer than the run, nothing starts.
        late = many.Budget(1050.0, 100, clock=Clock(1000.0))
        self.assertFalse(late.allows())
        self.assertIn("0 s were left", late.reason())

    def test_the_hard_stop_is_the_earlier_of_the_jobs_and_the_launchers(self):
        self.assertIsNone(many.deadline({}, {}))
        self.assertEqual(many.deadline({"stop_at_unix": 50.0}, {}), 50.0)
        (self.root / "status.json").write_text(json.dumps({"deadline_unix": 40.5}))
        environment = {"MODELPNT_RUN_DIR": str(self.root)}
        self.assertEqual(many.deadline({"stop_at_unix": 50.0}, environment), 40.5)
        self.assertEqual(many.deadline({"stop_at_unix": 30}, environment), 30)
        (self.root / "status.json").write_text(json.dumps({"deadline_unix": "soon"}))
        self.assertEqual(many.deadline({"stop_at_unix": 50.0}, environment), 50.0)

    def test_the_result_lists_every_item_and_packs_the_finished_ones(self):
        items, missing = self.archive([
            ("items.json", json.dumps({"items": [{"name": "bat", "state": "failed"}]}).encode()),
            ("fox.png", b"fox"), ("owl.png", b"owl"), ("cat.png", b"cat")])
        run, clock = self.run_(), Clock()
        _made, make = self.make(fail=("cat",), clock=clock)
        with unittest.mock.patch("traceback.print_exc"):
            entries = self.each(run, items, make, clock=clock)
        result = many.result(run, self.form, entries + missing, REVISIONS, {"gpu": {"name": "Test GPU"}})
        saved = json.loads((self.out / "result.json").read_text())
        self.assertEqual(saved, result)
        self.assertEqual((saved["form"], saved["result"]), ("many", "partial"))
        self.assertEqual((saved["finished"], saved["failed"], saved["not_started"], saved["not_supplied"]),
                         (2, 1, 0, 1))
        self.assertEqual([(e["name"], e["state"]) for e in saved["items"]],
                         [("cat", "failed"), ("fox", "finished"), ("owl", "finished"), ("bat", "not supplied")])
        self.assertEqual((saved["items_s"], saved["peak_vram_bytes"]), (30, 9))
        # The run's own facts are a single run's: licence, restriction, pins.
        self.assertEqual((saved["output_use"], saved["restriction"], saved["licence"]),
                         ("owner-accepted", "Non-commercial use only.", "MIT"))
        self.assertEqual(saved["revisions"], REVISIONS)
        self.assertEqual(saved["product_archive"], "meshes.tar")
        self.assertIn("meshes.tar", saved["outputs"])
        with tarfile.open(self.out / "meshes.tar") as archive:
            self.assertEqual(archive.getnames(), ["items.json", "fox.glb", "owl.glb"])
            self.assertEqual(archive.extractfile("fox.glb").read(), b"fox mesh")
            listed = json.load(archive.extractfile("items.json"))
            self.assertTrue(all(member.isfile() for member in archive))
        self.assertEqual(listed["recipe"], "demo")
        self.assertIn({"name": "cat", "state": "failed"}, listed["items"])
        self.assertIn({"name": "bat", "state": "not supplied"}, listed["items"])
        self.assertEqual(many.exit_code(saved), 0)
        # The next recipe's form takes that archive as it is, and knows
        # what never reached it.
        after = many.Form({"takes": {"file": "meshes.tar", "replaces": "mesh.glb"},
                           "product": {"file": "rigs.tar", "of": "rigged.glb"}})
        (self.inputs / "meshes.tar").write_bytes((self.out / "meshes.tar").read_bytes())
        items, missing = after.unpack(self.inputs, self.root / "next")
        self.assertEqual([name for name, _ in items], ["fox", "owl"])
        self.assertEqual([entry["name"] for entry in missing], ["bat", "cat"])

    def test_a_run_where_no_item_finished_fails_and_writes_no_archive(self):
        items, _ = self.archive([("fox.png", b"fox")])
        run = self.run_()
        _made, make = self.make(fail=("fox",))
        with unittest.mock.patch("traceback.print_exc"):
            entries = self.each(run, items, make)
        result = many.result(run, self.form, entries, REVISIONS, {})
        self.assertEqual((result["result"], result["product_archive"], result["peak_vram_bytes"]),
                         ("failed", None, None))
        self.assertFalse((self.out / "meshes.tar").exists())
        self.assertEqual(many.exit_code(result), 1)
        self.assertEqual(many.exit_code({"result": "passed"}), 0)
        # A single run's result says nothing of the kind, and is not failed by it.
        self.assertEqual(many.exit_code({"outputs": {}}), 0)

    def test_a_private_study_recipe_has_no_many_items_form(self):
        items, _ = self.archive([("fox.png", b"fox")])
        out = self.root / "PRIVATE-study"
        out.mkdir()
        run = stages.Run({"recipe": dict(RECIPE, output_use="private-study")}, out, machine=lambda: "here")
        with self.assertRaisesRegex(ValueError, "private-study"):
            self.each(run, items, self.make()[1])
        self.assertEqual(list(out.iterdir()), [])


import unittest.mock  # noqa: E402

if __name__ == "__main__":
    unittest.main()

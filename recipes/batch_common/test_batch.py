"""python -B -m unittest discover -s recipes/batch_common"""
import io
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batch  # noqa: E402
import stages  # noqa: E402

WAITING = "UNVERIFIED: pin the upstream commit before the first run"


def recipe(**pins):
    return {"name": "demo", "checkpoint": "owner/model", "revision": "b" * 40, "inputs": ["source.png"],
            "output_use": "owner-accepted", "restriction": "A dependency is non-commercial.",
            "pins": pins, "params": {"seed": "7", "enhance": "false"}}


class BatchTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)

    def test_a_run_refuses_to_start_while_a_pin_it_needs_is_unverified(self):
        waiting = recipe(code=WAITING, flash_attn="2.7.4", runtime="UNVERIFIED: not measured")
        self.assertEqual(batch.waiting_pins(waiting, ["code", "flash_attn", "absent"]), ["absent", "code"])
        with self.assertRaises(PermissionError) as refused:
            batch.require_pins(waiting, ["code", "flash_attn"])
        self.assertIn("code in [pins] still begins with UNVERIFIED", str(refused.exception))
        self.assertIn("demo", str(refused.exception))
        # What the run does not use may stay unmeasured.
        batch.require_pins(waiting, ["flash_attn"])
        ready = recipe(code="a" * 40, flash_attn="2.7.4")
        batch.require_pins(ready, ["code", "flash_attn"])
        # A pinned value still has to be a plain one: it reaches a command line.
        with self.assertRaises(ValueError):
            batch.require_pins(recipe(code="abc; rm -rf /"), ["code"])
        with self.assertRaises(ValueError):
            batch.commit(recipe(code="v1.0"), "code")
        self.assertEqual(batch.commit(ready, "code"), "a" * 40)

    def test_an_unwritten_recipe_and_an_excluded_territory_are_refused_in_words(self):
        with self.assertRaises(NotImplementedError) as refused:
            batch.not_implemented(recipe(), "upstream has no one-shot command")
        self.assertEqual(str(refused.exception),
                         "recipe demo is not implemented: upstream has no one-shot command")
        unconfirmed = recipe()
        with self.assertRaises(PermissionError):
            batch.check_territory(unconfirmed, "the European Union")
        confirmed = dict(unconfirmed, params={"eligible_territory": "confirmed"})
        batch.check_territory(confirmed, "the European Union")
        with self.assertRaises(PermissionError):
            batch.check_territory(dict(confirmed, output_use="releasable"), "the European Union")

    def test_params_are_checked_and_revisions_leave_out_what_is_unverified(self):
        demo = recipe(code="a" * 40, runtime="UNVERIFIED: not measured")
        self.assertEqual(batch.number(demo, "seed", 0, 10), 7)
        with self.assertRaises(ValueError):
            batch.number(demo, "seed", 8, 10)
        self.assertFalse(batch.flag(demo, "enhance"))
        self.assertEqual(batch.choice(demo, "variant", ("V3", "V3-1.1")), "V3")
        with self.assertRaises(ValueError):
            batch.flag(dict(demo, params={"enhance": "yes"}), "enhance")
        self.assertEqual(batch.revisions(demo), {"owner/model": "b" * 40, "code": "a" * 40})

    def test_the_run_key_follows_the_inputs_and_the_settings(self):
        demo = recipe(code="a" * 40)
        with self.assertRaises(FileNotFoundError):
            batch.run_key(demo, self.root)
        (self.root / "source.png").write_bytes(b"one")
        first = batch.run_key(demo, self.root)
        self.assertEqual(first, batch.run_key(demo, self.root))
        self.assertNotEqual(first, batch.run_key(dict(demo, params={"seed": "8"}), self.root))
        (self.root / "source.png").write_bytes(b"two")
        self.assertNotEqual(first, batch.run_key(demo, self.root))

    def test_a_session_prepares_once_and_its_jobs_neither_install_nor_hash_the_shared_weights_again(self):
        demo = dict(recipe(code="a" * 40), inputs=["source.png", "weights.bin"], licence="demo", licence_url="",
                    gated=False)
        ran, warmed = [], []

        def child(stage):
            ran.append(stage)
            if stage == "generate":
                (self.root / "job-out" / "out.bin").write_bytes(b"made")
            return {"name": "card"} if stage == "gpu" else {}

        script = batch.Script(self.root / "run.py", "Demo.", {"gpu": None, "install": None, "weights": None,
                                                               "generate": None},
                              "out.bin", lambda r: ["code"], mesh=False,
                              warm=lambda run, inputs: warmed.append(1) or {"pid": 9})
        inputs = self.root / "weights-in"
        inputs.mkdir()
        (inputs / "weights.bin").write_bytes(b"heavy")
        session = self.root / "session"
        (session / "prepare" / "out").mkdir(parents=True)
        prep = stages.Run({"recipe": demo, "session_dir": str(session)}, session / "prepare" / "out",
                          machine=lambda: "m", cache=None)
        prepared = script.session_prepare(prep, inputs, child)
        self.assertEqual(ran, ["gpu", "install", "weights"])
        # Each stage's own timing, as result.json shows it.
        self.assertEqual(sorted(prepared["stages"]), ["install", "weights"])
        self.assertFalse(prepared["stages"]["install"]["skipped"])
        self.assertEqual(warmed, [1])
        self.assertEqual(prepared["digests"], {"weights.bin": stages.sha256(inputs / "weights.bin")})
        self.assertEqual(prepared["serving"], {"pid": 9})
        # A job on the session: its own input and the session's weights.
        ran.clear()
        job_inputs = self.root / "job-in"
        job_inputs.mkdir()
        (job_inputs / "source.png").write_bytes(b"picture")
        (job_inputs / "weights.bin").write_bytes(b"heavy")
        (self.root / "job-out").mkdir()
        job = stages.Run({"recipe": demo, "session_dir": str(session)}, self.root / "job-out",
                         machine=lambda: "m", cache=None)
        with mock.patch.object(stages, "sha256", wraps=stages.sha256) as hashed:
            result = script.orchestrate(job, job_inputs, child)
        self.assertEqual(ran, ["generate"])
        read = [Path(c.args[0]) for c in hashed.call_args_list]
        self.assertEqual([p.name for p in read if p.parent == job_inputs], ["source.png"])
        self.assertEqual(result["gpu"]["note"], "checked once by the session's preparation")
        # The key is the one a run of its own would compute for these bytes.
        self.assertEqual(batch.run_key(demo, job_inputs, prepared["digests"]), batch.run_key(demo, job_inputs))
        # A run of its own is not a session's job, whatever lies around.
        self.assertIsNone(batch.session_prepared({"recipe": demo}))

    def test_a_card_below_the_compute_capability_is_refused(self):
        class Cuda:
            def get_device_capability(self, _index):
                return (7, 5)

        class Torch:
            cuda = Cuda()

        self.assertEqual(batch.check_capability(Torch(), (7, 0)), [7, 5])
        with self.assertRaises(RuntimeError) as refused:
            batch.check_capability(Torch(), (8, 0))
        self.assertIn("needs CUDA compute capability 8.0; this card has 7.5", str(refused.exception))

    def test_code_is_checked_out_at_one_commit_and_installed_from_what_is_there(self):
        calls = []
        call = lambda command, cwd=None: calls.append((command, cwd))  # noqa: E731
        with self.assertRaises(ValueError):
            batch.checkout("upstream", "https://example.test/x.git", "main", call=call)
        batch.checkout("upstream", "https://example.test/x.git", "a" * 40, call=call)
        self.assertEqual(calls[0][0], ["git", "init", "upstream"])
        self.assertEqual(calls[1][0][-3:], ["--depth=1", "https://example.test/x.git", "a" * 40])
        self.assertEqual(calls[2][0][-3:], ["checkout", "--detach", "a" * 40])
        folder = self.root / "upstream"
        folder.mkdir()
        with self.assertRaises(RuntimeError):
            batch.install_upstream(folder, call=call)
        (folder / "requirements.txt").write_text("")
        calls.clear()
        self.assertEqual(batch.install_upstream(folder, call=call), {"installed": ["requirements.txt"]})
        self.assertEqual(calls[0][0][-2:], ["-r", "requirements.txt"])
        self.assertEqual(calls[0][1], str(folder))
        with self.assertRaises(RuntimeError):
            batch.install_upstream(folder, package=True, call=call)
        (folder / "pyproject.toml").write_text("")
        self.assertEqual(batch.install_upstream(folder, package=True, call=call)["installed"],
                         ["requirements.txt", "package"])

    def test_pinned_weights_become_the_only_snapshot_upstream_can_find(self):
        seen = {}

        def download(repo, **options):
            seen.update(options, repo=repo)
            return "snapshot"

        batch.fetch_snapshot("owner/model", "b" * 40, patterns=["shape/*"], download=download)
        self.assertEqual((seen["repo"], seen["revision"], seen["allow_patterns"]), ("owner/model", "b" * 40, ["shape/*"]))
        # No token is ever offered: a gated repository is staged, not fetched.
        self.assertIs(seen["token"], False)
        cache = self.root / "hf" / "hub" / "models--owner--model"
        self.assertEqual(Path(seen["cache_dir"]), cache.parent)
        self.assertEqual((cache / "refs" / "main").read_text(), "b" * 40)
        with self.assertRaises(ValueError):
            batch.fetch_snapshot("owner/model", "main", download=download)
        with self.assertRaises(ValueError):
            batch.fetch_snapshot("../model", "b" * 40, download=download)

        (self.root / "config.json").write_bytes(b"{}")
        folder = batch.seed_files("owner/gated", "c" * 40, {"config.json": self.root / "config.json"})
        self.assertEqual((folder / "config.json").read_bytes(), b"{}")
        self.assertEqual(folder.parent.parent.name, "models--owner--gated")
        self.assertEqual(batch.git_blob(self.root / "config.json"), "9e26dfeeb6e641a33dae4961196235bdb965b21b")
        with self.assertRaises(ValueError):
            batch.seed_files("owner/gated", "c" * 40, {"../config.json": self.root / "config.json"})

    def archive(self, members):
        path = self.root / "gated.tar"
        with tarfile.open(path, "w") as archive:
            for name, kind in members:
                info = tarfile.TarInfo(name)
                info.type, info.size = kind, 4 if kind == tarfile.REGTYPE else 0
                info.linkname = "/etc/passwd" if kind == tarfile.SYMTYPE else ""
                archive.addfile(info, io.BytesIO(b"data") if kind == tarfile.REGTYPE else None)
        return path

    def test_a_staged_archive_is_unpacked_only_if_it_holds_plain_files_inside(self):
        good = self.archive([("vae", tarfile.DIRTYPE), ("vae/model.safetensors", tarfile.REGTYPE),
                             ("./config.json", tarfile.REGTYPE)])
        report = batch.seed_archive("owner/gated", "c" * 40, good)
        self.assertEqual((report["files"], len(report["archive_sha256"])), (2, 64))
        folder = batch.snapshot_folder("owner/gated", "c" * 40)
        self.assertEqual((folder / "vae" / "model.safetensors").read_bytes(), b"data")
        self.assertTrue((folder / "config.json").is_file())
        self.assertEqual((folder.parent.parent / "refs" / "main").read_text(), "c" * 40)
        for members in ([("../escape", tarfile.REGTYPE)], [("/abs", tarfile.REGTYPE)],
                        [("link", tarfile.SYMTYPE)], []):
            with self.assertRaises(ValueError):
                batch.seed_archive("owner/gated", "d" * 40, self.archive(members))
        self.assertFalse((self.root / "escape").exists())

    def test_an_upstream_command_is_timed_and_its_peak_memory_sampled(self):
        samples = iter([5 * 2**20, None, 9 * 2**20, 7 * 2**20])
        facts = batch.run_measured([sys.executable, "-c", "pass"], sample=lambda: next(samples, None), interval=5)
        self.assertEqual(facts["peak_vram_bytes"], 5 * 2**20)
        self.assertIn("nvidia-smi", facts["peak_vram_source"])
        self.assertGreaterEqual(facts["timings"]["command_s"], 0)
        # Nothing to sample is recorded as unknown, not as zero.
        self.assertIsNone(batch.run_measured([sys.executable, "-c", "pass"], sample=lambda: None)["peak_vram_bytes"])
        with self.assertRaises(RuntimeError) as failed:
            batch.run_measured([sys.executable, "-c", "raise SystemExit(3)"], sample=lambda: None)
        self.assertIn("exit code 3", str(failed.exception))

    def test_the_product_is_the_one_file_upstream_wrote_or_a_tar_of_all_of_them(self):
        made = self.root / "made"
        (made / "0").mkdir(parents=True)
        with self.assertRaises(RuntimeError):
            batch.only(made, "*.glb")
        with self.assertRaises(RuntimeError):
            batch.pack(made, self.root / "all.tar")
        (made / "0" / "mesh.glb").write_bytes(b"glb")
        self.assertEqual(batch.only(made, "*.glb").name, "mesh.glb")
        before = batch.matching(made, "*.glb")
        (made / "new.glb").write_bytes(b"new")
        self.assertEqual(batch.only_new(made, "*.glb", before).name, "new.glb")
        with self.assertRaises(RuntimeError):
            batch.only(made, "*.glb")
        with self.assertRaises(RuntimeError):
            batch.only_new(made, "*.glb", batch.matching(made, "*.glb"))
        report = batch.pack(made, self.root / "all.tar")
        self.assertEqual(report, {"packed": {"0/mesh.glb": 3, "new.glb": 3}})
        with tarfile.open(self.root / "all.tar") as archive:
            self.assertEqual(archive.getnames(), ["0/mesh.glb", "new.glb"])

    def test_a_stub_refuses_whatever_is_pinned(self):
        stub = batch.Stub("A demo.\n", "upstream has no one-shot command")
        job = self.root / "job.json"
        stages.write_json(job, {"recipe": recipe(code="a" * 40)})
        environment = {"MODELPNT_JOB": str(job), "MODELPNT_OUT_DIR": str(self.root), "MODELPNT_INPUT_DIR": "."}
        with mock.patch.dict(os.environ, environment), self.assertRaises(NotImplementedError):
            stub.main([])
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["job.json"])


if __name__ == "__main__":
    unittest.main()

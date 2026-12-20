"""python -B -m unittest discover -s tests -p "test_*.py"

The launcher modelpnt copies into a detached Colab run or a RunPod batch
Pod, exercised here with a stand-in for Cloud Storage. Nothing reaches the network.
"""
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import unittest
import urllib.error
from unittest import mock

SOURCE = Path(__file__).resolve().parents[1] / "src" / "colab_launcher.py"
spec = importlib.util.spec_from_file_location("colab_launcher", SOURCE)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)

TOKEN = "ya29.planted-token"
GCE_ZONE = launcher.gce_zone


def ranged(request, data):
    """The bytes a request's Range header asks for, as Cloud Storage gives them."""
    asked = request.get_header("Range")
    if not asked:
        return data
    start, end = (int(part) for part in asked.removeprefix("bytes=").split("-"))
    return data[start:end + 1]


class Bucket:
    """Objects by full name, behind the three calls the launcher makes."""

    def __init__(self, objects=None, fail=None):
        self.objects = dict(objects or {})
        self.fail = fail
        self.requests = []

    def __call__(self, request, timeout=None):
        self.requests.append(request)
        if request.get_header("Authorization") != "Bearer " + TOKEN:
            raise AssertionError("request without the token")
        if self.fail:
            raise urllib.error.HTTPError(request.full_url, self.fail, "secret body", {}, io.BytesIO(b"secret body"))
        url = urllib.request.urlparse(request.full_url)
        query = urllib.parse.parse_qs(url.query)
        if url.path.startswith("/upload/"):
            body = request.data.read()
            assert request.get_header("Content-length") == str(len(body))
            self.objects[query["name"][0]] = body
            return io.BytesIO(b"{}")
        if query.get("alt") == ["media"]:
            name = urllib.parse.unquote(url.path.split("/o/", 1)[1])
            if name not in self.objects:
                raise urllib.error.HTTPError(request.full_url, 404, "nope", {}, io.BytesIO())
            return io.BytesIO(ranged(request, self.objects[name]))
        prefix = query["prefix"][0]
        items = [{"name": n, "size": str(len(d))} for n, d in sorted(self.objects.items()) if n.startswith(prefix)]
        return io.BytesIO(json.dumps({"items": items}).encode())


import urllib.parse  # noqa: E402
import urllib.request  # noqa: E402


class LauncherTest(unittest.TestCase):
    def setUp(self):
        # A test that forgets its stand-in fails here, not on the network.
        offline = mock.patch.object(launcher.urllib.request, "urlopen", side_effect=AssertionError("network"))
        offline.start()
        self.addCleanup(offline.stop)
        # Not a Google machine, unless a test says where it is.
        self.zone = None
        nowhere = mock.patch.object(launcher, "gce_zone", lambda: self.zone)
        nowhere.start()
        self.addCleanup(nowhere.stop)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.run_dir = Path(folder.name) / "c-1"
        self.run_dir.mkdir()

    def job(self, workload, **changes):
        job = {"colab_id": "c-1", "entry": "workload.py", "stop_at_unix": time.time() + 60, "max_run_s": 60,
               "out_name": "out", "bucket": None, "prefix": None, "inputs": [], "output_use": "", "poll_s": 0.05}
        job.update(changes)
        (self.run_dir / "job.json").write_text(json.dumps(job))
        (self.run_dir / "workload.py").write_text(workload)
        return job

    def status(self):
        return json.loads((self.run_dir / "status.json").read_text())

    def test_local_transfer_restores_binary_inputs_without_storage(self):
        self.job("from pathlib import Path\nassert Path('../inputs/view.png').read_bytes() == bytes([0, 255])",
                 local_transfer=True, inputs=["view.png"])
        packed = self.run_dir.with_name("c-1.inputs") / "view.png"
        packed.parent.mkdir()
        packed.write_bytes(bytes([0, 255]))
        with mock.patch.object(launcher, "Store", side_effect=AssertionError("storage")):
            self.assertEqual(launcher.watch(self.run_dir, lambda: ""), 0)
        self.assertFalse(packed.exists())
        self.assertEqual(self.status()["storage"]["state"], "local")
        self.assertEqual(launcher.watch(self.run_dir, TOKEN), 1)

    def test_a_workload_runs_to_its_end_and_its_log_is_kept(self):
        self.job("import os, pathlib\n"
                 "out = pathlib.Path(os.environ['MODELPNT_OUT_DIR'])\n"
                 "(out / 'stages').mkdir()\n"
                 "(out / 'progress.json').write_text('{\"stage\": \"generate\"}')\n"
                 "(out / 'stages' / 'generate.json').write_text('{}')\n"
                 "(out / 'answer.txt').write_text('42')\n"
                 f"print('hello from the workload', '{TOKEN}' in ''.join(os.environ.values()))\n")
        # A token with no bucket is not used, and never reaches the workload.
        self.assertEqual(launcher.watch(self.run_dir, TOKEN), 0)
        status = self.status()
        self.assertEqual((status["state"], status["exit_code"], status["stage"]), ("finished", 0, "generate"))
        self.assertEqual(status["storage"]["state"], "off")
        report = launcher.report(self.run_dir, 4000, "answer.txt")
        self.assertEqual(report["state"], "finished")
        self.assertEqual(report["stages_done"], ["generate"])
        self.assertIn("hello from the workload False", report["stdout"])
        self.assertEqual(report["file"]["bytes"], 2)
        self.assertEqual(report["file"]["base64"], "NDI=")
        self.assertIn({"name": "answer.txt", "bytes": 2}, report["outputs"])
        self.assertNotIn("stdout", launcher.report(self.run_dir))

    def test_a_failing_workload_is_reported_failed(self):
        self.job("import sys\nsys.exit(3)\n")
        self.assertEqual(launcher.watch(self.run_dir, ""), 1)
        self.assertEqual((self.status()["state"], self.status()["exit_code"]), ("failed", 3))

    def test_the_workload_is_stopped_at_the_hard_stop_time(self):
        self.job("import time\ntime.sleep(120)\n", max_run_s=1)
        started = time.time()
        self.assertEqual(launcher.watch(self.run_dir, ""), 1)
        self.assertLess(time.time() - started, 30)
        status = self.status()
        self.assertEqual(status["state"], "deadline")
        self.assertLessEqual(status["deadline_unix"] - status["started_unix"], 1.001)
        # The earlier of the two limits wins, whichever clock is wrong.
        self.job("import time\ntime.sleep(120)\n", max_run_s=3600, stop_at_unix=time.time() + 1)
        self.assertEqual(launcher.watch(self.run_dir, ""), 1)
        self.assertEqual(self.status()["state"], "deadline")

    def test_inputs_and_earlier_outputs_are_restored_and_new_ones_uploaded(self):
        bucket = Bucket({"art/p/inputs/dino/config.json": b"{}", "art/p/out/stages/install.json": b"{}",
                         "art/p/out/../escape": b"x", "art/other/out/x": b"no"})
        self.job("import os, pathlib\n"
                 "run = pathlib.Path(os.environ['MODELPNT_RUN_DIR'])\n"
                 "assert (run / 'inputs' / 'dino' / 'config.json').read_text() == '{}'\n"
                 "assert (run / 'out' / 'stages' / 'install.json').exists()\n"
                 "(run / 'out' / 'candidate.glb').write_bytes(b'glb')\n",
                 bucket="b", prefix="art/p", inputs=["dino/config.json"])
        with mock.patch.object(launcher.urllib.request, "urlopen", bucket):
            self.assertEqual(launcher.watch(self.run_dir, TOKEN), 0)
        status = self.status()
        self.assertEqual(status["storage"]["state"], "ok")
        self.assertEqual(status["storage"]["restored"], 1)
        self.assertEqual(bucket.objects["art/p/out/candidate.glb"], b"glb")
        self.assertIn("art/p/out/run.log", bucket.objects)
        self.assertEqual(json.loads(bucket.objects["art/p/out/status.json"])["state"], "finished")
        self.assertFalse((self.run_dir.parent / "escape").exists())
        # The token is in no file of the run and no uploaded object.
        for path in self.run_dir.rglob("*"):
            if path.is_file():
                self.assertNotIn(TOKEN.encode(), path.read_bytes(), path)
        self.assertFalse(any(TOKEN.encode() in data for data in bucket.objects.values()))

    def test_a_large_input_arrives_in_ranges_at_once_whole_and_with_its_progress(self):
        weights = bytes(range(256)) * 41  # 10496 bytes: eleven ranges of 1000
        small = b"{}"
        bucket = Bucket({"art/p/inputs/w/model.bin": weights, "art/p/inputs/cfg.json": small})
        flaky, seen = [3], []
        real = bucket.__call__

        def sometimes(request, timeout=None):
            # The first ranges asked for fail once each with a code worth
            # retrying; the run still gets every byte, in place.
            if request.get_header("Range") and flaky[0]:
                flaky[0] -= 1
                raise urllib.error.HTTPError(request.full_url, 503, "secret body", {}, io.BytesIO(b"x"))
            return real(request, timeout)

        store = launcher.Store("b", "art/p", TOKEN)
        wanted = [("inputs/w/model.bin", self.run_dir / "in" / "w" / "model.bin", len(weights)),
                  ("inputs/cfg.json", self.run_dir / "in" / "cfg.json", len(small))]
        with mock.patch.object(launcher.urllib.request, "urlopen", sometimes), \
                mock.patch.object(launcher.time, "sleep", lambda _s: None):
            facts = launcher.fetch_all(store, wanted, seen.append, streams=4, part=1000, sleep=lambda _s: None)
        self.assertEqual((self.run_dir / "in" / "w" / "model.bin").read_bytes(), weights)
        self.assertEqual((self.run_dir / "in" / "cfg.json").read_bytes(), small)
        self.assertEqual([p.name for p in (self.run_dir / "in" / "w").iterdir()], ["model.bin"])
        ranged = [r.get_header("Range") for r in bucket.requests if r.get_header("Range")]
        self.assertEqual(len(ranged), 11)
        self.assertIn("bytes=10000-10495", ranged)
        self.assertEqual((facts["bytes"], facts["of_bytes"], facts["files"], facts["of_files"]),
                         (len(weights) + 2, len(weights) + 2, 2, 2))
        self.assertEqual(seen[-1], facts)
        # A range refused for good fails the whole restore by its code, and
        # no file of the final name is left half written.
        bucket = Bucket({"art/p/inputs/w/model.bin": weights})
        bucket.fail = 403
        target = self.run_dir / "again" / "model.bin"
        with mock.patch.object(launcher.urllib.request, "urlopen", bucket):
            with self.assertRaises(launcher.StoreError) as raised:
                launcher.fetch_all(store, [("inputs/w/model.bin", target, len(weights))], streams=2, part=1000,
                                   sleep=lambda _s: None)
        self.assertEqual(raised.exception.code, 403)
        self.assertFalse(target.exists())

    def test_a_run_reports_how_its_restore_went(self):
        bucket = Bucket({"art/p/inputs/cfg.json": b"{}"})
        self.job("pass\n", bucket="b", prefix="art/p", inputs=["cfg.json"])
        with mock.patch.object(launcher.urllib.request, "urlopen", bucket):
            self.assertEqual(launcher.watch(self.run_dir, TOKEN), 0)
        restore = self.status()["storage"]["restore"]
        self.assertEqual((restore["bytes"], restore["files"], restore["of_files"]), (2, 1, 1))

    CHECK_MESH = ("import os, pathlib\n"
                  "inputs = pathlib.Path(os.environ['MODELPNT_INPUT_DIR'])\n"
                  "data = (inputs / 'mesh.glb').read_bytes()\n"
                  "(pathlib.Path(os.environ['MODELPNT_OUT_DIR']) / 'retopo.glb').write_bytes(data + b'+retopo')\n")

    def chained(self, **source):
        link = {"run": "c-0", "prefix": "art/p/1-mesh", "out_name": "out", "file": "candidate.glb", "as": "mesh.glb"}
        link.update(source)
        return self.job(self.CHECK_MESH, bucket="b", prefix="art/p/2-retopo", inputs=["mesh.glb"], input_from=link)

    def test_a_step_takes_the_product_of_the_step_before_from_this_machine(self):
        before = self.run_dir.parent / "c-0" / "out"
        before.mkdir(parents=True)
        (before / "candidate.glb").write_bytes(b"local mesh")
        # The bucket holds an older product: the one on the disk is used.
        bucket = Bucket({"art/p/1-mesh/out/candidate.glb": b"stale"})
        self.chained()
        with mock.patch.object(launcher.urllib.request, "urlopen", bucket):
            self.assertEqual(launcher.watch(self.run_dir, TOKEN), 0)
        self.assertEqual(bucket.objects["art/p/2-retopo/out/retopo.glb"], b"local mesh+retopo")
        # Kept under this step's own inputs, so it can be run again alone.
        self.assertEqual(bucket.objects["art/p/2-retopo/inputs/mesh.glb"], b"local mesh")

    def test_a_step_fetches_the_product_from_the_bucket_when_that_run_was_elsewhere(self):
        bucket = Bucket({"art/p/1-mesh/out/candidate.glb": b"bucket mesh"})
        self.chained()
        with mock.patch.object(launcher.urllib.request, "urlopen", bucket):
            self.assertEqual(launcher.watch(self.run_dir, TOKEN), 0)
        self.assertEqual(bucket.objects["art/p/2-retopo/out/retopo.glb"], b"bucket mesh+retopo")
        self.assertEqual(bucket.objects["art/p/2-retopo/inputs/mesh.glb"], b"bucket mesh")

    def test_a_step_with_no_product_to_take_fails_and_names_what_is_missing(self):
        self.chained()
        with mock.patch.object(launcher.urllib.request, "urlopen", Bucket()):
            self.assertEqual(launcher.watch(self.run_dir, TOKEN), 1)
        status = self.status()
        self.assertEqual((status["state"], status["reason"]),
                         ("failed", "the step before left no candidate.glb to work on"))
        # A link that reaches outside the run is refused before anything is read.
        for bad in ({"as": "../mesh.glb"}, {"file": "../../x"}, {"run": "../c-0"}, {"out_name": ".."}):
            self.chained(**bad)
            with mock.patch.object(launcher.urllib.request, "urlopen", Bucket()):
                self.assertEqual(launcher.watch(self.run_dir, TOKEN), 1)
            self.assertEqual(self.status()["reason"], "unexpected input name", bad)

    def test_a_cancelled_run_is_stopped_and_ends_interrupted(self):
        self.job("import os, pathlib, time\n"
                 "(pathlib.Path(os.environ['MODELPNT_RUN_DIR']) / 'cancel').write_text('')\n"
                 "time.sleep(120)\n")
        started = time.time()
        self.assertEqual(launcher.watch(self.run_dir, ""), 1)
        self.assertLess(time.time() - started, 30)
        self.assertEqual((self.status()["state"], self.status()["reason"]), ("interrupted", "cancelled"))

    def test_a_missing_input_fails_the_run_with_a_code_not_a_body(self):
        self.job("print('never')\n", bucket="b", prefix="art/p", inputs=["source.png"])
        with mock.patch.object(launcher.urllib.request, "urlopen", Bucket()):
            self.assertEqual(launcher.watch(self.run_dir, TOKEN), 1)
        status = self.status()
        self.assertEqual((status["state"], status["reason"]), ("failed", "restore failed (404)"))
        self.job("print('never')\n", inputs=["source.png"])
        self.assertEqual(launcher.watch(self.run_dir, ""), 1)
        self.assertIn("bucket", self.status()["reason"])

    SHARED_WORKLOAD = ("import os, pathlib\n"
                       "inputs = pathlib.Path(os.environ['MODELPNT_INPUT_DIR'])\n"
                       "data = (inputs / 'data.tar.gz').read_bytes()\n"
                       "(pathlib.Path(os.environ['MODELPNT_OUT_DIR']) / 'seen.txt').write_bytes(data)\n")

    def shared_job(self, shared, prefix="play/build-2", **recipe):
        """A run whose run.json names `shared`, and the bucket it reads."""
        described = {"command": ["./app"], **({} if shared is None else {"shared": shared})}
        bucket = Bucket({f"{prefix}/inputs/run.json": json.dumps(described).encode(),
                         "play/data-1/inputs/data.tar.gz": b"the data", "play/build-1/out/report.json": b"secret"})
        self.job(self.SHARED_WORKLOAD, bucket="b", prefix=prefix, inputs=["run.json"],
                 recipe={"shared_from": "run.json", **recipe})
        return bucket

    def watch_with(self, bucket):
        with mock.patch.object(launcher.urllib.request, "urlopen", bucket):
            code = launcher.watch(self.run_dir, TOKEN)
        return code, self.status()

    def test_a_shared_input_is_read_from_another_prefix_and_held_to_its_sha256(self):
        digest = launcher.hashlib.sha256(b"the data").hexdigest()
        bucket = self.shared_job({"data.tar.gz": {"prefix": "play/data-1", "sha256": digest}})
        code, status = self.watch_with(bucket)
        self.assertEqual((code, status["state"]), (0, "finished"))
        self.assertEqual(bucket.objects["play/build-2/out/seen.txt"], b"the data")
        self.assertEqual(status["storage"]["shared"],
                         [{"name": "data.tar.gz", "prefix": "play/data-1", "sha256": digest, "bytes": 8}])
        # Read in place: the run's own prefix gets no copy, and nothing is
        # written under the prefix the data is kept in.
        self.assertNotIn("play/build-2/inputs/data.tar.gz", bucket.objects)
        self.assertEqual([n for n in bucket.objects if n.startswith("play/data-1/")],
                         ["play/data-1/inputs/data.tar.gz"])
        # A second run under another prefix reads the same object.
        bucket.objects["play/build-3/inputs/run.json"] = bucket.objects["play/build-2/inputs/run.json"]
        self.job(self.SHARED_WORKLOAD, bucket="b", prefix="play/build-3", inputs=["run.json"],
                 recipe={"shared_from": "run.json"})
        self.assertEqual(self.watch_with(bucket)[0], 0)
        self.assertEqual(bucket.objects["play/build-3/out/seen.txt"], b"the data")

    def test_a_shared_input_with_other_bytes_or_none_ends_the_run_before_it_starts(self):
        wrong = "0" * 64
        bucket = self.shared_job({"data.tar.gz": {"prefix": "play/data-1", "sha256": wrong}})
        code, status = self.watch_with(bucket)
        self.assertEqual((code, status["state"], status["reason"]),
                         (1, "failed", "wrong SHA-256 for shared input data.tar.gz"))
        # The wrong bytes are not left for a later stage to find.
        self.assertFalse((self.run_dir / "inputs" / "data.tar.gz").exists())
        self.assertNotIn("play/build-2/out/seen.txt", bucket.objects)
        bucket = self.shared_job({"data.tar.gz": {"prefix": "play/nowhere", "sha256": wrong}})
        code, status = self.watch_with(bucket)
        self.assertEqual((code, status["state"]), (1, "failed"))
        self.assertIn("no shared input data.tar.gz", status["reason"])

    def test_a_shared_input_can_name_only_a_staged_input_of_the_same_bucket(self):
        digest = launcher.hashlib.sha256(b"secret").hexdigest()
        ok = {"prefix": "play/data-1", "sha256": digest}
        for shared in ({"data.tar.gz": dict(ok, prefix="play/build-1/out/..")},
                       {"data.tar.gz": dict(ok, prefix="../other-bucket")},
                       {"data.tar.gz": dict(ok, prefix="/play")},
                       {"data.tar.gz": dict(ok, prefix="play//data-1")},
                       {"data.tar.gz": dict(ok, prefix=".hidden")},
                       {"data.tar.gz": dict(ok, prefix="play/data-1?alt=media")},
                       {"../out/report.json": dict(ok, prefix="play/build-1")},
                       {"run.json": ok},
                       {"data.tar.gz": dict(ok, sha256="")},
                       {"data.tar.gz": dict(ok, sha256=digest.upper())},
                       {"data.tar.gz": {"prefix": "play/data-1"}},
                       {"data.tar.gz": dict(ok, bucket="another")},
                       {"data.tar.gz": "play/data-1"},
                       ["data.tar.gz"],
                       {f"d{n}": ok for n in range(9)}):
            bucket = self.shared_job(shared)
            code, status = self.watch_with(bucket)
            self.assertEqual((code, status["state"]), (1, "failed"), shared)
            self.assertIn("shared", status["reason"], shared)
            # Only the declared input was asked for.
            asked = [r.full_url for r in bucket.requests if "alt=media" in r.full_url]
            self.assertEqual(len(asked), 1, shared)
        # Another run's output is never reachable: the object is always
        # PREFIX/inputs/NAME.
        bucket = self.shared_job({"report.json": {"prefix": "play/build-1/out", "sha256": digest}})
        code, status = self.watch_with(bucket)
        self.assertEqual(code, 1)
        self.assertIn("no shared input", status["reason"])
        self.assertTrue(any("play%2Fbuild-1%2Fout%2Finputs%2Freport.json" in r.full_url for r in bucket.requests))
        self.assertFalse(any(r.full_url.endswith("out%2Freport.json?alt=media") for r in bucket.requests))

    def test_a_recipe_that_names_no_shared_from_reads_its_own_prefix_only(self):
        digest = launcher.hashlib.sha256(b"the data").hexdigest()
        bucket = self.shared_job({"data.tar.gz": {"prefix": "play/data-1", "sha256": digest}}, shared_from=None)
        code, status = self.watch_with(bucket)
        # The workload finds no data: nothing was fetched for it.
        self.assertEqual((code, status["state"]), (1, "failed"))
        self.assertFalse((self.run_dir / "inputs" / "data.tar.gz").exists())
        self.assertNotIn("shared", status["storage"])
        # And a run.json without `shared` is an ordinary run.
        code, status = self.watch_with(self.shared_job(None))
        self.assertEqual((code, status["state"], status["storage"]["state"]), (1, "failed", "ok"))
        self.assertNotIn("shared", status["storage"])

    SEEN_WORKLOAD = ("import json, os, pathlib\n"
                     "inputs = pathlib.Path(os.environ['MODELPNT_INPUT_DIR'])\n"
                     "seen = {p.name: p.read_bytes().decode() for p in sorted(inputs.iterdir()) if p.is_file()}\n"
                     "(pathlib.Path(os.environ['MODELPNT_OUT_DIR']) / 'seen.json').write_text(json.dumps(seen))\n")
    MANY = {"many": {"takes": {"kind": "image", "file": "items.tar", "replaces": "source.png"},
                     "product": {"kind": "mesh", "file": "meshes.tar", "of": "candidate.glb"}}}

    def many_job(self, objects, recipe=None, **changes):
        bucket = Bucket({f"art/m/inputs/{name}": data for name, data in objects.items()})
        # Each is a run of its own, with its own folder.
        shutil.rmtree(self.run_dir / "inputs", ignore_errors=True)
        self.job(self.SEEN_WORKLOAD, bucket="b", prefix="art/m", inputs=["source.png", "dino/config.json"],
                 recipe=self.MANY if recipe is None else recipe, **changes)
        return bucket

    def test_a_recipe_with_a_many_items_form_reads_whichever_input_is_staged(self):
        # The archive in place of the single input: the other inputs as ever.
        bucket = self.many_job({"items.tar": b"archive", "dino/config.json": b"{}"})
        code, status = self.watch_with(bucket)
        self.assertEqual((code, status["state"]), (0, "finished"))
        self.assertEqual(json.loads(bucket.objects["art/m/out/seen.json"]), {"items.tar": "archive"})
        self.assertFalse(any("source.png" in r.full_url for r in bucket.requests))
        # The single input alone: the run it always was.
        bucket = self.many_job({"source.png": b"picture", "dino/config.json": b"{}"})
        code, status = self.watch_with(bucket)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(bucket.objects["art/m/out/seen.json"]), {"source.png": "picture"})
        # Neither: the missing input is the single one, as before.
        code, status = self.watch_with(self.many_job({"dino/config.json": b"{}"}))
        self.assertEqual((code, status["reason"]), (1, "restore failed (404)"))

    def test_a_prefix_that_holds_both_forms_of_an_input_is_refused(self):
        bucket = self.many_job({"items.tar": b"archive", "source.png": b"picture", "dino/config.json": b"{}"})
        code, status = self.watch_with(bucket)
        self.assertEqual((code, status["state"]), (1, "failed"))
        self.assertEqual(status["reason"],
                         "both source.png and items.tar are staged under this prefix: a run takes one or the other")
        self.assertNotIn("art/m/out/seen.json", bucket.objects)

    def test_only_the_archive_the_recipe_names_stands_in_for_an_input(self):
        staged = {"items.tar": b"archive", "dino/config.json": b"{}"}
        # A recipe without the form never reads the archive, staged or not.
        code, status = self.watch_with(self.many_job(staged, recipe={}))
        self.assertEqual((code, status["reason"]), (1, "restore failed (404)"))
        # An archive name that leaves the inputs folder, or that would
        # replace another declared input, is refused before anything is read.
        for file in ("../out/meshes.tar", "sub/items.tar", "dino/config.json", ["items.tar"]):
            takes = dict(self.MANY["many"]["takes"], file=file)
            bucket = self.many_job(staged, recipe={"many": {"takes": takes}})
            code, status = self.watch_with(bucket)
            self.assertEqual((code, status["reason"]), (1, "unexpected input name"), file)
            self.assertFalse(any("inputs" in r.full_url for r in bucket.requests), file)
        # A form that replaces something the run does not read changes nothing.
        takes = dict(self.MANY["many"]["takes"], replaces="other.png")
        code, status = self.watch_with(self.many_job(staged, recipe={"many": {"takes": takes}}))
        self.assertEqual((code, status["reason"]), (1, "restore failed (404)"))

    def test_a_chained_step_takes_the_archive_of_the_step_before(self):
        bucket = Bucket({"art/p/1-mesh/out/meshes.tar": b"meshes"})
        recipe = {"many": {"takes": {"kind": "mesh", "file": "meshes.tar", "replaces": "mesh.glb"}}}
        link = {"run": "c-0", "prefix": "art/p/1-mesh", "out_name": "out", "file": "meshes.tar", "as": "meshes.tar"}
        self.job(self.SEEN_WORKLOAD, bucket="b", prefix="art/p/2-rig", inputs=["mesh.glb"], input_from=link,
                 recipe=recipe)
        code, status = self.watch_with(bucket)
        self.assertEqual((code, status["state"]), (0, "finished"))
        self.assertEqual(json.loads(bucket.objects["art/p/2-rig/out/seen.json"]), {"meshes.tar": "meshes"})
        self.assertEqual(bucket.objects["art/p/2-rig/inputs/meshes.tar"], b"meshes")

    def test_an_expired_token_leaves_outputs_for_a_later_upload(self):
        self.job("import os, pathlib\n"
                 "(pathlib.Path(os.environ['MODELPNT_OUT_DIR']) / 'candidate.glb').write_bytes(b'glb')\n")
        self.assertEqual(launcher.watch(self.run_dir, ""), 0)
        job = json.loads((self.run_dir / "job.json").read_text())
        job.update(bucket="b", prefix="art/p")
        (self.run_dir / "job.json").write_text(json.dumps(job))
        expired = Bucket(fail=401)
        with mock.patch.object(launcher.urllib.request, "urlopen", expired):
            storage = launcher.upload(self.run_dir, TOKEN)
        self.assertEqual((storage["state"], storage["code"]), ("failed", 401))
        self.assertNotIn("secret body", json.dumps(storage))
        fresh = Bucket()
        with mock.patch.object(launcher.urllib.request, "urlopen", fresh):
            storage = launcher.upload(self.run_dir, TOKEN)
        self.assertEqual(storage["state"], "ok")
        self.assertEqual(fresh.objects["art/p/out/candidate.glb"], b"glb")
        self.assertEqual(self.status()["storage"]["state"], "ok")
        # Nothing changed since: nothing is sent twice.
        again = Bucket()
        with mock.patch.object(launcher.urllib.request, "urlopen", again):
            launcher.upload(self.run_dir, TOKEN)
        self.assertEqual([n for n in again.objects if not n.endswith("run.log")], [])
        self.assertEqual(launcher.upload(self.run_dir, "")["state"], "off")

    def test_the_machine_is_given_up_only_once_the_run_ended_and_its_outputs_are_stored(self):
        mark = self.run_dir / "release"
        work = ("import os, pathlib\n"
                "(pathlib.Path(os.environ['MODELPNT_OUT_DIR']) / 'candidate.glb').write_bytes(b'glb')\n")
        # No release file named (a Colab run): nothing is written.
        self.job(work)
        self.assertEqual(launcher.watch(self.run_dir, ""), 0)
        self.assertFalse(mark.exists())
        # No bucket: the run's end is all there is to wait for, pass or fail.
        self.job("import sys\nsys.exit(3)\n", run_id="b-1", release_file=str(mark))
        self.assertEqual(launcher.watch(self.run_dir, ""), 1)
        self.assertEqual(mark.read_text(), "failed")
        self.assertEqual(self.status()["run_id"], "b-1")
        mark.unlink()
        # A bucket the upload cannot reach: the machine stays for a later
        # upload, which releases it once everything is stored.
        self.job(work, release_file=str(mark), bucket="b", prefix="art/p")
        self.assertEqual(launcher.watch(self.run_dir, ""), 0)
        self.assertFalse(mark.exists(), "a bucket and no token: nothing was stored")
        with mock.patch.object(launcher.urllib.request, "urlopen", Bucket(fail=401)):
            self.assertEqual(launcher.upload(self.run_dir, TOKEN)["state"], "failed")
        self.assertFalse(mark.exists())
        with mock.patch.object(launcher.urllib.request, "urlopen", Bucket()):
            storage = launcher.upload(self.run_dir, TOKEN)
        self.assertEqual((storage["state"], storage["released"]), ("ok", True))
        self.assertEqual(mark.read_text(), "finished")
        mark.unlink()
        # Stored by the run itself: released at once, and at the deadline too.
        bucket = Bucket()
        self.job("import time\ntime.sleep(120)\n", release_file=str(mark), bucket="b", prefix="art/q", max_run_s=1)
        with mock.patch.object(launcher.urllib.request, "urlopen", bucket):
            self.assertEqual(launcher.watch(self.run_dir, TOKEN), 1)
        self.assertEqual(mark.read_text(), "deadline")
        self.assertEqual(json.loads(bucket.objects["art/q/out/status.json"])["state"], "deadline")
        # A run still going is never released by an upload.
        mark.unlink()
        launcher.write_json(self.run_dir / "status.json", {"state": "running", "storage": {"state": "ok"}})
        with mock.patch.object(launcher.urllib.request, "urlopen", Bucket()):
            self.assertNotIn("released", launcher.upload(self.run_dir, TOKEN))
        self.assertFalse(mark.exists())

    def test_the_zone_is_read_from_the_machines_own_metadata_server_or_not_at_all(self):
        class Answer(io.BytesIO):
            headers = {"Metadata-Flavor": "Google"}

        seen = []

        def metadata(request, timeout):
            seen.append((request.full_url, request.get_header("Metadata-flavor"), timeout))
            return Answer(b"projects/123456/zones/us-central1-b")

        zone = mock.patch.object(launcher, "gce_zone", GCE_ZONE)
        zone.start()
        self.addCleanup(zone.stop)
        self.assertEqual(launcher.gce_zone(metadata), "us-central1-b")
        self.assertEqual(
            seen, [("http://metadata.google.internal/computeMetadata/v1/instance/zone", "Google", 3)])
        # Not Google's server, no server, or an answer that is no zone.
        Answer.headers = {}
        self.assertIsNone(launcher.gce_zone(metadata))
        Answer.headers = {"Metadata-Flavor": "Google"}
        self.assertIsNone(launcher.gce_zone(lambda request, timeout: Answer(b"<html>captive portal</html>")))

        def absent(request, timeout):
            raise urllib.error.URLError("no route")

        self.assertIsNone(launcher.gce_zone(absent))
        # A name that does not resolve is not the end: the host the image
        # names for Google's libraries and the fixed address are tried too.
        hosts = launcher.metadata_hosts({"GCE_METADATA_HOST": "172.28.0.1:8009"})
        self.assertEqual(hosts, ["metadata.google.internal", "172.28.0.1:8009", "169.254.169.254"])
        self.assertEqual(launcher.metadata_hosts({"GCE_METADATA_HOST": "evil.example/x?"}), [hosts[0], hosts[2]])
        self.assertEqual(launcher.metadata_hosts({}), [hosts[0], hosts[2]])
        seen.clear()

        def by_address(request, timeout):
            seen.append(request.full_url)
            if "169.254.169.254" not in request.full_url:
                raise urllib.error.URLError("name not resolved")
            return Answer(b"projects/123456/zones/us-west4-a")

        self.assertEqual(launcher.gce_zone(by_address, hosts), "us-west4-a")
        self.assertEqual(len(seen), 3)
        # Found nowhere: unknown, with what was tried and what the firmware
        # calls the machine, which says who runs it and never where.
        with mock.patch.object(launcher, "machine_maker", lambda: "Google Compute Engine"):
            unknown = launcher.runtime_location({}, lambda: None)
        self.assertEqual((unknown["country"], unknown["excluded"], unknown["machine"]),
                         ("unknown", None, "Google Compute Engine"))
        self.assertEqual(len(unknown["tried"]), len(launcher.metadata_hosts()))
        self.assertEqual(launcher.machine_maker("/no/such/file"), "")
        # Nothing but the machine's own addresses is ever asked where it is.
        source = Path(launcher.__file__).read_text(encoding="utf-8")
        self.assertFalse(any(word in source for word in ("ipinfo", "ip-api", "geoip", "ifconfig.")))

    def test_where_the_machine_is_comes_from_modelpnt_or_the_zone_and_is_unknown_otherwise(self):
        seoul = launcher.runtime_location({}, lambda: "asia-northeast3-a")
        self.assertEqual((seoul["region"], seoul["excluded"], seoul["source"]), ("asia-northeast3", True, "gce-metadata"))
        for zone, excluded in (("europe-west4-a", True), ("europe-west2-c", True), ("us-central1-b", False),
                               ("asia-northeast1-b", False), ("asia-east1-a", False)):
            self.assertEqual(launcher.runtime_location({}, lambda: zone)["excluded"], excluded, zone)
        # What modelpnt saw when it placed a Pod is taken as given.
        placed = {"provider": "runpod", "data_center": "US-TX-3", "country": "US", "excluded": False}
        self.assertEqual(launcher.runtime_location({"runtime_location": placed}, lambda: 1 / 0),
                         dict(placed, source="modelpnt"))
        # A Pod whose place RunPod did not name is no better than nothing.
        vague = {"provider": "runpod", "data_center": None, "country": "unknown", "excluded": None}
        unknown = launcher.runtime_location({"runtime_location": vague}, lambda: None)
        self.assertEqual((unknown["state"], unknown["excluded"]), ("unknown", None))

    def test_a_territorial_recipe_does_not_start_where_its_licence_excludes(self):
        gated = {"name": "hunyuan", "params": {"eligible_territory": "confirmed"}}
        ran = self.run_dir / "ran"
        workload = f"import os, pathlib\npathlib.Path({str(ran)!r}).write_text(os.environ['MODELPNT_RUNTIME_LOCATION'])\n"
        # In Europe: refused before the entry script, with the place on record.
        self.zone = "europe-west4-a"
        self.job(workload, recipe=gated)
        self.assertEqual(launcher.watch(self.run_dir, ""), 1)
        status = self.status()
        self.assertEqual(status["state"], "failed")
        self.assertIn("territory the recipe's licence excludes", status["reason"])
        self.assertEqual(status["runtime_location"]["zone"], "europe-west4-a")
        self.assertFalse(ran.exists())
        self.assertEqual(launcher.report(self.run_dir)["runtime_location"]["excluded"], True)
        # A recipe with no such licence runs there, and the place is kept.
        self.job(workload, recipe={"name": "open", "params": {}})
        self.assertEqual(launcher.watch(self.run_dir, ""), 0)
        self.assertEqual(json.loads(ran.read_text())["region"], "europe-west4")
        ran.unlink()
        # Elsewhere the territorial recipe runs, and the evidence is beside its outputs.
        self.zone = "us-central1-b"
        self.job(workload, recipe=gated)
        self.assertEqual(launcher.watch(self.run_dir, ""), 0)
        kept = json.loads((self.run_dir / "out" / "runtime_location.json").read_text())
        self.assertEqual((kept["zone"], kept["excluded"]), ("us-central1-b", False))
        self.assertEqual(json.loads((self.run_dir / "out" / "status.json").read_text())["runtime_location"], kept)
        ran.unlink()
        # Unreadable: it runs, and says on what ground.
        self.zone = None
        self.job(workload, recipe=gated)
        self.assertEqual(launcher.watch(self.run_dir, ""), 0)
        location = self.status()["runtime_location"]
        self.assertEqual((location["state"], location["country"]), ("unknown", "unknown"))
        self.assertIn("only because the owner confirmed their own location", location["note"])
        self.assertNotIn("note", launcher.runtime_location({}, lambda: None))
        ran.unlink()
        # A Pod modelpnt placed in an excluded country is refused the same way.
        placed = {"provider": "runpod", "data_center": "EU-RO-1", "country": "RO", "excluded": True}
        self.job(workload, recipe=gated, runtime_location=placed)
        self.assertEqual(launcher.watch(self.run_dir, ""), 1)
        self.assertFalse(ran.exists())

    def test_private_study_outputs_only_go_under_the_marked_folder(self):
        self.job("print('never')\n", output_use="private-study", out_name="out")
        self.assertEqual(launcher.watch(self.run_dir, ""), 1)
        self.assertIn("PRIVATE-study", self.status()["reason"])
        self.assertFalse((self.run_dir / "workload.log").exists())
        bucket = Bucket()
        self.job("import os, pathlib\n"
                 "(pathlib.Path(os.environ['MODELPNT_OUT_DIR']) / 'PRIVATE-study-candidate.glb').write_bytes(b'g')\n",
                 output_use="private-study", out_name="PRIVATE-study", bucket="b", prefix="art/p")
        with mock.patch.object(launcher.urllib.request, "urlopen", bucket):
            self.assertEqual(launcher.watch(self.run_dir, TOKEN), 0)
        self.assertTrue(bucket.objects)
        self.assertTrue(all(name.startswith("art/p/PRIVATE-study/") for name in bucket.objects), bucket.objects)

    def test_a_run_whose_launcher_died_is_interrupted(self):
        self.job("print('x')\n")
        launcher.write_json(self.run_dir / "status.json", {"state": "running", "pid": 1, "started_unix": 0})
        with mock.patch.object(launcher, "alive", return_value=False):
            self.assertEqual(launcher.report(self.run_dir)["state"], "interrupted")
        with mock.patch.object(launcher, "alive", return_value=True):
            self.assertEqual(launcher.report(self.run_dir)["state"], "running")
        (self.run_dir / "status.json").unlink()
        self.assertEqual(launcher.report(self.run_dir)["state"], "missing")

    def test_only_small_files_inside_the_run_are_handed_back(self):
        self.job("print('x')\n")
        out = self.run_dir / "out"
        out.mkdir()
        (out / "big.glb").write_bytes(b"0" * (launcher.MAX_FILE_BYTES + 1))
        (self.run_dir / "job.json").write_text(json.dumps({"out_name": "out"}))
        self.assertTrue(launcher.report(self.run_dir, 0, "big.glb")["file"]["too_large"])
        for name in ("../job.json", "/etc/passwd", "missing.txt", "a\\b"):
            self.assertTrue(launcher.report(self.run_dir, 0, name)["file"]["missing"], name)
        self.assertFalse(launcher.inside("a/../b"))
        self.assertTrue(launcher.inside("stages/install.json"))

    def test_a_colab_runtime_is_asked_back_the_way_colabs_own_function_asks(self):
        seen = []

        def opener(request, timeout=None):
            seen.append((request.get_method(), request.full_url, request.data))
            return io.BytesIO(b"")

        self.assertEqual(launcher.unassign({"TBE_RUNTIME_ADDR": "172.28.0.1:8011"}, opener), "asked")
        self.assertEqual(seen, [("POST", "http://172.28.0.1:8011/unassign", b"")])
        # No address, or one that is not a host and port: nothing is sent.
        for environ in ({}, {"TBE_RUNTIME_ADDR": "evil.test/path?x="}, {"TBE_RUNTIME_ADDR": "a b"}):
            self.assertEqual(launcher.unassign(environ, opener), "no runtime management address")
        self.assertEqual(len(seen), 1)

        def refusing(request, timeout=None):
            raise urllib.error.HTTPError(request.full_url, 403, "secret body", {}, io.BytesIO(b"secret body"))

        self.assertEqual(launcher.unassign({"TBE_RUNTIME_ADDR": "h:1"}, refusing), "refused (403)")

        def unreachable(request, timeout=None):
            raise urllib.error.URLError("secret reason")

        self.assertEqual(launcher.unassign({"TBE_RUNTIME_ADDR": "h:1"}, unreachable), "unreachable")

    def test_a_detached_run_gives_its_runtime_back_at_its_stop_time_or_soon_after_its_outputs_are_stored(self):
        ended = {"state": "finished", "ended_unix": 1000.0, "storage": {"state": "ok"}}
        job = {"release_at_unix": 5000.0, "linger_s": 600, "bucket": "b"}
        # A RunPod run names no such time and is left to its own watcher.
        self.assertIsNone(launcher.release_time({"bucket": "b"}, ended))
        self.assertEqual(launcher.release_time(job, ended), 1600.0)
        # Still running, not stored, or no bucket to hold the outputs: the stop time.
        for status in ({"state": "running"}, dict(ended, storage={"state": "failed"}), dict(ended, storage=None)):
            self.assertEqual(launcher.release_time(job, status), 5000.0)
        self.assertEqual(launcher.release_time(dict(job, bucket=None), ended), 5000.0)
        self.assertEqual(launcher.release_time(dict(job, linger_s=None), ended), 5000.0)
        self.assertEqual(launcher.release_time(dict(job, linger_s=9999), ended), 5000.0)

        self.job("print('x')\n", release_at_unix=5000.0, linger_s=600, bucket="b", prefix="p")
        launcher.write_json(self.run_dir / "status.json", dict(ended, storage={"state": "failed"}))
        now, slept, asked = [1000.0], [], []

        def sleep(seconds):
            slept.append(seconds)
            now[0] += seconds
            if now[0] >= 2000:
                # A later `--upload` with a fresh token stored the outputs.
                launcher.write_json(self.run_dir / "status.json", ended)

        result = launcher.give_up(self.run_dir, sleep, lambda: now[0], lambda: asked.append(now[0]) or "asked")
        self.assertEqual(result, "asked")
        self.assertEqual(len(asked), 1)
        self.assertTrue(2000 <= asked[0] < 2031, asked)
        self.assertTrue(all(0 < s <= 30 for s in slept))
        self.assertEqual(json.loads((self.run_dir / "release.json").read_text())["result"], "asked")
        # A runtime still there to be read says what its request came to.
        self.assertEqual(launcher.report(self.run_dir)["self_release"], "asked")
        # Nothing is asked of a run that names no release time.
        self.job("print('x')\n")
        self.assertIsNone(launcher.give_up(self.run_dir, sleep, lambda: now[0], lambda: self.fail("asked")))

    def test_a_named_work_folder_outlives_the_run_and_a_token_may_be_a_function(self):
        work = self.run_dir.parent / "work" / "demo"
        bucket = Bucket()
        self.job("import pathlib\npathlib.Path('built').write_text('x')\n", work_dir=str(work), bucket="b",
                 prefix="art/p")
        ticks = []
        with mock.patch.object(launcher.urllib.request, "urlopen", bucket):
            self.assertEqual(launcher.watch(self.run_dir, lambda: TOKEN, tick=lambda: ticks.append(1)), 0)
        self.assertTrue((work / "built").is_file() and ticks)
        self.assertFalse((self.run_dir / "work").exists())
        self.assertIn("art/p/out/status.json", bucket.objects)
        # A limit earlier than the run's own allowance is the one that holds.
        self.job("import time\ntime.sleep(120)\n", max_run_s=3600)
        started = time.time()
        self.assertEqual(launcher.watch(self.run_dir, "", limit=time.time() + 1), 1)
        self.assertLess(time.time() - started, 30)
        self.assertEqual(self.status()["state"], "deadline")

    def test_the_command_line(self):
        self.job("print('x')\n")
        with mock.patch("sys.stdout", new=io.StringIO()) as printed:
            self.assertEqual(launcher.main(["launcher.py", str(self.run_dir), "--status", "100", ""]), 0)
        self.assertEqual(json.loads(printed.getvalue())["state"], "missing")
        with mock.patch("sys.stdin", new=io.StringIO("\n")), mock.patch("sys.stdout", new=io.StringIO()) as printed:
            self.assertEqual(launcher.main(["launcher.py", str(self.run_dir), "--upload"]), 0)
        self.assertEqual(json.loads(printed.getvalue())["state"], "off")
        with mock.patch("sys.stdin", new=io.StringIO("\n")):
            self.assertEqual(launcher.main(["launcher.py", str(self.run_dir)]), 0)
        self.assertEqual(self.status()["state"], "finished")


if __name__ == "__main__":
    unittest.main()

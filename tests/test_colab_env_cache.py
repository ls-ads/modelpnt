"""python -B -m unittest discover -s tests -p "test_*.py"

The environment cache: a built environment archived to the bucket and
restored on another machine, against a stand-in for Cloud Storage.
"""
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock

from colab_standin import TOKEN, Bucket, env_cache, launcher

KEY = "ab" * 32
FACTS = {"python": "3.12.1", "torch": "2.9.0", "cuda": "12.6", "gcc": "13.3.0", "machine": "x86_64",
         "libc": "glibc-2.39", "work": "/content/modelpnt/work/demo"}
PATHS = ["env", "notes.txt"]


class EnvCacheTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.bucket = Bucket()
        patch = mock.patch.object(launcher.urllib.request, "urlopen", self.bucket)
        patch.start()
        self.addCleanup(patch.stop)
        self.stop = threading.Event()
        mock.patch.object(env_cache, "PIECE", 256 * 1024).start()
        self.addCleanup(mock.patch.stopall)

    def built(self, name="one"):
        work = self.root / name
        (work / "env" / "bin").mkdir(parents=True)
        (work / "env" / "bin" / "python").write_bytes(b"#!python\n" + bytes(range(256)) * 3000)
        (work / "env" / "pyvenv.cfg").write_text("home = /content/modelpnt/work/demo/python\n")
        (work / "notes.txt").write_text("constraints")
        (work / "weights").mkdir()
        (work / "weights" / "big.bin").write_bytes(b"not part of the environment")
        return work

    def cache(self, work, facts=FACTS, token=TOKEN):
        store = launcher.Store("b", "cache", token)
        return env_cache.Cache(store, "demo", work, token, facts=facts)

    def test_a_built_environment_is_stored_once_and_restored_byte_for_byte(self):
        work = self.built()
        saved = self.cache(work).save(KEY, PATHS, {"environment": {"torch": "2.6.0"}}, self.stop)
        self.assertEqual(saved["state"], "saved", saved)
        folder = f"cache/demo/{KEY[:24]}-{env_cache.fingerprint(FACTS)[:16]}"
        record = json.loads(self.bucket.objects[folder + "/env.json"])
        archive = self.bucket.objects[folder + "/env.tar"]
        self.assertEqual((record["bytes"], record["sha256"]), (len(archive), env_cache.hashlib.sha256(archive).hexdigest()))
        self.assertEqual(record["facts"], FACTS)
        # It went up in more than one piece, through one resumable session.
        self.assertGreater(self.bucket.uploads["1"]["pieces"], 2)
        # Asked again, nothing is sent: the record is there and fits.
        self.assertEqual(self.cache(work).save(KEY, PATHS, {}, self.stop)["state"], "exists")
        self.assertEqual(len(self.bucket.uploads), 1)
        # Another machine, an empty folder at the same place.
        fresh = self.root / "two"
        fresh.mkdir()
        (fresh / "env").mkdir()
        (fresh / "env" / "stale").write_text("left by a build that failed")
        hit = self.cache(fresh).restore(KEY, PATHS)
        self.assertEqual((hit["state"], hit["info"]), ("hit", {"environment": {"torch": "2.6.0"}}))
        for rel in ("env/bin/python", "env/pyvenv.cfg", "notes.txt"):
            self.assertEqual((fresh / rel).read_bytes(), (work / rel).read_bytes(), rel)
        self.assertFalse((fresh / "env" / "stale").exists())
        self.assertFalse((fresh / "weights").exists(), "only the named folders are archived")

    def test_nothing_cached_other_pins_another_image_or_another_folder_is_a_miss(self):
        work = self.built()
        self.assertEqual(self.cache(work).restore(KEY, PATHS)["state"], "miss")
        self.cache(work).save(KEY, PATHS, {}, self.stop)
        fresh = self.root / "two"
        fresh.mkdir()
        self.assertEqual(self.cache(fresh).restore("cd" * 32, PATHS)["state"], "miss")
        for change in ({"python": "3.13.0"}, {"torch": "2.10.0"}, {"cuda": "13.0"}, {"gcc": "14.2.0"},
                       {"work": "/content/modelpnt/c-1/work"}):
            self.assertEqual(self.cache(fresh, dict(FACTS, **change)).restore(KEY, PATHS)["state"], "miss", change)
        self.assertEqual(self.cache(fresh).restore(KEY, ["env"])["state"], "miss")
        self.assertEqual(self.cache(fresh).restore(KEY, ["../env"])["state"], "miss")
        self.assertEqual(list(fresh.iterdir()), [])
        with self.assertRaises(env_cache.CacheError):
            self.cache(fresh).folder("not-a-key")

    def test_a_damaged_archive_is_a_miss_that_leaves_nothing_behind_and_is_replaced(self):
        work = self.built()
        cache = self.cache(work)
        cache.save(KEY, PATHS, {}, self.stop)
        name = next(n for n in self.bucket.objects if n.endswith("env.tar"))
        good = self.bucket.objects[name]
        fresh = self.root / "two"
        fresh.mkdir()
        for damaged in (good[:-1024], good[:5000] + bytes(len(good) - 5000), b"not a tar at all"):
            self.bucket.objects[name] = damaged
            restoring = self.cache(fresh)
            reply = restoring.restore(KEY, PATHS)
            self.assertEqual(reply["state"], "miss", reply)
            self.assertFalse((fresh / "env").exists() or (fresh / "notes.txt").exists())
            self.assertNotIn("secret body", json.dumps(reply))
        # An archive naming a path the stage did not ask for is refused whole.
        other = self.built("other")
        self.cache(other).save("ef" * 32, ["weights"], {}, self.stop)
        swapped = next(n for n in self.bucket.objects if n.endswith("env.tar") and n != name)
        self.bucket.objects[name] = self.bucket.objects[swapped]
        self.assertIn("did not name", self.cache(fresh).restore(KEY, PATHS)["reason"])
        self.assertEqual(list(fresh.iterdir()), [])
        # The machine that found it damaged stores a good one after it builds.
        # A machine that has not seen the damage trusts the record; the one
        # that found it stores a good archive once it has built.
        self.assertEqual(cache.save(KEY, PATHS, {}, self.stop)["state"], "exists")
        restoring.work = work
        self.assertEqual(restoring.save(KEY, PATHS, {}, self.stop)["state"], "saved")
        self.assertEqual(self.cache(fresh).restore(KEY, PATHS)["state"], "hit")

    def test_a_piece_that_fails_is_sent_again_from_the_byte_the_bucket_kept(self):
        work = self.built()
        for keep in (0, 256 * 1024, 100):
            self.bucket.break_piece, self.bucket.keep = 2, keep
            with mock.patch.object(env_cache.time, "sleep"):
                cache = self.cache(work)
                cache.bad.add(KEY)
                self.assertEqual(cache.save(KEY, PATHS, {}, self.stop)["state"], "saved", keep)
            fresh = self.root / f"fresh-{keep}"
            fresh.mkdir()
            self.assertEqual(self.cache(fresh).restore(KEY, PATHS)["state"], "hit", keep)

    def test_an_expired_token_or_a_stop_fails_the_save_and_leaves_no_record(self):
        work = self.built()
        failed = self.cache(work, token="ya29.expired").save(KEY, PATHS, {}, self.stop)
        self.assertEqual((failed["state"], failed["reason"]), ("failed", "storage request failed (401)"))
        self.stop.set()
        self.assertEqual(self.cache(work).save(KEY, PATHS, {}, self.stop)["reason"], "stopped")
        self.assertFalse(any(name.endswith("env.json") for name in self.bucket.objects))
        # A restore stopped between two files leaves nothing, and the archive is not blamed.
        good = self.cache(work)
        self.assertEqual(good.save(KEY, PATHS, {}, threading.Event())["state"], "saved")
        fresh = self.root / "two"
        fresh.mkdir()
        stopped = self.cache(fresh)
        self.assertEqual(stopped.restore(KEY, PATHS, self.stop)["reason"], "stopped")
        self.assertEqual((list(fresh.iterdir()), stopped.bad), ([], set()))
        for name in [n for n in self.bucket.objects if n.startswith("cache/")]:
            del self.bucket.objects[name]
        (work / "env").rename(work / "gone")
        self.assertIn("nothing to keep", self.cache(work).save(KEY, PATHS, {}, threading.Event())["reason"])

    def test_a_file_holding_the_token_is_never_cached(self):
        work = self.built()
        # Across a read boundary, so the scan must carry a tail.
        body = b"x" * (env_cache.tarfile.BLOCKSIZE * 32 - 5) + TOKEN.encode() + b"y" * 100
        (work / "env" / "leak.cfg").write_bytes(body)
        cache = self.cache(work)
        failed = cache.save(KEY, PATHS, {}, self.stop)
        self.assertEqual(failed["state"], "failed")
        self.assertIn("holds the storage token", failed["reason"])
        self.assertNotIn(TOKEN, json.dumps(failed))
        self.assertFalse(any(name.endswith("env.json") for name in self.bucket.objects))
        (work / "env" / "leak.cfg").unlink()
        self.assertIn("holds the storage token", cache.save(KEY, PATHS, {"note": TOKEN}, self.stop)["reason"])
        self.assertEqual(cache.save(KEY, PATHS, {}, self.stop)["state"], "saved")
        self.assertFalse(any(TOKEN.encode() in data for data in self.bucket.objects.values()))

    def test_the_image_is_fingerprinted_by_what_a_build_depends_on(self):
        words = {"gcc": "13.3.0", "/usr/local/cuda/bin/nvcc": "nvcc: NVIDIA (R) Cuda compiler\nrelease 12.6, V12.6.77"}
        facts = env_cache.image_facts("/content/w", said=lambda command: words[command[0]].replace("\n", " "))
        self.assertEqual((facts["gcc"], facts["cuda"], facts["work"]), ("13.3.0", "12.6", "/content/w"))
        self.assertTrue(facts["python"])
        self.assertNotEqual(env_cache.fingerprint(facts), env_cache.fingerprint(dict(facts, gcc="14")))
        self.assertEqual(env_cache.image_facts("/w", said=lambda command: "")["cuda"], "")

    def test_the_workload_asks_through_files_and_the_launcher_answers_with_its_token(self):
        work = self.built()
        job = {"recipe": {"name": "demo"}, "work_dir": str(work)}
        store = launcher.Store("b", "cache", lambda: TOKEN)
        with mock.patch.object(env_cache, "image_facts", return_value=FACTS):
            service = env_cache.Service(self.root / "run" / "cache", store, job, lambda: TOKEN)

        def ask(request):
            (service.folder / "request.json").write_text(json.dumps(request))
            reply = service.folder / f"reply-{request['id']}.json"
            for _ in range(400):
                service.poll()
                if reply.exists():
                    return json.loads(reply.read_text())
                time.sleep(0.01)
            self.fail("no reply")

        self.assertEqual(ask({"id": "restore-1", "action": "restore", "key": KEY, "paths": PATHS})["state"], "miss")
        self.assertEqual(ask({"id": "save-2", "action": "save", "key": KEY, "paths": PATHS, "info": {"a": 1}})["state"],
                         "saved")
        hit = ask({"id": "restore-3", "action": "restore", "key": KEY, "paths": PATHS})
        self.assertEqual((hit["state"], hit["info"]), ("hit", {"a": 1}))
        self.assertEqual(ask({"id": "x-4", "action": "erase"})["state"], "failed")
        self.assertEqual([(e["action"], e["state"]) for e in service.events],
                         [("restore", "miss"), ("save", "saved"), ("restore", "hit"), ("erase", "failed")])
        # An id that could name a file elsewhere is not answered.
        (service.folder / "request.json").write_text(json.dumps({"id": "../x", "action": "restore"}))
        service.poll()
        service.close()
        self.assertEqual(len(service.events), 4)
        for path in (self.root / "run").rglob("*"):
            if path.is_file():
                self.assertNotIn(TOKEN.encode(), path.read_bytes(), path)

    def test_a_second_machine_restores_what_the_first_built_and_never_builds(self):
        """The launcher, the cache and stages.py together: the workload is
        a real process that asks through files and never holds the token."""
        common = Path(__file__).resolve().parents[1] / "recipes" / "batch_common"
        script = (
            "import json, os, pathlib, sys\n"
            f"sys.path.insert(0, {str(common)!r})\n"
            "import stages\n"
            "run = stages.Run({'recipe': {'name': 'demo', 'output_use': 'releasable'}}, os.environ['MODELPNT_OUT_DIR'])\n"
            "def build():\n"
            "    pathlib.Path('env').mkdir()\n"
            "    pathlib.Path('env/lib.py').write_text('x = 1')\n"
            "    return {'torch': '2.6.0'}\n"
            "info = run.stage('install', build, local=[pathlib.Path.cwd() / 'env'], key='k1', cache=['env'])\n"
            "assert pathlib.Path('env/lib.py').read_text() == 'x = 1'\n"
            "assert 'ya29' not in ''.join(os.environ.values())\n"
            "print(json.dumps({'info': info, 'stage': run.stages['install']}))\n"
        )
        work = self.root / "work" / "demo"
        printed = []
        for name in ("c-1", "c-2"):
            run = self.root / name
            run.mkdir()
            (run / "workload.py").write_text(script)
            (run / "job.json").write_text(json.dumps({
                "colab_id": name, "entry": "workload.py", "stop_at_unix": time.time() + 120, "max_run_s": 120,
                "out_name": "out", "bucket": "b", "prefix": f"art/{name}", "inputs": [], "poll_s": 0.05,
                "work_dir": str(work), "cache_prefix": "cache", "recipe": {"name": "demo"},
            }))
            self.assertEqual(launcher.watch(run, TOKEN), 0, (run / "workload.log").read_text())
            printed.append(json.loads((run / "workload.log").read_text().strip().splitlines()[-1]))
            status = json.loads((run / "status.json").read_text())
            self.assertEqual(status["storage"]["state"], "ok")
            printed[-1]["events"] = [(e["action"], e["state"]) for e in status["env_cache"]]
            self.assertEqual(launcher.report(run)["env_cache"], status["env_cache"])
            # The second run is on another machine: its disk starts empty.
            env_cache.shutil.rmtree(work)
        first, second = printed
        self.assertEqual(first["events"], [("restore", "miss"), ("save", "saved")])
        self.assertEqual(first["stage"]["cache"], "saved")
        self.assertFalse(first["stage"]["skipped"])
        self.assertEqual(second["events"], [("restore", "hit")])
        self.assertTrue(second["stage"]["skipped"] and second["stage"]["restored"])
        self.assertEqual(second["info"], {"torch": "2.6.0"})
        marker = json.loads(self.bucket.objects["art/c-2/out/stages/install.json"])
        self.assertTrue(marker["restored"])
        for data in self.bucket.objects.values():
            self.assertNotIn(TOKEN.encode(), data)
        for path in self.root.rglob("*"):
            if path.is_file():
                self.assertNotIn(TOKEN.encode(), path.read_bytes(), path)


if __name__ == "__main__":
    unittest.main()

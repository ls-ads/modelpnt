"""python -B -m unittest discover -s tests -p "test_*.py"

A session's supervisor: the queue, the idle window, the lifetime and the
token, with a clock the test moves and stand-ins for the workload, the
bucket and Colab's release. Nothing sleeps for real or reaches the network.
"""
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from colab_standin import TOKEN, Bucket, launcher, session


class Clock:
    def __init__(self):
        self.now = 1_800_000_000.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class NoTimer:
    """The lifetime guard, never fired: the loop's own check is what is tested."""

    def __init__(self, *_):
        self.daemon = False

    def start(self):
        pass

    def cancel(self):
        pass


class SessionTest(unittest.TestCase):
    def setUp(self):
        offline = mock.patch.object(launcher.urllib.request, "urlopen", side_effect=AssertionError("network"))
        offline.start()
        self.addCleanup(offline.stop)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.dir = self.root / "sessions" / "s-1"
        (self.dir / "queue").mkdir(parents=True)
        self.clock = Clock()
        self.ran = []
        self.asked = []
        self.seen = []

    def start(self, idle_s=600, max_life_s=3600, **changes):
        info = {"session_id": "s-1", "idle_s": idle_s, "max_life_s": max_life_s, "poll_s": 5,
                "stop_at_unix": self.clock.now + max_life_s, "purpose": "test"}
        info.update(changes)
        (self.dir / "session.json").write_text(json.dumps(info))
        # As the supervisor writes it on its first turn.
        launcher.write_json(self.dir / "status.json", {"state": "idle", "pid": os.getpid()})

    def add(self, name, **job):
        run = self.root / name
        run.mkdir(exist_ok=True)
        body = {"colab_id": name, "entry": "workload.py", "out_name": "out", "bucket": None, "prefix": None,
                "max_run_s": 600, "stop_at_unix": self.clock.now + 3600}
        body.update(job)
        (run / "job.json").write_text(json.dumps(body))
        return session.enqueue(self.dir, run, clock=self.clock, deliver=lambda *_: None)

    def watch(self, seconds=100, during=None):
        def stand_in(run, token, tick=None, limit=None):
            self.ran.append(Path(run).name)
            self.seen.append({"token": token(), "limit": limit, "status": self.status()})
            if during:
                during(Path(run).name)
            self.clock.sleep(min(seconds, max(0, limit - self.clock.now)))
            launcher.write_json(Path(run) / "status.json", {"state": "finished"})
        return stand_in

    def supervise(self, token="", **options):
        options.setdefault("watch", self.watch())
        options.setdefault("refused", lambda job, tokens: False)
        return session.supervise(self.dir, token, clock=self.clock, sleep=self.clock.sleep, timer=NoTimer,
                                 ask=lambda: self.asked.append(self.clock.now) or "asked", **options)

    def status(self):
        return json.loads((self.dir / "status.json").read_text())

    def run_state(self, name):
        return json.loads((self.root / name / "status.json").read_text())

    def test_queued_runs_start_one_at_a_time_in_the_order_they_were_queued(self):
        self.start()
        self.assertEqual(self.add("c-b")["queue_position"], 1)
        self.assertEqual(self.add("c-a")["queue_position"], 2)
        self.assertEqual(self.add("c-c")["queue_position"], 3)
        self.assertEqual(self.run_state("c-a")["state"], "queued")
        self.assertEqual(launcher.report(self.root / "c-c")["queue_position"], 3)
        self.assertEqual(session.report(self.dir, self.clock)["queued"], ["c-b", "c-a", "c-c"])
        started = self.clock.now
        self.assertEqual(self.supervise(), "idle")
        self.assertEqual(self.ran, ["c-b", "c-a", "c-c"])
        # One at a time: each saw itself as the only current run.
        self.assertEqual([s["status"]["current"] for s in self.seen], self.ran)
        self.assertEqual(self.status()["done"], self.ran)
        self.assertEqual(self.clock.now - started, 300 + 600)

    def test_an_empty_queue_for_the_idle_window_ends_the_session_and_gives_the_runtime_back(self):
        self.start(idle_s=120)
        started = self.clock.now
        self.assertEqual(self.supervise(), "idle")
        self.assertEqual(self.clock.now - started, 120)
        status = self.status()
        self.assertEqual((status["state"], status["reason"], status["release"]), ("released", "idle", "asked"))
        self.assertEqual(self.asked, [started + 120])
        report = session.report(self.dir, self.clock)
        self.assertEqual((report["state"], report["release"]), ("released", "asked"))
        # Nothing can be queued on a session that has ended.
        refused = self.add("c-late")
        self.assertEqual((refused["queued"], refused["reason"]), (False, "the session has ended"))
        self.assertFalse((self.root / "c-late" / "status.json").exists())

    def test_a_run_restarts_the_idle_window_and_reading_the_status_does_not(self):
        self.start(idle_s=120)

        def late_arrival(seconds):
            # A status read every turn, and one run queued just inside the window.
            session.report(self.dir, self.clock)
            if not self.ran and self.clock.now >= started + 100 and not list((self.dir / "queue").glob("*.json")):
                self.add("c-1")
            self.clock.now += seconds

        started = self.clock.now
        session.supervise(self.dir, "", clock=self.clock, sleep=late_arrival, timer=NoTimer, watch=self.watch(50),
                          refused=lambda job, tokens: False, ask=lambda: self.asked.append(self.clock.now))
        self.assertEqual(self.ran, ["c-1"])
        # Queued at 100 s and seen on the next turn, a 50 s run, then the
        # whole window again and no more.
        self.assertEqual(self.asked, [started + 105 + 50 + 120])

    def test_the_lifetime_ends_the_session_whatever_is_queued_or_running(self):
        self.start(idle_s=600, max_life_s=1000)
        for name in ("c-1", "c-2", "c-3"):
            self.add(name)
        started = self.clock.now
        self.assertEqual(self.supervise(watch=self.watch(seconds=700)), "lifetime")
        # The first ran whole; the second was cut where work must stop so
        # its last upload fits; the third never started.
        self.assertEqual(self.ran, ["c-1", "c-2"])
        self.assertEqual({s["limit"] for s in self.seen}, {started + 1000 - 50})
        self.assertEqual(self.run_state("c-3")["state"], "interrupted")
        self.assertIn("lifetime", self.run_state("c-3")["reason"])
        self.assertLessEqual(self.asked[0], started + 1000 + 5)
        self.assertEqual(self.status()["reason"], "lifetime")
        self.assertEqual(session.report(self.dir, self.clock)["queued"], [])

    def test_the_earlier_of_the_recorded_stop_time_and_the_local_lifetime_wins(self):
        self.start(idle_s=600, max_life_s=3600, stop_at_unix=self.clock.now + 200)
        started = self.clock.now
        self.assertEqual(self.supervise(), "lifetime")
        self.assertEqual(self.asked, [started + 200])
        # A clock set far ahead of the recorded time cannot run longer than the lifetime.
        self.asked.clear()
        self.start(idle_s=3600, max_life_s=300, stop_at_unix=self.clock.now + 10**6)
        started = self.clock.now
        self.supervise()
        self.assertEqual(self.asked, [started + 300])

    def test_a_run_whose_token_the_bucket_refuses_waits_for_a_fresh_one_then_fails(self):
        self.start(idle_s=120)
        tokens = session.Tokens("ya29.old", clock=self.clock)
        refused = lambda job, tokens: bool(job.get("bucket")) and tokens() != TOKEN  # noqa: E731
        self.add("c-1", bucket="b", prefix="p")
        self.add("c-2", bucket="b", prefix="p")
        self.add("c-3")

        def sleeper(seconds):
            self.states.append(self.status()["state"])
            self.clock.now += seconds

        self.states = []
        session.supervise(self.dir, clock=self.clock, sleep=sleeper, timer=NoTimer, watch=self.watch(10),
                          tokens=tokens, refused=refused, ask=lambda: "asked")
        # The first waited out the window; the second did not wait again;
        # the one that needs no bucket ran.
        self.assertIn("needs_token", self.states)
        self.assertEqual(self.ran, ["c-3"])
        for name in ("c-1", "c-2"):
            self.assertEqual(self.run_state(name)["state"], "interrupted")
            self.assertIn("storage token", self.run_state(name)["reason"])
        self.assertFalse(any("ya29" in path.read_text() for path in self.root.rglob("*.json")))

    def test_a_fresh_token_arriving_during_the_wait_lets_the_run_start(self):
        self.start(idle_s=120)
        tokens = session.Tokens("ya29.old", clock=self.clock)
        self.add("c-1", bucket="b", prefix="p")

        def sleeper(seconds):
            self.clock.now += seconds
            if self.clock.now >= started + 60:
                tokens.offer(TOKEN)

        started = self.clock.now
        session.supervise(self.dir, clock=self.clock, sleep=sleeper, timer=NoTimer, watch=self.watch(10),
                          tokens=tokens, refused=lambda job, tokens: tokens() != TOKEN, ask=lambda: "asked")
        self.assertEqual(self.ran, ["c-1"])
        # The run was given the fresh token, and the status says how old it is, never what it is.
        self.assertEqual(self.seen[0]["token"], TOKEN)
        self.assertIsNotNone(session.report(self.dir, self.clock)["token_age_s"])
        for path in self.root.rglob("*"):
            if path.is_file():
                self.assertNotIn(TOKEN.encode(), path.read_bytes(), path)

    def test_the_bucket_is_asked_once_whether_it_takes_the_token(self):
        job = {"bucket": "b", "prefix": "p", "out_name": "out"}
        with mock.patch.object(launcher.urllib.request, "urlopen", Bucket()):
            self.assertFalse(session.token_refused(job, session.Tokens(TOKEN)))
            self.assertTrue(session.token_refused(job, session.Tokens("ya29.expired")))
        self.assertTrue(session.token_refused(job, session.Tokens("")))
        self.assertFalse(session.token_refused({"bucket": None}, session.Tokens("")))

    def test_real_runs_share_a_work_folder_so_the_second_finds_what_the_first_built(self):
        self.start(idle_s=1, max_life_s=600, poll_s=0.05)
        work = self.root / "work" / "demo"
        script = ("import pathlib\n"
                  "built = pathlib.Path('env')\n"
                  "print('reused' if built.exists() else 'built', flush=True)\n"
                  "built.mkdir(exist_ok=True)\n")
        for name in ("c-1", "c-2"):
            run = self.root / name
            run.mkdir()
            (run / "workload.py").write_text(script)
            self.add(name, work_dir=str(work), stop_at_unix=launcher.time.time() + 600, poll_s=0.05)
        self.assertEqual(session.supervise(self.dir, timer=NoTimer, ask=lambda: "asked",
                                           tokens=session.Tokens("")), "idle")
        self.assertEqual((self.root / "c-1" / "workload.log").read_text().strip(), "built")
        self.assertEqual((self.root / "c-2" / "workload.log").read_text().strip(), "reused")
        self.assertEqual(launcher.report(self.root / "c-2")["state"], "finished")
        self.assertNotIn("queue_position", launcher.report(self.root / "c-2"))

    @unittest.skipUnless(hasattr(os, "mkfifo"), "named pipes are how a token reaches a Linux runtime")
    def test_a_token_travels_through_a_pipe_and_is_never_on_disk(self):
        self.start()
        tokens = session.Tokens("", self.dir, self.clock)
        self.assertTrue(session.deliver(self.dir, "ya29.first"))
        self.assertTrue(session.deliver(self.dir, TOKEN))
        tokens.drain()
        self.assertEqual(tokens(), TOKEN)
        self.assertEqual(os.stat(self.dir / session.PIPE).st_mode & 0o777, 0o600)
        self.assertEqual(os.path.getsize(self.dir / session.PIPE), 0)

    def test_no_listener_no_delivery_and_the_command_line(self):
        self.assertFalse(session.deliver(self.root / "nowhere", TOKEN))
        self.assertFalse(session.deliver(self.dir, ""))
        self.start()
        run = self.root / "c-9"
        run.mkdir()
        (run / "job.json").write_text("{}")
        with mock.patch("sys.stdin", new=io.StringIO("\n")), mock.patch("sys.stdout", new=io.StringIO()) as printed:
            self.assertEqual(session.main(["s.py", str(self.dir), "--enqueue", str(run)]), 0)
        self.assertEqual(json.loads(printed.getvalue())["queue_position"], 1)
        with mock.patch("sys.stdout", new=io.StringIO()) as printed:
            self.assertEqual(session.main(["s.py", str(self.dir), "--status"]), 0)
        self.assertEqual(json.loads(printed.getvalue())["queued"], ["c-9"])
        with mock.patch("sys.stdin", new=io.StringIO(TOKEN + "\n")), mock.patch("sys.stdout", new=io.StringIO()) as out:
            self.assertEqual(session.main(["s.py", str(self.root / "none"), "--token"]), 0)
        self.assertEqual(json.loads(out.getvalue()), {"delivered": False})
        # A supervisor that died leaves a session that says so.
        with mock.patch.object(launcher, "alive", return_value=False):
            self.assertEqual(session.report(self.dir, self.clock)["state"], "interrupted")
            self.assertFalse(session.enqueue(self.dir, run)["queued"])
        # Nothing in the supervisor makes activity to hold a runtime.
        source = (Path(session.__file__)).read_text(encoding="utf-8").lower()
        self.assertFalse(any(word in source for word in ("keepalive", "keep_alive", "selenium", "pyautogui")))


if __name__ == "__main__":
    unittest.main()

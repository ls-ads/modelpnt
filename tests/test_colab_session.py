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


class Inline:
    """A run started and finished on the spot: one after another, as a
    session with one slot runs them, on the test's own clock."""

    def __init__(self, work):
        work()

    def is_alive(self):
        return False


class Pool:
    """Runs that overlap on the test's clock: the nth run started ends
    `seconds[n]` later, when the loop next sleeps."""

    def __init__(self, test, seconds):
        self.test, self.seconds, self.open, self.timeline = test, list(seconds), [], []

    def spawn(self, work):
        handle = mock.Mock(is_alive=mock.Mock(return_value=True))
        self.open.append((self.test.clock.now + self.seconds.pop(0), work, handle))
        return handle

    def sleep(self, seconds):
        status = self.test.status()
        self.timeline.append(sorted(item["run_id"] for item in status["running"]))
        self.test.clock.now += seconds
        for item in [item for item in self.open if item[0] <= self.test.clock.now]:
            self.open.remove(item)
            item[1]()
            item[2].is_alive.return_value = False

    def started(self):
        """Run ids in the order they were first seen running."""
        order = []
        for names in self.timeline:
            order += [name for name in names if name not in order]
        return order

    def together(self):
        """The largest set of runs seen running at once."""
        return max(self.timeline, key=len)


def card(total_gb, used_gb=0.5):
    return {"name": "NVIDIA A100-SXM4", "memory_total_mib": total_gb * 1024, "memory_used_mib": int(used_gb * 1024)}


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
        options.setdefault("spawn", Inline)
        return session.supervise(self.dir, token, clock=self.clock, sleep=self.clock.sleep, timer=NoTimer,
                                 ask=lambda: self.asked.append(self.clock.now) or "asked", **options)

    def status(self):
        return json.loads((self.dir / "status.json").read_text())

    def overlap(self, seconds, slots, gpu, **options):
        """Supervise with runs that overlap; returns the pool that saw them."""
        pool = Pool(self, seconds)
        session.supervise(self.dir, "", clock=self.clock, sleep=pool.sleep, timer=NoTimer, spawn=pool.spawn,
                          watch=self.watch(0), refused=lambda job, tokens: False, gpu=lambda: gpu,
                          ask=lambda: self.asked.append(self.clock.now) or "asked", **options)
        return pool

    def test_runs_share_the_card_only_while_their_declared_memory_fits(self):
        some = {"vram_gb": 16}
        on_40, on_80 = card(40), card(80)
        # The need, the margin and what the others declared, against the card's total.
        self.assertTrue(session.fits(some, [], 3, None))
        self.assertTrue(session.fits(some, [some], 3, on_40))
        self.assertFalse(session.fits(some, [some, some], 3, on_40))
        self.assertTrue(session.fits(some, [some, some], 3, on_80))
        self.assertTrue(session.fits({"vram_gb": 22}, [some], 3, on_40))
        self.assertFalse(session.fits({"vram_gb": 22.5}, [some], 3, on_40))
        # Never more runs than slots, and never beside a card that cannot be read.
        self.assertFalse(session.fits(some, [some], 1, on_80))
        self.assertFalse(session.fits(some, [some], 3, None))
        # A run that took more than it declared holds the next one back.
        self.assertFalse(session.fits(some, [{"vram_gb": 4}], 3, card(40, used_gb=30)))
        self.assertTrue(session.fits(some, [{"vram_gb": 4}], 3, card(40, used_gb=22)))
        # In a session: three of 16 GB on a 40 GB card run two at a time, on 80 GB all at once.
        for total, most in ((40, 2), (80, 3)):
            self.start(idle_s=60, slots=3)
            for name in ("c-1", "c-2", "c-3"):
                self.add(f"{name}-{total}", vram_gb=16)
            pool = self.overlap([100, 100, 100], 3, card(total))
            self.assertEqual(len(pool.together()), most, pool.timeline)
            self.assertEqual(len(pool.started()), 3)
            self.assertEqual(len(self.ran), 3)
            self.ran.clear()

    def test_an_exclusive_run_and_one_that_declares_nothing_run_alone(self):
        small = {"vram_gb": 4}
        for alone in ({"vram_gb": 4, "exclusive": True}, {}, {"vram_gb": None}, {"vram_gb": 0}):
            self.assertIsNone(session.need_mib(alone))
            self.assertTrue(session.fits(alone, [], 4, card(80)))
            self.assertFalse(session.fits(alone, [small], 4, card(80)), alone)
            self.assertFalse(session.fits(small, [alone], 4, card(80)), alone)
        self.start(idle_s=60, slots=4)
        self.add("c-1", vram_gb=4)
        self.add("c-2", vram_gb=24, exclusive=True)
        self.add("c-3", vram_gb=4)
        self.add("c-4")
        pool = self.overlap([100, 100, 100, 100, 100], 4, card(80))
        # The small ones share; each of the others had the card to itself.
        self.assertIn(["c-1", "c-3"], pool.timeline)
        for alone in ("c-2", "c-4"):
            self.assertTrue(all(names == [alone] for names in pool.timeline if alone in names), pool.timeline)
        self.assertEqual(sorted(self.ran), ["c-1", "c-2", "c-3", "c-4"])

    def test_two_runs_of_one_recipe_never_build_in_the_same_folder_at_once(self):
        self.assertFalse(session.fits({"vram_gb": 4, "work_dir": "/w/a"}, [{"vram_gb": 4, "work_dir": "/w/a"}], 4,
                                      card(80)))
        self.assertTrue(session.fits({"vram_gb": 4, "work_dir": "/w/b"}, [{"vram_gb": 4, "work_dir": "/w/a"}], 4,
                                     card(80)))
        self.start(idle_s=60, slots=4)
        self.add("c-1", vram_gb=4, work_dir="/w/unirig")
        self.add("c-2", vram_gb=4, work_dir="/w/unirig")
        self.add("c-3", vram_gb=4, work_dir="/w/meshanything")
        pool = self.overlap([100, 100, 100], 4, card(40))
        self.assertIn(["c-1", "c-3"], pool.timeline)
        self.assertFalse(any({"c-1", "c-2"} <= set(names) for names in pool.timeline), pool.timeline)
        # The second waited for the first, and then ran.
        self.assertEqual(pool.started(), ["c-1", "c-3", "c-2"])

    def test_a_large_run_is_passed_over_a_few_times_and_then_nothing_passes_it(self):
        big, small, running = {"vram_gb": 36}, {"vram_gb": 4}, [{"vram_gb": 4}]
        queue = [("1", big), ("2", small)]
        self.assertEqual(session.admit(queue, running, 2, card(40), {}), 1)
        self.assertEqual(session.admit(queue, running, 2, card(40), {"1": session.MAX_SKIPS - 1}), 1)
        self.assertIsNone(session.admit(queue, running, 2, card(40), {"1": session.MAX_SKIPS}))
        self.assertEqual(session.admit(queue, [], 2, card(40), {"1": session.MAX_SKIPS}), 0)
        # In a session: a long small run, the large one, then a stream of short small ones.
        self.start(idle_s=60, slots=2, max_life_s=7200)
        self.add("c-long", vram_gb=4)
        self.add("c-big", vram_gb=36)
        for number in range(1, 7):
            self.add(f"c-s{number}", vram_gb=4)
        pool = self.overlap([400] + [20] * 7, 2, card(40))
        started = pool.started()
        self.assertEqual(started[:4], ["c-long", "c-s1", "c-s2", "c-s3"])
        # Passed three times, the large run is next, alone, before the rest.
        self.assertEqual(started[4], "c-big")
        self.assertTrue(all(names == ["c-big"] for names in pool.timeline if "c-big" in names))
        self.assertEqual(started[5:], ["c-s4", "c-s5", "c-s6"])
        self.assertEqual(len(self.ran), 8)

    def test_a_run_waiting_only_for_its_own_recipe_holds_no_other_run_back(self):
        mine, other = {"vram_gb": 4, "work_dir": "/w/unirig"}, {"vram_gb": 4, "work_dir": "/w/bpt"}
        queue = [("1", mine), ("2", other)]
        self.assertEqual(session.admit(queue, [mine], 4, card(80), {"1": session.MAX_SKIPS + 5}), 1)
        # Once its own recipe's run has ended, it is the next to start.
        self.assertEqual(session.admit(queue, [other], 4, card(80), {"1": session.MAX_SKIPS}), 0)
        # In a session: a long run, a second of its recipe, then independent
        # runs of other recipes, which all start beside the long one.
        self.start(idle_s=60, slots=4, max_life_s=7200)
        self.add("c-long", vram_gb=4, work_dir="/w/unirig")
        self.add("c-again", vram_gb=4, work_dir="/w/unirig")
        for number in range(1, 6):
            self.add(f"c-o{number}", vram_gb=4, work_dir=f"/w/other-{number}")
        pool = self.overlap([400, 20] + [20] * 5, 4, card(80))
        started = pool.started()
        self.assertEqual(started[:6], ["c-long", "c-o1", "c-o2", "c-o3", "c-o4", "c-o5"], pool.timeline)
        self.assertEqual(started[6], "c-again")
        self.assertFalse(any({"c-long", "c-again"} <= set(names) for names in pool.timeline), pool.timeline)
        self.assertEqual(len(self.ran), 7)

    def test_queueing_is_answered_at_once_while_a_run_is_busy_and_twice_queues_once(self):
        self.start(idle_s=60, slots=1)
        self.add("c-1")
        answers = []

        def during(name):
            if name == "c-1":
                # The supervisor is inside a run: queueing does not wait for it.
                answers.append(self.add("c-2"))
                answers.append(self.add("c-2"))
                answers.append(self.add("c-3"))
                answers.append(self.add("c-2"))

        self.supervise(watch=self.watch(100, during))
        first, again, other, third = answers
        self.assertEqual((first["queued"], first["queue_position"], first.get("already")), (True, 1, None))
        self.assertEqual((again["queued"], again["queue_position"], again["already"]), (True, 1, True))
        self.assertEqual(other["queue_position"], 2)
        self.assertEqual(third["already"], True)
        # Queued once, run once.
        self.assertEqual(self.ran, ["c-1", "c-2", "c-3"])
        self.assertEqual(self.status()["done"], ["c-1", "c-2", "c-3"])
        # Asking again after it ran changes nothing and starts nothing.
        late = self.add("c-2")
        self.assertEqual((late["queued"], late.get("already")), (False, None))
        self.start()
        late = self.add("c-2")
        self.assertEqual((late["already"], late["queue_position"]), (True, 0))
        self.assertEqual(list((self.dir / "queue").glob("*.json")), [])

    def test_the_idle_window_waits_for_a_first_run_only_as_long_as_the_grace(self):
        # Nothing ever queued: the grace, then the window.
        self.start(idle_s=120, first_job_grace_s=300)
        started = self.clock.now
        self.assertEqual(session.report(self.dir, self.clock, gpu=lambda: None)["state"], "idle")
        self.assertEqual(self.supervise(), "idle")
        self.assertEqual(self.asked, [started + 300 + 120])
        # A first run that arrives late in the grace still finds the session,
        # and from its end the window is the window: the grace is spent.
        self.asked.clear()
        self.start(idle_s=120, first_job_grace_s=300)
        started = self.clock.now

        def late(seconds):
            if not self.ran and self.clock.now >= started + 400 and not list((self.dir / "queue").glob("*.json")):
                self.add("c-first")
            self.clock.now += seconds

        session.supervise(self.dir, "", clock=self.clock, sleep=late, timer=NoTimer, watch=self.watch(50),
                          spawn=Inline, refused=lambda job, tokens: False,
                          ask=lambda: self.asked.append(self.clock.now))
        self.assertEqual(self.ran, ["c-first"])
        self.assertEqual(self.asked, [started + 405 + 50 + 120])
        # A first run that ends inside the grace: the window counts from its end.
        self.asked.clear()
        self.ran.clear()
        self.start(idle_s=120, first_job_grace_s=1800)
        self.add("c-early")
        started = self.clock.now
        self.supervise(watch=self.watch(50))
        self.assertEqual(self.asked, [started + 50 + 120])

    def test_the_status_shows_each_slot_what_each_run_declared_and_the_card(self):
        self.start(idle_s=60, slots=3)
        self.add("c-1", vram_gb=8)
        self.add("c-2", vram_gb=5)
        self.add("c-3", vram_gb=30)
        seen = []
        pool = Pool(self, [100, 100, 100])

        def sleep(seconds):
            seen.append(session.report(self.dir, self.clock, gpu=lambda: card(40, 9)))
            pool.sleep(seconds)

        session.supervise(self.dir, "", clock=self.clock, sleep=sleep, timer=NoTimer, spawn=pool.spawn,
                          watch=self.watch(0), refused=lambda job, tokens: False, gpu=lambda: card(40, 9),
                          ask=lambda: "asked")
        report = seen[0]
        self.assertEqual(report["state"], "busy")
        self.assertEqual([(slot["slot"], slot["state"], slot.get("run_id"), slot.get("vram_gb"))
                          for slot in report["slots"]],
                         [(1, "starting", "c-1", 8), (2, "starting", "c-2", 5), (3, "free", None, None)])
        self.assertEqual(report["waiting"], [{"run_id": "c-3", "vram_gb": 30, "exclusive": False, "passed_over": 0,
                                              "needs": None}])
        self.assertEqual((report["vram_declared_gb"], report["vram_margin_gb"]), (13, 2))
        self.assertEqual((report["gpu"]["memory_total_mib"], report["gpu"]["memory_used_mib"]), (40960, 9216))
        self.assertEqual(report["current"], "c-1")
        # Afterwards every slot is free again.
        self.assertTrue(all(slot == {"slot": slot["slot"], "state": "free"} for slot in seen[-1]["slots"]))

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

    def test_a_step_starts_by_itself_once_the_step_it_needs_has_finished(self):
        self.start(slots=2)
        # Queued together, as run_pipeline queues a chain; another run that
        # needs nothing is behind them.
        self.add("c-mesh", vram_gb=8)
        self.add("c-retopo", vram_gb=8, needs="c-mesh")
        self.add("c-rig", vram_gb=8, needs="c-retopo")
        self.add("c-other", vram_gb=8)
        waiting = session.report(self.dir, self.clock)["waiting"]
        self.assertEqual([w["needs"] for w in waiting], [None, "c-mesh", "c-retopo", None])
        pool = self.overlap([100, 100, 100, 100], slots=2, gpu=card(40))
        # The unrelated run did not wait for the chain: it shared the card
        # with the first step from the start.
        self.assertEqual(pool.timeline[0], ["c-mesh", "c-other"])
        self.assertEqual(pool.started(), ["c-mesh", "c-other", "c-retopo", "c-rig"])
        # A step never ran beside the one it needs, though a slot and the
        # memory were free for it.
        for names in pool.timeline:
            self.assertFalse({"c-mesh", "c-retopo"} <= set(names), names)
            self.assertFalse({"c-retopo", "c-rig"} <= set(names), names)
        self.assertEqual(sorted(self.status()["done"]), ["c-mesh", "c-other", "c-retopo", "c-rig"])
        # Waiting for a step is not being passed over: nothing was held back.
        self.assertEqual(self.status()["skipped"], {})

    def test_a_failed_step_ends_every_step_after_it_with_the_reason_and_nothing_else(self):
        self.start()
        self.add("c-mesh")
        self.add("c-retopo", needs="c-mesh")
        self.add("c-rig", needs="c-retopo")
        self.add("c-other")

        def stand_in(run, token, tick=None, limit=None):
            name = Path(run).name
            self.ran.append(name)
            self.clock.sleep(10)
            state = {"state": "failed", "reason": "stage generate exited 1"} if name == "c-mesh" else {
                "state": "finished"}
            launcher.write_json(Path(run) / "status.json", state)

        self.assertEqual(self.supervise(watch=stand_in), "idle")
        # The steps after the failure never ran; the unrelated run did.
        self.assertEqual(self.ran, ["c-mesh", "c-other"])
        retopo, rig = self.run_state("c-retopo"), self.run_state("c-rig")
        self.assertEqual((retopo["state"], rig["state"]), ("interrupted", "interrupted"))
        self.assertIn("run c-mesh, ended failed (stage generate exited 1)", retopo["reason"])
        self.assertIn("run c-retopo, ended interrupted", rig["reason"])
        self.assertEqual(sorted(self.status()["done"]), ["c-mesh", "c-other", "c-retopo", "c-rig"])
        self.assertEqual(session.report(self.dir, self.clock)["queued"], [])

    def test_a_step_whose_needed_run_is_not_on_the_runtime_or_is_misnamed_is_ended(self):
        self.start()
        self.add("c-lost", needs="c-never-queued")
        self.add("c-odd", needs="../c-x")
        self.assertEqual(self.supervise(), "idle")
        self.assertEqual(self.ran, [])
        self.assertIn("is not on this runtime", self.run_state("c-lost")["reason"])
        self.assertIn("not named as a run", self.run_state("c-odd")["reason"])

    def test_a_cancelled_run_is_unqueued_and_one_that_ended_is_left_alone(self):
        self.start()
        self.add("c-a")
        self.add("c-b", needs="c-a")
        self.assertEqual(session.cancel(self.dir, self.root / "c-b"), {"cancelled": True, "state": "queued"})
        self.assertEqual(session.cancel(self.dir, self.root / "c-none"), {"cancelled": False, "state": "missing"})
        self.assertEqual(self.supervise(), "idle")
        self.assertEqual(self.ran, ["c-a"])
        self.assertEqual(self.run_state("c-b")["reason"], "cancelled before it started")
        self.assertEqual(session.cancel(self.dir, self.root / "c-a"), {"cancelled": False, "state": "finished"})
        self.assertFalse((self.root / "c-a" / "cancel").exists())
        out = io.StringIO()
        with mock.patch("sys.stdout", out):
            session.main(["modelpnt_session.py", str(self.dir), "--cancel", str(self.root / "c-b")])
        self.assertEqual(json.loads(out.getvalue())["cancelled"], False)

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
                          spawn=Inline,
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
                          spawn=Inline, tokens=tokens, refused=refused, ask=lambda: "asked")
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
                          spawn=Inline, tokens=tokens, refused=lambda job, tokens: tokens() != TOKEN, ask=lambda: "asked")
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

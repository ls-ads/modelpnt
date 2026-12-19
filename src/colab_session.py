"""A session: one Colab runtime that runs queued jobs, so the environment
the first job built is still on the disk for the next, and several jobs
that fit on the card together can share it.

    modelpnt_session.py DIR                    supervise the queue (detached)
    modelpnt_session.py DIR --enqueue RUN_DIR  add a run to the queue
    modelpnt_session.py DIR --token            hand over a fresh storage token
    modelpnt_session.py DIR --cancel RUN_DIR   end a run: unqueue it, or stop it
    modelpnt_session.py DIR --status           print one JSON line

The session folder holds session.json (who started it, for what, until
when, how many slots; no secrets), status.json, and three folders with one
numbered file per run: `queue` for those waiting, `running`, and `done`.
Each run has its own folder, laid out as for any detached run; the
supervisor runs each with launcher.py's `watch`.

Which run starts next (see `fits` and `admit`):

- at most `slots` runs at once, one by default;
- a run says how much GPU memory it needs (`vram_gb` in its job.json); one
  that does not say, or is marked `exclusive`, runs alone;
- a run starts beside others only if its need fits in the card's total
  memory less what the running ones declared and a margin, and also in what
  nvidia-smi says is free now, so a run that takes more than it declared
  holds the next one back instead of crashing it;
- two runs that build in the same work folder, which is two runs of one
  recipe, never overlap;
- runs start in the order they were queued, except that a later run may go
  ahead of one that does not fit yet. A run passed over `MAX_SKIPS` times
  for want of memory or of the whole card is passed over no more: nothing
  behind it starts until it has. One that waits only for another run of
  its own recipe holds nobody back, since nothing that starts meanwhile
  makes it start any later.

A run may name one other run on this runtime that it `needs`: a step of a
pipeline, whose input is the product of the step before (see `blocked`).
It waits in the queue, passed by others and holding nobody back, until
that run has finished, and is ended unstarted, with the reason, if that
run ended any other way. So a chain goes on by itself, one step after the
other, with no call from outside.

Queueing a run never waits for the supervisor: `--enqueue` writes a file
and returns. It can be repeated for the same run and queues it once.

The runtime exists only while there is work, or inside the idle window
the person chose, and never past its hard lifetime:

- nothing queued or running for `idle_s` ends the session. Before the
  first run has been queued the window starts `first_job_grace_s` after the
  session did, so a first job whose inputs are still being staged does not
  find the session gone;
- `max_life_s` after it started, or at the recorded stop time if that is
  earlier, the session ends whatever is running;
- either way the supervisor asks Colab to take the runtime back
  (launcher.unassign) and exits.

Nothing here keeps a runtime alive. Reading the status does not restart
the idle window; only a queued run does. If Colab takes the runtime back
first, the session is simply over.

The storage token lasts about an hour, and a queue can outlast it. A fresh
one arrives with every run that is queued and with `--token`, through a
named pipe: it is held in memory and never written to a file. A run whose
turn comes with a token the bucket refuses waits for a fresh one, for at
most the idle window, and then fails.

Standard library only. modelpnt copies this file next to launcher.py.
"""
import json
import os
from pathlib import Path
import sys
import threading
import time

import launcher

PIPE = "token.pipe"
POLL_S = 5
# GPU memory left unpromised when runs share the card: what the driver and
# each process's own context take is in nobody's declared need.
MARGIN_MIB = 2048
# How often a waiting run may be passed over by later ones that fit.
MAX_SKIPS = 3


class Tokens:
    """The newest storage token, in memory. Called like a function by the
    launcher's Store, so every request carries the newest one."""

    def __init__(self, token="", folder=None, clock=time.time):
        self.value = token
        self.clock = clock
        self.arrived = clock() if token else 0.0
        self.pipe = None
        self.pending = b""
        if folder is not None and hasattr(os, "mkfifo"):
            path = Path(folder) / PIPE
            path.unlink(missing_ok=True)
            os.mkfifo(path, 0o600)
            self.pipe = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
            # Held open so a writer closing its end is not the end of the pipe.
            self.keep = os.open(path, os.O_WRONLY | os.O_NONBLOCK)

    def __call__(self):
        return self.value

    def offer(self, token):
        if token:
            self.value = token
            self.arrived = self.clock()

    def drain(self):
        """Take whatever tokens have been written to the pipe; the last wins."""
        if self.pipe is None:
            return
        try:
            while data := os.read(self.pipe, 65536):
                self.pending += data
        except BlockingIOError:
            pass
        *lines, self.pending = self.pending.split(b"\n")
        for line in lines:
            self.offer(line.decode("ascii", "ignore").strip())


def deliver(folder, token):
    """Write a token to the supervisor's pipe. False when nobody listens."""
    if not token or not hasattr(os, "mkfifo"):
        return False
    try:
        pipe = os.open(Path(folder) / PIPE, os.O_WRONLY | os.O_NONBLOCK)
    except OSError:
        return False
    try:
        os.write(pipe, token.encode() + b"\n")
    finally:
        os.close(pipe)
    return True


def waiting(folder):
    """The queue's entries, oldest first."""
    return sorted((Path(folder) / "queue").glob("*.json"))


def need_mib(item):
    """The GPU memory a run declared, or None for one that runs alone:
    marked exclusive, or with no figure to go by."""
    need = item.get("vram_gb")
    if item.get("exclusive") or not isinstance(need, (int, float)) or need <= 0:
        return None
    return int(need * 1024)


def fits(item, running, slots, card):
    """Whether a queued run may start beside the running ones. `card` is
    what nvidia-smi says now, or None when it says nothing."""
    if len(running) >= slots:
        return False
    if not running:
        # The whole card: there is nothing better to wait for.
        return True
    need = need_mib(item)
    if need is None or any(need_mib(other) is None for other in running):
        return False
    if same_folder(item, running):
        return False
    if not card:
        # Memory that cannot be read cannot be shared out.
        return False
    declared = sum(need_mib(other) for other in running)
    free_now = card["memory_total_mib"] - card["memory_used_mib"]
    return need + MARGIN_MIB <= min(card["memory_total_mib"] - declared, free_now)


def same_folder(item, running):
    """Whether a run of the same recipe, building in the same folder, is running."""
    return bool(item.get("work_dir")) and any(other.get("work_dir") == item["work_dir"] for other in running)


def admit(queued, running, slots, card, skipped):
    """The index of the queued run to start now, or None. First come,
    first served; a later run may pass one that does not fit yet, until
    that one has been passed `MAX_SKIPS` times. A run held back only by a
    running run of its own recipe starts when that one ends, whatever
    else has started, so it is passed without limit."""
    for index, (name, item) in enumerate(queued):
        if fits(item, running, slots, card):
            return index
        if skipped.get(name, 0) >= MAX_SKIPS and not same_folder(item, running):
            return None
    return None


def entry_of(run):
    """What a queue entry says of a run, read once from its job.json."""
    job = launcher.read_json(Path(run) / "job.json", {}) or {}
    entry = {"vram_gb": job.get("vram_gb"), "exclusive": bool(job.get("exclusive")), "work_dir": job.get("work_dir")}
    if job.get("needs"):
        entry["needs"] = str(job["needs"])
    return entry


# How a run can have ended without finishing.
ENDED_BADLY = ("failed", "deadline", "interrupted")


def blocked(item):
    """Whether a queued run must still wait for the run it needs: None when
    it may start, "" while that run is queued or running, and the reason
    when that run ended without finishing, so this one never can start."""
    needs = item.get("needs")
    if not needs:
        return None
    if not launcher.inside(needs) or "/" in needs:
        return "the run it needs is not named as a run"
    run = Path(item.get("run", ""))
    if (run / "cancel").exists():
        return None
    status = launcher.read_json(run.parent / needs / "status.json", {}) or {}
    state = status.get("state")
    if state == "finished":
        return None
    if state in ENDED_BADLY:
        why = status.get("reason") or "no reason was recorded"
        return f"the step before it, run {needs}, ended {state} ({why}), so this step has no input"
    if state is None:
        return f"the step before it, run {needs}, is not on this runtime"
    return ""


def cancel(folder, run):
    """Ask for a run to end. One still waiting is ended by the supervisor on
    its next turn, and one running by its launcher, which stops the workload
    and uploads what there is. Asking twice, or for a run that has ended,
    changes nothing."""
    run = Path(run)
    status = launcher.read_json(run / "status.json", {}) or {}
    state = status.get("state")
    if state is None:
        return {"cancelled": False, "state": "missing"}
    if state in ("finished",) + ENDED_BADLY:
        return {"cancelled": False, "state": state}
    (run / "cancel").write_text("", encoding="utf-8")
    return {"cancelled": True, "state": state}


def position(folder, name):
    """A run's place among those still waiting, itself included; 0 once it
    has started."""
    names = [p.name for p in waiting(folder)]
    return names.index(name) + 1 if name in names else 0


def enqueue(folder, run, token="", clock=time.time, deliver=deliver):
    """Put a run at the end of the queue, and return at once: nothing here
    waits for the supervisor or for a running job. The entry's number is
    taken by creating its file, so two callers cannot take the same place.
    A run is queued once however often this is called for it, so a caller
    that never saw the answer can ask again. Refused once the session has
    ended: nothing would ever run it."""
    folder, run = Path(folder), Path(run)
    status = launcher.read_json(folder / "status.json", {}) or {}
    if status.get("state") in (None, "released") or not launcher.alive(status.get("pid")):
        return {"queued": False, "state": status.get("state") or "missing", "reason": "the session has ended"}
    deliver(folder, token)
    try:
        # Whoever makes this file queues the run; anyone later finds it.
        claim = open(run / "queued.json", "x", encoding="utf-8")
    except FileExistsError:
        for _ in range(50):
            name = (launcher.read_json(run / "queued.json", {}) or {}).get("entry")
            if name:
                break
            time.sleep(0.1)
        return {"queued": True, "already": True, "queue_position": position(folder, name),
                "state": status.get("state")}
    queue = folder / "queue"
    number = max([int(p.stem) for p in queue.glob("*.json")] + [int(status.get("taken", 0))]) + 1
    item = dict(entry_of(run), run=str(run), run_id=run.name, queued_unix=clock())
    while True:
        entry = queue / f"{number:06d}.json"
        try:
            with open(entry, "x", encoding="utf-8") as file:
                json.dump(item, file)
            break
        except FileExistsError:
            number += 1
    launcher.write_json(run / "status.json", {
        "state": "queued", "run_id": run.name, "queued_unix": clock(), "queue_dir": str(queue),
        "queue_entry": entry.name, "storage": {"state": "off", "uploaded": 0, "restored": 0},
    })
    with claim:
        json.dump({"entry": entry.name}, claim)
    return {"queued": True, "queue_position": position(folder, entry.name), "state": status.get("state")}


def report(folder, clock=time.time, gpu=launcher.gpu):
    """What `show_session` reads. Reading it changes nothing."""
    folder = Path(folder)
    info = launcher.read_json(folder / "session.json", {}) or {}
    status = launcher.read_json(folder / "status.json", {}) or {}
    state = status.get("state", "missing")
    if state != "released" and not launcher.alive(status.get("pid")):
        # The supervisor is gone without having ended the session.
        state = "interrupted"
    now = clock()
    running = status.get("running", []) if state not in ("released", "interrupted") else []
    slots = [{"slot": number, "state": "free"} for number in range(1, int(info.get("slots", 1)) + 1)]
    for item in running:
        stage = (launcher.read_json(Path(item["run"]) / "status.json", {}) or {}).get("stage", "")
        slots[item["slot"] - 1] = {
            "slot": item["slot"], "state": item.get("state", "running"), "run_id": item["run_id"],
            "vram_gb": item.get("vram_gb"), "exclusive": need_mib(item) is None, "stage": stage,
            "elapsed_s": int(now - item.get("started_unix", now)),
        }
    skipped = status.get("skipped", {})
    queued = [(p.name, launcher.read_json(p, {}) or {}) for p in waiting(folder)]
    result = {
        "state": state, "session_id": info.get("session_id", ""), "current": status.get("current", ""),
        "queued": [item.get("run_id", "") for _, item in queued],
        "waiting": [{"run_id": item.get("run_id", ""), "vram_gb": item.get("vram_gb"),
                     "exclusive": need_mib(item) is None, "passed_over": skipped.get(name, 0),
                     "needs": item.get("needs")}
                    for name, item in queued],
        "slots": slots, "gpu": gpu(),
        "vram_declared_gb": sum(item.get("vram_gb") or 0 for item in running if need_mib(item) is not None),
        "vram_margin_gb": MARGIN_MIB // 1024,
        "done": status.get("done", []), "reason": status.get("reason"),
        "life_remaining_s": max(0, int(status.get("life_end_unix", now) - now)),
        "token_age_s": int(now - status["token_unix"]) if status.get("token_unix") else None,
        "release": status.get("release"),
    }
    if state == "idle":
        result["idle_remaining_s"] = max(0, int(status.get("idle_since_unix", now) + info.get("idle_s", 0) - now))
    return result


def token_refused(job, tokens, store=launcher.Store):
    """Whether the bucket refuses the token now, asked with one listing:
    a run that would fail on its first request waits for a fresh one."""
    if not job.get("bucket"):
        return False
    if not tokens():
        return True
    try:
        store(job["bucket"], job["prefix"], tokens).names(job["out_name"])
    except launcher.StoreError as error:
        return error.code == 401
    return False


def fail(run, reason, clock=time.time):
    """End a run that never started, in its own status file."""
    launcher.write_json(Path(run) / "status.json", {
        "state": "interrupted", "run_id": Path(run).name, "reason": reason, "ended_unix": clock(),
        "storage": {"state": "off", "uploaded": 0, "restored": 0},
    })


class Started:
    """What `spawn` returns: a job on a thread of its own."""

    def __init__(self, work):
        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()

    def is_alive(self):
        return self.thread.is_alive()


def supervise(folder, token="", clock=time.time, sleep=time.sleep, watch=launcher.watch, ask=launcher.unassign,
              tokens=None, refused=token_refused, timer=threading.Timer, spawn=Started, gpu=launcher.gpu):
    """Run the queue until the idle window or the lifetime ends, then give
    the runtime back. Returns why it ended."""
    folder = Path(folder)
    info = launcher.read_json(folder / "session.json")
    for name in ("queue", "running", "done"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    started = clock()
    # Whichever comes first: the time modelpnt recorded, or the lifetime
    # counted on this machine's clock, so a wrong clock cannot extend it.
    life_end = min(info["stop_at_unix"], started + info["max_life_s"])
    # Work stops this long before the end, so the last upload fits.
    work_end = life_end - min(300, max(30, info["max_life_s"] // 20))
    idle_s, poll_s, slots = info["idle_s"], info.get("poll_s", POLL_S), max(1, int(info.get("slots", 1)))
    tokens = tokens or Tokens(token, folder, clock)
    # Until a first run is queued the idle window starts after the grace:
    # its inputs may still be on their way to the bucket.
    status = {"state": "idle", "pid": os.getpid(), "started_unix": started, "life_end_unix": life_end,
              "idle_since_unix": started + info.get("first_job_grace_s", 0), "current": "", "done": [], "taken": 0,
              "running": [], "skipped": {}}
    running = []  # one dict per started run: its entry, and what is shown of it
    token_dead = [False]
    lock = threading.Lock()

    def save(**changes):
        with lock:
            shown = [{k: v for k, v in item.items() if k not in ("handle", "entry")} for item in running]
            current = shown[0]["run_id"] if shown else ""
            status.update(changes, running=shown, current=current, updated_unix=clock(),
                          token_unix=tokens.arrived or None)
            launcher.write_json(folder / "status.json", status)

    def release(reason):
        for entry in waiting(folder):
            item = launcher.read_json(entry, {}) or {}
            fail(item.get("run", folder / "lost"), f"the session ended ({reason}) before this run started", clock)
            entry.unlink(missing_ok=True)
        save(state="released", reason=reason, ended_unix=clock())
        save(release=ask())
        return reason

    def past_life():
        # A last upload that will not end does not hold the runtime: at the
        # lifetime it goes, whatever this process is in the middle of.
        release("lifetime")
        os._exit(0)

    def work(item, job):
        """One run, from its turn to its end, on a thread of its own."""
        run = Path(item["run"])
        try:
            if clock() >= work_end:
                fail(run, "the session's lifetime ended before this run started", clock)
            elif refused(job, tokens) and not wait_for_token(job, tokens, idle_s, token_dead, item, save, refused,
                                                           clock, sleep, poll_s, life_end):
                fail(run, "the bucket refused the storage token and no fresh one arrived in the idle window", clock)
            else:
                item["state"] = "running"
                watch(run, tokens, limit=work_end)
        except Exception as error:  # noqa: BLE001 - one run's failure is not the session's
            fail(run, f"the launcher failed ({type(error).__name__})", clock)
        finally:
            item["ended"] = True

    def reap():
        for item in [item for item in running if item.get("ended") and not item["handle"].is_alive()]:
            running.remove(item)
            item["entry"].replace(folder / "done" / item["entry"].name)
            save(done=status["done"] + [item["run_id"]], idle_since_unix=clock())

    def begin(entry, item, job):
        moved = folder / "running" / entry.name
        entry.replace(moved)
        free = min(set(range(1, slots + 1)) - {other["slot"] for other in running})
        item = dict(item, slot=free, state="starting", started_unix=clock(), entry=moved)
        running.append(item)
        save(state="busy", taken=max(status["taken"], int(entry.stem)))
        item["handle"] = spawn(lambda: work(item, job))

    guard = timer(max(0, life_end - clock()), past_life)
    guard.daemon = True
    guard.start()
    save()
    try:
        while True:
            tokens.drain()
            if clock() >= life_end:
                return release("lifetime")
            reap()
            while len(running) < slots:
                queued = []
                for entry in waiting(folder):
                    item = launcher.read_json(entry, {}) or {}
                    job = launcher.read_json(Path(item.get("run", "")) / "job.json")
                    why = blocked(item) if isinstance(job, dict) else None
                    if isinstance(job, dict) and (Path(item["run"]) / "cancel").exists():
                        why = "cancelled before it started"
                    if why:
                        # It can never start: ended here, with the reason,
                        # and its place in the queue is given up.
                        fail(item["run"], why, clock)
                        entry.replace(folder / "done" / entry.name)
                        save(done=status["done"] + [item.get("run_id", "")],
                             taken=max(status["taken"], int(entry.stem)))
                    elif why == "":
                        # Waiting for the run it needs: not offered a slot,
                        # so it is not passed over and holds nobody back.
                        continue
                    elif isinstance(job, dict):
                        queued.append((entry, item, job))
                    else:
                        # Nothing to run: its number is taken for good all the same.
                        entry.unlink(missing_ok=True)
                        save(taken=max(status["taken"], int(entry.stem)))
                # The card is read only when a run might start beside another.
                card = gpu() if running and queued and slots > 1 else None
                choice = admit([(entry.name, item) for entry, item, _ in queued], running, slots, card,
                               status["skipped"])
                if choice is None:
                    break
                for entry, _, _ in queued[:choice]:
                    status["skipped"][entry.name] = status["skipped"].get(entry.name, 0) + 1
                status["skipped"].pop(queued[choice][0].name, None)
                begin(*queued[choice])
                reap()
            if running or waiting(folder):
                waiting_for_token = running and all(item.get("state") == "needs_token" for item in running)
                save(state="needs_token" if waiting_for_token else "busy")
            elif clock() - status["idle_since_unix"] >= idle_s:
                return release("idle")
            else:
                save(state="idle")
            sleep(poll_s)
    finally:
        guard.cancel()


def wait_for_token(job, tokens, idle_s, token_dead, item, save, refused, clock, sleep, poll_s, life_end):
    """Wait for a token the bucket accepts, at most the idle window and
    never past the lifetime. Once one wait has run out, later runs do not
    wait again until a fresh token has arrived."""
    seen = tokens.arrived
    if token_dead[0]:
        return False
    until = min(clock() + idle_s, life_end)
    while clock() < until:
        item["state"] = "needs_token"
        save(state="needs_token")
        tokens.drain()
        if tokens.arrived != seen:
            if not refused(job, tokens):
                token_dead[0] = False
                return True
            seen = tokens.arrived
        sleep(poll_s)
    token_dead[0] = True
    return False


def main(argv):
    folder = Path(argv[1])
    mode = argv[2] if len(argv) > 2 else ""
    if mode == "--status":
        print(json.dumps(report(folder)))
        return 0
    if mode == "--cancel":
        print(json.dumps(cancel(folder, argv[3])))
        return 0
    token = sys.stdin.readline().strip()
    if mode == "--enqueue":
        print(json.dumps(enqueue(folder, argv[3], token)))
        return 0
    if mode == "--token":
        print(json.dumps({"delivered": deliver(folder, token)}))
        return 0
    supervise(folder, token)
    # Whatever a run's thread is still in the middle of, the session is over.
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main(sys.argv))

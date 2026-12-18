"""A session: one Colab runtime that runs queued jobs one after another, so
the environment the first job built is still on the disk for the next.

    modelpnt_session.py DIR                    supervise the queue (detached)
    modelpnt_session.py DIR --enqueue RUN_DIR  add a run to the queue
    modelpnt_session.py DIR --token            hand over a fresh storage token
    modelpnt_session.py DIR --status           print one JSON line

The session folder holds session.json (who started it, for what, until
when; no secrets), status.json, a queue folder with one numbered file per
waiting run, and a done folder. Each run has its own folder, laid out as
for any detached run; the supervisor runs them with launcher.py's `watch`,
in the order they were queued.

The runtime exists only while there is work, or inside the idle window
the person chose, and never past its hard lifetime:

- an empty queue for `idle_s` ends the session;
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


def enqueue(folder, run, token="", clock=time.time, deliver=deliver):
    """Put a run at the end of the queue. The entry's number is taken by
    creating its file, so two callers cannot take the same place. Refused
    once the session has ended: nothing would ever run it."""
    folder, run = Path(folder), Path(run)
    status = launcher.read_json(folder / "status.json", {}) or {}
    if status.get("state") in (None, "released") or not launcher.alive(status.get("pid")):
        return {"queued": False, "state": status.get("state") or "missing", "reason": "the session has ended"}
    deliver(folder, token)
    queue = folder / "queue"
    number = max([int(p.stem) for p in queue.glob("*.json")] + [int(status.get("taken", 0))]) + 1
    while True:
        entry = queue / f"{number:06d}.json"
        try:
            with open(entry, "x", encoding="utf-8") as file:
                json.dump({"run": str(run), "run_id": run.name, "queued_unix": clock()}, file)
            break
        except FileExistsError:
            number += 1
    launcher.write_json(run / "status.json", {
        "state": "queued", "run_id": run.name, "queued_unix": clock(), "queue_dir": str(queue),
        "queue_entry": entry.name, "storage": {"state": "off", "uploaded": 0, "restored": 0},
    })
    return {"queued": True, "queue_position": len([p for p in waiting(folder) if p.name <= entry.name]),
            "state": status.get("state")}


def report(folder, clock=time.time):
    """What `show_session` reads. Reading it changes nothing."""
    folder = Path(folder)
    info = launcher.read_json(folder / "session.json", {}) or {}
    status = launcher.read_json(folder / "status.json", {}) or {}
    state = status.get("state", "missing")
    if state != "released" and not launcher.alive(status.get("pid")):
        # The supervisor is gone without having ended the session.
        state = "interrupted"
    now = clock()
    result = {
        "state": state, "session_id": info.get("session_id", ""), "current": status.get("current", ""),
        "queued": [(launcher.read_json(p, {}) or {}).get("run_id", "") for p in waiting(folder)],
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


def supervise(folder, token="", clock=time.time, sleep=time.sleep, watch=launcher.watch, ask=launcher.unassign,
              tokens=None, refused=token_refused, timer=threading.Timer):
    """Run the queue until the idle window or the lifetime ends, then give
    the runtime back. Returns why it ended."""
    folder = Path(folder)
    info = launcher.read_json(folder / "session.json")
    for name in ("queue", "done"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    started = clock()
    # Whichever comes first: the time modelpnt recorded, or the lifetime
    # counted on this machine's clock, so a wrong clock cannot extend it.
    life_end = min(info["stop_at_unix"], started + info["max_life_s"])
    # Work stops this long before the end, so the last upload fits.
    work_end = life_end - min(300, max(30, info["max_life_s"] // 20))
    idle_s, poll_s = info["idle_s"], info.get("poll_s", POLL_S)
    tokens = tokens or Tokens(token, folder, clock)
    status = {"state": "idle", "pid": os.getpid(), "started_unix": started, "life_end_unix": life_end,
              "idle_since_unix": started, "current": "", "done": [], "taken": 0}

    def save(**changes):
        tokens.drain()
        status.update(changes, updated_unix=clock(), token_unix=tokens.arrived or None)
        launcher.write_json(folder / "status.json", status)

    def release(reason):
        for entry in waiting(folder):
            item = launcher.read_json(entry, {}) or {}
            fail(item.get("run", folder / "lost"), f"the session ended ({reason}) before this run started", clock)
            entry.unlink(missing_ok=True)
        save(state="released", reason=reason, current="", ended_unix=clock())
        save(release=ask())
        return reason

    def past_life():
        # A last upload that will not end does not hold the runtime: at the
        # lifetime it goes, whatever this process is in the middle of.
        release("lifetime")
        os._exit(0)

    guard = timer(max(0, life_end - clock()), past_life)
    guard.daemon = True
    guard.start()
    save()
    token_dead = False
    try:
        while True:
            now = clock()
            if now >= life_end:
                return release("lifetime")
            queue = waiting(folder)
            if not queue:
                if now - status["idle_since_unix"] >= idle_s:
                    return release("idle")
                save(state="idle", current="")
                sleep(poll_s)
                continue
            entry = queue[0]
            item = launcher.read_json(entry, {}) or {}
            run = Path(item.get("run", ""))
            job = launcher.read_json(run / "job.json")
            # The entry's number is taken for good, done or not.
            taken = int(entry.stem)
            if not isinstance(job, dict):
                entry.unlink(missing_ok=True)
                save(taken=taken)
                continue
            save(state="busy", current=run.name, taken=taken)
            if now >= work_end:
                fail(run, "the session's lifetime ended before this run started", clock)
            elif refused(job, tokens) and not wait_for_token(job, tokens, idle_s, token_dead, save, refused, clock, sleep,
                                                           poll_s, life_end):
                token_dead = True
                fail(run, "the bucket refused the storage token and no fresh one arrived in the idle window", clock)
            else:
                token_dead = False
                watch(run, tokens, tick=tokens.drain, limit=work_end)
            entry.replace(folder / "done" / entry.name)
            save(state="idle", current="", done=status["done"] + [run.name], idle_since_unix=clock())
    finally:
        guard.cancel()


def wait_for_token(job, tokens, idle_s, token_dead, save, refused, clock, sleep, poll_s, life_end):
    """Wait for a token the bucket accepts, at most the idle window and
    never past the lifetime. Once one wait has run out, later runs do not
    wait again until a fresh token has arrived."""
    seen = tokens.arrived
    if token_dead:
        return False
    until = min(clock() + idle_s, life_end)
    while clock() < until:
        save(state="needs_token")
        if tokens.arrived != seen:
            if not refused(job, tokens):
                return True
            seen = tokens.arrived
        sleep(poll_s)
    return False


def main(argv):
    folder = Path(argv[1])
    mode = argv[2] if len(argv) > 2 else ""
    if mode == "--status":
        print(json.dumps(report(folder)))
        return 0
    token = sys.stdin.readline().strip()
    if mode == "--enqueue":
        print(json.dumps(enqueue(folder, argv[3], token)))
        return 0
    if mode == "--token":
        print(json.dumps({"delivered": deliver(folder, token)}))
        return 0
    supervise(folder, token)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

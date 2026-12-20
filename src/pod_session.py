"""A RunPod session: one Pod that prepares one recipe once (its weights
fetched, its environment installed, its model loaded where the recipe can
keep it) and then runs the jobs queued on it, each with that preparation,
until nothing has been queued for its idle window or its lifetime is up.

    pod_session.py DIR                 prepare, then run the queue (detached)
    pod_session.py DIR --job RUN_DIR   put a laid-out job on the queue
    pod_session.py DIR --token         hand over a fresh storage token
    pod_session.py DIR --status        print one JSON line

The storage token arrives on standard input, as for every run, and is kept
in memory: never in a file, a log, the Pod's environment or its command.

The session folder holds session.json (what to prepare, for whom, until
when; no secrets), scripts/ (the recipe's entry and support files),
weights/ (the recipe's staged files, fetched once), work/ (where the
recipe installs, shared by every job), prepare/ (the preparation's own
output folder, with prepared.json) and jobs/, one folder per job laid out
as any run's. The queue itself is modelpnt_session.py's, the one a Colab
session uses: this file adds the preparation before it and the Pod's own
way of ending after it.

How the Pod ends: its command (PID 1) waits for `release` in this folder
or its delete-by time, and exits; RunPod terminates a Pod whose command
exited. So when the queue's idle window or the lifetime ends, or the
preparation fails, this writes `release` and the Pod is gone, with no call
from outside. The session's status.json and its log are put in the bucket
under the session's own prefix first, in `out/`, so a later reader knows
how it ended after the Pod is gone.

Standard library only. modelpnt copies this file beside launcher.py and
modelpnt_session.py.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import launcher
import modelpnt_session as queue

PREPARED = "prepared.json"
# How much of the end of the preparation's log a status read carries.
LOG_TAIL = 3000


def read(folder):
    return launcher.read_json(Path(folder) / "session.json", {}) or {}


def note(folder, **facts):
    """What the preparation has done so far, beside the queue's status."""
    path = Path(folder) / "prepare.json"
    found = launcher.read_json(path, {}) or {}
    found.update(facts, updated_unix=time.time())
    launcher.write_json(path, found)
    return found


def weights_wanted(folder, info, store):
    """The recipe's staged files, as (object, path, size), from one
    listing of the weights prefix. One that is not there fails the
    preparation by name, before anything is fetched."""
    sizes = dict(store.names("inputs"))
    missing = [name for name in info["weights"] if name not in sizes]
    if missing:
        raise ValueError(f"not staged under the weights prefix: {', '.join(missing)}")
    for name in info["weights"]:
        if not launcher.inside(name):
            raise ValueError("unexpected input name")
    return [(f"inputs/{name}", Path(folder) / "weights" / name, sizes[name]) for name in info["weights"]]


def prepare_job(folder, info):
    """job.json for the preparation: the recipe, with its staged files as
    its inputs, and nothing to upload. No secret."""
    return {
        "run_id": info["session_id"], "colab_id": info["session_id"], "entry": info["entry"],
        "out_name": "out", "inputs": info["weights"], "output_use": info["recipe"]["output_use"],
        "recipe": info["recipe"], "session_dir": str(folder), "session_id": info["session_id"],
        "work_dir": info.get("work_dir") or str(Path(folder) / "work"),
        "prebuilt_image": info.get("prebuilt_image"),
        "resident": bool(info.get("resident") and info.get("ssh_files") and not info.get("bucket")),
        "stop_at_unix": info.get("stop_at_unix"),
    }


def run_prepare(folder, info, deadline, popen=subprocess.Popen, clock=time.time, sleep=time.sleep):
    """The recipe's own preparation, `ENTRY --prepare`, in the work folder
    every job shares: its card, its install and its weights stages, and
    whatever it keeps loaded for the jobs. Returns prepared.json."""
    folder = Path(folder)
    out = folder / "prepare" / "out"
    out.mkdir(parents=True, exist_ok=True)
    work = Path(info.get("work_dir") or folder / "work")
    work.mkdir(parents=True, exist_ok=True)
    launcher.write_json(folder / "prepare" / "job.json", prepare_job(folder, info))
    environment = dict(
        os.environ, PYTHONUNBUFFERED="1", MODELPNT_JOB=str(folder / "prepare" / "job.json"),
        MODELPNT_RUN_DIR=str(folder / "prepare"), MODELPNT_OUT_DIR=str(out),
        MODELPNT_INPUT_DIR=str(folder / "weights"), MODELPNT_OUTPUT_USE=info["recipe"]["output_use"],
    )
    with (folder / "prepare.log").open("ab") as log:
        child = popen([sys.executable, "-u", str(folder / "scripts" / info["entry"]), "--prepare"],
                      cwd=str(work), env=environment, stdin=subprocess.DEVNULL, stdout=log,
                      stderr=subprocess.STDOUT, start_new_session=True)
        while child.poll() is None:
            if clock() >= deadline:
                launcher.stop(child)
                raise TimeoutError("the preparation did not finish before the session's work had to stop")
            sleep(2)
    if child.returncode:
        stage = launcher.current_stage(out)
        note(folder, exit_code=child.returncode, failed_stage=stage)
        raise RuntimeError(f"the recipe's preparation ended with exit code {child.returncode}: see prepare.log")
    prepared = launcher.read_json(out / PREPARED)
    if not isinstance(prepared, dict):
        raise RuntimeError(f"the recipe's preparation wrote no {PREPARED}")
    return prepared


def upload_record(folder, info, tokens, store=launcher.Store):
    """Put the session's status and logs in the bucket, under its own
    prefix's out/, where a reader finds how it ended once the Pod is gone.
    A refused token loses only the record, never the outcome."""
    if info.get("ssh_files"):
        return "local"
    folder = Path(folder)
    out = folder / "record"
    out.mkdir(exist_ok=True)
    status = launcher.read_json(folder / "status.json", {}) or {}
    status = dict(status, run_id=info["session_id"], prepare=launcher.read_json(folder / "prepare.json", {}))
    launcher.write_json(out / "status.json", status)
    for name in ("prepare.log", "supervisor.log"):
        if (folder / name).is_file():
            data = (folder / name).read_bytes()[-(1 << 20):]
            (out / name).write_bytes(data)
    try:
        bucket = store(info["bucket"], info["prefix"], tokens)
        for path in sorted(out.iterdir()):
            bucket.send(path, f"out/{path.name}")
        return "ok"
    except launcher.StoreError as error:
        return f"failed ({error.code})"


def release_file(folder):
    return Path(folder) / "release"


def supervise(folder, token="", clock=time.time, sleep=time.sleep, fetch=launcher.fetch_all,
              prepare=run_prepare, run_queue=queue.supervise, store=launcher.Store, record=upload_record):
    """Prepare, run the queue, and end the Pod. Returns why it ended."""
    folder = Path(folder)
    info = read(folder)
    tokens = queue.Tokens(token, folder, clock)
    started = clock()
    life_end = min(info["stop_at_unix"], started + info["max_life_s"])
    work_end = life_end - min(300, max(30, info["max_life_s"] // 20))
    for name in ("queue", "running", "done", "jobs", "weights"):
        (folder / name).mkdir(parents=True, exist_ok=True)

    def status(**changes):
        """The queue owns status.json once it runs; until then this does,
        in the same shape, so a job can be queued while it prepares."""
        current = launcher.read_json(folder / "status.json", {}) or {}
        current.update(changes, pid=os.getpid(), life_end_unix=life_end, updated_unix=clock())
        launcher.write_json(folder / "status.json", current)

    def end(state, reason):
        status(state="released", reason=reason, ended_unix=clock())
        for entry in queue.waiting(folder):
            item = launcher.read_json(entry, {}) or {}
            queue.fail(item.get("run", folder / "lost"), f"the session ended ({reason}) before this run started",
                       clock)
            entry.unlink(missing_ok=True)
        status(record=record(folder, info, tokens))
        release_file(folder).write_text(state, encoding="utf-8")
        return reason

    status(state="preparing", started_unix=started, done=[], running=[], current="", taken=0)
    try:
        tokens.drain()
        note(folder, step="weights")
        if info.get("ssh_files"):
            if token or info.get("bucket"):
                raise ValueError("SSH file sessions require an isolated launcher")
            sizes = [(folder / "weights" / name).stat().st_size for name in info["weights"]]
            facts = {"files": len(sizes), "bytes": sum(sizes), "transfer": "ssh"}
        else:
            bucket = store(info["bucket"], info["weights_prefix"], tokens)
            wanted = weights_wanted(folder, info, bucket)
            facts = fetch(bucket, wanted, lambda progress: note(folder, restore=progress))
        note(folder, restore=facts, restore_done_unix=clock())
        note(folder, step="prepare")
        prepared = prepare(folder, info, work_end)
        note(folder, step="ready", ready_unix=clock(), ready_after_s=round(clock() - started, 1),
             prepared={key: prepared.get(key) for key in ("gpu", "stages", "serving")})
    except launcher.StoreError as error:
        note(folder, step="failed", reason=f"weights restore failed ({error.code})")
        return end("failed", f"weights restore failed ({error.code})")
    except (ValueError, RuntimeError, TimeoutError, OSError) as error:
        note(folder, step="failed", reason=str(error)[:300])
        return end("failed", str(error)[:300])

    def given_back():
        # Called by the queue when its idle window or the lifetime ends.
        state = launcher.read_json(folder / "status.json", {}) or {}
        record_state = record(folder, info, tokens)
        release_file(folder).write_text(state.get("reason") or "ended", encoding="utf-8")
        return f"released by the Pod's own command; record {record_state}"

    # The queue's idle window starts when it does, not when the Pod was
    # asked for: a session that took twenty minutes to prepare still waits
    # its whole window for a job.
    return run_queue(folder, clock=clock, sleep=sleep, ask=given_back, tokens=tokens)


def link_job(folder, run):
    """A job's folder, as modelpnt laid it out (job.json), given what the
    session prepared: the recipe's scripts and its weights, by link, so
    nothing large is copied and every job reads the same verified files."""
    folder, run = Path(folder), Path(run)
    if run.parent != folder / "jobs" or not launcher.inside(run.name):
        raise ValueError("a job's folder is one of this session's jobs/")
    for script in (folder / "scripts").iterdir():
        target = run / script.name
        if not target.exists():
            target.symlink_to(script)
    info = read(folder)
    for name in info.get("weights", []):
        target = run / "inputs" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.symlink_to(folder / "weights" / name)


def report(folder, clock=time.time):
    """What show_podsession reads: the queue's status, and how far the
    preparation has come. Reading changes nothing."""
    folder = Path(folder)
    status = launcher.read_json(folder / "status.json", {}) or {}
    if status.get("state") == "preparing":
        alive = launcher.alive(status.get("pid"))
        result = {"state": "preparing" if alive else "interrupted", "queued": [p.name for p in queue.waiting(folder)],
                  "life_remaining_s": max(0, int(status.get("life_end_unix", clock()) - clock())),
                  "gpu": launcher.gpu()}
    else:
        result = queue.report(folder, clock)
    result["prepare"] = launcher.read_json(folder / "prepare.json", {}) or {}
    result["released"] = release_file(folder).exists()
    progress = result["prepare"]
    if progress.get("step") == "prepare":
        phase = launcher.read_json(folder / "prepare" / "out" / "native-phase.json", {})
        if isinstance(phase, dict) and phase.get("phase") in ("torch", "packages", "flash", "native", "verify"):
            progress["phase"] = phase["phase"]
        resident = launcher.read_json(folder / "resident.json", {})
        if isinstance(resident, dict) and resident.get("state") == "loading":
            progress["phase"] = "load"
    if progress.get("step") == "ready" and not result["released"] and read(folder).get("resident"):
        expected = progress.get("prepared", {}).get("serving")
        current = launcher.read_json(folder / "resident.json", {}) or {}
        if (not expected or current != expected or current.get("state") != "ready"
                or not current.get("pid") or not launcher.alive(current["pid"])):
            progress.update(step="failed", reason="resident pipeline unavailable")
    if result["prepare"].get("step") != "ready":
        # How the preparation is going, or why it failed, in its own words.
        result["prepare_log"] = log_tail(folder / "prepare.log")
    return result


def log_tail(path, limit=LOG_TAIL):
    try:
        with open(path, "rb") as log:
            log.seek(max(0, os.path.getsize(path) - limit))
            return log.read().decode("utf-8", "replace")
    except OSError:
        return ""


def main(argv):
    folder = Path(argv[1])
    mode = argv[2] if len(argv) > 2 else ""
    if mode == "--status":
        print(json.dumps(report(folder)))
        return 0
    token = sys.stdin.readline().strip()
    if mode == "--job":
        try:
            link_job(folder, argv[3])
        except (ValueError, OSError) as error:
            print(json.dumps({"queued": False, "reason": str(error)}))
            return 0
        print(json.dumps(queue.enqueue(folder, argv[3], token)))
        return 0
    if mode == "--token":
        print(json.dumps({"delivered": queue.deliver(folder, token)}))
        return 0
    supervise(folder, token)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main(sys.argv))

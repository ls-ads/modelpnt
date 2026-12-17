"""One authorized, self-contained Python worker per task. No listening service."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys
import tempfile
import threading

MAX_WORKER = 8 * 1024 * 1024
MAX_RESULT = 8 * 1024 * 1024
TIMEOUT = 240


def digest(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise ValueError("invalid SHA-256")
    return value.lower()


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate keys")
    return obj


def vector(value, size):
    return (isinstance(value, list) and len(value) == size
            and all(type(x) in (int, float) and math.isfinite(x) for x in value))


def validate(data, expected):
    if not data or len(data) > MAX_RESULT:
        raise ValueError("invalid output size")
    obj = json.loads(data.decode("utf-8"), object_pairs_hook=unique_object)
    if not isinstance(obj, dict) or set(obj) != {"payload", "device", "cases"}:
        raise ValueError("wrong report fields")
    payload = digest(obj["payload"])
    if expected is not None and payload != digest(expected):
        raise ValueError("wrong payload")
    if obj["device"] not in ("L4", "NVIDIA L4"):
        raise ValueError("wrong device")
    cases = obj["cases"]
    if not isinstance(cases, dict) or not cases:
        raise ValueError("missing cases")
    for name, rows in cases.items():
        if not re.fullmatch(r"[a-zA-Z0-9_]{1,128}", name) or not isinstance(rows, list) or not rows:
            raise ValueError("invalid case")
        for row in rows:
            if (not isinstance(row, list) or len(row) != 2
                    or not vector(row[0], 2) or not vector(row[1], 4)):
                raise ValueError("invalid candidate")


def execute(source):
    # Only the checked bytes go to the interpreter. Never reopen the mounted
    # path or add its directory to the module search path.
    with tempfile.TemporaryDirectory() as scratch, tempfile.TemporaryFile() as script:
        script.write(source)
        script.seek(0)
        with subprocess.Popen(
            [sys.executable, "-I", "-B", "-"], stdin=script,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            cwd=scratch, start_new_session=True,
        ) as child:
            def stop():
                if os.name == "posix":
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    child.kill()

            timer = threading.Timer(TIMEOUT, stop)
            timer.start()
            try:
                data = child.stdout.read(MAX_RESULT + 1)
                if len(data) > MAX_RESULT:
                    stop()
                    raise ValueError("oversized report")
                if child.wait() != 0:
                    raise ValueError("worker failed")
            finally:
                timer.cancel()
                timer.join()
    return data


def run(worker, result, authorized, expected=None):
    authorized = digest(authorized)
    if expected is not None:
        digest(expected)
    if os.path.lexists(result):
        raise FileExistsError("result already exists")
    if not stat.S_ISREG(worker.lstat().st_mode):
        raise ValueError("expected a regular worker file")
    with worker.open("rb") as file:
        source = file.read(MAX_WORKER + 1)
    if not source or len(source) > MAX_WORKER or hashlib.sha256(source).hexdigest() != authorized:
        raise ValueError("worker rejected")
    data = execute(source)
    validate(data, expected)
    # Publish only a complete, validated report. The caller assigns a fresh
    # output prefix per execution. A retry must never replace an earlier result.
    with result.open("xb") as file:
        file.write(data)


if __name__ == "__main__":
    if len(sys.argv) != 1:
        sys.exit("No arguments accepted")
    try:
        run(Path("/inputs/worker.py"), Path("/outputs/result.json"),
            os.environ.get("WORKER_SHA256"), os.environ.get("PAYLOAD_SHA256"))
    except (OSError, ValueError, OverflowError, RecursionError, subprocess.SubprocessError):
        # Worker output and tracebacks may contain embedded private inputs.
        sys.exit("Grip job failed. Check authorization, worker status and output format.")

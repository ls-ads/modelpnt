"""Offline TRELLIS admission pilot. One worker per private session directory.

The caller supplies the trusted, staged pod_session module and session metadata.
There is deliberately no remote start command or arbitrary command interface.
"""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import tempfile
import threading
import time

PROFILES = (("700", "512"), ("1350", "512"), ("6500", "1024"))
FIXED = {"background": "alpha-only", "stop_after": "none", "session_pipeline": "resident"}
OUTPUTS = ("candidate.glb", "validation.json", "preview-030.png", "preview-210.png", "result.json")
SHA = r"[0-9a-f]{64}"
JOB = r"pj-[0-9a-f]{12}"
MAX_FILE = 16 << 20
MAX_JOBS = 64


def response(code, **data):
    return code, {"Content-Type": "application/json"}, json.dumps(data).encode()


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("repeated key")
    return obj


def manifest(body, session, digest):
    if len(body) > 4096:
        raise ValueError()
    obj = json.loads(body.decode("utf-8"), object_pairs_hook=unique)
    if not isinstance(obj, dict) or set(obj) != {
        "version", "session_id", "recipe", "recipe_sha256", "inputs", "params", "max_run_s"
    }:
        raise ValueError()
    if (type(obj["version"]) is not int or obj["version"] != 1
            or obj["session_id"] != session or obj["recipe"] != "trellis2-512"
            or obj["recipe_sha256"] != digest or type(obj["max_run_s"]) is not int
            or not 60 <= obj["max_run_s"] <= 43200):
        raise ValueError()
    params = obj["params"]
    if (not isinstance(params, dict) or set(params) != set(FIXED) | {"seed", "decimation_target", "texture_size"}
            or any(params[k] != v for k, v in FIXED.items())
            or (params["decimation_target"], params["texture_size"]) not in PROFILES
            or not re.fullmatch(r"[0-9]{1,10}", params["seed"]) or int(params["seed"]) > 2147483647):
        raise ValueError()
    src = obj["inputs"]["source.png"]
    if (list(obj["inputs"]) != ["source.png"] or not isinstance(src, dict)
            or set(src) != {"sha256", "bytes"} or not re.fullmatch(SHA, src["sha256"])
            or type(src["bytes"]) is not int or not 0 < src["bytes"] <= MAX_FILE):
        raise ValueError()
    return obj


def cutout(data):
    # Pillow is already part of the TRELLIS recipe environment.
    from PIL import Image

    with Image.open(BytesIO(data), formats=["PNG"]) as im:
        if im.mode != "RGBA" or im.width * im.height > 4096**2 or im.is_animated:
            return False
        return im.getchannel("A").getextrema() == (0, 255)


class Worker:
    def __init__(self, folder, supervisor, recipe_digest, location, clock=time.time):
        self.root = Path(folder).resolve()
        self.pod = supervisor
        self.info = info = supervisor.read(self.root)
        if (info["recipe"]["name"] != "trellis2-512" or not info["resident"]
                or not info["ssh_files"] or info["slots"] != 1 or info["entry"] != "run.py"
                or info["recipe"]["output_folder"] != "out" or not re.fullmatch(SHA, recipe_digest)):
            raise ValueError("expected a private resident TRELLIS session")
        self.location = location
        self.digest = recipe_digest
        self.clock = clock
        self.lock = threading.Lock()
        self.blobs = self.root / "pilot-blobs"
        self.jobs = self.root / "jobs"
        for directory in (self.blobs, self.jobs):
            directory.mkdir(mode=0o700, exist_ok=True)
            if directory.is_symlink():
                raise ValueError("unsafe session folder")

    def handle(self, method, path, body):
        with self.lock:
            try:
                return self.dispatch(method, path, body)
            except OSError:
                return response(503, error="check job status before retrying")
            except (ValueError, KeyError, TypeError, RecursionError):
                return response(400, error="invalid request or session data")

    def dispatch(self, method, path, body):
        info = self.info
        if method == "GET" and path == "/v1/session":
            return response(200, version=1, session_id=info["session_id"], recipe="trellis2-512",
                            recipe_sha256=self.digest, profiles=PROFILES, fixed=FIXED,
                            stop_at_unix=info["stop_at_unix"], max_file=MAX_FILE, outputs=OUTPUTS)
        match = re.fullmatch(rf"/v1/blobs/({SHA})", path)
        if match and method == "PUT":
            return self.upload(match[1], body)
        match = re.fullmatch(rf"/v1/jobs/({JOB})(?:/artifacts/([a-z0-9.-]+))?", path)
        if not match:
            return response(404)
        run = self.jobs / match[1]
        if run.is_symlink():
            return response(409)
        if method == "PUT" and not match[2]:
            return self.admit(run, body)
        if method == "GET" and (run / "pilot.sha256").is_file():
            return self.status(run, match[2])
        return response(404)

    def closed(self):
        return (self.clock() + 60 >= self.info["stop_at_unix"]
                or self.pod.release_file(self.root).exists())

    def upload(self, digest, body):
        if self.closed():
            return response(410)
        if not 0 < len(body) <= MAX_FILE or sha256(body).hexdigest() != digest:
            return response(422)
        dest = self.blobs / digest
        if dest.exists():
            if dest.is_symlink() or dest.read_bytes() != body:
                return response(409)
            return response(200, sha256=digest)
        if len(list(self.blobs.iterdir())) >= MAX_JOBS:
            return response(429)
        try:
            valid = cutout(body)
        except (OSError, ValueError, SyntaxError):
            valid = False
        if not valid:
            return response(422)
        with tempfile.TemporaryDirectory(dir=self.blobs) as scratch:
            temp = Path(scratch) / "upload"
            temp.write_bytes(body)
            temp.replace(dest)
        return response(201, sha256=digest)

    def admit(self, run, body):
        info = self.info
        request = manifest(body, info["session_id"], self.digest)
        fingerprint = sha256(body).hexdigest()
        if run.exists():
            marker = run / "pilot.sha256"
            if not marker.is_file() or marker.read_text("ascii") != fingerprint:
                return response(409)
            return self.status(run, None)
        if self.closed():
            return response(410)
        source = request["inputs"]["source.png"]
        blob = self.blobs / source["sha256"]
        if blob.is_symlink() or not blob.is_file() or blob.stat().st_size != source["bytes"]:
            return response(422)
        data = blob.read_bytes()
        if sha256(data).hexdigest() != source["sha256"]:
            return response(422)
        if len(list(self.jobs.glob("pj-*/pilot.sha256"))) >= MAX_JOBS:
            return response(429)
        recipe = info["recipe"]
        job = dict(local_transfer=True, resident=True, poll_s=1, run_id=run.name, colab_id=run.name,
                   entry="run.py", stop_at_unix=info["stop_at_unix"], max_run_s=request["max_run_s"],
                   out_name="out", bucket="", prefix=f'{info["prefix"]}/jobs/{run.name}',
                   inputs=["source.png"], output_use=recipe["output_use"], exclusive=True,
                   recipe=dict(recipe, params={**recipe["params"], **request["params"]}),
                   session_id=info["session_id"], session_dir=str(self.root), work_dir=info["work_dir"],
                   runtime_location=self.location, prebuilt_image=info.get("prebuilt_image"))
        # Claim before the queue operation. An interrupted claim must be reconciled,
        # never replayed into a second inference by a reconnecting client.
        run.mkdir(mode=0o700)
        (run / "pilot.sha256").write_text(fingerprint, encoding="ascii")
        stage = run.with_name(run.name + ".inputs")
        stage.mkdir(mode=0o700)
        (stage / "source.png").write_bytes(data)
        self.pod.launcher.write_json(run / "job.json", job)
        self.pod.link_job(self.root, run)
        if self.closed():
            return response(410)
        answer = self.pod.queue.enqueue(self.root, run, clock=self.clock)
        if not answer["queued"]:
            return response(409, state="refused")
        return response(202, job_id=run.name, state="queued", position=answer["queue_position"])

    def status(self, run, role):
        status = self.pod.launcher.read_json(run / "status.json", {}) or {}
        state = status.get("state")
        if state not in ("queued", "starting", "running", "finished", "failed", "interrupted", "deadline"):
            return response(409, state="reconcile")
        if role is None:
            if state in ("starting", "running") and not self.pod.launcher.alive(status.get("pid")):
                state = "interrupted"
            fields = {key: status.get(key) for key in ("started_unix", "ended_unix", "exit_code")}
            if state == "finished":
                fields["outputs"] = [{"name": name} for name in OUTPUTS if (run / "out" / name).is_file()]
            return response(200, job_id=run.name, state=state, **fields)
        if state != "finished" or role not in OUTPUTS:
            return response(404)
        file = run / "out" / role
        if file.parent.is_symlink() or file.is_symlink() or not file.is_file():
            return response(404)
        if file.stat().st_size > MAX_FILE:
            return response(413)
        with file.open("rb") as stream:
            data = stream.read(MAX_FILE + 1)
        if len(data) > MAX_FILE:
            return response(413)
        return 200, {"Content-Type": "application/octet-stream", "X-Content-SHA256": sha256(data).hexdigest()}, data

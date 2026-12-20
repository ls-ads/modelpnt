"""Exercise local worker admission against the real session queue, without a GPU."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPConnection
from io import BytesIO
import json
from pathlib import Path
import secrets
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from colab_standin import launcher, load

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from trellis_pilot import stdio, transport, worker

pod = load("pilot_pod", "pod_session.py")
ID = "pj-123456789abc"
PATH = "/v1/jobs/" + ID
DIGEST = "a" * 64


class Admission(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.run = self.folder / "jobs" / ID
        (self.folder / "scripts").mkdir()
        (self.folder / "queue").mkdir()
        info = dict(session_id="ps-test", recipe=dict(name="trellis2-512", params={"keep": "yes"},
                    output_folder="out", output_use="evaluation"), resident=True, ssh_files=True,
                    slots=1, prefix="test", entry="run.py", stop_at_unix=1600, work_dir="work")
        launcher.write_json(self.folder / "session.json", info)
        launcher.write_json(self.folder / "status.json", {"state": "ready", "pid": 123})
        live = patch.object(launcher, "alive", return_value=True)
        live.start()
        self.addCleanup(live.stop)
        self.now = 1000
        self.worker = self.restart()
        self.data = b"cutout"
        self.digest = sha256(self.data).hexdigest()
        self.blob = "/v1/blobs/" + self.digest
        self.job = dict(version=1, session_id="ps-test", recipe="trellis2-512", recipe_sha256=DIGEST,
                        inputs={"source.png": {"bytes": len(self.data), "sha256": self.digest}},
                        max_run_s=120, params=dict(worker.FIXED, seed="42", decimation_target="6500",
                                                   texture_size="1024"))
        with patch.object(worker, "cutout", return_value=True):
            self.assertEqual(self.worker.handle("PUT", self.blob, self.data)[0], 201)

    def restart(self):
        return worker.Worker(self.folder, pod, DIGEST, {"provider": "runpod"}, clock=lambda: self.now)

    def request(self, **changes):
        return json.dumps(dict(self.job, **changes)).encode()

    def submit(self, **changes):
        return self.worker.handle("PUT", PATH, self.request(**changes))[0]

    def test_connection_loss_and_restart(self):
        secret = secrets.token_hex(32)
        server = transport.serve(self.worker, secret)
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        conn = HTTPConnection(*server.server_address, timeout=5)
        self.addCleanup(conn.close)
        headers = {"Authorization": "Bearer " + secret}
        conn.request("PUT", PATH, self.request(), headers)
        # Discard the response and retry on a different connection.
        conn.close()
        conn.request("PUT", PATH, self.request(), headers)
        reply = conn.getresponse()
        self.assertIn(reply.status, (200, 202))
        self.assertEqual(json.loads(reply.read())["state"], "queued")
        self.worker = self.restart()
        self.assertEqual(self.submit(), 200)
        self.assertEqual(self.submit(max_run_s=130), 409)
        self.assertEqual(len(list((self.folder / "queue").glob("*.json"))), 1)
        job = launcher.read_json(self.run / "job.json", {})
        self.assertEqual(job["recipe"]["params"]["keep"], "yes")
        self.assertTrue(job["exclusive"] and job["local_transfer"] and job["resident"])
        self.assertEqual(job["stop_at_unix"], 1600)
        self.assertEqual(job["runtime_location"], {"provider": "runpod"})
        self.assertEqual((self.run.with_suffix(".inputs") / "source.png").read_bytes(), self.data)

    def test_same_job_over_pipe_and_http_handler(self):
        requests, replies = BytesIO(), BytesIO()
        stdio.write_frame(requests, {"method": "GET", "path": "/v1/session"})
        stdio.write_frame(requests, {"method": "PUT", "path": PATH}, self.request())
        stdio.write_frame(requests, {"method": "GET", "path": PATH})
        requests.seek(0)
        self.assertTrue(stdio.serve(self.worker, requests, replies))
        replies.seek(0)
        self.assertEqual(json.loads(stdio.read_frame(replies)[1])["recipe_sha256"], DIGEST)
        self.assertEqual(stdio.read_frame(replies)[0]["status"], 202)
        self.assertEqual(json.loads(stdio.read_frame(replies)[1])["state"], "queued")
        self.assertIsNone(stdio.read_frame(replies))
        self.assertEqual(self.submit(), 200)

    def test_broken_pipe_frames_never_reach_queue(self):
        valid = BytesIO()
        stdio.write_frame(valid, {"method": "PUT", "path": PATH}, self.request())
        for raw in (b"x", b"xxxx", valid.getvalue()[:-1], valid.getvalue()[:9]):
            self.assertFalse(stdio.serve(self.worker, BytesIO(raw), BytesIO()))
        for raw in (b'{"bytes":1,"bytes":0}', b'{"bytes":16777217}', b'{"bytes":-1}'):
            wire = len(raw).to_bytes(4, "big") + raw
            self.assertFalse(stdio.serve(self.worker, BytesIO(wire), BytesIO()))
        self.assertFalse(self.run.exists())

    def test_concurrent_replay(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            replies = list(pool.map(lambda _: self.submit(), range(8)))
        self.assertEqual(sorted(replies), [200] * 7 + [202])

    def test_no_duplicate_after_ambiguous_failure(self):
        with patch.object(pod.queue, "enqueue", side_effect=OSError()):
            self.assertEqual(self.submit(), 503)
        self.assertEqual(self.submit(), 409)
        self.assertFalse(list((self.folder / "queue").iterdir()))

    def test_invalid_manifests(self):
        for fields in (dict(version=True), dict(recipe_sha256="b"*64), dict(session_id="ps-other"),
                       dict(max_run_s=59), dict(max_run_s=43201), dict(command="exec"), dict(inputs={}),
                       dict(inputs={"source.png": {"bytes": -1, "sha256": self.digest}})):
            self.assertEqual(self.submit(**fields), 400)
        for change in (dict(seed="2147483648"), dict(seed=[]), dict(texture_size="512"),
                       dict(background="other"), dict(extra="x")):
            self.assertEqual(self.submit(params=dict(self.job["params"], **change)), 400)
        for raw in (b'{"version":1,' + self.request()[1:], b"x"*4097, b"["*2000):
            self.assertEqual(self.worker.handle("PUT", PATH, raw)[0], 400)
        self.assertEqual(self.worker.handle("PUT", PATH + "/../job", self.request())[0], 404)
        self.assertFalse(self.run.exists())

    def test_upload_and_deadline(self):
        self.assertEqual(self.worker.handle("PUT", self.blob, self.data)[0], 200)
        self.assertEqual(self.worker.handle("PUT", self.blob, b"bad")[0], 422)
        (self.folder / "pilot-blobs" / self.digest).write_bytes(b"broken")
        self.assertEqual(self.submit(), 422)
        self.now = 1540
        self.assertEqual(self.submit(), 410)
        self.assertEqual(self.worker.handle("PUT", self.blob, self.data)[0], 410)

    def test_only_finished_declared_outputs(self):
        self.assertEqual(self.submit(), 202)
        out = self.run / "out"
        out.mkdir()
        (out / "candidate.glb").write_bytes(b"glTF")
        path = PATH + "/artifacts/"
        self.assertEqual(self.worker.handle("GET", path + "candidate.glb", b"")[0], 404)
        launcher.write_json(self.run / "status.json", {"state": "finished"})
        self.assertEqual(self.worker.handle("GET", path + "job.json", b"")[0], 404)
        status, headers, body = self.worker.handle("GET", path + "candidate.glb", b"")
        self.assertEqual((status, body), (200, b"glTF"))
        self.assertEqual(headers["X-Content-SHA256"], sha256(body).hexdigest())

    def test_status_for_private_series_is_scoped(self):
        self.assertEqual(self.submit(), 202)
        launcher.write_json(self.run / "status.json", {"state": "finished", "started_unix": 10,
                            "ended_unix": 12, "exit_code": 0, "stdout": "private"})
        out = self.run / "out"
        out.mkdir()
        for name in ("candidate.glb", "job.json"):
            (out / name).write_bytes(b"local")
        code, _, data = self.worker.handle("GET", PATH, b"")
        self.assertEqual(code, 200)
        facts = json.loads(data)
        self.assertEqual(facts["outputs"], [{"name": "candidate.glb"}])
        self.assertEqual(facts["ended_unix"] - facts["started_unix"], 2)
        self.assertNotIn("stdout", facts)

    def test_png(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("requires the recipe's Pillow installation")
        image = Image.new("RGBA", (2, 1))
        for alpha in (0, 128, 255):
            image.putpixel((0, 0), (0, 0, 0, alpha))
            data = BytesIO()
            image.save(data, format="PNG")
            self.assertEqual(worker.cutout(data.getvalue()), alpha == 255)
            if alpha == 255:
                raw = data.getvalue()
                self.assertEqual(self.worker.handle("PUT", "/v1/blobs/" + sha256(raw).hexdigest(), raw)[0], 201)

"""No network. Exercise the same receive code the session sends over stdin."""
import hashlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import json
import runpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "batches"))
import direct_weight


class Connection:
    def __init__(self, data, status=200):
        self.status = status
        self.body = io.BytesIO(data)
        self.calls = []

    def request(self, method, path, headers):
        self.calls.append((method, path, headers))

    def getresponse(self):
        return self

    def getheader(self, name, default):
        return default

    def read(self, n):
        return self.body.read(n)

    def close(self):
        pass


class Direct(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.target = Path(folder.name) / "weights" / "file"
        self.data = b"weight" * 200000
        self.sha = hashlib.sha256(self.data).hexdigest()
        self.req = dict(path=str(self.target), size=len(self.data), sha=self.sha,
                        grant=dict(url="https://cdn.hf.co/x?signature=fake"))

    def test_hf_signed_query_without_bearer(self):
        conn = Connection(self.data)
        self.assertEqual(direct_weight.fetch(self.req, lambda *a, **k: conn), self.sha)
        self.assertEqual(self.target.read_bytes(), self.data)
        self.assertEqual(conn.calls, [("GET", "/x?signature=fake", {"Accept-Encoding": "identity"})])

    def test_gcs_one_host(self):
        self.req["grant"] = dict(url="https://storage.googleapis.com/o/x?alt=media", bearer="fake")
        conn = Connection(self.data)
        self.assertEqual(direct_weight.fetch(self.req, lambda *a, **k: conn), self.sha)
        self.assertEqual(conn.calls[0][2]["Authorization"], "Bearer fake")
        self.req["grant"]["url"] = "https://cdn.hf.co/x"
        self.assertEqual(direct_weight.fetch(self.req, self.fail), "failed")

    def test_no_redirect_no_error_body_no_partial_publication(self):
        self.target.parent.mkdir()
        self.target.write_bytes(b"previous")
        for data, status in [(b"private", 403), (self.data, 302), (self.data[:-1], 200),
                             (self.data+b"x", 200), (b"x"*len(self.data), 200)]:
            conn = Connection(data, status)
            self.assertEqual(direct_weight.fetch(self.req, lambda *a, **k: conn), "failed")
            self.assertEqual(self.target.read_bytes(), b"previous")
            self.assertEqual(list(self.target.parent.iterdir()), [self.target])
            self.assertEqual(len(conn.calls), 1)

    def test_forbidden_origins(self):
        for url in ["http://cdn.hf.co", "https://cdn.hf.co.evil.test/", "https://a@cdn.hf.co/x",
                    "https://cdn.hf.co:443/x", "https://127.0.0.1/x"]:
            self.req["grant"]["url"] = url
            self.assertEqual(direct_weight.fetch(self.req, self.fail), "failed")

    def test_actual_ssh_entrypoint_never_prints_request_or_error(self):
        # On Windows, emulate the Pod's POSIX timer and HTTPS transport.
        request = json.dumps(dict(self.req, seconds=20))
        for broken in (False, True):
            conn = Connection(self.data)
            if broken:
                conn.getresponse = mock.Mock(side_effect=OSError("private details"))
            with mock.patch("http.client.HTTPSConnection", return_value=conn), \
                    mock.patch("signal.SIGALRM", 14, create=True), \
                    mock.patch("signal.signal"), mock.patch("signal.alarm", create=True), \
                    mock.patch("sys.stdout", new_callable=io.StringIO) as stdout:
                runpy.run_path(direct_weight.__file__, init_globals={"_mp_token": request}, run_name="__main__")
            self.assertEqual(stdout.getvalue().strip(), "failed" if broken else self.sha)

    def test_probe_returns_measurement_without_link(self):
        conn = Connection(self.data)
        self.req["probe"] = True
        # A tiny in-memory body may complete within a single clock tick.
        with mock.patch.object(direct_weight.time, "monotonic", side_effect=[10, 11, 13]):
            result = direct_weight.fetch(self.req, lambda *a, **k: conn)
        self.assertNotIn("signature", result)
        report = json.loads(result)
        self.assertEqual(report["sha256"], self.sha)
        self.assertEqual(report["bytes"], len(self.data))
        self.assertGreaterEqual(report["elapsed_s"], report["body_s"])
        self.assertGreater(report["body_s"], 0)

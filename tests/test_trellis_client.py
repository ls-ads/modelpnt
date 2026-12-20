"""Controller HTTPS tests with a disposable certificate and loopback only."""

import base64
import hashlib
import io
import json
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.trellis_pilot import client, transport


class ClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.secret = secrets.token_hex(32)
        cls.worker = mock.Mock()
        server, cls.pin = transport.serve_tls(cls.worker, cls.secret)
        cls.port = server.server_port
        thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        cls.addClassCleanup(server.server_close)
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(server.shutdown)

    def setUp(self):
        self.worker.reset_mock(side_effect=True)
        self.data = b"response\x00\x80"
        self.digest = hashlib.sha256(self.data).hexdigest()
        self.worker.handle.return_value = 200, {"X-Content-SHA256": self.digest}, self.data
        self.params = dict(local_port=self.port, remote_port=self.port,
                           fingerprint=self.pin, secret=self.secret)

    def connect(self, **fields):
        c = client.Client(**{**self.params, **fields})
        self.addCleanup(c.close)
        return c

    def call(self, **fields):
        params = dict(self.params, method="GET", path="/v1/session", body_base64="")
        params.update(fields)
        p = subprocess.run([sys.executable, "-B", "-I", "-c", Path(client.__file__).read_text()],
                           input=json.dumps(params).encode(), capture_output=True, timeout=15)
        self.assertEqual(p.stderr, b"")
        self.assertNotIn(self.secret.encode(), p.stdout)
        return p.returncode, json.loads(p.stdout)

    def test_upload_and_reuse(self):
        c = self.connect()
        status, headers, data = c.request("PUT", "/v1/blobs/abc", b"x")
        self.assertEqual((status, headers["x-content-sha256"], data), (200, self.digest, self.data))
        self.worker.handle.assert_called_once_with("PUT", "/v1/blobs/abc", b"x")
        first = c._conn.sock
        c.request("GET", "/v1/session")
        self.assertIs(c._conn.sock, first)
        c.close()
        with self.assertRaises(RuntimeError):
            c.request("GET", "/v1/session")
        self.assertEqual(self.worker.handle.call_count, 2)

    def test_pin_checked_before_sending_http(self):
        c = self.connect(fingerprint="0" * 64)
        with mock.patch.object(c._conn, "request") as send:
            with self.assertRaises(RuntimeError):
                c.request("GET", "/v1/session")
            send.assert_not_called()
        self.worker.handle.assert_not_called()

    def test_remote_host_and_authentication(self):
        for fields, expected in [({"remote_port": self.port % 65535 + 1}, 400),
                                 ({"secret": "1" * 64}, 401)]:
            c = self.connect(**fields)
            self.assertEqual(c.request("GET", "/v1/session")[0], expected)
            with self.assertRaises(RuntimeError):
                c.request("GET", "/v1/session")
        self.worker.handle.assert_not_called()

    def test_repeat_cli(self):
        code, result = self.call(repeat=3)
        self.assertEqual(code, 0)
        self.assertEqual(len(result["total_ms"]), 3)
        self.assertTrue(all(type(t) is int and t >= 0 for t in result["total_ms"]))
        self.assertEqual(result["status"], 200)
        self.assertEqual(result["sha256"], self.digest)
        self.assertEqual(base64.b64decode(result["body_base64"]), self.data)
        self.assertEqual(self.worker.handle.call_count, 3)

    def test_cli_refuses_bad_digest_and_different_results(self):
        self.worker.handle.return_value = 200, {"X-Content-SHA256": self.digest}, b"wrong"
        self.assertEqual(self.call()[0], 1)
        self.worker.handle.side_effect = [(200, {}, b"a"), (200, {}, b"b")]
        self.assertEqual(self.call(repeat=2)[0], 1)

    def test_batch_stops_on_first_failure(self):
        item = dict(method="GET", path="/v1/session", body_base64="")
        self.worker.handle.side_effect = [(200, {}, b"a"), (403, {}, b"")]
        code, replies = self.call(requests=[item] * 3)
        self.assertEqual(code, 0)
        self.assertEqual([r["status"] for r in replies], [200, 403])
        self.assertEqual(self.worker.handle.call_count, 2)
        for count in (0, 7):
            with self.assertRaises(ValueError):
                client.run(dict(self.params, requests=[item] * count))

    def stream_cli(self, batches, disconnect=False):
        sockets = []
        reply = transport._Handler._reply

        def record(handler, *args, **kwargs):
            sockets.append(handler.connection)
            reply(handler, *args, **kwargs)
            if disconnect:
                handler.close_connection = True

        lines = [self.params] + [{"requests": items} for items in batches]
        body = b"".join(json.dumps(line).encode() + b"\n" for line in lines)
        cmd = [sys.executable, "-B", "-I", "-c", Path(client.__file__).read_text(), "--stream"]
        with mock.patch.object(transport._Handler, "_reply", record):
            p = subprocess.run(cmd, input=body, capture_output=True, timeout=15)
        self.assertEqual(p.stderr, b"")
        self.assertNotIn(self.secret.encode(), p.stdout)
        return p.returncode, [json.loads(line) for line in p.stdout.splitlines()], sockets

    def test_stream_shares_one_socket_across_batches(self):
        item = dict(method="GET", path="/v1/session", body_base64="")
        code, replies, sockets = self.stream_cli([[item, item], [item], [dict(item, repeat=2)]])
        self.assertEqual(code, 0)
        self.assertEqual([[r["connection_seq"] for r in row] for row in replies], [[1, 2], [3], [5]])
        self.assertEqual(len(sockets), 5)
        self.assertTrue(all(sock is sockets[0] for sock in sockets))

    def test_stream_lost_socket_is_terminal(self):
        item = dict(method="GET", path="/v1/session", body_base64="")
        code, replies, sockets = self.stream_cli([[item], [item]], disconnect=True)
        self.assertEqual(code, 1)
        self.assertEqual(replies[0][0]["connection_seq"], 1)
        self.assertEqual(replies[1], {"error": "private HTTPS request failed"})
        self.assertEqual(len(sockets), 1)
        self.worker.handle.assert_called_once()

    def test_stream_header_only_and_invalid_frames(self):
        self.assertEqual(self.stream_cli([]), (0, [], []))
        with mock.patch.object(client, "MAX_INPUT", 8):
            for frame in (b"12345678\n", b"{}"):
                with self.assertRaises(ValueError):
                    client.read_line(io.BytesIO(frame))

    def test_failures_are_sanitized(self):
        self.worker.handle.return_value = 200, {}, self.secret.encode()
        for args in [{}, {"repeat": 0}, {"repeat": 11}, {"repeat": True},
                     {"local_port": -1}, {"path": "/v1/../secret"}, {"fingerprint": self.secret}]:
            self.assertEqual(self.call(**args), (1, {"error": "private HTTPS request failed"}))
        self.worker.handle.assert_called_once()

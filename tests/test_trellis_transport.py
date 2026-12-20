"""Loopback-only checks for the TRELLIS pilot transport."""

from contextlib import redirect_stderr
from http.client import HTTPConnection
import io
from pathlib import Path
import socket
import sys
import threading
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from trellis_pilot import transport

SECRET = "ab" * 32
AUTH = "Bearer " + SECRET


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.worker = Mock()
        self.worker.handle.return_value = 200, {"Content-Type": "text/plain"}, b"OK"
        self.server = transport.serve(self.worker, SECRET)
        self.addCleanup(self.server.server_close)
        thread = threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(self.server.shutdown)
        self.host = "127.0.0.1:%d" % self.server.server_port

    def raw(self, headers="", line="GET /v1/session HTTP/1.1", body=b"", host=None, auth=AUTH):
        start = f"{line}\r\nHost: {host or self.host}\r\n"
        if auth:
            start += f"Authorization: {auth}\r\n"
        with socket.create_connection(self.server.server_address, timeout=3) as conn:
            conn.sendall((start + headers + "\r\n").encode("ascii") + body)
            conn.shutdown(socket.SHUT_WR)
            return conn.recv(4096)

    def test_local_only_and_persistent(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")
        conn = HTTPConnection(self.host, timeout=3)
        self.addCleanup(conn.close)
        conn.connect()
        first = conn.sock
        for method, path, data in [("GET", "/v1/session", None),
                                   ("PUT", "/v1/blobs/abcd", b"\0\xff\r\n"),
                                   ("POST", "/v1/jobs/a/receipt", b"{}")]:
            conn.request(method, path, data, {"Authorization": AUTH})
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(response.getheader("Content-Type"), "text/plain")
            self.assertEqual(response.read(), b"OK")
            self.assertIs(first, conn.sock)
            self.worker.handle.assert_called_with(method, path, data or b"")

    def test_identity(self):
        for value in ["", "a" * 63, "z" * 64, SECRET + "\n"]:
            with self.assertRaises(ValueError):
                transport.serve(self.worker, value)
        for invalid in ["", SECRET, "Bearer " + "B" * 64]:
            self.assertIn(b"401", self.raw(auth=invalid))
        for host in ["localhost", "127.0.0.1", "other.invalid:80"]:
            self.assertIn(b"400", self.raw(host=host))
        self.worker.handle.assert_not_called()

    def test_framing(self):
        for headers in [
            "Host: second\r\n", "Authorization: second\r\n", "Transfer-Encoding: chunked\r\n",
            "Content-Length: 0\r\ncontent-length: 0\r\n", "Content-Length: +1\r\n",
            "Content-Length : 0\r\n", "Content-Length: 01\r\n", "Content-Length: 1\r\n",
            "X: a\r\n continued\r\n", "Expect: 100-continue\r\n", "Connection: upgrade\r\n",
        ]:
            with self.subTest(headers=headers):
                self.assertIn(b"400", self.raw(headers))
        put = "PUT /v1/blobs/foo HTTP/1.1"
        self.assertIn(b"400", self.raw(line=put))
        self.assertIn(b"400", self.raw("Content-Length: 3\r\n", put, b"x"))
        self.assertIn(b"413", self.raw("Content-Length: 16777217\r\n", put))
        self.assertIn(b"431", self.raw("X: " + "a" * 8096 + "\r\n"))
        for path in ["//bad", "/../secret", "/v1/%20", "https://example.invalid"]:
            self.assertIn(b"400", self.raw(line=f"GET {path} HTTP/1.1"))
        self.worker.handle.assert_not_called()

    def test_errors_are_private(self):
        with redirect_stderr(io.StringIO()) as log:
            self.worker.handle.side_effect = RuntimeError(SECRET)
            reply = self.raw()
            self.assertIn(b"500", reply)
            self.assertNotIn(SECRET.encode(), reply)
            self.worker.handle.side_effect = None
            for headers in [{"X": "a\r\nX: y"}, {"Content-Length": "3"}]:
                self.worker.handle.return_value = 200, headers, b"x"
                self.assertIn(b"500", self.raw())
            self.assertEqual(log.getvalue(), "")

    def test_stalled_body_expires(self):
        with patch.object(transport, "REQUEST_SECONDS", 0.2):
            with socket.create_connection(self.server.server_address, timeout=3) as conn:
                conn.sendall((f"PUT /v1/blobs/b HTTP/1.1\r\nHost: {self.host}\r\n"
                              f"Authorization: {AUTH}\r\nContent-Length: 3\r\n\r\nx").encode())
                try:
                    self.assertEqual(conn.recv(1), b"")
                except ConnectionResetError:
                    pass
        self.worker.handle.assert_not_called()

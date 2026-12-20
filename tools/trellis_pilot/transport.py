"""Local TRELLIS transport trial. Only loopback HTTP/1.1 with a session secret."""

import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import re
import socket
import threading

MAX_BODY = 16 * 1024 * 1024
MAX_HEADER = 8192
MAX_CONNECTIONS = 4
REQUEST_SECONDS = 30
_FIELD = re.compile(rb"([A-Za-z0-9-]+): *([ -~]*)\r\n")
_REQUEST = re.compile(rb"(GET|PUT|POST) (/[A-Za-z0-9._/?=&-]{1,1024}) HTTP/1\.1\r\n")


class _Server(ThreadingHTTPServer):
    allow_reuse_address = False
    allow_reuse_port = False

    def __init__(self, worker, secret):
        self.worker = worker
        self.expected = b"Bearer " + secret.encode("ascii")
        self.slots = threading.BoundedSemaphore(MAX_CONNECTIONS)
        super().__init__(("127.0.0.1", 0), _Handler)

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()

    def handle_error(self, request, client_address):
        # Never send request data, exceptions or tracebacks to stderr.
        pass


class _Handler(BaseHTTPRequestHandler):
    # Handle a small strict HTTP subset. Do not use BaseHTTPRequestHandler's
    # default parser, 100-continue response or error logging.
    protocol_version = "HTTP/1.1"

    def _expire(self):
        try:
            self.connection.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def handle_one_request(self):
        # Bound network I/O even when bytes arrive slowly. The worker enforces
        # job deadlines separately. Dropping a reply cannot cancel admission.
        self.connection.settimeout(REQUEST_SECONDS)
        timer = threading.Timer(REQUEST_SECONDS, self._expire)
        timer.daemon = True
        timer.start()
        self.close_connection = True
        try:
            self._exchange()
        except OSError:
            self.close_connection = True
        finally:
            timer.cancel()

    def _exchange(self):
        line = self.rfile.readline(1100)
        if not line:
            return
        request = _REQUEST.fullmatch(line)
        if not request:
            return self._reply(400)
        method, path = (part.decode("ascii") for part in request.groups())
        if "//" in path or any(part in (".", "..") for part in path.split("?", 1)[0].split("/")):
            return self._reply(400)

        # One strict parser, no continuation lines, duplicate fields or chunked bodies.
        remaining = MAX_HEADER
        fields = {}
        while True:
            line = self.rfile.readline(remaining + 1)
            remaining -= len(line)
            if remaining < 0:
                return self._reply(431)
            if line == b"\r\n":
                break
            field = _FIELD.fullmatch(line)
            if not field:
                return self._reply(400)
            key = field[1].lower()
            if key in fields or key in (b"transfer-encoding", b"expect", b"upgrade", b"trailer"):
                return self._reply(400)
            fields[key] = field[2]

        if fields.get(b"host") != f"127.0.0.1:{self.server.server_port}".encode("ascii"):
            return self._reply(400)
        if not hmac.compare_digest(fields.get(b"authorization", b""), self.server.expected):
            return self._reply(401)
        mode = fields.get(b"connection", b"keep-alive").lower()
        if mode not in (b"close", b"keep-alive"):
            return self._reply(400)
        size = fields.get(b"content-length", b"0" if method == "GET" else b"")
        if not re.fullmatch(rb"0|[1-9][0-9]{0,8}", size):
            return self._reply(400)
        if int(size) > MAX_BODY:
            return self._reply(413)
        if method == "GET" and int(size):
            return self._reply(400)
        data = self.rfile.read(int(size))
        if len(data) != int(size):
            return self._reply(400)
        try:
            status, headers, payload = self.server.worker.handle(method, path, data)
            headers = dict(headers)
            if not isinstance(payload, bytes) or type(status) is not int or not 200 <= status <= 599:
                raise ValueError()
            if len(headers) > 32:
                raise ValueError()
            for name, value in headers.items():
                if (not re.fullmatch(r"[A-Za-z0-9-]{1,64}", name)
                        or not re.fullmatch(r"[ -~]{0,1024}", value)
                        or name.lower() in ("content-length", "transfer-encoding", "connection", "upgrade")):
                    raise ValueError()
        except Exception:
            return self._reply(500)
        self.close_connection = mode == b"close"
        self._reply(status, headers, payload)

    def _reply(self, status, headers=None, payload=b""):
        self.request_version = "HTTP/1.1"
        self.send_response_only(status)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        if self.close_connection:
            self.send_header("Connection", "close")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(payload)


def serve(worker, secret: str) -> ThreadingHTTPServer:
    """Bind an ephemeral loopback port. The caller manages serve_forever and shutdown."""
    if not isinstance(secret, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", secret):
        raise ValueError("expected a 64-digit hex session secret")
    return _Server(worker, secret)

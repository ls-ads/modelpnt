"""Local HTTPS through a verified SSH forward. The controller supplies the
session's exact certificate fingerprint and bearer secret on stdin only.
"""

import base64
import hashlib
import hmac
import http.client
import json
import re
import ssl
import sys
import time

MAX_FILE = 16 << 20
HEX = re.compile(r"[a-fA-F0-9]{64}")


class Client:
    def __init__(self, local_port, remote_port, fingerprint, secret, timeout=30):
        if not all(type(p) is int and 1 <= p <= 65535 for p in (local_port, remote_port)):
            raise ValueError("invalid tunnel port")
        if not all(isinstance(v, str) and HEX.fullmatch(v) for v in (fingerprint, secret)):
            raise ValueError("invalid session parameters")
        # The ephemeral self-signed certificate is authenticated by its entire
        # DER pin from SSH, independent of host CA stores or DNS names.
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        self._conn = http.client.HTTPSConnection("127.0.0.1", local_port,
                                                 timeout=timeout, context=context)
        self._conn.auto_open = False
        self._pin = bytes.fromhex(fingerprint)
        self._headers = {"Host": f"127.0.0.1:{remote_port}", "Authorization": "Bearer " + secret}
        self._started = False

    def close(self):
        self._started = True
        self._conn.close()

    def request(self, method, path, body=b""):
        if (method not in ("GET", "PUT", "POST")
                or not re.fullmatch(r"/v1/[A-Za-z0-9._/?=&-]{1,1020}", path)
                or "//" in path or any(p in (".", "..") for p in path.split("?", 1)[0].split("/"))
                or not isinstance(body, bytes) or len(body) > MAX_FILE or (body and method == "GET")):
            raise ValueError("invalid request")
        try:
            if not self._started:
                self._started = True
                self._conn.connect()
                cert = self._conn.sock.getpeercert(binary_form=True)
                if not cert or not hmac.compare_digest(hashlib.sha256(cert).digest(), self._pin):
                    raise ValueError("untrusted certificate")
            if self._conn.sock is None:
                raise ValueError("closed client")
            self._conn.request(method, path, body, self._headers)
            response = self._conn.getresponse()
            headers = {}
            for key, value in response.getheaders():
                if key.lower() in headers:
                    raise ValueError("duplicate header")
                headers[key.lower()] = value
            size = headers.get("content-length", "")
            if ("transfer-encoding" in headers or not re.fullmatch("[0-9]{1,8}", size)
                    or int(size) > MAX_FILE):
                raise ValueError("invalid length")
            data = response.read()
            if len(data) != int(size):
                raise ValueError("truncated response")
            if "x-content-sha256" in headers and headers["x-content-sha256"] != hashlib.sha256(data).hexdigest():
                raise ValueError("artifact integrity failure")
            return response.status, headers, data
        except Exception:
            self.close()
            raise RuntimeError("private HTTPS request failed") from None


def execute(client, secret, request):
    repeat = request.get("repeat", 1)
    if type(repeat) is not int or not 1 <= repeat <= 10:
        raise ValueError("invalid repeat count")
    body = base64.b64decode(request["body_base64"], validate=True)
    elapsed = []
    previous = None
    for _ in range(repeat):
        start = time.perf_counter_ns()
        status, headers, data = client.request(request["method"], request["path"], body)
        elapsed.append((time.perf_counter_ns() - start) // 1_000_000)
        # Strip transport metadata such as Date from the comparison.
        digest = headers.get("x-content-sha256", "")
        result = (status, digest, data)
        if previous is not None and previous != result:
            raise ValueError("inconsistent responses")
        if secret.encode() in data or digest == secret:
            raise ValueError("unsafe response")
        previous = result
        if not 200 <= status < 300:
            break
    return dict(status=status, body_base64=base64.b64encode(data).decode("ascii"),
                sha256=digest, total_ms=elapsed)


def run(request):
    secret = request["secret"]
    client = Client(request["local_port"], request["remote_port"], request["fingerprint"], secret)
    try:
        if "requests" not in request:
            return execute(client, secret, request)
        batch = request["requests"]
        if not isinstance(batch, list) or not 1 <= len(batch) <= 6:
            raise ValueError("invalid batch")
        responses = []
        for item in batch:
            reply = execute(client, secret, item)
            responses.append(reply)
            if not 200 <= reply["status"] < 300:
                break
        return responses
    finally:
        client.close()


if __name__ == "__main__":
    try:
        raw = sys.stdin.buffer.read(23 << 20)
        if len(raw) >= 23 << 20:
            raise ValueError("oversized input")
        print(json.dumps(run(json.loads(raw))))
    except Exception:
        print('{"error":"private HTTPS request failed"}')
        sys.exit(1)

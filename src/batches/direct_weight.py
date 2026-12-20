"""One HTTPS GET. The session supplies the request on SSH stdin."""
import hashlib
import http.client
import json
import os
from pathlib import Path
import signal
import tempfile
import time
from urllib.parse import urlsplit


def fetch(request, connect=http.client.HTTPSConnection):
    grant = request["grant"]
    url = urlsplit(grant["url"])
    host = url.hostname
    if url.scheme != "https" or not host or url.netloc != host or url.fragment:
        return "failed"
    headers = {"Accept-Encoding": "identity"}
    if host == "storage.googleapis.com":
        headers["Authorization"] = "Bearer " + grant["bearer"]
    elif not host.endswith((".hf.co", ".huggingface.co")) or "bearer" in grant:
        return "failed"
    target = Path(request["path"])
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = connect(host, timeout=20)
    part = None
    try:
        started = time.monotonic()
        conn.request("GET", url.path + ("?" + url.query if url.query else ""), headers=headers)
        response = conn.getresponse()
        if response.status != 200:
            return f"http-{response.status}" if request.get("probe") else "failed"
        body_start = time.monotonic()
        left = request["size"]
        if int(response.getheader("Content-Length", left)) != left:
            return "failed"
        digest = hashlib.sha256()
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
            part = Path(output.name)
            while left:
                block = response.read(min(left, 1048576))
                if not block:
                    return "failed"
                output.write(block)
                digest.update(block)
                left -= len(block)
            if response.read(1) or digest.hexdigest() != request["sha"]:
                return "failed"
        os.replace(part, target)
        if request.get("probe"):
            end = time.monotonic()
            return json.dumps(dict(sha256=digest.hexdigest(), bytes=request["size"],
                                   elapsed_s=end-started, body_s=end-body_start))
        return digest.hexdigest()
    finally:
        if part is not None:
            part.unlink(missing_ok=True)
        conn.close()


def expire(*_):
    raise TimeoutError()


def receive(line):
    try:
        request = json.loads(line)
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(int(request["seconds"]))
        return fetch(request)
    except Exception:
        return "failed"
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    print(receive(_mp_token))

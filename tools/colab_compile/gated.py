"""Receive one reviewed snapshot on a private modelpnt Colab session."""
import base64
import hashlib
import http.client
import json
from pathlib import Path
import re
import shutil
import tempfile
import time
from urllib.parse import parse_qs, urlsplit

HOSTS = {"us.aws.cdn.hf.co", "cas-bridge.xethub.hf.co", "cdn-lfs.hf.co", "cdn-lfs-us-1.hf.co"}


def grant(link, now):
    url = urlsplit(link)
    args = parse_qs(url.query, max_num_fields=50)
    expires = args.get("Expires", [])
    if (url.scheme != "https" or url.netloc not in HOSTS or url.fragment or not url.path.startswith("/")
            or len(expires) != 1 or not now < int(expires[0]) <= now + 3900
            or len(args.get("Signature", [])) != 1 or not link.isascii()
            or any(ord(c) <= 32 or ord(c) == 127 for c in link)):
        raise ValueError("invalid download grant")
    return url.netloc, url.path + "?" + url.query


def download(link, pin, path, connect=http.client.HTTPSConnection):
    host, target = grant(link, time.time())
    conn = connect(host, timeout=90)
    try:
        conn.request("GET", target, headers={"Accept-Encoding": "identity"})
        response = conn.getresponse()
        size = pin["bytes"]
        if response.status != 200 or int(response.getheader("Content-Length", size)) != size:
            raise ValueError("unexpected response")
        digest = hashlib.sha256()
        with path.open("xb") as out:
            while size:
                part = response.read(min(1 << 20, size))
                if not part:
                    raise ValueError("short response")
                digest.update(part)
                out.write(part)
                size -= len(part)
        if response.read(1) or digest.hexdigest() != pin["sha256"]:
            raise ValueError("unexpected checkpoint")
    finally:
        conn.close()


def stage(root, pin, blobs, link, connect=http.client.HTTPSConnection):
    revision = pin["revision"]
    if not re.fullmatch("[0-9a-f]{40}", revision) or set(blobs) != set(pin["blobs"]):
        raise ValueError("unexpected snapshot")
    root.mkdir(parents=True, exist_ok=True)
    destination = root/revision
    if destination.exists():
        raise FileExistsError("snapshot already staged")
    pending = Path(tempfile.mkdtemp(dir=root))
    try:
        for name, value in blobs.items():
            if name not in ("config.json", "BiRefNet_config.py", "birefnet.py"):
                raise ValueError("unexpected input")
            data = base64.b64decode(value, validate=True)
            identity = hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
            if identity != pin["blobs"][name]:
                raise ValueError("unexpected source")
            (pending/name).write_bytes(data)
        download(link, pin, pending/"model.safetensors", connect)
        pending.rename(destination)
    finally:
        if pending.exists():
            shutil.rmtree(pending)


def receive(encoded):
    try:
        path = Path(__file__)
        if path.name != "workload.py":
            raise ValueError("expected a modelpnt workload")
        path.unlink()
        item = json.loads(base64.b64decode(encoded, validate=True))
        pin = item["pin"]
        stage(Path("/content/modelpnt-compile/weights"), pin, item["blobs"], item["link"])
        print(json.dumps(dict(verified=True, bytes=pin["bytes"], sha256=pin["sha256"])))
    except Exception:
        raise SystemExit("snapshot transfer failed") from None

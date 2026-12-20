"""Short-lived Pod process. Its only parent is a host-key-verified SSH channel."""
import hashlib
import json
from pathlib import Path
from select import select
import secrets
import sys
import threading
import time


def main():
    info = json.loads(sys.stdin.readline())
    root = Path(info["folder"])
    for name, digest in info["hashes"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError("staged file mismatch")
    session = json.loads((root / "session.json").read_text())
    if session["session_id"] != root.name or session["worker_https"] is not True:
        raise ValueError("pilot session required")
    python = Path(session["work_dir"]) / "env/bin/python"
    if sys.prefix != str(python.parent.parent):
        raise ValueError("wrong interpreter")
    sys.path.insert(0, str(root))
    import pod_session
    import transport
    from worker import Worker

    worker = Worker(root, pod_session, info["recipe_digest"], info["location"])
    secret = secrets.token_hex(32)
    server, fingerprint = transport.serve_tls(worker, secret, port=info["port"])
    with server:
        stop = float(session["stop_at_unix"])
        if info.get("persistent") is not True:
            stop = min(stop, time.time() + 180)
        if time.time() >= stop:
            raise ValueError("expired session")
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(json.dumps({"fingerprint": fingerprint, "secret": secret}), flush=True)
        select([sys.stdin], [], [], max(0, stop - time.time()))
        server.shutdown()


if __name__ == "__main__":
    main()

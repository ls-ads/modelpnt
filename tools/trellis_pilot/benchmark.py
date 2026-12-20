"""Local TRELLIS transport experiment. No SSH, GPU, provider or persistent storage.

Run with python -B tools/trellis_pilot/benchmark.py --samples 5
Each sample uploads one new synthetic blob and reads it back. Fresh opens a
connection per request. Persistent opens one per size for all PUT/GET pairs.
"""

import argparse
import hashlib
import http.client
import json
import secrets
import statistics
import threading
import time

if __package__:
    from . import transport
else:
    import transport


class Echo:
    """Single-slot stand-in. GET here is for benchmarking only."""

    blob = (None, b"")

    def handle(self, method, path, body):
        if method == "PUT":
            if path != "/v1/blobs/" + hashlib.sha256(body).hexdigest():
                return 400, {}, b""
            self.blob = (path, body)
            return 201, {"Content-Type": "application/json"}, b"{}"
        key, data = self.blob
        if method == "GET" and path == key:
            return 200, {"Content-Type": "application/octet-stream"}, data
        return 404, {}, b""


def request(client, headers, method, path, body=None):
    start = time.perf_counter_ns()
    opened = client.sock is None
    if opened:
        client.connect()
    connected = time.perf_counter_ns()
    sock = client.sock
    client.request(method, path, body, headers)
    response = client.getresponse()
    data = response.read()
    end = time.perf_counter_ns()
    if response.status != (201 if method == "PUT" else 200):
        raise RuntimeError(f"{method} failed with HTTP {response.status}")
    if client.sock is not sock:
        raise RuntimeError("server did not keep the connection open")
    return data, end - start, connected - start if opened else None


def sample(client, headers, size, mode, index):
    seed = f"trellis:{size}:{mode}:{index}".encode()
    body = hashlib.shake_256(seed).digest(size)
    digest = hashlib.sha256(body).hexdigest()
    path = "/v1/blobs/" + digest
    fresh = mode == "fresh"
    start = time.perf_counter_ns()
    _, put, connect = request(client, headers, "PUT", path, body)
    if fresh:
        client.close()
    data, get, second = request(client, headers, "GET", path)
    if fresh:
        client.close()
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise RuntimeError("download integrity check failed")
    elapsed = time.perf_counter_ns() - start
    connections = [t for t in (connect, second) if t is not None]
    return {
        "sha256": digest, "verified": True, "total_ns": elapsed,
        "put_ns": put, "get_ns": get, "connect_ns": sum(connections),
        "connections": len(connections),
    }


def compare(port, secret, size, samples):
    headers = {"Authorization": "Bearer " + secret}
    modes = ("fresh", "persistent")
    clients = {m: http.client.HTTPConnection("127.0.0.1", port, timeout=10) for m in modes}
    timings = {m: [] for m in modes}
    try:
        for i in range(samples):
            for mode in modes if i % 2 == 0 else modes[::-1]:
                timings[mode].append(sample(clients[mode], headers, size, mode, i))
    finally:
        for client in clients.values():
            client.close()

    for mode, rows in timings.items():
        elapsed = [r["total_ns"] for r in rows]
        yield {
            "mode": mode, "bytes_per_blob": size, "samples": samples,
            "connections": sum(r["connections"] for r in rows),
            "uploaded_bytes": size * samples, "downloaded_bytes": size * samples,
            "median_round_trip_ns": statistics.median(elapsed),
            "payload_MB_per_s": round(2 * size * samples * 1000 / sum(elapsed), 3),
            "raw": rows,
        }


def benchmark(samples=5, sizes=(65536, 1048576, 4194304)):
    if not 1 <= samples <= 100 or not sizes or len(set(sizes)) != len(sizes):
        raise ValueError("provide 1 to 100 samples and distinct sizes")
    if not all(32 <= size <= transport.MAX_BODY for size in sizes):
        raise ValueError("blob sizes must be between 32 bytes and 16 MiB")
    secret = secrets.token_hex(32)
    with transport.serve(Echo(), secret) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            return {
                "scope": "loopback HTTP/1.1 synthetic PUT + GET with SHA-256 verification",
                "results": [row for size in sizes
                            for row in compare(server.server_port, secret, size, samples)],
            }
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--sizes", type=int, nargs="+", default=[65536, 1048576, 4194304])
    args = parser.parse_args()
    print(json.dumps(benchmark(args.samples, args.sizes), indent=2))

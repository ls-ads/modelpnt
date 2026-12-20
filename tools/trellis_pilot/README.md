# Local TRELLIS worker experiment (BATCH-041)

This is an offline adapter test. Nothing in the CLI, recipe or container starts
it. Run it in a disposable workspace with Python 3.11+ from the repository root.

~~~console
python -B -m unittest discover -s tests -p "test_trellis*.py"
python -B tools/trellis_pilot/benchmark.py --samples 5
~~~

The image test uses Pillow from the recipe and skips when unavailable.
The benchmark needs only the Python standard library. It binds an ephemeral
IPv4 loopback listener and compares new versus reused HTTP/1.1 connections.
It uses a synthetic echo handler, alternates connection modes and verifies
the returned bytes. Its GET is specific to the benchmark. Results include raw
nanosecond timings and connection counts. They say nothing about provider
network speed, SSH setup, GPU capacity or inference performance.

## What the tests exercise

A temporary session directory supplies the resident session settings. The
test harness provides the existing supervisor, a recipe digest and placement
metadata. A real integration would obtain these through the local controller
after checking the deployed scripts. The pilot trusts its bootstrap caller.

* `transport.serve` accepts a random 32-byte secret encoded as hex. Hold it in
  memory. Only loopback is supported. Each HTTP request needs the session
  bearer and the exact bound Host. Four simultaneous connections are allowed.
* `stdio.serve` accepts two dedicated binary streams. It assumes a private,
  already authenticated parent. It reads a four-byte big-endian header length,
  a JSON object containing method, path and byte count (`bytes`), then the raw
  payload. Replies carry status, headers and byte count. A broken frame ends
  the stream. The pipe harness has no SSH or process launcher.
* Both call the same worker. GET /v1/session reports the session and profile
  limits. PUT /v1/blobs/{sha256} stages one RGBA PNG with transparent and opaque
  pixels. PUT /v1/jobs/{id} uses the manifest illustrated in
  `tests/test_trellis_worker.py`. Use a fresh pj- identifier with 12 lowercase
  hex digits. Preserve the exact manifest bytes for retries.
* The worker writes the input and job files and calls the existing session
  queue. It does not run the GPU pipeline in tests. An identical request for
  the same ID returns existing status. Changed bytes conflict. A claim with no
  confirmed state must be reconciled before retrying. No automatic resubmission.
* GET /v1/jobs/{id} reads status. GET /v1/jobs/{id}/artifacts/{role} reads
  a declared output from a finished job and returns X-Content-SHA256. Check
  integrity before retaining it. The tests use simulated output.

## Limits

Use a single worker with its own trusted session directory and no concurrent
legacy writers. A single lock serializes worker decisions. Files are buffered
up to 16 MiB each. The pilot caps admission at 64 distinct blobs and 64 job
claims per session. It does not reclaim slots. A process restart preserves
admission records on the same filesystem. There is no guarantee across
storage loss or a power failure.

Do not expose the listener publicly or deploy this test harness. It has no
provider integration, enrollment, independent authorization of manifests,
SSH forwarding, TLS, event stream, cancellation, durable collection receipts,
range transfers or broker. Existing modelpnt shutdown and billing controls
remain in the production path. The pilot neither replaces nor exercises those
controls on a live host.

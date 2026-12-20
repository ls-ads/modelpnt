# Private TRELLIS worker pilot (BATCH-041)

The normal SSH path remains the default. The opt-in CLI path requires a new
prebuilt resident session. Run the local tests from the repository root with
Python 3.11+, OpenSSL and the recipe's Pillow installation.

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

## RunPod comparison

Use a separate ledger and plan a fresh session with the TRELLIS 512 recipe,
the existing verified weights prefix, an explicit GPU and price, a lifetime
limit and the flags `--ssh-files --direct-weights --worker-https`. Start only
after reviewing the plan. An optional --worker-base-image on plan and start
uses the pinned stock PyTorch image, builds the recipe environment from
scratch and leaves the hosted image intact. Budget for a longer preparation.
No extra provider ports are requested. Wait for
preparation to finish. Use `podjob run` with the same input and settings
twice, adding `--worker-https` only to the second job. Collect each using
`podjob wait` before the Pod expires. Stop the test session when done.

The controller records the requested job before admission. The private path
starts one pinned SSH forward per submission or collection. An isolated
Python interpreter on the PC checks the exact ephemeral certificate digest
obtained over SSH before sending HTTP. The worker generates its own random
authorization value. Both travel via process pipes and stay out of the ledger.
The Pod verifies staged file hashes and uses the recipe interpreter. Each
forward carries one persistent HTTPS connection for the requests in that
operation. It is closed after use. Status still uses the ordinary SSH path.

Compare admission_ms and collection_ms, including channel setup, separately
from GPU execution. The worker accepts only seed, decimation_target and
texture_size overrides. A missing reply after admission is ambiguous. Check
the recorded job ID with podjob show before considering another submission.
Do not expose the listener publicly. This pilot has no event stream, broker,
range transfers or cross-invocation connection pooling.

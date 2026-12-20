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
operation. It is closed after use. A standalone job still uses SSH for status.

## Several inputs on one connection

On a newly prepared pilot session, add one or more --then-source arguments
to a private job. Example for three cutouts on an already authorized session:

~~~console
modelpnt --json podjob run --worker-https --session-id SESSION --inputs source.png=a.png --then-source b.png --then-source c.png --params seed=42 --params decimation_target=700 --params texture_size=512 --max-run-s 420 --yes
~~~

The foreground controller checks PNG headers and size limits before the
first admission. It uses one SSH forward and one pinned HTTPS socket for up
to 16 jobs, sharing the parameters. It uploads each source in full, polls
status over that connection and verifies the outputs before admitting the
next job. The first admission includes connection setup. Each entry in jobs
has a separate local job ID and result directory, a common series_id and a
cumulative connection_seq including status reads. Retrieve files with the
usual podjob pull command.

Keep the controller running. There is no daemon or local service to stop.
The original work deadline, per-job time limit and idle release still apply.
Transport failure ends the sequence without reconnecting or retrying an
admission. Check the session ledger for completed jobs and use podjob show
or wait on an uncertain ID before issuing another run. The remaining inputs
are not automatically submitted. Single jobs still use the original path unless they request a controller.

Compare admission_ms and collection_ms, including channel setup, separately
from GPU execution. The worker accepts only seed, decimation_target and
texture_size overrides. A missing reply after admission is ambiguous. Check
the recorded job ID with podjob show before considering another submission.
Do not expose the listener publicly. This pilot has no event stream, broker,
or range transfers.

## Independent CLI and MCP callers

Use the same executable, OS user and ledger for every process. Start the
foreground owner in a separate terminal once the worker is ready. Keep the
ledger and modelpnt data directory private to this account.

~~~console
modelpnt --db pilot.sqlite controller --session-id SESSION --idle-s 180
modelpnt --db pilot.sqlite podjob run --session-id SESSION --inputs source.png=a.png --worker-https --controller --yes
modelpnt --db pilot.sqlite podjob wait --job-id JOB
modelpnt --db pilot.sqlite controller --session-id SESSION --stop
~~~

Repeat run and wait with additional images before stopping. A separate
`modelpnt --db pilot.sqlite mcp` process can call `show_podjob` and
`wait_podjob` using the same job ID. An authorized MCP submitter sets
`worker_https` and `controller` to true in `run_podjob` with the usual
confirmation and powers. Starting the owner stays under local operator
control. Do not combine controller mode with then_sources.

One process owns SSH and pinned HTTPS. A local SQLite mailbox serializes up
to eight pending exchanges. No additional listening port is needed. The
mailbox can contain image or output bytes until collected or expired.
A crash can leave bytes on disk until restart. A new owner clears pending
work and has a new ID. Never share the data directory across accounts.
The ledger stores controller_id and cumulative connection_seq. The sequence
includes a session check at startup and after ten quiet seconds. These
checks do not extend either idle timer. Session deadlines still apply.

A stopped owner leaves the Pod running under its existing limits. A new
controller submission requires a ready owner. After a lost reply use show
or wait on the existing job ID. Later reads can fall back to the original
transport when the owner is gone. They never resubmit the job.

## Qualify a run offline

Use the collected result directory printed by podjob wait. Multiple directories must refer to the same cutout, GPU, parameters and recipe revisions. Put unlike inputs in separate reports. The following optional cost arguments represent the total billed interval and hourly price. Include failed job time in the interval.

~~~console
python -B tools/trellis_pilot/qualification.py JOB_A JOB_B --elapsed-s 900 --hourly-usd 0.89 --failures 0
~~~

The report checks all four output hashes and compares the receipt with the GLB header, mesh and embedded material data. It counts edges after welding exact duplicate positions, which removes duplicate vertices along UV seams. A boundary edge has one incident face. A nonmanifold edge has more than two. The separate collapsed-face count covers repeated corner positions. Use the validation receipt for geometric degeneracy and inspect both previews. A mesh can have zero boundaries and still be unsuitable for collision.

Use `--session FILE` with a locally saved JSON response from a ready `podsession show` for the same session. The report separates total readiness from installation, weights, load and measured transfer rates. Do not publish the raw response.

Report medians separately for sampling, export, pipeline load and generation plus preview and validation. Worker timing excludes queuing, transfer and startup. Record pod request, SSH availability, weight transfer, preparation, first output and teardown alongside it. Costs are estimates until reconciled with the provider. Keep local input and output identifiers out of public benchmark submissions.

See the [runtime bootstrap](../runtime/README.md) and [encoder pilot](../trellis_accel/README.md) for optional experiments. Neither changes the normal recipe.

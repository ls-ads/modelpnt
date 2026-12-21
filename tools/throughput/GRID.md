# Single-resident concurrency on A100 SXM

BATCH-054 is a proposed experimental protocol. This opt-in benchmark uses
one model instance per session and the pinned TRELLIS.2 512 recipe. Normal
jobs and the production API are unchanged.

## What runs concurrently

* The local driver holds one or two outstanding modelpnt jobs, including
  upload and retrieval, using FIFO collection. The pod supervisor still
  executes one outer job at a time.
* A job transports a lossless strip of cutouts. The resident dispatches
  smaller groups to inference lanes. In fixed mode the groups are preformed.
  Adaptive mode replays single-image arrivals at 2 ms intervals, waits at
  most one millisecond per unit of batch capacity to coalesce available
  requests, and refills a lane whenever it can accept work. All images
  are available locally on the pod. The clock models ingress. This is
  continuous scheduling at batch boundaries within a job. Independent CLI
  clients do not share an admission queue across outer jobs and images
  cannot join a denoising loop already in progress.
* The pipeline keeps weights on the GPU. One or two CUDA streams share
  those weights. Each request gets a seed-42 CPU generator across all
  three samplers. Encoding uses the original stream. The mutable decoder
  and native mesh conversion share a lock with the encoder. Flows can
  overlap across streams and with locked stages. ONNX Runtime CUDA and
  TensorRT FP32 accelerate DINOv3 at encoder width one, with features
  concatenated before batched PyTorch inference. The native PyTorch
  encoder accepts the actual group.
* With export overlap enabled the dispatcher can refill a lane before its
  previous meshes finish exporting. With overlap disabled it waits for
  the group's exports before refilling. Another lane already in flight
  can still overlap. One or two writer threads handle conversion, GLB
  serialization and validation. Only the CPU stages can run in parallel
  across writers. Each archive preserves input order and per-member hashes.
* Trace intervals use the worker's monotonic clock and stream synchronization
  around sampling. They measure outstanding flow work, including host time.
  Only a GPU profiler could show individual kernels executing simultaneously.
  Timing windows include local submission, SSH collection and verification.
  Cold preparation, warm-up, offline scoring and previews are excluded.

## Sample design

The six factors are outer job depth (1 or 2), image batch cap (4 or 8),
inference streams (1 or 2), adaptive grouping (0 or 1), export overlap
(0 or 1), and writer threads (1 or 2). The 16-run fraction samples every
pair of levels four times and can confound higher-order interactions. Two
width-16 anchor configurations precede it. One anchor uses two outer
jobs, the other one 32-image job with two simultaneous groups. Every
sample window delivers 32 GLBs. The warm-up is followed by eight serial
controls, two for each fixture. Like the anchors, the controls have a
different submission structure from most sampled cells. A repeat, when
time permits, uses the fastest sample from that session. Supplemental
sessions rerun controls and skip already completed samples.

The [quality rules](README.md) are relative to that session's serial
controls. An unflagged output can still be unsuitable. Ranking by
unflagged rate is exploratory, especially across separate control sets.
Retain the existing default if no profile clears the screen.

## Reproduction

Use the [setup and plan procedure](README.md) with an isolated disposable
directory per session, an approved A100-SXM4-80GB plan, and fresh ledger,
prefix and output paths. The PowerShell example assumes the CLI, bucket
and weights are configured locally. Run once per runtime with independent
session identifiers. Set $runtime to torch, onnx or trt, $trial to a fresh
directory below target, $offset to zero on a new sweep and $budget to the
available seconds after leaving shutdown headroom. The benchmark can bill
for the entire authorized session lifetime.

~~~powershell
python -B -m tools.throughput.generate --grid --runtime $runtime --folder $trial
$recipe = "$trial/recipe.ini"
$cli = @("--json","--db",$db,"--recipe",$recipe)
$options = @("--secure","--gpu","NVIDIA A100-SXM4-80GB","--ssh-files","--direct-weights",
  "--bucket",$bucket,"--prefix",$freshPrefix,"--weights-prefix",$weightsPrefix,
  "--max-life-s",$lifetime,"--idle-s","480")
& $exe @cli podsession plan @options
~~~

After reviewing the quote and cap, use the approved hourly rate, then
wait for the returned session to report ready and idle.

~~~powershell
& $exe @cli podsession start @options --expect-hourly $approvedHourly --yes
& $exe @cli podsession show --session-id $session
~~~

~~~powershell
try {
  python -B -m tools.throughput.grid --runtime $runtime --session $session --exe $exe --db $db --recipe $recipe --inputs target/reference --out "$trial/results" --offset $offset --budget $budget --yes
} finally {
  & $exe @cli podsession stop --session-id $session --yes
}
python -B -m tools.throughput.grid_report "$trial/results" target/reference "$trial/report.json" --runtime $runtime
~~~

Give all the report paths to `python -B -m tools.throughput.grid_summary`
as separate arguments. It rejects duplicate profiles and compares only
samples shared by all three runtimes. Reports store settings as
`[batch_cap, streams, adaptive, export_overlap, writers]` alongside
`depth`. A report's offset counts earlier sample windows. The complete
field includes the optional repeat within that session. Keep the raw
jobs and logs private.

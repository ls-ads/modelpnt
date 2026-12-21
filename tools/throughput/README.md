# modelpnt throughput and quality

BATCH-052 (proposed). Pair this sweep with the [runtime comparison](../eval3d/README.md)
for each model. A result applies to one model revision, workload, actual runtime,
precision, transport, device and worker configuration. Repeat on each supported
runtime. Report unsupported combinations and untested cells explicitly.

## Adapter contract

1. Prepare a fixed ordered workload with reference data, input hashes and per-item
   random streams. Include at least two serial observations per case. Keep all
   settings fixed across cells, including export and output format. Separate cold
   preparation and unscored warm-up from steady workload delivery.
2. Use `sweep.grid(item_count)` and `sweep.measure(items, depth, width, submit, collect)`.
   Depth counts outstanding jobs including the executing job and any waiting for
   retrieval. Width counts items actually processed together in one forward pass.
   A serial archive has tensor width one. Report any serial stages. Always include
   (1,1), a depth sweep at width one and a width sweep at depth one when supported.
   Compare mixed settings too. A cell must fill the requested depth with whole
   batches. Use a larger workload to probe higher levels or sustained saturation.
3. The adapter submits one group, returns a unique ticket and collects in FIFO
   order. Verify the session, backend, input order, output count, hashes and
   per-item validity before returning the receipt. Record actual queue positions
   where available. Latency starts before submission and ends at local retrieval
   and receipt checks. Time complete cells from first submission to last verified
   receipt. Keep offline grading outside that interval. Record sampling and worker
   time separately. Report peak allocation, errors, timeouts and failed cells.
   Abort on failed validation, missing results or provider refusal. Never present
   partial cells as complete. Preserve logs locally and stop the isolated session.
4. Use `quality.regressions` per item with a model-specific score function and
   predeclared directions and absolute margins. Positive direction favors higher
   scores. Compare with the worst repeated serial control for that case. Record
   each flag and `quality.rates` for raw and passing outputs per minute. The
   control rate is the reference. Flagged settings cannot replace a default.
   A clean small sample only passes a screen. For promotion, repeat independent
   randomized blocks with enough samples to bound quality loss and tail latency,
   and check absolute task suitability. Two repeats cannot establish equivalence.
5. Report the highest observed rate and the fastest setting with no flags
   separately. A maximum at the edge of the grid warrants a wider sweep before
   a capacity claim. CPU-only or non-batching models should still run the queue
   sweep. A different modality needs its own quality metrics and adapter.

## TRELLIS.2 512 pilot

The isolated PyTorch adapter follows the pinned 512 pipeline. It transports
lossless RGBA strips, splits them before preprocessing, batches conditioning,
structure, shape, texture and decode, then exports and validates individual
GLBs serially. Each sampler receives one CPU generator stream per item with
seed 42. The single-item control uses upstream run unchanged. This recipe
skips preview rendering in every cell. Normal recipes and live workers stay
unchanged. Use only with the supplied public test fixtures.

From the checkout with the optional [evaluation dependencies](../eval3d/requirements.txt)
and configured local modelpnt CLI, use fresh paths for each trial. The prebuilt
image and gated weights require the same access as [TRELLIS](../../recipes/trellis2-512/README.md).
This example uses PowerShell.

~~~powershell
cargo build --locked -j 3
python -B tools/trellis_accel/fixtures.py target/reference
python -B -m tools.throughput.generate
$exe = (Resolve-Path target/debug/modelpnt.exe).Path
$db = Join-Path (Resolve-Path target) "throughput.sqlite"
$recipe = "target/throughput/recipe.ini"
$cli = @("--json","--db",$db,"--recipe",$recipe)
$options = @("--secure","--gpu","NVIDIA A40","--ssh-files","--direct-weights",
  "--bucket",$bucket,"--weights-prefix",$weightsPrefix,"--prefix",$freshPrefix,
  "--max-life-s","5400","--idle-s","300")
& $exe @cli podsession plan @options
~~~

Review availability, hourly rate and cap before spending. Supply the approved
hourly rate. Use the returned session ID and check until prepared and idle.

~~~powershell
& $exe @cli podsession start @options --expect-hourly $approvedHourly --yes
& $exe @cli podsession show --session-id $session
~~~

Run once. The driver requires a fresh directory and submits 41 paid jobs
including warm-up. Keep its private logs under target. Confirm termination
even if collection fails.

~~~powershell
try {
  python -B -m tools.throughput.trellis --session $session --exe $exe --db $db --recipe $recipe --inputs target/reference --out target/throughput/results --yes
} finally {
  & $exe @cli podsession stop --session-id $session --yes
}
python -B -m tools.throughput.report target/throughput/results target/reference target/throughput/report.json
~~~

The geometry screen allows 0.01 loss in F-score at 2% extent or mean
three-axis silhouette IoU, and 0.005 increase in normalized p95 surface
distance. Counts of duplicate, degenerate, open, nonmanifold and inconsistently
oriented elements and UV defects may not exceed the worse control. Appearance
uses 16,384 area samples in normalized output coordinates with fixed axes,
nearest texel base color and symmetric nearest neighbors within 2% extent of
the first serial output. Allow 0.01 additional mean absolute RGB error on
[0,1] and 0.01 loss of matched surface fraction against repeat drift.
This screen measures surface color stability. Lighting, texture semantics and
perceived quality still need visual review.

[Single-resident scheduling grid and reproduction](GRID.md)

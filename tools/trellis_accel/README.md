# DINOv3 encoder experiment

BATCH-043. Private research and evaluation only. This isolates one tensor operation in TRELLIS.2. Only the generated recipe uses it. The standard recipe, container, supplied weights, image processing, sparse transformer, mesh and texture paths remain unchanged.

## Prepare locally

Run in the modelpnt checkout. No network access or GPU is needed to generate a recipe.

~~~console
python -B -m unittest discover -s tests -p test_trellis_accel.py
python -B tools/trellis_accel/generate.py
~~~

Default output is `target/trellis-accel/trt-compare/recipe.ini`. The generator refuses to overwrite a trial. Options include

- `--backend trt` (default) installs both ONNX Runtime GPU and TensorRT in the session work directory. `--backend onnx` omits TensorRT.
- `--backend trt-fp32` compares ONNX and TensorRT with TensorRT FP16 and TF32 builder flags cleared. It records the requested precision and distinguishes a nonfinite tensor from a contract mismatch during parity checks.
- `--enable` permits the fastest passing candidate for this disposable session. Without this option all model outputs come from the original extractor, including the benchmarked job.
- `--native-pack SHA256 --pack PATH/native-pack.zip` copies an independently verified private native bundle beside the generated recipe. This requires the matching RTX 4090, driver and stock runtime. Without a pack the original image digest and base install pins remain eligible for prebuilt adoption.

- With a private pack, `--ada "NVIDIA L40"` opts into the separate
  BATCH-050 profile, parallel restore and CUDA 12.4 driver qualification.
  The output path includes the selected GPU. Use the same exact GPU when
  planning and starting. Keep `--enable` off for comparison runs.

When using a native pack, the generator checks the archive digest before
parsing its target. The plan includes the driver, glibc and Python patch.
The [native host checks](../../recipes/trellis2-512/README.md#native-host-checks)
also apply to this profile.

## Isolated run

Use a new private ledger, unique storage prefix and verified weights. Example using the stock image.

~~~console
modelpnt --db target/accel-trial.sqlite --recipe target/trellis-accel/trt-compare/recipe.ini podsession plan --ssh-files --direct-weights --worker-https --worker-base-image --secure --gpu "NVIDIA GeForce RTX 4090" --max-life-s 3600 --idle-s 600 --first-job-grace-s 600 --bucket BUCKET --weights-prefix WEIGHTS --prefix UNIQUE
~~~

For the original prebuilt image omit `--worker-base-image`. Check the offer, hourly rate, cap and teardown deadline before any spend. Start only after approval using the same arguments and `--expect-hourly` at the agreed rate. Monitor preparation with `podsession show`. Use one approved 512 cutout for the cold job and subsequent distinct held-out inputs for warm measurements.

~~~console
modelpnt --db target/accel-trial.sqlite podjob run --session-id SESSION --worker-https --inputs source.png=INPUT.png --params seed=42 --params decimation_target=700 --params texture_size=512 --max-run-s 1200 --yes
modelpnt --db target/accel-trial.sqlite podjob wait --job-id JOB --timeout-s 1300
modelpnt --db target/accel-trial.sqlite podjob pull --job-id JOB --dir target/accel-results
modelpnt --db target/accel-trial.sqlite podsession stop --session-id SESSION --yes
~~~

Check remaining work time before submitting. Always stop the isolated Pod after testing, including on failure, and verify termination. No benchmarks automatically create or extend a rental.

## Measurement

The pinned [upstream extractor](https://github.com/microsoft/TRELLIS.2/blob/75fbf0183001ed9876c8dbb35de6b68552ee08bd/trellis2/modules/image_feature_extractor.py) receives a normalized FP32 GPU image of shape 1 x 3 x 512 x 512. The graph returns all 1,029 tokens of width 1,024. It exports the original `extract_features` call using torch 2.6 legacy ONNX export, opset 17. ONNX Runtime uses CUDA I/O binding with CPU fallback disabled. TensorRT 10 builds a mixed FP16 engine on this GPU from the same graph with FP32 boundaries. The engine is only held in memory, and the temporary ONNX directory is removed on normal exit. Treat all working directories as sensitive even after an interrupted run. Never redistribute model graphs, caches or engines.

Inspect `result.json` under `generate_timings.encoder`. The first call includes setup and validation, so it is unsuitable for a warm throughput claim. The report keeps installation times, export and engine construction times, GPU, software versions, 15 synchronized CUDA event samples summarized by median and maximum after four warmups, parity scores, decision and fallback stage. Initial settings permit a candidate only if both the real tensor and its horizontal flip have matching shape, dtype and device, finite values, cosine similarity at least 0.9999, relative L2 error at most 0.01 and maximum absolute error at most 0.1. Median candidate latency must be at least 10 percent lower. These are experimental thresholds. They cannot establish final mesh equivalence or generalization.

A failed dependency install, export or engine gate keeps the original method when the CUDA process remains healthy. Native crashes, resource exhaustion or a deadline can terminate a job. Compare separately collected geometry, textures, previews, end-to-end warm timings and peak memory against a baseline before adopting any speed result. This experiment does not ship a reusable engine or enable unreviewed acceleration in production.

## Pilot evidence

On a 24 GB RTX 4090, the first comparison installed ONNX Runtime dependencies
in 27.17 seconds and TensorRT dependencies in 134.05 seconds. The legacy
ONNX exporter raised SymbolicValueError. Both jobs completed on PyTorch.
Across 15 calls its median encoder latency was 29.43 ms, compared with
15.035 seconds for the second job's sampling stage. Even removing that
encoder call entirely would save under 0.2 percent of that sampling time.

The revised exporter uses the fixed 1024-channel normalization width and a
precomputed rotary grid for the pinned shape. It checks the resulting torch
module against the original features before export. The provider declined
creation of the follow-up 4090 test pod. A separate Secure RTX A5000
trial completed with the trained checkpoint. The prebuilt image reached
readiness in 396 s, including 12.04 s and 92.65 s for ONNX and TensorRT
dependency installation respectively. Both jobs used PyTorch for output.

| Encoder on A5000 | Median of 15 | Result |
| --- | ---: | --- |
| PyTorch | 77.95 ms | Baseline |
| ONNX Runtime CUDA FP32 | 49.58 ms | Passed both input checks |
| TensorRT mixed FP16 | Unavailable | Built in 46.03 s but raised ValueError during parity |

The ONNX export took 13.40 s and runtime setup took another 1.33 s.
The 28.38 ms saving per encoder call is about 0.1% of the warm 28.82 s
sampling stage. This is a component estimate. The warm job used the
original encoder. The first GLB had three boundary edges after welding
identical positions and the warm GLB had none. Keep accelerated jobs
disabled by default.

A second isolated A5000 with `--backend trt-fp32` reached readiness
in 383 s and exported the identical graph digest. Over 15 repeats,
PyTorch measured 77.43 ms, ONNX Runtime CUDA 49.19 ms and TensorRT
FP32 72.34 ms. The full-precision engine built in 16.79 s and passed
both numerical checks, but its 6.6% latency reduction missed the 10%
gate. ONNX passed again. The resulting PyTorch mesh had 676 triangles
and zero welded boundary or nonmanifold edges. No accelerated mesh or
other card was qualified by these comparisons.

## Synthetic encoder check

For an independent graph conversion check, use the pinned DINOv3 model
configuration and the exact upstream extractor from the linked revision.
The generator requires the original on-disk Git blob bytes without line
ending normalization. It checks both pins and emits a private disposable
script. Keep the generated script out of source control.

~~~console
python -B tools/trellis_accel/synthetic.py PATH_TO_DINO_CONFIG PATH_TO_UPSTREAM_EXTRACTOR
~~~

The script in `target/synthetic-encoder/pilot.py` builds a seeded random
encoder of the same shape. Use the modelpnt session plan for one A100
standard session, lifetime 1800 seconds, with an exclusive detached code
job limited to 1650 seconds. No storage bucket, uploaded checkpoint, user
image or provider credential is needed. Review billing and obtain approval
before a session start. Inspect the job log through modelpnt colab show.
A DINO_SYNTHETIC record indicates a completed probe. Check each candidate's
status, gate and phase separately. Numerical or timing measurements from
this test cannot establish trained-checkpoint or RTX 4090 performance.

## Measure generated meshes

The research matrix feeds actual encoder outputs into the rest of the
PyTorch pipeline. Only this profile retains a slower backend for quality
testing. It still requires numerical parity on the warm-up and its flip.
A failed candidate stops the trial. Use a fresh session with no other jobs.

Use Python 3.12 and the CLI from this checkout. See the
[recipe](../../recipes/trellis2-512/README.md) for DINOv3 access, private
storage and usage restrictions. Replace uppercase placeholders. POSIX shell:

~~~sh
cargo build --locked -j 3
python -m pip install -r tools/eval3d/requirements.txt
python -B tools/trellis_accel/fixtures.py target/cases
python -B tools/trellis_accel/generate.py --backend trt-fp32 --matrix
exe=target/debug/modelpnt
recipe=target/trellis-accel/trt-fp32-matrix/recipe.ini
db=target/quality.sqlite
mp() { "$exe" --db "$db" --recipe "$recipe" "$@"; }
mp input plan --bucket BUCKET --prefix WEIGHTS
~~~

If missing, review costs before staging via
`mp input add --bucket BUCKET --prefix WEIGHTS --yes`. Verify with input plan.
The trial used the digest-pinned prebuilt image.

~~~sh
session() {
  mp podsession "$@" --secure --gpu "NVIDIA RTX A5000" --ssh-files --direct-weights --worker-https --bucket BUCKET --prefix UNIQUE --weights-prefix WEIGHTS --max-life-s 3600 --idle-s 300
}
session plan
~~~

After approval only, use the quoted price and returned session ID. Repeat
show until ready. Supervise the session, check remaining time and stop on
any failure. Do not resume or retry within this session.

~~~sh
session start --expect-hourly PRICE --yes
mp podsession show --session-id ID
python -B tools/trellis_accel/matrix.py --exe "$exe" --db "$db" --recipe "$recipe" --session ID --inputs target/cases --out target/results --yes
mp podsession stop --session-id ID --yes
mp podsession list
python -B -m tools.trellis_accel.report target/results target/cases > target/report.json
~~~

The session runs one unscored warm-up and 16 jobs at seed 42, 700 target
triangles and 512 px textures. Each case rotates the order of PyTorch, ONNX,
TensorRT and a second PyTorch call by one slot. The runner checks backend,
input hash and sequence. Keep raw logs private. The [evaluator](../eval3d/README.md)
compares to the procedural reference, then to the first PyTorch mesh for
that case with fixed axes. The report excludes job IDs and private paths.

Render an orthographic overlap chart from the verified meshes and scores:

~~~sh
python -B -m tools.trellis_accel.figure target/results target/cases target/report.json target/overlap.png
~~~

Colors compare projected occupancy in the XY and ZY planes. The displayed
mean also includes XZ. These masks assess geometry alone. The receipt
checks embedded PNG counts and texture size, not material fidelity.

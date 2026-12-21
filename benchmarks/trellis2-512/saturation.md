# TRELLIS.2 throughput at larger batch sizes

On 2026-12-21 UTC, all three configurations reached their highest observed
delivery rate at 16 images per job. The sweep ended early. Different GPUs
and incomplete queue sweeps prevent a backend ranking or a claim of absolute
maximum throughput.

| Encoder and GPU | Serial/min | Best delivered/min | Outstanding jobs | Active worker/min at best | Worker/min at width 32 |
|---|---:|---:|---:|---:|---:|
| PyTorch, A100 PCIe 80 GB | 1.882 | 6.049 | 4 | 6.315 | 4.539 |
| ONNX Runtime CUDA, A40 | 1.272 | 4.103 | 2 | 4.267 | 3.363 |
| TensorRT FP32, RTX A6000 | 1.324 | 4.100 | 2 | 4.182 | 3.482 |

Each best window delivered 64 GLBs. The width 32 probes used one job each.
The A100 also delivered 4.878/min at width 64. A memory guard limited both
48 GB devices to width 32. An SSH interruption ended the TensorRT depth-four
test. Incomplete windows are excluded.

[Measurements](saturation.json) cover 632 outputs in 20 complete windows.
The saved quality reports cover 216 outputs including 24 serial controls.
The other 416 have null scores and flags. In the first 32-output window at
width 16, 23 PyTorch, 17 ONNX and 24 TensorRT outputs exceeded at least one
[quality threshold](../../tools/throughput/README.md). The fastest windows
remain unscored. No default changed.

## Concurrency and reproduction

The local [FIFO driver](../../tools/throughput/sweep.py) submits up to the
requested depth via modelpnt podjob run. It waits for and pulls the oldest
job before replacing it. Outstanding work includes running jobs and results
awaiting collection. Each isolated SSH session has one resident execution
slot. The ONNX and TensorRT encoders run once per image, then concatenate
features for batched PyTorch sampling and decoding. Export is serial.

Follow the [isolated session procedure](../../tools/throughput/README.md)
with fresh paths and the corresponding GPU. Pass --runtime torch, onnx or trt
to tools.throughput.generate. Use tools.throughput.saturate in place of
tools.throughput.trellis with the same arguments plus --runtime and --budget
in seconds, allowing for the session deadline and cleanup. The original
session limits were 10,800 seconds with 480 seconds idle and at most 9,300
seconds of search after warm-up. The driver doubles width, then tests depths
at the best observed active worker rate. Pass the same --runtime to
tools.throughput.report to grade a saved sweep. This snapshot combines
the three runtime reports and marks unfinished grading explicitly.

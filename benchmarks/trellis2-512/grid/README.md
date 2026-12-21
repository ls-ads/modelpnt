# Single-resident scheduling on matched A100 SXM GPUs

**Profile 14 averaged 7.116 delivered GLBs/min across the three encoders.**
Two outstanding modelpnt jobs fed a resident with two inference streams,
adaptive grouping up to eight images, export overlap and two writers.
The fastest individual window was PyTorch at 7.231/min. Profile 18 narrowly
led TensorRT, by 0.009/min over profile 14. That gap is too small for a
confident preference.

**No configuration passed every relative quality check.** Profile 14
flagged 68 of 96 outputs across the three runtimes. Profile 2 had the
highest average unflagged rate, 2.308/min, with 62 flags. Keep the default
unchanged. The screen compares each output against just two serial samples
of the same case in the same session. Stochastic variation, topology defects
in the controls, and fresh baselines after a restart can all affect the
count. A flag alone cannot establish the scheduler caused degradation.

## Matched samples

Each row has 32 outputs per runtime. The three runtime columns and mean
unflagged column use outputs per minute. Flags are counts across 96
outputs. Depth counts outstanding client jobs, including retrieval. Cap
is images per inference group. Overlap means the dispatcher may refill a
lane before its previous exports finish.

| ID | Depth | Cap | Streams | Grouping | Overlap | Writers | PyTorch | ONNX | TensorRT | Flags | Mean unflagged |
|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 16 | 1 | fixed | no | 1 | 5.781 | 5.593 | 5.532 | 62 | 1.999 |
| 2 | 1 | 16 | 2 | fixed | yes | 2 | 6.781 | 6.446 | 6.256 | 62 | 2.308 |
| 3 | 1 | 8 | 2 | adaptive | no | 2 | 5.382 | 5.362 | 4.499 | 66 | 1.607 |
| 4 | 2 | 4 | 1 | adaptive | yes | 2 | 6.689 | 6.452 | 6.116 | 75 | 1.414 |
| 5 | 1 | 8 | 1 | adaptive | yes | 1 | 6.305 | 6.253 | 6.401 | 68 | 1.840 |
| 6 | 1 | 8 | 2 | fixed | no | 1 | 6.085 | 5.998 | 6.144 | 75 | 1.327 |
| 7 | 2 | 8 | 2 | fixed | yes | 1 | 6.689 | 6.267 | 6.689 | 75 | 1.415 |
| 8 | 2 | 4 | 2 | fixed | no | 2 | 6.907 | 6.929 | 6.772 | 69 | 1.929 |
| 9 | 2 | 8 | 1 | fixed | no | 2 | 6.449 | 6.675 | 6.409 | 76 | 1.367 |
| 10 | 2 | 4 | 1 | fixed | yes | 1 | 6.788 | 6.929 | 6.477 | 65 | 2.170 |
| 11 | 1 | 4 | 1 | adaptive | no | 2 | 6.036 | 5.871 | 5.761 | 70 | 1.608 |
| 12 | 1 | 4 | 2 | fixed | yes | 2 | 6.637 | 6.824 | 6.139 | 73 | 1.543 |
| 13 | 2 | 8 | 1 | adaptive | no | 1 | 6.331 | 6.382 | 5.570 | 72 | 1.540 |
| 14 | 2 | 8 | 2 | adaptive | yes | 2 | 7.231 | 7.174 | 6.942 | 68 | 2.090 |
| 15 | 1 | 8 | 1 | fixed | yes | 2 | 6.614 | 6.893 | 6.305 | 77 | 1.322 |
| 16 | 2 | 4 | 2 | adaptive | no | 1 | 6.957 | 5.933 | 6.651 | 65 | 2.111 |
| 17 | 1 | 4 | 1 | fixed | no | 1 | 6.050 | 6.005 | 5.914 | 79 | 1.059 |
| 18 | 1 | 4 | 2 | adaptive | yes | 1 | 6.699 | 6.852 | 6.951 | 65 | 2.200 |

## Evidence and limits

Five Secure RunPod sessions on 2026-12-21 UTC reported NVIDIA A100-SXM4-80GB.
The three initial sessions ran in parallel. Two additional sessions completed
the truncated ONNX and TensorRT grids, each with fresh controls. The hourly
quote was USD 2.19 per card. Observed account balance decrease was USD 13.46199,
excluding any separate storage bill. Two refused placements created no pods.
All sessions ended and the provider reported zero running pods and zero burn.

The first eight serial outputs per session and three extra repeat windows
bring the total to 1,864 graded outputs including 1,728 matched samples.
Warm-ups are excluded. All jobs verified member hashes, input order, the
resident identity and GPU. Model settings were seed 42, 512 textures and
a target of 700 triangles. The compiled variants use the same fixed-shape
FP32 DINOv3 encoder graph, one image per encoder call. Downstream sampling
and decoding use PyTorch in all variants.

* All three runtimes showed overlapping sampling periods on distinct streams
  in 17 outer jobs apiece. Timings include host work. Concurrent kernel
  occupancy was not profiled.
* Adaptive mode coalesced a timed replay of independent image requests
  within each outer job. The sampled windows showed variable group sizes
  in 16 PyTorch, 16 ONNX and 15 TensorRT jobs. Cross-client coalescing is
  outside this experiment.
* Export and sampling periods overlapped in 20 PyTorch, 25 ONNX and 25
  TensorRT jobs. No two CPU writer intervals overlapped in the sampled
  traces. The native GPU converter is serialized. No speedup can be
  attributed to a second CPU writer from this evidence.
* Repeating profile 14 on PyTorch delivered 7.019/min. The supplemental
  sessions repeated their fastest local profile, 18, at 6.857/min on ONNX
  and 6.888/min on TensorRT. Repeats are excluded from the matched table.

[Design and reproduction](../../../tools/throughput/GRID.md) Â·
[Aggregate measurements](summary.json) Â· [PyTorch](torch.json) Â·
[ONNX](onnx.json) and [continuation](onnx-continued.json) Â·
[TensorRT](trt.json) and [continuation](trt-continued.json)

The two width-16 anchors and the 16 pairwise samples are a bounded search.
The configurations change several factors together. These observations
cannot establish a global optimum or isolate individual causal effects.
Use offset 15 for the ONNX continuation and 11 for TensorRT.

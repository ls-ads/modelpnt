# TRELLIS.2 runtime quality on RunPod

[Queue depth, tensor batching and quality on an A40](throughput.md)

Measured 2026-12-20 UTC, using [modelpnt 7a056ca](https://github.com/ls-ads/modelpnt/tree/7a056caed6a2809a995f8cd9d57958cda0415a7a).
See [reproduction commands](../../tools/trellis_accel/README.md#measure-generated-meshes)
and [evaluation definitions](../../tools/eval3d/README.md).

[Startup timings](startup.json) describe three separate sessions, one per
configuration. Different GPUs, placements, transfers and installation paths
make this an observational comparison. [Quality measurements](quality.json)
come from a single 24 GB Secure RTX A5000. The prebuilt image reached readiness
in 414 s. RunPod quoted USD 0.27 per hour with a one-hour limit. The observed
balance decrease was USD 0.08802. This excludes any separate storage charges.

One warm-up job tested feature parity and timed the image encoder 15 times.
The other 16 jobs used the selected encoder's features in the same PyTorch
pipeline. Results below are medians. The surface F score compares the output
to the original object. Worker time includes export, validation and previews.

| Encoder | Jobs | Encoder ms | Worker s | F at 2% | Mean silhouette IoU, median across jobs | Open meshes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch | 8 | 79.19 | 23.35 | 0.245 | 0.636 | 6 |
| ONNX Runtime CUDA | 4 | 50.42 | 23.21 | 0.238 | 0.608 | 3 |
| TensorRT FP32 | 4 | 74.19 | 23.37 | 0.264 | 0.702 | 3 |

![Overlap of reconstructed and reference silhouettes, with each PyTorch repeat](overlap.png)

The four cases cannot establish a general quality ranking. The median
fixed-axis F score against the first PyTorch mesh for each object was 0.961
for the repeat, 0.938 for ONNX and 0.855 for TensorRT. Similarity to a prior
mesh is distinct from accuracy against the reference. Twelve exports had
open edges and all 16 had multiple components after exact welding. Every
export contained a decoded color map. Nine had at least one collapsed UV
triangle. Material likeness and collision suitability remain untested.
These results support keeping the original encoder as the default.

[Wider batches and queue depth across three runtimes](saturation.md)

[Matched A100 SXM scheduling grid](grid/README.md)

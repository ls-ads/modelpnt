# Queue depth and tensor batching on one A40

**Two outstanding four-image jobs delivered 3.11 GLBs/min, 2.87× the serial rate.
Six of the eight outputs failed the relative quality screen.** Keep the current
default. Four outstanding single-image jobs merit a larger repeatability trial.
They delivered the most unflagged outputs per minute among the alternatives.

[Reproduce the pilot](../../tools/throughput/README.md) · [Per-job timings and per-mesh scores](throughput.json)

2026-12-21 UTC. One Secure RunPod NVIDIA A40, 48 GB, resident TRELLIS.2
512, PyTorch 2.6.0 cu124, SSH file transfer, one execution slot. Preparation
from request to ready took 392 seconds. One unscored warm-up preceded 40
measured jobs. The hourly quote was USD 0.59 with a 90-minute limit and a
USD 0.89 cap. The provider balance fell by USD 0.37534 over the observation
window. This is an account observation and excludes separate storage costs.

| Outstanding jobs | Images per job | Delivered/min | Worker/min | Median job s | Median F | Median IoU | Flagged / 8 | Unflagged/min |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1.08 | 2.81 | 53.1 | .236 | .679 | control | — |
| 2 | 1 | 1.91 | 3.30 | 65.9 | .241 | .685 | 5 | .72 |
| 4 | 1 | 2.03 | 3.08 | 94.8 | .247 | .681 | 3 | 1.27 |
| 1 | 2 | 1.87 | 3.26 | 59.9 | .237 | .712 | 5 | .70 |
| 1 | 4 | 2.15 | 3.18 | 111.6 | .232 | .705 | 6 | .54 |
| 2 | 2 | 2.65 | 3.38 | 83.0 | .233 | .710 | 5 | .99 |
| 4 | 2 | 2.75 | 3.36 | 101.1 | .232 | .713 | 6 | .69 |
| 2 | 4 | 3.11 | 3.77 | 114.3 | .240 | .707 | 6 | .78 |

The client bounds outstanding submissions through collection. The supervisor
serializes jobs. At depth four, single-image jobs reached queue position two,
and two-image jobs reached position three. The client can overlap transfers
with sampling. Delivered rate includes submission, waiting, transfer and local
receipt checks. Worker rate uses the sum of active sampling, export, validation
and archive times. The cost of offline scoring is excluded. The fastest cell
had a peak PyTorch allocation of 4.38 GiB. This excludes driver and external
library allocations and cannot establish minimum device memory.

Each cell processed round, ring, steps and table twice in that order. The
first cell defines the comparison envelope. All 64 GLBs passed structural
validation. Six of eight had open boundaries in **every** cell, including the
control. At the fastest setting both rings passed, both round objects showed
color drift, both stair outputs lost matched surface, and both tables showed
additional boundary and nonmanifold edges. Aggregate scores hide these changes.

The queue-only cells also varied. This design cannot isolate the effect of
batching from stochastic sampling, export variability, warm caches or fixed
execution order. There were no failed jobs or automatic retries. This small
grid measures finite runs, including fill and drain. Four jobs of four images
would require at least 16 inputs. Sustained saturation and higher widths remain
untested. ONNX Runtime and TensorRT were tested separately as single-image
[encoder variants](README.md). Their concurrency behavior remains unmeasured.

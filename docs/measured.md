# Measured: Qwen4-35B-A3B on one RTX 5090 (Runpod, EUR-NO-1)

These runs were recorded on December 10, 2026 with GuideLLM 0.9.0: one 90-second run per point, synthetic prompts, seed 42, temperature 0, reasoning off. `modelpnt benchmark import` reproduces these rows from the original reports. The built-in generator counts prompt tokens as the server does, chat template included, so its prompts run a few tokens shorter than GuideLLM's for the same profile.

| Runtime | Workload | Streams | TTFT p50 | TTFT p95 | End-to-end p95 | Output tok/s | Completed / errors / incomplete |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| qwengine | Short (256 / 128) | 1 | 180 ms | 213 ms | 0.56 s | 251 | 185 / 0 / 1 |
| qwengine | Coding (4,096 / 256) | 1 | 539 ms | 757 ms | 1.33 s | 211 | 81 / 0 / 1 |
| qwengine | Document (16,384 / 256) | 1 | 1.59 s | 1.65 s | 2.33 s | 101 | 43 / 0 / 1 |
| qwengine | Concurrency (4,096 / 256) | 2 | 1.01 s | 1.18 s | 1.88 s | 302 | 115 / 0 / 2 |
| qwengine | Concurrency (4,096 / 256) | 8 | 5.64 s | 6.30 s | 6.86 s | 304 | 116 / 0 / 8 |
| vLLM | Short (256 / 128) | 1 | 403 ms | 430 ms | 10.97 s | 11.8 | 9 / 0 / 1 |
| vLLM | Coding (4,096 / 256) | 1 | 759 ms | 837 ms | 25.42 s | 8.5 | 3 / 0 / 1 |

qwengine serves text with a 32,768-token context and the DFlash2 drafter. The vLLM runtime serves text and up to two images with an 8,192-token context and eager execution. [The recipe](../recipes/qwen4-35b-a3b/README.md) describes both runtimes.

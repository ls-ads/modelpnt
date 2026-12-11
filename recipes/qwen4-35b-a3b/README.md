# qwen4-35b-a3b recipe

Two sibling runtimes for the pinned satellitedown Qwen4-35B-A3B NVFP4 Abliterated v3 checkpoint, sharing one model cache on a persistent volume:

| Runtime | Tested configuration |
| --- | --- |
| `qwengine` | Text, 32,768 combined tokens, one active request with a FIFO queue, DFlash2 drafter |
| `vllm` | Text and images, 8,192 combined tokens, one active sequence, eager execution, two images per prompt |

`recipe.ini` pins the tested image digests. `Dockerfile` builds qwengine from a pinned source commit; `Dockerfile.vllm` layers the pinned vLLM image with the shared cache scripts. Build them with the *Recipe images* workflow (manual dispatch).

Images built from this folder also write engine output to `/var/log/modelpnt/engine.log`, which `modelpnt logs` reads. The digests in `recipe.ini` predate that and only log to the Runpod console; rebuild and update the digests to get `logs`.

Measured performance and limits for both runtimes are in the main README.

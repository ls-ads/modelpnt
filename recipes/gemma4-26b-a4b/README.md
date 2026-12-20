# Gemma 4 26B A4B · AWQ

One RTX 5090, the cyankiwi instruction checkpoint, FP8 KV cache and a 96,000-token context target. This vLLM image serves the alias `gemma4-26b-a4b` on loopback port 8004. Use the modelpnt tunnel. The startup script downloads the pinned model and its own chat template to the mounted volume, then disables network access for Hugging Face loading. The engine uses the Gemma 4 reasoning and tool parsers.

The original experiment used a serverless image and counted streamed chunks. This packaged deployment uses a private Pod. Validate the context, driver, memory headroom and tool responses on your hardware. No throughput guarantee is implied. Consult the [planning guide](../../docs/first-run.md) before allocating a GPU.

## RunPod validation, 17 December 2026

A private RTX 5090 Pod in EUR-NO-1 ran the pinned vLLM 0.25.0 image on driver 595.112.07. The older Gemma launch image failed to map the checkpoint's expert weights. Use the digest in `recipe.ini`. Even with cached weights and a manual prefetch of the shards during startup, readiness took about 29 minutes. Allow time for startup and teardown within your budget. Set and verify a provider stop time before benchmarking, then terminate the Pod and remove any temporary volume when done.

With thinking disabled and temperature zero, the 45-second short profile completed 59 requests at 167.82 output tokens/s. One request was still in flight at cutoff. modelpnt counted endpoint-reported tokens. The coding and document profiles and a 1/2/4/8-stream sweep also used synthetic text. These profiles measure streaming throughput. Answer quality and full-context accuracy remain untested. A separate `modelpnt smoke` check passed authentication, model discovery, streaming and a synthetic tool call.

Rebuild through Recipe images with recipe `gemma4-26b-a4b`, Dockerfile `Dockerfile` and tag `vllm`. Pin the resulting digest in recipe.ini and keep the checkpoint revision in start.sh and recipe.ini identical.

[Checkpoint and terms](https://huggingface.co/cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit) · [vLLM Gemma 4 guide](https://docs.vllm.ai/projects/recipes/en/latest/Google/Gemma4.html)

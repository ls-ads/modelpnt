# Gemma 4 26B A4B · AWQ

One RTX 5090, the cyankiwi instruction checkpoint, FP8 KV cache and a 96,000-token context target. This vLLM image serves the alias `gemma4-26b-a4b` on loopback port 8004. Use the Modelpnt tunnel. The startup script downloads the pinned model and its own chat template to the mounted volume, then disables network access for Hugging Face loading. The engine uses the Gemma 4 reasoning and tool parsers.

The original experiment used a serverless image and counted streamed chunks. This packaged deployment uses a private Pod. Validate the context, driver, memory headroom and tool responses on your hardware. No throughput guarantee is implied. Consult the [planning guide](../../docs/first-run.md) before allocating a GPU.

Rebuild through Recipe images with recipe `gemma4-26b-a4b`, Dockerfile `Dockerfile` and tag `vllm`. Pin the resulting digest in recipe.ini and keep the checkpoint revision in start.sh and recipe.ini identical.

[Checkpoint and terms](https://huggingface.co/cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit) · [vLLM Gemma 4 guide](https://docs.vllm.ai/projects/recipes/en/latest/Google/Gemma4.html)

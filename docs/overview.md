# modelpnt in more detail

It is a sibling of [gridpnt](https://github.com/ls-ads/gridpnt), [storypnt](https://github.com/ls-ads/storypnt) and [filepnt](https://github.com/ls-ads/filepnt): one Rust binary, a SQLite ledger, a keyboard terminal viewer, and an MCP server an agent harness can drive. Whatever you or an agent does is recorded, and the viewer shows it as it happens.

> **Status: early, no release yet.** Runpod is the first provider. The first recipe is Qwen4-35B-A3B NVFP4 on an RTX 5090, migrated from the [Runpod Qwen4 project](https://github.com/ls-ads/runpod-qwen4-35b-a3b-nvfp4-abliterated). Hyperscalers come next, behind the same interface.

## What it does

- **Deploys a pinned recipe.** A recipe pins the checkpoint revision, each runtime's container image by digest, the GPU and the storage.
- **Manages the lifecycle.** `deploy`, `adopt`, `status`, `start`, `stop`, `restart`, `switch` (change runtime in place) and `terminate`. `fanout` searches several regions at once for capacity, keeps the best allocation and cleans up the rest.
- **Keeps the endpoint private.** `tunnel` forwards a loopback port over SSH. The SSH host key is pinned from the provider's authenticated API before the first connection, and the inference port is never published.
- **Shows status and logs.** `status`, `diagnose` (GPU, driver, memory, volume) and `logs`.
- **Checks the endpoint.** `wait` and `smoke` test authentication, model discovery, streaming and tool calls. On vision runtimes they also send images and check the image limit.
- **Benchmarks, built in.** `bench run` drives the endpoint itself: seeded synthetic prompts calibrated to the endpoint's own token count, synchronous or concurrent streams over a fixed window, and a report with every request. Nothing else to install. `bench import` reads those reports and older GuideLLM 0.9 ones. Each summary records TTFT, latency, throughput, error counts and **compute cost per million output tokens**.
- **Shares configurations.** A configuration is a short text file: recipe, runtime, image digest, engine settings, compute shape, and a section per provider. Its ID is the hash of its content, so every change is a new version and the same file always deploys the same thing. It never holds a secret, so you can commit it or send it.
- **Runs experiments.** An experiment lists variants of a configuration. `experiment run` applies each one to the same deployment, measures its cold start, smoke-tests it, benchmarks it, and ranks the variants by cost, latency, throughput or cold start within limits you set. The experiment's text, version and results stay in the ledger, and `experiment rerun N` repeats a run exactly.
- **Connects your tools.** `install mcp-claude-code` registers modelpnt with Claude Code; `install` prints the setup for OpenCode, filepnt, storypnt, OpenCode over MCP, or any OpenAI-compatible client. `install filepnt --run` refuses for now: it would need a file holding only the endpoint key, so run the printed command yourself.

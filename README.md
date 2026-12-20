# <img src="docs/icon.svg" width="36" height="36" alt=""> modelpnt

A model hosting adapter for people and MCP agents. Deploy private endpoints and compare latency, throughput and cost.

**Built for humans and agents.** Watch deployment events and spending in the live ledger. Check the plan before allocating a GPU. The goal is any model on any provider. Check the recipe list and provider guides for current support.

**Open by default.** datapnt lets agents act while you monitor the work. Restrict permissions, private content and spending as needed. Paid operations can be enabled by default on tools that support them. For MCP deployments, configure a provider stop time before starting. Use `modelpnt budget` to inspect the optional compute reservation limit. Storage and provider billing remain separate. Content protections and required confirmations still apply.

**One Rust stack.** We aim to reach every operating system and architecture, including the web through WebAssembly. See the [release assets](https://github.com/ls-ads/modelpnt/releases) for current builds.

Status: alpha. The [v0.1.0-alpha release](https://github.com/ls-ads/modelpnt/releases/tag/v0.1.0-alpha) is rebuilt on every passing change.

Part of [datapnt](https://datapnt.com/tools/), with [gridpnt](https://github.com/ls-ads/gridpnt), [specpnt](https://github.com/ls-ads/specpnt), [filepnt](https://github.com/ls-ads/filepnt), [webpnt](https://github.com/ls-ads/webpnt), [storypnt](https://github.com/ls-ads/storypnt).

![modelpnt's viewer on its Benchmarks view: seven runs of one deployment with time to first token, output tokens a second and cost per million output tokens, and the selected run in full below](docs/images/modelpnt.svg)

## What it does

- Deploys a pinned recipe (checkpoint, image digest, GPU, storage) and manages its lifecycle: `deploy`, `start`, `stop`, `switch`, `terminate`, and `fanout` to search regions for capacity.
- Keeps the endpoint private: `tunnel` forwards a loopback port over SSH, with the host key pinned from the provider's API.
- Checks and benchmarks it: `wait`, `smoke`, and a built-in `benchmark run` that records latency, throughput and compute cost per million output tokens.
- Shares serving setups as content-addressed presets, and ranks variants with `experiment run`.
- Records everything you or an agent does in a SQLite ledger, shown live in the viewer.

## Install

Download the alpha for your system from the [v0.1.0-alpha release](https://github.com/ls-ads/modelpnt/releases/tag/v0.1.0-alpha). It is rebuilt on every passing change, so expect breaking changes. Or build it:

```sh
cargo install --git https://github.com/ls-ads/modelpnt
```

See [Install](docs/install.md).

## Quick start

```sh
modelpnt secret set RUNPOD_API_KEY            # into the OS credential store
modelpnt secret set QW_API_KEY                # the endpoint's key, 32+ characters
modelpnt config set runpod --key-store RUNPOD_API_KEY --data-center EUR-NO-1 --ssh-key ~/.ssh/id_ed25519
modelpnt deploy                               # the plan: what it would create and its price
modelpnt deploy --yes                         # billed from allocation
modelpnt tunnel open                          # leave open
modelpnt wait --timeout-s 1800 && modelpnt smoke
modelpnt benchmark run --profile short --yes
modelpnt stop                                 # keeps the volume and its model cache
```

Run `modelpnt` alone for the viewer. [Getting started](docs/getting-started.md) covers volumes, config, env files and output.

## Providers

Runpod is the first provider. Google Cloud Compute Engine GPU VMs work behind the same commands with `--provider google`; see [Google Cloud](docs/google-cloud.md). [Warm caches](docs/warm-caches.md) fill a volume in advance so a Pod starts warm.

## Measured

Qwen4-35B-A3B on one RTX 5090 (Runpod, EUR-NO-1), one stream, December 2026:

| Runtime | Workload | TTFT p50 | Output tok/s |
| --- | --- | ---: | ---: |
| qwengine | Short (256 / 128) | 180 ms | 251 |
| qwengine | Coding (4,096 / 256) | 539 ms | 211 |
| vLLM | Short (256 / 128) | 403 ms | 11.8 |

Full tables and method: [Measured](docs/measured.md).

## For agents

```sh
modelpnt install mcp-claude-code   # once per machine
modelpnt install mcp-claude-code --allow-content   # the same, able to read content
```

That registers the MCP server with Claude Code for you, so it works from any session, in any project. `--print` shows the `claude mcp add` line and changes nothing.

From the start an agent holds these powers:

- lifecycle: start, stop, restart and switch.
- deploy: deploy, fanout, terminate and volumes. This spends money; each spend needs `confirm: true`.
- bench: benchmarks and experiments.

modelpnt has no spending budget yet, so nothing caps what an agent spends; `modelpnt config set runpod --stop-at ...` stops each Pod at a set time. Deny spending with `--deny-spend` (or `--deny-lifecycle`, `--deny-deploy`, `--deny-bench`) at launch, or `modelpnt config set ledger --deny spend`.

- content: engine logs and the text the person wrote. Off until granted with `--allow-content` and `modelpnt config set ledger --allow content` at a terminal.

The command line and the MCP server offer the same operations. See [For agents](docs/agents.md).

## Security and privacy

Secrets live in the OS credential store and never reach output, the ledger, a configuration or a log. The endpoint is reachable only through your SSH tunnel and refuses requests without its key. Programs modelpnt starts get no provider key. An agent may spend from the start, and with no budget in modelpnt there is no ceiling on what it spends until the person denies spending; it reads content only when granted. On Windows, files beside the ledger take its folder's permissions. See [SECURITY.md](SECURITY.md).

## Documentation

- [Install](docs/install.md)
- [modelpnt in more detail](docs/overview.md)
- [Getting started](docs/getting-started.md)
- [Google Cloud](docs/google-cloud.md)
- [Shared CPU build and GPU job queue](docs/gpu-queue.md) covers Cloud Build, Cloud Run L4, personal Colab and RunPod monitoring.
- [Warm caches](docs/warm-caches.md)
- [Presets and experiments](docs/presets-and-experiments.md)
- [Tool-use quality](docs/tool-use-quality.md)
- [Cold starts](docs/cold-starts.md)
- [For agents](docs/agents.md)
- [Measured](docs/measured.md)

## Licence

GPL-3.0-only.

## Compare performance and output quality

Check static exports from any generator with the [mesh evaluator](tools/eval3d/README.md).
The [TRELLIS example](tools/trellis_accel/README.md#measure-generated-meshes) compares three encoder backends.

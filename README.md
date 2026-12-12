# modelpnt

modelpnt runs open-weight models on GPUs you rent. It reaches them privately and measures them until it finds the cheapest, fastest way to serve them. It works from your terminal and for your AI agent.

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
- **Connects your tools.** `install` prints the setup for OpenCode, filepnt, storypnt, Claude Code or OpenCode over MCP, or any OpenAI-compatible client. `install filepnt --run` refuses for now: it would need a file holding only the endpoint key, so run the printed command yourself.

## Quick start

```sh
cargo install --path .

# Secrets go in the OS credential store (Windows Credential Manager, macOS
# Keychain, Secret Service on Linux). Typed without echo, or piped in:
modelpnt secret set RUNPOD_API_KEY
modelpnt secret set QW_API_KEY               # a URL-safe token, 32+ characters
modelpnt secret list                         # where each comes from; never values

# Machine setup: where each key is, defaults, the tunnel port. Never the keys.
modelpnt config set runpod --key-store RUNPOD_API_KEY --data-center EUR-NO-1 --ssh-key ~/.ssh/id_ed25519
modelpnt config set endpoint --key-command "op read op://private/qwen/key"   # or --key-env, --key-store
modelpnt config check                         # every key readable, every file there

# An existing .env from the Runpod Qwen4 project still works and wins over config.
# `modelpnt secret import` moves its keys into the store; then delete them there.
modelpnt --env-file ~/path/to/.env status     # name it with --env-file on each command

modelpnt recipe list
modelpnt volume add --data-center EUR-NO-1 --yes  # once; then `config set runpod --volume-id ID`
modelpnt volume remove VOLUME_ID --yes           # when done: a volume bills monthly until deleted
modelpnt deploy                               # what it would create: preset and who made it, GPU, price
modelpnt deploy --yes                         # billed from allocation; or: modelpnt adopt qwen4 --resource-id POD_ID
modelpnt                                      # the viewer, in another terminal
modelpnt tunnel open                          # leave open
modelpnt wait --timeout-s 1800 && modelpnt smoke
modelpnt benchmark run --profile short --yes
modelpnt benchmark run --profile tools --yes  # tool-use score on a fixed task set, beside throughput
modelpnt stop                                 # keeps the volume and its model cache
modelpnt status                               # what the ledger knows, without asking the provider
modelpnt check                                # the ledger, config and recipes; exit 1 on any problem
modelpnt deployment show                      # the provider's current state and cost
```

Commands name the deployment after the verb (`modelpnt stop qwen4`); it defaults to `qwen4`. `--db` and `MODELPNT_HOME` move the ledger.

Output is plain text with times in UTC. `--json` prints instead exactly what the matching MCP tool returns. Exit codes are 0 on success, 1 on failure and 2 on a usage error; when ssh or OpenCode fails, the error names it and its code.

## Google Cloud

modelpnt can also deploy to a Compute Engine GPU VM. The VM runs the recipe's image under Docker from a Deep Learning VM image, with a persistent disk as its model cache, and the tunnel and everything after it work as on Runpod.

```sh
modelpnt config set google --project my-project --data-center us-central1-a \
  --machine-type g2-standard-8 --accelerator nvidia-l4 \
  --key-command "gcloud auth print-access-token"
modelpnt volume add --provider google --yes      # a persistent disk; put its ZONE/NAME in config with --volume-id
modelpnt deploy --provider google                # the plan; add --yes to create it
```

The access token comes only from that command, never from the environment or an env file: it is fetched at the start of a run and again before it expires, and never stored. The VM's environment, the endpoint key included, is kept in its instance metadata, which anyone who can view instances in the project can read: use a project only you control. Google gives no GPU stock signal, so fanout learns of a stockout only by trying, and modelpnt fills caches in advance on Runpod only. The VM's price is not in Compute Engine's API: set your own hourly figure with `GOOGLE_USD_PER_HR` in your settings, and the ledger records it, the plan shows it, and `instance list` marks it as yours. Once `GOOGLE_PROJECT` is set, `instance list` and `volume list` show Google's VMs and disks beside Runpod's.

## Warm caches

A Pod downloads the model into its network volume the first time, which takes a while. A cache fills that volume in advance, on a CPU Pod running the recipe's own download, so a Pod in that data center starts warm. Fanout tries data centers with a cache first and reuses their volume.

```sh
modelpnt cache plan --data-center EU-RO-1        # the volume's monthly cost and the one-off fill; spends nothing
modelpnt cache add --data-center EU-RO-1 --yes   # make and fill it; the CPU Pod is terminated when done
modelpnt cache list                              # each cache and what it costs a month
modelpnt cache remove EU-RO-1 --yes              # delete the volume
```

A cache volume bills every month until you remove it; `status` lists them so they are not forgotten.

If a fill fails, modelpnt reads the end of its output before ending the CPU Pod, removes from it every key and token value it knows and every value the fill was given (also in base64, hex, URL-encoded, JSON-escaped and line-wrapped form) and anything shaped like a token (`hf_`, `rpa_`, GitHub's, `sk-`, Bearer, Basic, a URL's password), and saves it in the `cache-fills` folder beside the ledger. On Linux and macOS only you can read it; on Windows it takes the folder's permissions, so with `--db` in a shared folder others who can read the folder can read it. [SECURITY.md](SECURITY.md) lists the limits. The command line shows the reason, the last lines and the file's path; an agent and the ledger's events get only a one-word reason. `cache remove` deletes that data center's saved output.

Before it creates a Pod or a volume, modelpnt lists the account to check the new name is unused, so one found by that name later, after an answer was lost, is known to be its own. If the provider cannot be listed, nothing is created.

## Presets and experiments

A preset is a saved serving setup: canonical text whose ID is the start of its SHA-256, the same on any machine.

```sh
modelpnt preset add --label kv4 --set QW_KV=k8v4      # prints the content ID
modelpnt preset show kv4 > kv4.ini                    # share it
modelpnt preset add --file kv4.ini                    # same text, same ID
modelpnt deploy --preset kv4 --yes                    # deploy it exactly

modelpnt experiment plan examples/qwen4-kv-sweep.ini  # what each variant would run, without spending
modelpnt experiment run  examples/qwen4-kv-sweep.ini --yes
modelpnt experiment show 1                            # ranking and every benchmark row
```

Provider-specific settings sit in `[provider.NAME]` sections of a preset. The engine, compute and image stay the same when you move it, so the file is portable.

## Tool-use quality

`benchmark run --profile tools` sends a small fixed set of tool-calling tasks, each once at temperature 0, and checks each answer the same way every time. The share passed is recorded as `quality` beside latency and throughput, with the task set's version (`modelpnt-tools/1`). The score is modelpnt's own measure, not a published benchmark: compare scores only between rows on the same task set. A change to any task makes a new version.

## Cold starts

Every lifecycle action records when it was requested, and `wait` and experiments record when the endpoint answered.

- The model is downloaded and verified once onto a persistent volume. Warm starts check sizes instead of rehashing.
- `stop` keeps the Pod and its volume, so `start` reuses the cache.
- An experiment switches variants by replacing the container on the same Pod, so the cache stays warm and each variant's start time is measured the same way.
- `fanout` reuses your cache volume wherever it fits.

## For agents

```sh
modelpnt mcp                                  # reading, tunnel, wait, smoke, presets, plans
modelpnt mcp --allow-lifecycle --allow-bench  # + start/stop/switch, benchmarks, experiments
modelpnt mcp --allow-deploy                   # + deploy, fanout, terminate, volume add (spends money)
modelpnt mcp --allow-content                  # + engine logs and the labels and text you wrote
modelpnt install mcp-claude-code              # prints the registration command
modelpnt install mcp-claude-code --allow bench  # ... with the flag, and the allowance to give
modelpnt install mcp-claude-code --with-env-file  # names your keys file in its launch (terminal only)
modelpnt tools                                # every operation and the power it needs
```

The printed launch names no keys file: an agent host's config is often
readable by its agents. The server then finds the provider key in the
credential store (`modelpnt secret set RUNPOD_API_KEY`) or through a key
command (`modelpnt config set runpod --key-command ...`), and `install` says
so when neither is set up. `--with-env-file`, at a terminal, names the file
instead and says what that puts in the host's config.

Every tool is always listed. A call without its power is refused with the
flag that grants it, and arguments outside a tool's schema are refused rather
than adjusted.

A power takes two halves: the launch flag, and an allowance for the ledger in
your per-user config. You give the allowance in a terminal, where it asks you
to type the ledger's full path, so no agent or project file can do it for you:

```sh
modelpnt config set ledger --allow lifecycle,bench
```

Without the allowance, `modelpnt mcp --allow-bench` refuses to start and says
what is missing. Give an agent the MCP server, not a shell: the CLI is you and
is not gated.

## Security and privacy

See [SECURITY.md](SECURITY.md). In short: secrets never reach output, the ledger or configurations; the endpoint is reachable only through your SSH tunnel and refuses requests without its key; and agents get only the powers you grant when you start the server.

## Measured: Qwen4-35B-A3B on one RTX 5090 (Runpod, EUR-NO-1)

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

qwengine serves text with a 32,768-token context and the DFlash2 drafter. The vLLM runtime serves text and up to two images with an 8,192-token context and eager execution. [The recipe](recipes/qwen4-35b-a3b/README.md) describes both runtimes.

## License

GPL-3.0-only.

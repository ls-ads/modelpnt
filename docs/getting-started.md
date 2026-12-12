# Getting started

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

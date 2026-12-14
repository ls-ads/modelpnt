# For agents

```sh
modelpnt mcp                                  # reading, tunnel, wait, smoke, presets, plans
modelpnt mcp --allow-lifecycle --allow-bench  # + start/stop/switch, benchmarks, experiments
modelpnt mcp --allow-deploy                   # + deploy, fanout, terminate, volume add (spends money)
modelpnt mcp --allow-content                  # + engine logs and the labels and text you wrote
modelpnt install mcp-claude-code              # prints the registration command, once for every project
modelpnt install mcp-claude-code --scope project  # ... for one project instead
modelpnt install mcp-claude-code --allow bench  # ... with the flag, and the allowance to give
modelpnt install mcp-claude-code --with-env-file  # names your keys file in its launch (terminal only)
modelpnt tools                                # every operation and the power it needs
```

One registration serves every session: `install` registers the server for
you, not for a project (`claude mcp add --scope user`, or your own OpenCode
config), and its launch names no ledger. The server uses your own ledger
from the per-user data folder; `--db` given to `install` pins the launch to
another, and launches that already name one keep working. With nothing set
up yet, the server still starts and each tool says what to run.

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

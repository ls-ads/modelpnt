# For agents

For shared CPU builds, Cloud Run tasks and personal Colab runtimes, see [queue coordination](gpu-queue.md).

```sh
modelpnt mcp                                  # every power but content: lifecycle, deploy, bench
modelpnt mcp --deny-spend                     # - start/stop/switch, deploy, benchmarks (all spending)
modelpnt mcp --deny-deploy                    # - deploy, fanout, terminate, volume add only
modelpnt mcp --allow-content                  # + engine logs and the labels and text you wrote
modelpnt install mcp-claude-code              # registers with Claude Code, once per machine
modelpnt install mcp-claude-code --print      # shows that `claude mcp add` line and changes nothing
modelpnt install mcp-claude-code --scope project  # ... for one project instead
modelpnt install mcp-claude-code --allow-content  # ... with the flag; prints the allowance to give
modelpnt install mcp-claude-code --deny-spend     # ... launch flags as `modelpnt mcp` spells them
modelpnt install mcp-claude-code --replace        # ... replacing a different registration
modelpnt install mcp-claude-code --with-env-file  # names your keys file in its launch (terminal only)
modelpnt tools                                # every operation and the power it needs
```

`install` performs exactly its one line and nothing else: it sets no
allowance and writes no modelpnt config. It reads what is registered from
Claude Code's own files. If modelpnt is already registered the same way, it
says so and changes nothing; if a different registration is there it shows
both and stops unless you pass `--replace`; a registration for this folder
that takes precedence is named and left alone. Without `claude` on PATH it
prints the line for you to run. The output is the lines to paste, each on
its own, with everything else after `#`; `--json` gives `target`, `scope`,
`line`, `command`, `allowance`, `status`, `existing` and `said`.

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
line that turns it on, and arguments outside a tool's schema are refused
rather than adjusted. The server's instructions say which powers are on.

Lifecycle, deploy and bench are on by default: an agent may start, stop,
deploy and benchmark. Each spend still needs `confirm: true`, which the agent can supply.
Set a provider stop time within 24 hours for MCP deployments and starts.
Use [MCP spending](index.md#mcp-spending) to set a persistent compute allowance.
With that allowance enabled, MCP rejects unpriced Cloud Build, Cloud Run and Colab
executions. Cancel and release operations still require their usual permissions
and confirmation. To restrict agents at launch, use `--deny-...` or set a ledger policy.

```sh
modelpnt config set ledger --deny spend      # or lifecycle, deploy, bench
```

Narrowing needs nobody's confirmation; lifting a denial asks you to type the
ledger's full path at a terminal, and no launch flag lifts it. Content takes
two halves: `--allow-content` at launch, and an allowance for the ledger,
given the same way:

```sh
modelpnt config set ledger --allow content
```

A power withheld never stops the server: it starts, and says what is
missing. Give an agent the MCP server, not a shell: the CLI is you and
is not gated.

# For agents

```sh
modelpnt mcp                                  # every power but content: lifecycle, deploy, bench
modelpnt mcp --deny-spend                     # - start/stop/switch, deploy, benchmarks (all spending)
modelpnt mcp --deny-deploy                    # - deploy, fanout, terminate, volume add only
modelpnt mcp --allow-content                  # + engine logs and the labels and text you wrote
modelpnt install mcp-claude-code              # prints the registration command, once for every project
modelpnt install mcp-claude-code --scope project  # ... for one project instead
modelpnt install mcp-claude-code --allow content  # ... with the flag, and the allowance to give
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
line that turns it on, and arguments outside a tool's schema are refused
rather than adjusted. The server's instructions say which powers are on.

Lifecycle, deploy and bench are on by default: an agent may start, stop,
deploy and benchmark, and each spend still needs `confirm: true`. modelpnt
has no spending budget yet, so nothing caps what an agent spends;
`modelpnt config set runpod --stop-at ...` stops each Pod at a set time. You narrow
that at launch with `--deny-...`, or for a ledger in your per-user config:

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

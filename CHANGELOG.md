# Changelog

## Unreleased

- Added [offline 3D evaluation](tools/eval3d/README.md) and a
  [runtime matrix](tools/trellis_accel/README.md#measure-generated-meshes)
  with a PyTorch repeat and explicit ONNX and TensorRT FP32 selection.

### Added

- A `run-command` task on an exec host may name its Blender version
  (`--blender 5.3.0`, `blender: "5.3.0"`). The runner installs it on first
  use, checked against the SHA-256 in its own table, and puts it on `PATH`
  and in `BLENDER`. An unknown version is refused before anything is
  queued. The version used is recorded in `result.json` and `outputs.json`
  and shown by `show_task` and the pull. Without it the default stays
  4.5.18.
- `runner set NAME` (`set_runner`) moves an exec host modelpnt created onto
  this build's runner without creating it again; without `--yes`, the plan.
  The host switches at its next boot, after a power-off between tasks.

### Changed

- `install mcp-claude-code` registers the MCP server with Claude Code
  itself, performing exactly its `claude mcp add` line, with modelpnt named
  bare: identical registrations are left alone, different ones refused
  unless `--replace`. `--print` shows the line and changes nothing; `--run`
  is refused for the MCP targets and kept for filepnt only. Plain output is the lines to
  paste and `#` lines; `--json` has the family's one shape.
  Launch flags go on the install line as `modelpnt mcp` spells them
  (`--allow-content`, `--deny-spend`, ...); `--allow LIST` still works.
- Registering the MCP server (`install mcp-claude-code`, `mcp-opencode`)
  needs no deployment: it no longer fails when the default name is not
  deployed. `--run` reads existing registrations from Claude Code's own
  files instead of `claude mcp get`, which starts the server.
- Agents get every power but content by default: an MCP server may start,
  stop, deploy and benchmark with no flag or allowance, each spend still
  confirmed. `--deny-spend`, `--deny-lifecycle`, `--deny-deploy` and
  `--deny-bench` at launch, or `config set ledger --deny ...`, turn them
  off; lifting a ledger's denial needs the typed path at a terminal.
  Content still needs `--allow-content` and the ledger's allowance. A power
  withheld no longer stops the server: it starts and says what turns it on.
  `--allow-lifecycle`, `--allow-deploy` and `--allow-bench` are accepted and
  change nothing.
- `install mcp-claude-code` and `install mcp-opencode` register the MCP
  server once for you, for every session and project (`claude mcp add
  --scope user`, or your own OpenCode config), and the launch no longer
  names the ledger. `--scope project` gives the per-project form, `--db`
  given to `install` pins the launch to that ledger, and registrations that
  already name one keep working.
- Version 0.1.0-alpha, published as the one pre-release `v0.1.0-alpha` and
  rebuilt from `main` each time its checks pass. `modelpnt --version` names
  the commit and its date.
- `install mcp-claude-code` and `install mcp-opencode` no longer name your
  keys file in the server's launch: an agent host's config is often readable
  by the agents in it. The server finds the provider key in the credential
  store or through a key command, and `install` says how to set one up when
  neither is. `--with-env-file`, at a terminal only, prints the old form and
  says what it puts in the host's config. Configs that already pass
  `--env-file` keep working.
- `install filepnt` no longer names your keys file, and `install filepnt
  --run` refuses until modelpnt has a file holding only the endpoint key: run
  the printed command yourself with `QW_API_KEY` set.
- ssh, OpenCode and system utilities each get only the environment they
  need: ssh no provider key or endpoint key, OpenCode your environment less
  every key, with the endpoint key handed to it by name.
- A read whose answer is about another Pod writes nothing and says so. A
  start, stop or restart answered without the Pod reads it back, or records
  the status as asked and unconfirmed.
- A key command runs through the shell at its fixed path, never one found
  first on PATH.

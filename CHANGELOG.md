# Changelog

## Unreleased

### Changed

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

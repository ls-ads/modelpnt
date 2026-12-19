# modelpnt

## Before working

Requirements live in `spec/`, a separate private repository that is ignored by
this one and kept by specpnt. If `spec/` exists, run `specpnt overview` (or the
`overview` MCP tool) and read the documents in its read order, starting with
`spec/README.md`. If it does not exist, stop and ask — do not guess at
requirements.

## The spec

- The specpnt MCP is now registered for this repo; use it for all spec
  changes.
- Change the spec only through specpnt — the `specpnt` CLI, the specpnt MCP
  server, or the viewer — never by editing files in `spec/`: they are written
  from specpnt's database and hand edits are not read back.
- New requirements are `proposed`; only the owner accepts. Mark one `built`
  only with a note citing the test or record that proves it.
- specpnt commits each spec change itself. Push `spec/` only when Andrew asks.
- Adding a dependency requires a written justification in the spec's
  `dependencies` document first, written through specpnt.

## Rules

- Never copy text from `spec/` into this repository, commit messages, issues,
  or pull requests. Citing a requirement ID (e.g. `SAFE-001`) is fine.
- Commits are authored as `andrew@datapnt.com` (set in local git config for
  both this repo and `spec/`). Check `git config user.email` before the first
  commit in a fresh clone.
- Code is written to be read by a person: small modules, plain names, comments
  that explain why.
- Stage named files only; never `git add -A` or `git add .`.
- Never read, print, or commit a `.env` file. Settings come from the
  environment or `--env-file`; tests use throwaway values.
- Nothing secret goes into the ledger, a configuration, an event, a log line
  or an error message. Provider error bodies are reduced to a safe code.
- Agents and credentials stay on the person's machine; only heavy work goes
  to a remote host. modelpnt never installs or runs an agent CLI on a worker,
  Pod or VM, and never copies, syncs, tunnels or relays an API key, login or
  token to one. A local agent sends heavy commands (builds, renders, captures,
  model runs) to a host and gets outputs and logs back.

## Commands

- `cargo test` — all tests. `tests/cli.rs` runs the binary against a local
  stand-in for the Runpod API.
- `cargo fmt && cargo clippy --all-targets -- -D warnings` — must be clean
  before committing; CI enforces both on Linux, macOS, and Windows.
- `src/lib.rs` describes the module layout.

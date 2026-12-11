# modelpnt

## Before working

Requirements live in `spec/`, a separate private repository that is ignored by
this one. If `spec/` exists, read `spec/README.md` first and follow its read
order. If it does not exist, stop and ask — do not guess at requirements.

## Rules

- Never copy text from `spec/` into this repository, commit messages, issues,
  or pull requests. Citing a requirement ID (e.g. `SAFE-001`) is fine.
- Commits are authored as `andrew@datapnt.com` (set in local git config for
  both this repo and `spec/`). Check `git config user.email` before the first
  commit in a fresh clone.
- `spec/` is committed separately: `git -C spec ...`.
- Adding a dependency requires a written justification in the spec first.
- Code is written to be read by a person: small modules, plain names, comments
  that explain why.
- Stage named files only; never `git add -A` or `git add .`.
- Never read, print, or commit a `.env` file. Settings come from the
  environment or `--env-file`; tests use throwaway values.
- Nothing secret goes into the ledger, a configuration, an event, a log line
  or an error message. Provider error bodies are reduced to a safe code.

## Commands

- `cargo test` — all tests. `tests/cli.rs` runs the binary against a local
  stand-in for the Runpod API.
- `cargo fmt && cargo clippy --all-targets -- -D warnings` — must be clean
  before committing; CI enforces both on Linux, macOS, and Windows.
- `src/lib.rs` describes the module layout.

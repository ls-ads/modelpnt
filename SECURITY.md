# Security Policy

## Reporting a vulnerability

Please **do not open a public issue** for a security problem. Report it
privately by emailing `andrew@datapnt.com`, with the steps to reproduce it.

## Supported versions

Only the newest release gets security fixes.

## What modelpnt promises

- **Secrets live in the OS credential store.** `modelpnt secret set` keeps
  the provider key, the endpoint key and the Hugging Face token in Windows
  Credential Manager, the macOS Keychain or the Secret Service, encrypted with
  your login, instead of a text file that every tool in a project folder can
  read. The environment and `--env-file` still override the store, for CI.
  Agents cannot read or set secrets: the MCP server has no tool for them.
  modelpnt never prints them, never writes them to its
  ledger, and never puts them in a configuration, an event or an error.
  Provider error bodies, which can echo request values, are reduced to a
  short code.
- **A failed cache fill's output is stripped and kept for you only.** Before
  it is saved, every key and token value modelpnt knows and every value the
  fill was given are replaced with `[removed]`: as written, in base64, hex,
  URL-encoded and JSON-escaped form, and wrapped across lines. So is
  anything shaped like a token: `hf_…`, `rpa_…`, GitHub's `ghp_…`,
  `gho_…`, `ghu_…`, `ghs_…` and `github_pat_…`, `sk-…`, a Bearer token, a
  Basic authorization, and the password in a URL. A value under six
  characters is not searched for, since ordinary text would match it, and
  a secret in any other form (another encoding, split by other characters)
  is not recognised. The Pod keeps only the output's last 100 whole lines,
  so no secret arrives cut in half. The file is created new in the
  `cache-fills` folder beside the ledger, and `cache remove` deletes it. On
  Linux and macOS it is readable only by your user (mode 0600). On Windows
  it takes the folder's permissions: in your own data folder that is only
  you, but with `--db` in a shared folder anyone who can read that folder
  can read it. Events and
  agents get only a one-word reason, never the text or the file's path.
- **Creates check the account first.** Before creating a Pod or a volume,
  modelpnt lists the provider account (every page) to check the new name is
  unused, and creates nothing if it cannot list it. That listing reads only
  names and IDs of what the account holds.
- **An automatic stop time is a backstop you can check.** With
  `RUNPOD_STOP_AT` set, a Pod is created, started or restarted with that
  stop time (a cache's fill Pod always has one, and a Google VM gets its
  `terminationTime`). `instance list` and `deployment show` show the stop
  time as the provider reports it (`stop_at`, null when none is held), not
  as it was asked for. `status` is the ledger's own record and does not ask
  the provider, so it does not show one. On Runpod every stop clears the
  time and a later `start` sets it again only if `RUNPOD_STOP_AT` is set, so
  check `instance list` rather than relying on it. A stop time stops a Pod:
  its volume and container disk still bill, and only `terminate` and
  `volume remove` end that. The protection modelpnt states is its own:
  every Pod and volume it makes is in the ledger until removed, and
  `status` lists them.
- **Configurations hold no secrets.** A configuration file is safe to commit
  or send: it refuses any value that is not an engine, compute or provider
  setting.
- **The endpoint is never public.** The engine listens on the container's
  loopback. sshd allows key authentication only and only local forwarding to
  the engine's port. modelpnt pins the Pod's SSH host key, read through the
  provider's authenticated API, before the first connection. Every smoke test
  checks that the endpoint refuses requests without its key.
- **On Google Cloud the same holds, with two differences.** The tunnel
  goes through the VM's own sshd, which Google's guest environment manages,
  rather than the container's restricted one; the host key is still pinned
  through the provider's API, from the guest attributes. And the container's
  environment, the endpoint key included, sits in the VM's instance
  metadata, readable by anyone allowed to view instances in the project, so
  use a project only you control. The access token comes only from a key
  command, run again before it expires, and is never stored.
- **Tools get only what they need.** ssh starts from an empty environment
  and gets back only what it needs to find your keys and agent: no provider
  key and no endpoint key. OpenCode, which runs your own tools, keeps your
  environment less every provider key, token and variable holding one, and
  is handed the endpoint key by name. System utilities start from an empty
  environment. Only your own editor and key command see your environment
  whole. No program modelpnt sets up is pointed at the file holding your
  provider keys, so `install filepnt --run` refuses until modelpnt has a
  file holding the endpoint key alone. Benchmarks run inside modelpnt, so
  the key is never handed to another program or written to disk.
- **Agents may spend; content you grant.** `modelpnt mcp` lets an agent
  start, stop, deploy, terminate and benchmark with no flag: these spend
  money, and each spend still needs `confirm: true` and is recorded. MCP starts, restarts and deployments require a provider stop
  time within 24 hours. The optional ledger budget caps compute reservations
  only. Read [MCP spending](docs/index.md#mcp-spending) for limits. Turn spending off with
  `--deny-spend` (or `--deny-lifecycle`, `--deny-deploy`, `--deny-bench`)
  at launch, or for a ledger with `modelpnt config set ledger --deny
  spend`; lifting a ledger's denial asks you to type its full path at a
  terminal. Engine logs, which can echo prompts, and text you wrote (preset
  labels, experiment and variant names, experiment text) need
  `--allow-content`; without it an agent sees ids, statuses and numbers, and
  with it such text comes marked as data. Content also needs an allowance
  for the ledger in your per-user config, given only by typing the ledger's
  full path in a terminal (`modelpnt config set ledger --allow content`). The file's folder
  is asked of the operating system (the registry's Shell Folders on Windows,
  the user database on Linux and macOS), never taken from `APPDATA`, `HOME`,
  `XDG_CONFIG_HOME` or `MODELPNT_HOME`; if the OS cannot be asked, no
  allowance or key command in it is honoured. Every call is
  recorded with who made it.
- **Give an agent the MCP server, not a shell.** The CLI with a keyboard on
  its input is you (`cli:terminal` in the ledger) and is not gated. Run with
  its input from a pipe or a file, it is a script (`cli:script`): like an
  agent, a script can terminate only Pods and remove only volumes the ledger
  shows modelpnt made, and the person removes anything else at a terminal.
  Nor can a script set or change a key command (`config set ... --key-command`):
  modelpnt runs that command later, the MCP server's start included, so a
  sandboxed shell could otherwise plant one that runs outside its sandbox.
  Reading or removing one needs no terminal. Editing the config file directly
  is outside what modelpnt can stop. That is the whole of the limit: a
  script otherwise has every power of the CLI, and an agent that can run `modelpnt` in a shell, or can give it a
  terminal, has every power, which modelpnt does not try to stop.
- **Only a command-line run sets up or upgrades the ledger.** Any one does,
  a script's included; the MCP server never does. It opens the ledger
  without creating it or changing its tables, and opens every further
  connection the same way. If the ledger is missing, older than this
  version, corrupt or locked, the server still starts, and every tool,
  `status` included, answers with one sentence asking for
  `modelpnt status` at a terminal. While any connection is open, the
  server's included, SQLite keeps the ledger's write-ahead log and shared
  memory beside it (`modelpnt.sqlite3-wal`, `-shm`), as it does for every
  WAL database, even one only read. They hold only ledger data, and a clean
  close folds them back and removes them. The server's tools record each
  call as an event, and a call that reads a Pod (`show_deployment`, for
  example) saves what the provider reported onto the deployment (status,
  image, cost, data centre, runtime); neither changes the ledger's tables.
  A read never changes what modelpnt believes it made or owns: whatever
  the provider answers, it creates or removes no row, changes no id, name,
  owner or volume, and never marks a deployment ended because a listing
  did not show it.
- **Agents get an operation's own products, nothing more.** Over MCP a
  result never carries the Pod's SSH address or host key alias, local report
  folders, the ledger's path or a preset file it names, and spending or irreversible calls (deploy, fanout,
  terminate, experiment runs) need `confirm: true` as the CLI needs `--yes`.
  The ledger records each MCP call with the client's name.
- **The config names keys, never holds them.** It says a key is in an
  environment variable, the credential store or a command's output; a value
  that looks like a key is refused.

What a request contains is readable by the model server while it processes
it. Use hardware you control for data that must never leave it.

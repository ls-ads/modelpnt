# Warm caches

A Pod downloads the model into its network volume the first time, which takes a while. A cache fills that volume in advance, on a CPU Pod running the recipe's own download, so a Pod in that data center starts warm. Fanout tries data centers with a cache first and reuses their volume.

```sh
modelpnt cache plan --data-center EU-RO-1        # the volume's monthly cost and the one-off fill; spends nothing
modelpnt cache add --data-center EU-RO-1 --yes   # make and fill it; the CPU Pod is terminated when done
modelpnt cache list                              # each cache and what it costs a month
modelpnt cache remove EU-RO-1 --yes              # delete the volume
```

A cache volume bills every month until you remove it; `status` lists them so they are not forgotten.

If a fill fails, modelpnt reads the end of its output before ending the CPU Pod, removes from it every key and token value it knows and every value the fill was given (also in base64, hex, URL-encoded, JSON-escaped and line-wrapped form) and anything shaped like a token (`hf_`, `rpa_`, GitHub's, `sk-`, Bearer, Basic, a URL's password), and saves it in the `cache-fills` folder beside the ledger. On Linux and macOS only you can read it; on Windows it takes the folder's permissions, so with `--db` in a shared folder others who can read the folder can read it. [SECURITY.md](../SECURITY.md) lists the limits. The command line shows the reason, the last lines and the file's path; an agent and the ledger's events get only a one-word reason. `cache remove` deletes that data center's saved output.

Before it creates a Pod or a volume, modelpnt lists the account to check the new name is unused, so one found by that name later, after an answer was lost, is known to be its own. If the provider cannot be listed, nothing is created.

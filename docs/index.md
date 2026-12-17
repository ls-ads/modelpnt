# modelpnt

A model hosting adapter for people and MCP agents. Deploy private endpoints and compare latency, throughput and cost.

**Built for humans and agents.** Watch deployment events and spending in the live ledger. Check the plan before allocating a GPU. The goal is any model on any provider. Check the recipe list and provider guides for current support.

**Open by default.** Datapnt lets agents act while you monitor the work. Restrict permissions, private content and spending as needed. Paid operations can be enabled by default on tools that support them. For MCP deployments, configure a provider stop time before starting. Use `modelpnt budget` to inspect the optional compute reservation limit. Storage and provider billing remain separate. Content protections and required confirmations still apply.

**One Rust stack.** We aim to reach every operating system and architecture, including the web through WebAssembly. See the [release assets](https://github.com/ls-ads/modelpnt/releases) for current builds.

**First run** · [Plan a private Gemma endpoint](first-run.md)

[Installation](install.md) · [Releases](https://github.com/ls-ads/modelpnt/releases) · [Changes](../CHANGELOG.md)

## Guides

- [agents](agents.md)
- [cold starts](cold-starts.md)
- [getting started](getting-started.md)
- [google cloud](google-cloud.md)
- [install](install.md)
- [measured](measured.md)
- [overview](overview.md)
- [presets and experiments](presets-and-experiments.md)
- [tool use quality](tool-use-quality.md)
- [warm caches](warm-caches.md)

## MCP spending

Use a build with `modelpnt budget`. On older versions, use `modelpnt mcp --deny-spend` to prevent paid operations. An agent can supply its own confirmation.

Set a future UTC stop time within 24 hours using `modelpnt config set runpod --stop-at YYYY-MM-DDTHH:MM:SSZ`. Restart MCP after changing settings. MCP deployments, starts and restarts require this deadline even without a spending limit. The same setting reaches Google VMs. Cache fills use their own timeout. Check provider state on any failure. A deadline does not delete disks or guarantee cleanup.

At a terminal, set an optional lifetime allowance for one ledger. For example, to reserve at most USD 5 in total, using a maximum hourly price of USD 2 per instance, run the following.

```sh
modelpnt budget --cap-cents 500 --hourly-cents 200
modelpnt budget
```

Type `budget` when asked. The allowance is shared across agents and restarts using this ledger. Each MCP deployment, start or restart reserves the full interval to the deadline at this rate, rounded up to cents. Failure, early stop and changing limits never refund reservations. To allow more, increase the absolute cap. Zero blocks new reservations. Cleanup stays available with its usual permissions. With a budget configured, use an existing volume. New volume creation, cache fills and fanout through MCP are refused because their storage costs are unbounded.

**This is a reservation limit, not a provider billing cap.** Providers can start charging before the deadline or rate can be verified. If readback fails, omits a price under a budget or reports an excessive price, Modelpnt requests termination for a new deployment or stop for a restarted instance. Check the provider even after a failed call. Google prices are user estimates. Existing resources, storage, network, external actions, other ledgers and direct CLI commands fall outside this allowance. Use a restricted agent account without shell access. Monitor actual invoices separately.

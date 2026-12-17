# Plan a private Gemma endpoint

The `gemma4-26b-a4b` recipe targets one RTX 5090. It serves the AWQ 4-bit instruction checkpoint through vLLM on loopback. The recipe sets a 96,000-token context and FP8 KV cache. These are configuration targets. Check capacity on the chosen driver and runtime before relying on the full window.

## Inspect the recipe

```sh
modelpnt recipe list
modelpnt check
```

Look for `gemma4-26b-a4b`. If it is missing, use a build that includes the recipe. Consult [getting started](getting-started.md) for provider credentials, endpoint key and SSH setup. Keep keys in the credential store.

## Review a plan without allocating a GPU

The plan needs a volume ID. Use an existing compatible volume in the same region or a placeholder for an offline preview. A placeholder cannot be used for a real deployment.

```sh
modelpnt deploy gemma --recipe gemma4-26b-a4b --runtime vllm \
  --data-center EUR-NO-1 --volume-id preview-only
```

Check the provider, region, image digest and storage. Check current rates in RunPod. The plan may show a historical rate and the provider sets the price at allocation. The command omits the confirmation flag. Stop at the plan if the worker would be too costly. Allocation incurs charges even while weights download.

## Validate the workload

If you choose to deploy, connect through the private tunnel and run a short smoke test before a long prompt. Check ordinary responses, a single tool call and a follow-up using its result. Log time to first content separately from generation time. The built-in load test requests streaming usage. A response missing prompt or completion token counts is an error. Counting stream events would bias throughput. The reported output rate divides the sum of completion tokens from successful requests by the full strategy window.

Review [presets and experiments](presets-and-experiments.md) to compare context lengths. When finished, verify the provider has released compute and review any retained storage. The [recipe source](../recipes/gemma4-26b-a4b/README.md) records the pins and the validation boundary.

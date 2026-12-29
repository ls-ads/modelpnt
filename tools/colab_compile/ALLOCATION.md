# Diagnosing Colab allocation failures

A successful session plan confirms eligibility. Only a successful
runtime request confirms placement. A failed request can leave an
allocation in progress, even when the CLI received no runtime.

1. Keep the original ledger and check `modelpnt colab status` and
   `modelpnt session list`. The CLI already checks for the exact
   requested runtime once if creation fails. It reports a failed
   follow-up listing separately from an absent runtime. Never borrow
   a different runtime or launch a duplicate to recover.
2. Look for a fixed reason code on the error. It summarizes a recognized
   provider response. Unknown messages stay private. For a generic
   failure, wait for Cloud Monitoring to ingest the request and run the
   read-only diagnostic below on the workstation.
3. Compare the window end time and request count with your session
   attempt. Metrics cover the entire quota project. A time window with
   several calls cannot identify an individual failure. Missing telemetry
   cannot establish success, failure or the absence of a billable runtime.

Use PowerShell 7.2 or newer and a local Google Cloud CLI sign-in with
permission to read Monitoring time series in the same quota project as
the Colab call. The diagnostic reads only Colab request counts and
displays the time, count, HTTP status and a fixed gRPC outcome. It does
not create a runtime, query the contents of a notebook or read a key file.

```powershell
& tools/colab_compile/diagnose.ps1 -Project $quotaProject -Hours 4
```

| Outcome | Interpretation |
| --- | --- |
| OK | Check the ledger and runtime listing before doing anything else. |
| FAILED_PRECONDITION | Colab cannot grant this configuration now. Check active sessions and plan status. Capacity and account usage limits can both give this response. |
| RESOURCE_EXHAUSTED | Rate limit. Back off and confirm existing allocations first. |
| DEADLINE_EXCEEDED | Creation may still be in progress. Keep the original request identity. |
| PERMISSION_DENIED or UNAUTHENTICATED | Verify local authorization. Do not move credentials to a worker. |

A positive unit balance does not guarantee A100 access. Never turn
eligibility checks into a loop of allocation attempts.

See Google's [runtime creation reference](https://developers.google.com/colab/api/reference/mcp/tools_list/create_runtime),
[Colab resource limits](https://research.google.com/colaboratory/faq.html)
and [API metrics](https://cloud.google.com/monitoring/api/metrics_gcp_p_z#gcp-serviceruntime).

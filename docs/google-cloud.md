# Google Cloud

modelpnt can also deploy to a Compute Engine GPU VM. The VM runs the recipe's image under Docker from a Deep Learning VM image, with a persistent disk as its model cache, and the tunnel and everything after it work as on Runpod.

```sh
modelpnt config set google --project my-project --data-center us-central1-a \
  --machine-type g2-standard-8 --accelerator nvidia-l4 \
  --key-command "gcloud auth print-access-token"
modelpnt volume add --provider google --yes      # a persistent disk; put its ZONE/NAME in config with --volume-id
modelpnt deploy --provider google                # the plan; add --yes to create it
```

The access token comes only from that command, never from the environment or an env file: it is fetched at the start of a run and again before it expires, and never stored. The VM's environment, the endpoint key included, is kept in its instance metadata, which anyone who can view instances in the project can read: use a project only you control. Google gives no GPU stock signal, so fanout learns of a stockout only by trying, and modelpnt fills caches in advance on Runpod only. The VM's price is not in Compute Engine's API: set your own hourly figure with `GOOGLE_USD_PER_HR` in your settings, and the ledger records it, the plan shows it, and `instance list` marks it as yours. Once `GOOGLE_PROJECT` is set, `instance list` and `volume list` show Google's VMs and disks beside Runpod's.

## Limit a GPU run

Set the limit before creating the VM. For example, this configuration asks Compute Engine to stop it after one hour even if modelpnt exits.

```sh
modelpnt config set google --max-run-seconds 3600 --termination-action STOP
```

The equivalent settings are `GOOGLE_MAX_RUN_SECONDS` and `GOOGLE_TERMINATION_ACTION`. modelpnt accepts 30 through 604800 seconds (seven days). With a duration, the default action is `STOP`. Without a duration, omit the action. An existing absolute deadline from `RUNPOD_STOP_AT` cannot be combined with this setting.

- `STOP` keeps both disks. Starting a stopped VM gives it a fresh duration.
- `DELETE` removes the VM and its boot disk. Data on the boot disk will be lost.
- The model cache is a separate persistent disk. It survives either action and can continue to incur storage charges. Review it with `modelpnt volume list`.

Changing configuration alone does not update a running VM. modelpnt applies the duration at creation and before starting a stopped VM. A reset preserves the existing deadline. When a duration is configured, modelpnt refuses to reset a VM whose duration or action differs or whose termination timestamp is missing. Stop and start the VM to apply new settings.

The [Compute Engine runtime limit](https://cloud.google.com/compute/docs/instances/limit-vm-runtime) starts when the VM reaches `RUNNING`. Automatic termination can begin up to 30 seconds late. Check the VM's `terminationTimestamp` and confirm its final state. This limit does not cap the bill or verify promotional credit coverage.

## Separate Colab credentials

The `colab` entry maps to `COLAB_ACCESS_TOKEN`. Keep the `google` entry for Compute Engine. Use an isolated [gcloud configuration directory](https://cloud.google.com/sdk/docs/configurations) for the Colab [application-default login](https://cloud.google.com/sdk/gcloud/reference/auth/application-default/login). Choose the account with the intended Colab subscription and grant the [Colab scope](https://developers.google.com/colab/api/reference/rest/v1beta/TopLevel/getSubscription).

On Windows, open a fresh PowerShell session for the login. Use a new private directory outside the repository. If your OAuth setup requires a desktop client ID, pass its private JSON path with `--client-id-file`.

```powershell
$env:CLOUDSDK_CONFIG = Join-Path $env:LOCALAPPDATA 'modelpnt-colab-adc'
New-Item -ItemType Directory -Path $env:CLOUDSDK_CONFIG -ErrorAction Stop
Remove-Item Env:GOOGLE_APPLICATION_CREDENTIALS -ErrorAction SilentlyContinue
gcloud auth application-default login --scopes=https://www.googleapis.com/auth/colaboratory --disable-quota-project
```

In that dedicated PowerShell terminal, register a [token command](https://cloud.google.com/sdk/gcloud/reference/auth/application-default/print-access-token) once. For each new Colab terminal, set both variables before starting modelpnt. Use a separate terminal for Compute Engine so it retains its own account.

```powershell
$env:CLOUDSDK_CONFIG = Join-Path $env:LOCALAPPDATA 'modelpnt-colab-adc'
$env:GOOGLE_APPLICATION_CREDENTIALS = Join-Path $env:CLOUDSDK_CONFIG 'application_default_credentials.json'
modelpnt config set colab --key-command 'gcloud auth application-default print-access-token'
```

On Linux and macOS, choose a private path under your home directory, create it with mode 700, then use the same login flags inside a subshell with `CLOUDSDK_CONFIG` pointing there and `GOOGLE_APPLICATION_CREDENTIALS` unset. For example, register the corresponding command for a directory at `$HOME/.modelpnt-colab-adc`.

```sh
modelpnt config set colab --key-command 'unset GOOGLE_APPLICATION_CREDENTIALS && CLOUDSDK_CONFIG="$HOME/.modelpnt-colab-adc" gcloud auth application-default print-access-token'
```

Store only the command in modelpnt. Keep credentials, client secrets and tokens out of logs and shared configuration. These commands do not start a runtime.

## Inspect capacity and run a short GPU job

```sh
modelpnt google quota --region us-east1
modelpnt --json colab status --project PROJECT_ID
modelpnt --json colab run --project PROJECT_ID --code-file job.py --accelerator A100
modelpnt --json colab run --project PROJECT_ID --code-file job.py --accelerator A100 --yes
```

Check both global and regional Compute Engine quotas. A positive regional limit alone cannot establish availability. Colab uses the project for API quota and the signed-in user's personal compute units. Subscription and eligibility checks cannot establish the remaining unit balance. No command purchases units or changes plans.

The first run prints an offline plan. The confirmed run uploads a self-contained Python script to a new Colab runtime, checks the GPU, returns printed text in `result.stdout` and checks that the runtime disappears. Use an eligible A100, H100, G4, L4 or T4. Add `--highmem` only when the requested shape is eligible. Keep source below 4 MiB and output short. Jobs must finish within the transport timeout of 300 seconds per call. Kernel files disappear on termination. Keep secrets out of input and output.

For a queue, choose a single accelerator at session creation. A100 remains
the default. H100 and G4 use standard host memory. For example, preview
an H100 session with `modelpnt session plan --accelerator H100 --max-life-s 28800 --idle-s 1200 --slots 1`.
Pass the same options to `session start` after reviewing the plan.
CLI and MCP code jobs inherit the GPU recorded for the session.
Renewal preserves that choice. A conflicting accelerator or unsupported
recipe is refused. A session cannot make an A100-only recipe compatible
with a different card. See [allocation diagnostics](../tools/colab_compile/ALLOCATION.md)
if Colab lists the requested GPU but cannot allocate it.

The corresponding MCP tools are `quota_google`, `status_colab`, `run_colab` and `stop_colab`. Send source text in `code`. Execution requires deploy and content powers plus `confirm: true`. A confirmed stop requires deploy. The ledger stores runtime identifiers and outcomes. If creation or cleanup is uncertain, check status before retrying. Release an abandoned modelpnt runtime only after checking the exact name against the ledger.

```sh
modelpnt colab stop --project PROJECT_ID --runtime runtimes/modelpnt-REPLACE_WITH_ID --yes
```

For the experimental TRELLIS.2 worker, see [cloud art](cloud-art.md).

## CPU exec hosts

modelpnt can create a Compute Engine CPU VM for heavy commands sent by an agent on your machine: builds, headless captures, Blender runs. The VM deletes itself at a date you choose, carries owner and purpose labels, and holds no credential of yours. See [exec hosts](exec-hosts.md). It uses the same `--key-command` token as the rest of this page, and the VM's own service account, which needs read and write access to the task bucket only.

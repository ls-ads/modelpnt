# Shared GPU and CPU queue

Use the same Modelpnt executable, OS user, machine configuration and ledger for all coordinators in one pool. Different Google projects need separate explicit configurations or per-process GOOGLE_PROJECT overrides. Verify the intended project before any submission. Never change the default gcloud project for other work. Use the correct personal ADC credentials for Colab. See [Google setup](google-cloud.md).

## Agent access

Build with `cargo build --locked`. Start the resulting `modelpnt mcp` over stdio. Check the manifest after upgrading an existing installation. A running older server retains its old tools until it restarts. The CLI command `modelpnt tools` and MCP `tools/list` come from the same table. Initialize an empty ledger once with the CLI `modelpnt status` before attaching agents. Use `status` first on each connection.

Start read-only watchers with `modelpnt mcp --deny-spend`. For a coordinator, honor the per-ledger policy and command-line powers. Every spend and destructive change requires explicit confirmation. Only the person can grant new powers through machine setup. Colab execution also needs content access because it takes Python source and returns its output. Never put credentials in code, command arguments, image names, or signed URLs. Give agents MCP access, and be aware that an unrestricted shell can use the CLI with the person's powers.

Assign one coordinator to collect work with expected outputs and a source fingerprint. Separate agents may monitor. Check cash and credit coverage for the applicable service before submission. Configure external limits where available. No operation verifies promotional coverage, remaining Colab units or any card's automatic recharge setting. A queue reservation prevents duplicate submission through the shared ledger. It cannot control another project, another ledger or an independent provider console.

## Google Cloud Build

| CLI | MCP | Purpose |
| --- | --- | --- |
| build plan | plan_build | Validate staged arguments and calculate a request fingerprint offline |
| build run | run_build | Submit once after confirming the reviewed plan |
| build list | list_builds | Inspect the regional queue including pre-existing builds |
| build show | show_build | Check a build by build_id |
| build cancel | cancel_build | Cancel an active managed build |

Use the [Zoo archive adapter](../recipes/zoo-cpu/README.md) for rules, graphics and playtest sources. Upload the reviewed private archive separately using create-only semantics. Verify its SHA-256 and exact storage generation. Modelpnt binds the declared digest to the plan and pins the object generation. It does not fetch and rehash the object. Use the configured project's dedicated build identity. Arguments and optional artifact filenames are JSON arrays encoded as text. Use a pinned builder digest. Confirm the final arguments against the request fingerprint before submitting the same parameters with `confirm: true` or `--yes`.

The shared pool admits up to two standard E2 workers or one high-CPU worker in the same region. A high-CPU build requires separate cost review. The default is E2_STANDARD_2 for at most 1,200 seconds. Queue time is capped at 300 seconds. Keep a fresh logical name per intentional attempt. Poll by returned build ID. If submission times out, inspect the submission ID in build list and the ledger before considering a retry. A claimed name stays reserved. Successful uploads go to the source bucket under results/BUILD_ID/. Verify the artifact's internal source fingerprint. Inspect incomplete or failed results before issuing follow-up work.

## Cloud Run L4

Use the [grip recipe](../recipes/grip-l4/README.md) to prepare a private reviewed worker, immutable image and separate input and output prefixes. The source and result URIs are local staging instructions. Only pass the arguments object to the MCP tool.

| CLI | MCP | Purpose |
| --- | --- | --- |
| job plan | plan_job | Validate parameters and preview resource limits offline |
| job add | add_job | Create the job definition after confirmation |
| job list | list_jobs | List Modelpnt grip jobs in a region |
| job show | show_job | Check readiness or the specified execution |
| job run | run_job | Start one execution of a ready job |
| job cancel | cancel_job | Cancel a named execution |
| job remove | remove_job | Delete a finished job definition |

Wait for readiness after creation. Use the same region and name for all calls, and add the exact execution name for cancellation. Add, run, cancel and remove require deploy permission and confirmation. Job creation and execution are asynchronous. Check job show for reconciliation and completion before acting on a response. If an operation is ambiguous, inspect the existing resource. Do not resubmit it under another name. A fresh job must also use fresh storage prefixes.

## Colab and RunPod

| CLI | MCP | Purpose |
| --- | --- | --- |
| colab status | status_colab | Subscription, live runtimes, eligible GPUs and runs past their stop time |
| colab run | run_colab | Plan, then with confirmation run Python code or a batch recipe |
| colab show | show_colab | Read one detached run in a short call, and optionally upload its outputs |
| colab list | list_colabs | Detached runs as the ledger last recorded them |
| colab stop | stop_colab | Release a Modelpnt runtime |
| batch plan | plan_batch | The cheapest RunPod GPU for a batch recipe, its price, the runner-up and the most the run can cost |
| batch run | run_batch | Run a batch recipe on a RunPod Pod that ends itself |
| batch show | show_batch | Read one batch run, start one still booting, and optionally upload its outputs |
| batch list | list_batches | Batch runs as the ledger last recorded them; ends any past its delete-by time |
| batch stop | stop_batch | Terminate a batch run's Pod now |
| input plan | plan_input | The pinned files a batch recipe declares, and which the bucket already holds verified |
| input add | add_input | Download those files with the person's Hugging Face key, check them and stage them in the bucket |

Use `status_colab` to check personal subscription and current runtime assignments. Eligibility does not guarantee capacity. Use `run_colab` without confirmation for an offline preview. The shared ledger reserves the work's digest before allocation. A lost creation response may still leave a runtime. Check the exact runtime ID against the ledger and use `stop_colab` only for an abandoned Modelpnt runtime. Verify shutdown separately. Never rely on a terminal disconnect as cleanup.

A held run is the default. The call stays open through execution and cleanup, each step must finish inside the 300 second transport limit, and the runtime is released before the call returns.

A detached run (`detach: true`) is for work that takes longer. It needs `max_run_s`, at most 21600. The call allocates the runtime, starts the work under a launcher inside it, records the runtime, the session and the stop time in the ledger and returns a `colab_id`. Poll with `show_colab`: state, stage, time left, GPU memory and the end of the log, in one short call. The states are `running`, `finished`, `failed`, `deadline` and `interrupted`. The launcher ends the work at the stop time. It does not release the runtime and does nothing to keep it alive. **A detached runtime bills until `stop_colab` or until Colab reclaims it**, so the coordinator that started a run owns stopping it. `status_colab` and `list_colabs` flag runs past their stop time.

Give `bucket` and `prefix` for inputs and outputs. The runtime's disk is lost with the runtime. A short-lived, bucket-scoped token in `COLAB_STORAGE_TOKEN` travels in one call body and is never recorded. It lasts about an hour, so finish long runs with `show_colab` and `upload: true`, which sends a fresh one. A batch recipe (`recipe`, or `--recipe` on the CLI) supplies the scripts, accelerators and licence terms. See [image-to-3D batch recipes](cloud-art.md) for the layout, what a rerun can skip and the `PRIVATE-study` quarantine.

A batch recipe may pin input files in a `[fetch]` section. `plan_input` lists them and what the bucket already holds verified, and needs no power. `add_input` downloads them on the person's machine with the person's Hugging Face key and stages them; it needs deploy and `confirm: true`, and not content, because the bytes are a published model's and none is returned. `run_colab` with a recipe does the same staging before it allocates. Both work for about 40 seconds per call: `add_input` answers `done: false` and `run_colab` answers `staged: false` with no runtime allocated, and the same call again resumes. See [Image-to-3D batch recipes](cloud-art.md#storage).

### Batch recipes on RunPod

`plan_batch` and `run_batch` take a batch recipe, `bucket`, `prefix` and `max_run_s` (600 to 43200), and optionally `gpu` and `secure`. The plan needs no power and creates nothing: it reads RunPod's GPU types with current prices and stock and shows the cheapest with the recipe's `min_vram_gb`, preferring Community Cloud, the runner-up, the most the run can cost (hourly price times `max_run_s`) and the balance. `run_batch` needs deploy and content powers and `confirm: true`. It is refused when that cost exceeds the account balance, and over MCP it reserves the same cost against the ledger's compute budget before the Pod exists, refusing if it does not fit or if the GPU's hourly price is above the budget's hourly rate. The Pod RunPod returns must carry the stop time and a price no higher than the one reserved, or it is terminated at once.

`max_run_s` is a hard limit. The Pod's own command exits at the delete-by time and RunPod terminates the Pod on that exit; RunPod's `stopAt` is set to the same time; and every later batch operation terminates the Pod of a run past its time. So a coordinator that crashes leaves nothing billing beyond `max_run_s`. The Pod also ends as soon as the run has ended and its outputs are stored. There is no network volume.

`run_batch` answers within about 40 seconds: `staged: false` while pinned inputs are still being staged (no Pod exists; call again), or `booting` once the Pod is created but not yet answering. `show_batch` starts a booting run, reports state, stage, GPU and log tail, terminates the Pod of a run that has ended with its outputs stored, and reads how a run ended from the bucket once the Pod is gone. `show_batch` and `list_batches` need no power even though they may terminate a Pod: they only carry out the end the run was created with. `stop_batch` needs deploy and `confirm: true`.

The storage token (`MODELPNT_STORAGE_TOKEN`, or the older `COLAB_STORAGE_TOKEN`) reaches the Pod on the standard input of one SSH command with the host key pinned. It is never in the Pod's environment or command, which RunPod's console and API show, nor in the ledger, a result or an error. The environment holds only the SSH public key of the machine that runs modelpnt; a run is refused before any Pod exists when that machine's key file is missing or is not a key. A `booting` answer carries `boot`, which says whether the Pod has no SSH address yet or its container is up and SSH failed, and how. See [image-to-3D batch recipes](cloud-art.md#on-runpod) for the image pin and what is unverified until a first live run.

Use `balance`, `list_instances` and `list_volumes` before considering RunPod. Check the balance and current burn against the owner's authorized cap. Use `plan_deploy` first for a supported deployment. Confirm the price, deadlines and storage cleanup before any spend. Terminate only the named resources owned by the work. Recheck running instances and retained volumes afterward. The Cloud Run L4 recipe does not automatically launch a RunPod instance.

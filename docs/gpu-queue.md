# Shared GPU and CPU queue

> **For agents:** to make an asset or run code on the GPU with only the MCP tools, start with `status` and follow [the agent guide](agents.md). This page is the reference behind it.

Use the same modelpnt executable, OS user, machine configuration and ledger for all coordinators in one pool. Different Google projects need separate explicit configurations or per-process GOOGLE_PROJECT overrides. Verify the intended project before any submission. Never change the default gcloud project for other work. Use the correct personal ADC credentials for Colab. See [Google setup](google-cloud.md).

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

A project keeps its own source-archive adapter outside this repository. Upload the reviewed private archive separately using create-only semantics. Verify its SHA-256 and exact storage generation. modelpnt binds the declared digest to the plan and pins the object generation. It does not fetch and rehash the object. Use the configured project's dedicated build identity. Arguments and optional artifact filenames are JSON arrays encoded as text. Use a pinned builder digest. Confirm the final arguments against the request fingerprint before submitting the same parameters with `confirm: true` or `--yes`.

The shared pool admits up to two standard E2 workers or one high-CPU worker in the same region. A high-CPU build requires separate cost review. The default is E2_STANDARD_2 for at most 1,200 seconds. Queue time is capped at 300 seconds. Keep a fresh logical name per intentional attempt. Poll by returned build ID. If submission times out, inspect the submission ID in build list and the ledger before considering a retry. A claimed name stays reserved. Successful uploads go to the source bucket under results/BUILD_ID/. Verify the artifact's internal source fingerprint. Inspect incomplete or failed results before issuing follow-up work.

## Cloud Run L4

Use the [grip recipe](../recipes/grip-l4/README.md) to prepare a private reviewed worker, immutable image and separate input and output prefixes. The source and result URIs are local staging instructions. Only pass the arguments object to the MCP tool.

| CLI | MCP | Purpose |
| --- | --- | --- |
| job plan | plan_job | Validate parameters and preview resource limits offline |
| job add | add_job | Create the job definition after confirmation |
| job list | list_jobs | List modelpnt grip jobs in a region |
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
| colab stop | stop_colab | Release a modelpnt runtime |
| session plan | plan_session | What a session would allocate, its limits and how it is released; spends nothing |
| session start | start_session | Allocate one A100 runtime with a queue, for at most `max_life_s` |
| session show | show_session | What is running and queued, and time left in the idle window and the lifetime |
| session list | list_sessions | Sessions as the ledger last recorded them |
| session stop | stop_session | Release a session's runtime now |
| batch plan | plan_batch | The cheapest RunPod GPU for a batch recipe, its price, the runner-up and the most the run can cost |
| batch run | run_batch | Run a batch recipe on a RunPod Pod that ends itself |
| batch show | show_batch | Read one batch run, start one still booting, and optionally upload its outputs |
| batch list | list_batches | Batch runs as the ledger last recorded them; ends any past its delete-by time |
| batch stop | stop_batch | Terminate a batch run's Pod now |
| input plan | plan_input | The pinned files a batch recipe declares, and which the bucket already holds verified |
| input add | add_input | Download those files with the person's Hugging Face key, check them and stage them in the bucket |

Use `status_colab` to check personal subscription and current runtime assignments. Eligibility does not guarantee capacity. Use `run_colab` without confirmation for an offline preview. The shared ledger reserves the work's digest before allocation. A lost creation response may still leave a runtime. Check the exact runtime ID against the ledger and use `stop_colab` only for an abandoned modelpnt runtime. Verify shutdown separately. Never rely on a terminal disconnect as cleanup.

A held run is the default. The call stays open through execution and cleanup, each step must finish inside the 300 second transport limit, and the runtime is released before the call returns.

A detached run (`detach: true`) is for work that takes longer. It needs `max_run_s`, at most 21600. The call allocates the runtime, starts the work under a launcher inside it, records the runtime, the session and the stop time in the ledger and returns a `colab_id`. Poll with `show_colab`: state, stage, time left, GPU memory and the end of the log, in one short call. The states are `running`, `finished`, `failed`, `deadline` and `interrupted`. The launcher ends the work at the stop time and does nothing to keep the runtime alive. It then asks Colab to take the runtime back: at the stop time, or 600 seconds after the work ended with its outputs stored in the bucket. **Whether a runtime made through the API honours that request is unverified until a first live run.** So a second line holds whatever the first does: every later Colab operation that reaches the provider (`status_colab`, `show_colab`, `run_colab`, the session operations) first releases each modelpnt runtime whose run is past its stop time, records the run as `deadline` and reports it under `released_overdue`. `list_colabs` and `list_sessions` read the ledger only and release nothing. Until one of the two happens the runtime bills, so the coordinator that started a run still owns checking on it.

Give `bucket` and `prefix` for inputs and outputs. The runtime's disk is lost with the runtime. A short-lived, bucket-scoped token in `COLAB_STORAGE_TOKEN` travels in one call body and is never recorded. It lasts about an hour, so finish long runs with `show_colab` and `upload: true`, which sends a fresh one. A batch recipe (`recipe`, or `--recipe` on the CLI) supplies the scripts, accelerators and licence terms. See [image-to-3D batch recipes](cloud-art.md) for the layout, what a rerun can skip and the `PRIVATE-study` quarantine.

A batch recipe may pin input files in a `[fetch]` section. `plan_input` lists them and what the bucket already holds verified, and needs no power. `add_input` downloads them on the person's machine with the person's Hugging Face key and stages them; it needs deploy and `confirm: true`, and not content, because the bytes are a published model's and none is returned. `run_colab` with a recipe does the same staging before it allocates. Both work for about 40 seconds per call: `add_input` answers `done: false` and `run_colab` answers `staged: false` with no runtime allocated, and the same call again resumes. See [Image-to-3D batch recipes](cloud-art.md#storage).

### Colab sessions

A session is the answer to "a place on Colab to keep submitting jobs to". It is one A100 runtime kept for a bounded time, with a queue. It is not a network endpoint: the runtime listens on nothing, has no tunnel and no public address. Runs reach it the way every run does, through the Colab API and the bucket.

| Parameter | Meaning |
| --- | --- |
| `max_life_s` | Required, 600 to 43200. The runtime is released this long after `start_session`, whatever is queued or running. |
| `idle_s` | 60 to 3600, default 600. The runtime is released when nothing has been queued or running this long. |
| `slots` | 1 to 8, default 1. How many runs may share the card at once. |
| `first_job_grace_s` | 0 to 1800, default 300. Until a first run is queued, the idle window starts this long after the session did. |
| `highmem` | The high-memory shape, which some recipes need. |
| `purpose` | A few words recorded with the session, so a runtime can be traced to why it exists. |

`plan_session` shows the A100, both limits, the release rules and the billing: **compute units are consumed for the whole time the runtime is up, idle time included**. `start_session` needs deploy and `confirm`. One session exists at a time. The ledger records who started it, the purpose, the runtime and the stop time.

Submit with `run_colab`, `detach: true` and `session_id`. The call copies the run's files, hands them to the supervisor inside the runtime and returns at once with a `colab_id` and a `queue_position`. Nothing is allocated. Runs start in the order they were submitted, one at a time unless the session has more `slots`. Each is a run like any other: `show_colab` and `list_colabs` work per `colab_id`, with the extra state `queued`. A run's `max_run_s` is its own allowance; the session's lifetime ends it earlier if it comes first, and a run is refused when the session has under 120 seconds left.

A session that has ended, by any route, refuses a run and allocates nothing. `renew: true` on `run_colab` is the one explicit way to have the call start a new session with the old one's limits and queue the run there. Nothing ever replaces a runtime on its own.

**Several runs on one card.** One runtime at a time is the practical limit: a second A100 could not be created while one was up. So a session with `slots` above 1 runs jobs side by side on its one card, which Colab hands out with either 40 GB or 80 GB. The rules, all applied by the supervisor on the runtime:

- A run declares the GPU memory it needs. A recipe's is its `min_vram_gb`. A code job's is `vram_gb` on `run_colab`; without it the job runs alone.
- A run starts beside others only when its need fits twice over: in the card's total less what the running jobs declared less a 2 GB margin, and in what `nvidia-smi` reports free at that moment less the same margin. A job that takes more than it declared therefore holds the next one back instead of crashing it. A card whose memory cannot be read is not shared.
- `exclusive` (a flag on `run_colab`, or `exclusive = true` in a recipe's `[batch]`) runs a job alone whatever it declares. TRELLIS.2 and Pixal3D are marked so, because their recorded peaks are not reliable. A job that needs more than the card has runs alone too, when its turn comes.
- Two runs of one recipe never overlap: they build and work in the same folder. The second waits, then finds the install done.
- Install stages of different recipes take turns on one lock, since native builds fill every core and the disk. The stages that use the GPU overlap. The wait counts against the waiting run's `max_run_s` and is recorded as `waited_s`.
- Order is first come, first served. A later run may start ahead of one that does not fit yet, but a run passed over three times is passed over no more: nothing behind it starts until it has.

`show_session` lists each slot with its run, stage and declared memory, the waiting runs with how often each was passed over, and the card's total and used memory. `min_vram_gb` is the smallest card a recipe runs on, which is usually well above what it uses: UniRig peaked at 4.5 GB, MeshAnything at 4.6 GB and MeshAnything V2 at 5.0 GB. The declared figure is the safe one to share by, and nothing lowers it automatically.

**Submitting is confirmed at once.** Each run is queued through a Colab kernel of its own, so the call does not wait behind another run's upload or status read, and the step that queues only writes a file. If the answer is lost the call sends it once more, and says so if it is still unconfirmed. The same call again is safe: the run's id follows from the session and the work, and the runtime queues a run once however often it is asked. Each kernel is an idle Python process that goes with the runtime.

**The idle window and staging.** Compute units are consumed while a session waits. Stage a recipe's files with `add_input` before `start_session`. A `run_colab` with `renew` stages first and starts the session only when every input is verified. `first_job_grace_s` covers the gap between `start_session` and a first submission; it applies once, and never past the lifetime.

**Release.** The supervisor asks Colab to take the runtime back when the idle window or the lifetime runs out, with the same request a plain detached run makes. One live session's runtime was gone at its idle deadline with no delete recorded, which is one observation and not yet a guarantee. Every later Colab operation releases a session that is past its lifetime, whose supervisor reports it has ended, or whose supervisor has died, and closes the record of one whose runtime is already gone. `stop_session` and `stop_colab` release it at once. Reading status does not restart the idle window; only a submitted run does. Nothing imitates activity, and Colab's own idle and lifetime limits apply unchanged: if Colab takes the runtime first, the session is over and queued runs are recorded `interrupted`.

**The storage token.** It lasts about an hour and lives only in the supervisor's memory. A fresh one arrives with every submitted run, with `show_colab --upload` and with `show_session --upload`. A queue that outlives its token does not fail: the supervisor reports `needs_token` and waits, inside the same idle window and lifetime, for a modelpnt call to bring one. Only such a call can; an unattended queue longer than an hour needs somebody to make it.

**Reusing an environment.** Every run of a recipe builds in the same folder on the runtime, so the second run of a recipe in a session finds the first one's install and skips it. Across runtimes, `cache_prefix` on `run_colab` keeps a built environment in the bucket. See [image-to-3D batch recipes](cloud-art.md#reusing-an-environment).

### Batch recipes on RunPod

`plan_batch` and `run_batch` take a batch recipe, `bucket`, `prefix` and `max_run_s` (600 to 43200), and optionally `gpu` and `secure`. The plan needs no power and creates nothing: it reads RunPod's GPU types with current prices and stock and shows the cheapest with the recipe's `min_vram_gb`, preferring Community Cloud, the runner-up, the most the run can cost (hourly price times `max_run_s`) and the balance. `run_batch` needs deploy and content powers and `confirm: true`. It is refused when that cost exceeds the account balance, and over MCP it reserves the same cost against the ledger's compute budget before the Pod exists, refusing if it does not fit or if the GPU's hourly price is above the budget's hourly rate. The Pod RunPod returns must carry the stop time and a price no higher than the one reserved, or it is terminated at once.

`countries` (ISO codes, comma separated) places the Pod only in Secure Cloud data centers in those countries, because RunPod has no way to choose a Community Cloud host's country. A recipe whose params carry `eligible_territory` is placed that way unasked, with the European Union, the United Kingdom and South Korea ruled out, and is refused before any Pod exists when no admitted data center has a fitting GPU. The plan's `placement` shows the data centers, the reason and the price difference; every run's `location` (data center, country or `unknown`) is in its ledger events and in `show_batch` and `list_batches`.

`max_run_s` is a hard limit. The Pod's own command exits at the delete-by time and RunPod terminates the Pod on that exit; RunPod's `stopAt` is set to the same time; and every later batch operation terminates the Pod of a run past its time. So a coordinator that crashes leaves nothing billing beyond `max_run_s`. The Pod also ends as soon as the run has ended and its outputs are stored. There is no network volume.

`run_batch` answers within about 40 seconds: `staged: false` while pinned inputs are still being staged (no Pod exists; call again), or `booting` once the Pod is created but not yet answering. A `booting` run is not started and its Pod bills: only `show_batch` starts it, so call it about once a minute until the state is `running`. If nothing does, the Pod ends itself at `start_by`, 20 minutes after the request, and the next `show_batch` records the run as `failed`. A `running` run needs no further call to finish and end its Pod. `show_batch` starts a booting run, sends a fresh token to a run that ended with outputs not yet stored, reports state, stage, GPU and log tail, terminates the Pod of a run that has ended with its outputs stored, and reads how a run ended from the bucket once the Pod is gone. While a Pod is shutting down RunPod may refuse a request about it as a conflict (HTTP 409); `show_batch` and `stop_batch` answer `pod: ending` then, not an error, and the next `show_batch` records the end. `show_batch` and `list_batches` need no power even though they may terminate a Pod: they only carry out the end the run was created with. `stop_batch` needs deploy and `confirm: true`.

The storage token (`MODELPNT_STORAGE_TOKEN`, or the older `COLAB_STORAGE_TOKEN`) reaches the Pod on the standard input of one SSH command with the host key pinned. It is never in the Pod's environment or command, which RunPod's console and API show, nor in the ledger, a result or an error. The environment holds only the SSH public key of the machine that runs modelpnt; a run is refused before any Pod exists when that machine's key file is missing or is not a key. A `booting` answer carries `boot`, which says whether the Pod has no SSH address yet or its container is up and SSH failed, and how. See [image-to-3D batch recipes](cloud-art.md#on-runpod) for the image pin and what is unverified until a first live run.

Use `balance`, `list_instances` and `list_volumes` before considering RunPod. Check the balance and current burn against the owner's authorized cap. Use `plan_deploy` first for a supported deployment. Confirm the price, deadlines and storage cleanup before any spend. Terminate only the named resources owned by the work. Recheck running instances and retained volumes afterward. The Cloud Run L4 recipe does not automatically launch a RunPod instance.

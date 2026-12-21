# modelpnt Colab compiler pilot

One personally billed Colab runtime owns a private scratch directory.
The local modelpnt CLI owns the queue, ledger, lifetime and idle limits.
These commands are independent of production recipes. No public ports,
storage bucket, uploaded credentials or RunPod resources are used.
A session can end early and all scratch files disappear on release.
Save measurements locally with colab show before stopping.

Use a configured local Colab connector and PowerShell 7. Clone
[the decoder compiler](https://github.com/ls-ads/modelpnt-trellis-image-large)
next to this checkout and review its pinned adapter and terms.
From the root of this repository, plan first. Check resource availability,
billing and the deadline before starting. Colab bills idle time and its
rate can change. The time limit is not a compute-unit cap.

```powershell
modelpnt colab status
$limits = @('--max-life-s','28800','--idle-s','1200','--slots','1')
modelpnt session plan @limits
$session = modelpnt --json session start @limits --yes | ConvertFrom-Json
$sid = $session.session_id
```

Submit one phase at a time. Use the same local database and session throughout.
The helper checks the previewed bytes and assigned session before submitting.

```powershell
function Submit-CompilerPhase([string]$File, [int]$Seconds) {
    $job = @('colab','run','--session-id',$sid,'--exclusive','--detach',
             '--max-run-s',"$Seconds",'--code-file',$File)
    $preview = modelpnt --json @job | ConvertFrom-Json
    if (!$preview.dry_run -or $preview.plan.session_id -ne $sid -or
        $preview.plan.sha256 -ne (Get-FileHash $File).Hash) { throw 'preview mismatch' }
    modelpnt --json @job --yes
}
Submit-CompilerPhase tools/colab_compile/probe.py 180
# Check each returned id with modelpnt colab show --colab-id <id>.
# Continue only after a successful exit and confirmation of the A100.
Submit-CompilerPhase tools/colab_compile/bootstrap.py 1200
$repo = '../modelpnt-trellis-image-large'
$file = Join-Path (Get-Location) 'target/phase.py'
New-Item -ItemType Directory -Force target | Out-Null
& tools/colab_compile/pack.ps1 $repo $file fetch
Submit-CompilerPhase $file 1200
# Once the pinned weights verify, run a single batch.
& tools/colab_compile/pack.ps1 $repo $file build fp16 1 5
Submit-CompilerPhase $file 1800
# For the optional dense decoder sweep, use action sweep with 10800 seconds.
# Stop only the session you created after collecting the reports.
modelpnt session stop --session-id $sid --yes
modelpnt colab status
```

Only bundle trusted checkouts. The packer limits filenames and verifies file
integrity during transport. It cannot establish that a source file is safe.
The test action works without weights. The fetch action requires a public
adapter with a fetch function. Gated snapshots need an independently authorized
staging route. Never paste a token into a code file. Job stdout contains
summaries, while build logs, graphs and engine plans stay on the runtime.
No candidate is activated automatically.

## Transformer and sparse decoder checks

The [TRELLIS.2 compiler branch](https://github.com/ls-ads/modelpnt-trellis2/tree/codex/colab-compiler)
has a different checkpoint set. Set $repo to that checkout and repeat fetch
before these runs. Use a new output file for each phase and reuse the
existing session with enough remaining time. For example:

```powershell
& tools/colab_compile/pack.ps1 $repo $file flows
Submit-CompilerPhase $file 14000
```

The chain action checks just the structure flow. The flows action tests all
five towers in turn. Each uses 30 blocks, one synthetic denoising evaluation
per probe and separate intermediate states for each backend. These actions
report failures for excessive drift. Collect the JSON lines even for
rejected profiles, using colab show with --log-bytes 8000. A zero process
exit alone does not authorize production use.

## More checks

The same pack command accepts additional actions. The selected checkout
must include its matching compiler scripts. Fetch the public weights once
before using the TRELLIS.2 actions.

| Action | Repository | Scope |
| --- | --- | --- |
| fixture | modelpnt-dinov3 | One randomly initialized layer, batch one and two. No gated files. |
| conv | modelpnt-trellis2 | Every sparse ConvNeXt block at batch two on 512 sites. |
| decoder | modelpnt-trellis2 | Projection, subdivision and channel-to-space decoder stages. |

For reproducibility, record the checked-out revision, preview SHA-256, actual
accelerator, process exit code and JSON result lines. Each run consumes
part of the same lifetime. Lower the run allowance if less time remains.
Do not use a partially written report as a successful benchmark.

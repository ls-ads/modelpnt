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
| encodergrid | modelpnt-dinov3 | Compile and validate trained weights at batches 1, 2, 4, 8, 16 and 32. Use FP16 and level 3 for the A100 comparison. |
| encoder | modelpnt-dinov3 | Test all 24 layers with random weights and the selected precision, batch and builder level. This checks graph compatibility only. |
| fixture | modelpnt-dinov3 | One randomly initialized layer, batch one and two. No gated files. |
| conv | modelpnt-trellis2 | Every sparse ConvNeXt block at batch two on 512 sites. |
| decoder | modelpnt-trellis2 | Projection, subdivision and channel-to-space decoder stages. |

For reproducibility, record the checked-out revision, preview SHA-256, actual
accelerator, process exit code and JSON result lines. Each run consumes
part of the same lifetime. Lower the run allowance if less time remains.
Do not use a partially written report as a successful benchmark.

## Reproduce the A100 quality checks

Use the [structure decoder](https://github.com/ls-ads/modelpnt-trellis-image-large)
and the [full flows](https://github.com/ls-ads/modelpnt-trellis2/tree/codex/colab-compiler)
in separate checkouts. The commands above prepare one isolated runtime. After
bootstrap, run the fetch action for both repositories. Use these actions in
the order listed for the paired tests. They reuse private scratch files.
Submit one phase at a time. Save the stdout from each completed job locally.
The code-file preview verifies bytes. It cannot guarantee model quality.

| Action | Repository | What happens |
| --- | --- | --- |
| latents | modelpnt-trellis2 | Generate 32 unconditional 12-step latent tensors. |
| occupancy | modelpnt-trellis-image-large | Build, reload, compare occupied grids and check ORT on 64 probes. |
| replay | modelpnt-trellis-image-large | Compare batches 1 to 16 with native batch one including CUDA graph replay. |
| replay32 | modelpnt-trellis-image-large | Extend replay to a 32-item batch. |
| grids | modelpnt-trellis-image-large | Write private 32-cubed native, ORT and TensorRT masks. |
| geometry | modelpnt-trellis2 | Decode the three largest pooled disagreements and compare final cells and surfaces. |
| trajectories | modelpnt-trellis2 | Keep native masks and test shape and texture substitutions at three site counts. |

The trajectory action runs one example. The trajectories action runs
indices 20, 1, and 8 from the recorded grid. Geometry auto-selects its three examples, so indices
may differ across hardware. Inspect them before comparing results.
The other modelpnt-trellis2 comparisons are independent after fetch.

| Action | Study |
| --- | --- |
| attention | Compare first blocks with standard ONNX, FP16 and FP32 fused attention. |
| fused | Use FP16 ORT attention across all 30 blocks of each flow. |
| precision | Compare pre-export drift with FP32 ORT attention. |
| rotation | Compare native complex rotation with fused ORT rotary embedding. |
| routes | Build all five flows and search mixed schedules with a calibration margin. |

The tests do not require access to image-encoder or background-removal
weights. Conditioning is zero for the geometry experiments. These are
diagnostics for the public components and do not reproduce image-conditioned
generation. The geometry test uses a gather-based sparse convolution and a
tensor implementation of dual grid extraction. Treat cell changes as material
even when intermediate tensor norms pass. Keep single-item PyTorch for native
occupancy until the downstream impacts are acceptable.

Use `modelpnt colab show --colab-id ID --log-bytes 8000` to collect
results, including when a comparison rejects an optimization. Expensive
runs can exhaust available disk. Use a fresh session for additional sweeps
if necessary and regenerate its prerequisites. Previews, IDs and private
session information stay out of the public result files.

## Evidence and limitations

The [ordered flow comparison](https://github.com/ls-ads/modelpnt-trellis2/blob/codex/colab-compiler/compiler/results/ordered-flows.json)
found full-chain numerical drift even when all five-block groups passed
individually. The [geometry comparison](https://github.com/ls-ads/modelpnt-trellis2/blob/codex/colab-compiler/compiler/results/geometry.json)
shows the effect of changed occupancy cells. The
[12-step tests](https://github.com/ls-ads/modelpnt-trellis2/blob/codex/colab-compiler/compiler/results/trajectories.json)
keep native occupancy and evaluate smaller compiled substitutions. These
tests do not change any production runtime or activate a profile.

Colab control requests can be rate-limited. Keep the original local
database, preview hash and run ID. If a submission is unconfirmed, check
the session, allow time for the quota window to recover and reconcile the
identical request. Do not create a second runtime to resolve a missing
acknowledgment. Check process state and exit code separately from each
profile's reported quality. Review numerical metrics even for completed jobs.

## Trained encoder comparison

With an authorized, verified DINOv3 snapshot in the session's
`/content/modelpnt-compile/weights/<revision>` directory, select
`../modelpnt-dinov3` as the repository. Use the same helper as above.

```powershell
& tools/colab_compile/pack.ps1 ../modelpnt-dinov3 $file encodergrid fp16 1 3
Submit-CompilerPhase $file 2400
```

This action sweeps all six sizes regardless of the single batch argument.
Each size gets a fresh process. Plans are temporary. Save the per-size
JSON summaries with colab show before releasing the runtime. The sweep
continues past a rejected size and exits unsuccessfully if any size failed.
Check the measured output errors and compare the results to the matching
PyTorch batch. The generated input tensor differs across sizes. The sweep
does not test identical-image consistency between batch sizes.

## Paired photo experiment

Use a fresh, single-slot Colab A100 session. Follow the bootstrap and
submission procedure above. Use trusted builds from that same session
only. Never accept a TensorRT plan or report from an untrusted party.
The report check protects against accidental mismatches, not tampering.

1. Stage the reviewed snapshots described in modelpnt-rmbg2 and
   modelpnt-dinov3 under `/content/modelpnt-compile/weights/<revision>`.
   Keep account credentials local. Run the build phase on each checkout
   with FP16, batch 1 and builder level 3. Allow at least 1800 seconds
   per build. Check for a passing report and save the temporary directory
   name printed alongside each model ID.
2. Run fetch for modelpnt-trellis2 and modelpnt-trellis-image-large.
3. Run condition on modelpnt-rmbg2, then condition on modelpnt-dinov3.
   Set `-BuildDir` to the matching name from step 1. For example, using
   the local variables from the submission procedure above and the
   directory name recorded in `$maskBuild`:

```powershell
& tools/colab_compile/pack.ps1 ../modelpnt-rmbg2 $file condition -BuildDir $maskBuild
Submit-CompilerPhase $file 900
```

4. Run guided on modelpnt-trellis2, photomasks on
   modelpnt-trellis-image-large, and meshes on modelpnt-trellis2.
   Check every exit before submitting the next phase. Keep the same
   scratch directory and run the entire sequence in order. A failed
   job can leave an older intermediate on disk.
5. Save the JSON lines from colab show. Stop the session and verify
   release with colab status.

The inputs are two photographs from the pinned torchvision gallery.
The upstream 1024-pixel size limit, mask alpha conversion, tight square
crop and 512-pixel normalization precede DINOv3. Each branch uses its own
predicted masks and features. Reported encoder differences therefore
include preprocessing differences. The structure decoder stays native,
one input at a time. All three branches use the same diagnostic PyTorch
flow and sparse decoder code and matched noise. The final surface and
material differences measure propagation of the upstream changes.
This does not compare fully compiled generation, the production sparse
kernels, textured exports, or fidelity to known 3D ground truth.

To isolate occupancy, repeat the last phase with `fixedmeshes` instead
of `meshes`. That control uses the PyTorch branch's structure grid for
all three downstream runs while retaining each branch's own features
for shape and texture. It requires the native branch's earlier work.
Report the extra cost before considering this as a deployment option.

## Isolate compiled shape and texture denoising

The shared native photo route generates the dog and pottery references
without compiling either upstream dependency. Start with one fresh Colab
session using the bootstrap step above. Stage the two authorized weight
snapshots as for the paired photo experiment. Fetch the two public model
snapshots using the fetch phase. Run the following actions in order,
checking each exit before starting its dependent phase. Set $repo to the
indicated checkout and $action to the named phase.

| Checkout | Action | Result |
| --- | --- | --- |
| modelpnt-rmbg2 | nativephoto | Native crops |
| modelpnt-dinov3 | nativephoto | Native features |
| modelpnt-trellis2 | nativephoto | Native guided structure latents |
| modelpnt-trellis-image-large | nativephoto | Native binary occupancy |
| modelpnt-trellis2 | photoflow | Selected five-block groups |
| modelpnt-trellis2 | fullflow | All groups attempted |

```powershell
& tools/colab_compile/pack.ps1 $repo $file $action
Submit-CompilerPhase $file 1200
```

Adjust the last argument to 3600 for photoflow or 10800 for fullflow,
and check the remaining session lifetime before queueing. The run limit
includes building, warming, repeating and decoding. Query the job with
`modelpnt colab show --colab-id ID --log-bytes 8000`. Keep summary lines
before releasing the machine. Each image uses a fresh process and
temporary directory. Plans are discarded after the image comparison.
The reference tensors live under the session's reference directory and
are separate from the three-way mask and encoder comparison.

The full run shares a private TensorRT timing cache between same-shaped
groups of the same flow. Each group still builds its own engine. A
nonempty skipped list means some five-block groups used native PyTorch.
Review those entries before interpreting a time as a compiled result.
Per-backend repeatability does not prove agreement between backends.

## Compare structure schedules

Start with the four nativephoto actions above in the same session. Keep
the same CLI database and session ID. Run each pair of lines separately.
Wait for finished state and exit code zero before continuing.

```powershell
& tools/colab_compile/pack.ps1 ../modelpnt-trellis2 $file structureflow
Submit-CompilerPhase $file 7200

& tools/colab_compile/pack.ps1 ../modelpnt-trellis-image-large $file structuregrids
Submit-CompilerPhase $file 900

& tools/colab_compile/pack.ps1 ../modelpnt-trellis2 $file structuremeshes
Submit-CompilerPhase $file 3600
```

The flow action sets builder level 3, BF16 blocks and FP16 ONNX
attention internally. It builds two static batch sizes, 1 and 2.
The serial schedule evaluates one photo and one guidance branch at a time.
Guidance pairs both branches during guided steps. Photos pairs both
images with the same branch. Check for nine timing rows, nine grid rows
and sixteen mesh comparisons. Each timing measures a warm two-image
sampler run. Preserve stdout before releasing the runtime. Reject a
speed comparison if skipped groups conceal native fallback.

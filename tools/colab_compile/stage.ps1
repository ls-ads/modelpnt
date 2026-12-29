#requires -Version 7.2
# Stage a single checkpoint on an existing trusted session. Never pass an account key.
param(
    [Parameter(Mandatory)][ValidateSet('dinov3','rmbg2')][string]$Model,
    [Parameter(Mandatory)][ValidatePattern('^s-[0-9a-f]{12}$')][string]$SessionId,
    [Parameter(Mandatory)][string]$Database,
    [Parameter(Mandatory)][string]$Snapshot,
    [Parameter(Mandatory)][securestring]$FileGrant,
    [string]$Executable = 'modelpnt',
    [switch]$Submit
)
$ErrorActionPreference = 'Stop'
$pin = (Get-Content "$PSScriptRoot/gated.json" -Raw | ConvertFrom-Json -AsHashtable)[$Model.ToLowerInvariant()]
if ($pin.revision -cnotmatch '^[a-f0-9]{40}$') { throw 'Invalid descriptor' }
$databasePath = (Resolve-Path -LiteralPath $Database).Path
$binary = (Get-Command $Executable -CommandType Application | Select-Object -First 1).Source
$utf8 = [Text.UTF8Encoding]::new($false)
$blobs = [ordered]@{}
foreach ($name in $pin.blobs.Keys) {
    if ($name -cnotin 'config.json','BiRefNet_config.py','birefnet.py') { throw 'Unexpected source' }
    $path = Get-Item -LiteralPath (Join-Path $Snapshot $name)
    if ($path.Length -gt 1MB) { throw 'Unexpected file length' }
    $bytes = [IO.File]::ReadAllBytes($path.FullName)
    $header = $utf8.GetBytes("blob $($bytes.Length)" + [char]0)
    $digest = [Convert]::ToHexString([Security.Cryptography.SHA1]::HashData([byte[]]($header + $bytes)))
    if ($digest -ne $pin.blobs[$name]) { throw 'Source mismatch' }
    $blobs[$name] = [Convert]::ToBase64String($bytes)
}

$grant = ConvertFrom-SecureString $FileGrant -AsPlainText
$link = $grant -as [uri]
$hosts = 'us.aws.cdn.hf.co','cas-bridge.xethub.hf.co','cdn-lfs.hf.co','cdn-lfs-us-1.hf.co'
if (!$link.IsAbsoluteUri -or $link.Scheme -ne 'https' -or $link.Host -notin $hosts -or
    !$link.IsDefaultPort -or $link.UserInfo -or $link.Fragment -or $grant -match 'hf_[a-zA-Z0-9]{20,}' -or
    $link.Query -cnotmatch '[?&]Signature=[^&]+' -or $link.Query -cnotmatch '[?&]Expires=([0-9]{10})(&|$)') {
    throw 'Expected an expiring Hugging Face CDN grant'
}
$left = [long]$Matches[1] - [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
if ($left -lt 900 -or $left -gt 3900) { throw 'Grant lifetime outside staging window' }
$item = [ordered]@{pin=$pin;blobs=$blobs;link=$link.AbsoluteUri} | ConvertTo-Json -Compress -Depth 6
$encoded = [Convert]::ToBase64String($utf8.GetBytes($item))
$code = [IO.File]::ReadAllText("$PSScriptRoot/gated.py") + [char]10 + "receive('$encoded')"
$cli = @('--json','--db',$databasePath,'colab','run','--code','-','--session-id',$SessionId,
         '--exclusive','--detach','--max-run-s','900')
$preview = $code | & $binary @cli | ConvertFrom-Json
$newline = if ($IsWindows) { [string][char]13 + [char]10 } else { [string][char]10 }
$expected = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($utf8.GetBytes($code + $newline)))
if ($LASTEXITCODE -or !$preview.dry_run -or $preview.plan.session_id -cne $SessionId -or
    $preview.plan.renew -or $preview.plan.max_run_s -ne 900 -or $preview.plan.sha256 -ne $expected) {
    throw 'Staging preview mismatch'
}
if (!$Submit) {
    $preview.plan | Select-Object session_id,max_run_s,bytes,sha256
    return
}
$sessions = & $binary --json --db $databasePath session list | ConvertFrom-Json
$active = @($sessions.items | Where-Object { $_.session_id -ceq $SessionId })
if ($LASTEXITCODE -or $active.Count -ne 1 -or $active[0].state -ne 'running' -or
    $active[0].accelerator -notin 'A100','H100','G4' -or
    $active[0].accelerator -cne $preview.plan.runtimeSpec.accelerator -or
    $active[0].overdue -or $active[0].slots -ne 1) {
    throw 'Staging requires a matching running single-slot GPU session'
}
$job = $code | & $binary @cli --yes | ConvertFrom-Json
if ($LASTEXITCODE -or !$job.colab_id) { throw 'Unconfirmed submission. Reconcile the session before retrying.' }
$job | Select-Object session_id,colab_id,state

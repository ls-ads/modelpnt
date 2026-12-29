#requires -Version 7.2
# Read only aggregated create_runtime outcomes. Never request a runtime.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-z][a-z0-9-]{4,28}[a-z0-9]$')][string]$Project,
    [ValidateRange(1,24)][int]$Hours = 4
)
$ErrorActionPreference = 'Stop'

function Get-CreateOutcome([string]$Code) {
    switch -CaseSensitive ($Code) {
        '0'  { 'OK' }
        '3'  { 'INVALID_ARGUMENT' }
        '4'  { 'DEADLINE_EXCEEDED' }
        '7'  { 'PERMISSION_DENIED' }
        '8'  { 'RESOURCE_EXHAUSTED' }
        '9'  { 'FAILED_PRECONDITION' }
        '13' { 'INTERNAL' }
        '14' { 'UNAVAILABLE' }
        '16' { 'UNAUTHENTICATED' }
        default { 'UNKNOWN' }
    }
}

$end = [DateTime]::UtcNow
$startTime = $end.AddHours(-$Hours).ToString('yyyy-MM-ddTHH:mm:ssZ')
$endTime = $end.ToString('yyyy-MM-ddTHH:mm:ssZ')
$filter = 'metric.type="serviceruntime.googleapis.com/api/request_count" AND resource.labels.service="colaboratory.googleapis.com"'
$url = "https://monitoring.googleapis.com/v3/projects/$Project/timeSeries?interval.startTime=$startTime&interval.endTime=$endTime&filter=" + [Uri]::EscapeDataString($filter)
$handler = [Net.Http.HttpClientHandler]::new()
$handler.AllowAutoRedirect = $false
$client = [Net.Http.HttpClient]::new($handler)
$client.Timeout = [TimeSpan]::FromSeconds(45)
try {
    $bearer = & gcloud auth print-access-token --quiet 2>$null
    if ($LASTEXITCODE -or !$bearer) { throw 'No local sign-in' }
    $client.DefaultRequestHeaders.Authorization = [Net.Http.Headers.AuthenticationHeaderValue]::new('Bearer',$bearer.Trim())
    $client.DefaultRequestHeaders.Add('X-Goog-User-Project', $Project)
    $reply = $client.GetAsync($url).GetAwaiter().GetResult()
    if (!$reply.IsSuccessStatusCode) {
        Write-Warning "Monitoring returned HTTP $([int]$reply.StatusCode). No conclusion."
        return
    }
    $data = $reply.Content.ReadAsStringAsync().GetAwaiter().GetResult() | ConvertFrom-Json
    if ($data.nextPageToken) { throw 'Incomplete listing' }
    $items = foreach ($series in $data.timeSeries) {
        if ($series.resource.labels.method -notmatch '(^|[./])create_?runtime$') { continue }
        foreach ($point in $series.points) {
            [pscustomobject]@{
                WindowEndUtc = ([DateTimeOffset]$point.interval.endTime).UtcDateTime.ToString('u')
                Count = [int64]$point.value.int64Value
                Http = [int]$series.metric.labels.response_code
                Outcome = Get-CreateOutcome $series.metric.labels.grpc_status_code
            }
        }
    }
    if (!$items) { Write-Warning 'No recent allocation metrics. Data may be delayed.' }
    $items | Sort-Object WindowEndUtc -Descending
} catch {
    throw 'Could not read complete Colab metrics. Check local gcloud access and Monitoring Viewer permissions.'
} finally {
    $bearer = $null
    $client.Dispose()
}

param(
    [Parameter(Mandatory)][string]$Repository,
    [Parameter(Mandatory)][string]$Destination,
    [ValidateSet('test','fetch','build','sweep','chain','flows','decoder','fixture','conv')][string]$Action = 'test',
    [ValidateSet('fp32','fp16','bf16')][string]$Precision = 'fp16',
    [ValidateSet(1,2,4,8,16,32)][int]$Batch = 1,
    [ValidateRange(0,5)][int]$Level = 5
)
$ErrorActionPreference = 'Stop'
$base = (Resolve-Path -LiteralPath (Join-Path $Repository 'compiler')).Path
$files = [ordered]@{}
$names = @('adapter.py','engines.py','profiles.py','build.py','test_compiler.py','model.json','requirements.txt')
if (Test-Path -LiteralPath (Join-Path $base 'sparse.py')) { $names += 'sparse.py' }
if (Test-Path -LiteralPath (Join-Path $base 'expand.py')) { $names += 'expand.py' }
if ($Action -eq 'fixture') { $names += 'test_graph.py' }
if ($Action -eq 'conv') { $names += 'conv_grid.py' }
if ($Action -eq 'decoder') { $names += 'decoder_grid.py' }
if ($Action -eq 'flows') { $names += @('chain.py','all_flows.py') }
if ($Action -eq 'chain') { $names += 'chain.py' }
if ($Action -eq 'sweep') { $names += 'sweep.py' }
foreach ($name in $names) {
    $path = Join-Path $base $name
    $files[$name] = @((Get-FileHash -LiteralPath $path).Hash.ToLowerInvariant(),[Convert]::ToBase64String([IO.File]::ReadAllBytes($path)))
}
$json = ConvertTo-Json -InputObject $files -Compress
$bytes = [Text.Encoding]::UTF8.GetBytes($json)
$memory = [IO.MemoryStream]::new()
$gzip = [IO.Compression.GZipStream]::new($memory,[IO.Compression.CompressionMode]::Compress,$true)
try { $gzip.Write($bytes,0,$bytes.Length) } finally { $gzip.Dispose() }
$payload = [Convert]::ToBase64String($memory.ToArray())
$memory.Dispose()
$body = @"
from pathlib import Path
import base64, gzip, hashlib, json, subprocess, tempfile
root = Path('/content/modelpnt-compile')
python = root/'venv/bin/python'
files = json.loads(gzip.decompress(base64.b64decode('$payload', validate=True)))
src = Path(tempfile.mkdtemp(dir=root))
for name, (expected, encoded) in files.items():
    data = base64.b64decode(encoded, validate=True)
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('bundle checksum')
    (src/name).write_bytes(data)
pin = json.loads((src/'model.json').read_bytes())
weights = root/'weights'/pin['revision']
print(pin['model'], src.name, flush=True)
def execute(*args):
    with (src/'run.log').open('a') as log:
        rc = subprocess.call([python, '-B', *args], cwd=src, stdout=log, stderr=log)
    if rc:
        print('failed', rc, flush=True)
        raise RuntimeError('compiler subprocess')
execute('-m', 'unittest', 'discover')
print('tests passed', flush=True)
action = '$Action'
if action == 'fetch':
    execute('-c', 'import adapter,sys,pathlib; adapter.fetch(pathlib.Path(sys.argv[1]))', weights)
    print('verified', flush=True)
if action == 'fixture':
    execute('test_graph.py')
    print('synthetic graph tests passed', flush=True)
if action == 'conv':
    subprocess.run([python, '-B', 'conv_grid.py', weights, src/'conv'], cwd=src, check=True)
if action == 'decoder':
    subprocess.run([python, '-B', 'decoder_grid.py', weights, src/'decoder'], cwd=src, check=True)
if action == 'flows':
    subprocess.run([python, '-B', 'all_flows.py', weights, src/'flows'], cwd=src, check=True)
if action == 'chain':
    subprocess.run([python, '-B', 'chain.py', weights, src/'chain'], cwd=src, check=True)
if action == 'sweep':
    subprocess.run([python, '-B', 'sweep.py', weights, src/'sweep'], cwd=src, check=True)
if action == 'build':
    try:
        execute('build.py', '--weights', weights, '--out', src/'out', '--precision', '$Precision',
                '--batch', '$Batch', '--level', '$Level')
    finally:
        for path in (src/'out').glob('*/report.json'):
            r = json.loads(path.read_bytes())
            print(json.dumps({k:r[k] for k in ('state','error','failed_at','native','onnx','trt') if k in r}))
"@
[IO.File]::WriteAllText($Destination, $body.Replace("`r`n","`n")+"`n")

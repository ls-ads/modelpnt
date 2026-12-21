param(
    [Parameter(Mandatory)][string]$Repository,
    [Parameter(Mandatory)][string]$Destination,
    [ValidateSet('test','fetch','build')][string]$Action = 'test',
    [ValidateSet('fp32','fp16','bf16')][string]$Precision = 'fp16',
    [ValidateSet(1,2,4,8,16,32)][int]$Batch = 1,
    [ValidateRange(0,5)][int]$Level = 5
)
$ErrorActionPreference = 'Stop'
$base = (Resolve-Path -LiteralPath (Join-Path $Repository 'compiler')).Path
$files = [ordered]@{}
foreach ($name in 'adapter.py','engines.py','profiles.py','build.py','test_compiler.py','model.json','requirements.txt') {
    $path = Join-Path $base $name
    $files[$name] = @((Get-FileHash -LiteralPath $path).Hash.ToLowerInvariant(),[Convert]::ToBase64String([IO.File]::ReadAllBytes($path)))
}
$payload = ConvertTo-Json -InputObject $files -Compress
$body = @"
from pathlib import Path
import base64, hashlib, json, subprocess, tempfile
root = Path('/content/modelpnt-compile')
python = root/'venv/bin/python'
files = json.loads(r'''$payload''')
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

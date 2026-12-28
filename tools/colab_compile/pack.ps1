param(
    [Parameter(Mandatory)][string]$Repository,
    [Parameter(Mandatory)][string]$Destination,
    [ValidateSet('test','fetch','build','sweep','chain','flows','decoder','fixture','conv','occupancy','latents','routes','attention','grids','geometry','fused','replay','trajectory','precision','trajectories','rotation','replay32','encoder','encodergrid','condition','guided','photomasks','meshes','fixedmeshes','nativephoto','photoflow','fullflow','structureflow','structuregrids','structuremeshes')][string]$Action = 'test',
    [ValidateSet('fp32','fp16','bf16')][string]$Precision = 'fp16',
    [ValidateSet(1,2,4,8,16,32)][int]$Batch = 1,
    [ValidateRange(0,5)][int]$Level = 5,
    [ValidatePattern('^tmp[a-z0-9_]{8}$')][string]$BuildDir
)
$ErrorActionPreference = 'Stop'
$base = (Resolve-Path -LiteralPath (Join-Path $Repository 'compiler')).Path
$files = [ordered]@{}
$names = @('adapter.py','engines.py','profiles.py','build.py','test_compiler.py','model.json','requirements.txt')
if (Test-Path -LiteralPath (Join-Path $base 'sparse.py')) { $names += 'sparse.py' }
if (Test-Path -LiteralPath (Join-Path $base 'expand.py')) { $names += 'expand.py' }
if ($Action -in 'fixture','encoder') { $names += 'test_graph.py' }
if ($Action -eq 'latents') { $names += @('chain.py','latents.py') }
if ($Action -eq 'occupancy') { $names += @('occupancy.py','reload_build.py','qualify_ort.py') }
if ($Action -eq 'conv') { $names += 'conv_grid.py' }
if ($Action -eq 'decoder') { $names += 'decoder_grid.py' }
if ($Action -in 'trajectory','trajectories','photoflow','fullflow') { $names += @('chain.py','geometry.py','routing.py','compare_geometry.py','trajectory.py') }
if ($Action -eq 'rotation') { $names += @('chain.py','rotation_grid.py') }
if ($Action -eq 'precision') { $names += @('chain.py','precision.py') }
if ($Action -eq 'geometry') { $names += @('chain.py','geometry.py','compare_geometry.py') }
if ($Action -in 'replay','replay32') { $names += @('reload_build.py','replay.py') }
if ($Action -eq 'grids') { $names += @('reload_build.py','grid_inputs.py') }
if ($Action -eq 'attention') { $names += 'attention_grid.py' }
if ($Action -eq 'routes') { $names += @('chain.py','all_flows.py','routing.py') }
if ($Action -in 'flows','fused') { $names += @('chain.py','all_flows.py') }
if ($Action -eq 'chain') { $names += 'chain.py' }
if ($Action -eq 'sweep') { $names += 'sweep.py' }
if ($Action -in 'guided','meshes','fixedmeshes') { $names += @('chain.py','geometry.py','compare_geometry.py','photographs.py','test_guidance.py') }
if ($Action -in 'structureflow','structuremeshes') {
    $names += @('chain.py','geometry.py','routing.py','compare_geometry.py','trajectory.py',
                'structure_routes.py','test_structure_routes.py','test_guidance.py')
}
if ($Action -eq 'structuremeshes') { $names += @('structure_meshes.py','test_structure_meshes.py') }
if ($Action -eq 'structuregrids') { $names += @('structure_compare.py','test_structure_compare.py') }
if ($Action -eq 'photomasks') { $names += 'photo_masks.py' }
if ($Action -eq 'nativephoto') {
    if (Test-Path -LiteralPath (Join-Path $base 'photographs.py')) {
        $names += @('chain.py','geometry.py','compare_geometry.py','photographs.py','test_guidance.py')
    } elseif (Test-Path -LiteralPath (Join-Path $base 'photo_masks.py')) {
        $names += 'photo_masks.py'
    }
}
if ($Action -in 'condition','nativephoto') {
    if ($Action -eq 'condition' -and !$BuildDir) { throw 'Specify the trusted session build directory' }
    $helper = Join-Path $PSScriptRoot 'condition.py'
    $files['condition.py'] = @((Get-FileHash -LiteralPath $helper).Hash.ToLowerInvariant(),[Convert]::ToBase64String([IO.File]::ReadAllBytes($helper)))
}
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
if action == 'encodergrid':
    if pin['model'] != 'facebook/dinov3-vitl16-pretrain-lvd1689m':
        raise ValueError('expected DINOv3')
    failed = []
    for size in (1, 2, 4, 8, 16, 32):
        with tempfile.TemporaryDirectory(dir=src) as out:
            try:
                execute('build.py', '--weights', weights, '--out', out, '--precision', '$Precision',
                        '--batch', str(size), '--level', '$Level')
            except RuntimeError:
                failed.append(size)
            row = dict(batch=size, state='missing')
            for path in Path(out).glob('*/report.json'):
                r = json.loads(path.read_bytes())
                row.update(state=r['state'], precision=r['profile']['precision'], level=r['profile']['level'])
                for key in ('native','onnx','trt'):
                    scores = r.get(key, {})
                    row[key] = {k: scores[k] for k in ('state','cuda_median_ms','items_per_second','error') if k in scores}
                    if scores.get('parity'):
                        row[key]['max_l2'] = max(v['relative_l2_max'] for v in scores['parity'])
                        row[key]['min_cosine'] = min(v['cosine_min'] for v in scores['parity'])
            print(json.dumps(row), flush=True)
    if failed:
        raise RuntimeError('rejected batches '+str(failed))
if action == 'encoder':
    with (src/'encoder.log').open('w') as log:
        subprocess.run([python, '-B', 'test_graph.py', '--depth', '24', '--batch', '$Batch',
                        '--precision', '$Precision', '--level', '$Level'], cwd=src, stderr=log, check=True)
if action in ('guided','meshes','fixedmeshes'):
    subprocess.run([python, '-B', 'photographs.py', action, weights, root, src/'meshes'], cwd=src, check=True)
if action == 'photomasks':
    subprocess.run([python, '-B', 'photo_masks.py', weights, root], cwd=src, check=True)
if action == 'nativephoto':
    work = root/'reference'
    work.mkdir(exist_ok=True)
    if pin['model'] == 'microsoft/TRELLIS.2-4B':
        args = ['photographs.py', 'nativephoto', weights, work, src/'unused']
    elif pin['model'] == 'microsoft/TRELLIS-image-large':
        args = ['photo_masks.py', weights, work, 'native']
    elif pin['model'] in ('briaai/RMBG-2.0', 'facebook/dinov3-vitl16-pretrain-lvd1689m'):
        args = ['condition.py', weights, 'native', work]
    else:
        raise ValueError('unexpected model')
    subprocess.run([python, '-B', *args], cwd=src, check=True)
    print('reference phase finished', flush=True)
if action == 'condition':
    if pin['model'] not in ('briaai/RMBG-2.0', 'facebook/dinov3-vitl16-pretrain-lvd1689m'):
        raise ValueError('unexpected encoder')
    subprocess.run([python, '-B', 'condition.py', weights, root/'$BuildDir', root], cwd=src, check=True)
if action == 'fixture':
    execute('test_graph.py')
    print('synthetic graph tests passed', flush=True)
if action == 'latents':
    subprocess.run([python, '-B', 'latents.py', weights, root/'unconditional.safetensors'], cwd=src, check=True)
if action == 'occupancy':
    execute('build.py', '--weights', weights, '--out', src/'out', '--precision', 'fp16',
            '--batch', '1', '--level', '3')
    report, = (src/'out').glob('*/report.json')
    for test in ('reload_build.py', 'occupancy.py', 'qualify_ort.py'):
        args = [] if test == 'reload_build.py' else [root/'unconditional.safetensors']
        with (src/'validation.log').open('a') as log:
            subprocess.run([python, '-B', test, report.parent, weights, *args],
                           cwd=src, stderr=log, check=True)
if action == 'conv':
    subprocess.run([python, '-B', 'conv_grid.py', weights, src/'conv'], cwd=src, check=True)
if action == 'decoder':
    subprocess.run([python, '-B', 'decoder_grid.py', weights, src/'decoder'], cwd=src, check=True)
if action == 'replay32':
    subprocess.run([python, '-B', 'replay.py', weights, root/'unconditional.safetensors', src/'batches', '32'],
                   cwd=src, check=True)
if action == 'replay':
    subprocess.run([python, '-B', 'replay.py', weights, root/'unconditional.safetensors', src/'batches'],
                   cwd=src, check=True)
if action == 'grids':
    execute('build.py', '--weights', weights, '--out', src/'out', '--precision', 'fp16',
            '--batch', '1', '--level', '3')
    report, = (src/'out').glob('*/report.json')
    with (src/'grids.log').open('w') as log:
        subprocess.run([python, '-B', 'grid_inputs.py', report.parent, weights, root/'unconditional.safetensors',
                        root/'pooled.safetensors'], cwd=src, stderr=log, check=True)
if action == 'structureflow':
    with (src/'structure.log').open('w') as dst, tempfile.TemporaryDirectory(dir=src) as scratch:
        subprocess.run([python, '-B', 'structure_routes.py', weights, root/'reference', scratch],
                       cwd=src, stderr=dst, check=True)
if action == 'structuremeshes':
    with tempfile.TemporaryDirectory(dir=src) as scratch:
        subprocess.run([python, '-B', 'structure_meshes.py', weights, root/'reference', Path(scratch)/'meshes'],
                       cwd=src, check=True)
if action == 'structuregrids':
    subprocess.run([python, '-B', 'structure_compare.py', weights, root/'reference'], cwd=src, check=True)
if action in ('photoflow','fullflow'):
    work = root/'reference'
    extra = ['full'] if action == 'fullflow' else []
    for idx in ('0','1'):
        print('building', action, idx, flush=True)
        log = src/('sample'+idx+'.log')
        with log.open('w') as dst, tempfile.TemporaryDirectory(dir=src) as scratch:
            subprocess.run([python, '-B', 'trajectory.py', weights, work/'photo-masks.safetensors',
                            scratch, idx, work/'features.safetensors', *extra],
                           cwd=src, stderr=dst, check=True)
if action == 'trajectories':
    for idx in ('20', '1', '8'):
        path = src/('path'+idx+'.log')
        with path.open('w') as log:
            rc = subprocess.call([python, '-B', 'trajectory.py', weights, root/'pooled.safetensors',
                                  src/('path'+idx), idx], cwd=src, stderr=log, stdout=log)
        for line in path.read_text(errors='ignore').splitlines():
            if line.startswith('{"backend":'):
                print(line, flush=True)
        if rc:
            raise RuntimeError('trajectory group failed')
if action == 'trajectory':
    with (src/'trajectory.log').open('w') as log:
        rc = subprocess.call([python, '-B', 'trajectory.py', weights, root/'pooled.safetensors', src/'trajectory'],
                             cwd=src, stderr=log, stdout=log)
    for line in (src/'trajectory.log').read_text(errors='ignore').splitlines():
        if line.startswith('{"backend":'):
            print(line)
    if rc:
        raise RuntimeError('trajectory check failed')
if action == 'rotation':
    with (src/'rotation.log').open('w') as log:
        subprocess.run([python, '-B', 'rotation_grid.py', weights], cwd=src, stderr=log, check=True)
if action == 'precision':
    with (src/'precision.log').open('w') as log:
        subprocess.run([python, '-B', 'precision.py', weights], cwd=src, stderr=log, check=True)
if action == 'geometry':
    with (src/'geometry.log').open('w') as log:
        subprocess.run([python, '-B', 'geometry.py', weights, root/'pooled.safetensors', src/'scene'],
                       cwd=src, stderr=log, check=True)
        subprocess.run([python, '-B', 'compare_geometry.py', src/'scene'], cwd=src, stderr=log, check=True)
if action == 'attention':
    with (src/'attention.log').open('w') as log:
        subprocess.run([python, '-B', 'attention_grid.py', weights, src/'attention'],
                       cwd=src, stderr=log, check=True)
if action == 'routes':
    failures = []
    for tool in ('all_flows.py', 'routing.py'):
        with (src/'routing.log').open('a') as log:
            rc = subprocess.call([python, '-B', tool, weights, src/'flows'], cwd=src, stderr=log)
        if rc:
            failures.append(tool)
    if failures:
        raise RuntimeError('unqualified profiles in '+','.join(failures))
if action == 'fused':
    with (src/'fused.log').open('w') as log:
        subprocess.run([python, '-B', 'all_flows.py', weights, src/'flows', 'fp16'],
                       cwd=src, stderr=log, check=True)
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

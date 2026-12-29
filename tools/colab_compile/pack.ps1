param(
    [Parameter(Mandatory)][string]$Repository,
    [Parameter(Mandatory)][string]$Destination,
    [ValidateSet('test','fetch','build','sweep','chain','flows','decoder','fixture','conv','occupancy','latents','routes','attention','grids','geometry','fused','replay','trajectory','precision','trajectories','rotation','replay32','encoder','encodergrid','condition','guided','photomasks','meshes','fixedmeshes','nativephoto','photoflow','fullflow','structureflow','structuregrids','structuremeshes','tailflow','tailgrids','tailmeshes','surfaces','gatedcheck','crop1024','photos512','photos1024','mha512','mha1024','width512','width1024')][string]$Action = 'test',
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
if ($Action -in 'structureflow','structuremeshes','tailflow','tailmeshes') {
    $names += @('chain.py','geometry.py','routing.py','compare_geometry.py','trajectory.py',
                'structure_routes.py','test_structure_routes.py','test_guidance.py')
}
if ($Action -in 'tailflow','tailmeshes') { $names += @('structure_tail.py','test_structure_tail.py') }
if ($Action -in 'structuremeshes','tailmeshes') { $names += @('structure_meshes.py','test_structure_meshes.py') }
if ($Action -in 'structuregrids','tailgrids') { $names += @('structure_compare.py','test_structure_compare.py') }
if ($Action -eq 'photomasks') { $names += 'photo_masks.py' }
if ($Action -eq 'nativephoto') {
    if (Test-Path -LiteralPath (Join-Path $base 'photographs.py')) {
        $names += @('chain.py','geometry.py','compare_geometry.py','photographs.py','test_guidance.py')
    } elseif (Test-Path -LiteralPath (Join-Path $base 'photo_masks.py')) {
        $names += 'photo_masks.py'
    }
}
if ($Action -in 'photos512','photos1024','mha512','mha1024','width512','width1024') { $names += @('photo_grid.py','test_photo_grid.py') }
if ($Action -in 'condition','nativephoto','crop1024') {
    if ($Action -eq 'condition' -and !$BuildDir) { throw 'Specify the trusted session build directory' }
    $helper = Join-Path $PSScriptRoot 'condition.py'
    $files['condition.py'] = @((Get-FileHash -LiteralPath $helper).Hash.ToLowerInvariant(),[Convert]::ToBase64String([IO.File]::ReadAllBytes($helper)))
}
if ($Action -eq 'gatedcheck') {
    foreach ($name in 'gated.py','gated_checks.py','gated.json') {
        $helper = Join-Path $PSScriptRoot $name
        $files[$name] = @((Get-FileHash -LiteralPath $helper).Hash.ToLowerInvariant(),[Convert]::ToBase64String([IO.File]::ReadAllBytes($helper)))
    }
}
if ($Action -eq 'surfaces') {
    if (!$BuildDir) { throw 'Specify the trusted mesh job directory' }
    $names = @('model.json')
    foreach ($name in 'surfaces.py','surface_checks.py','../eval3d/evaluate.py','../eval3d/requirements.txt') {
        $helper = Join-Path $PSScriptRoot $name
        $files[(Split-Path $name -Leaf)] = @((Get-FileHash -LiteralPath $helper).Hash.ToLowerInvariant(),[Convert]::ToBase64String([IO.File]::ReadAllBytes($helper)))
    }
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
action = '$Action'
if action == 'surfaces':
    inputs = root/'$BuildDir'/'meshes'
    if not (inputs.parent/'mesh.complete').is_file():
        raise ValueError('missing completed mesh job')
    uv = root/'installer/bin/uv'
    python = src/'eval/bin/python'
    with (src/'run.log').open('a') as log:
        subprocess.run([uv,'venv','--python',root/'venv/bin/python',python.parents[1]],
                       stdout=log, stderr=log, check=True)
        subprocess.run([uv,'pip','install','--python',python,'-r',src/'requirements.txt','safetensors==0.6.2'],
                       stdout=log, stderr=log, check=True)
    execute('-m', 'unittest', 'surface_checks')
    subprocess.run([python,'-B','surfaces.py',inputs], cwd=src, check=True)
else:
    execute('-m', 'unittest', 'discover')
    if action == 'gatedcheck':
        execute('-m', 'unittest', 'gated_checks')
print('tests passed', flush=True)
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
if action in ('guided','meshes','fixedmeshes','photomasks'):
    work = root
    if '$BuildDir':
        build = root/'$BuildDir'
        work = build/'replay-$Batch'
        if action == 'guided':
            prepare = '''
import sys
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file
source, serial, dest = map(Path, sys.argv[1:])
data = load_file(str(source))
native = load_file(str(serial))["native"]
if set(data) != {"onnx","trt","native"} or any(
        v.shape != (2,1029,1024) or not torch.isfinite(v).all() for v in [native,*data.values()]):
    raise ValueError("expected complete 512 features")
if source.name == "photos-1.safetensors" and not torch.equal(data["native"], native):
    raise ValueError("serial encoder reference changed")
if source.name != "photos-1.safetensors":
    single = load_file(str(source.with_name("photos-1.safetensors")))
    if not torch.equal(single["native"], native):
        raise ValueError("mismatched reference photo set")
data["native"] = native
dest.mkdir(exist_ok=False)
save_file(data, str(dest/"features.safetensors"))
'''
            subprocess.run([python,'-B','-c',prepare,build/'out'/'photos-$Batch.safetensors',
                            root/'reference'/'features.safetensors',work], cwd=src, check=True)
    if action == 'photomasks':
        subprocess.run([python, '-B', 'photo_masks.py', weights, work], cwd=src, check=True)
    else:
        subprocess.run([python, '-B', 'photographs.py', action, weights, work, src/'meshes'], cwd=src, check=True)
        if action in ('meshes','fixedmeshes') and '$BuildDir':
            for i in (0,1):
                (src/'meshes'/f'{i}-native.safetensors').rename(src/'meshes'/f'{i}-native_serial.safetensors')
            (src/'mesh.complete').touch()
if action == 'crop1024':
    if pin['model'] != 'briaai/RMBG-2.0':
        raise ValueError('expected mask adapter')
    work = root/'reference1024'
    work.mkdir(exist_ok=True)
    subprocess.run([python, '-B', 'condition.py', weights, 'native', work, '1024'], cwd=src, check=True)
    print('native 1024 crops ready', flush=True)
if action in ('photos512','photos1024','mha512','mha1024','width512','width1024'):
    if pin['model'] != 'facebook/dinov3-vitl16-pretrain-lvd1689m':
        raise ValueError('expected trained encoder')
    size = '1024' if action.endswith('1024') else '512'
    attention = 'standard' if action.startswith('photos') else 'fp16'
    batches = [1, 2]
    if action.startswith('width'):
        batches += [4, 8] if size == '1024' else [4, 8, 16, 32]
    work = root/('reference' if size == '512' else 'reference1024')
    with (src/'photo.log').open('w') as dst:
        for batch in batches:
            print('building encoder', size, batch, flush=True)
            subprocess.run([python, '-B', 'photo_grid.py', weights, src/'out', work/'crops.safetensors',
                            size, str(batch), '$Level', attention], cwd=src, stderr=dst, check=True)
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
suite = 'tail' if action.startswith('tail') else 'structure'
if action in ('structureflow', 'tailflow'):
    script = 'structure_tail.py' if suite == 'tail' else 'structure_routes.py'
    with (src/'structure.log').open('w') as dst, tempfile.TemporaryDirectory(dir=src) as scratch:
        subprocess.run([python, '-B', script, weights, root/'reference', scratch],
                       cwd=src, stderr=dst, check=True)
if action in ('structuremeshes', 'tailmeshes'):
    subprocess.run([python, '-B', 'structure_meshes.py', weights, root/'reference', src/'meshes', suite],
                   cwd=src, check=True)
    (src/'mesh.complete').touch()
if action in ('structuregrids', 'tailgrids'):
    subprocess.run([python, '-B', 'structure_compare.py', weights, root/'reference', suite], cwd=src, check=True)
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

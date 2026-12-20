# Private TRELLIS runtime bootstrap

BATCH-043 pilot. This small image checks a private **complete, already installed**
TRELLIS.2 512 runtime mounted read-only at its original Linux path. It never
downloads files, accepts commands from the network, listens on a port or starts
a rental. The CPU path verifies the inventory. Inference still requires the
specific NVIDIA target. No generalized CPU backend or startup gain is claimed.

## Inputs and trust

Only seal a trusted, offline, owner-controlled assembly. A matching digest
proves identity and cannot establish that a Python executable, model or source
is safe. This pilot is restricted to research and evaluation. Never distribute
private runtime mounts, weights or wheels with this image.

* Prepare a clean Linux x86-64 root with the managed `env/bin/python`, its
  backing interpreter and libraries, `trellis/trellis2`, and the current
  recipe scripts flattened under `scripts/` as in the session staging layout.
  Include `trellis_pack.py` from the same reviewed source revision. The startup
  probe and CuMesh and FlexGEMM smoke programs come from that verified file.
* Include `weights/pipeline.json` and its staged offline files. Use the recipe's
  normal install and weight preparation first. Preserve the absolute path used
  by the virtual environment and pipeline. Keep internal links inside the
  mount. Remove unrelated files, secrets and transient caches before sealing.
  A six-wheel native archive alone is insufficient.
* Supply the matching native build `install-check.json` with a passed operator
  smoke result. Keep the generated manifest outside the runtime. Record its
  digest independently in trusted local configuration. Never trust a digest
  supplied by an artifact host.
* Use a separately mounted private writable session directory for the
  supervisor, its staged job metadata and outputs. The session controller
  owns this directory and the provider deadline. Never expose it to another
  tenant. The work directory in the metadata must be the verified runtime root.

## Offline commands

From a trusted checkout at the original mount point, replace the example
paths and digest. The first command creates a new manifest without overwriting
existing files. Do not run seal when verifying an incoming runtime.

~~~sh
python3 -I -B tools/runtime/bootstrap.py seal --root /opt/trellis --receipt /private/install-check.json --manifest /private/runtime.json
python3 -I -B tools/runtime/bootstrap.py verify --root /opt/trellis --manifest /private/runtime.json --sha256 TRUSTED_DIGEST
python3 -I -B tools/runtime/bootstrap.py smoke --root /opt/trellis --manifest /private/runtime.json --sha256 TRUSTED_DIGEST
~~~

The version 1 JSON manifest binds the recipe name, absolute root, native pack
fingerprint and inventory. The inventory hash covers a sorted depth-first
sequence of compact JSON lines. Each line records a relative path, type and
either the file length and SHA-256 or an internal symlink target. All regular
files count, including additional Python modules. Checks reject special files,
broken links, links outside the root, more than 500,000 entries or over 256 GiB.
The root must be immutable throughout verification and execution. Full hashing
can be expensive. Record this cost as part of cold and warm preparation.

The CLI emits one JSON object per completed stage with cumulative elapsed
milliseconds. An error exits with code 1 and a generic stage rejection.
`verify` does not execute runtime code. `smoke` additionally checks the actual
managed interpreter, torch, CUDA, glibc, C++ ABI, driver and RTX 4090 SM 8.9
against the sealed fingerprint, then runs the native sparse and mesh checks.
Operator smoke is distinct from complete model readiness.

## Container and resident handoff

Supply a reviewed, digest-pinned slim Python 3.10+ Linux image compatible with
the installed runtime's glibc and shared libraries. Use the small build context
below. No provider authentication belongs in the container. There is no default
image tag or automatic runtime download.

~~~sh
docker build --build-arg PYTHON_BASE=REGISTRY/IMAGE@sha256:DIGEST -t modelpnt-runtime-local tools/runtime
docker run --rm --read-only --network none --cap-drop ALL --security-opt no-new-privileges --tmpfs /tmp -v /opt/trellis:/opt/trellis:ro -v /private/runtime.json:/runtime.json:ro modelpnt-runtime-local verify --root /opt/trellis --manifest /runtime.json --sha256 TRUSTED_DIGEST
~~~

For GPU smoke, add `--gpus device=0` before the image and select `smoke`.
The NVIDIA container runtime must mount the matching driver libraries and
`nvidia-smi`. Use an isolated temporary filesystem for kernel caches. The
unprivileged worker UID is 65532. Supply appropriate read or write access to
the respective mounts.

Only a trusted local controller should opt into `serve`. Add a separate writable
session mount at the session's original absolute path, use the same arguments
as `smoke`, and add `--session /absolute/path/ps-0123456789ab`. Supply an
existing SSH-files preparation job and session record, one slot, alpha-only
background, no bucket, no active resident and a bounded stop time. After
verification the bootstrap replaces itself with the fixed resident
`scripts/run.py --serve` command. The real readiness signal is the existing
`resident.json` record with state `ready`. The supervisor still owns job
admission and termination. Never start two resident processes for one session.
This is a standalone pilot and does not change the default launch path.

On rejection stop and inspect the local stage record. The original stock
recipe remains an explicitly selectable fallback. No silent recompilation or
automatic provider retry occurs.

## Verification

~~~sh
python -B -m unittest discover -s tests -p 'test_runtime*.py'
~~~

Tests use a temporary fixture, a real verification subprocess and mocked GPU
probes and process handoff. A local Podman build with docker.io/library/python@sha256:868a6a1e674d0095a1d8b8c1521a647d7fe811ce10f30a25cad6ab056e921411
occupied 134,627,486 bytes including its Python base. With all capabilities
dropped, networking disabled and a read-only root, UID 65532 sealed a
synthetic fixture, verified it and rejected a same-length mutation. This
checks the CPU verifier. The full mounted NVIDIA environment, shared
libraries and GLB path still need a separate deployment test.

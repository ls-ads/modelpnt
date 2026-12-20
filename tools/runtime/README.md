# Private TRELLIS runtime bootstrap

BATCH-043 and BATCH-045 pilot. This small image checks a private **complete, already installed**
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
  recipe and supervisor sources. Run `python -B tools/runtime/stage.py /opt/trellis`
  from a reviewed checkout to add fresh `scripts/` and `supervisor/` folders.
  Place the managed interpreter inside the assembly at install time, for
  example by setting `UV_PYTHON_INSTALL_DIR` inside the root. The startup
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
  tenant. Set the work directory to the session's `work` child.
  The writable session and immutable runtime must have disjoint paths.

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

Only a trusted local controller should opt into `serve`. Use the same
arguments as `smoke`, add a private writable mount and supply
`--session /absolute/path/ps-0123456789ab`. Start with exactly two entries
in the new mount. The first is the controller's stock `session.json` for a
single-slot SSH-files resident with a bounded lifetime, no bucket or
prebuilt image, owner-accepted output and alpha-only background. The second
is `weights/dino/` with the three regular files pinned by the sealed
`recipe.ini`. Keep this directory and all job metadata under exclusive
controller ownership. Anyone able to change the queue can run code as the
worker. Never mount a credential directory or expose this queue to clients.

The bootstrap checks the DINO files and local checkpoint stems, copies the
pipeline configuration with the new DINO location into `work/weights`, and
links the installed dependencies and checkpoints from the read-only mount.
It starts the existing supervisor with a sealed preparation step. Only a
matching resident PID, session ID and weight identity in the ready state
allow the supervisor to publish `prepare/out/prepared.json`. Use the
existing supervisor's `--status` and `--job` file interface from the
trusted controller. The idle and lifetime guards release the resident.
Keep the provider lifetime guard in place independently. Do not run the
default supervisor concurrently. This standalone pilot does not change
the default launch path or provision a remote mount.

On rejection stop and inspect the local stage record. The original stock
recipe remains an explicitly selectable fallback. No silent recompilation or
automatic provider retry occurs.

## Verification

~~~sh
python -B -m unittest discover -s tests -p 'test_runtime*.py'
~~~

For a local Linux container test, build as above with tag
`localhost/modelpnt-bootstrap:pilot` using Podman. Run
`python -B tests/runtime_container.py` from the checkout. The test sends
only the allowlisted sources and fixture by standard input. No host mount
or GPU is needed.

The local build with docker.io/library/python@sha256:868a6a1e674d0095a1d8b8c1521a647d7fe811ce10f30a25cad6ab056e921411
occupied 134,632,606 bytes including its Python base. With capabilities
dropped, networking disabled and a read-only container root, UID 65532
ran the real queue and launcher using a temporary synthetic assembly,
stub GPU probes and a CPU model double. The test rejected changed DINO
bytes, reached resident readiness, rejected an unsupported queued job
in the recipe, released on idle, reaped the child, checked the inventory
and refused replay. The full mounted NVIDIA environment, shared libraries,
successful image generation and startup timing remain unverified.

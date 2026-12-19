# Rust worker

A persistent Compute Engine VM that builds, tests and lints Rust workspaces with warm caches, and renders GLB files to images. It takes task manifests from one Cloud Storage bucket and writes status, logs, results and artifacts back to it. It opens no port, and Modelpnt never needs SSH. This folder holds the VM side only: `runner.py` is the loop, `render_glb.py` is the script Blender runs for `render-glb`, `startup.sh` prepares the machine at every boot. Nothing here creates, starts or stops a VM.

The runner follows the worker task protocol, version 1. A manifest names a recipe (`rust-build`, `rust-test`, `rust-clippy` or `render-glb`) and validated params. It never carries a command line: every argv is assembled in `runner.py`, values are joined to their flag with `=`, and no shell is involved. An unknown recipe, param or value ends the task with state `refused` and a reason. So do a missing snapshot, a wrong SHA-256, and an archive holding a link, a device, an absolute path or `..`. The `x86_64-pc-windows-msvc` target is refused; `x86_64-pc-windows-gnu` is built with mingw-w64 and its binaries are uploaded with `.exe`.

## Metadata attributes

| attribute | meaning | default |
|---|---|---|
| `mp-bucket` | bucket holding the queue | required |
| `mp-prefix` | folder inside the bucket | `mp` |
| `mp-worker` | worker name, as in `queue/<worker>/` | the instance name |
| `mp-idle-shutdown-s` | seconds without a task before power-off; `0` never powers off | `900` |
| `mp-rust-toolchain` | toolchain installed by `startup.sh` | `1.100.1` |
| `mp-runner-sha256` | optional pin: the fetched `runner.py` must have this SHA-256 | unset |

For a local trial the runner reads `MP_BUCKET`, `MP_PREFIX`, `MP_WORKER` and `MP_IDLE_SHUTDOWN_S` before the metadata server, and `MP_WORK_DIR` in place of `/work`.

## Disk and user layout

The boot disk holds the system. The data disk (device name `mp-work`) is formatted once as ext4 and mounted at `/work`; it survives stops and holds everything worth keeping warm.

~~~
/work/<workspace>/src      the unpacked snapshot, replaced by every task
/work/<workspace>/target   CARGO_TARGET_DIR, kept between tasks
/work/_cargo               shared CARGO_HOME (registry, git checkouts, rustup shims)
/work/_rustup              toolchains
/work/_sccache             sccache store, used only when the binary is installed
/work/_tmp                 downloads and the log of the running task
/work/_blender             the pinned Blender, unpacked once, and render_glb.py
/opt/mp-runner/runner.py   owned by root, fetched from gs://<bucket>/<prefix>/runner/runner.py at boot
~~~

Shared folders start with `_`, which a workspace name cannot. The runner and every build run as the non-root user `mp`. Its only sudo right is `/sbin/shutdown -h now`. A recipe gets a fresh environment built by the runner, not the runner's own.

sccache is installed only once `SCCACHE_SHA256` in `startup.sh` holds the checksum of the pinned release tarball. It ships empty, so sccache is skipped until someone checks a download and fills it in. The runner sets `RUSTC_WRAPPER` only when the binary exists.

## Rendering

`render-glb` runs one headless Blender per `.glb` file in the snapshot, with Cycles on the CPU. The runner fetches Blender `4.5.18` for Linux the first time, from download.blender.org or, when that host refuses, one of its mirrors, and keeps it only if the archive's SHA-256 is the one pinned in `runner.py`. Each file is copied in as `source.glb` before Blender sees it, so no path from the snapshot reaches a command line. `startup.sh` installs the system libraries Blender loads.

`render_glb.py` is fetched by the runner from `gs://BUCKET/mp/runner/render_glb.py` and must match `RENDER_SCRIPT_SHA256` in `runner.py`; `test_runner.py` checks that the pin matches this folder's copy.

## Updating the runner

The VM fetches `runner.py` at every boot, so an update is an upload and a restart. Upload both Python files, update the startup script and the optional pin, then start the VM (or reset it if it is running a task you do not need):

~~~sh
gcloud storage cp runner.py render_glb.py gs://BUCKET/mp/runner/
gcloud compute instances add-metadata build-1 --project=PROJECT --zone=ZONE \
  --metadata=mp-runner-sha256=$(sha256sum runner.py | cut -d' ' -f1) \
  --metadata-from-file=startup-script=startup.sh
gcloud compute instances start build-1 --project=PROJECT --zone=ZONE
~~~

## Security posture

- The VM's service account should hold object read and write on this one bucket and nothing else. The instance scope is limited to storage read/write as a second fence.
- No inbound access is needed: add no firewall rule and no SSH key for it. The VM needs outbound HTTPS for apt, rustup, crates.io, Cloud Storage and, for `render-glb`, Blender's download host or its mirrors.
- Cargo runs build scripts and proc macros from the snapshot, so anyone who can write to the bucket can run code as `mp` on this VM, and could also replace `runner.py` there. Keep write access to the bucket as narrow as the right to submit work. `mp-runner-sha256` pins the runner if wanted.
- The access token comes from the metadata server and is never logged or written to the bucket. Storage failures are reported as a status code only.

## Creating the VM

The lead does this once, after uploading `runner.py` to `gs://BUCKET/mp/runner/runner.py`.

~~~sh
gcloud compute instances create build-1 \
  --project=PROJECT --zone=ZONE \
  --machine-type=c2d-highcpu-16 \
  --image-family=debian-12 --image-project=debian-cloud \
  --boot-disk-size=30GB --boot-disk-type=pd-balanced \
  --create-disk=name=build-1-work,device-name=mp-work,size=150GB,type=pd-balanced,auto-delete=no \
  --service-account=WORKER_SA@PROJECT.iam.gserviceaccount.com \
  --scopes=https://www.googleapis.com/auth/devstorage.read_write \
  --metadata=mp-bucket=BUCKET,mp-prefix=mp,mp-worker=build-1,mp-idle-shutdown-s=900 \
  --metadata-from-file=startup-script=startup.sh \
  --labels=owner=OWNER,purpose=rust-worker,managed-by=modelpnt
~~~

`--no-address` is deliberately not used: the VM has to reach crates.io, the Rust download servers and Debian mirrors, and without an external address that needs Cloud NAT on the subnet. If Cloud NAT exists, add `--no-address`. A stopped VM still bills for both disks; the data disk is not deleted with the instance.

## Known limits

- One task at a time, and a workspace's tasks share one source folder and one target folder.
- A task cut off by a stop or a crash is marked `interrupted` at the next start and is not rerun.
- The idle clock also runs while the queue cannot be read, so a worker that has lost its bucket powers off instead of billing.
- A task queued in the seconds before a power-off waits until Modelpnt starts the VM again. The last heartbeat has state `stopping`.
- `timeout_s` covers the cargo step, not the download and unpack before it.
- Without `bin`, `rust-build` uploads only binaries named after the requested packages; a library-only build has no artifacts.
- `tests.json` is read from cargo's human-readable output. Test arguments that change that format (`--format=json`, `-q`) give an empty summary.
- A snapshot's own `rust-toolchain.toml` makes rustup fetch that toolchain on first use; `toolchain` in `result.json` records what actually ran.
- Only the newest 16 MiB of a log is uploaded; `log_bytes` is the true size.
- Claimed manifests are never deleted, so the start-up scan grows with history.
- Cross-building for Windows needs a workspace whose dependencies build under mingw-w64.
- No speed has been measured yet. Nothing in this folder has run on a real VM or against real Cloud Storage: the tests use in-memory stand-ins.

## Tests

Run `python -B -m unittest -v test_runner.py` from this folder. The tests need no network and no Rust.

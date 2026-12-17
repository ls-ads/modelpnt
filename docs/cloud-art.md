# Private single-prop TRELLIS.2 trial

This experimental recipe takes a cutout of an original static prop and returns a textured GLB candidate. The first fixture is Zombie Zoo's `art/hybrid/stump.png`. It produces no rig, animation or FPS grip sockets. Finalize the candidate through Blender MCP for scale, origin, topology, triangle budget and GLB export, then validate it in Bevy. The GPU build and inference still need a live smoke test.

## Decide whether to run

- [Google's trial rules](https://cloud.google.com/free/docs/free-cloud-features) prevent GPU provisioning on a Free Trial account. A paid account can incur real charges. Verify the project's eligible credits, expiry, GPU quota, zone, price, public IP and disk costs independently. Stop here if credit-only spending is required and coverage is uncertain. A duration limit cannot enforce a dollar cap.
- Review [TRELLIS.2](https://github.com/microsoft/TRELLIS.2/tree/75fbf0183001ed9876c8dbb35de6b68552ee08bd), the [512 pipeline](https://huggingface.co/microsoft/TRELLIS.2-4B/tree/af44b45f2e35a493886929c6d786e563ec68364d) and [decoder](https://huggingface.co/microsoft/TRELLIS-image-large/tree/25e0d31ffbebe4b5a97464dd851910efc3002d96). Microsoft's MIT terms do not cover every dependency. Review the native libraries and [gated DINOv3 terms](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) separately, including intended use and storage on rented hardware. Use only an approved DINOv3 snapshot at `ea8dc2863c51be0a264bab82070e3e8836b02d51`. Use an RGBA cutout with fully transparent background and opaque subject. The adapter reuses the project's alpha-only processing and skips background-removal weights.
- Use a dedicated trusted project and clean modelpnt settings. The Google provider puts the container environment in readable VM metadata. Configure a disposable endpoint key only, with **no HF_TOKEN** in settings, credential store or environment. Restrict SSH to the operator and verify host keys. Keep the VM free of other workloads and privileged service accounts. Only proceed if comfortable installing reviewed third-party code online. The adapter pins the Zoo worker, but its pip dependency tree is not fully locked.
- Target a single 40 GB A100 on `a2-highgpu-1g` with `nvidia-tesla-a100`. Upstream requires at least 24 GB and recommends CUDA 12.4. Confirm that the selected Google VM image supports Docker, NVIDIA Container Toolkit and the driver. Check the zone and machine combination before allocation.

## Prepare locally

Use a POSIX shell from modelpnt's root. Set `ZOO` to the authorized game checkout and `DINO` to the approved local snapshot. Keep these paths outside the Docker context.

```sh
R=recipes/trellis2-512
python "$R/worker.py" check "$DINO"
docker build --platform linux/amd64 -t trellis-idle:review - < "$R/Dockerfile"
```

The Dockerfile pins [PyTorch 2.6 CUDA 12.4 devel](https://hub.docker.com/r/pytorch/pytorch/tags?name=2.6.0-cuda12.4-cudnn9-devel) and starts only sleep. After reviewing redistribution terms and the build, arrange an operator-controlled registry mirror of **only the idle image** accessible to the VM's Docker daemon. The stock startup script does no registry login. Never publish the job directory, weights, game code or inputs. Set `IMAGE` to the verified pushed repository digest, including `@sha256:`. A local image ID or tag cannot substitute for the manifest digest. The generator checks syntax only.

```sh
python "$R/worker.py" recipe "$IMAGE"
# In an isolated profile configured per google-cloud.md, with an empty dedicated cache:
modelpnt config set google --machine-type a2-highgpu-1g --accelerator nvidia-tesla-a100 \
  --max-run-seconds 3600 --termination-action STOP
modelpnt deploy --provider google --name art --recipe "$PWD/trellis2.ini"
```

The last command is a plan. Check the exact image, zone, cache size (allow 100 GB), boot disk, price and limit per [Google setup](google-cloud.md) before approving any billed action. Preserve the recipe at its absolute path. Port and context fields satisfy the endpoint schema. No server listens, so skip endpoint readiness, tunneling and chat checks. Verify the VM's termination timestamp independently.

## Private job over SSH

After authorized provisioning, connect via the configured SSH key (default username `modelpnt`). On the VM check the mount and create a **new** job directory. Use a different directory for a different trust boundary.

```sh
set -eu
J=/mnt/model-cache/art
mountpoint -q /mnt/model-cache
sudo mkdir -m 700 "$J"
sudo chown "$(id -u):$(id -g)" "$J"
sudo docker inspect --format '{{.Config.Image}}' modelpnt
```

Compare that image reference to the verified digest. Locally set `HOST` to an authenticated SSH alias for this VM. Stage only the adapters first.

```sh
scp "$R/worker.py" "$ZOO/tools/colab_art/trellis.py" "$HOST:/mnt/model-cache/art/"
```

On the VM, set `IMAGE` to the same verified digest. Keep this shell for both phases. The separate containers receive no endpoint environment. The first phase downloads public code and checkpoints, compiles CUDA extensions and prepares the 512 configuration. Budget time for compilation and monitor the deadline.

```sh
job() {
  network=$1
  shift
  sudo docker run --rm --pull never --gpus all --network "$network" \
    --user "$(id -u):$(id -g)" --cap-drop ALL --security-opt no-new-privileges \
    -v "$J:/job" -w /job -e HOME=/job -e HF_HOME=/job/hf \
    -e PATH=/job/venv/bin:/opt/conda/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin \
    --entrypoint /bin/bash "$IMAGE" -ec "$1"
}
job bridge 'python -m venv --system-site-packages venv && venv/bin/python worker.py prepare'
mkdir -m 700 "$J/dino"
```

After preparation succeeds, transfer the cutout and just the three approved files from the local shell.

```sh
scp "$ZOO/art/hybrid/stump.png" "$HOST:/mnt/model-cache/art/source.png"
scp "$DINO/config.json" "$DINO/preprocessor_config.json" "$DINO/model.safetensors" \
  "$HOST:/mnt/model-cache/art/dino/"
```

On the VM run `job none 'venv/bin/python worker.py generate'`. The worker checks the DINOv3 configuration Git blob IDs and weight SHA-256, refuses to overwrite a candidate, checks the GLB header and prints the file digest. The pinned game script uses seed 42, a 50,000-face target and 2048 texture size. Native GPU results can vary.

Locally retrieve with `scp "$HOST:/mnt/model-cache/art/candidate.glb" ./stump-review.glb` in a fresh directory. Compare SHA-256, inspect silhouette, underside, scale, topology, UVs and material channels. Stop the VM promptly even if setup fails. Verify VM state, then separately account for retained boot disks, cache, snapshots and registry storage. Remove private staged data and release resources under the project's retention policy.

## Supervised Colab alternative

In a fresh approved Linux GPU session with a matching PyTorch and CUDA toolkit, put the same two adapters in a new working directory. Run `!python worker.py prepare`, stage the same three local files in `dino/` and the cutout at `source.png`, then run `!python worker.py generate`. Use separate processes to pick up installed packages. Colab lacks the Docker network isolation above. Offline library flags alone do not enforce egress restrictions. Download the candidate and disconnect and delete the runtime even on failure. Colab entitlement and charges are separate from Compute Engine.

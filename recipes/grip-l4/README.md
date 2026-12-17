# Private Cloud Run L4 grip study

This recipe runs one self-contained Python geometry study. It does not serve an endpoint, provision a Compute Engine VM or load TRELLIS.2. The worker must be trusted. It runs as UID/GID 10001 with the job's identity and mounts. Use a dedicated service account with minimum read access to its private input bucket and only the listing, reading and creation rights required for its private output bucket. A mount prefix does not constrain IAM access.

## Prepare locally

Run this from the Zoo checkout with the audited Lantern pack staged. The command produces worker.py and manifest.json in a new folder. The worker contains geometry data. Keep it private.

```sh
uv run --offline --no-project --with numpy python -B tools/colab_art/paired_grips.py --foreend --export-l4 target/m0/cloud-run
```

From the Modelpnt checkout, run the offline tests. Build the image for Linux amd64 from the recipe directory when a local Docker builder is available. Its Dockerfile copies only the runner. Do not put a credential, source pack or user data in the image.

```sh
python -B -m unittest discover -s recipes/grip-l4
docker build --platform linux/amd64 -t grip-l4:local recipes/grip-l4
```

## Plan and run

Before any upload or deployment verify the selected billing account, remaining eligible credit, expiry, IAM, bucket location and regional quota. Include registry, build, storage and transfer costs. [Google's Cloud Run GPU job guidance](https://docs.cloud.google.com/run/docs/configuring/jobs/gpu) describes the conditional first deployment grant. Quota is independent of billing coverage. The job requests one non-redundant L4, four vCPUs, 16 GiB RAM, one task, no retry and a 600-second timeout. The worker watchdog allows 240 seconds. Neither timeout enforces a dollar cap.

After approval, use a private regional Artifact Registry image digest for the reviewed runner. Invoke plan.py from this directory with actual values. This command returns a Modelpnt MCP plan request and private staging URIs. Keep these parameters local.

```sh
python -B plan.py /path/to/lantern-foreend/worker.py --project PROJECT --region us-central1 --image us-central1-docker.pkg.dev/PROJECT/REPO/grip@sha256:DIGEST --identity grip-worker@PROJECT.iam.gserviceaccount.com --inputs PRIVATE-INPUT-BUCKET --outputs PRIVATE-OUTPUT-BUCKET
```

1. Check the planned worker hash against the reviewed export. Upload only worker.py to the exact source URI with a create-only precondition. Prepare an empty output directory at the parent of the result URI. Cloud Storage FUSE uses [only-dir mounts](https://docs.cloud.google.com/run/docs/configuring/jobs/cloud-storage-volume-mounts). Use fresh prefixes and never allow overlapping writers.
2. Call Modelpnt `plan_job` with the returned arguments. Follow the [queue procedure](../../docs/gpu-queue.md) for approval, submission, monitoring and teardown.
3. Fetch result.json to the export folder. From the Zoo checkout replay with `uv run --offline --no-project --with numpy python -B tools/colab_art/paired_grips.py --foreend --replay-l4 target/m0/cloud-run`. Verify device, payload digest, case set and local geometry. Review all keyframes and rendered poses separately.
4. Confirm terminal execution before deleting the job definition. Registry images, inputs, outputs and logs have independent lifetimes. Apply the project's retention policy. Never delete a shared bucket.

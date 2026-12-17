"""Plan a private, single-attempt GPU job. This module never invokes gcloud."""
import argparse
import hashlib
import json
import re
from pathlib import Path


def checked(value, pattern, name):
    if not re.fullmatch(pattern, value):
        raise ValueError(f"Invalid {name}")
    return value


def plan(worker, project, region, image, identity, inputs, outputs, manifest):
    checked(project, r"[a-z][a-z0-9-]{4,28}[a-z0-9]", "project ID")
    checked(region, r"us-(central1|east4)", "region")
    checked(identity, r"[a-z][a-z0-9-]{4,28}[a-z0-9]@" + re.escape(project)
            + r"\.iam\.gserviceaccount\.com", "dedicated service account")
    registry = re.escape(f"{region}-docker.pkg.dev/{project}/")
    checked(image, registry + r"[a-z][a-z0-9-]*/[a-z][a-z0-9-]*@sha256:[0-9a-f]{64}",
            "regional Artifact Registry digest")
    for bucket in (inputs, outputs):
        checked(bucket, r"[a-z0-9][a-z0-9-]{1,61}[a-z0-9]", "private bucket")
    if inputs == outputs:
        raise ValueError("Separate input and output buckets required")
    if not 0 < len(worker) <= 8 * 1024 * 1024:
        raise ValueError("Empty or oversized worker")
    compile(worker, "worker.py", "exec")
    digest = hashlib.sha256(worker).hexdigest()
    if manifest.get("worker_sha256") != digest:
        raise ValueError("Worker differs from the export manifest")
    payload = checked(manifest["payload_sha256"], r"[0-9a-f]{64}", "payload SHA-256")
    name = f"mp-grip-{digest[:24]}"
    spec = {
        "name": name, "region": region, "image": image, "identity": identity,
        "inputs": inputs, "outputs": outputs,
        "worker_sha256": digest, "payload_sha256": payload,
    }
    return {
        "dry_run": True, "name": name, "worker_sha256": digest,
        "source": f"gs://{inputs}/{name}/worker.py",
        "result": f"gs://{outputs}/{name}/result.json",
        "tool": "plan_job", "arguments": spec,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=Path)
    for field in ("project", "region", "image", "identity", "inputs", "outputs"):
        parser.add_argument("--" + field, required=True)
    fields = vars(parser.parse_args())
    path = fields["worker"]
    fields["manifest"] = json.loads(path.with_name("manifest.json").read_bytes())
    fields["worker"] = path.read_bytes()
    print(json.dumps(plan(**fields), indent=2))

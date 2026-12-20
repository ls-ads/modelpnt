"""Run the actual queue and TRELLIS launcher with a tiny offline CPU double."""

import json
from pathlib import Path
import subprocess
import sys

PILOT = r'''
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

assert os.getuid() == 65532
base = Path("/tmp")
root = base / "runtime"
bootstrap = Path("/opt/modelpnt/bootstrap/bootstrap.py")
sys.path.insert(0, str(bootstrap.parent))
import bootstrap as runtime


def put(name, body):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    return path


def read(path):
    return json.loads(path.read_bytes())


for name, content in sources.items():
    put(name, content)
put("env/bin/python", '#!/bin/sh\nexec /usr/local/bin/python3 "$@"\n').chmod(0o755)
put("trellis/trellis2/__init__.py", "")
put("trellis/o_voxel.py", "")
put("trellis/trellis2/pipelines.py", """
import json
from pathlib import Path
class rembg:
    pass
class Trellis2ImageTo3DPipeline:
    @classmethod
    def from_pretrained(cls, name):
        args = json.loads(Path(name, "pipeline.json").read_bytes())["args"]
        dino = Path(args["image_cond_model"]["args"]["model_name"])
        assert dino == Path.cwd().parent / "weights/dino"
        assert (dino / "model.safetensors").read_bytes() == b"fixture"
        assert Path(name, "ckpts/model.json").read_bytes() == b"{}"
        return cls()
    def cuda(self):
        pass
""")
put("weights/pipeline.json", json.dumps(dict(args=dict(
    models=dict(test="ckpts/model"), rembg_model=dict(name="AlphaOnly", args={}),
    image_cond_model=dict(args=dict(model_name="/old-session/dino"))))))
put("weights/ckpts/model.json", "{}")
put("weights/ckpts/model.safetensors", "fixture")
gpu = dict(platform="linux-x86_64", gpu="NVIDIA GeForce RTX 4090", cc=[8,9], driver="555.30",
           abi="cpython-310-x86_64-linux-gnu", libc=["glibc","2.39"], torch="2.6.0+cu124",
           cuda="12.4", python="3.10.19", cxx11=False)
put("scripts/trellis_pack.py", "PROBE = %r\nSMOKE = 'pass'\n" % ("print(%r)" % json.dumps(gpu)))
pins = dict(dino="rev", dino_repo="repo")
digest = hashlib.sha256(b"fixture").hexdigest()
put("scripts/recipe.ini", "[recipe]\ncheckpoint=model\nrevision=one\n[fetch]\n" +
    "".join(f"{name} = repo rev {Path(name).name} sha256:{digest}\n" for name in runtime.DINO))
recipe = dict(name="trellis2-512", output_use="owner-accepted", checkpoint="model", revision="one",
              pins=pins, fetch=[dict(input=n, sha256=digest) for n in runtime.DINO],
              params=dict(background="alpha-only", session_pipeline="resident"))
fp = dict(version=1, pins_sha256=hashlib.sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest(),
          target=gpu)
receipt = put(base / "receipt.json", json.dumps(dict(environment=dict(
    native_pack=dict(smoke="passed", fingerprint=fp)))))
manifest = base / "manifest.json"
pin = runtime.seal(root, receipt, manifest)
session = base / "ps-0123456789ab"
for name in runtime.DINO:
    put(session / "weights" / name, "fixture")
info = dict(session_id=session.name, weights=runtime.DINO, recipe=recipe, resident=True,
            ssh_files=True, slots=1, idle_s=1, max_life_s=120, stop_at_unix=int(time.time())+120,
            work_dir=str(session / "work"), entry="run.py", bucket="", poll_s=0.1)
put(session / "session.json", json.dumps(info))
cmd = [sys.executable, "-I", "-B", str(bootstrap), "serve", "--root", str(root), "--manifest",
       str(manifest), "--sha256", pin, "--session", str(session)]
prepared = session / "prepare/out/prepared.json"
model = session / "weights/dino/model.safetensors"
model.write_bytes(b"changed")
assert subprocess.run(cmd, timeout=10, capture_output=True).returncode == 1
assert not prepared.exists() and not (session / "resident.json").exists()
model.write_bytes(b"fixture")
with subprocess.Popen(cmd) as process:
    deadline = time.monotonic() + 8
    while not prepared.exists():
        assert process.poll() is None and time.monotonic() < deadline
        time.sleep(0.025)
    # A valid single-image job with an unsupported resident export pair
    # must reach the recipe, read prepared.json, and fail before inference.
    ident = "pj-0123456789ab"
    run = session / "jobs" / ident
    job = read(session / "prepare/job.json")
    job.update(run_id=ident, inputs=["source.png"], local_transfer=True,
               runtime_location={"country": "US"}, max_run_s=10, poll_s=0.1)
    job["recipe"]["params"].update(decimation_target="1500", texture_size="512", seed="42")
    put(run / "job.json", json.dumps(job))
    put(run.with_name(ident + ".inputs") / "source.png", "unused")
    action = [sys.executable, "-B", str(root / "supervisor/pod_session.py"), str(session)]
    result = subprocess.check_output(action + ["--job", str(run)], stdin=subprocess.DEVNULL, timeout=3)
    assert json.loads(result)["queued"]
    assert process.wait(timeout=12) == 0
assert read(run / "status.json")["state"] == "failed", read(run / "status.json")
assert "job does not match prepared pipeline" in (run / "workload.log").read_text(), (run / "workload.log").read_text()
assert read(session / "status.json")["done"] == [ident]
state = read(prepared)["serving"]
assert state["state"] == "ready" and state["session_id"] == session.name
assert read(session / "prepare.json")["step"] == "ready"
assert read(session / "status.json")["reason"] == "idle"
assert (session / "release").exists()
assert read(session / "resident.json")["state"] == "stopped"
assert not Path("/proc", str(state["pid"])).exists()
assert runtime.inventory(root) == read(manifest)["inventory"]
assert subprocess.run(cmd, timeout=10, capture_output=True).returncode == 1
print("CPU double: mismatch rejected, resident ready, incompatible job refused, idle release, reaped, inventory unchanged, replay rejected")
'''


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/runtime"))
    import stage
    sources = {name: (stage.REPO / src).read_text(encoding="utf-8") for name, src in stage.SOURCES.items()}
    script = "sources = " + json.dumps(sources) + "\n" + PILOT
    subprocess.run(["podman", "run", "--rm", "-i", "--network=none", "--read-only",
                    "--tmpfs", "/tmp:rw,exec,nosuid,size=32m", "--cap-drop=all",
                    "--security-opt=no-new-privileges", "--entrypoint", "python3",
                    "localhost/modelpnt-bootstrap:pilot", "-I", "-B", "-"],
                   input=script.encode(), check=True, timeout=60)

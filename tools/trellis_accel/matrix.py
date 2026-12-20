"""Run the ordered, isolated quality matrix in a prepared modelpnt session."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

CASES = ("round", "ring", "steps", "table")
ORDER = ("torch", "onnx", "trt", "torch")


def schedule():
    yield 0, "round", "torch"
    for block, case in enumerate(CASES):
        for offset in range(4):
            yield 1 + 4*block + offset, case, ORDER[(block+offset) % 4]


def run(args):
    if not re.fullmatch("ps-[a-f0-9]{12}", args.session) or not args.db.is_file():
        raise ValueError("supply an existing isolated session")
    paths = {case: args.inputs / (case+".png") for case in CASES}
    hashes = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in paths.items()}
    args.out.mkdir(parents=True, exist_ok=False)
    for index, case, backend in schedule():
        def cli(action, *options):
            log = args.out / f"{index:02}-{action}"
            with log.with_suffix(".json").open("xb") as out, log.with_suffix(".err").open("xb") as err:
                subprocess.run([args.exe, "--db", args.db, "--recipe", args.recipe, "--json",
                                "podjob", action, *options], stdout=out, stderr=err, check=True)
            return json.loads(log.with_suffix(".json").read_bytes())

        submit = cli("run", "--session-id", args.session, "--inputs", "source.png="+str(paths[case]),
                     "--params", "seed=42", "--params", "decimation_target=700", "--params",
                     "texture_size=512", "--worker-https", "--max-run-s", "600", "--yes")
        job = submit["job_id"]
        if not re.fullmatch("pj-[a-f0-9]{12}", job) or submit["session_id"] != args.session:
            raise ValueError("wrong job")
        print(index, case, backend, job, flush=True)
        result = cli("wait", "--job-id", job, "--timeout-s", "650")
        if result["state"] != "finished":
            raise ValueError("job did not finish")
        cli("pull", "--job-id", job, "--dir", args.out)
        info = json.loads((args.out / job / "result.json").read_bytes())
        probe = info["generate_timings"]["encoder"]
        if (info["source_sha256"] != hashes[case] or info["session_id"] != args.session
                or info["job_id"] != job or probe["matrix_index"] != index or probe["selected"] != backend
                or probe["calls"] != index+1 or any(probe["candidates"][name]["gate"] not in ("pass","latency")
                                                   for name in ("onnx","trt"))):
            raise ValueError("receipt mismatch or candidate failed")
        with (args.out / "jobs.jsonl").open("a", encoding="utf8") as log:
            print(json.dumps(dict(index=index, case=case, backend=backend, job=job)), file=log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    for key in ("exe", "db", "recipe", "inputs", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--yes", required=True, action="store_true", help="spend existing session time on 17 jobs")
    run(parser.parse_args())

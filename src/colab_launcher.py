"""Runs one workload on a rented machine after the call that started it has
returned: a Colab runtime, or a RunPod Pod. modelpnt copies this file into
the run folder; nothing else needs installing, so it uses the standard
library only.

    launcher.py RUN_DIR            start the workload and watch it (detached)
    launcher.py RUN_DIR --status   print one JSON line describing the run
    launcher.py RUN_DIR --upload   copy outputs to the bucket, then report

The run folder holds job.json (what to run and until when; no secrets),
status.json (rewritten as the run moves), workload.log, an input folder and
an output folder. A storage token, when there is one, arrives on standard
input and is kept in memory: it is never written to a file, a log or the
workload's environment.

The launcher stops the workload at the run's hard stop time. It does
nothing to keep the machine alive: if the provider takes it back, the run
is over and only what already reached the bucket survives.

Where the machine can be given up from inside, job.json names a
`release_file`. The launcher writes it once the run has ended and its
outputs are in the bucket (or there is no bucket), and whatever watches
that file ends the machine. An upload that failed leaves the machine up
until its own deadline, so a later `--upload` with a fresh token can still
finish, and then releases it.

A Colab runtime has no such watcher, so job.json names `release_at_unix`
instead and the launcher asks Colab to take the runtime back itself: at
that time, or `linger_s` after the run ended with its outputs stored. See
`unassign`. A run queued in a session (modelpnt_session.py) is started by
the session's supervisor, which owns the runtime's release.

A recipe may name one of its JSON inputs as `shared_from`. That file's
`shared` object then names further inputs kept under other prefixes of the
same bucket, each with the SHA-256 its bytes must have, so a large file
that many runs read is uploaded once. See `fetch_shared`.

A recipe may have a many-items form: one archive of named files staged in
place of one of its inputs (`many` in the job's recipe). Which form a run
is follows from which of the two is in its inputs folder, and a prefix
that holds both is refused. See `staged_form`.

A job may name `work_dir`, a folder that outlives the run so a later run of
the same recipe finds what was installed there, and `cache_prefix`, a
folder of the bucket where a built environment is kept between runtimes
(modelpnt_env_cache.py).
"""
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://storage.googleapis.com"
PRIVATE_MARK = "PRIVATE-study"
# A file handed back through `--status` travels in a tool result.
MAX_FILE_BYTES = 256 * 1024
MAX_LOG_BYTES = 16 * 1024


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path, value):
    """Replace the file in one step, so a reader never sees half of it."""
    path = Path(path)
    partial = path.with_name(path.name + ".tmp")
    partial.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
    os.replace(partial, path)


def inside(name):
    """A relative name that cannot leave the folder it is joined to."""
    parts = name.split("/")
    return bool(name) and all(p and p not in (".", "..") and "\\" not in p and ":" not in p for p in parts)


class StoreError(Exception):
    """A storage failure, reduced to its code: never the response body."""

    def __init__(self, code):
        super().__init__(f"storage request failed ({code})")
        self.code = code


def bearer(token):
    """The token itself. A session hands over a function instead, so a
    fresh token delivered later is the one the next request carries."""
    return token() if callable(token) else token


class Store:
    """One prefix of one Cloud Storage bucket, reached with a bearer token."""

    def __init__(self, bucket, prefix, token):
        self.bucket = urllib.parse.quote(bucket, safe="")
        self.prefix = prefix.strip("/")
        self.token = token

    def _open(self, url, data=None, headers=None):
        request = urllib.request.Request(url, data=data, headers=headers or {})
        request.add_header("Authorization", "Bearer " + bearer(self.token))
        try:
            return urllib.request.urlopen(request, timeout=120)
        except urllib.error.HTTPError as error:
            raise StoreError(error.code) from None
        except (urllib.error.URLError, OSError):
            raise StoreError("network") from None

    def _object(self, name):
        return urllib.parse.quote(f"{self.prefix}/{name}", safe="")

    def names(self, folder):
        """Every object under a folder of the prefix, as (relative name, size)."""
        under = f"{self.prefix}/{folder}/"
        found, page = [], ""
        while True:
            query = urllib.parse.urlencode(
                {"prefix": under, "fields": "items(name,size),nextPageToken", "pageToken": page}
            )
            with self._open(f"{API}/storage/v1/b/{self.bucket}/o?{query}") as reply:
                listing = json.load(reply)
            for item in listing.get("items", []):
                found.append((item["name"][len(under):], int(item.get("size", 0))))
            page = listing.get("nextPageToken", "")
            if not page:
                return found

    def fetch(self, name, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        with self._open(f"{API}/storage/v1/b/{self.bucket}/o/{self._object(name)}?alt=media") as reply:
            with partial.open("wb") as out:
                while chunk := reply.read(1 << 20):
                    out.write(chunk)
        os.replace(partial, path)

    def fetch_range(self, name, start, end, out, counted=None):
        """Bytes `start` to `end` (inclusive) of an object, written at the
        same place in the open file `out`. Fewer bytes than asked is a
        failure, never a short file."""
        url = f"{API}/storage/v1/b/{self.bucket}/o/{self._object(name)}?alt=media"
        place, want = start, end - start + 1
        with self._open(url, headers={"Range": f"bytes={start}-{end}"}) as reply:
            while place <= end:
                chunk = reply.read(min(1 << 20, end + 1 - place))
                if not chunk:
                    break
                out.seek(place)
                out.write(chunk)
                place += len(chunk)
                if counted:
                    counted(len(chunk))
        if place - start != want:
            raise StoreError("short")

    def send(self, path, name):
        path = Path(path)
        url = f"{API}/upload/storage/v1/b/{self.bucket}/o?uploadType=media&name={self._object(name)}"
        headers = {"Content-Type": "application/octet-stream", "Content-Length": str(path.stat().st_size)}
        with path.open("rb") as body:
            with self._open(url, data=body, headers=headers) as reply:
                reply.read()


# A large input is fetched as many ranges at once: one stream from a
# rented GPU host to Cloud Storage was measured at about 27 MB/s, and a
# 71 GB set of weights then took 44 minutes. Ranges of this size, this
# many at a time across every file, keep the host's link full.
PART_BYTES = 64 << 20
STREAMS = 16
# A range that failed for a reason worth retrying is asked for again.
TRIES = 4
RETRY_CODES = ("network", "short", 408, 429, 500, 502, 503, 504)


class Progress:
    """How far a restore has come, for status.json: bytes and files done
    of all, and the rate so far. `report` is called at most every
    `every_s` seconds, and once at the end."""

    def __init__(self, total, files, report=None, clock=time.time, every_s=2.0):
        import threading

        self.total, self.files, self.report, self.clock, self.every_s = total, files, report, clock, every_s
        self.done, self.files_done, self.started, self.last = 0, 0, clock(), 0.0
        self.lock = threading.Lock()

    def add(self, count):
        with self.lock:
            self.done += count
            due = self.clock() - self.last >= self.every_s
            if due:
                self.last = self.clock()
        if due and self.report:
            self.report(self.facts())

    def file_done(self):
        with self.lock:
            self.files_done += 1

    def facts(self):
        seconds = max(self.clock() - self.started, 1e-6)
        return {"bytes": self.done, "of_bytes": self.total, "files": self.files_done, "of_files": self.files,
                "seconds": round(seconds, 1), "mb_per_s": round(self.done / seconds / 1e6, 1)}


def fetch_all(store, wanted, report=None, streams=STREAMS, part=PART_BYTES, sleep=time.sleep):
    """Fetch every (object name, path, size) in `wanted`, many ranges at
    once. A file whose size is not known, or is small, is one request. Each
    file is written under a `.part` name and renamed only when every range
    of it has arrived, so a file of the final name is always whole. Returns
    the restore's facts. The first range that fails for good fails all."""
    from concurrent.futures import ThreadPoolExecutor

    progress = Progress(sum(size or 0 for _n, _p, size in wanted), len(wanted), report)
    plans = []
    for name, path, size in wanted:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Below two ranges a file is one request: splitting it gains nothing.
        if not size or size < 2 * part:
            plans.append((name, path, size, None))
            continue
        partial = path.with_name(path.name + ".part")
        with partial.open("wb") as out:
            out.truncate(size)
        ranges = [(start, min(start + part, size) - 1) for start in range(0, size, part)]
        plans.append((name, path, size, ranges))

    def whole(name, path, size):
        store.fetch(name, path)
        progress.add(size or path.stat().st_size)

    def one_range(name, path, start, end):
        partial = path.with_name(path.name + ".part")
        for attempt in range(TRIES):
            before = [0]

            def counted(count):
                before[0] += count
                progress.add(count)

            try:
                with partial.open("r+b") as out:
                    store.fetch_range(name, start, end, out, counted)
                return
            except StoreError as error:
                # What this attempt counted is counted again by the next.
                progress.add(-before[0])
                if error.code not in RETRY_CODES or attempt == TRIES - 1:
                    raise
                sleep(2 ** attempt)

    with ThreadPoolExecutor(max_workers=streams) as pool:
        futures = {}
        for name, path, size, ranges in plans:
            if ranges is None:
                futures[pool.submit(whole, name, path, size)] = (path, None)
            else:
                for start, end in ranges:
                    futures[pool.submit(one_range, name, path, start, end)] = (path, len(ranges))
        left = {path: count for path, count in futures.values() if count}
        failed = None
        for future in futures:
            path, count = futures[future]
            try:
                future.result()
            except StoreError as error:
                failed = failed or error
                continue
            if count is None:
                progress.file_done()
                continue
            left[path] -= 1
            if left[path] == 0:
                os.replace(path.with_name(path.name + ".part"), path)
                progress.file_done()
        if failed:
            # A half-fetched file takes the disk a retry needs.
            for path, count in left.items():
                if count:
                    path.with_name(path.name + ".part").unlink(missing_ok=True)
            raise failed
    facts = progress.facts()
    if report:
        report(facts)
    return facts



def check_quarantine(job):
    """A private-study run writes only under the marked folder."""
    if job.get("output_use") == "private-study" and PRIVATE_MARK not in job["out_name"]:
        raise ValueError("a private-study run must write under a PRIVATE-study folder")
    if not inside(job["out_name"]):
        raise ValueError("unexpected output folder")


def metadata_hosts(environ=os.environ):
    """Where a Google machine's own metadata server may answer: its name,
    which a Colab runtime did not resolve when it was tried; the host
    Google's client libraries are pointed at by GCE_METADATA_HOST, when
    the image sets it; and the server's fixed link-local address. All
    three are the machine's own: nothing outside it is asked."""
    named = environ.get("GCE_METADATA_HOST", "")
    hosts = ["metadata.google.internal", "169.254.169.254"]
    if re.fullmatch(r"[A-Za-z0-9.-]+(:[0-9]{1,5})?", named) and named not in hosts:
        hosts.insert(1, named)
    return hosts


def zone_from(host, opener):
    url = f"http://{host}/computeMetadata/v1/instance/zone"
    try:
        request = urllib.request.Request(url, headers={"Metadata-Flavor": "Google"})
        with opener(request, timeout=3) as answer:
            if answer.headers.get("Metadata-Flavor") != "Google":
                return None
            zone = answer.read(200).decode("ascii").strip().rsplit("/", 1)[-1]
        return zone if re.fullmatch(r"[a-z]+-[a-z]+[0-9]+-[a-z]", zone) else None
    except (OSError, ValueError):
        return None


def gce_zone(opener=urllib.request.urlopen, hosts=None):
    """The zone of the Google machine this runs on, from the machine's own
    metadata server, or None anywhere else. A machine with no such server
    just says nothing; an answer that is not a zone is not believed."""
    for host in hosts or metadata_hosts():
        zone = zone_from(host, opener)
        if zone:
            return zone
    return None


def machine_maker(path="/sys/class/dmi/id/product_name"):
    """What the machine's firmware calls it, such as `Google Compute
    Engine`: who runs it, never where. Empty when it cannot be read."""
    try:
        return Path(path).read_text(encoding="ascii", errors="replace").strip()[:80]
    except OSError:
        return ""


def runtime_location(job, zone=None):
    """Where this machine is, as far as that can be known from here: what
    modelpnt saw when it placed the machine (a RunPod data center), or a
    Google zone. `excluded` is whether a licence with excluded territories
    (the European Union, the United Kingdom, South Korea) rules the place
    out; None when the place is unknown. The country list itself is
    modelpnt's (src/territory.rs); only Google's regions are mapped here:
    every europe-* region is treated as excluded, and asia-northeast3 is
    Seoul."""
    given = job.get("runtime_location")
    if isinstance(given, dict) and given.get("country", "unknown") != "unknown":
        return dict(given, source="modelpnt")
    found = (zone or gce_zone)()
    if not found:
        # Said plainly, with what was tried, so a reader can see that the
        # place was looked for on the machine and not found. No service
        # outside the machine is asked where it is.
        unknown = {"state": "unknown", "country": "unknown", "excluded": None, "source": "none",
                   "tried": [f"metadata server at {host}" for host in metadata_hosts()]}
        maker = machine_maker()
        if maker:
            unknown["machine"] = maker
        return unknown
    region = found.rsplit("-", 1)[0]
    return {
        "provider": "google", "zone": found, "region": region, "source": "gce-metadata",
        "excluded": region.startswith("europe-") or region == "asia-northeast3",
    }


def check_territory(job, location):
    """A recipe whose licence excludes territories does not start on a
    machine known to be in one. A machine whose place cannot be read is
    let through, and the record says on what ground."""
    if "eligible_territory" not in ((job.get("recipe") or {}).get("params") or {}):
        return
    if location.get("excluded"):
        raise ValueError("this runtime is in a territory the recipe's licence excludes: the entry script was not run")
    if location.get("excluded") is None:
        location["note"] = (
            "the runtime's location could not be read; the run continues only because the owner confirmed their "
            "own location, and nothing here shows where the runtime is"
        )


def link_input(store, job, run):
    """A pipeline step's input is the product of the step before it
    (`input_from` in job.json): copied from that run's folder when it ran
    on this machine, and fetched from that step's folder of the bucket
    otherwise. It is then kept under this step's own inputs in the bucket,
    so the step can be run again by itself. Returns the input's name, or
    None for a run that is no such step."""
    source = job.get("input_from")
    if not source:
        return None
    name, file, folder = source.get("as", ""), source.get("file", ""), source.get("out_name", "")
    before = str(source.get("run") or "")
    if not (inside(name) and inside(file) and inside(folder) and "/" not in before):
        raise ValueError("unexpected input name")
    target = run / "inputs" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    local = run.parent / before / folder / file
    if before and local.is_file():
        shutil.copyfile(local, target)
    else:
        try:
            Store(store.bucket, source["prefix"], store.token).fetch(f"{folder}/{file}", target)
        except StoreError as error:
            if error.code == 404:
                raise ValueError(f"the step before left no {file} to work on") from None
            raise
    store.send(target, f"inputs/{name}")
    return name


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while chunk := source.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


# A prefix as modelpnt itself accepts one: plain parts, none hidden.
SHARED_PREFIX = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]*(/[A-Za-z0-9_-][A-Za-z0-9._-]*)*")
MAX_SHARED = 8


def shared_inputs(job, run):
    """The inputs a run reads from other prefixes of its bucket, as
    (name, prefix, sha256). The recipe says which of its JSON inputs may
    name them (`shared_from`); that file's `shared` object maps an input's
    name to the prefix it is staged under and the SHA-256 it must have:

        "shared": {"data.tar.gz": {"prefix": "playtest/data-3f2a", "sha256": "3f2a..."}}

    Each is read from PREFIX/inputs/NAME, the one folder callers stage
    inputs in, so the file can name nothing else in the bucket: no run's
    outputs, no other folder. A name the recipe already declares cannot be
    replaced this way. Anything else than this shape is refused."""
    source = (job.get("recipe") or {}).get("shared_from")
    if not source:
        return []
    described = read_json(run / "inputs" / source)
    wanted = described.get("shared") if isinstance(described, dict) else None
    if wanted is None:
        return []
    if not isinstance(wanted, dict) or len(wanted) > MAX_SHARED:
        raise ValueError(f"`shared` in {source} maps at most {MAX_SHARED} input names to a prefix and a sha256")
    found = []
    for name, entry in sorted(wanted.items()):
        if not inside(name) or name in job.get("inputs", []):
            raise ValueError("unexpected shared input name")
        if not isinstance(entry, dict) or set(entry) != {"prefix", "sha256"}:
            raise ValueError(f"shared input {name} needs `prefix` and `sha256`, and nothing else")
        prefix, digest = entry["prefix"], entry["sha256"]
        if not isinstance(prefix, str) or len(prefix) > 200 or not SHARED_PREFIX.fullmatch(prefix):
            raise ValueError(f"shared input {name}: prefix is a path of plain names")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"shared input {name}: sha256 is 64 lower-case hex digits")
        found.append((name, prefix, digest))
    return found


def fetch_shared(store, job, run):
    """Fetch each shared input and hold it to its SHA-256. One that is not
    there, or is not the bytes run.json promised, ends the run before the
    entry script starts, and the wrong bytes are not left behind. Nothing
    is copied into this run's own prefix: reading it in place is the
    point. Returns what was fetched, for the record."""
    fetched = []
    for name, prefix, digest in shared_inputs(job, run):
        target = run / "inputs" / name
        try:
            Store(store.bucket, prefix, store.token).fetch(f"inputs/{name}", target)
        except StoreError as error:
            if error.code == 404:
                raise ValueError(f"no shared input {name} under the prefix its run names") from None
            raise
        if file_sha256(target) != digest:
            target.unlink()
            raise ValueError(f"wrong SHA-256 for shared input {name}")
        fetched.append({"name": name, "prefix": prefix, "sha256": digest, "bytes": target.stat().st_size})
    return fetched


def staged_form(store, job):
    """The inputs to fetch, for a recipe that has a many-items form: its
    declared inputs, or the same with the archive in place of the single
    input it stands in for, when the archive is what the prefix holds.

    The recipe names both files (`many.takes` in the job's recipe: `file`
    is the archive and `replaces` the single input), so nothing here is
    chosen by a caller. A prefix that holds both is refused: which one the
    run meant cannot be known, and the outputs of the two forms differ."""
    inputs = list(job.get("inputs", []))
    takes = ((job.get("recipe") or {}).get("many") or {}).get("takes") or {}
    archive, single = takes.get("file"), takes.get("replaces")
    if not archive or single not in inputs:
        return inputs
    if not isinstance(archive, str) or not inside(archive) or "/" in archive or archive in inputs:
        raise ValueError("unexpected input name")
    held = {name for name, _size in store.names("inputs")}
    if archive in held and single in held:
        raise ValueError(f"both {single} and {archive} are staged under this prefix: a run takes one or the other")
    return [archive if name == single else name for name in inputs] if archive in held else inputs


def pull(store, job, run, storage=None, report=None):
    """Fetch the declared inputs, and whatever an earlier run of this
    prefix already uploaded, so finished stages can be proven and skipped.
    `storage`, the run's storage record, is told which shared inputs came
    from elsewhere in the bucket and how the restore went; `report(facts)`
    is told as it goes, so a long restore shows its progress."""
    linked = link_input(store, job, run)
    wanted = []
    for name in staged_form(store, job):
        if not inside(name):
            raise ValueError("unexpected input name")
        if name != linked:
            wanted.append(name)
    # One listing gives every size, so large files can be fetched in ranges.
    sizes = dict(store.names("inputs")) if wanted else {}
    facts = fetch_all(store, [(f"inputs/{name}", run / "inputs" / name, sizes.get(name)) for name in wanted], report)
    if storage is not None and wanted:
        storage["restore"] = facts
    shared = fetch_shared(store, job, run)
    if shared and storage is not None:
        storage["shared"] = shared
    restored = 0
    for name, _size in store.names(job["out_name"]):
        if inside(name):
            store.fetch(f"{job['out_name']}/{name}", run / job["out_name"] / name)
            restored += 1
    return restored


def push(store, job, run):
    """Upload each output that changed since it was last uploaded."""
    out = run / job["out_name"]
    sent_path = run / "uploaded.json"
    sent = read_json(sent_path, {})
    count = 0
    for path in sorted(p for p in out.rglob("*") if p.is_file()):
        name = path.relative_to(out).as_posix()
        stat = path.stat()
        mark = [stat.st_size, stat.st_mtime_ns]
        if sent.get(name) == mark:
            continue
        store.send(path, f"{job['out_name']}/{name}")
        sent[name] = mark
        write_json(sent_path, sent)
        count += 1
    return count


def try_push(store, job, run, storage):
    """Upload, recording the outcome instead of failing the run: a token
    lasts about an hour, so a later `--upload` may have to finish this."""
    try:
        storage["uploaded"] = storage.get("uploaded", 0) + push(store, job, run)
        storage["state"] = "ok"
        storage.pop("code", None)
    except StoreError as error:
        storage["state"] = "failed"
        storage["code"] = error.code


def release(job, status):
    """Give the machine up, where the job says how: only once the run has
    ended and nothing is left on this disk that the bucket lacks."""
    path = job.get("release_file")
    ended = status.get("state") not in ("starting", "running", None)
    stored = (status.get("storage") or {}).get("state") == "ok"
    if not path or not ended or (job.get("bucket") and not stored):
        return False
    Path(path).write_text(status["state"], encoding="utf-8")
    return True


def start(command, **options):
    """Start a process in its own group, so the whole tree can be stopped."""
    if os.name == "posix":
        options["start_new_session"] = True
    return subprocess.Popen(command, **options)


def stop(process, grace_s=10):
    def signal_group(sig):
        if os.name == "posix":
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                pass
        elif sig == signal.SIGTERM:
            process.terminate()
        else:
            process.kill()

    signal_group(signal.SIGTERM)
    try:
        process.wait(grace_s)
    except subprocess.TimeoutExpired:
        signal_group(getattr(signal, "SIGKILL", signal.SIGTERM))
        process.wait()


def current_stage(out):
    return (read_json(out / "progress.json", {}) or {}).get("stage", "")


def finished_stages(out):
    folder = out / "stages"
    return sorted(p.stem for p in folder.glob("*.json")) if folder.is_dir() else []


def copy_log_tail(run, out, limit=1 << 20):
    log = run / "workload.log"
    if log.is_file():
        with log.open("rb") as source:
            source.seek(max(0, log.stat().st_size - limit))
            (out / "run.log").write_bytes(source.read())


def watch(run, token, tick=None, limit=None):
    """Run the workload to its end or to the hard stop time. A session's
    supervisor passes `tick`, called on every turn of the loop, and `limit`,
    a time the run may not pass whatever its own allowance says."""
    job = read_json(run / "job.json")
    out = run / job["out_name"]
    work = Path(job.get("work_dir") or run / "work")
    for folder in (out, work, run / "inputs"):
        folder.mkdir(parents=True, exist_ok=True)
    started = time.time()
    # Whichever comes first: the time modelpnt recorded, or the allowance
    # counted on this machine's clock, so a wrong clock cannot extend it.
    deadline = min(job["stop_at_unix"], started + job["max_run_s"], limit or float("inf"))
    storage = {"state": "off", "uploaded": 0, "restored": 0}
    status = {
        "run_id": job.get("run_id") or job.get("colab_id", ""), "state": "starting", "stage": "", "started_unix": started,
        "deadline_unix": deadline, "updated_unix": started, "pid": os.getpid(), "storage": storage,
    }

    def save(**changes):
        status.update(changes, updated_unix=time.time())
        write_json(run / "status.json", status)

    def end(state, **changes):
        save(state=state, ended_unix=time.time(), **changes)
        copy_log_tail(run, out)
        write_json(out / "status.json", status)
        if cache:
            cache.close()
            save(env_cache=cache.events)
        if store:
            try_push(store, job, run, storage)
            save()
        release(job, status)
        return 0 if state == "finished" else 1

    store = cache = None
    save()
    try:
        # Recorded before anything runs, and kept beside the outputs.
        status["runtime_location"] = location = runtime_location(job)
        write_json(out / "runtime_location.json", location)
        check_territory(job, location)
        write_json(out / "runtime_location.json", location)
        save()
        check_quarantine(job)
        if job.get("local_transfer"):
            if token or job.get("bucket") or job.get("release_file"):
                raise ValueError("local transfer requires an isolated job")
            packed = run / "modelpnt_inputs.json"
            data = read_json(packed)
            for name in job["inputs"]:
                if not inside(name) or Path(name).name != name:
                    raise ValueError("unexpected local input name")
                (run / "inputs" / name).write_bytes(base64.b64decode(data[name], validate=True))
            packed.unlink()
            storage.update(state="local", restored=len(data))
        elif job.get("bucket") and bearer(token):
            store = Store(job["bucket"], job["prefix"], token)

            def restoring(facts):
                storage["restore"] = facts
                save(stage="restore")

            storage["restored"] = pull(store, job, run, storage, restoring)
            storage["state"] = "ok"
        elif job.get("inputs"):
            raise ValueError("inputs need a bucket and a storage token")
    except StoreError as error:
        return end("failed", reason=f"restore failed ({error.code})")
    except ValueError as error:
        return end("failed", reason=str(error))

    environment = dict(
        os.environ, PYTHONUNBUFFERED="1", MODELPNT_JOB=str(run / "job.json"), MODELPNT_RUN_DIR=str(run),
        MODELPNT_OUT_DIR=str(out), MODELPNT_INPUT_DIR=str(run / "inputs"),
        MODELPNT_OUTPUT_USE=job.get("output_use", ""), MODELPNT_RUNTIME_LOCATION=json.dumps(location),
    )
    if store and job.get("cache_prefix"):
        # The workload asks for a built environment by leaving a file in
        # this folder; the token that fetches it never leaves this process.
        import modelpnt_env_cache
        cache = modelpnt_env_cache.Service(run / "cache", Store(job["bucket"], job["cache_prefix"], token), job, token)
        environment["MODELPNT_CACHE_DIR"] = str(cache.folder)
    if job.get("session_id") and job.get("work_dir"):
        # Runs of different recipes may share the machine: their install
        # stages take turns on this lock (batch_common/stages.py), because
        # native builds fill every core and the disk, while the stages that
        # use the GPU overlap.
        environment["MODELPNT_INSTALL_LOCK"] = str(Path(job["work_dir"]).parent / ".install.lock")
    with (run / "workload.log").open("ab") as log:
        workload = start(
            [sys.executable, "-u", str(run / job["entry"])], cwd=work, env=environment,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
        )
        save(state="running", workload_pid=workload.pid)
        if job.get("session_id"):
            be_nice(workload.pid)
        uploaded_after = None
        while True:
            if tick:
                tick()
            if cache:
                cache.poll()
            code = workload.poll()
            if code is None and (run / "cancel").exists():
                # Asked for by stop_pipeline, through the session's --cancel.
                stop(workload)
                return end("interrupted", stage=current_stage(out), reason="cancelled")
            if code is None and time.time() >= deadline:
                stop(workload)
                return end("deadline", stage=current_stage(out), reason="stopped at the run's hard stop time")
            done = finished_stages(out)
            # Each finished stage is uploaded while the token is still
            # young, so a reclaimed runtime loses only the stage in flight.
            if store and done != uploaded_after:
                try_push(store, job, run, storage)
                uploaded_after = done
            if code is not None:
                return end("finished" if code == 0 else "failed", stage=current_stage(out), exit_code=code)
            save(stage=current_stage(out))
            time.sleep(job.get("poll_s", 5))


def be_nice(group):
    """Lower a session workload's CPU priority a little, so the short
    calls that queue a run or read a status are answered while it builds."""
    try:
        os.setpriority(os.PRIO_PGRP, group, 5)
    except (AttributeError, OSError):
        pass


def alive(pid):
    """Whether the launcher is still there. Only a Linux runtime can tell."""
    if os.name != "posix" or not pid:
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def gpu():
    """The GPU as nvidia-smi names it, or nothing: never a guess."""
    query = ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"]
    try:
        line = subprocess.check_output(query, text=True, timeout=20, stderr=subprocess.DEVNULL).splitlines()[0]
        name, used, total = (part.strip() for part in line.split(","))
        return {"name": name, "memory_used_mib": int(used), "memory_total_mib": int(total)}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def report(run, log_bytes=0, output=""):
    """What `show_colab` and `show_batch` read: state, stage, times, GPU, a log tail."""
    job = read_json(run / "job.json", {}) or {}
    status = read_json(run / "status.json", {}) or {}
    state = status.get("state", "missing")
    if state in ("starting", "running") and not alive(status.get("pid")):
        # The launcher died without writing an end: the machine restarted
        # or the process was killed. Nothing more will happen here.
        state = "interrupted"
    queue = Path(status.get("queue_dir") or "")
    now = time.time()
    started = status.get("started_unix", now)
    out = run / job.get("out_name", "out")
    files = []
    if out.is_dir():
        files = [
            {"name": p.relative_to(out).as_posix(), "bytes": p.stat().st_size}
            for p in sorted(out.rglob("*")) if p.is_file()
        ]
    result = {
        "state": state, "stage": status.get("stage", ""), "stages_done": finished_stages(out),
        "elapsed_s": int((status.get("ended_unix") or now) - started),
        "remaining_s": max(0, int(status.get("deadline_unix", now) - now)),
        "exit_code": status.get("exit_code"), "reason": status.get("reason"),
        "storage": status.get("storage"), "gpu": gpu(), "outputs": files,
        "runtime_location": status.get("runtime_location"),
    }
    if status.get("env_cache"):
        result["env_cache"] = status["env_cache"]
    released = read_json(run / "release.json", {}) or {}
    if released.get("result"):
        # Still readable after asking: the runtime was not taken back.
        result["self_release"] = released["result"]
    if state == "queued":
        # Runs ahead of this one in its session's queue, itself included.
        ahead = [p for p in queue.glob("*.json") if p.name <= status.get("queue_entry", "")]
        result["queue_position"] = len(ahead)
    log = run / "workload.log"
    if log_bytes and log.is_file():
        with log.open("rb") as source:
            source.seek(max(0, log.stat().st_size - min(log_bytes, MAX_LOG_BYTES)))
            result["stdout"] = source.read().decode("utf-8", "replace")
    if output:
        path = out / output
        if not inside(output) or not path.is_file():
            result["file"] = {"name": output, "missing": True}
        elif path.stat().st_size > MAX_FILE_BYTES:
            result["file"] = {"name": output, "bytes": path.stat().st_size, "too_large": True}
        else:
            data = path.read_bytes()
            result["file"] = {
                "name": output, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                "base64": base64.b64encode(data).decode(),
            }
    return result


def upload(run, token):
    """Finish the upload with a fresh token, from a later short call."""
    job = read_json(run / "job.json")
    status = read_json(run / "status.json", {}) or {}
    storage = status.setdefault("storage", {"uploaded": 0})
    if not (job.get("bucket") and token):
        storage["state"] = "off"
    else:
        check_quarantine(job)
        out = run / job["out_name"]
        out.mkdir(parents=True, exist_ok=True)
        copy_log_tail(run, out)
        try_push(Store(job["bucket"], job["prefix"], token), job, run, storage)
    # The launcher owns status.json while it runs; write only once it ended.
    if status.get("state") not in ("starting", "running"):
        write_json(run / "status.json", status)
        if release(job, status):
            storage = dict(storage, released=True)
    return storage


def unassign(environ=os.environ, opener=urllib.request.urlopen):
    """Ask Colab to take this runtime back, as `google.colab.runtime.unassign()`
    does: one POST to the runtime's own management address. That function
    then tells a browser to disconnect, which a detached process has none
    of, so only the request is made here. Returns what happened in a word;
    it is never an error, because the caller has nothing else to try.

    UNVERIFIED until a first live run: that a runtime made through Colab's
    API carries TBE_RUNTIME_ADDR and honours the request."""
    address = environ.get("TBE_RUNTIME_ADDR", "")
    if not re.fullmatch(r"[A-Za-z0-9.-]+(:[0-9]{1,5})?", address):
        return "no runtime management address"
    request = urllib.request.Request(f"http://{address}/unassign", data=b"", method="POST")
    try:
        with opener(request, timeout=30) as reply:
            return "asked" if getattr(reply, "status", 200) == 200 else "refused"
    except urllib.error.HTTPError as error:
        return f"refused ({error.code})"
    except (urllib.error.URLError, OSError):
        return "unreachable"


def release_time(job, status):
    """When a run that names `release_at_unix` gives its machine up: at
    that time, or `linger_s` after it ended if nothing is left on this
    disk that the bucket lacks. None for a run that does not."""
    latest = job.get("release_at_unix")
    if not latest:
        return None
    stored = bool(job.get("bucket")) and (status.get("storage") or {}).get("state") == "ok"
    ended = status.get("ended_unix")
    if stored and ended and job.get("linger_s") is not None:
        return min(latest, ended + job["linger_s"])
    return latest


def give_up(run, sleep=time.sleep, clock=time.time, ask=unassign):
    """After the run: wait for its release time, doing nothing, then ask
    Colab to take the runtime back. A later `--upload` that stores the
    outputs brings the time forward, so status.json is read each turn."""
    job = read_json(run / "job.json", {}) or {}
    while True:
        at = release_time(job, read_json(run / "status.json", {}) or {})
        if at is None:
            return None
        if clock() >= at:
            break
        sleep(min(30, max(1, at - clock())))
    result = ask()
    write_json(run / "release.json", {"asked_unix": clock(), "result": result})
    return result


def main(argv):
    run = Path(argv[1])
    mode = argv[2] if len(argv) > 2 else ""
    if mode == "--status":
        print(json.dumps(report(run, int(argv[3]) if len(argv) > 3 else 0, argv[4] if len(argv) > 4 else "")))
        return 0
    token = sys.stdin.readline().strip()
    if mode == "--upload":
        print(json.dumps(upload(run, token)))
        return 0
    code = watch(run, token)
    give_up(run)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv))

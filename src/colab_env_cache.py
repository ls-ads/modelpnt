"""A built environment, kept in the bucket between machines.

A recipe's install stage can take twenty minutes of downloading and
compiling, and its products die with the machine's disk. This keeps them:
after a successful install the launcher archives the folders the stage
names and uploads the archive; on a later machine it downloads and unpacks
it instead of building again.

    gs://BUCKET/CACHE_PREFIX/RECIPE/KEY-IMAGE/env.tar    the folders, as one tar
    gs://BUCKET/CACHE_PREFIX/RECIPE/KEY-IMAGE/env.json   its SHA-256 and what it is for

KEY is the stage's own key (the recipe's pins). IMAGE is a fingerprint of
the machine image it was built on: Python, torch, CUDA toolkit, gcc, libc
and the folder it was built in. A virtual environment holds absolute
paths, so an archive is only ever unpacked into the folder it came from,
and a different image or folder is a different object.

The workload never sees the storage token. It leaves `request.json` in the
folder named by MODELPNT_CACHE_DIR and waits for `reply-ID.json`; the
launcher, which holds the token, does the transfer on a thread so the
run's hard stop is still enforced. The workload waits while its folders
are read or written, so an archive is never taken of a build in progress.

Nothing here is trusted beyond the bucket itself: whoever can write the
bucket can replace both files. The SHA-256 catches a damaged or half
uploaded archive, not a hostile one. Any mismatch, missing file or error
answers `miss`, and the stage builds as if there were no cache.

modelpnt copies this file next to launcher.py. Standard library only.
"""
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://storage.googleapis.com"
ARCHIVE = "env.tar"
MANIFEST = "env.json"
# Cloud Storage takes a resumable upload in multiples of 256 KiB.
PIECE = 16 * 1024 * 1024
ATTEMPTS = 5
KEY = re.compile(r"[0-9a-f]{64}")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")


class CacheError(Exception):
    """Why a transfer stopped, in words that hold no response body."""


def said(command):
    """A tool's first line of output, or nothing."""
    try:
        text = subprocess.check_output(command, stderr=subprocess.STDOUT, timeout=20).decode(errors="replace")
    except (OSError, subprocess.SubprocessError):
        return ""
    return text.strip().splitlines()[0] if text.strip() else ""


def image_facts(work, said=said):
    """What a built environment depends on outside its own folders."""
    try:
        from importlib import metadata
        torch = metadata.version("torch")
    except Exception:  # no torch on the image is a fact too
        torch = ""
    try:
        libc = "-".join(platform.libc_ver())
    except OSError:
        libc = ""
    release = re.search(r"release (\d+\.\d+)", said(["/usr/local/cuda/bin/nvcc", "--version"]) or "")
    return {
        "python": platform.python_version(), "machine": platform.machine(), "libc": libc,
        "torch": torch, "cuda": release.group(1) if release else "",
        "gcc": said(["gcc", "-dumpfullversion", "-dumpversion"]), "work": str(work),
    }


def fingerprint(facts):
    return hashlib.sha256(json.dumps(facts, sort_keys=True).encode()).hexdigest()


def inside(name):
    parts = name.split("/")
    return bool(name) and all(p and p not in (".", "..") and "\\" not in p and ":" not in p for p in parts)


def members(work, paths):
    """Every path to archive, a folder before what is in it. Links are
    kept as links and never followed."""
    for rel in paths:
        top = work / rel
        if not (top.exists() or top.is_symlink()):
            raise CacheError(f"nothing to keep at {rel}")
        yield top
        if top.is_dir() and not top.is_symlink():
            for folder, dirs, files in os.walk(top):
                dirs.sort()
                for name in sorted(dirs + files):
                    yield Path(folder) / name


class Scanned:
    """A file being archived, refused if it holds the storage token. The
    token is never written anywhere, so this should never fire; it is here
    so that a mistake elsewhere cannot put a credential in the bucket."""

    def __init__(self, source, secret):
        self.source = source
        self.secret = secret
        self.tail = b""

    def read(self, size=-1):
        data = self.source.read(size)
        if self.secret and self.secret in self.tail + data:
            raise CacheError("a file to be kept holds the storage token: nothing was cached")
        self.tail = data[-(len(self.secret) - 1):] if len(self.secret) > 1 else b""
        return data


class Upload:
    """A resumable upload written to like a file: the archive is hashed and
    sent piece by piece as tar produces it, so it is never whole in memory
    or on disk. A piece that fails is asked about and sent again from the
    byte Cloud Storage last kept."""

    def __init__(self, store, name, stop, opener=None, sleep=time.sleep):
        self.store = store
        self.stop = stop
        self.opener = opener or (lambda request: urllib.request.urlopen(request, timeout=300))
        self.sleep = sleep
        self.digest = hashlib.sha256()
        self.buffer = bytearray()
        self.sent = 0
        url = f"{API}/upload/storage/v1/b/{store.bucket}/o?uploadType=resumable&name={store._object(name)}"
        headers = {"Content-Length": "0", "X-Upload-Content-Type": "application/x-tar"}
        with store._open(url, data=b"", headers=headers) as reply:
            self.session = reply.headers.get("Location", "")
        if not self.session.startswith(API + "/"):
            raise CacheError("the bucket did not open an upload")

    def write(self, data):
        self.digest.update(data)
        self.buffer += data
        while len(self.buffer) >= PIECE:
            self._send(bytes(self.buffer[:PIECE]), None)
            del self.buffer[:PIECE]
        return len(data)

    def finish(self):
        """Send what is left and close the object. Returns (bytes, SHA-256)."""
        total = self.sent + len(self.buffer)
        self._send(bytes(self.buffer), total)
        self.buffer.clear()
        return total, self.digest.hexdigest()

    def _put(self, body, content_range):
        """One request to the upload. Returns the bytes Cloud Storage now
        holds, or None when the object is complete."""
        request = urllib.request.Request(self.session, data=body, method="PUT")
        request.add_header("Content-Length", str(len(body)))
        request.add_header("Content-Range", content_range)
        try:
            with self.opener(request) as reply:
                reply.read()
            return None
        except urllib.error.HTTPError as error:
            if error.code != 308:
                raise CacheError(f"upload refused ({error.code})") from None
            kept = re.fullmatch(r"bytes=0-(\d+)", error.headers.get("Range") or "")
            return int(kept.group(1)) + 1 if kept else 0

    def _send(self, piece, total):
        """Send one piece that starts at `self.sent`; `total` is known only
        for the last. Repeats from wherever the bucket says it is."""
        end = self.sent + len(piece)
        size = "*" if total is None else str(total)
        for attempt in range(ATTEMPTS):
            if self.stop.is_set():
                raise CacheError("stopped")
            rest = piece[len(piece) - (end - self.sent):] if end > self.sent else b""
            span = f"bytes {self.sent}-{end - 1}/{size}" if rest else f"bytes */{size}"
            try:
                kept = self._put(rest, span)
            except (urllib.error.URLError, OSError):
                self.sleep(2 ** attempt)
                try:
                    kept = self._put(b"", "bytes */*")
                except (urllib.error.URLError, OSError):
                    continue
            if kept is None:
                if total is None:
                    raise CacheError("the bucket closed the upload early")
                self.sent = end
                return
            if not self.sent <= kept <= end:
                raise CacheError("the bucket holds bytes this upload did not send")
            self.sent = kept
            if kept == end and total is None:
                return
        raise CacheError("upload did not get through")


class Hashed:
    """A download, hashed and counted as tar reads it."""

    def __init__(self, source):
        self.source = source
        self.digest = hashlib.sha256()
        self.count = 0

    def read(self, size=-1):
        data = self.source.read(size)
        self.digest.update(data)
        self.count += len(data)
        return data


class Cache:
    """The archives of one recipe, on one machine image, in one work folder."""

    def __init__(self, store, recipe, work, secret="", facts=None):
        self.store = store
        self.recipe = recipe
        self.work = Path(work)
        self.secret = secret if callable(secret) else (lambda: secret)
        self.facts = facts or image_facts(self.work)
        # Archives found damaged here: the next save replaces them.
        self.bad = set()

    def folder(self, key):
        if not KEY.fullmatch(key) or not NAME.fullmatch(self.recipe):
            raise CacheError("a cache key is a SHA-256 and a recipe a plain name")
        return f"{self.recipe}/{key[:24]}-{fingerprint(self.facts)[:16]}"

    def manifest(self, key):
        """The record beside an archive, or None when there is none."""
        url = f"{API}/storage/v1/b/{self.store.bucket}/o/{self.store._object(self.folder(key) + '/' + MANIFEST)}"
        try:
            with self.store._open(url + "?alt=media") as reply:
                value = json.loads(reply.read(1 << 20))
        except ValueError:
            return None
        except Exception as error:  # the launcher's StoreError: its code is all it carries
            if getattr(error, "code", None) == 404:
                return None
            raise
        return value if isinstance(value, dict) else None

    def fits(self, manifest, key, paths):
        """Whether an archive is for exactly this: key, image, folder, paths."""
        return (
            isinstance(manifest, dict) and manifest.get("key") == key and manifest.get("facts") == self.facts
            and manifest.get("paths") == list(paths) and KEY.fullmatch(str(manifest.get("sha256", "")))
            and isinstance(manifest.get("bytes"), int)
        )

    def clear(self, paths):
        for rel in paths:
            target = self.work / rel
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target, ignore_errors=True)
            else:
                target.unlink(missing_ok=True)

    def restore(self, key, paths, stop=None):
        """Unpack the archive into the work folder, or say why not. On
        anything but a hit the named paths are left absent, so the stage
        builds into clean folders. `stop` ends it between two files: the
        run it was for is over, and nothing else may be writing here."""
        started = time.time()
        paths = list(paths)
        if not paths or not all(inside(p) for p in paths):
            return {"state": "miss", "reason": "unexpected path"}
        try:
            manifest = self.manifest(key)
            if manifest is None:
                return {"state": "miss", "reason": "nothing cached for this recipe on this image"}
            if not self.fits(manifest, key, paths):
                return {"state": "miss", "reason": "the cached archive is for other pins, another image or other folders"}
            self.clear(paths)
            roots = {p.split("/")[0] for p in paths}
            url = f"{API}/storage/v1/b/{self.store.bucket}/o/{self.store._object(self.folder(key) + '/' + ARCHIVE)}"
            with self.store._open(url + "?alt=media") as reply:
                source = Hashed(reply)
                with tarfile.open(fileobj=source, mode="r|") as tar:
                    for member in tar:
                        if stop is not None and stop.is_set():
                            raise CacheError("stopped")
                        if not inside(member.name) or member.name.split("/")[0] not in roots:
                            raise CacheError("the archive holds a path the stage did not name")
                        tar.extract(member, self.work, filter="tar")
                while source.read(1 << 20):
                    pass
            if source.count != manifest["bytes"] or source.digest.hexdigest() != manifest["sha256"]:
                raise CacheError("the archive is not the one its record describes")
        except Exception as error:  # every failure is a miss: the stage builds instead
            self.clear(paths)
            if str(error) != "stopped":
                self.bad.add(key)
            reason = str(error) if isinstance(error, CacheError) else f"restore failed ({type(error).__name__})"
            return {"state": "miss", "reason": reason, "seconds": round(time.time() - started, 1)}
        return {"state": "hit", "bytes": source.count, "sha256": manifest["sha256"],
                "info": manifest.get("info", {}), "seconds": round(time.time() - started, 1)}

    def save(self, key, paths, info, stop):
        """Archive the named paths and upload them, unless a good archive
        is already there. The record is written last, so an upload that
        stopped half way is not mistaken for a cache."""
        started = time.time()
        paths = list(paths)
        if not paths or not all(inside(p) for p in paths):
            return {"state": "failed", "reason": "unexpected path"}
        try:
            if key not in self.bad and self.fits(self.manifest(key), key, paths):
                return {"state": "exists"}
            secret = self.secret().encode()
            upload = Upload(self.store, self.folder(key) + "/" + ARCHIVE, stop)
            with tarfile.open(fileobj=upload, mode="w|", bufsize=1 << 20, format=tarfile.PAX_FORMAT) as tar:
                tar.copybufsize = 1 << 20
                for path in members(self.work, paths):
                    if stop.is_set():
                        raise CacheError("stopped")
                    entry = tar.gettarinfo(str(path), path.relative_to(self.work).as_posix())
                    if entry is None:
                        continue  # a socket or the like: not part of an environment
                    if entry.isreg():
                        with path.open("rb") as source:
                            tar.addfile(entry, Scanned(source, secret))
                    else:
                        tar.addfile(entry)
            size, digest = upload.finish()
            record = {"key": key, "facts": self.facts, "paths": paths, "sha256": digest, "bytes": size,
                      "recipe": self.recipe, "info": info, "created_unix": int(time.time())}
            body = json.dumps(record, sort_keys=True).encode()
            if secret and secret in body:
                raise CacheError("the record holds the storage token: nothing was cached")
            name = self.store._object(self.folder(key) + "/" + MANIFEST)
            url = f"{API}/upload/storage/v1/b/{self.store.bucket}/o?uploadType=media&name={name}"
            headers = {"Content-Type": "application/json", "Content-Length": str(len(body))}
            with self.store._open(url, data=body, headers=headers) as reply:
                reply.read()
            self.bad.discard(key)
        except Exception as error:
            if isinstance(error, CacheError):
                reason = str(error)
            elif getattr(error, "code", None) is not None:
                reason = f"storage request failed ({error.code})"
            else:
                reason = f"save failed ({type(error).__name__})"
            return {"state": "failed", "reason": reason, "seconds": round(time.time() - started, 1)}
        return {"state": "saved", "bytes": size, "sha256": digest, "seconds": round(time.time() - started, 1)}


class Service:
    """Answers the workload's requests, one at a time, off the launcher's
    own loop. `events` is what the run's status reports of it."""

    def __init__(self, folder, store, job, token, cache=None):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        recipe = (job.get("recipe") or {}).get("name", "")
        work = Path(job.get("work_dir") or self.folder.parent / "work")
        self.cache = cache or Cache(store, recipe, work, token)
        self.stop = threading.Event()
        self.thread = None
        self.seen = ""
        self.events = []

    def poll(self):
        """Called on every turn of the launcher's loop: start the request
        that is waiting, if none is being answered."""
        cancel = _read(self.folder / "cancel.json")
        if cancel and cancel.get("id") == self.seen:
            self.stop.set()
        if self.thread and self.thread.is_alive():
            return
        request = _read(self.folder / "request.json")
        if not request or request.get("id") == self.seen or not NAME.fullmatch(str(request.get("id", ""))):
            return
        self.seen = request["id"]
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._answer, args=(request, self.stop), daemon=True)
        self.thread.start()

    def _answer(self, request, stop):
        action, key, paths = request.get("action"), str(request.get("key", "")), request.get("paths") or []
        try:
            if action == "restore":
                reply = self.cache.restore(key, paths, stop)
            elif action == "save":
                reply = self.cache.save(key, paths, request.get("info") or {}, stop)
            else:
                reply = {"state": "failed", "reason": "unknown request"}
        except Exception as error:  # a reply always comes, so the workload never waits for nothing
            reply = {"state": "failed", "reason": type(error).__name__}
        self.events.append({k: reply[k] for k in ("state", "reason", "bytes", "seconds") if k in reply} | {"action": action})
        partial = self.folder / f"reply-{request['id']}.tmp"
        partial.write_text(json.dumps(reply), encoding="utf-8")
        os.replace(partial, self.folder / f"reply-{request['id']}.json")

    def close(self):
        """The run is ending: stop a transfer in flight and wait for it to
        let go of the work folder, which the next run may be given."""
        self.stop.set()
        if self.thread:
            self.thread.join(120)


def _read(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None

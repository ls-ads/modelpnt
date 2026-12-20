"""What the launcher's tests share: the three files modelpnt copies to a
runtime, loaded under the names they have there, and a stand-in for Cloud
Storage. Nothing reaches the network."""
import importlib.util
import io
import json
from pathlib import Path
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

SRC = Path(__file__).resolve().parents[1] / "src"
TOKEN = "ya29.planted-token"


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, SRC / file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


launcher = load("launcher", "colab_launcher.py")
env_cache = load("modelpnt_env_cache", "colab_env_cache.py")
session = load("modelpnt_session", "colab_session.py")


class Reply(io.BytesIO):
    def __init__(self, body=b"{}", headers=None):
        super().__init__(body)
        self.headers = headers or {}
        self.status = 200


class Bucket:
    """Objects by full name, behind the calls the launcher and the
    environment cache make, resumable uploads included."""

    def __init__(self, objects=None, tokens=(TOKEN,)):
        self.objects = dict(objects or {})
        self.tokens = set(tokens)
        self.requests = []
        self.uploads = {}
        # Fail the n-th piece of a resumable upload once, keeping `keep` bytes of it.
        self.break_piece = None
        self.keep = 0

    def error(self, request, code, headers=None):
        return urllib.error.HTTPError(request.full_url, code, "secret body", headers or {}, io.BytesIO(b"secret body"))

    def __call__(self, request, timeout=None):
        self.requests.append(request)
        url = urllib.parse.urlparse(request.full_url)
        query = urllib.parse.parse_qs(url.query)
        if "upload_id" in query:
            return self.piece(request, query["upload_id"][0])
        token = (request.get_header("Authorization") or "").removeprefix("Bearer ")
        if token not in self.tokens:
            raise self.error(request, 401)
        if url.path.startswith("/upload/") and query["uploadType"] == ["resumable"]:
            ident = str(len(self.uploads) + 1)
            self.uploads[ident] = {"name": query["name"][0], "data": bytearray(), "pieces": 0}
            return Reply(headers={"Location": f"{launcher.API}/upload/storage/v1/b/b/o?upload_id={ident}"})
        if url.path.startswith("/upload/"):
            body = request.data if isinstance(request.data, bytes) else request.data.read()
            assert request.get_header("Content-length") == str(len(body))
            self.objects[query["name"][0]] = body
            return Reply()
        if query.get("alt") == ["media"]:
            name = urllib.parse.unquote(url.path.split("/o/", 1)[1])
            if name not in self.objects:
                raise self.error(request, 404)
            data, asked = self.objects[name], request.get_header("Range")
            if asked:
                start, end = (int(part) for part in asked.removeprefix("bytes=").split("-"))
                data = data[start:end + 1]
            return Reply(data)
        prefix = query["prefix"][0]
        items = [{"name": n, "size": str(len(d))} for n, d in sorted(self.objects.items()) if n.startswith(prefix)]
        return Reply(json.dumps({"items": items}).encode())

    def piece(self, request, ident):
        upload = self.uploads[ident]
        held = upload["data"]
        span = request.get_header("Content-range")
        kept = {"Range": f"bytes=0-{len(held) - 1}"} if held else {}
        asked = re.fullmatch(r"bytes \*/(\*|\d+)", span)
        if asked:
            if asked.group(1) == "*" or int(asked.group(1)) != len(held):
                raise self.error(request, 308, kept)
        else:
            start, end, total = re.fullmatch(r"bytes (\d+)-(\d+)/(\*|\d+)", span).groups()
            assert int(start) == len(held), "a piece must start where the last one ended"
            assert len(request.data) == int(end) - int(start) + 1
            upload["pieces"] += 1
            if self.break_piece == upload["pieces"]:
                self.break_piece = None
                held += request.data[:self.keep]
                raise urllib.error.URLError("connection reset")
            held += request.data
            if total == "*" or int(total) != len(held):
                raise self.error(request, 308, {"Range": f"bytes=0-{len(held) - 1}"})
        self.objects[urllib.parse.unquote(upload["name"])] = bytes(held)
        return Reply()

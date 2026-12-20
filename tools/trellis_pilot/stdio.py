"""Pilot transport for a dedicated, authenticated binary pipe.

Frames use a four-byte big-endian JSON header length, the UTF-8 header and
exactly the declared number of raw bytes. The caller owns authentication,
stream lifetime and timeouts. Never attach this to an unauthenticated socket.
"""
import json
import re
import struct

from .transport import MAX_BODY
from .worker import unique

MAX_HEADER = 4096


def exact(source, count):
    data = bytearray()
    while len(data) < count:
        part = source.read(count - len(data))
        if not part:
            raise EOFError("truncated frame")
        data.extend(part)
    return bytes(data)


def read_frame(source):
    first = source.read(1)
    if not first:
        return None
    size, = struct.unpack(">I", first + exact(source, 3))
    if not 0 < size <= MAX_HEADER:
        raise ValueError("invalid frame header size")
    header = json.loads(exact(source, size).decode("utf-8"), object_pairs_hook=unique)
    if not isinstance(header, dict):
        raise ValueError("expected a header")
    count = header.pop("bytes", None)
    if type(count) is not int or not 0 <= count <= MAX_BODY:
        raise ValueError("invalid frame size")
    return header, exact(source, count)


def write_frame(target, header, payload=b""):
    if len(payload) > MAX_BODY:
        raise ValueError("oversize payload")
    raw = json.dumps(dict(header, bytes=len(payload)), allow_nan=False).encode()
    if len(raw) > MAX_HEADER:
        raise ValueError("oversize header")
    # Use buffered writers. Never silently advance to the next frame on a short write.
    for part in (struct.pack(">I", len(raw)), raw, payload):
        if part and target.write(part) != len(part):
            raise OSError("short write")
    target.flush()


def serve(worker, source, target):
    """One sequential request per reply. Stop on framing errors, including short EOF."""
    try:
        while (frame := read_frame(source)) is not None:
            request, body = frame
            if (set(request) != {"method", "path"} or request["method"] not in ("PUT", "GET")
                    or (request["method"] == "GET" and body)
                    or not re.fullmatch(r"/v1/[A-Za-z0-9./_-]{1,1020}", request["path"])):
                return False
            code, headers, data = worker.handle(request["method"], request["path"], body)
            write_frame(target, {"status": code, "headers": headers}, data)
        return True
    except (ValueError, EOFError, OSError, TypeError, RecursionError):
        return False

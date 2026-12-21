"""Bounded benchmark scheduler for one dedicated TRELLIS resident."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile
from threading import Lock
import time

if __package__:
    from . import batch_probe
else:
    import batch_probe


def options(image):
    width, streams, adaptive, overlap, writers = json.loads(image.info["modelpnt_grid"])
    values = width, streams, adaptive, overlap, writers
    if (any(type(v) is not int for v in values) or width not in (1, 2, 4, 8, 16)
            or streams not in (1, 2) or adaptive not in (0, 1)
            or overlap not in (0, 1) or writers not in (1, 2)):
        raise ValueError("unsupported grid settings")
    return values


def dispatch(requests, width, streams, adaptive, overlap, infer, emit):
    """One FIFO of compatible requests. Refill a slot as soon as it is free."""
    pending = list(requests)
    # Replay a single-image request every 2 ms for the adaptive cells.
    # Admission is independent of service completion, with bounded coalescing.
    start = time.monotonic()
    consumed = 0
    slots = list(range(streams))
    outstanding = {}
    exports = []
    with ThreadPoolExecutor(max_workers=streams) as pool:
        while outstanding or pending:
            while slots and pending:
                slot = slots.pop(0)
                if adaptive:
                    first = start + .002*consumed
                    until = max(first, time.monotonic()) + .001*width
                    desired = first + .002*(min(width, len(pending))-1)
                    delay = min(until, desired)-time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                    ready = 1 + int((time.monotonic()-first)/.002)
                    size = min(width, len(pending), max(1, ready))
                    consumed += size
                    group, pending = pending[:size], pending[size:]
                else:
                    group = pending.pop(0)
                outstanding[pool.submit(infer, slot, group)] = slot
            done, _ = wait(outstanding, return_when=FIRST_COMPLETED)
            for future in done:
                slot = outstanding.pop(future)
                handles = emit(future.result())
                if not overlap:
                    for handle in handles:
                        handle.result()
                exports.extend(handles)
                slots.append(slot)
    for handle in exports:
        handle.result()


def generate(recipe, pipeline, voxel, image, target, export, validate):
    import torch

    config = options(image)
    width, streams, adaptive, overlap, writers = config
    images = batch_probe.split(image)
    n = len(images)
    if n > 32 or n % width or n < width*streams:
        raise ValueError("incomplete resident workload")
    free, total = torch.cuda.mem_get_info()
    trace = dict(width=n, config=config, members=[], start=time.time(), phase="inference",
                 device_free_before_bytes=free, device_total_bytes=total, batches=[], exports=[])
    seed = int(recipe["params"]["seed"])
    # Compiled contexts use the original stream. The upstream shape decoder
    # mutates resolution, and the native mesh converter needs exclusive use.
    default = torch.cuda.default_stream()
    gpu = Lock()
    lanes = [torch.cuda.Stream() for _ in range(streams)]
    origin = time.monotonic()
    torch.cuda.synchronize()

    def stamp():
        return time.monotonic()-origin

    class View:
        def __init__(self, row):
            self.row = row

        def __getattr__(self, name):
            return getattr(pipeline, name)

        def get_cond(self, group, resolution):
            with gpu, torch.cuda.stream(default):
                cond = pipeline.get_cond(group, resolution)
                default.synchronize()
                if hasattr(pipeline.image_cond_model, "report"):
                    self.row["backend"] = pipeline.image_cond_model.report()
                self.row["flow_start"] = stamp()
                return cond

        def decode_latent(self, shape, tex, resolution):
            torch.cuda.current_stream().synchronize()
            self.row["flow_end"] = stamp()
            with gpu, torch.cuda.stream(default):
                result = pipeline.decode_latent(shape, tex, resolution)
                default.synchronize()
                return result

    def infer(slot, group):
        with torch.no_grad(), torch.cuda.stream(lanes[slot]):
            row = dict(slot=slot, indices=group, start=stamp())
            trace["batches"].append(row)
            meshes = batch_probe.sample(View(row), [images[i] for i in group], seed, row, resident=True)
            lanes[slot].synchronize()
            if len(meshes) != len(group):
                raise ValueError("wrong member count")
            row.update(end=stamp(), phase="complete")
            return list(zip(group, meshes))

    with tempfile.TemporaryDirectory(dir=target.parent) as tmp, tarfile.open(target, "w") as archive:
        def write(i, mesh):
            path = Path(tmp)/f"{i:02}.glb"
            with gpu, torch.no_grad(), torch.cuda.stream(default):
                row = dict(index=i, start=stamp())
                glb = export(recipe, voxel, mesh, path)
                default.synchronize()
            row["cpu_start"] = stamp()
            glb.export(str(path), extension_webp=False)
            validate(recipe, path)
            row["end"] = stamp()
            trace["exports"].append(row)

        def emit(results):
            return [pool.submit(write, i, mesh) for i, mesh in results]

        requests = list(range(n))
        if not adaptive:
            requests = [requests[i:i+width] for i in range(0, n, width)]
        try:
            with ThreadPoolExecutor(max_workers=writers) as pool:
                dispatch(requests, width, streams, adaptive, overlap, infer, emit)
            trace["sample_s"] = max(r["end"] for r in trace["batches"])
            trace["phase"] = "archive"
            for i, im in enumerate(images):
                path = Path(tmp)/f"{i:02}.glb"
                archive.add(path, arcname=path.name)
                trace["members"].append(dict(source=hashlib.sha256(im.tobytes()).hexdigest(),
                                             mesh=hashlib.sha256(path.read_bytes()).hexdigest()))
            trace["phase"] = "complete"
        except Exception as exc:
            trace["error"] = type(exc).__name__
            trace["cuda_oom"] = isinstance(exc, torch.cuda.OutOfMemoryError)
    trace["end"] = time.time()
    trace["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    return trace, None

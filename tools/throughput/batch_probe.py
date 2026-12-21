"""Resident-only PyTorch probe for pinned TRELLIS.2 512."""
import hashlib
import inspect
from pathlib import Path
import tarfile
import tempfile
import time
import types


WIDTHS = (1, 2, 4, 8, 16, 32, 64)


class Noise:
    """Give each sample its serial CPU noise stream, without changing global torch."""

    def __init__(self, torch, streams, counts):
        self.torch, self.streams, self.counts = torch, streams, counts
        self.used = False

    def __getattr__(self, name):
        return getattr(self.torch, name)

    def randn(self, rows, *dims):
        if self.used or rows != sum(self.counts) or len(self.streams) != len(self.counts):
            raise ValueError("unexpected sampler noise layout")
        self.used = True
        return self.torch.cat([self.torch.randn(n, *dims, generator=g)
                               for n, g in zip(self.counts, self.streams)])

    def call(self, method, *args):
        fn = inspect.unwrap(method.__func__)
        scoped = types.FunctionType(fn.__code__, dict(fn.__globals__, torch=self),
                                    fn.__name__, fn.__defaults__, fn.__closure__)
        result = scoped(method.__self__, *args)
        if not self.used:
            raise ValueError("sampler changed")
        return result


def sample(p, images, seed, trace, resident=False):
    import torch

    n = len(images)
    if n == 1 and not resident:
        return p.run(images[0], seed=seed, pipeline_type="512")

    def counts(coords):
        ids = coords[:, 0].long()
        sizes = ids.bincount(minlength=n).tolist()
        if len(sizes) != n or min(sizes) < 1 or (ids[1:] < ids[:-1]).any():
            raise ValueError("invalid sparse ordering")
        return sizes

    with torch.no_grad():
        streams = [torch.Generator().manual_seed(seed) for _ in images]
        prepared = [p.preprocess_image(im) for im in images]
        if not resident:
            torch.manual_seed(seed)
        trace["phase"] = "conditioning"
        cond = p.get_cond(prepared, 512)
        if cond["cond"].shape[0] != n:
            raise ValueError("conditioning width")
        trace["phase"] = "structure"
        coords = Noise(torch, streams, [1]*n).call(p.sample_sparse_structure, cond, 32, n, {})
        trace["phase"] = "shape"
        shape = Noise(torch, streams, counts(coords)).call(
            p.sample_shape_slat, cond, p.models["shape_slat_flow_model_512"], coords, {})
        trace["phase"] = "texture"
        tex = Noise(torch, streams, counts(shape.coords)).call(
            p.sample_tex_slat, cond, p.models["tex_slat_flow_model_512"], shape, {})
        if not resident:
            torch.cuda.empty_cache()
        trace["phase"] = "decode"
        return p.decode_latent(shape, tex, 512)


def split(image):
    if image.mode != "RGBA" or image.width != 512 or image.height % 512 or image.height // 512 not in WIDTHS:
        raise ValueError(f"expected a vertical strip of 512 RGBA cutouts, count in {WIDTHS}")
    return [image.crop((0, y, 512, y+512)) for y in range(0, image.height, 512)]


def generate(recipe, pipeline, voxel, image, target, export, validate):
    import torch

    images = split(image)
    free, total = torch.cuda.mem_get_info()
    trace = dict(width=len(images), members=[], start=time.time(), phase="sample",
                 device_free_before_bytes=free, device_total_bytes=total)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder, tarfile.open(target, "w") as archive:
        try:
            meshes = sample(pipeline, images, int(recipe["params"]["seed"]), trace)
            torch.cuda.synchronize()
            trace["sample_s"] = time.time() - trace["start"]
            if len(meshes) != len(images):
                raise ValueError("wrong output count")
            trace["phase"] = "export"
            for i, mesh in enumerate(meshes):
                path = Path(folder) / f"{i:02}.glb"
                export(recipe, voxel, mesh, path)
                validate(recipe, path)
                archive.add(path, arcname=path.name)
                trace["members"].append(dict(source=hashlib.sha256(images[i].tobytes()).hexdigest(),
                                             mesh=hashlib.sha256(path.read_bytes()).hexdigest()))
            torch.cuda.synchronize()
            trace["phase"] = "complete"
        except Exception as error:
            # Return only diagnostic type and stage. The driver halts on any failed receipt.
            trace["error"] = type(error).__name__
            trace["cuda_oom"] = isinstance(error, torch.cuda.OutOfMemoryError)
    trace["end"] = time.time()
    trace["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    return trace, None

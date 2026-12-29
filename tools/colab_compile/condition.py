"""Replay trusted batch-one plans from this session on two pinned photos."""
import gc
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from torchvision.transforms.functional import normalize, to_pil_image, to_tensor

import adapter
from profiles import Profile, verify_file, digest
from engines import explicit_stream, compare

BACKENDS = ("native", "onnx", "trt")


def originals():
    from io import BytesIO
    from urllib.request import urlopen
    base = "https://raw.githubusercontent.com/pytorch/vision/4174d08e42fb04453a373a1208bb086913347adf/gallery/assets/"
    examples = []
    for name, expected in (("dog1.jpg", "df29f9d97043337d85ec53729364db818e7f923c"),
                           ("pottery.jpg", "4437298f164eeb8e3914ec4e9f38e5f58e0b88f3")):
        with urlopen(base + name, timeout=45) as src:
            data = src.read(8 << 20)
        if hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest() != expected:
            raise ValueError("fixture digest")
        im = Image.open(BytesIO(data)).convert("RGB")
        scale = min(1, 1024/max(im.size))
        if scale < 1:
            im = im.resize((int(im.width*scale), int(im.height*scale)), Image.Resampling.LANCZOS)
        examples.append(im)
    return examples


def crop(rgb, logits, size=512):
    alpha = to_pil_image(logits.sigmoid().cpu().squeeze()).resize(rgb.size)
    rgba = rgb.copy()
    rgba.putalpha(alpha)
    rows, cols = np.where(np.asarray(alpha) > 204)
    if not len(rows):
        raise ValueError("empty foreground")
    x, y = (cols.min()+cols.max())/2, (rows.min()+rows.max())/2
    radius = max(np.ptp(cols), np.ptp(rows))//2
    if radius < 1:
        raise ValueError("invalid crop")
    image = np.asarray(rgba.crop((x-radius, y-radius, x+radius, y+radius)), dtype=np.float32)/255
    rgb = Image.fromarray((image[:, :, :3]*image[:, :, 3:]*255).astype(np.uint8))
    return normalize(to_tensor(rgb.resize((size,size), Image.Resampling.LANCZOS)),
                     [.485,.456,.406], [.229,.224,.225])[None].contiguous()


def load_runner(tag, folder, expected):
    import tensorrt as trt
    import onnxruntime as ort
    stream = torch.cuda.current_stream()
    shape = tuple(expected.shape)
    if tag == "trt":
        log = trt.Logger(trt.Logger.ERROR)
        runtime = trt.Runtime(log)
        engine = runtime.deserialize_cuda_engine((folder/"model.engine").read_bytes())
        if engine is None or engine.num_io_tensors != 2:
            raise ValueError("bad engine")
        ctx = engine.create_execution_context()

        def run(x):
            if log is None or runtime is None or torch.cuda.current_stream() != stream:
                raise RuntimeError("unexpected execution context")
            y = torch.empty(shape, device=x.device)
            for name, tensor in (("x0",x), ("result",y)):
                if (engine.get_tensor_dtype(name) != trt.float32 or tensor.dtype != torch.float32
                        or tuple(engine.get_tensor_shape(name)) != tuple(tensor.shape)
                        or not tensor.is_contiguous() or tensor.device.index != 0
                        or not ctx.set_tensor_address(name, tensor.data_ptr())):
                    raise ValueError("wrong binding")
            if not ctx.execute_async_v3(stream.cuda_stream):
                raise RuntimeError("execution failed")
            return y
        return run

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    options = dict(user_compute_stream=str(stream.cuda_stream), use_tf32="0")
    session = ort.InferenceSession(str(folder/"optimized.onnx"), sess_options=opts,
                                   providers=[("CUDAExecutionProvider", options)])
    session.disable_fallback()
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("no CUDA")
    inp, = session.get_inputs()
    out, = session.get_outputs()
    if inp.type != "tensor(float)" or out.type != "tensor(float)" or tuple(out.shape) != shape:
        raise ValueError("output mismatch")

    def run(x):
        if (torch.cuda.current_stream() != stream or not x.is_contiguous() or x.device.index != 0
                or x.dtype != torch.float32 or list(x.shape) != inp.shape):
            raise ValueError("input mismatch")
        y = torch.empty(shape, device=x.device)
        binding = session.io_binding()
        binding.bind_input(inp.name, "cuda", 0, np.float32, inp.shape, x.data_ptr())
        binding.bind_output(out.name, "cuda", 0, np.float32, shape, y.data_ptr())
        session.run_with_iobinding(binding)
        return y
    return run


@torch.no_grad()
def run(weights, build, root, size=512):
    import tensorrt as trt
    import onnxruntime as ort
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    native_only = build == Path("native")
    profile = Profile()
    if not native_only:
        path, = (build/"out").glob("*/report.json")
        report = json.loads(path.read_bytes())
        facts = report["provenance"]
        profile = Profile(**report["profile"])
        if (report["state"] != "pass" or profile.batch != 1 or facts["model"] != adapter.MODEL
                or adapter.REVISION != facts["revision"] or facts["gpu"] != torch.cuda.get_device_name()
                or facts["trt"] != trt.__version__ or facts["ort"] != ort.__version__
                or facts["sources"]["adapter.py"] != digest(Path(adapter.__file__))):
            raise ValueError("incompatible build")
        for name, sha in report["files"].items():
            verify_file(path.parent/name, sha)
    mask = adapter.MODEL == "briaai/RMBG-2.0"
    if size not in (512, 1024) or (size != 512 and not (mask and native_only)):
        raise ValueError("expected a native mask job for high-resolution crops")
    torch.manual_seed(42)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        model, _ = adapter.load(weights, profile)
        model.eval().cuda()
        if mask:
            photos = originals()
            xs = [normalize(to_tensor(im.resize((1024,1024), Image.Resampling.BILINEAR)),
                            [.485,.456,.406], [.229,.224,.225])[None].contiguous().cuda() for im in photos]
            inputs = {k:xs for k in BACKENDS}
        else:
            inputs = {k:list(v.cuda().split(1)) for k,v in load_file(str(root/"crops.safetensors")).items()}
        outputs = {"native": [model(x).float().clone() for x in inputs["native"]]}
    del model
    torch.cuda.synchronize()
    with explicit_stream(torch):
        for tag in (() if native_only else BACKENDS[1:]):
            runner = load_runner(tag, path.parent, outputs["native"][0])
            outputs[tag] = [runner(x).clone() for x in inputs[tag]]
            for index, (y, ref) in enumerate(zip(outputs[tag], outputs["native"], strict=True)):
                print(json.dumps(dict(index=index, backend=tag, **compare(torch,y,ref))), flush=True)
            torch.cuda.synchronize()
            del runner
            gc.collect()
    if mask:
        outputs = {k:[crop(im, y, size) for im,y in zip(photos, ys, strict=True)] for k,ys in outputs.items()}
    target = root/("crops.safetensors" if mask else "features.safetensors")
    save_file({k:torch.cat(ys).contiguous().cpu() for k,ys in outputs.items()}, str(target))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:4]), *map(int, sys.argv[4:]))

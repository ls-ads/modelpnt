"""Private resident encoder trial. Imported only by the generated recipe."""
import gc
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

INPUT = (1, 3, 512, 512)
OUTPUT = (1, 1029, 1024)  # CLS, four register tokens and 32x32 patches
ADDONS = {
    "onnx": ("onnx==1.17.0", "onnxruntime-gpu==1.21.0", "coloredlogs==15.0.1",
             "humanfriendly==10.0", "flatbuffers==25.2.10"),
    "trt": tuple(f"tensorrt-cu12{s}==10.9.0.34" for s in ("", "-bindings", "-libs")),
}
REPEATS = 15


def elapsed(start):
    return round(time.perf_counter() - start, 4)


def install(python, backend):
    """Separate pilot dependencies from the verified prebuilt environment."""
    root = Path(tempfile.mkdtemp(prefix="encoder-", dir=Path.cwd()))
    status = {}
    for name, packages in ADDONS.items():
        if name == "trt" and backend not in ("trt", "trt-fp32"):
            continue
        start = time.perf_counter()
        args = [str(python), "-m", "pip", "--isolated", "install", "--no-input",
                "--disable-pip-version-check", "--no-deps", "--no-cache-dir",
                "--target", str(root / name)]
        if name == "trt":
            args.extend(["--extra-index-url", "https://pypi.nvidia.com"])
        else:
            args.append("--only-binary=:all:")
        try:
            subprocess.run([*args, *packages], check=True, timeout=420,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            state = "installed"
        except (OSError, subprocess.SubprocessError) as exc:
            state = type(exc).__name__
        status[name] = {"state": state, "seconds": elapsed(start)}
    Path(".pilot-addons.json").write_text(json.dumps({"dir": root.name, "status": status}), "utf-8")


def gate(quality, source_ms, candidate_ms):
    if not quality or not all(math.isfinite(v) for v in quality.values()):
        return "nonfinite"
    if (quality["cosine"] < 0.9999 or quality["relative_rmse"] > 0.01
            or quality["max_abs"] > 0.1):
        return "parity"
    if not 0 < source_ms < math.inf or not 0 < candidate_ms <= source_ms * 0.9:
        return "latency"
    return "pass"


def quality(torch, result, expected):
    if (tuple(result.shape) != OUTPUT or result.dtype != expected.dtype or
            result.device != expected.device or not result.is_cuda):
        raise ValueError("output contract")
    a, b = result.float().reshape(-1), expected.float().reshape(-1)
    diff = a - b
    values = {
        "cosine": torch.nn.functional.cosine_similarity(a, b, dim=0).item(),
        "relative_rmse": (diff.norm() / b.norm().clamp(min=1e-9)).item(),
        "max_abs": diff.abs().max().item(),
    }
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError("nonfinite tensor")
    return values


def timing(torch, fn, sample):
    for _ in range(4):
        fn(sample)
    torch.cuda.synchronize()
    intervals = []
    for _ in range(REPEATS):
        before, after = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        before.record()
        fn(sample)
        after.record()
        after.synchronize()
        intervals.append(before.elapsed_time(after))
    return {"median_ms": round(statistics.median(intervals), 5), "max_ms": round(max(intervals), 5)}


def fixed_features(torch, model, pixels, position):
    # Mirror the pinned DINOv3 feature path. The legacy ONNX exporter cannot
    # infer a constant normalized_shape from a traced slice of hidden.shape.
    pixels = pixels.to(model.embeddings.patch_embeddings.weight.dtype)
    hidden = model.embeddings(pixels, bool_masked_pos=None)
    for layer in model.layer:
        hidden = layer(hidden, position_embeddings=position)
    return torch.nn.functional.layer_norm(hidden, (OUTPUT[-1],))


def export_graph(torch, model, sample, expected, path):
    import onnx

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model
            # At fixed resolution the rotary grid depends on shape alone.
            grid = model.rope_embeddings(sample.to(model.embeddings.patch_embeddings.weight.dtype))
            if len(grid) != 2:
                raise ValueError("unexpected rotary embedding")
            self.register_buffer("cosines", grid[0].detach())
            self.register_buffer("sines", grid[1].detach())

        def forward(self, pixels):
            return fixed_features(torch, self.model, pixels, (self.cosines, self.sines))

    module = Encoder().eval()
    torch.testing.assert_close(module(sample), expected, rtol=1e-5, atol=1e-5)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        torch.onnx.export(module, (sample,), str(path), input_names=["pixels"],
                          output_names=["features"], opset_version=17, dynamo=False,
                          do_constant_folding=True, dynamic_axes=None)
    onnx.checker.check_model(str(path))
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return {"onnx": onnx.__version__, "graph_bytes": path.stat().st_size,
            "graph_sha256": digest.hexdigest()}


def onnx_runner(torch, path, facts):
    import numpy
    import onnxruntime as ort

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("missing CUDA execution provider")
    stream = torch.cuda.current_stream()
    options = ort.SessionOptions()
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    options.log_severity_level = 3
    settings = {"device_id": torch.cuda.current_device(), "user_compute_stream": str(stream.cuda_stream)}
    session = ort.InferenceSession(str(path), options, providers=[("CUDAExecutionProvider", settings)])
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("wrong execution provider")
    for ports, name, shape in [(session.get_inputs(), "pixels", INPUT),
                               (session.get_outputs(), "features", OUTPUT)]:
        if len(ports) != 1 or ports[0].name != name or tuple(ports[0].shape) != shape or ports[0].type != "tensor(float)":
            raise ValueError("ORT binding")
    session.disable_fallback()
    facts["version"] = ort.__version__
    facts["precision"] = "fp32"

    def run(x):
        if torch.cuda.current_stream() != stream:
            raise RuntimeError("stream changed")
        out = torch.empty(OUTPUT, device=x.device, dtype=torch.float32)
        binding = session.io_binding()
        binding.bind_input("pixels", "cuda", x.device.index, numpy.float32, INPUT, x.data_ptr())
        binding.bind_output("features", "cuda", x.device.index, numpy.float32, OUTPUT, out.data_ptr())
        session.run_with_iobinding(binding)
        return out
    return run


def configure_precision(config, trt, fp32):
    if fp32:
        config.clear_flag(trt.BuilderFlag.TF32)
        config.clear_flag(trt.BuilderFlag.FP16)
        return "fp32"
    config.set_flag(trt.BuilderFlag.FP16)
    return "mixed-fp16"


def trt_runner(torch, path, facts, fp32=False):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        raise ValueError("ONNX parse")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    config.builder_optimization_level = 2
    facts["precision"] = configure_precision(config, trt, fp32)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("engine build")
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    if engine is None or engine.num_io_tensors != 2:
        raise RuntimeError("engine I/O")
    for name, shape, mode in (("pixels", INPUT, trt.TensorIOMode.INPUT),
                              ("features", OUTPUT, trt.TensorIOMode.OUTPUT)):
        if (tuple(engine.get_tensor_shape(name)) != shape or engine.get_tensor_dtype(name) != trt.float32
                or engine.get_tensor_mode(name) != mode or engine.get_tensor_format(name) != trt.TensorFormat.LINEAR):
            raise ValueError("engine binding")
    context = engine.create_execution_context()
    facts["version"] = trt.__version__
    facts["engine_bytes"] = memoryview(plan).nbytes

    def run(x):
        if context is None or any(obj is None for obj in (runtime, logger, engine)):
            raise RuntimeError("context")
        out = torch.empty(OUTPUT, device=x.device, dtype=torch.float32)
        if (not context.set_tensor_address("pixels", x.data_ptr()) or
                not context.set_tensor_address("features", out.data_ptr()) or
                not context.execute_async_v3(torch.cuda.current_stream().cuda_stream)):
            raise RuntimeError("engine execution")
        return out
    return run


class Probe:
    """A scoped replacement for the fixed-shape tensor method, never image processing."""

    def __init__(self, encoder, backend, enable):
        self.encoder = encoder
        self.original = encoder.extract_features
        self.enable = enable
        self.backend = backend
        self.cached = None
        self.device = None
        self.count = 0
        self.data = {"requested": backend, "enabled": enable, "selected": "torch",
                     "status": "not_called", "repeats": REPEATS, "candidates": {}}
        encoder.extract_features = self

    def report(self):
        return {**self.data, "calls": self.count}

    def __call__(self, pixels):
        import torch
        self.count += 1
        source = pixels.contiguous()
        if (tuple(source.shape) != INPUT or not source.is_cuda or source.dtype != torch.float32
                or source.device.index != torch.cuda.current_device()):
            self.data.update(status="unsupported_input", selected="torch")
            self.cached = None
            return self.original(pixels)
        if self.count > 1:
            if self.cached is not None and source.device == self.device:
                try:
                    output = self.cached(source)
                    if torch.isfinite(output).all().item():
                        return output
                except Exception as exc:
                    self.data["error"] = type(exc).__name__
                self.cached = None
                self.data.update(status="runtime_fallback", selected="torch")
            return self.original(pixels)

        expected = self.original(pixels)
        start = time.perf_counter()
        self.device = source.device
        self.data.update(device=torch.cuda.get_device_name(), torch=torch.__version__,
                         cuda=torch.version.cuda, input_shape=list(source.shape),
                         output_shape=list(expected.shape))
        try:
            if tuple(expected.shape) != OUTPUT or expected.dtype != torch.float32:
                raise ValueError("unexpected source tensor")
            # Sampling draw order must be independent of benchmark repetitions.
            with torch.random.fork_rng(devices=[self.device.index]), torch.no_grad():
                self.compare(torch, source, expected)
        except Exception as exc:
            self.cached = None
            self.data.update(status="fallback", selected="torch", error=type(exc).__name__)
        finally:
            gc.collect()
            torch.cuda.empty_cache()
            self.data["first_probe_s"] = elapsed(start)
        if self.cached is not None:
            return self.first_output
        return expected

    def compare(self, torch, sample, expected):
        self.data["phase"] = "packages"
        setup = json.loads(Path(".pilot-addons.json").read_text("utf-8"))
        folder = Path(setup["dir"])
        if not folder.name.startswith("encoder-") or folder.name != str(folder) or folder.is_symlink():
            raise ValueError("bad folder")
        self.data["install"] = setup["status"]
        for name, item in setup["status"].items():
            if name in ADDONS and item["state"] == "installed":
                sys.path.insert(0, str((folder / name).resolve()))
        self.data["phase"] = "torch"
        self.data["baseline"] = timing(torch, self.original, sample)
        best = source_ms = self.data["baseline"]["median_ms"]
        # Deliberately vary the tensor to catch a frozen/traced sample.
        second = sample.flip(-1).contiguous()
        second_expected = self.original(second)
        with tempfile.TemporaryDirectory(prefix="graph-", dir=folder) as work:
            path = Path(work) / "encoder.onnx"
            self.data["phase"] = "export"
            start = time.perf_counter()
            self.data.update(export_graph(torch, self.encoder.model, sample, expected, path))
            self.data["export_s"] = elapsed(start)
            for name, factory in (("onnx", onnx_runner), ("trt", trt_runner)):
                if name == "trt" and self.backend not in ("trt", "trt-fp32"):
                    continue
                facts = self.data["candidates"][name] = {"phase": "build", "available": False}
                start = time.perf_counter()
                try:
                    if setup["status"][name]["state"] != "installed":
                        facts["gate"] = "install_failed"
                        continue
                    if name == "trt":
                        runner = factory(torch, path, facts, fp32=self.backend == "trt-fp32")
                    else:
                        runner = factory(torch, path, facts)
                    facts.update(build_s=elapsed(start), available=True, phase="parity")
                    output = runner(sample)
                    facts["sample"] = quality(torch, output, expected)
                    facts["flipped"] = quality(torch, runner(second), second_expected)
                    facts["phase"] = "benchmark"
                    facts.update(timing(torch, runner, sample))
                    scores = [gate(facts[k], source_ms, facts["median_ms"]) for k in ("sample", "flipped")]
                    facts["gate"] = next((s for s in scores if s != "pass"), "pass")
                    facts["phase"] = "done"
                    if getattr(self, "matrix", False) and facts["gate"] in ("latency", "pass"):
                        self.runners[name] = runner
                    if self.enable and facts["gate"] == "pass" and facts["median_ms"] < best:
                        best = facts["median_ms"]
                        self.data["selected"] = name
                        self.cached, self.first_output = runner, output
                except Exception as exc:
                    facts.update(gate="unavailable", error=type(exc).__name__)
                    if facts["phase"] == "parity" and type(exc) is ValueError:
                        if str(exc) in ("nonfinite tensor", "output contract"):
                            facts["reason"] = str(exc)
                finally:
                    runner = None
                    gc.collect()
                    torch.cuda.empty_cache()
        self.data.update(status="compare_only" if not self.enable else
                         ("enabled" if self.cached else "no_candidate_passed"), phase="done")


class Matrix(Probe):
    """One warm-up, then fixed, counterbalanced blocks. Isolated research only."""
    order = ("torch", "onnx", "trt", "torch")

    def __init__(self, encoder):
        super().__init__(encoder, "trt-fp32", False)
        self.matrix = True
        self.runners = {}

    def __call__(self, pixels):
        import torch
        if not self.count:
            value = super().__call__(pixels)
            self.data.update(matrix_index=0, selected="torch", status="warmup")
            return value
        if tuple(pixels.shape) != INPUT or pixels.device != self.device or pixels.dtype != torch.float32:
            raise ValueError("matrix input mismatch")
        block, offset = divmod(self.count - 1, 4)
        name = self.order[(block + offset) % 4]
        runner = self.original if name == "torch" else self.runners.get(name)
        if runner is None:
            raise RuntimeError("matrix candidate failed numerical qualification")
        self.data.update(matrix_index=self.count, selected=name, status="research_matrix")
        self.count += 1
        result = runner(pixels.contiguous())
        if (tuple(result.shape) != OUTPUT or result.dtype != torch.float32 or result.device != self.device
                or not torch.isfinite(result).all().item()):
            raise ValueError("invalid matrix output")
        return result

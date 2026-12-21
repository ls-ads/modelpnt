"""Fail-closed throughput adapter for qualified fixed-width FP32 DINOv3 encoders.

Each image uses the same compiled encoder as the runtime comparison. The
samplers and decoder receive the full concatenated conditioning tensor.
"""


def backend(runtime):
    return {"onnx": "onnx", "trt": "trt-fp32"}[runtime]


def install(interpreter, runtime="onnx"):
    import encoder_pilot

    encoder_pilot.install(interpreter, backend(runtime))


def attach(pipeline, runtime="onnx"):
    encoder = pipeline.image_cond_model
    adapter = Encoder(encoder, runtime)
    encoder.extract_features = adapter
    encoder.report = adapter.report


class Encoder:
    def __init__(self, encoder, runtime):
        import encoder_pilot

        self.runtime = runtime
        self.probe = encoder_pilot.Probe(encoder, backend(runtime), False)
        self.probe.matrix = True
        self.probe.runners = {}
        self.calls = 0
        self.width = None

    def __call__(self, pixels):
        import torch

        self.width = None
        if (pixels.ndim != 4 or tuple(pixels.shape[1:]) != (3, 512, 512)
                or not 1 <= pixels.shape[0] <= 64 or not pixels.is_cuda
                or pixels.dtype != torch.float32 or pixels.device.index != torch.cuda.current_device()):
            raise ValueError("encoder input contract")
        source = pixels.contiguous()
        if not self.calls:
            # The comparison path returns PyTorch features. Discard these,
            # including on warm-up, and require the actual qualified runner.
            self.probe(source[:1])
        facts = self.probe.data["candidates"].get(self.runtime, {})
        runner = self.probe.runners.get(self.runtime)
        if (runner is None or facts.get("gate") not in ("pass", "latency")
                or facts.get("precision") != "fp32" or source.device != self.probe.device):
            raise RuntimeError("compiled encoder unavailable or failed parity")
        width = int(source.shape[0])
        features = [runner(source[i:i+1]) for i in range(width)]
        if any(tuple(x.shape) != (1, 1029, 1024) or x.device != source.device
               or x.dtype != torch.float32 for x in features):
            raise ValueError("encoder output contract")
        result = features[0] if width == 1 else torch.cat(features, dim=0)
        if not torch.isfinite(result).all().item():
            raise ValueError("nonfinite encoder features")
        self.calls += 1
        self.width = width
        return result

    def report(self):
        facts = self.probe.data["candidates"].get(self.runtime, {})
        return dict(runtime=self.runtime if self.width else None, width=self.width,
                    encoder_width=1, calls=self.calls, version=facts.get("version"),
                    precision=facts.get("precision"), gate=facts.get("gate"),
                    graph_sha256=self.probe.data.get("graph_sha256"),
                    phase=facts.get("phase", self.probe.data.get("phase")))

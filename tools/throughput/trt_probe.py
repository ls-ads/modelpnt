"""TensorRT FP32 selector for the shared static-graph throughput adapter."""


def install(interpreter):
    import onnx_probe

    onnx_probe.install(interpreter, runtime="trt")


def attach(pipeline):
    import onnx_probe

    onnx_probe.attach(pipeline, runtime="trt")

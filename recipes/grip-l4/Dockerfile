# pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime, linux/amd64.
# Grip search uses prebuilt PyTorch operations and needs no C++ compiler.
FROM docker.io/pytorch/pytorch@sha256:77f17f843507062875ce8be2a6f76aa6aa3df7f9ef1e31d9d7432f4b0f563dee
WORKDIR /opt/grip
COPY run_job.py /opt/grip/run_job.py
ENV HOME=/tmp XDG_CACHE_HOME=/tmp/.cache
USER 10001:10001
ENTRYPOINT ["/opt/conda/bin/python", "-I", "-B", "/opt/grip/run_job.py"]
CMD []

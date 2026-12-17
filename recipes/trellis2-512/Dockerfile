# pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel, linux/amd64
FROM pytorch/pytorch@sha256:0cf3402e946b7c384ba943ee05c90b4c5a4a05227923921f2b0918c011cfaf56
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    git build-essential libgl1 libglib2.0-0 ca-certificates && rm -rf /var/lib/apt/lists/*
# Google restarts this container. Only explicit, separate jobs run inference.
ENTRYPOINT ["/usr/bin/sleep"]
CMD ["infinity"]

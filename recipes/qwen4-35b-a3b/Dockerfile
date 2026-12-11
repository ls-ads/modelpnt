FROM ubuntu:24.04 AS build
ARG ENGINE_REF=c1a62a3a3608133bd67b91aabde4379273b08288
ARG BUILD_JOBS=2
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates git g++ python3 python3-venv && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/qwengine
RUN git init && git fetch --depth=1 https://github.com/satellitedown/qwengine.git "${ENGINE_REF}" \
    && git checkout --detach FETCH_HEAD
COPY deploy/bootstrap-toolkit.py /tmp/bootstrap-toolkit.py
RUN python3 -m venv /opt/tools && /opt/tools/bin/python /tmp/bootstrap-toolkit.py
ENV PATH="/opt/tools/bin:${PATH}"
RUN cmake --preset install -DCMAKE_CUDA_ARCHITECTURES=120a \
    && cmake --build --preset install --target qwengine-serve --parallel "${BUILD_JOBS}" \
    && mkdir -p /runtime/lib && cp -L .cuda-toolkit/nvidia/cu13/lib/libcudart.so.13 \
       .cuda-toolkit/nvidia/cu13/lib/libcublas*.so.13 /runtime/lib/

FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates openssh-server python3 python3-venv tini util-linux libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/hf && /opt/hf/bin/pip install --no-cache-dir 'huggingface_hub[hf_xet]==1.33.0'
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    LD_LIBRARY_PATH=/opt/qwengine/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64 \
    HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1
COPY --from=build /runtime/lib /opt/qwengine/lib
COPY --from=build /opt/qwengine/build-install/apps/qwengine-serve /usr/local/bin/
COPY --from=build /opt/qwengine/runtime-manifest.json /opt/qwengine/runtime-manifest.json
COPY --from=build /opt/qwengine/scripts/download_model.py /opt/qwengine/scripts/download_model.py
COPY --from=build /opt/qwengine/LICENSE /opt/qwengine/NOTICE /opt/qwengine/
COPY deploy/model-cache.py /opt/qwengine/
COPY --chmod=755 deploy/start.sh /usr/local/bin/start-qwen
RUN qwengine-serve --help >/dev/null
EXPOSE 22
ENTRYPOINT ["/usr/bin/tini", "-g", "--", "/usr/local/bin/start-qwen"]

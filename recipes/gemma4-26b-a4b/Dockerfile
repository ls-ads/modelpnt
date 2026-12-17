# vLLM v0.25.0 with per-expert 2D Gemma 4 weight mapping for linux/amd64. The checkpoint stays on the user's volume.
FROM vllm/vllm-openai@sha256:e1c1ff1af9a15921bfa11d1d95047258c1797392cdbfa296e7639da446b23f97
USER root
RUN apt-get update && apt-get install -y --no-install-recommends openssh-server tini util-linux \
    && rm -rf /var/lib/apt/lists/* && rm -f /etc/ssh/ssh_host_*key*
COPY --chmod=755 start.sh /usr/local/bin/start-gemma
RUN bash -n /usr/local/bin/start-gemma && command -v vllm && python3 -c 'import huggingface_hub'
ENV HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 PYTHONUNBUFFERED=1
EXPOSE 22
ENTRYPOINT ["/usr/bin/tini", "-g", "--", "/usr/local/bin/start-gemma"]
CMD []

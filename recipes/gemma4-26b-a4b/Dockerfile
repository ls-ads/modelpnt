# Upstream gemma4 image for linux/amd64. The checkpoint stays on the user's volume.
FROM vllm/vllm-openai@sha256:8e86cb93b724092cd4dc892fb129a6c5538613b38a5cd34e40aab9e6aea72b03
RUN apt-get update && apt-get install -y --no-install-recommends openssh-server tini util-linux \
    && rm -rf /var/lib/apt/lists/* && rm -f /etc/ssh/ssh_host_*key*
COPY --chmod=755 start.sh /usr/local/bin/start-gemma
RUN bash -n /usr/local/bin/start-gemma && command -v vllm && python3 -c 'import huggingface_hub'
ENV HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 PYTHONUNBUFFERED=1
EXPOSE 22
ENTRYPOINT ["/usr/bin/tini", "-g", "--", "/usr/local/bin/start-gemma"]
CMD []

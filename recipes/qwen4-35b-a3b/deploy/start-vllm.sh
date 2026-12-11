#!/usr/bin/env bash
set -euo pipefail
umask 077
# Keep engine output readable by `modelpnt logs` as well as the console.
mkdir -p /var/log/modelpnt
exec > >(tee -a /var/log/modelpnt/engine.log) 2>&1
: "${PUBLIC_KEY:?Register the SSH public key with Runpod}"
: "${QW_API_KEY:?Set the inference key}"
mountpoint -q /runpod-volume || { echo 'Persistent volume missing at /runpod-volume' >&2; exit 1; }

mkdir -p /root/.ssh /run/sshd
printf '%s\n' "$PUBLIC_KEY" > /root/.ssh/authorized_keys
rm -f -- /etc/ssh/ssh_host_ed25519_key /etc/ssh/ssh_host_ed25519_key.pub
ssh-keygen -q -t ed25519 -N '' -f /etc/ssh/ssh_host_ed25519_key
/usr/sbin/sshd -h /etc/ssh/ssh_host_ed25519_key \
    -o PasswordAuthentication=no -o KbdInteractiveAuthentication=no \
    -o PermitRootLogin=prohibit-password -o AllowTcpForwarding=local \
    -o PermitOpen=127.0.0.1:8004 -o AllowAgentForwarding=no -o X11Forwarding=no -o PermitTunnel=no

export HF_HOME=/tmp/huggingface HF_XET_CHUNK_CACHE_SIZE_BYTES=0
model_dir="$(python3 /opt/qwengine/vllm-model.py)"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset HF_TOKEN
export VLLM_API_KEY="$QW_API_KEY"
unset QW_API_KEY
export VLLM_MEDIA_URL_ALLOW_REDIRECTS=0
printf 'vllm_engine_start_unix=%s\n' "$(date +%s)"
exec vllm serve "$model_dir" --served-model-name qwen4-35b-a3b \
    --host 127.0.0.1 --port 8004 --trust-remote-code \
    --quantization modelopt_mixed --kv-cache-dtype fp8 \
    --attention-config.indexer_kv_dtype fp8 \
    --max-model-len "${VLLM_CONTEXT:-8192}" --gpu-memory-utilization "${VLLM_GPU_MEMORY:-0.94}" \
    --max-num-seqs 1 --max-num-batched-tokens 2048 --enforce-eager \
    --disable-flashinfer-autotune --mm-processor-cache-gb 0 \
    --limit-mm-per-prompt '{"image":2,"video":0}' \
    --allowed-media-domains localhost \
    --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4

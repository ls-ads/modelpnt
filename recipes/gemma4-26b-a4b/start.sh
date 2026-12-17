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

export HF_HOME=/runpod-volume/hf HF_XET_CHUNK_CACHE_SIZE_BYTES=0
model_dir="$(python3 - <<'PY'
from huggingface_hub import snapshot_download
print(snapshot_download('cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit',
    revision='5c5db8a7aeabb70b27923ef56536aa5343ecbb5b',
    allow_patterns=['*.json', '*.jinja', '*.safetensors']))
PY
)"
unset HF_TOKEN
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_API_KEY="$QW_API_KEY"
unset QW_API_KEY
export VLLM_MEDIA_URL_ALLOW_REDIRECTS=0
exec vllm serve "$model_dir" --served-model-name gemma4-26b-a4b \
    --host 127.0.0.1 --port 8004 --max-model-len "${VLLM_CONTEXT:-96000}" \
    --kv-cache-dtype fp8 --gpu-memory-utilization 0.95 --async-scheduling \
    --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 \
    --chat-template "$model_dir/chat_template.jinja" --allowed-media-domains localhost

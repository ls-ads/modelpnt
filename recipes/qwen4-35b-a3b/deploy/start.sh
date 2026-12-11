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
# Use per-container host keys. Verify the fingerprint through the Runpod console.
for key in /etc/ssh/ssh_host_*_key /etc/ssh/ssh_host_*_key.pub; do
    if [[ -e "$key" ]]; then rm -- "$key"; fi
done
ssh-keygen -q -t ed25519 -N '' -f /etc/ssh/ssh_host_ed25519_key
ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub
/usr/sbin/sshd -o PasswordAuthentication=no -o KbdInteractiveAuthentication=no \
    -o PermitRootLogin=prohibit-password -o AllowTcpForwarding=local \
    -o PermitOpen=127.0.0.1:8004 -o AllowAgentForwarding=no -o X11Forwarding=no -o PermitTunnel=no

export HF_HOME=/tmp/huggingface HF_HUB_DISABLE_IMPLICIT_TOKEN=0 HF_XET_CHUNK_CACHE_SIZE_BYTES=0
spec="${QW_SPEC:-auto}"
model_dir="$(/opt/hf/bin/python /opt/qwengine/model-cache.py "$spec")"
unset HF_TOKEN
args=(
    --model-dir "$model_dir" --model-id qwen4-35b-a3b
    --host 127.0.0.1 --port 8004 --api-key "$QW_API_KEY"
    --ctx "${QW_CONTEXT:-32768}" --kv "${QW_KV:-k8v8}" --dense fp8
    --prefill-chunk "${QW_PREFILL_CHUNK:-4096}" --spec "$spec"
    --max-request-mib 8 --default-max-tokens 4096 --log-stats-interval-ms 0
    --log-level warning
)
if [[ "$spec" == auto || "$spec" == dflash ]]; then
    args+=(--dflash-dir "$model_dir/dflash2")
fi
if [[ "${QW_THINKING:-on}" == off ]]; then args+=(--no-thinking); fi
printf 'engine_start_unix=%s\n' "$(date +%s)"
python3 - <<'PY' &
import os
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

parent = os.getppid()
started = time.monotonic()
http = build_opener(ProxyHandler({}))
while os.getppid() == parent and time.monotonic() - started < 900:
    try:
        with http.open("http://127.0.0.1:8004/health", timeout=2):
            print(f"engine_ready_unix={time.time():.3f} seconds={time.monotonic() - started:.2f}",
                  flush=True)
            break
    except (URLError, TimeoutError):
        time.sleep(0.5)
PY
exec env -u QW_API_KEY qwengine-serve "${args[@]}"

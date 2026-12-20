#!/bin/bash
# Startup script of a modelpnt Rust worker VM (Debian 12). Runs as root at every boot.
# Safe to run again: the slow installs are guarded by marker files, the rest converge.
# Tracing (set -x) must stay off: this script handles an access token.
set -euo pipefail

SCCACHE_VERSION="0.10.0"
# SHA-256 of sccache-v${SCCACHE_VERSION}-x86_64-unknown-linux-musl.tar.gz from the official
# GitHub release. Empty means "not pinned yet": sccache is then NOT installed, and the
# runner works without it. Fill this in from a checked download; never guess it.
SCCACHE_SHA256=""

# --- exec-host toolset ------------------------------------------------------------------
# Installed only on a VM provisioned with mp-profile=exec-host: a host for heavy commands
# (Rust builds, headless captures on software Vulkan, Blender on the CPU) sent by an agent
# that stays on the person's machine. No agent CLI and no credential is ever installed here.
# Everything is a Debian 12 package, pinned by the image's release; Rust comes from rustup
# below and Blender from the runner's own checksummed download. The build prerequisites
# and Blender's libraries are in the sections every worker gets. This is what a trial host
# needed on top of them to build a Bevy game and capture it headless on lavapipe (no X
# server was needed), plus nftables for the command user's firewall rule. Edit this list,
# and bump the marker's version, to change what a host gets.
EXEC_HOST_MARKER="apt-exec-host-v2"
EXEC_HOST_PACKAGES=(
  python3-venv rsync xz-utils
  libvulkan1 mesa-vulkan-drivers vulkan-tools
  nftables
)

# The firewall rule that keeps the command user (uid $1) off the metadata server, so a
# command cannot get the VM's service-account token. Every other user, the runner's
# included, is untouched. The address is the same for metadata.google.internal.
# The same address is also the VM's DNS resolver (Compute Engine's internal DNS page:
# 169.254.169.254, or fd20:ce::254 on an IPv6-only VM), so DNS to it, on port 53 over UDP
# and over TCP, is let through first; everything else to it is refused. The metadata
# itself is served over HTTP and, on Shielded VMs, HTTPS: neither is on port 53.
guard_rules() {
  cat <<EOF
table inet mp_guard {
  chain output {
    type filter hook output priority 0; policy accept;
    meta skuid $1 ip daddr 169.254.169.254 udp dport 53 accept
    meta skuid $1 ip daddr 169.254.169.254 tcp dport 53 accept
    meta skuid $1 ip daddr 169.254.169.254 reject
    meta skuid $1 ip6 daddr fd20:ce::254 udp dport 53 accept
    meta skuid $1 ip6 daddr fd20:ce::254 tcp dport 53 accept
    meta skuid $1 ip6 daddr fd20:ce::254 reject
  }
 }
EOF
}

WORK=/work
DATA_DISK=/dev/disk/by-id/google-mp-work
STATE=/var/lib/mp-worker
RUNNER_DIR=/opt/mp-runner
METADATA=http://metadata.google.internal/computeMetadata/v1

say() { echo "mp-startup: $*"; }

# attribute NAME DEFAULT: an instance metadata attribute, or the default when it is unset.
attribute() {
  curl -sf --max-time 5 -H 'Metadata-Flavor: Google' "$METADATA/instance/attributes/$1" || echo "$2"
}

mkdir -p "$STATE" "$RUNNER_DIR"

BUCKET=$(attribute mp-bucket "")
PREFIX=$(attribute mp-prefix mp)
PREFIX=${PREFIX#/}
PREFIX=${PREFIX%/}
TOOLCHAIN=$(attribute mp-rust-toolchain 1.100.1)
PROFILE=$(attribute mp-profile "")
RUNNER_SHA256=$(attribute mp-runner-sha256 "")

[[ $BUCKET =~ ^[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]$ ]] || { say "mp-bucket is missing or invalid"; exit 1; }
[[ $PREFIX =~ ^[A-Za-z0-9_-][A-Za-z0-9_./-]*$ && $PREFIX != *..* ]] || { say "mp-prefix is invalid"; exit 1; }
[[ $TOOLCHAIN =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$ ]] || { say "mp-rust-toolchain is invalid"; exit 1; }

# --- packages (once) ---------------------------------------------------------------
if [[ ! -e $STATE/apt-v1 ]]; then
  say "installing packages"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -q
  apt-get install -y -q --no-install-recommends \
    build-essential pkg-config clang lld mold git curl ca-certificates python3 sudo \
    mingw-w64 libasound2-dev libudev-dev libwayland-dev libxkbcommon-dev libx11-dev
  touch "$STATE/apt-v1"
fi
# The system libraries Blender's Linux build links against, for render-glb. The runner
# fetches Blender itself; it runs headless, but still loads these at start.
if [[ ! -e $STATE/apt-render-v1 ]]; then
  say "installing libraries for headless Blender"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -q
  apt-get install -y -q --no-install-recommends \
    xz-utils libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libxkbcommon0 libsm6 libice6 \
    libxext6 libgl1 libegl1 libglib2.0-0 libgomp1
  touch "$STATE/apt-render-v1"
fi

if [[ $PROFILE == exec-host && ! -e $STATE/$EXEC_HOST_MARKER ]]; then
  say "installing the exec-host toolset"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -q
  apt-get install -y -q --no-install-recommends "${EXEC_HOST_PACKAGES[@]}"
  # lavapipe must be the Vulkan driver a headless program finds.
  [[ -e /usr/share/vulkan/icd.d/lvp_icd.x86_64.json ]] || { say "lavapipe's driver file is missing"; exit 1; }
  touch "$STATE/$EXEC_HOST_MARKER"
fi

# --- data disk -----------------------------------------------------------------------
if ! mountpoint -q "$WORK"; then
  [[ -b $DATA_DISK ]] || { say "data disk $DATA_DISK is not attached"; exit 1; }
  # Format only a disk with no filesystem at all. An existing one holds the warm caches.
  if [[ -z $(blkid -o value -s TYPE "$DATA_DISK" || true) ]]; then
    say "formatting the data disk"
    mkfs.ext4 -q -m 0 -E lazy_itable_init=0,lazy_journal_init=0,discard "$DATA_DISK"
  fi
  mkdir -p "$WORK"
  if ! grep -q "^$DATA_DISK " /etc/fstab; then
    echo "$DATA_DISK $WORK ext4 discard,defaults,nofail 0 2" >> /etc/fstab
  fi
  mount "$WORK"
fi

# --- user and folders -----------------------------------------------------------------
if ! id mp >/dev/null 2>&1; then
  useradd --create-home --shell /bin/bash mp
fi
# The runner and its scripts are readable by the runner's user only: not by a command.
install -d -o root -g mp -m 0750 "$RUNNER_DIR"
# Only the top folders: a recursive chown over warm caches would take minutes at every boot.
install -d -o mp -g mp "$WORK" "$WORK/_cargo" "$WORK/_rustup" "$WORK/_sccache" "$WORK/_tmp"

cat > /etc/sudoers.d/mp-runner <<'EOF'
mp ALL=(root) NOPASSWD: /sbin/shutdown -h now
EOF
chmod 0440 /etc/sudoers.d/mp-runner
visudo -cf /etc/sudoers.d/mp-runner >/dev/null

# --- Rust toolchain (once per toolchain version) -----------------------------------------
as_mp() {
  sudo -u mp -H env CARGO_HOME="$WORK/_cargo" RUSTUP_HOME="$WORK/_rustup" \
    PATH="$WORK/_cargo/bin:/usr/local/bin:/usr/bin:/bin" "$@"
}
if [[ ! -x $WORK/_cargo/bin/rustup ]]; then
  say "installing rustup"
  curl --proto '=https' --tlsv1.2 -sSf -o "$STATE/rustup-init.sh" https://sh.rustup.rs
  chmod 0644 "$STATE/rustup-init.sh"
  as_mp sh "$STATE/rustup-init.sh" -y --no-modify-path --profile minimal --default-toolchain none
fi
if [[ ! -e $WORK/_rustup/.mp-toolchain-$TOOLCHAIN ]]; then
  say "installing Rust $TOOLCHAIN"
  as_mp rustup toolchain install "$TOOLCHAIN" --profile minimal \
    --component clippy --component rustfmt --target x86_64-pc-windows-gnu
  as_mp rustup default "$TOOLCHAIN"
  as_mp touch "$WORK/_rustup/.mp-toolchain-$TOOLCHAIN"
fi

# --- sccache (once per version, only with a pinned checksum) --------------------------------
if [[ -z $SCCACHE_SHA256 ]]; then
  say "SCCACHE_SHA256 is not pinned: skipping sccache"
elif [[ ! -e $STATE/sccache-$SCCACHE_VERSION ]]; then
  say "installing sccache $SCCACHE_VERSION"
  name="sccache-v$SCCACHE_VERSION-x86_64-unknown-linux-musl"
  tmp=$(mktemp -d)
  curl --proto '=https' --tlsv1.2 -sSfL -o "$tmp/sccache.tar.gz" \
    "https://github.com/mozilla/sccache/releases/download/v$SCCACHE_VERSION/$name.tar.gz"
  echo "$SCCACHE_SHA256  $tmp/sccache.tar.gz" | sha256sum -c --quiet -
  tar -xzf "$tmp/sccache.tar.gz" -C "$tmp" "$name/sccache"
  install -o root -g root -m 0755 "$tmp/$name/sccache" /usr/local/bin/sccache
  rm -rf "$tmp"
  touch "$STATE/sccache-$SCCACHE_VERSION"
fi

# --- runner (fetched at every boot, so a restart picks up a new one) ---------------------------
fetch_runner() {
  local token encoded
  token=$(curl -sf --max-time 10 -H 'Metadata-Flavor: Google' \
    "$METADATA/instance/service-accounts/default/token" |
    python3 -c 'import json, sys; print(json.load(sys.stdin)["access_token"])') || return 1
  encoded=$(python3 -c 'import sys, urllib.parse; print(urllib.parse.quote(sys.argv[1], safe=""))' \
    "$PREFIX/runner/runner.py")
  # The header goes through stdin so the token never shows in the process list.
  printf 'Authorization: Bearer %s\n' "$token" |
    curl -sSf --max-time 60 -H @- -o "$RUNNER_DIR/runner.py.new" \
      "https://storage.googleapis.com/storage/v1/b/$BUCKET/o/$encoded?alt=media" || return 1
  if [[ -n $RUNNER_SHA256 ]]; then
    echo "$RUNNER_SHA256  $RUNNER_DIR/runner.py.new" | sha256sum -c --quiet - || return 1
  fi
  # A file that does not even compile must not replace a working runner.
  python3 -B -c 'import ast, sys; ast.parse(open(sys.argv[1], encoding="utf-8").read())' \
    "$RUNNER_DIR/runner.py.new" || return 1
  install -o root -g mp -m 0640 "$RUNNER_DIR/runner.py.new" "$RUNNER_DIR/runner.py"
}
if fetch_runner; then
  say "runner installed from gs://$BUCKET/$PREFIX/runner/runner.py"
elif [[ -f $RUNNER_DIR/runner.py ]]; then
  say "could not fetch the runner: keeping the installed copy"
else
  say "could not fetch the runner and none is installed"
  rm -f "$RUNNER_DIR/runner.py.new"
  exit 1
fi
rm -f "$RUNNER_DIR/runner.py.new"

# --- command user (exec hosts) ----------------------------------------------------------------
# A command an agent sends runs as mpcmd, never as mp: mpcmd cannot reach the metadata server
# but for DNS (so it has no token: the bucket stays the runner's), cannot read the runner or its folders,
# and nothing it starts outlives the command. The runner reaches it only through the three
# helpers below, the only commands its sudoers rule names.
if [[ $PROFILE == exec-host ]]; then
  getent group mpwork >/dev/null || groupadd --system mpwork
  if ! id mpcmd >/dev/null 2>&1; then
    useradd --system --gid mpwork --no-create-home --home-dir "$WORK/_cmd/home" \
      --shell /usr/sbin/nologin mpcmd
  fi
  usermod -a -G mpwork mp
  install -d -o mpcmd -g mpwork -m 2770 "$WORK/_cmd" "$WORK/_cmd/home" "$WORK/_cmd/tmp" "$WORK/_cmd/cargo"
  chmod 0750 "$WORK/_tmp" /home/mp

  # Every boot: rules do not survive a restart, and the runner starts only after they load.
  if nft list table inet mp_guard >/dev/null 2>&1; then nft delete table inet mp_guard; fi
  guard_rules "$(id -u mpcmd)" | nft -f -
  nft list table inet mp_guard | grep -q 169.254.169.254 || { say "the metadata guard did not load"; exit 1; }

  cat > /usr/local/sbin/mp-run-command <<'EOF'
#!/bin/sh
# Runs NAME=VALUE... PROGRAM ARGS... as mpcmd with exactly that environment, no
# capabilities and no way to gain privileges. Only the runner calls it, through sudo.
set -eu
umask 0002
exec /usr/bin/setpriv --reuid=mpcmd --regid=mpwork --clear-groups --no-new-privs \
  --inh-caps=-all --bounding-set=-all -- /usr/bin/env -i "$@"
EOF
  cat > /usr/local/sbin/mp-command-stop <<'EOF'
#!/bin/sh
# Kills every process of mpcmd: commands run one at a time, so all are the last one's.
pkill -KILL -u mpcmd || true
for _ in $(seq 50); do pgrep -u mpcmd >/dev/null || exit 0; sleep 0.2; done
exit 1
EOF
  cat > /usr/local/sbin/mp-work-reclaim <<'EOF'
#!/bin/sh
# Gives the runner back a folder under /work that a command may have changed: owner mp,
# group mpwork, writable by both. Links are changed themselves, never what they name.
set -eu
dir=$(realpath -e -- "$1")
case $dir in /work/?*) ;; *) echo "only a folder under /work" >&2; exit 2 ;; esac
chown -R -h -P mp:mpwork -- "$dir"
chmod -R u+rwX,g+rwX -- "$dir"
find "$dir" -xdev -type d -exec chmod g+s {} +
EOF
  chmod 0755 /usr/local/sbin/mp-run-command /usr/local/sbin/mp-command-stop /usr/local/sbin/mp-work-reclaim
  cat > /etc/sudoers.d/mp-command <<'EOF'
Defaults!/usr/local/sbin/mp-run-command !use_pty
mp ALL=(root) NOPASSWD: /usr/local/sbin/mp-run-command, /usr/local/sbin/mp-command-stop, /usr/local/sbin/mp-work-reclaim
EOF
  chmod 0440 /etc/sudoers.d/mp-command
  visudo -cf /etc/sudoers.d/mp-command >/dev/null
fi

# --- service -------------------------------------------------------------------------------
# The runner is root-owned and read-only to mp. Exit code 0 means it asked for a power-off.
cat > /etc/systemd/system/mp-runner.service <<'EOF'
[Unit]
Description=modelpnt worker runner
After=network-online.target
Wants=network-online.target
RequiresMountsFor=/work

[Service]
User=mp
Group=mp
WorkingDirectory=/work
Environment=HOME=/home/mp
ExecStart=/usr/bin/python3 -B /opt/mp-runner/runner.py
Restart=on-failure
RestartSec=10
KillMode=control-group
TimeoutStopSec=30

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
# Not enabled: only this script starts the runner, after it has fetched the current one.
# An enabled unit would start the old runner at boot, let it claim a task, and this
# script would then kill it mid-task (seen on build-1: tasks marked interrupted).
systemctl disable mp-runner.service >/dev/null 2>&1 || true
systemctl restart mp-runner.service
say "done"

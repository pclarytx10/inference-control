#!/bin/bash
# Install on an inference box. Run from the repo root as root: sudo scripts/install.sh [--user NAME] [--gpu-pci 0000:03:00.0] [--enable]
#      scripts/install.sh --detect [--write] [--consolidate]     only run `launcher.py detect` for this box; installs nothing, needs no root
# Installs for NAME (default: the user who ran sudo): the status page, the inference launcher, the GPU power helper,
# the narrow sudoers rules and the systemd units. No profiles are installed, and existing ones are left alone. Nothing is started or enabled unless --enable.
set -euo pipefail
if [ "${1:-}" = --detect ]; then
  shift
  L="$(cd "$(dirname "$0")/.." && pwd)/inference/launcher.py"
  if [ "$(id -u)" = 0 ]; then
    [ -n "${SUDO_USER:-}" ] || { echo "run --detect as the user who runs the engines, not root"; exit 2; }
    exec runuser -u "$SUDO_USER" -- env HOME="$(getent passwd "$SUDO_USER" | cut -d: -f6)" python3 -B "$L" detect "$@"
  fi
  exec python3 -B "$L" detect "$@"
fi
USER_NAME=${SUDO_USER:-}; GPU_PCI=; ENABLE=0
while [ $# -gt 0 ]; do case "$1" in --user) USER_NAME=$2; shift 2;; --gpu-pci) GPU_PCI=$2; shift 2;; --enable) ENABLE=1; shift;; *) echo "unknown option $1"; exit 2;; esac; done
[ "$(id -u)" = 0 ] && [ -n "$USER_NAME" ] || { echo "run with sudo (or pass --user NAME)"; exit 2; }
HOME_DIR=$(getent passwd "$USER_NAME" | cut -d: -f6); [ -d "$HOME_DIR" ] || { echo "no home for $USER_NAME"; exit 2; }
# Which GPUs: --gpu-pci, else the config file's gpus / gpu_pci, else every AMD card with a power cap and every NVIDIA card.
# (An invalid config file stops the install here, before anything changes.)
LIMITS=$(runuser -u "$USER_NAME" -- env HOME="$HOME_DIR" python3 -B "$(dirname "$0")/../inference/gpus.py" limits $GPU_PCI)
GPUS=$(echo "$LIMITS" | awk 'NF {print $1}' | tr '\n' ' '); GPUS=${GPUS% }
[ -n "$GPUS" ] || { echo "no AMD GPU with a power cap and no NVIDIA GPU found; pass --gpu-pci"; exit 2; }
for p in $GPUS; do [[ "$p" =~ ^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$ ]] || { echo "not a PCI address: $p"; exit 2; }; done
echo "user=$USER_NAME home=$HOME_DIR gpus=$GPUS"

fill() { sed -e "s|@USER@|$USER_NAME|g" -e "s|@HOME@|$HOME_DIR|g" -e "s|@GPU_PCI@|$GPU_PCI|g" -e "s|@GPUS@|$GPUS|g" "$1"; }
as_user() { runuser -u "$USER_NAME" -- "$@"; }

# Sudoers lines for the power helper, from "pci watts min max" lines on stdin. One rule per allowed value, because sudo-rs
# (the default sudo on newer Ubuntu) forbids wildcards in command arguments. The bare-watts form is for the first card.
power_rules() {
  local p w lo hi v first=1
  while read -r p w lo hi; do
    if [[ "$lo" =~ ^[0-9]{1,4}$ && "$hi" =~ ^[0-9]{1,4}$ ]]; then
      for ((v = (10#$lo < 10 ? 10 : 10#$lo); v <= 10#$hi; v++)); do      # the helper takes 2 to 4 digits
        echo "$1 ALL=(root) NOPASSWD: /usr/local/sbin/gpu-power-set ${p//:/\\:} $v"
        [ $first = 0 ] || echo "$1 ALL=(root) NOPASSWD: /usr/local/sbin/gpu-power-set $v"
      done
    fi
    first=0
  done
}

# files in the user's home
as_user mkdir -p "$HOME_DIR/status-page" "$HOME_DIR/inference" "$HOME_DIR/inference-profiles" "$HOME_DIR/.config/systemd/user"
install -o "$USER_NAME" -m 644 status-page/server.py "$HOME_DIR/status-page/server.py"
install -o "$USER_NAME" -m 644 inference/launcher.py inference/catalog.py inference/boxconfig.py inference/gpus.py inference/detect.py inference/consolidate.py inference/unitscan.py "$HOME_DIR/inference/"
fill status-page/engine-status.service > "$HOME_DIR/.config/systemd/user/engine-status.service"; chown "$USER_NAME": "$HOME_DIR/.config/systemd/user/engine-status.service"

# root parts
fill gpu-power/gpu-power-set > /usr/local/sbin/gpu-power-set; chmod 755 /usr/local/sbin/gpu-power-set
# saved limit per card: kept if present; the first card takes over the older single-card file; otherwise the card's current limit
mkdir -p /etc/gpu-power-limit.d
FIRST=${GPUS%% *}
[ -e "/etc/gpu-power-limit.d/$FIRST" ] || [ ! -e /etc/gpu-power-limit.conf ] || cp /etc/gpu-power-limit.conf "/etc/gpu-power-limit.d/$FIRST"
echo "$LIMITS" | while read -r p w _; do
  [ "$w" = - ] || [ -e "/etc/gpu-power-limit.d/$p" ] || echo "$w" > "/etc/gpu-power-limit.d/$p"
done
fill gpu-power/gpu-power-limit.service > /etc/systemd/system/gpu-power-limit.service
fill inference/inference.service > /etc/systemd/system/inference.service
T=$(mktemp)
echo "$LIMITS" | power_rules "$USER_NAME" > $T; visudo -cf $T >/dev/null; install -o root -g root -m 440 $T /etc/sudoers.d/gpu-power-set
echo "$USER_NAME ALL=(root) NOPASSWD: /usr/bin/systemctl start inference.service, /usr/bin/systemctl stop inference.service, /usr/bin/systemctl restart inference.service, /usr/bin/systemctl reset-failed inference.service" > $T; visudo -cf $T >/dev/null; install -o root -g root -m 440 $T /etc/sudoers.d/inference; rm -f $T
systemctl daemon-reload

if [ $ENABLE = 1 ]; then
  systemctl enable --now gpu-power-limit.service
  as_user env XDG_RUNTIME_DIR=/run/user/$(id -u "$USER_NAME") systemctl --user enable --now engine-status.service
  echo "enabled: gpu-power-limit, engine-status. inference.service is NOT enabled: check the profiles first (see README), then: sudo systemctl enable --now inference"
fi
cat <<MSG
Installed. Next, as $USER_NAME:
  python3 ~/status-page/server.py --set-password          # login for the page
  python3 ~/status-page/server.py --make-token NAME --scope control   # access token for an agent (MCP at /mcp)
  python3 ~/inference/launcher.py detect                 # proposed config and profiles; add --write to create them
  then check them and choose one: python3 ~/inference/launcher.py check; launcher.py switch NAME (see README on existing services)
  systemctl --user enable --now engine-status             # page on port 8090 (if not installed with --enable)
MSG

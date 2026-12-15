#!/bin/bash
# Install on an inference box. Run from the repo root as root: sudo scripts/install.sh [--user NAME] [--gpu-pci 0000:03:00.0] [--enable]
# Installs for NAME (default: the user who ran sudo): the status page, the inference launcher with example profiles, the GPU power helper,
# the narrow sudoers rules and the systemd units. Existing profiles are never overwritten. Nothing is started or enabled unless --enable.
set -euo pipefail
USER_NAME=${SUDO_USER:-}; GPU_PCI=; ENABLE=0
while [ $# -gt 0 ]; do case "$1" in --user) USER_NAME=$2; shift 2;; --gpu-pci) GPU_PCI=$2; shift 2;; --enable) ENABLE=1; shift;; *) echo "unknown option $1"; exit 2;; esac; done
[ "$(id -u)" = 0 ] && [ -n "$USER_NAME" ] || { echo "run with sudo (or pass --user NAME)"; exit 2; }
HOME_DIR=$(getent passwd "$USER_NAME" | cut -d: -f6); [ -d "$HOME_DIR" ] || { echo "no home for $USER_NAME"; exit 2; }
if [ -z "$GPU_PCI" ]; then
  for d in /sys/bus/pci/devices/*; do
    [ "$(cat $d/vendor 2>/dev/null)" = 0x1002 ] && ls $d/hwmon/hwmon*/power1_cap >/dev/null 2>&1 && { GPU_PCI=$(basename $d); break; }
  done
fi
[ -n "$GPU_PCI" ] || { echo "no AMD GPU with a power cap found; pass --gpu-pci"; exit 2; }
echo "user=$USER_NAME home=$HOME_DIR gpu=$GPU_PCI"
cd "$(dirname "$0")/.."
fill() { sed -e "s|@USER@|$USER_NAME|g" -e "s|@HOME@|$HOME_DIR|g" -e "s|@GPU_PCI@|$GPU_PCI|g" "$1"; }
as_user() { runuser -u "$USER_NAME" -- "$@"; }

# files in the user's home
as_user mkdir -p "$HOME_DIR/status-page" "$HOME_DIR/inference" "$HOME_DIR/inference-profiles" "$HOME_DIR/.config/systemd/user"
install -o "$USER_NAME" -m 644 status-page/server.py "$HOME_DIR/status-page/server.py"
install -o "$USER_NAME" -m 644 inference/launcher.py inference/catalog.py "$HOME_DIR/inference/"
for p in inference/profiles/*.json; do [ -e "$HOME_DIR/inference-profiles/$(basename $p)" ] || install -o "$USER_NAME" -m 644 "$p" "$HOME_DIR/inference-profiles/"; done
[ -e "$HOME_DIR/inference-profiles/active" ] || as_user bash -c "echo inkling > $HOME_DIR/inference-profiles/active"
fill status-page/engine-status.service > "$HOME_DIR/.config/systemd/user/engine-status.service"; chown "$USER_NAME": "$HOME_DIR/.config/systemd/user/engine-status.service"

# root parts
fill gpu-power/gpu-power-set > /usr/local/sbin/gpu-power-set; chmod 755 /usr/local/sbin/gpu-power-set
[ -e /etc/gpu-power-limit.conf ] || echo $(( $(cat /sys/bus/pci/devices/$GPU_PCI/hwmon/hwmon*/power1_cap) / 1000000 )) > /etc/gpu-power-limit.conf
fill gpu-power/gpu-power-limit.service > /etc/systemd/system/gpu-power-limit.service
fill inference/inference.service > /etc/systemd/system/inference.service
T=$(mktemp)
echo "$USER_NAME ALL=(root) NOPASSWD: /usr/local/sbin/gpu-power-set [0-9][0-9][0-9]" > $T; visudo -cf $T >/dev/null; install -o root -g root -m 440 $T /etc/sudoers.d/gpu-power-set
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
  edit ~/inference-profiles/*.json for your engines and models, then: python3 ~/inference/launcher.py check
  systemctl --user enable --now engine-status             # page on port 8090 (if not installed with --enable)
MSG

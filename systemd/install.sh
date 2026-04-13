#!/usr/bin/env bash
# Install the stm-sim systemd service and polkit rule.
# Run as root: sudo bash install.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
INSTALL_DIR="/opt/stm-sim"

echo "==> Copying stm-sim to $INSTALL_DIR"
mkdir -p "$INSTALL_DIR"
cp "$REPO_DIR"/docker-compose.yml "$INSTALL_DIR/"
cp "$REPO_DIR"/Dockerfile "$INSTALL_DIR/"
cp -r "$REPO_DIR"/pyproject.toml "$INSTALL_DIR/"
cp -r "$REPO_DIR"/stm_sim "$INSTALL_DIR/"
cp -r "$REPO_DIR"/stm_web "$INSTALL_DIR/"

echo "==> Installing systemd service"
cp "$SCRIPT_DIR/stm-sim.service" /etc/systemd/system/
systemctl daemon-reload

echo "==> Installing polkit rule (any local user can manage the service)"
cp "$SCRIPT_DIR/stm-sim-allow-users.pkla" /etc/polkit-1/rules.d/50-stm-sim.rules

echo "==> Enabling service"
systemctl enable stm-sim.service

echo ""
echo "Done. Any user can now run:"
echo "  systemctl start stm-sim"
echo "  systemctl stop stm-sim"
echo "  systemctl restart stm-sim"
echo "  systemctl status stm-sim"
echo ""
echo "The service will be available at http://<host>:80"

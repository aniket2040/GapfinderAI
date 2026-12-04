#!/usr/bin/env bash
# One-time preparation of a fresh Ubuntu EC2 host for the GapFinder stack.
# Run as a sudo-capable user (not root): bash deploy/bootstrap-ec2.sh
#
# What it does: Docker Engine + compose plugin, 2 GB swap, the gapfinder-runner
# service account, /opt/gapfinder (+ .release and .docker), Nginx, Certbot, and
# the GitHub Actions runner (download, optional registration, systemd service).
#
# Runner registration needs a short-lived token from GitHub
# (Settings > Actions > Runners > New self-hosted runner). The token is never
# written to disk or to .env.production. Supply it in one of two ways:
#   1. Interactively: run the script in a terminal and answer the prompts
#      (the token is read without echo).
#   2. Temporary environment value for this one invocation:
#        RUNNER_URL=https://github.com/OWNER/REPO RUNNER_TOKEN=... \
#          bash deploy/bootstrap-ec2.sh
# Optional: RUNNER_NAME (default gapfinder-ec2), RUNNER_VERSION (default latest),
# DEPLOY_PATH (default /opt/gapfinder).
set -euo pipefail
umask 077

RUNNER_USER="gapfinder-runner"
RUNNER_USER_HOME="/var/lib/gapfinder-runner"
RUNNER_HOME="/opt/actions-runner"
DEPLOY_DIR="${DEPLOY_PATH:-/opt/gapfinder}"
# GitHub adds the self-hosted, linux, and x64 labels automatically.
RUNNER_LABELS="gapfinder-deploy"

if [ "$(id -u)" -eq 0 ]; then
  echo "Run this script as a sudo-capable non-root user." >&2
  exit 1
fi

# The deployment directory is chown -R'd, so refuse anything that is not a
# plain absolute path with at least two components.
case "$DEPLOY_DIR" in
  /*/*) ;;
  *)
    echo "DEPLOY_PATH must be an absolute path such as /opt/gapfinder." >&2
    exit 1
    ;;
esac
case "$DEPLOY_DIR" in
  *[!A-Za-z0-9._/-]* | *..*)
    echo "DEPLOY_PATH contains unsupported characters." >&2
    exit 1
    ;;
esac

# --- Docker Engine and compose plugin ---------------------------------------
if ! command -v docker >/dev/null 2>&1; then
  curl -fsSL https://get.docker.com -o /tmp/get-docker.sh
  sudo sh /tmp/get-docker.sh
  rm -f /tmp/get-docker.sh
fi
sudo systemctl enable --now docker
if ! sudo docker compose version >/dev/null 2>&1; then
  echo "The Docker compose plugin is missing; install docker-compose-plugin." >&2
  exit 1
fi

# --- 2 GB swap ---------------------------------------------------------------
if [ "$(swapon --show --noheadings | wc -l)" -eq 0 ]; then
  sudo fallocate -l 2G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  if ! grep -q "^/swapfile " /etc/fstab; then
    echo "/swapfile none swap sw 0 0" | sudo tee -a /etc/fstab >/dev/null
  fi
fi

# --- Runner service account and deployment directory -------------------------
if ! id "$RUNNER_USER" >/dev/null 2>&1; then
  sudo useradd --system --create-home --home-dir "$RUNNER_USER_HOME" \
    --shell /usr/sbin/nologin "$RUNNER_USER"
fi
# docker-group membership is root-equivalent on this host; see docs/CICD.md.
sudo usermod -aG docker "$RUNNER_USER"

sudo mkdir -p "$DEPLOY_DIR/.release" "$DEPLOY_DIR/.docker"
sudo chown -R "$RUNNER_USER":"$RUNNER_USER" "$DEPLOY_DIR"
sudo chmod 750 "$DEPLOY_DIR"
sudo chmod 700 "$DEPLOY_DIR/.release" "$DEPLOY_DIR/.docker"
if sudo test -f "$DEPLOY_DIR/.env.production"; then
  sudo chmod 600 "$DEPLOY_DIR/.env.production"
fi

# --- Nginx and Certbot -------------------------------------------------------
sudo apt-get update -y
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y nginx certbot python3-certbot-nginx
sudo systemctl enable --now nginx
if systemctl list-unit-files certbot.timer >/dev/null 2>&1; then
  sudo systemctl enable --now certbot.timer || true
fi

# --- GitHub Actions runner ---------------------------------------------------
# Run a command as root from inside the runner directory. The directory is
# owned by the service account, so the invoking user cannot cd into it.
in_runner_dir_as_root() {
  sudo bash -c 'cd "$1" && shift && exec "$@"' _ "$RUNNER_HOME" "$@"
}

install_runner() {
  if sudo test -x "$RUNNER_HOME/config.sh"; then
    return
  fi
  local version arch archive
  version="${RUNNER_VERSION:-}"
  if [ -z "$version" ]; then
    version="$(curl -fsSL https://api.github.com/repos/actions/runner/releases/latest | sed -n 's/.*"tag_name": *"v\([^"]*\)".*/\1/p' | head -n1)"
  fi
  if ! grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+$' <<<"$version"; then
    echo "Unable to determine a valid Actions runner version; set RUNNER_VERSION (for example 2.321.0)." >&2
    exit 1
  fi
  arch="x64"
  case "$(uname -m)" in
    aarch64|arm64) arch="arm64" ;;
  esac
  archive="actions-runner-linux-${arch}-${version}.tar.gz"
  curl -fsSL -o "/tmp/${archive}" "https://github.com/actions/runner/releases/download/v${version}/${archive}"
  sudo mkdir -p "$RUNNER_HOME"
  sudo tar -xzf "/tmp/${archive}" -C "$RUNNER_HOME"
  rm -f "/tmp/${archive}"
  sudo chown -R "$RUNNER_USER":"$RUNNER_USER" "$RUNNER_HOME"
}

# Collect registration inputs. Values come from the environment or, in a
# terminal, from prompts. Nothing is written to disk.
collect_registration_inputs() {
  if [ -n "${RUNNER_URL:-}" ] && [ -n "${RUNNER_TOKEN:-}" ]; then
    return
  fi
  if [ ! -t 0 ]; then
    return
  fi
  if [ -z "${RUNNER_URL:-}" ]; then
    read -r -p "Repository URL to register the runner to (blank to skip): " RUNNER_URL
  fi
  if [ -n "${RUNNER_URL:-}" ] && [ -z "${RUNNER_TOKEN:-}" ]; then
    read -r -s -p "Short-lived runner registration token (input hidden): " RUNNER_TOKEN
    echo
  fi
}

configure_runner() {
  if sudo test -f "$RUNNER_HOME/.runner"; then
    echo "Runner is already registered; skipping registration."
    return
  fi
  collect_registration_inputs
  if [ -z "${RUNNER_URL:-}" ] || [ -z "${RUNNER_TOKEN:-}" ]; then
    echo "Runner files installed but not registered. Re-run with RUNNER_URL and RUNNER_TOKEN set, or in a terminal."
    return
  fi
  if ! grep -Eq '^https://[A-Za-z0-9._~:/-]+$' <<<"$RUNNER_URL"; then
    echo "RUNNER_URL must be an https repository URL such as https://github.com/OWNER/REPO." >&2
    exit 1
  fi
  # The token travels to config.sh as an environment variable (the runner reads
  # ACTIONS_RUNNER_INPUT_TOKEN), so it never appears in a process argument list.
  ACTIONS_RUNNER_INPUT_TOKEN="$RUNNER_TOKEN" \
    sudo -H -u "$RUNNER_USER" --preserve-env=ACTIONS_RUNNER_INPUT_TOKEN \
    bash -c 'cd "$1" && shift && exec ./config.sh "$@"' _ "$RUNNER_HOME" \
    --unattended --replace \
    --url "$RUNNER_URL" \
    --name "${RUNNER_NAME:-gapfinder-ec2}" \
    --labels "$RUNNER_LABELS" \
    --work "_work"
  unset RUNNER_TOKEN ACTIONS_RUNNER_INPUT_TOKEN
}

install_runner_service() {
  if ! sudo test -f "$RUNNER_HOME/.runner"; then
    return 1
  fi
  if ! sudo test -f "$RUNNER_HOME/.service"; then
    in_runner_dir_as_root ./svc.sh install "$RUNNER_USER"
  fi
  # svc.sh enables the unit for boot. Add a restart policy so systemd also
  # brings the runner back after a process failure.
  local unit
  unit="$(sudo cat "$RUNNER_HOME/.service")"
  if [ -n "$unit" ]; then
    sudo mkdir -p "/etc/systemd/system/${unit}.d"
    printf '[Service]\nRestart=always\nRestartSec=10\n' | sudo tee "/etc/systemd/system/${unit}.d/restart.conf" >/dev/null
    sudo systemctl daemon-reload
    sudo systemctl enable "$unit" >/dev/null 2>&1 || true
  fi
  in_runner_dir_as_root ./svc.sh start
}

install_runner
configure_runner
if install_runner_service; then
  echo "Runner service installed and started (boot startup and restart enabled)."
fi

echo "Bootstrap complete: Docker, Nginx, Certbot, swap, $DEPLOY_DIR, and the runner files are ready."
echo "Next: create $DEPLOY_DIR/.env.production (mode 600, owner $RUNNER_USER) from .env.production.example."

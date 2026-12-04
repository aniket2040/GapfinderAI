#!/usr/bin/env bash
# Preflight checks, registry login and image pull for a GapFinder deployment.
#
#   preflight.sh <backend_image> <frontend_image>
#
# Runs before any release-record write or container change. It fails when:
#   * the image arguments are missing, empty or malformed;
#   * the Env_File (.env.production in the deployment directory) is missing,
#     unreadable or does not have mode 600;
#   * Docker or the Compose plugin is unavailable.
# It then logs in with REGISTRY_USERNAME / REGISTRY_TOKEN (token on stdin only,
# credentials stored under $DOCKER_CONFIG inside the deployment directory) and
# pulls both exact image references.
#
# The script can also be sourced (by deploy.sh) to call gf_preflight directly.
# It never reads or prints Env_File contents.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib.sh
. "$SCRIPT_DIR/lib.sh"

# Octal permission bits of a file (GNU stat first, BSD stat as a fallback).
gf_file_mode() {
  stat -c '%a' -- "$1" 2>/dev/null || stat -f '%Lp' -- "$1" 2>/dev/null
}

# The Env_File must exist, be readable and be private (mode 600). Only the file
# name and the mode are ever reported, never its contents.
gf_check_env_file() {
  local mode
  [ -e "$GF_ENV_FILE" ] || die "$GF_ENV_FILE is missing in $GF_DEPLOY_DIR."
  [ -f "$GF_ENV_FILE" ] || die "$GF_ENV_FILE is not a regular file."
  [ -r "$GF_ENV_FILE" ] || die "$GF_ENV_FILE is not readable by $(id -un)."
  mode=$(gf_file_mode "$GF_ENV_FILE") || die "Cannot determine the mode of $GF_ENV_FILE."
  [ "$mode" = "600" ] ||
    die "$GF_ENV_FILE must have mode 600 (found $(gf_safe "$mode")). Run: chmod 600 $GF_DEPLOY_DIR/$GF_ENV_FILE"
}

gf_check_docker() {
  command -v docker >/dev/null 2>&1 || die "Docker is not installed or not on PATH."
  docker compose version >/dev/null 2>&1 || die "The Docker Compose plugin is unavailable."
  docker info >/dev/null 2>&1 || die "The Docker daemon is not reachable by $(id -un)."
}

# Registry credentials must stay inside the deployment directory, not $HOME.
gf_prepare_docker_config() {
  case "$DOCKER_CONFIG" in
    "$GF_DEPLOY_DIR/.docker" | "$GF_DEPLOY_DIR/.docker/"*) ;;
    *) die "DOCKER_CONFIG must be located under $GF_DEPLOY_DIR/.docker." ;;
  esac
  mkdir -p -- "$DOCKER_CONFIG" || die "Cannot create the Docker config directory."
  chmod 700 -- "$DOCKER_CONFIG" || die "Cannot restrict the Docker config directory."
}

gf_pull_image() {
  local ref=$1
  log "Pulling $ref"
  docker pull "$ref" >/dev/null || die "Failed to pull image $ref."
}

gf_preflight() {
  [ "$#" -eq 2 ] || die "Usage: preflight.sh <backend_image> <frontend_image>"
  local backend=$1 frontend=$2

  # Arguments first: they are cheap to check and need no host state.
  [ -n "$backend" ] || die "Backend image argument is empty."
  [ -n "$frontend" ] || die "Frontend image argument is empty."
  gf_require_image_pair "$backend" "$frontend"

  gf_enter_deploy_dir
  gf_check_env_file
  gf_check_docker
  gf_prepare_docker_config

  gf_registry_login "$(gf_registry_host "$(gf_image_namespace "$backend")")"

  gf_pull_image "$backend"
  gf_pull_image "$frontend"
  log "Preflight passed; both images pulled."
}

main() {
  gf_install_traps
  gf_preflight "$@"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  main "$@"
fi

#!/usr/bin/env bash
# Shared helpers for the deployment scripts. Source this file, do not run it.
#
# Settings (environment variables):
#   COMPOSE_FILE   compose file             (default: docker-compose.prod.yml)
#   ENV_FILE       compose environment file (default: .env.production)
#   BACKUP_DIR     where backups are kept   (default: ./backups)
#
# The scripts run from the repository root, next to docker-compose.prod.yml.

set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

COMPOSE_FILE="${COMPOSE_FILE:-docker-compose.prod.yml}"
ENV_FILE="${ENV_FILE:-.env.production}"
BACKUP_DIR="${BACKUP_DIR:-$REPO_ROOT/backups}"

log()  { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >&2; }
warn() { log "WARNING: $*"; }
die()  { log "ERROR: $*"; exit 1; }

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || die "'$1' is required but was not found in PATH"
}

# Check docker, the compose plugin and the compose/env files.
preflight() {
  require_cmd docker
  docker compose version >/dev/null 2>&1 || die "the 'docker compose' plugin (v2) is required"
  [[ -f "$COMPOSE_FILE" ]] || die "compose file not found: $COMPOSE_FILE"
  [[ -f "$ENV_FILE" ]] || die "env file not found: $ENV_FILE (copy .env.production.example and fill it in)"
}

# docker compose bound to the production file and env file.
compose() {
  docker compose -f "$COMPOSE_FILE" --env-file "$ENV_FILE" "$@"
}

# Start PostgreSQL (and wait until its health check passes).
ensure_postgres() {
  log "Starting postgres and waiting for it to become healthy..."
  compose up -d --wait postgres >&2 || die "postgres did not become healthy"
}

# Read one KEY=value from the env file without sourcing it (values may contain
# shell metacharacters). Prints the default when the key is absent or empty.
env_value() {
  local key="$1" default="${2:-}" value
  value="$(grep -E "^${key}=" "$ENV_FILE" | tail -n 1 | cut -d= -f2- || true)"
  value="${value%\"}"; value="${value#\"}"
  value="${value%\'}"; value="${value#\'}"
  printf '%s' "${value:-$default}"
}

# sha256 of a file, using whichever tool exists.
sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | cut -d' ' -f1
  else
    die "sha256sum or shasum is required"
  fi
}

# confirm "question" -> returns 0 when the user typed "yes" (or ASSUME_YES=1).
confirm() {
  [[ "${ASSUME_YES:-0}" == "1" ]] && return 0
  [[ -t 0 ]] || die "refusing to continue without confirmation; re-run with --yes"
  local answer
  read -r -p "$1 Type 'yes' to continue: " answer
  [[ "$answer" == "yes" ]]
}

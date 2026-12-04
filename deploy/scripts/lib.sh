# shellcheck shell=bash
# Shared library for the GapFinder deployment scripts (preflight.sh, deploy.sh,
# rollback.sh, release_record.sh). Source it; do not execute it:
#
#   SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
#   . "$SCRIPT_DIR/lib.sh"
#
# Rules this library enforces for every script that sources it:
#   * strict mode (set -euo pipefail), umask 077, and tracing always off, so
#     environment values, registry tokens and Compose output are never echoed;
#   * every image reference, namespace and release tag is validated against a
#     strict pattern before it reaches a command line or a file;
#   * every Compose call goes through dc(), so the compose file, env file and
#     flags are identical everywhere;
#   * cleanup runs from an EXIT trap and only ever prints fixed text, script
#     names, line numbers and exit codes.

# Guard against double sourcing (readonly variables below would fail).
if [ -n "${GF_LIB_LOADED:-}" ]; then
  return 0
fi
GF_LIB_LOADED=1

set -euo pipefail
# Never trace, even when the caller ran `bash -x` or exported SHELLOPTS.
set +o xtrace +o verbose
umask 077

# --- Logging ----------------------------------------------------------------
# Log lines are single-line and always carry a prefix, so untrusted text can
# not start a line with `::` and be read as a GitHub workflow command.

gf_safe() {
  # Printable, single-line, truncated rendering of a possibly untrusted value.
  local value=${1-}
  value=${value//[^[:print:]]/?}
  printf '%.80s' "$value"
}

gf_ts() {
  date -u +%Y-%m-%dT%H:%M:%SZ
}

log() {
  local msg=${*-}
  msg=${msg//$'\n'/ }
  printf '[gapfinder %s] %s\n' "$(gf_ts)" "$msg"
}

warn() {
  local msg=${*-}
  msg=${msg//$'\n'/ }
  printf '[gapfinder %s] WARNING: %s\n' "$(gf_ts)" "$msg" >&2
}

die() {
  local msg=${*-}
  msg=${msg//$'\n'/ }
  printf '[gapfinder %s] ERROR: %s\n' "$(gf_ts)" "$msg" >&2
  exit 1
}

# --- Paths and fixed names --------------------------------------------------

GF_DEPLOY_DIR="${DEPLOY_PATH:-/opt/gapfinder}"
case "$GF_DEPLOY_DIR" in
  /*) ;;
  *) die "DEPLOY_PATH must be an absolute path." ;;
esac
case "$GF_DEPLOY_DIR" in
  *[!A-Za-z0-9._/-]* | *..*) die "DEPLOY_PATH contains unsupported characters." ;;
esac

readonly GF_DEPLOY_DIR
readonly GF_COMPOSE_FILE="docker-compose.prod.yml"
readonly GF_ENV_FILE=".env.production"
# shellcheck disable=SC2034 # consumed by scripts that source this library
readonly GF_RELEASE_DIR="$GF_DEPLOY_DIR/.release"
readonly GF_BACKEND_IMAGE_NAME="gapfinder-api"
readonly GF_FRONTEND_IMAGE_NAME="gapfinder-frontend"

# Registry credentials live in a host-local Docker config, never in $HOME.
DOCKER_CONFIG="${DOCKER_CONFIG:-$GF_DEPLOY_DIR/.docker}"
export DOCKER_CONFIG

# Run from the deployment directory so the relative compose and env file paths
# used by dc() resolve to the host files.
gf_enter_deploy_dir() {
  cd "$GF_DEPLOY_DIR" || die "Deployment directory is not accessible."
}

# --- Validation -------------------------------------------------------------
# Predicates (gf_is_*) return 0/1 and print nothing. The gf_require_* wrappers
# die with a message that contains only a sanitized, truncated copy of the
# rejected value.

readonly GF_HOST_RE='[a-z0-9]([a-z0-9.-]*[a-z0-9])?(:[0-9]{1,5})?'
readonly GF_PATH_RE='[a-z0-9]+([._-][a-z0-9]+)*'
readonly GF_TAG_RE='^sha-[0-9a-f]{12}$'

# Release_Tag: sha-<12 lowercase hex>. `latest` and short/long SHAs are rejected.
gf_is_release_tag() {
  local tag=${1-}
  [[ $tag != *$'\n'* ]] && [[ $tag =~ $GF_TAG_RE ]]
}

gf_require_release_tag() {
  gf_is_release_tag "${1-}" ||
    die "Invalid release tag '$(gf_safe "${1-}")': expected sha-<12 lowercase hex characters>."
}

# Namespace: <registry-host[:port]>/<path>[/<path>...], lowercase, for example
# docker.io/acme or ghcr.io/acme. The first component must be an explicit
# registry host (contains a dot or a port, or is localhost) so that `docker
# login` never targets an ambiguous name.
gf_is_namespace() {
  local ns=${1-} host
  [[ -n $ns && $ns != *$'\n'* ]] || return 1
  [[ $ns =~ ^${GF_HOST_RE}(/${GF_PATH_RE})+$ ]] || return 1
  host=${ns%%/*}
  [[ $host == *.* || $host == *:* || $host == localhost ]]
}

gf_require_namespace() {
  gf_is_namespace "${1-}" ||
    die "Invalid image namespace '$(gf_safe "${1-}")': expected <registry-host>/<path>, for example ghcr.io/acme."
}

# Registry host for docker login/logout: first path component of the namespace.
gf_registry_host() {
  local ns=${1-}
  gf_require_namespace "$ns"
  printf '%s' "${ns%%/*}"
}

# Image repository name for a kind (backend|frontend).
gf_image_name() {
  case "${1-}" in
    backend) printf '%s' "$GF_BACKEND_IMAGE_NAME" ;;
    frontend) printf '%s' "$GF_FRONTEND_IMAGE_NAME" ;;
    *) die "Unknown image kind '$(gf_safe "${1-}")'." ;;
  esac
}

# Fully qualified immutable reference: <namespace>/<name>:<release_tag>.
gf_image_ref() {
  local ns=${1-} kind=${2-} tag=${3-}
  gf_require_namespace "$ns"
  gf_require_release_tag "$tag"
  printf '%s/%s:%s' "$ns" "$(gf_image_name "$kind")" "$tag"
}

# Namespace of a reference (everything before /<name>:<tag>).
gf_image_namespace() {
  local ref=${1-} repo
  repo=${ref%:*}
  printf '%s' "${repo%/*}"
}

# Release tag of a reference (after the last colon).
gf_image_tag() {
  printf '%s' "${1##*:}"
}

# A reference is valid when it is <namespace>/<name-for-kind>:sha-<12>, the
# namespace is well formed, and, when IMAGE_NAMESPACE is set, equals it.
gf_is_image_ref() {
  local ref=${1-} kind=${2-} name repo
  [[ -n $ref && $ref != *$'\n'* && $ref != *[[:space:]]* ]] || return 1
  name=$(gf_image_name "$kind") || return 1
  # The tag separator must come after the last slash (registry ports also use ':').
  [[ ${ref##*/} == *:* ]] || return 1
  repo=${ref%:*}
  [[ $repo == */* ]] || return 1
  [[ ${repo##*/} == "$name" ]] || return 1
  gf_is_release_tag "${ref##*:}" || return 1
  gf_is_namespace "${repo%/*}" || return 1
  if [ -n "${IMAGE_NAMESPACE:-}" ]; then
    [[ ${repo%/*} == "$IMAGE_NAMESPACE" ]] || return 1
  fi
  return 0
}

gf_require_image_ref() {
  local ref=${1-} kind=${2-}
  gf_is_image_ref "$ref" "$kind" ||
    die "Invalid ${kind} image reference '$(gf_safe "$ref")': expected <registry>/<namespace>/$(gf_image_name "$kind"):sha-<12 hex> in the configured namespace."
}

# Backend and frontend must be well formed and belong to the same release:
# same namespace and same tag (and the expected release tag when supplied).
gf_require_image_pair() {
  local backend=${1-} frontend=${2-} expected_tag=${3-}
  gf_require_image_ref "$backend" backend
  gf_require_image_ref "$frontend" frontend
  [[ $(gf_image_namespace "$backend") == "$(gf_image_namespace "$frontend")" ]] ||
    die "Backend and frontend images must use the same namespace."
  [[ $(gf_image_tag "$backend") == "$(gf_image_tag "$frontend")" ]] ||
    die "Backend and frontend images must use the same release tag."
  if [ -n "$expected_tag" ]; then
    gf_require_release_tag "$expected_tag"
    [[ $(gf_image_tag "$backend") == "$expected_tag" ]] ||
      die "Image tag does not match release tag $(gf_safe "$expected_tag")."
  fi
}

# Export the exact image references so they override any defaults in the
# Env_File. Compose reads them from the process environment.
gf_export_images() {
  gf_require_image_pair "${1-}" "${2-}"
  GAPFINDER_IMAGE=$1
  GAPFINDER_FRONTEND_IMAGE=$2
  export GAPFINDER_IMAGE GAPFINDER_FRONTEND_IMAGE
}

# --- Compose wrapper --------------------------------------------------------
# Every Compose invocation uses this function. `config` is refused because it
# prints fully interpolated environment values.

dc() {
  if [ "${1-}" = "config" ]; then
    die "'docker compose config' is not permitted: it prints environment values."
  fi
  docker compose -f "$GF_COMPOSE_FILE" --env-file "$GF_ENV_FILE" "$@"
}

# --- Registry login/logout --------------------------------------------------

GF_REGISTRY_HOST=""

# Log in with REGISTRY_USERNAME/REGISTRY_TOKEN from the step environment. The
# token goes to docker on standard input only and logout is registered as a
# cleanup action.
gf_registry_login() {
  local host=${1-}
  [[ -n $host && $host != *$'\n'* && $host =~ ^${GF_HOST_RE}$ ]] ||
    die "Invalid registry host '$(gf_safe "$host")'."
  [ -n "${REGISTRY_USERNAME:-}" ] || die "REGISTRY_USERNAME is not set."
  [ -n "${REGISTRY_TOKEN:-}" ] || die "REGISTRY_TOKEN is not set."
  if ! printf '%s' "$REGISTRY_TOKEN" |
    docker login "$host" -u "$REGISTRY_USERNAME" --password-stdin >/dev/null; then
    die "Registry login failed for $host."
  fi
  GF_REGISTRY_HOST=$host
  gf_register_cleanup gf_registry_logout
  log "Logged in to registry $host."
}

gf_registry_logout() {
  if [ -n "$GF_REGISTRY_HOST" ]; then
    docker logout "$GF_REGISTRY_HOST" >/dev/null 2>&1 || true
    GF_REGISTRY_HOST=""
  fi
}

# --- Cleanup traps ----------------------------------------------------------

GF_CLEANUP_FUNCS=()

# Register a function to run at exit (last registered runs first). Cleanup
# functions must not print environment values.
gf_register_cleanup() {
  GF_CLEANUP_FUNCS+=("$1")
}

gf_run_cleanup() {
  local i
  for ((i = ${#GF_CLEANUP_FUNCS[@]} - 1; i >= 0; i--)); do
    "${GF_CLEANUP_FUNCS[$i]}" || true
  done
  GF_CLEANUP_FUNCS=()
}

gf_on_exit() {
  local rc=$?
  trap - EXIT
  set +e
  gf_run_cleanup
  exit "$rc"
}

# Reports where a command failed without printing the command itself, because
# a command line can contain interpolated values.
gf_on_err() {
  local rc=$?
  warn "${BASH_SOURCE[1]##*/}:${BASH_LINENO[0]}: command failed with exit code $rc."
}

gf_install_traps() {
  set -o errtrace
  trap gf_on_err ERR
  trap gf_on_exit EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
}

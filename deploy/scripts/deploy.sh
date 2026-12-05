#!/usr/bin/env bash
# Roll out a GapFinder release on the EC2 host and verify it.
#
#   deploy.sh <backend_image> <frontend_image> <release_tag>
#
# Sequence:
#   1. validate the arguments, run preflight (Env_File, Docker, registry login)
#      and pull both exact images; nothing has changed on the host yet;
#   2. read PUBLIC_ORIGIN from .env.production (value is never printed), export
#      the exact image references and call `release_record.sh write-previous`;
#   3. run exactly: docker compose -f docker-compose.prod.yml \
#                     --env-file .env.production up -d --remove-orphans
#      then inspect the `migrate` container. A migration failure stops the
#      rollout WITHOUT rollback (a rollback cannot reverse schema changes);
#   4. poll the `api` container health, then GET <PUBLIC_ORIGIN>/health/ready
#      through Nginx and require HTTP 200;
#   5. on success: write the `current` release record atomically, append the
#      history entry, prune dangling images and write the step summary;
#      on a post-migration or health failure: call
#        rollback.sh <backend_image> <frontend_image> <original_error_summary>
#
# Exit status: 0 = release deployed and verified; 1 = any failure (including a
# failure that was rolled back).
#
# Contract with rollback.sh (task 9.1):
#   * deploy.sh appends a `failed` history entry before calling it; rollback.sh
#     appends `rolled_back` or `rollback_failed` itself;
#   * rollback.sh exit status: 0 = previous release restored and verified,
#     3 = automatic rollback unavailable (no previous release), other = failed.
#
# Timing settings (defaults are the specified values; override for tests):
#   HEALTH_POLL_INTERVAL   seconds between api health polls   (default 5)
#   HEALTH_TIMEOUT         total api health wait in seconds   (default 300)
#   HEALTH_MAX_ATTEMPTS    explicit poll count, overrides the value derived
#                          from HEALTH_TIMEOUT / HEALTH_POLL_INTERVAL
#   PUBLIC_TIMEOUT         per-request curl timeout, seconds  (default 10)
#   PUBLIC_RETRIES         retries after the first request    (default 10)
#   PUBLIC_RETRY_INTERVAL  seconds between public requests    (default 6)
#
# The script can also be sourced (rollback.sh reuses gf_wait_api_healthy,
# gf_check_public_ready, gf_read_public_origin, gf_log_tail and
# gf_write_summary). It never prints Env_File contents or registry tokens.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib.sh
. "$SCRIPT_DIR/lib.sh"
# shellcheck source=preflight.sh
. "$SCRIPT_DIR/preflight.sh"

readonly GF_UINT_RE='^[0-9]+$'
readonly GF_DECIMAL_RE='^[0-9]+(\.[0-9]+)?$'
readonly GF_ERROR_MAX=300

# Progress and result state, reported in the step summary.
DEPLOY_BACKEND=""
DEPLOY_FRONTEND=""
DEPLOY_TAG=""
DEPLOY_ORIGIN=""
DEPLOY_STAGE="init"
DEPLOY_FINISHED=0
DEPLOY_ERROR=""
DEPLOY_MIGRATION="not reached"
DEPLOY_API_HEALTH="not checked"
DEPLOY_PUBLIC="not checked"
DEPLOY_ROLLBACK="not needed"
DEPLOY_NOTE=""

# Result of gf_migrate_state.
DEPLOY_MIGRATE_STATE="unknown"
DEPLOY_MIGRATE_EXIT=""

# --- Settings ---------------------------------------------------------------

# Print the value of environment variable $1 (default $2), which must match
# the regular expression $3.
gf_setting() {
  local name=$1 default=$2 re=$3 value
  value=${!name:-$default}
  [[ $value =~ $re ]] || die "$name must be a non-negative number."
  printf '%s' "$value"
}

# Number of api health polls: HEALTH_MAX_ATTEMPTS when set, otherwise
# ceil(HEALTH_TIMEOUT / ceil(HEALTH_POLL_INTERVAL)), at least 1 (60 by default).
gf_health_attempts() {
  local interval timeout step frac
  if [ -n "${HEALTH_MAX_ATTEMPTS:-}" ]; then
    [[ $HEALTH_MAX_ATTEMPTS =~ ^[1-9][0-9]*$ ]] || die "HEALTH_MAX_ATTEMPTS must be a positive integer."
    printf '%s' "$HEALTH_MAX_ATTEMPTS"
    return 0
  fi
  interval=$(gf_setting HEALTH_POLL_INTERVAL 5 "$GF_DECIMAL_RE")
  timeout=$(gf_setting HEALTH_TIMEOUT 300 "$GF_UINT_RE")
  step=$((10#${interval%%.*}))
  if [[ $interval == *.* ]]; then
    frac=${interval#*.}
    [[ $frac =~ ^0+$ ]] || step=$((step + 1))
  fi
  [ "$step" -ge 1 ] || step=1
  local attempts=$(((10#$timeout + step - 1) / step))
  [ "$attempts" -ge 1 ] || attempts=1
  printf '%s' "$attempts"
}

# Fail early, before any container change, on malformed timing settings.
gf_validate_settings() {
  gf_health_attempts >/dev/null
  gf_setting HEALTH_POLL_INTERVAL 5 "$GF_DECIMAL_RE" >/dev/null
  gf_setting PUBLIC_TIMEOUT 10 "$GF_DECIMAL_RE" >/dev/null
  gf_setting PUBLIC_RETRIES 10 "$GF_UINT_RE" >/dev/null
  gf_setting PUBLIC_RETRY_INTERVAL 6 "$GF_DECIMAL_RE" >/dev/null
}

# --- PUBLIC_ORIGIN ----------------------------------------------------------

# Read PUBLIC_ORIGIN from the Env_File into DEPLOY_ORIGIN without sourcing the
# file and without printing any value. The last assignment wins, as in Compose.
gf_read_public_origin() {
  local line value="" found=0
  local key_re='^[[:space:]]*(export[[:space:]]+)?PUBLIC_ORIGIN[[:space:]]*=(.*)$'
  local comment_re='^(.*[^[:space:]])[[:space:]]+#.*$'
  local origin_re='^https?://([A-Za-z0-9]([A-Za-z0-9.-]*[A-Za-z0-9])?|\[[0-9A-Fa-f:.]+\])(:[0-9]{1,5})?$'

  while IFS= read -r line || [ -n "$line" ]; do
    line=${line%$'\r'}
    if [[ $line =~ $key_re ]]; then
      value=${BASH_REMATCH[2]}
      found=1
    fi
  done <"$GF_ENV_FILE"
  [ "$found" -eq 1 ] || die "PUBLIC_ORIGIN is not set in $GF_ENV_FILE."

  value=${value#"${value%%[![:space:]]*}"}
  value=${value%"${value##*[![:space:]]}"}
  if [[ $value =~ $comment_re ]]; then
    value=${BASH_REMATCH[1]}
  fi
  case $value in
    \"?*\" | \'?*\') value=${value:1:${#value}-2} ;;
  esac
  value=${value%/}
  # The value is deliberately not echoed, even when it is invalid.
  [[ $value =~ $origin_re ]] ||
    die "PUBLIC_ORIGIN in $GF_ENV_FILE must be http(s)://<host>[:port] without a path."
  DEPLOY_ORIGIN=$value
}

# --- Health checks ----------------------------------------------------------

# Docker health status of the api container: starting|healthy|unhealthy|none,
# or missing/unknown when the container or its status cannot be read.
gf_api_health_status() {
  local cid status
  cid=$(dc ps -q api 2>/dev/null) || cid=""
  cid=${cid%%$'\n'*}
  if [ -z "$cid" ]; then
    printf 'missing'
    return 0
  fi
  status=$(docker inspect -f '{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}' "$cid" 2>/dev/null) ||
    status=unknown
  printf '%s' "${status:-unknown}"
}

# Poll the api container health until `healthy`. Sets DEPLOY_API_HEALTH to the
# outcome. Returns 1 when the attempts are exhausted.
gf_wait_api_healthy() {
  local interval attempts i status="unknown"
  interval=$(gf_setting HEALTH_POLL_INTERVAL 5 "$GF_DECIMAL_RE")
  attempts=$(gf_health_attempts)
  log "Waiting for the api container to become healthy (up to $attempts checks, ${interval}s apart)."
  for ((i = 1; i <= attempts; i++)); do
    status=$(gf_api_health_status)
    if [ "$status" = "healthy" ]; then
      DEPLOY_API_HEALTH="healthy"
      log "api container is healthy (check $i/$attempts)."
      return 0
    fi
    log "api container status: $(gf_safe "$status") (check $i/$attempts)."
    sleep "$interval"
  done
  DEPLOY_API_HEALTH="not healthy after $attempts checks (last status: $(gf_safe "$status"))"
  return 1
}

# GET <origin>/health/ready through Nginx and require HTTP 200. Retries up to
# PUBLIC_RETRIES times after the first request. Sets DEPLOY_PUBLIC.
gf_check_public_ready() {
  local origin=$1 timeout retries interval attempts i code rc detail="no request made"
  timeout=$(gf_setting PUBLIC_TIMEOUT 10 "$GF_DECIMAL_RE")
  retries=$(gf_setting PUBLIC_RETRIES 10 "$GF_UINT_RE")
  interval=$(gf_setting PUBLIC_RETRY_INTERVAL 6 "$GF_DECIMAL_RE")
  attempts=$((10#$retries + 1))
  log "Checking public readiness through Nginx (up to $attempts requests, ${interval}s apart)."
  for ((i = 1; i <= attempts; i++)); do
    rc=0
    code=$(curl -sS -o /dev/null -w '%{http_code}' --max-time "$timeout" "$origin/health/ready" 2>/dev/null) || rc=$?
    if [ "$rc" -eq 0 ] && [ "$code" = "200" ]; then
      DEPLOY_PUBLIC="HTTP 200 from /health/ready (request $i/$attempts)"
      log "Public readiness check passed (request $i/$attempts)."
      return 0
    fi
    if [ "$rc" -ne 0 ]; then
      detail="request failed (curl exit $rc)"
    else
      detail="HTTP $(gf_safe "$code")"
    fi
    log "Public readiness request $i/$attempts: $detail."
    if [ "$i" -lt "$attempts" ]; then
      sleep "$interval"
    fi
  done
  DEPLOY_PUBLIC="failed after $attempts requests (last result: $detail)"
  return 1
}

# Print the last lines of a service log with a fixed prefix on each line, so log
# text can never be read as a workflow command.
gf_log_tail() {
  local service=$1 lines=${2:-40} line
  log "Last $lines log lines of $service:"
  dc logs --no-color --tail "$lines" "$service" 2>&1 |
    while IFS= read -r line; do
      printf '    | %s\n' "$line"
    done || true
}

# --- Migration result -------------------------------------------------------

# Inspect the `migrate` container created for this release. Sets
# DEPLOY_MIGRATE_STATE to ok (exited 0), failed (non-zero exit, still running
# or not completed) or unknown (no container for this release image), and
# DEPLOY_MIGRATE_EXIT to the exit code when known.
gf_migrate_state() {
  local cid info status code image
  DEPLOY_MIGRATE_STATE="unknown"
  DEPLOY_MIGRATE_EXIT=""
  cid=$(dc ps -a -q migrate 2>/dev/null) || cid=""
  cid=${cid%%$'\n'*}
  [ -n "$cid" ] || return 0
  info=$(docker inspect -f '{{.State.Status}}|{{.State.ExitCode}}|{{.Config.Image}}' "$cid" 2>/dev/null) || return 0
  status=${info%%|*}
  code=${info#*|}
  image=${code#*|}
  code=${code%%|*}
  # A container left over from an earlier release says nothing about this one.
  [ "$image" = "$GAPFINDER_IMAGE" ] || return 0
  [[ $code =~ $GF_UINT_RE ]] || return 0
  DEPLOY_MIGRATE_EXIT=$code
  if [ "$status" = "exited" ] && [ "$code" -eq 0 ]; then
    DEPLOY_MIGRATE_STATE="ok"
  else
    DEPLOY_MIGRATE_STATE="failed"
  fi
}

# --- Summary and history ----------------------------------------------------

# Single-line, printable, markdown-table-safe, bounded rendering of a message.
gf_clean_text() {
  local text=${1-}
  text=${text//$'\n'/ }
  text=${text//[^[:print:]]/?}
  text=${text//|//}
  text=${text//\`/\'}
  printf '%s' "${text:0:GF_ERROR_MAX}"
}

# Print the markdown summary on stdout. It contains release, image, migration,
# health and rollback status only, never Env_File values.
gf_render_summary() {
  local result=$1
  {
    printf '### GapFinder deployment: %s\n\n' "$result"
    printf '| Item | Status |\n| --- | --- |\n'
    printf '| Release | %s |\n' "$(gf_clean_text "${DEPLOY_TAG:-unknown}")"
    printf '| Backend image | %s |\n' "$(gf_clean_text "${DEPLOY_BACKEND:-unknown}")"
    printf '| Frontend image | %s |\n' "$(gf_clean_text "${DEPLOY_FRONTEND:-unknown}")"
    printf '| Migration | %s |\n' "$(gf_clean_text "$DEPLOY_MIGRATION")"
    printf '| API container health | %s |\n' "$(gf_clean_text "$DEPLOY_API_HEALTH")"
    printf '| Public readiness | %s |\n' "$(gf_clean_text "$DEPLOY_PUBLIC")"
    printf '| Rollback | %s |\n' "$(gf_clean_text "$DEPLOY_ROLLBACK")"
    if [ -n "$DEPLOY_ERROR" ]; then
      printf '| Failure | %s |\n' "$(gf_clean_text "$DEPLOY_ERROR")"
    fi
    if [ -n "$DEPLOY_NOTE" ]; then
      printf '\n%s\n' "$(gf_clean_text "$DEPLOY_NOTE")"
    fi
    printf '\n'
  }
}

# Append the summary to $GITHUB_STEP_SUMMARY, or print it when that is unset.
# A summary write failure never changes the deployment result.
gf_write_summary() {
  local result=$1
  if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
    gf_render_summary "$result" >>"$GITHUB_STEP_SUMMARY" 2>/dev/null || true
  else
    gf_render_summary "$result" || true
  fi
}

gf_record() {
  bash "$SCRIPT_DIR/release_record.sh" "$@"
}

# --- Outcomes ---------------------------------------------------------------

# Report a failed deployment and exit 1. Uses DEPLOY_ERROR.
deploy_fail() {
  DEPLOY_ERROR=$(gf_clean_text "$1")
  DEPLOY_FINISHED=1
  warn "Deployment failed: $DEPLOY_ERROR"
  gf_record append-history failed "$DEPLOY_ERROR" || true
  gf_write_summary failed
  exit 1
}

# Call rollback.sh with the original error and translate its exit status.
deploy_rollback() {
  local rc=0
  DEPLOY_NOTE="The database schema remains at the migrated revision; manual Alembic handling may be required. Migrations are never rolled back automatically."
  log "Starting automatic rollback."
  if [ ! -f "$SCRIPT_DIR/rollback.sh" ]; then
    DEPLOY_ROLLBACK="unavailable: rollback script not found. Use the manual recovery procedure in docs/CICD.md."
    warn "rollback.sh was not found; automatic rollback unavailable."
    return 0
  fi
  bash "$SCRIPT_DIR/rollback.sh" "$DEPLOY_BACKEND" "$DEPLOY_FRONTEND" "$DEPLOY_ERROR" || rc=$?
  case "$rc" in
    0) DEPLOY_ROLLBACK="completed: previous release restored and verified (see the rollback summary)" ;;
    3) DEPLOY_ROLLBACK="unavailable: automatic rollback unavailable (no previous release recorded)" ;;
    *) DEPLOY_ROLLBACK="failed (exit $rc): use the manual recovery procedure in docs/CICD.md" ;;
  esac
}

# Failure after the migration succeeded: record it, roll back, report, exit 1.
deploy_fail_with_rollback() {
  DEPLOY_ERROR=$(gf_clean_text "$1")
  DEPLOY_FINISHED=1
  warn "Deployment failed: $DEPLOY_ERROR"
  gf_log_tail api 40
  gf_record append-history failed "$DEPLOY_ERROR" || true
  deploy_rollback
  gf_write_summary failed
  exit 1
}

# Cleanup hook: runs on every exit. It only reports when the script ended
# without reaching a handled outcome (a die in a library function, a signal).
deploy_on_exit() {
  [ "$DEPLOY_FINISHED" -eq 1 ] && return 0
  DEPLOY_FINISHED=1
  [ "$DEPLOY_STAGE" = "init" ] && return 0
  DEPLOY_ERROR=${DEPLOY_ERROR:-"unexpected failure during stage '$DEPLOY_STAGE'; see the log above"}
  if [ "$DEPLOY_STAGE" = "rollout" ]; then
    DEPLOY_ROLLBACK="not attempted: the script stopped unexpectedly while containers were being changed"
  else
    DEPLOY_ROLLBACK="not needed: no container was changed"
  fi
  gf_record append-history failed "$(gf_clean_text "$DEPLOY_ERROR")" || true
  gf_write_summary failed
  return 0
}

# --- Verification and commit ------------------------------------------------

# Remove sha-<12> images of this application that belong to neither the release
# just deployed nor the previous one (kept for rollback). Docker lists Docker Hub
# repositories without the docker.io/ prefix, so match on the repository name and
# tag only. An image still used by a container is refused by Docker and skipped.
# Never fails the deployment.
gf_prune_old_releases() {
  local prev_tag="" repo tag removed=0
  prev_tag=$(gf_record read-previous release_tag 2>/dev/null) || prev_tag=""
  while read -r repo tag; do
    case "$repo" in
      gapfinder-api|*/gapfinder-api|gapfinder-frontend|*/gapfinder-frontend) ;;
      *) continue ;;
    esac
    [[ "$tag" =~ $GF_TAG_RE ]] || continue
    if [ "$tag" = "$DEPLOY_TAG" ] || [ "$tag" = "$prev_tag" ]; then
      continue
    fi
    if docker image rm "$repo:$tag" >/dev/null 2>&1; then
      removed=$((removed + 1))
      log "Removed old image $repo:$tag"
    fi
  done < <(docker image ls --format '{{.Repository}} {{.Tag}}' 2>/dev/null || true)
  log "Old release cleanup finished; removed $removed image(s)."
  return 0
}
# Container health, public readiness, release record, history and prune.
# Returns 1 with DEPLOY_ERROR set on the first failure. Every command is
# checked explicitly because this runs inside an `if`, where errexit is off.
deploy_verify_and_commit() {
  if ! gf_wait_api_healthy; then
    DEPLOY_ERROR="api container did not become healthy: $DEPLOY_API_HEALTH"
    return 1
  fi
  if ! gf_check_public_ready "$DEPLOY_ORIGIN"; then
    DEPLOY_ERROR="public readiness check failed: $DEPLOY_PUBLIC"
    return 1
  fi
  if ! gf_record write-current "$DEPLOY_BACKEND" "$DEPLOY_FRONTEND" "$DEPLOY_TAG"; then
    DEPLOY_ERROR="the release record could not be updated"
    return 1
  fi
  if ! gf_record append-history success "Release $DEPLOY_TAG deployed and verified"; then
    warn "Could not append the success entry to the release history."
  fi
  if ! docker image prune -f >/dev/null 2>&1; then
    warn "Pruning dangling images failed; continuing."
  fi
  gf_prune_old_releases || warn "Removing old release images failed; continuing."
  return 0
}

# --- Main -------------------------------------------------------------------

deploy_main() {
  gf_install_traps
  gf_register_cleanup deploy_on_exit

  [ "$#" -eq 3 ] || die "Usage: deploy.sh <backend_image> <frontend_image> <release_tag>"
  DEPLOY_BACKEND=$1
  DEPLOY_FRONTEND=$2
  DEPLOY_TAG=$3
  gf_require_image_pair "$DEPLOY_BACKEND" "$DEPLOY_FRONTEND" "$DEPLOY_TAG"
  # release_record.sh append-history labels entries with this release.
  RELEASE_TAG=$DEPLOY_TAG
  export RELEASE_TAG
  command -v curl >/dev/null 2>&1 || die "curl is required for the public readiness check."
  [ -f "$SCRIPT_DIR/release_record.sh" ] || die "release_record.sh is missing next to deploy.sh."
  gf_validate_settings

  # Nothing below the preflight changes a container or a release record.
  DEPLOY_STAGE="preflight"
  gf_preflight "$DEPLOY_BACKEND" "$DEPLOY_FRONTEND"
  gf_read_public_origin

  # Exact references override any defaults in the Env_File.
  gf_export_images "$DEPLOY_BACKEND" "$DEPLOY_FRONTEND"

  DEPLOY_STAGE="record-previous"
  gf_record write-previous || die "Could not record the previous release."

  DEPLOY_STAGE="rollout"
  log "Rolling out release $DEPLOY_TAG."
  local up_rc=0
  dc up -d --remove-orphans || up_rc=$?

  gf_migrate_state
  case "$DEPLOY_MIGRATE_STATE" in
    failed)
      DEPLOY_MIGRATION="failed (exit ${DEPLOY_MIGRATE_EXIT:-unknown}); rollout stopped"
      DEPLOY_ROLLBACK="not performed: a rollback cannot reverse schema changes"
      DEPLOY_NOTE="The migrate service failed, so the previous api, worker and frontend containers were preserved and no rollback was run. The database schema was not rolled back and may be partially migrated; manual Alembic handling may be required."
      gf_log_tail migrate 40
      deploy_fail "migration failed (exit ${DEPLOY_MIGRATE_EXIT:-unknown}); the rollout was stopped before the application containers were replaced"
      ;;
    ok)
      DEPLOY_MIGRATION="succeeded (exit 0)"
      ;;
    *)
      DEPLOY_MIGRATION="not confirmed"
      ;;
  esac

  if [ "$up_rc" -ne 0 ]; then
    if [ "$DEPLOY_MIGRATE_STATE" = "ok" ]; then
      DEPLOY_STAGE="post-migration"
      deploy_fail_with_rollback "docker compose up failed after the migration succeeded (exit $up_rc)"
    fi
    # The migration never ran for this release, so the application containers
    # were not replaced and there is nothing to roll back.
    DEPLOY_ROLLBACK="not needed: the application containers were not replaced"
    deploy_fail "docker compose up failed before the migration completed (exit $up_rc)"
  fi

  DEPLOY_STAGE="post-migration"
  if ! deploy_verify_and_commit; then
    deploy_fail_with_rollback "$DEPLOY_ERROR"
  fi

  DEPLOY_FINISHED=1
  DEPLOY_ERROR=""
  DEPLOY_ROLLBACK="not needed"
  log "Release $DEPLOY_TAG deployed and verified."
  gf_write_summary success
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  deploy_main "$@"
fi

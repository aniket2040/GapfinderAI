#!/usr/bin/env bash
# Automatic rollback of a failed GapFinder release on the EC2 host.
#
#   rollback.sh <backend_image> <frontend_image> <original_error_summary>
#
# The first two arguments are the images of the FAILED release (used only for
# reporting); the third is the failure summary captured by deploy.sh.
#
# Sequence:
#   1. read the previous backend/frontend references with
#      `release_record.sh read-previous`. When either is absent (first
#      deployment, incomplete or invalid record) or identical to the failed
#      release, nothing is changed and the result is
#      "automatic rollback unavailable" (exit 3);
#   2. make sure the previous images are present locally; when they are not,
#      run the preflight helper (registry login with REGISTRY_USERNAME /
#      REGISTRY_TOKEN on stdin, then docker pull of both exact references);
#   3. export the previous references and run the same Compose command as the
#      deployment with the same compose file and Env_File:
#        docker compose -f docker-compose.prod.yml --env-file .env.production \
#          up -d --remove-orphans
#      If that fails (typically because the previous image cannot run
#      `alembic upgrade head` against a database that the failed release
#      already migrated), the application services are recreated without the
#      migrate dependency: `up -d --remove-orphans --no-deps api worker frontend`;
#   4. repeat the api container health poll and the public /health/ready check
#      (same timing settings as deploy.sh);
#   5. append `rolled_back` or `rollback_failed` to the release history and
#      write a step summary with the original failure, the rollback images, the
#      rollback result and the database statement. On failure the run log also
#      holds `docker compose ps` and the recent api/migrate logs, and the
#      operator is pointed to the manual recovery procedure in docs/CICD.md.
#
# Release records: deploy.sh copies `current` to `previous` before the rollout
# and only rewrites `current` after a verified success. After a failed
# deployment `current` therefore still names the previous release, so a
# successful rollback leaves the records consistent without any write.
#
# Exit status: 0 = previous release restored and verified; 3 = automatic
# rollback unavailable (no usable previous release); 1 = rollback failed.
#
# The database is never touched: migrations are not reversed.
#
# It reuses the helpers of deploy.sh, which only runs its deployment when it is
# executed directly. Never prints Env_File contents or registry tokens.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=deploy.sh
. "$SCRIPT_DIR/deploy.sh"

readonly RB_EXIT_UNAVAILABLE=3
readonly RB_DB_STATEMENT="database schema remains at the migrated revision; manual Alembic handling may be required"
readonly RB_MANUAL_RECOVERY="Follow the manual recovery procedure in docs/CICD.md (redeploy a known-good Release_Tag; database migrations are not reversed automatically)."

RB_STAGE="init"
RB_FINISHED=0
RB_FAILED_BACKEND=""
RB_FAILED_FRONTEND=""
RB_ORIGINAL_ERROR=""
RB_PREV_BACKEND=""
RB_PREV_FRONTEND=""
RB_PREV_TAG=""
RB_RESULT="not started"
RB_ERROR=""
RB_ROLLOUT="not started"

# --- Reporting --------------------------------------------------------------

# Markdown summary on stdout: rollback status only, never Env_File values.
rb_render_summary() {
  local result=$1
  {
    printf '### GapFinder automatic rollback: %s\n\n' "$result"
    printf '| Item | Status |\n| --- | --- |\n'
    printf '| Original failure | %s |\n' "$(gf_clean_text "${RB_ORIGINAL_ERROR:-unknown}")"
    printf '| Failed release backend image | %s |\n' "$(gf_clean_text "${RB_FAILED_BACKEND:-unknown}")"
    printf '| Failed release frontend image | %s |\n' "$(gf_clean_text "${RB_FAILED_FRONTEND:-unknown}")"
    printf '| Rollback backend image | %s |\n' "$(gf_clean_text "${RB_PREV_BACKEND:-none}")"
    printf '| Rollback frontend image | %s |\n' "$(gf_clean_text "${RB_PREV_FRONTEND:-none}")"
    printf '| Rollback result | %s |\n' "$(gf_clean_text "$RB_RESULT")"
    if [ -n "$RB_ERROR" ]; then
      printf '| Rollback detail | %s |\n' "$(gf_clean_text "$RB_ERROR")"
    fi
    printf '| Compose rollout | %s |\n' "$(gf_clean_text "$RB_ROLLOUT")"
    printf '| API container health | %s |\n' "$(gf_clean_text "$DEPLOY_API_HEALTH")"
    printf '| Public readiness | %s |\n' "$(gf_clean_text "$DEPLOY_PUBLIC")"
    printf '\nDatabase: %s.\n' "$RB_DB_STATEMENT"
    if [ "$result" = "failed" ]; then
      printf '\nRollback failed. Diagnostics (container status and recent logs) are in this run'"'"'s log. %s\n' "$RB_MANUAL_RECOVERY"
    fi
    printf '\n'
  }
}

# Append the summary to $GITHUB_STEP_SUMMARY, or print it when that is unset.
# A summary write failure never changes the rollback result.
rb_write_summary() {
  local result=$1
  if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
    rb_render_summary "$result" >>"$GITHUB_STEP_SUMMARY" 2>/dev/null || true
  else
    rb_render_summary "$result" || true
  fi
}

# Container status and recent logs, left in the run for the operator.
rb_diagnostics() {
  local line
  log "Diagnostics: container status."
  dc ps -a 2>&1 |
    while IFS= read -r line; do
      printf '    | %s\n' "$line"
    done || true
  gf_log_tail api 60
  gf_log_tail migrate 20
}

# --- Outcomes ---------------------------------------------------------------

# Record and report a failed rollback (no exit). Safe to call from the EXIT
# trap. Uses RB_ERROR.
rb_finish_failed() {
  RB_FINISHED=1
  RB_RESULT="failed"
  if [ -z "$RB_ERROR" ]; then
    RB_ERROR="unexpected failure during stage $RB_STAGE; see the log above"
  fi
  RB_ERROR=$(gf_clean_text "$RB_ERROR")
  warn "Rollback failed: $RB_ERROR"
  warn "$RB_MANUAL_RECOVERY"
  case "$RB_STAGE" in
    rollout | verify) rb_diagnostics ;;
  esac
  gf_record append-history rollback_failed \
    "rollback to ${RB_PREV_TAG:-unknown} failed: $RB_ERROR" || true
  rb_write_summary failed
}

rb_fail() {
  RB_ERROR=$1
  rb_finish_failed
  exit 1
}

# No usable previous release: nothing was changed, exit 3.
rb_unavailable() {
  RB_FINISHED=1
  RB_RESULT="automatic rollback unavailable"
  RB_ERROR=$(gf_clean_text "$1")
  RB_ROLLOUT="not attempted"
  warn "automatic rollback unavailable: $RB_ERROR"
  log "No container was changed; the failed release's containers and logs are preserved."
  log "$RB_DB_STATEMENT."
  rb_write_summary unavailable
  exit "$RB_EXIT_UNAVAILABLE"
}

# Runs on every exit. Only reports when the script ended without reaching a
# handled outcome (a die in a library function, a signal).
rb_on_exit() {
  [ "$RB_FINISHED" -eq 1 ] && return 0
  [ "$RB_STAGE" = "init" ] && return 0
  rb_finish_failed
  return 0
}

# --- Steps ------------------------------------------------------------------

# Read the previous release. Exits 3 (unavailable) when it cannot be used.
rb_read_previous() {
  local rc=0
  RB_PREV_BACKEND=$(gf_record read-previous backend_image) || rc=$?
  if [ "$rc" -eq 0 ]; then
    RB_PREV_FRONTEND=$(gf_record read-previous frontend_image) || rc=$?
  fi
  case "$rc" in
    0) ;;
    3) rb_unavailable "no previous release is recorded (first deployment or no earlier successful release)" ;;
    *) rb_unavailable "the previous release record is incomplete or invalid" ;;
  esac
  if [ -z "$RB_PREV_BACKEND" ] || [ -z "$RB_PREV_FRONTEND" ]; then
    rb_unavailable "the previous backend or frontend image reference is absent"
  fi
  if [ "$RB_PREV_BACKEND" = "$RB_FAILED_BACKEND" ] && [ "$RB_PREV_FRONTEND" = "$RB_FAILED_FRONTEND" ]; then
    rb_unavailable "the previous release is identical to the failed release; there is nothing to roll back to"
  fi
  RB_PREV_TAG=$(gf_image_tag "$RB_PREV_BACKEND")
}

# Make the previous images available: local copies are reused; otherwise the
# preflight helper logs in and pulls both exact references.
rb_prepare() {
  local ref all_local=1
  gf_enter_deploy_dir
  for ref in "$RB_PREV_BACKEND" "$RB_PREV_FRONTEND"; do
    docker image inspect "$ref" >/dev/null 2>&1 || all_local=0
  done
  if [ "$all_local" -eq 1 ]; then
    log "Previous images are present locally; skipping registry login and pull."
    gf_require_image_pair "$RB_PREV_BACKEND" "$RB_PREV_FRONTEND"
    gf_check_env_file
    gf_check_docker
  else
    log "Previous images are not all present locally; running preflight (login and pull)."
    gf_preflight "$RB_PREV_BACKEND" "$RB_PREV_FRONTEND"
  fi
}

# Redeploy the previous release. Returns 1 when both attempts fail. Every
# command is checked explicitly because this runs inside an `if`.
rb_redeploy() {
  local rc=0
  log "Redeploying previous release $RB_PREV_TAG."
  dc up -d --remove-orphans || rc=$?
  if [ "$rc" -eq 0 ]; then
    RB_ROLLOUT="docker compose up -d --remove-orphans succeeded"
    return 0
  fi
  warn "docker compose up exited $rc; the previous image may not be able to migrate a database that the failed release already migrated."
  log "Retrying without the migrate dependency: application services only."
  rc=0
  dc up -d --remove-orphans --no-deps api worker frontend || rc=$?
  if [ "$rc" -eq 0 ]; then
    RB_ROLLOUT="applications only (migrate skipped): full up failed, then api, worker and frontend were recreated with --no-deps"
    return 0
  fi
  RB_ROLLOUT="failed (compose up exit $rc)"
  RB_ERROR="docker compose could not start the previous release (exit $rc)"
  return 1
}

# --- Main -------------------------------------------------------------------

rollback_main() {
  gf_install_traps
  gf_register_cleanup rb_on_exit

  [ "$#" -eq 3 ] || die "Usage: rollback.sh <backend_image> <frontend_image> <original_error_summary>"
  RB_FAILED_BACKEND=$1
  RB_FAILED_FRONTEND=$2
  RB_ORIGINAL_ERROR=$(gf_clean_text "$3")
  command -v curl >/dev/null 2>&1 || die "curl is required for the public readiness check."
  [ -f "$SCRIPT_DIR/release_record.sh" ] || die "release_record.sh is missing next to rollback.sh."
  gf_validate_settings

  rb_read_previous

  # From here on a failure is a rollback failure and is recorded as such.
  RB_STAGE="prepare"
  # release_record.sh append-history labels entries with this release.
  RELEASE_TAG=$RB_PREV_TAG
  export RELEASE_TAG
  log "Original failure: $RB_ORIGINAL_ERROR"
  log "Rolling back to previous release $RB_PREV_TAG."
  rb_prepare
  gf_read_public_origin
  gf_export_images "$RB_PREV_BACKEND" "$RB_PREV_FRONTEND"

  RB_STAGE="rollout"
  if ! rb_redeploy; then
    rb_fail "$RB_ERROR"
  fi

  RB_STAGE="verify"
  if ! gf_wait_api_healthy; then
    rb_fail "api container did not become healthy after rollback: $DEPLOY_API_HEALTH"
  fi
  if ! gf_check_public_ready "$DEPLOY_ORIGIN"; then
    rb_fail "public readiness check failed after rollback: $DEPLOY_PUBLIC"
  fi

  RB_FINISHED=1
  RB_RESULT="previous release $RB_PREV_TAG restored and verified"
  RB_ERROR=""
  gf_record append-history rolled_back \
    "rolled back to $RB_PREV_TAG after failed release $(gf_image_tag "$RB_FAILED_BACKEND")" || true
  log "Rollback complete: $RB_RESULT."
  log "$RB_DB_STATEMENT."
  rb_write_summary rolled_back
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  rollback_main "$@"
fi

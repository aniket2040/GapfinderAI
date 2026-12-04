#!/usr/bin/env bash
# Release records for the GapFinder deployment scripts.
#
# Usage:
#   release_record.sh read-current [field]
#   release_record.sh read-previous [field]
#   release_record.sh write-previous
#   release_record.sh write-current <backend_image> <frontend_image> <release_tag>
#   release_record.sh append-history <result> <message>
#
# Layout (under $GF_RELEASE_DIR, normally /opt/gapfinder/.release):
#   current/   backend_image frontend_image release_tag git_sha deployed_at
#   previous/  backend_image frontend_image release_tag git_sha deployed_at
#   history.log   append-only audit trail
# Every value is stored in its own single-line file. Files are never sourced
# or evaluated, so persisted data cannot execute.
#
# read-current / read-previous
#   Print `key=value` lines, or only the value of one field when a field name
#   is given (backend_image, frontend_image, release_tag, git_sha,
#   deployed_at). Exit status: 0 = record printed, 3 = no such release
#   recorded (for `previous` this is the first deployment), 1 = error or a
#   record that fails validation.
#
# write-previous
#   Replace `previous` with a copy of `current`, atomically. When `current`
#   does not exist (first deployment) or is not a valid record, `previous` is
#   removed so that no stale or invalid reference can be used for a rollback.
#   `latest` or any other non sha-<12> reference is never copied.
#
# write-current <backend_image> <frontend_image> <release_tag>
#   Validate and atomically replace `current`. Optional environment:
#   GIT_SHA (full 40-character commit SHA, recorded when well formed).
#
# append-history <result> <message>
#   Append one line to history.log. <result> is one of success, failed,
#   rolled_back, rollback_failed. The release is taken from RELEASE_TAG when
#   set and valid, otherwise from `current`, otherwise `none`.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib.sh
. "$SCRIPT_DIR/lib.sh"

readonly RR_EXIT_ABSENT=3
readonly RR_FIELDS="backend_image frontend_image release_tag git_sha deployed_at"
readonly RR_HISTORY_MAX=200

# Staging paths created by this process; removed on exit if still present.
RR_TMP_PATHS=()

rr_cleanup() {
  local p
  for p in "${RR_TMP_PATHS[@]}"; do
    [ -n "$p" ] && rm -rf -- "$p"
  done
  RR_TMP_PATHS=()
}

rr_usage() {
  cat >&2 <<'EOF'
Usage:
  release_record.sh read-current [field]
  release_record.sh read-previous [field]
  release_record.sh write-previous
  release_record.sh write-current <backend_image> <frontend_image> <release_tag>
  release_record.sh append-history <result> <message>
EOF
  exit 2
}

rr_ensure_root() {
  if [ ! -d "$GF_RELEASE_DIR" ]; then
    # lib.sh sets umask 077, so the directory is created with mode 700.
    mkdir -p "$GF_RELEASE_DIR" || die "Cannot create the release record directory."
  fi
}

rr_dir() {
  printf '%s/%s' "$GF_RELEASE_DIR" "$1"
}

rr_is_field() {
  local f
  for f in $RR_FIELDS; do
    [ "$f" = "${1-}" ] && return 0
  done
  return 1
}

# True when any of the three required files exists for the named record.
rr_exists() {
  local d f
  d=$(rr_dir "$1")
  for f in backend_image frontend_image release_tag; do
    [ -f "$d/$f" ] && return 0
  done
  return 1
}

# Print the first line of a field file; empty when the file is missing.
rr_field() {
  local file value=""
  file="$(rr_dir "$1")/$2"
  if [ -f "$file" ]; then
    IFS= read -r value <"$file" || [ -n "$value" ] || true
  fi
  printf '%s' "$value"
}

# Dies unless the named record is complete and valid: all three required files
# present, both references well formed, same namespace and same sha-<12> tag
# as release_tag. This is what rejects `latest`.
rr_validate() {
  local name=$1 f backend frontend tag
  for f in backend_image frontend_image release_tag; do
    [ -s "$(rr_dir "$name")/$f" ] || die "Release record '$name' is incomplete: $f is missing."
  done
  backend=$(rr_field "$name" backend_image)
  frontend=$(rr_field "$name" frontend_image)
  tag=$(rr_field "$name" release_tag)
  gf_require_image_pair "$backend" "$frontend" "$tag"
}

# Create a staging directory holding one complete record; print its path.
rr_stage() {
  local backend=$1 frontend=$2 tag=$3 git_sha=$4 deployed_at=$5 stage
  stage=$(mktemp -d "$GF_RELEASE_DIR/.stage.XXXXXX") || die "Cannot create a staging directory."
  RR_TMP_PATHS+=("$stage")
  printf '%s\n' "$backend" >"$stage/backend_image"
  printf '%s\n' "$frontend" >"$stage/frontend_image"
  printf '%s\n' "$tag" >"$stage/release_tag"
  printf '%s\n' "$git_sha" >"$stage/git_sha"
  printf '%s\n' "$deployed_at" >"$stage/deployed_at"
  printf '%s' "$stage"
}

# Replace the named record directory with a staged one. The new content is
# fully written before it is renamed into place, so a reader sees either the
# complete old record or the complete new one.
rr_install() {
  local name=$1 stage=$2 target old
  target=$(rr_dir "$name")
  old="$stage.old"
  RR_TMP_PATHS+=("$old")
  if [ -e "$target" ]; then
    mv -- "$target" "$old" || die "Cannot replace release record '$name'."
  fi
  if ! mv -- "$stage" "$target"; then
    [ -e "$old" ] && mv -- "$old" "$target"
    die "Cannot install release record '$name'."
  fi
  rm -rf -- "$old"
}

rr_remove() {
  local target
  target=$(rr_dir "$1")
  if [ -e "$target" ]; then
    mv -- "$target" "$target.removed.$$" || die "Cannot remove release record '$1'."
    RR_TMP_PATHS+=("$target.removed.$$")
    rm -rf -- "$target.removed.$$"
  fi
}

cmd_read() {
  local name=$1 field=${2-} f
  if [ -n "$field" ] && ! rr_is_field "$field"; then
    die "Unknown field '$(gf_safe "$field")'."
  fi
  if ! rr_exists "$name"; then
    exit "$RR_EXIT_ABSENT"
  fi
  rr_validate "$name"
  if [ -n "$field" ]; then
    rr_field "$name" "$field"
    printf '\n'
    return 0
  fi
  for f in $RR_FIELDS; do
    printf '%s=%s\n' "$f" "$(rr_field "$name" "$f")"
  done
}

cmd_write_previous() {
  rr_ensure_root
  if ! rr_exists current; then
    rr_remove previous
    log "No current release recorded; this deployment has no previous release."
    return 0
  fi
  # Validate in a subshell so a corrupt record is reported but does not
  # abort the rollout; the rollback is then reported as unavailable.
  if ! (rr_validate current) 2>/dev/null; then
    rr_remove previous
    warn "Current release record is invalid; no previous release recorded."
    return 0
  fi
  local stage
  stage=$(rr_stage \
    "$(rr_field current backend_image)" \
    "$(rr_field current frontend_image)" \
    "$(rr_field current release_tag)" \
    "$(rr_field current git_sha)" \
    "$(rr_field current deployed_at)")
  rr_install previous "$stage"
  log "Recorded previous release $(rr_field previous release_tag)."
}

cmd_write_current() {
  [ $# -eq 3 ] || rr_usage
  local backend=$1 frontend=$2 tag=$3 git_sha=unknown stage
  gf_require_image_pair "$backend" "$frontend" "$tag"
  if [[ ${GIT_SHA:-} =~ ^[0-9a-f]{40}$ ]]; then
    git_sha=$GIT_SHA
  fi
  rr_ensure_root
  stage=$(rr_stage "$backend" "$frontend" "$tag" "$git_sha" "$(gf_ts)")
  rr_install current "$stage"
  log "Recorded current release $tag."
}

cmd_append_history() {
  [ $# -eq 2 ] || rr_usage
  local result=$1 message=$2 tag=none
  case "$result" in
    success | failed | rolled_back | rollback_failed) ;;
    *) die "Invalid history result '$(gf_safe "$result")'." ;;
  esac
  if [ -n "${RELEASE_TAG:-}" ] && gf_is_release_tag "$RELEASE_TAG"; then
    tag=$RELEASE_TAG
  elif rr_exists current && (rr_validate current) 2>/dev/null; then
    tag=$(rr_field current release_tag)
  fi
  # Single printable line, bounded length.
  message=${message//[^[:print:]]/?}
  message=${message:0:RR_HISTORY_MAX}
  rr_ensure_root
  # One printf in append mode: existing history is never truncated.
  printf '%s release=%s result=%s message=%s\n' "$(gf_ts)" "$tag" "$result" "$message" \
    >>"$GF_RELEASE_DIR/history.log"
}

main() {
  gf_install_traps
  gf_register_cleanup rr_cleanup

  local cmd=${1-}
  [ $# -gt 0 ] && shift
  case "$cmd" in
    read-current)
      [ $# -le 1 ] || rr_usage
      cmd_read current "$@"
      ;;
    read-previous)
      [ $# -le 1 ] || rr_usage
      cmd_read previous "$@"
      ;;
    write-previous)
      [ $# -eq 0 ] || rr_usage
      cmd_write_previous
      ;;
    write-current) cmd_write_current "$@" ;;
    append-history) cmd_append_history "$@" ;;
    *) rr_usage ;;
  esac
}

main "$@"

#!/usr/bin/env bash
# Restore the production database (and uploads) from a backup made by backup.sh.
#
#   scripts/restore.sh [options] BACKUP.dump
#
# Options:
#   --yes                skip the confirmation prompt (needed when not on a terminal)
#   --uploads FILE       uploads archive to restore (default: the .uploads.tar.gz
#                        stored next to the dump, if there is one)
#   --no-uploads         restore the database only
#   --no-safety-backup   do not back up the current data first (not recommended)
#   --no-start           leave the api and worker stopped afterwards
#
# THIS REPLACES THE CURRENT DATA. The database is dropped and recreated, and the
# uploads volume is emptied before the archive is unpacked. Steps:
#   1. verify the dump (checksum if a .sha256 file exists, then a readability check)
#   2. take a safety backup of the current state (prefix "gapfinder-prerestore")
#   3. stop api and worker
#   4. drop and recreate the database, then pg_restore the dump
#   5. replace the uploads volume contents (if an archive is being restored)
#   6. start the stack again; the migrate job brings an older schema up to date
#
# If step 4 fails the database is left empty. Run the script again with the same
# dump, or with the safety backup that step 2 printed.

# shellcheck source=scripts/lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

DUMP=""
UPLOADS_FILE=""
RESTORE_UPLOADS=1
SAFETY_BACKUP=1
START_AFTER=1
ASSUME_YES=0

usage() { sed -n '2,/^$/{s/^# \{0,1\}//;p}' "${BASH_SOURCE[0]}"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --yes|-y)           ASSUME_YES=1 ;;
    --uploads)          UPLOADS_FILE="${2:?--uploads needs a file}"; shift ;;
    --no-uploads)       RESTORE_UPLOADS=0 ;;
    --no-safety-backup) SAFETY_BACKUP=0 ;;
    --no-start)         START_AFTER=0 ;;
    -h|--help)          usage; exit 0 ;;
    -*)                 usage >&2; die "unknown option: $1" ;;
    *)                  [[ -z "$DUMP" ]] || die "only one backup file can be given"; DUMP="$1" ;;
  esac
  shift
done
export ASSUME_YES

[[ -n "$DUMP" ]] || { usage >&2; die "no backup file given"; }
[[ -f "$DUMP" ]] || die "backup file not found: $DUMP"

preflight

# Verify that FILE matches the checksum stored next to it (if there is one).
verify_checksum() {
  local file="$1" sum_file="$1.sha256" expected actual
  if [[ ! -f "$sum_file" ]]; then
    warn "no checksum file for $(basename "$file"); skipping the integrity check"
    return 0
  fi
  expected="$(cut -d' ' -f1 "$sum_file")"
  actual="$(sha256_of "$file")"
  [[ "$expected" == "$actual" ]] || die "checksum mismatch for $file (the file is damaged or was modified)"
}

log "Verifying $DUMP"
verify_checksum "$DUMP"

# Decide about uploads.
if [[ "$RESTORE_UPLOADS" == "1" ]]; then
  if [[ "$(env_value STORAGE_BACKEND local)" != "local" ]]; then
    [[ -z "$UPLOADS_FILE" ]] || die "--uploads only applies when STORAGE_BACKEND=local"
    RESTORE_UPLOADS=0
  elif [[ -z "$UPLOADS_FILE" && -f "${DUMP%.dump}.uploads.tar.gz" ]]; then
    UPLOADS_FILE="${DUMP%.dump}.uploads.tar.gz"
  fi
fi
if [[ "$RESTORE_UPLOADS" == "1" && -n "$UPLOADS_FILE" ]]; then
  [[ -f "$UPLOADS_FILE" ]] || die "uploads archive not found: $UPLOADS_FILE"
  verify_checksum "$UPLOADS_FILE"
  tar -tzf "$UPLOADS_FILE" >/dev/null || die "uploads archive is corrupt: $UPLOADS_FILE"
else
  UPLOADS_FILE=""
fi

ensure_postgres

compose exec -T postgres pg_restore --list <"$DUMP" >/dev/null \
  || die "$DUMP is not a readable pg_dump custom-format archive"

log "About to REPLACE the current data with:"
log "  database: $DUMP"
log "  uploads : ${UPLOADS_FILE:-(not restored)}"
confirm "This permanently overwrites the live database." || die "aborted"

# --- safety backup ----------------------------------------------------------
if [[ "$SAFETY_BACKUP" == "1" ]]; then
  SAFETY_ARGS=(--prefix gapfinder-prerestore --keep-days 0)
  [[ -n "$UPLOADS_FILE" ]] || SAFETY_ARGS+=(--db-only)
  log "Taking a safety backup of the current state first"
  SAFETY_DUMP="$("$SCRIPT_DIR/backup.sh" "${SAFETY_ARGS[@]}")" || die "safety backup failed; nothing was changed"
  log "Safety backup: $SAFETY_DUMP"
else
  warn "skipping the safety backup (--no-safety-backup)"
  SAFETY_DUMP="(none)"
fi

# --- restore ----------------------------------------------------------------
log "Stopping api and worker"
compose stop api worker >&2

on_failure() {
  log "ERROR: restore failed. The database may be empty or incomplete."
  log "Safety backup of the previous state: $SAFETY_DUMP"
  log "Fix the problem and run this script again with the same (or the safety) backup."
}
trap on_failure ERR

log "Recreating the database"
# The identifier is quoted by psql (:"db"), so unusual database names are safe.
printf '%s\n' \
  'DROP DATABASE IF EXISTS :"db" WITH (FORCE);' \
  'CREATE DATABASE :"db";' \
  | compose exec -T postgres sh -c \
      'exec psql -U "$POSTGRES_USER" -d postgres -v ON_ERROR_STOP=1 -v db="$POSTGRES_DB"' >&2

log "Restoring the database from $DUMP"
compose exec -T postgres sh -c \
  'exec pg_restore -U "$POSTGRES_USER" -d "$POSTGRES_DB" --no-owner --no-privileges --exit-on-error --single-transaction' \
  <"$DUMP" >&2

if [[ -n "$UPLOADS_FILE" ]]; then
  log "Replacing uploads with $UPLOADS_FILE"
  compose run --rm --no-deps -T --entrypoint sh api -c \
    'find /app/storage/uploads -mindepth 1 -delete && tar -C /app/storage/uploads -xzf -' \
    <"$UPLOADS_FILE" >&2
fi
trap - ERR

# --- start again ------------------------------------------------------------
if [[ "$START_AFTER" == "1" ]]; then
  log "Starting the stack (the migrate job applies any newer migrations)"
  compose up -d >&2
else
  log "Leaving api and worker stopped (--no-start). Start them with:"
  log "  docker compose -f $COMPOSE_FILE --env-file $ENV_FILE up -d"
fi

log "Restore complete."

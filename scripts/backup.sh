#!/usr/bin/env bash
# Back up the production database and uploaded files.
#
#   scripts/backup.sh [--db-only] [--prefix NAME] [--keep-days N]
#
# Writes to $BACKUP_DIR (default ./backups, mode 700), one set per run:
#   gapfinder-<UTC timestamp>.dump                  pg_dump custom format (compressed)
#   gapfinder-<UTC timestamp>.dump.sha256           checksum of the dump
#   gapfinder-<UTC timestamp>.uploads.tar.gz        uploads volume (STORAGE_BACKEND=local only)
#   gapfinder-<UTC timestamp>.uploads.tar.gz.sha256
#
# The path of the .dump file is printed on stdout; progress goes to stderr.
# Each file is written under a temporary name, checked, then renamed, so a
# failed run never leaves something that looks like a good backup.
#
# --keep-days N   delete backups older than N days afterwards
#                 (default: $BACKUP_RETENTION_DAYS or 14; 0 keeps everything)
#
# Not backed up: Redis (cache, queue and rate-limit counters only) and the
# model cache volume (downloaded again on demand). With STORAGE_BACKEND=s3 or
# minio the uploads live in the bucket; use the bucket's own versioning or
# replication for those.
#
# Example crontab (daily at 02:30):
#   30 2 * * * cd /opt/gapfinder && scripts/backup.sh >>/var/log/gapfinder-backup.log 2>&1

# shellcheck source=scripts/lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

DB_ONLY=0
PREFIX="gapfinder"
KEEP_DAYS="${BACKUP_RETENTION_DAYS:-14}"

usage() { sed -n '2,/^$/{s/^# \{0,1\}//;p}' "${BASH_SOURCE[0]}"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --db-only)   DB_ONLY=1 ;;
    --prefix)    PREFIX="${2:?--prefix needs a value}"; shift ;;
    --keep-days) KEEP_DAYS="${2:?--keep-days needs a value}"; shift ;;
    -h|--help)   usage; exit 0 ;;
    *)           usage >&2; die "unknown option: $1" ;;
  esac
  shift
done

[[ "$PREFIX" =~ ^[A-Za-z0-9._-]+$ ]] || die "--prefix may only contain letters, digits, '.', '_' and '-'"
[[ "$KEEP_DAYS" =~ ^[0-9]+$ ]] || die "--keep-days must be a whole number"

preflight

# Backups hold every user's data: keep them private to the current user.
umask 077
mkdir -p "$BACKUP_DIR"
chmod 700 "$BACKUP_DIR" 2>/dev/null || true

compose exec -T postgres sh -c 'pg_isready -q -U "$POSTGRES_USER" -d "$POSTGRES_DB"' \
  || die "postgres is not running or not ready (start it with: docker compose -f $COMPOSE_FILE --env-file $ENV_FILE up -d postgres)"

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
BASE="$BACKUP_DIR/${PREFIX}-${STAMP}"
DUMP="$BASE.dump"
UPLOADS="$BASE.uploads.tar.gz"

PARTIALS=("$DUMP.partial" "$UPLOADS.partial")
trap 'rm -f "${PARTIALS[@]}"' EXIT

# --- database ---------------------------------------------------------------
log "Dumping database to $DUMP"
# Credentials and database name come from the postgres container's own
# environment; the local socket needs no password.
compose exec -T postgres sh -c \
  'exec pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" --format=custom --no-owner' \
  >"$DUMP.partial" || die "pg_dump failed"

# A readable table of contents proves the archive is complete.
compose exec -T postgres pg_restore --list <"$DUMP.partial" >/dev/null \
  || die "the new dump cannot be read back; it was discarded"
[[ -s "$DUMP.partial" ]] || die "the new dump is empty"

mv "$DUMP.partial" "$DUMP"
printf '%s  %s\n' "$(sha256_of "$DUMP")" "$(basename "$DUMP")" >"$DUMP.sha256"
log "Database backup done ($(wc -c <"$DUMP" | tr -d ' ') bytes)"

# --- uploaded files ---------------------------------------------------------
if [[ "$DB_ONLY" == "1" ]]; then
  log "Skipping uploads (--db-only)"
elif [[ "$(env_value STORAGE_BACKEND local)" != "local" ]]; then
  log "Skipping uploads: STORAGE_BACKEND is not 'local' (files live in the object store)"
else
  log "Archiving uploads to $UPLOADS"
  # One-off container from the app image with the uploads volume mounted.
  compose run --rm --no-deps -T --entrypoint tar api \
    -C /app/storage/uploads -czf - . >"$UPLOADS.partial" \
    || die "could not archive the uploads volume"
  tar -tzf "$UPLOADS.partial" >/dev/null || die "the uploads archive is corrupt; it was discarded"
  mv "$UPLOADS.partial" "$UPLOADS"
  printf '%s  %s\n' "$(sha256_of "$UPLOADS")" "$(basename "$UPLOADS")" >"$UPLOADS.sha256"
  log "Uploads backup done ($(wc -c <"$UPLOADS" | tr -d ' ') bytes)"
fi

# --- retention --------------------------------------------------------------
if [[ "$KEEP_DAYS" -gt 0 ]]; then
  log "Removing backups older than $KEEP_DAYS days from $BACKUP_DIR"
  find "$BACKUP_DIR" -maxdepth 1 -type f -mtime "+$KEEP_DAYS" \
    \( -name 'gapfinder*.dump' -o -name 'gapfinder*.dump.sha256' \
       -o -name 'gapfinder*.uploads.tar.gz' -o -name 'gapfinder*.uploads.tar.gz.sha256' \) \
    -print -delete >&2
fi

printf '%s\n' "$DUMP"

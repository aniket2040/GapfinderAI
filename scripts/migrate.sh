#!/usr/bin/env bash
# Run Alembic database migrations against the production stack.
#
#   scripts/migrate.sh [options] [COMMAND]
#
# Commands:
#   upgrade [REV]     apply migrations up to REV (default: head)
#   current           show the revision the database is at
#   history           list all migrations
#   downgrade REV     revert to REV, e.g. -1 or 0004. Can destroy data, so it asks
#                     for confirmation and always takes a backup first.
#
# Options:
#   --backup          take a database backup before upgrading
#   --no-backup       with downgrade: skip the automatic backup (not recommended)
#   --yes             do not ask for confirmation (needed when not on a terminal)
#
# With no command the script runs "upgrade head". It starts postgres if needed
# and runs Alembic in a one-off container of the "migrate" service from
# docker-compose.prod.yml, so it uses the same image and DATABASE_URL as the API.
# `docker compose up` already applies pending migrations automatically; use this
# script to migrate by hand (for example before rolling out a new image, or to
# revert one).
#
# Examples:
#   scripts/migrate.sh --backup upgrade
#   scripts/migrate.sh current
#   scripts/migrate.sh downgrade -1

# shellcheck source=scripts/lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

BACKUP_FIRST=0
NO_BACKUP=0
ASSUME_YES=0
COMMAND=""
REVISION=""

usage() { sed -n '2,/^$/{s/^# \{0,1\}//;p}' "${BASH_SOURCE[0]}"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backup)    BACKUP_FIRST=1 ;;
    --no-backup) NO_BACKUP=1 ;;
    --yes|-y)    ASSUME_YES=1 ;;
    -h|--help)   usage; exit 0 ;;
    upgrade|current|history|downgrade)
      [[ -z "$COMMAND" ]] || die "only one command can be given"
      COMMAND="$1"
      # An optional revision follows (it may start with "-", e.g. -1).
      if [[ $# -gt 1 && ( "$2" != -* || "$2" =~ ^-[0-9]+$ ) ]]; then REVISION="$2"; shift; fi
      ;;
    *)           usage >&2; die "unknown argument: $1" ;;
  esac
  shift
done
export ASSUME_YES

COMMAND="${COMMAND:-upgrade}"
if [[ -n "$REVISION" && ! "$REVISION" =~ ^[A-Za-z0-9_@+:.-]+$ ]]; then
  die "invalid revision: $REVISION"
fi
[[ "$COMMAND" != "downgrade" || -n "$REVISION" ]] || die "downgrade needs a target revision (for example -1)"
[[ "$COMMAND" == "upgrade" || "$COMMAND" == "downgrade" || -z "$REVISION" ]] \
  || die "'$COMMAND' does not take a revision"

preflight
ensure_postgres

# alembic ARGS... in a one-off container (-T: works without a terminal, e.g. in CI).
alembic() {
  compose run --rm --no-deps -T migrate alembic "$@"
}

backup_first() {
  log "Backing up the database before changing the schema"
  "$SCRIPT_DIR/backup.sh" --db-only --prefix gapfinder-premigrate --keep-days 0 >&2 \
    || die "backup failed; the schema was not changed"
}

case "$COMMAND" in
  upgrade)
    [[ "$BACKUP_FIRST" == "0" ]] || backup_first
    log "Current revision:"
    alembic current
    log "Upgrading to ${REVISION:-head}"
    alembic upgrade "${REVISION:-head}"
    log "Revision after upgrade:"
    alembic current
    ;;
  current)
    alembic current
    ;;
  history)
    alembic history --verbose
    ;;
  downgrade)
    log "Downgrading can drop tables and columns, and the data in them."
    confirm "Revert the schema to '$REVISION'?" || die "aborted"
    if [[ "$NO_BACKUP" == "1" ]]; then
      warn "skipping the backup (--no-backup)"
    else
      backup_first
    fi
    alembic downgrade "$REVISION"
    log "Revision after downgrade:"
    alembic current
    ;;
esac

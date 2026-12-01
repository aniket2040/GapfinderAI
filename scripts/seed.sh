#!/usr/bin/env bash
# Insert seed data into the production database.
#
#   scripts/seed.sh [--profile admin|demo] [--allow-demo-in-production]
#
# Profiles:
#   admin   (default) create the first administrator account.
#             SEED_ADMIN_EMAIL      required
#             SEED_ADMIN_PASSWORD   required (8 to 72 bytes); prompted for on a
#                                   terminal when unset
#             SEED_ADMIN_NAME       optional display name
#   demo    create a demo teacher, two students, a class and a topic tree.
#             SEED_DEMO_PASSWORD    required; prompted for on a terminal when unset
#           Refused in production unless --allow-demo-in-production is given,
#           because all demo accounts share one password.
#
# Credentials are read from the environment and passed to a one-off container
# of the "migrate" service; they are not written to disk or to the logs. Set
# them for one command rather than exporting them:
#   SEED_ADMIN_EMAIL=admin@school.org scripts/seed.sh
#
# The script is idempotent: accounts that already exist are left as they are,
# so a password changed since the first run is never overwritten.
# The database must already be migrated (docker compose up, or scripts/migrate.sh).

# shellcheck source=scripts/lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

PROFILE="admin"
EXTRA_ARGS=()

usage() { sed -n '2,/^$/{s/^# \{0,1\}//;p}' "${BASH_SOURCE[0]}"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)
      PROFILE="${2:?--profile needs a value}"; shift ;;
    --allow-demo-in-production)
      EXTRA_ARGS+=("$1") ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      usage >&2; die "unknown argument: $1" ;;
  esac
  shift
done

case "$PROFILE" in
  admin) VARS=(SEED_ADMIN_EMAIL SEED_ADMIN_PASSWORD SEED_ADMIN_NAME); PASSWORD_VAR=SEED_ADMIN_PASSWORD ;;
  demo)  VARS=(SEED_DEMO_PASSWORD); PASSWORD_VAR=SEED_DEMO_PASSWORD ;;
  *)     die "unknown profile: $PROFILE (use admin or demo)" ;;
esac

if [[ "$PROFILE" == "admin" && -z "${SEED_ADMIN_EMAIL:-}" ]]; then
  [[ -t 0 ]] || die "SEED_ADMIN_EMAIL is not set"
  read -r -p "Admin email: " SEED_ADMIN_EMAIL
  export SEED_ADMIN_EMAIL
fi
if [[ -z "${!PASSWORD_VAR:-}" ]]; then
  [[ -t 0 ]] || die "$PASSWORD_VAR is not set"
  read -r -s -p "Password for the seed account(s): " "$PASSWORD_VAR"
  echo >&2
  export "$PASSWORD_VAR"
fi

# Forward only the variables that are set ("-e NAME" copies the value from this shell).
ENV_ARGS=()
for name in "${VARS[@]}"; do
  [[ -z "${!name:-}" ]] || ENV_ARGS+=(-e "$name")
done

preflight
ensure_postgres

log "Seeding ($PROFILE profile)"
compose run --rm --no-deps -T ${ENV_ARGS[@]+"${ENV_ARGS[@]}"} migrate \
  python -m backend.database.seed --profile "$PROFILE" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

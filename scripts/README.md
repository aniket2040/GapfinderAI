# Deployment scripts

Bash scripts for the production stack in `docker-compose.prod.yml`. Run them
from a Linux or macOS host (or WSL) that has Docker with the `compose` plugin.
They find the repository root themselves, so the working directory does not
matter. Settings come from `.env.production` (see `.env.production.example`).

| Script | Purpose |
| --- | --- |
| `migrate.sh` | Run Alembic: `upgrade` (default), `current`, `history`, `downgrade REV` |
| `seed.sh` | Create the first admin account, or demo data for development |
| `backup.sh` | Dump the database and archive the uploads volume into `./backups` |
| `restore.sh` | Replace the database and uploads from a backup |

Each script prints its options with `--help`. If a script is not executable
after checkout, run `chmod +x scripts/*.sh` once (or call it as `bash scripts/NAME.sh`).

Environment overrides: `COMPOSE_FILE` (default `docker-compose.prod.yml`),
`ENV_FILE` (default `.env.production`), `BACKUP_DIR` (default `./backups`),
`BACKUP_RETENTION_DAYS` (default 14, 0 keeps everything).

## First deployment

```bash
cp .env.production.example .env.production      # fill in the secrets
docker compose -f docker-compose.prod.yml --env-file .env.production up -d
# `up` already ran the migrate job. Create the first administrator:
SEED_ADMIN_EMAIL=admin@school.org scripts/seed.sh   # prompts for the password
```

## Updating

Normal releases are deployed by the GitHub Actions workflow (see `docs/CICD.md`).
For a manual update, point `GAPFINDER_IMAGE` and `GAPFINDER_FRONTEND_IMAGE` in
`.env.production` at published `sha-<12>` images first (the compose file has no
`build:` blocks):

```bash
docker compose -f docker-compose.prod.yml --env-file .env.production pull api frontend
scripts/migrate.sh --backup upgrade                 # backup, then migrate
docker compose -f docker-compose.prod.yml --env-file .env.production up -d
```

## Backup and restore

```bash
scripts/backup.sh                                   # database + uploads
scripts/backup.sh --db-only --keep-days 30
scripts/restore.sh backups/gapfinder-20250101T023000Z.dump
```

* A backup is a `.dump` file (PostgreSQL custom format) plus, when
  `STORAGE_BACKEND=local`, a `.uploads.tar.gz`, each with a `.sha256` file.
  Files are created with mode 600 in a mode 700 directory. They contain user
  data, so keep them off the repository (`backups/` is git-ignored and
  docker-ignored) and copy them to storage outside the server.
* `restore.sh` drops and recreates the database. It first takes a safety
  backup of the current state (`gapfinder-prerestore-*`) and asks for
  confirmation (`--yes` to skip).
* Redis is not backed up. It holds only cache, queue and rate-limit data.
* With `STORAGE_BACKEND=s3`/`minio` the uploaded files are not covered; use
  the bucket's versioning or replication.
* Run `backup.sh` from cron and test a restore on a spare machine from time to
  time. Example: `30 2 * * * cd /opt/gapfinder && scripts/backup.sh >>/var/log/gapfinder-backup.log 2>&1`

## Seed data

`backend/database/seed.py` (run by `seed.sh`) is idempotent and has no default
credentials. The `demo` profile is refused when `ENVIRONMENT=production`
unless `--allow-demo-in-production` is passed.

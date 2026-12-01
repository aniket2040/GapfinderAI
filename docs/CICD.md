# CI/CD pipeline

GitHub Actions workflows live in `.github/workflows/`.

| Workflow | Trigger | What it does |
| --- | --- | --- |
| `ci.yml` | push to any branch, pull requests | flake8 (blocking on real errors, style report-only), pytest against PostgreSQL + pgvector, frontend type check / vitest / build, Docker image build and smoke test |
| `security.yml` | push/PR to `main`, `master`, `develop`, weekly, manual | pip-audit, npm audit, Bandit, CodeQL (Python, JS/TS), gitleaks, Trivy image scan |
| `deploy.yml` | CI success on `main`, tag `v*`, manual | builds and pushes `ghcr.io/<owner>/<repo>:sha-<12>` (and `:<tag>`), deploys over SSH |

Dependabot (`.github/dependabot.yml`) opens weekly update PRs for pip, npm, Docker and Actions.

## Deployment flow

- `main` (after CI passes) deploys to **staging** automatically.
- A `v*` tag deploys to **production**. Tag only commits that already passed CI on `main`; tag pushes do not re-run CI.
- A manual run can deploy any ref to either environment.

The deploy job copies `docker-compose.prod.yml` to the server, logs in to GHCR with the job token, runs `docker compose pull` and `up -d` (the `migrate` service applies Alembic migrations first), then waits for the API health check. If the check fails, it restores the previously deployed image. Database migrations are not reverted by this rollback.

Application secrets stay in `.env.production` on the server. The workflow never reads or sends them.

## GitHub configuration

Create the environments `staging` and `production` (Settings > Environments). Set these per environment:

| Kind | Name | Purpose |
| --- | --- | --- |
| Secret | `DEPLOY_HOST` | server host or IP |
| Secret | `DEPLOY_USER` | SSH user, member of the `docker` group |
| Secret | `DEPLOY_SSH_KEY` | private key of a deploy-only key pair |
| Secret | `DEPLOY_KNOWN_HOSTS` | `ssh-keyscan -t ed25519 <host>` output, verified once by a person |
| Variable | `DEPLOY_PATH` | directory holding `.env.production` (default `/opt/gapfinder`) |
| Variable | `HEALTH_URL` | optional public URL, e.g. `https://api.example.com/health/ready` |

Add "Required reviewers" to `production` so each release needs approval. Without `DEPLOY_HOST` the workflow still publishes the image and skips the deployment.

Repository variable `SECURITY_AUDIT_BLOCKING=true` makes pip-audit, npm audit and Trivy fail the build. Until it is set they only report, because the pinned versions in `requirements.txt` have not had an upgrade pass. Bandit (high severity and confidence) and gitleaks always block.

CodeQL and Trivy upload results to the Security tab, which needs code scanning (free for public repositories).

## Server preparation

1. Install Docker with the compose plugin.
2. Create `DEPLOY_PATH`, then `cp .env.production.example .env.production` there and fill in the secrets.
3. Add the deploy public key to the SSH user's `authorized_keys`.

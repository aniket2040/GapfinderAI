# CI/CD setup and operations runbook

This runbook covers the CI/CD pipeline and the one-time AWS and GitHub setup for the single-EC2 production deployment. It replaces the earlier SSH/GHCR-only instructions: there is no staging environment, no `v*` tag deployment, no SSH access from GitHub, and no Caddy.

Contents: [Workflows](#workflows) · [Architecture](#architecture) · [Release identity and registry](#release-identity-and-registry) · [Deployment behavior](#deployment-behavior) · [Setup](#setup) · [Verify a deployment](#verify-a-deployment) · [Operations](#operations) · [Retire the old SSH deployment](#retire-the-old-ssh-deployment) · [Security workflow settings](#security-workflow-settings)

## Workflows

GitHub Actions workflows live in `.github/workflows/`.

| Workflow | Trigger | What it does |
| --- | --- | --- |
| `ci.yml` (`CI`) | push to any branch, pull requests, manual | flake8 (blocking on real errors, style report-only), pytest against PostgreSQL 16 + pgvector, frontend type check / vitest / build, backend image smoke test, and a `deployment-config` job (actionlint, shellcheck, deployment script tests, Compose and Nginx syntax checks, frontend image build, secret-leak check of image layers) |
| `deploy.yml` (`Deploy`) | CI succeeded for a push to `main`, or manual (`workflow_dispatch`) | builds and pushes the images, then deploys them on the EC2 self-hosted runner |
| `security.yml` | push/PR to `main`, `master`, `develop`, weekly, manual | pip-audit, npm audit, Bandit, CodeQL (Python, JS/TS), gitleaks, Trivy image scan |

Dependabot (`.github/dependabot.yml`) opens weekly update PRs for pip, npm, Docker and Actions.

## Architecture

```mermaid
flowchart LR
    Push[push to main] --> CI[CI on GitHub-hosted runner]
    CI -->|success| Plan[plan]
    Manual[workflow_dispatch] --> Plan
    Plan --> Build[build-and-push: new Git ref]
    Plan --> Verify[verify-release: existing sha-12 tag]
    Build --> Reg[(Docker Hub or GHCR)]
    Verify --> Reg
    Build --> Deploy
    Verify --> Deploy
    Plan -.-> Watchdog[runner-watchdog]
    subgraph EC2[EC2 host]
        Deploy[deploy job on self-hosted runner] --> Compose[docker compose up -d]
        Nginx[Nginx :80/:443] --> API[api 127.0.0.1:8000]
        Nginx --> FE[frontend 127.0.0.1:8080]
        Compose --> API
        Compose --> FE
    end
    Reg -->|pull exact images| Deploy
```

- GitHub-hosted runners run CI, build and push images, and verify images. Only the `deploy` job (named `Deploy to production`) runs on the EC2 self-hosted runner, which needs outbound internet only. No inbound SSH from GitHub is needed.
- Host Nginx is the only public entry point (ports 80 and 443). It proxies `/api/*`, `/health` and `/health/*` to the API on `127.0.0.1:8000`, and everything else to the frontend container on `127.0.0.1:8080`. Both ports are bound to loopback by Compose. PostgreSQL and Redis publish no ports.
- `docker-compose.prod.yml` runs `postgres` (pgvector), `redis`, a one-shot `migrate` service (`alembic upgrade head`), `api`, `worker` and `frontend`. `api` and `worker` start only after `migrate` completes successfully. `frontend` waits for a healthy `api`. Data lives in the named volumes `postgres_data`, `redis_data`, `uploads_data` and `model_cache`, which survive deployments and reboots.
- The host never builds images. It pulls the exact backend and frontend images chosen by the workflow.

### Host layout

| Path | Purpose |
| --- | --- |
| `/opt/gapfinder/` | Deployment directory (override with `DEPLOY_PATH`). Owned by `gapfinder-runner`. |
| `/opt/gapfinder/.env.production` | Env_File: application secrets and host settings. Mode `600`. Created by hand, never by the pipeline. |
| `/opt/gapfinder/docker-compose.prod.yml`, `scripts/` | Copied from the deployed commit by every deployment. |
| `/opt/gapfinder/.release/` | Release records: `current/`, `previous/` and `history.log` (see [Rollback](#rollback)). |
| `/opt/gapfinder/.docker/` | Docker credentials written by the deployment's registry login. Mode `700`. |
| `/opt/actions-runner/` | GitHub Actions runner files. |

## Release identity and registry

- Every build is tagged `sha-<12>`: `sha-` plus the first 12 lowercase hex characters of the commit SHA. This is the Release_Tag. The deployment uses only these tags, so the host runs exactly the commit that built the images.
- `latest` is also pushed for both images, but only when the built commit is the current tip of `main`. `latest` is never deployed, and the workflow rejects it as a manual input.
- Images (the same tag on both):
  - `<IMAGE_NAMESPACE>/gapfinder-api:sha-<12>`, built from the root `Dockerfile` (`runtime` target). It is used by `api`, `worker` and `migrate`.
  - `<IMAGE_NAMESPACE>/gapfinder-frontend:sha-<12>`, built from `frontend/Dockerfile` with `VITE_API_BASE_URL` set to the `PUBLIC_ORIGIN` variable. The public origin is baked into the frontend image, so changing `PUBLIC_ORIGIN` requires a new build.
- PostgreSQL and Redis use the pinned upstream images `pgvector/pgvector:pg16` and `redis:7-alpine`.

**Registry choice.** The workflow supports Docker Hub and GitHub Container Registry (GHCR). Pick one and set the `IMAGE_NAMESPACE` variable. No workflow edit is needed. The namespace must be lowercase and start with an explicit registry host.

| Registry | `IMAGE_NAMESPACE` | `REGISTRY_USERNAME` | `REGISTRY_TOKEN` |
| --- | --- | --- | --- |
| Docker Hub | `docker.io/<user-or-org>` | Docker Hub username | Docker Hub access token with read and write permission |
| GHCR | `ghcr.io/<owner>` | GitHub username | personal access token (classic) with `read:packages` and `write:packages` |

The same credentials push from GitHub-hosted runners and pull on the EC2 host. Private repositories/packages work, because the host logs in before pulling.

## Deployment behavior

### Triggers

| Trigger | Result |
| --- | --- |
| Push to `main` and the `CI` run succeeds | Automatic deployment of that exact commit (`workflow_run` `head_sha`). No approval step. |
| CI fails, or the push is to another branch, a fork, or a pull request | No deployment. |
| Manual run with an empty `ref` | Builds and deploys the ref the run was started from. |
| Manual run with a branch, tag or commit SHA in `ref` | Builds that commit and deploys it. |
| Manual run with a Release_Tag (`sha-<12>`) in `ref` | Builds nothing. `verify-release` checks that both image manifests exist, then the same images are deployed. |

The EC2 runner never receives pull request or fork code: the `deploy` job runs only for CI success on a push to `main` of this repository, or for a manual dispatch.

### Pipeline steps

1. **plan** validates the trigger and the input, resolves one exact commit and the image names.
2. **build-and-push** (Git ref) or **verify-release** (Release_Tag) runs on a GitHub-hosted runner. A build or push failure, or a missing image, fails the run before the EC2 job can start, so the host is untouched.
3. **deploy** on the EC2 runner:
   1. Copies `docker-compose.prod.yml` and `deploy/scripts/` into the deployment directory.
   2. `preflight.sh` requires `.env.production` to exist, be readable, and have mode `600`, requires Docker and Compose, logs in to the registry (token on stdin), and pulls both exact images. A failure here changes nothing.
   3. `deploy.sh` copies the current release record to `previous`, then runs `docker compose -f docker-compose.prod.yml --env-file .env.production up -d --remove-orphans` with the exact image references.
   4. Checks the `migrate` result, then waits for the `api` container to be `healthy` (every 5 s, up to 300 s).
   5. Requests `<PUBLIC_ORIGIN>/health/ready` (value from `.env.production`) through Nginx with a 10 s timeout and requires HTTP 200. It retries up to 10 times, 6 s apart.
   6. On success, writes the `current` release record, prunes dangling images and writes the run summary. The deployment counts as successful only after all checks pass.

The run summary lists release tag, images, migration result, container and public health, and rollback status. It contains no values from `.env.production`. Deployments also appear in the repository's `production` environment history.

### Serialization

The `deploy` job uses the concurrency group `gapfinder-production` with `cancel-in-progress: false`, so a running rollout is never interrupted and two rollouts never overlap. GitHub keeps only one running and one pending run per group. If a third deployment arrives while one is running and one is pending, the older pending run's `deploy` job is cancelled and the newest takes its place. The skipped run's images are still built and published. Because every `main` deployment uses the latest commit, this normally loses nothing. If a cancelled run was a manual deployment you still need, run it again.

### Runner watchdog

If the EC2 runner is stopped or offline, a queued deploy job would otherwise wait for a very long time. The `runner-watchdog` job (on a GitHub-hosted runner, no secrets) polls the `Deploy to production` job every 30 s. It treats `in_progress` and `completed` as accepted. Time spent queued behind another run's active deployment does not count. After 15 minutes without acceptance, the watchdog cancels the entire workflow run (GitHub has no per-job cancel), writes an explanation to the run summary, and fails. The deployment job then never starts, so containers and release records are unchanged.

Do not add required reviewers to the `production` environment. A job waiting for approval is not accepted by a runner, so the watchdog would cancel the run after 15 minutes.

### Rollback

Release records are plain files under `/opt/gapfinder/.release/`. `current` holds the last verified release and `previous` the one before it, each with `backend_image`, `frontend_image`, `release_tag`, `git_sha` and `deployed_at`. `history.log` appends one line per deployment, failure or rollback. `current` is replaced only after a deployment passes all health checks.

| Failure | Behavior |
| --- | --- |
| Preflight, registry login or image pull fails | Nothing changed. No rollback needed. |
| `migrate` exits non-zero | The rollout stops. The previous `api`, `worker` and `frontend` containers keep running. **No automatic rollback**, because a rollback cannot reverse the schema. The summary says the schema may be partially migrated. |
| `docker compose up` fails after a successful migration, the `api` container is not healthy within 300 s, or `/health/ready` is not HTTP 200 after the retries | Automatic rollback to `previous`. |

Automatic rollback (`rollback.sh`):

1. Reads `previous`. If no previous release exists (first deployment), nothing is changed, the failure logs are kept, and the summary reports `automatic rollback unavailable`.
2. Redeploys the previous images with the same Compose file and Env_File (reusing local images, or logging in and pulling if absent).
3. If that `up` fails, typically because the older image cannot run `alembic upgrade head` against a database the failed release already migrated, it retries with `up -d --remove-orphans --no-deps api worker frontend`, which skips `migrate`.
4. Repeats the container health and public readiness checks, appends `rolled_back` or `rollback_failed` to `history.log`, and reports the original failure and the rollback result.
5. The run is marked failed even when the rollback succeeds. `current` keeps pointing at the restored release.

> **Database migrations are never reversed automatically.** After any rollback the database stays at the migrated revision. If the newer migration is not backward compatible with the older code, handle Alembic manually (see [Manual rollback](#manual-rollback-of-a-release)).

If the rollback itself fails, diagnostics (`docker compose ps -a` and recent `api`/`migrate` logs) are left in the run log. Use [Manual rollback](#manual-rollback-of-a-release).

## Setup

Do these steps once, in order. Choose a Public_Origin first:

- **IP-only test:** `http://<elastic-ip>`. Nginx serves HTTP on port 80 with no redirect. No DNS or certificate is needed.
- **Domain with HTTPS (production):** `https://app.example.com`. Nginx redirects HTTP to HTTPS, except `/health` and `/health/*`, and serves a Let's Encrypt certificate.

The deployment's public readiness check runs on the EC2 host itself against `PUBLIC_ORIGIN`. For an HTTPS origin, the DNS name must resolve to the host and the certificate must already be valid before the first deployment, or the check fails.

### 1. Launch the EC2 instance

| Parameter | Value |
| --- | --- |
| AMI | Ubuntu Server LTS, x86_64 (the runner is registered with the `x64` label). The Nginx site files target Ubuntu 24.04. |
| Instance type | `t3.medium` (2 vCPU, 4 GiB) recommended. This is sizing guidance, not a measured limit. `t3.small` can work with the 2 GB swap that the bootstrap adds, but it is tight with PostgreSQL, Redis, the API, the worker and (if used) local embedding models. Lower `WEB_CONCURRENCY` and `CELERY_CONCURRENCY` on small sizes. |
| Root volume | 30 GiB gp3 recommended. It holds images, the PostgreSQL, Redis and upload volumes, and the model cache. |
| Key pair | An EC2 key pair for operator SSH access only. The pipeline does not use SSH. |
| IAM / AWS keys | None required. Do not put long-lived AWS access keys on the host. |

**Security group** (inbound):

| Port | Source |
| --- | --- |
| TCP 80 | `0.0.0.0/0` (and `::/0` if you use IPv6). Needed for HTTP and for Let's Encrypt validation. |
| TCP 443 | `0.0.0.0/0` (and `::/0` if you use IPv6) |
| TCP 22 | Operator-controlled IP addresses only (for example `203.0.113.7/32`). Never `0.0.0.0/0`. |

Leave outbound open (default). The runner and image pulls need outbound HTTPS. Do not open 5432, 6379, 8000 or 8080.

### 2. Elastic IP and DNS

1. In EC2 > Elastic IPs, allocate an address and associate it with the instance. This keeps the address across stop/start.
2. For HTTPS, create a DNS `A` record for the Public_Origin host (for example `app.example.com`) pointing to the Elastic IP. Wait until `dig +short app.example.com` returns that address.

### 3. Bootstrap the host

SSH to the instance as the sudo-capable `ubuntu` user and get the repository files onto it (clone the repository, or copy the `deploy/` directory and `.env.production.example`, for example with `scp -r`).

Create a runner registration token in GitHub: **Settings > Actions > Runners > New self-hosted runner** (Linux, x64). The page shows a token that expires after a short time (about an hour). Do not store it anywhere.

Run the bootstrap script from the repository root as a normal user (not root):

```bash
bash deploy/bootstrap-ec2.sh
```

In a terminal it prompts for the repository URL (`https://github.com/OWNER/REPO`) and the token (input hidden). To run it non-interactively, supply them for that one invocation:

```bash
RUNNER_URL=https://github.com/OWNER/REPO RUNNER_TOKEN=<short-lived-token> bash deploy/bootstrap-ec2.sh
```

Optional variables: `RUNNER_NAME` (default `gapfinder-ec2`), `RUNNER_VERSION` (default: latest release), `DEPLOY_PATH` (default `/opt/gapfinder`; set the matching `DEPLOY_PATH` repository variable if you change it). The script can be re-run safely, for example to register the runner later.

It does the following:

- Installs Docker Engine with the Compose plugin and enables it.
- Creates a 2 GB swap file at `/swapfile` (persisted in `/etc/fstab`) if the host has no swap.
- Creates the `gapfinder-runner` service account (no login shell), adds it to the `docker` group, and creates `/opt/gapfinder` with `.release/` and `.docker/` (modes 750, 700, 700), owned by that account. **Docker group membership is root-equivalent on the host.** Anyone who can run workflow code on this runner controls the host.
- Installs and enables Nginx, Certbot and the Certbot Nginx plugin (the `certbot.timer` renews certificates).
- Downloads the Actions runner to `/opt/actions-runner`, registers it with the custom label `gapfinder-deploy` (GitHub adds `self-hosted`, `linux` and `x64`), installs it as a systemd service running as `gapfinder-runner`, and adds a `Restart=always` drop-in so systemd restarts it after a failure. The token is passed only through the environment of `config.sh` and is never written to disk.

Verify the runner:

```bash
sudo systemctl status "$(sudo cat /opt/actions-runner/.service)"   # active (running), enabled
```

In **Settings > Actions > Runners** the runner shows as **Idle** with the labels `self-hosted`, `Linux`, `X64` and `gapfinder-deploy`.

> **Protect the runner.** Keep branch protection on `main`, limit write access, and never add `pull_request` or `pull_request_target` triggers to a job that uses this runner. For a public repository, also require approval for fork pull request workflows (Settings > Actions > General).

### 4. Create the Env_File

The Env_File holds production secrets and stays on the host. It is mode `600` and owned by `gapfinder-runner`.

```bash
sudo install -m 600 -o gapfinder-runner -g gapfinder-runner .env.production.example /opt/gapfinder/.env.production
sudo -u gapfinder-runner nano /opt/gapfinder/.env.production
```

Generate values (URL-safe hex, 64 and 128 characters) and paste them into the file:

```bash
openssl rand -hex 32    # POSTGRES_PASSWORD
openssl rand -hex 32    # REDIS_PASSWORD
openssl rand -hex 64    # SECRET_KEY
```

`POSTGRES_PASSWORD` and `REDIS_PASSWORD` are embedded in connection URLs, so they must be URL-safe. Hex output is. Do not use characters such as `@ : / ? # %`. Generate `SECRET_KEY` once and keep it, because changing it invalidates all issued tokens.

Then set:

| Variable | Value |
| --- | --- |
| `PUBLIC_ORIGIN` | The chosen origin, no trailing slash or path. Must equal the GitHub variable of the same name. |
| `CORS_ALLOWED_ORIGINS` | Must include `PUBLIC_ORIGIN` exactly. |
| `LLM_PROVIDER`, `LLM_MODEL`, `GEMINI_API_KEY` or `OPENAI_API_KEY` | The credentials for the provider you use. |
| `EMBEDDING_*`, `VECTOR_DB_TYPE`, `STORAGE_BACKEND`, `S3_*` | Review the defaults in the example file. `EMBEDDING_DIMENSION` must match the migrated pgvector column. |

Keep `API_BIND` and `FRONTEND_BIND` at `127.0.0.1` and `FORWARDED_ALLOW_IPS=172.28.0.1` (the fixed Compose network gateway that Nginx reaches the API through). Keep `HTTPS_REDIRECT_ENABLED=false`, since Nginx owns redirects. The `GAPFINDER_IMAGE` and `GAPFINDER_FRONTEND_IMAGE` entries are placeholders that every deployment overrides. Never use `latest`.

**Never put registry credentials, runner registration tokens, SSH keys or GitHub tokens in this file.**

### 5. Install Nginx and TLS

The site files are in `deploy/nginx/`. Run these from the repository root on the host.

Shared snippets (both variants):

```bash
sudo install -m 644 deploy/nginx/security-headers.conf /etc/nginx/snippets/gapfinder-security-headers.conf
sudo install -m 644 deploy/nginx/proxy-headers.conf    /etc/nginx/snippets/gapfinder-proxy-headers.conf
sudo rm -f /etc/nginx/sites-enabled/default
```

**Option A: IP-only HTTP test origin**

```bash
sudo install -m 644 deploy/nginx/gapfinder-http.conf /etc/nginx/sites-available/gapfinder
sudo ln -sf /etc/nginx/sites-available/gapfinder /etc/nginx/sites-enabled/gapfinder
sudo nginx -t && sudo systemctl reload nginx
```

**Option B: domain with HTTPS** (replace `your.domain.tld`)

1. Install the HTTP site with the domain as `server_name`, so Certbot can find it:

   ```bash
   sudo install -m 644 deploy/nginx/gapfinder-http.conf /etc/nginx/sites-available/gapfinder
   sudo sed -i 's/server_name _;/server_name your.domain.tld;/' /etc/nginx/sites-available/gapfinder
   sudo ln -sf /etc/nginx/sites-available/gapfinder /etc/nginx/sites-enabled/gapfinder
   sudo nginx -t && sudo systemctl reload nginx
   ```

2. Issue the certificate (DNS must already resolve, and port 80 must be reachable):

   ```bash
   sudo certbot certonly --nginx -d your.domain.tld
   ```

3. Install the renewal hook and the HTTPS site:

   ```bash
   sudo install -m 755 deploy/nginx/reload-after-renew.sh /etc/letsencrypt/renewal-hooks/deploy/reload-after-renew.sh
   sudo install -m 644 deploy/nginx/gapfinder-https.conf /etc/nginx/sites-available/gapfinder
   sudo sed -i 's/app\.example\.com/your.domain.tld/g' /etc/nginx/sites-available/gapfinder
   sudo nginx -t && sudo systemctl reload nginx
   ```

4. Check automatic renewal:

   ```bash
   sudo certbot renew --dry-run
   systemctl list-timers certbot.timer
   ```

   The deploy hook runs `nginx -t` and then `systemctl reload nginx` after each real renewal, so the new certificate is served. If renewal fails, check DNS, that port 80 is reachable, and `/var/log/letsencrypt/letsencrypt.log`. The existing certificate keeps being served meanwhile.

Until the first deployment completes, Nginx returns 502 for application paths. That is expected.

### 6. Configure GitHub

Open **Settings > Secrets and variables > Actions** in the repository. Use repository-level values, not `production` environment values. The plan, build and verify jobs do not use the environment, so they would not see environment-scoped secrets or variables.

| Kind | Name | Value |
| --- | --- | --- |
| Secret | `REGISTRY_USERNAME` | Registry user (see [the table above](#release-identity-and-registry)) |
| Secret | `REGISTRY_TOKEN` | Registry access token |
| Variable | `IMAGE_NAMESPACE` | `docker.io/<user-or-org>` or `ghcr.io/<owner>`, lowercase |
| Variable | `PUBLIC_ORIGIN` | Same value as in `.env.production`, for example `https://app.example.com`. Used for the frontend build, the `production` environment URL and the health check. |
| Variable | `DEPLOY_PATH` | Optional. Defaults to `/opt/gapfinder`. |

Then:

1. **Environment.** Create the environment `production` (Settings > Environments). It records deployment history and the public URL. Do not add required reviewers: `main` deploys automatically, and a pending approval would trip the watchdog.
2. **Registry.** For Docker Hub, create an access token (read and write). For GHCR, create a classic personal access token with `read:packages` and `write:packages`. The `gapfinder-api` and `gapfinder-frontend` repositories or packages are created on the first push.
3. **Notifications.** The run summary is the canonical deployment report. Each maintainer can get email or web alerts for failed runs under their personal **Settings > Notifications > System > Actions**, and by watching the repository. No webhook or other notification secret is required. If you later add a chat webhook, store it as a GitHub secret, never in `.env.production`.

## Verify a deployment

1. **Run a manual deployment.** In **Actions > Deploy > Run workflow**, leave `ref` empty (or enter a branch or commit) and run it. Watch the jobs `Plan`, `Build and push images`, `Deploy to production`, and `Runner queue watchdog` (it should finish green as soon as the runner accepts the job). Check the run summary and the repository's **Environments > production** deployment history.
2. **Inspect the stack on the host.** The Env_File is readable only by the service account, so run Compose as that user. This helper keeps the commands short:

   ```bash
   dcp() { sudo -u gapfinder-runner bash -c 'cd /opt/gapfinder && docker compose -f docker-compose.prod.yml --env-file .env.production "$@"' _ "$@"; }
   dcp ps -a
   ```

   Expect `postgres`, `redis`, `api` and `frontend` as `running (healthy)`, `worker` as `running`, and `migrate` as `Exited (0)`.

3. **Query health through Nginx** (use your `PUBLIC_ORIGIN`):

   ```bash
   curl -i https://app.example.com/health          # 200: API process is up
   curl -i https://app.example.com/health/ready    # 200: database and Redis are reachable; 503 means a dependency is down
   curl -I https://app.example.com/                # 200: frontend
   ```

   In IP-only mode, use `http://<elastic-ip>`. With HTTPS, `curl -I http://app.example.com/` should return 301 to HTTPS, while `http://app.example.com/health` and `/health/ready` still answer 200 without a redirect.

4. **Check the release record:** `sudo cat /opt/gapfinder/.release/current/release_tag` should match the run's release tag, and `sudo tail /opt/gapfinder/.release/history.log` should end with `result=success`.
5. **Test the automatic path.** Merge a small change to `main` and confirm that CI success starts a deployment. Then redeploy an earlier `sha-<12>` (see [Manual rollback](#manual-rollback-of-a-release)) and confirm the build is skipped.

## Operations

### Inspect logs

```bash
# Define dcp as in "Verify a deployment"
dcp ps -a
dcp logs --tail 200 api
dcp logs --tail 200 worker
dcp logs --tail 200 migrate                         # migration output of the last run
sudo journalctl -u nginx --since "1 hour ago"
sudo tail -n 100 /var/log/nginx/error.log
sudo journalctl -u "$(sudo cat /opt/actions-runner/.service)" --since "1 hour ago"   # runner service
sudo tail -n 50 /opt/gapfinder/.release/history.log  # deployment audit trail
```

Container logs rotate at 10 MB x 5 files per service. Each deployment run's own log and summary are in the Actions tab. They show only the last lines of `api` and `migrate` on failure.

### Manual rollback of a release

Use this to return to a known-good release, or when the automatic rollback failed or was unavailable.

1. Find the release tag: `sudo cat /opt/gapfinder/.release/previous/release_tag`, `sudo tail /opt/gapfinder/.release/history.log`, or the earlier run summaries. Only a `sha-<12>` tag whose images still exist in the registry can be deployed.
2. Go to **Actions > Deploy > Run workflow** and enter that tag (for example `sha-0123456789ab`) in `ref`. The workflow verifies both images, skips the build, and runs the normal deployment with all health checks and the automatic rollback. The release records move to the selected release.
3. **Database migrations are not reversed.** The selected release's `migrate` step runs `alembic upgrade head`, and an older image may not recognize a newer database revision. If that step fails, the rollout stops and the running containers stay as they were. Choose one of:
   - Redeploy a release whose code is compatible with the current schema (usually the newest one with a fix).
   - Roll the schema back by hand first. Take a backup, and run the downgrade with the image that contains the newer migration:

     ```bash
     dcp exec -T postgres sh -c 'pg_dump -U "$POSTGRES_USER" "$POSTGRES_DB"' > ~/gapfinder-backup.sql
     sudo -u gapfinder-runner env \
       GAPFINDER_IMAGE=<ns>/gapfinder-api:sha-<12 of the newer release> \
       GAPFINDER_FRONTEND_IMAGE=<ns>/gapfinder-frontend:sha-<12 of the newer release> \
       bash -c 'cd /opt/gapfinder && docker compose -f docker-compose.prod.yml --env-file .env.production run --rm migrate alembic downgrade <revision>'
     ```

     Use `alembic current` and `alembic history` in the same way to find the revision. A downgrade can drop data, so read the migration first. The newer release's images must still be on the host or be pullable.
   - As a last resort, start only the application containers of the older release without migrating, as the automatic rollback does:

     ```bash
     sudo -u gapfinder-runner env \
       GAPFINDER_IMAGE=<ns>/gapfinder-api:sha-<12> \
       GAPFINDER_FRONTEND_IMAGE=<ns>/gapfinder-frontend:sha-<12> \
       bash -c 'cd /opt/gapfinder && docker compose -f docker-compose.prod.yml --env-file .env.production up -d --remove-orphans --no-deps api worker frontend'
     ```

     The images must already be on the host (`docker image ls`) or be pulled after a registry login. This does not update the release records. Run the `Deploy` workflow for the same tag afterwards once the schema is compatible, so the records and checks catch up.

After any manual recovery, repeat the [verification steps](#verify-a-deployment).

### Replace a failed runner

Symptoms: the runner is Offline in Settings > Actions > Runners, or the watchdog cancelled a run after 15 minutes.

1. Try to recover the service first: `sudo systemctl restart "$(sudo cat /opt/actions-runner/.service)"`, then read the runner log in `/opt/actions-runner/_diag/`.
2. To replace the runner (reinstall, new host, or a corrupted registration):
   1. **Remove the stale registration.** In Settings > Actions > Runners, open the offline runner's menu and choose **Remove runner**. If the old host is still reachable, first stop and uninstall the service there: `cd /opt/actions-runner && sudo ./svc.sh stop && sudo ./svc.sh uninstall`.
   2. **Register the replacement.** Generate a new registration token (Settings > Actions > Runners > New self-hosted runner). On a new host, repeat [Bootstrap the host](#3-bootstrap-the-host) (and the Env_File and Nginx steps). On the existing host, after removing the service, delete the local registration files (`sudo rm -f /opt/actions-runner/.runner /opt/actions-runner/.credentials /opt/actions-runner/.credentials_rsaparams /opt/actions-runner/.service`), then re-run `deploy/bootstrap-ec2.sh` with the new token. The script registers with `--replace`, so a leftover registration with the same `RUNNER_NAME` is taken over.
   3. Confirm the runner is Idle with all four labels, then re-run the cancelled deployment (**Re-run all jobs**, or a new manual dispatch).
3. A new host needs its own `.env.production` and Nginx setup. Data in the old host's Docker volumes does not move with the runner. Restore from a backup if you are replacing the whole host.

### Common failures

| Symptom | Likely cause and fix |
| --- | --- |
| `Deployment not planned` or `Deployment not started` error | `IMAGE_NAMESPACE` is unset, uppercase, or lacks a registry host. A manual `ref` is `latest` or a malformed `sha-` tag. |
| `Image build not started` | A secret or `PUBLIC_ORIGIN` variable is missing, or `PUBLIC_ORIGIN` contains a path or trailing slash. |
| `Release image not found` | The Release_Tag was never published to this registry/namespace, or the credentials cannot read it. |
| Deploy job never starts, then the run is cancelled after 15 min | The runner is offline or lacks a label. See [Replace a failed runner](#replace-a-failed-runner). |
| Preflight: `.env.production is missing` / `must have mode 600` | Create the file as in step 4, or run `sudo chmod 600 /opt/gapfinder/.env.production`. |
| Preflight: registry login or pull fails | Wrong or expired `REGISTRY_TOKEN`, wrong `REGISTRY_USERNAME`, or the token lacks pull permission. |
| `migration failed` | See the `migrate` log. The old application containers are still running. Fix the migration and redeploy. |
| Public readiness fails while `api` is healthy | Nginx not running or not configured, DNS not pointing at the host, an invalid certificate, or `PUBLIC_ORIGIN` in `.env.production` wrong. Check with `curl -v <PUBLIC_ORIGIN>/health/ready` from the host. A 503 means the API reports a dependency down. |
| Browser CORS errors | `CORS_ALLOWED_ORIGINS` does not match the origin exactly, or the frontend was built with an old `PUBLIC_ORIGIN`. Fix both and deploy a new build. |

## Retire the old SSH deployment

The workflow no longer uses `DEPLOY_HOST`, `DEPLOY_USER`, `DEPLOY_SSH_KEY`, `DEPLOY_KNOWN_HOSTS`, `HEALTH_URL`, or the `staging` environment. After the first deployment through the EC2 runner works:

1. Delete the secrets `DEPLOY_HOST`, `DEPLOY_USER`, `DEPLOY_SSH_KEY` and `DEPLOY_KNOWN_HOSTS` from Settings > Secrets and variables > Actions and from every environment that has them.
2. Delete the variables `HEALTH_URL` and any environment-scoped `DEPLOY_PATH`. Delete the `staging` environment.
3. Remove the old deploy public key from `authorized_keys` on any server that had it, and delete the old private key.
4. Stop and remove any previous Caddy container and its `caddy_data` and `caddy_config` volumes if they exist on the host. Host Nginx now owns ports 80 and 443.
5. Existing `v*` Git tags no longer trigger anything. Images previously published as `ghcr.io/<owner>/<repo>` are no longer used and can be deleted.

## Security workflow settings

Repository variable `SECURITY_AUDIT_BLOCKING=true` makes pip-audit, npm audit and Trivy fail the build. Until it is set they only report, because the pinned versions in `requirements.txt` have not had an upgrade pass. Bandit (high severity and confidence) and gitleaks always block.

CodeQL and Trivy upload results to the Security tab, which needs code scanning (free for public repositories).

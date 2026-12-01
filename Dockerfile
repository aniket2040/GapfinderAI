# syntax=docker/dockerfile:1.7
#
# GapFinder AI backend image (FastAPI API, Celery worker and migrations).
#
# Multi-stage build:
#   builder  compiles/installs the Python dependencies into /opt/venv
#            (build tools stay in this stage and are not shipped)
#   runtime  python:3.11-slim + the virtualenv + application code,
#            running as an unprivileged user
#
# Build:   docker build -t gapfinder-api .
# Run API: docker run --env-file .env.production -p 8000:8000 gapfinder-api
# Worker:  docker run --env-file .env.production gapfinder-api \
#              celery -A backend.workers.celery_app worker -l info -Q default,documents,quiz,analysis,plans
#
# No secrets are baked into the image: configuration comes from environment
# variables at run time (see .env.production.example).

ARG PYTHON_VERSION=3.11

# --------------------------------------------------------------------------- #
# Stage 1: builder
# --------------------------------------------------------------------------- #
FROM python:${PYTHON_VERSION}-slim AS builder

# CPU-only PyTorch wheels are far smaller than the default CUDA build that
# sentence-transformers would otherwise pull in. Set to an empty string to use
# the default index (e.g. for GPU hosts).
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /build

# Only requirements.txt is copied here, so this layer is cached until the
# dependency list changes.
COPY requirements.txt .
RUN if [ -n "$TORCH_INDEX_URL" ]; then \
        pip install torch --index-url "$TORCH_INDEX_URL"; \
    fi \
    && pip install -r requirements.txt

# --------------------------------------------------------------------------- #
# Stage 2: runtime
# --------------------------------------------------------------------------- #
FROM python:${PYTHON_VERSION}-slim AS runtime

LABEL org.opencontainers.image.title="GapFinder AI backend" \
      org.opencontainers.image.description="FastAPI API and Celery worker for GapFinder AI"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    # Model downloads (cross-encoder re-ranker, local embeddings) go to a
    # directory the unprivileged user owns; mount a volume here to keep them.
    HF_HOME=/app/.cache/huggingface \
    UPLOAD_DIRECTORY=/app/storage/uploads \
    # uvicorn reads WEB_CONCURRENCY as its default worker count.
    WEB_CONCURRENCY=4 \
    PORT=8000

# Shared libraries needed by opencv-python (OCR for scanned PDFs).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --system --gid 1000 appuser \
    && useradd --system --uid 1000 --gid appuser --home-dir /app --shell /usr/sbin/nologin appuser

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv

# Application code (see .dockerignore for what is excluded).
COPY --chown=appuser:appuser backend ./backend
COPY --chown=appuser:appuser alembic ./alembic
COPY --chown=appuser:appuser alembic.ini ./alembic.ini

RUN mkdir -p /app/storage/uploads /app/.cache/huggingface \
    && chown -R appuser:appuser /app/storage /app/.cache

USER appuser

EXPOSE 8000

# Liveness only (GET /health never touches a dependency). Uses the Python
# standard library so the image needs no curl.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT', '8000'), timeout=4)"]

# Shell form so $PORT is expanded; exec makes uvicorn PID 1 and lets it
# receive SIGTERM for graceful shutdown. Worker count comes from WEB_CONCURRENCY.
# X-Forwarded-* headers are only trusted from FORWARDED_ALLOW_IPS (uvicorn
# default: 127.0.0.1); set it to the reverse proxy / load balancer address.
CMD exec uvicorn backend.main:app --host 0.0.0.0 --port "${PORT}"

"""Health check endpoints (Requirement 10.8).

``GET /health`` (liveness) says the process is up. It never touches a
dependency, so it stays cheap and cannot fail because of one.

``GET /health/ready`` (readiness) checks the services the API needs:

* ``database``: ``SELECT 1`` on PostgreSQL. Required.
* ``redis``: ``PING``. Redis only backs the result cache, which degrades
  gracefully, so an outage is reported as ``degraded`` and readiness stays
  200, unless ``HEALTH_REDIS_REQUIRED`` is set. ``disabled`` when
  ``CACHE_ENABLED`` is false or no Redis URL is configured.
* ``vector_db``: with ``VECTOR_DB_TYPE=pgvector``, the ``vector`` extension is
  installed and the ``embeddings`` table can be queried. Required. Other store
  types have no check yet and are reported as ``skipped``.

The checks run concurrently, each with its own timeout
(``HEALTH_CHECK_TIMEOUT_SECONDS``). The response is 200 when no required
check failed and 503 otherwise. Shared circuit breaker states
(``backend.core.resilience``) are listed too; a breaker that is not closed
makes the overall status ``degraded``.

Responses hold only fixed status words, latencies and breaker states. They
never include connection strings, host names or exception messages (those go
to the log as exception type names only), see Requirement 10.7.

Both endpoints need no token. They are exempt from rate limiting and the HTTPS
redirect through ``RATE_LIMIT_EXEMPT_PATHS`` / ``HTTPS_REDIRECT_EXEMPT_PATHS``.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, Optional

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from sqlalchemy import text

from backend.core.config import Settings, settings as default_settings
from backend.core.logging import get_logger
from backend.core.resilience import circuit_breaker_states
from backend.database.base import DatabaseManager

logger = get_logger(__name__)

router = APIRouter(tags=["system"])

# Component statuses
OK = "ok"
DOWN = "down"
DEGRADED = "degraded"
DISABLED = "disabled"
SKIPPED = "skipped"

# Overall statuses
READY = "ready"
NOT_READY = "not_ready"

# Fixed reasons for a failed check (never the exception text).
REASON_TIMEOUT = "timeout"
REASON_UNREACHABLE = "unreachable"
REASON_EXTENSION_MISSING = "extension_missing"
REASON_TABLE_UNAVAILABLE = "table_unavailable"

_NO_CACHE_HEADERS = {"Cache-Control": "no-store"}


class CheckFailed(Exception):
    """A dependency check failed for a known reason (see the ``REASON_*`` values)."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass
class CheckResult:
    """Outcome of one dependency check."""

    status: str
    required: bool = True
    latency_ms: Optional[float] = None
    reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        body: Dict[str, Any] = {"status": self.status, "required": self.required}
        if self.latency_ms is not None:
            body["latency_ms"] = self.latency_ms
        if self.reason is not None:
            body["reason"] = self.reason
        return body


# --------------------------------------------------------------------------- #
# Individual probes. Each returns normally when the dependency is healthy and
# raises otherwise; ``run_check`` turns that into a ``CheckResult``.
# --------------------------------------------------------------------------- #


async def probe_database() -> None:
    """``SELECT 1`` on the application database."""
    session = await DatabaseManager.get_session()
    try:
        await session.execute(text("SELECT 1"))
    finally:
        await session.close()


async def probe_redis(url: str, timeout: float) -> None:
    """``PING`` Redis over a fresh connection.

    A separate client is used (not the cache's) because the cache stops calling
    Redis for a while after a failure and would report stale state.
    """
    from redis import asyncio as redis_asyncio

    client = redis_asyncio.from_url(
        url, socket_connect_timeout=timeout, socket_timeout=timeout
    )
    try:
        await client.ping()
    finally:
        try:
            await client.aclose()
        except AttributeError:  # older redis-py
            await client.close()


async def probe_pgvector() -> None:
    """The ``vector`` extension is installed and ``embeddings`` can be queried."""
    session = await DatabaseManager.get_session()
    try:
        found = (
            await session.execute(
                text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
            )
        ).first()
        if found is None:
            raise CheckFailed(REASON_EXTENSION_MISSING)
        try:
            await session.execute(text("SELECT 1 FROM embeddings LIMIT 1"))
        except Exception as exc:
            logger.warning(
                "Readiness: embeddings table is not queryable (%s)", type(exc).__name__
            )
            raise CheckFailed(REASON_TABLE_UNAVAILABLE) from exc
    finally:
        await session.close()


# --------------------------------------------------------------------------- #
# Check runner
# --------------------------------------------------------------------------- #


async def run_check(
    name: str,
    probe: Callable[[], Awaitable[None]],
    *,
    timeout: float,
    required: bool = True,
) -> CheckResult:
    """Run ``probe`` with a timeout; never raises.

    A failed check is ``down`` when required and ``degraded`` when not.
    """
    started = time.perf_counter()
    failed = DOWN if required else DEGRADED
    try:
        await asyncio.wait_for(probe(), timeout)
    except asyncio.TimeoutError:
        logger.warning("Readiness: %s check timed out after %.1fs", name, timeout)
        reason = REASON_TIMEOUT
    except CheckFailed as exc:
        logger.warning("Readiness: %s check failed (%s)", name, exc.reason)
        reason = exc.reason
    except Exception as exc:
        logger.warning("Readiness: %s check failed (%s)", name, type(exc).__name__)
        reason = REASON_UNREACHABLE
    else:
        return CheckResult(OK, required, _elapsed_ms(started))
    return CheckResult(failed, required, _elapsed_ms(started), reason)


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


def _redis_url(cfg: Settings) -> Optional[str]:
    if not cfg.CACHE_ENABLED:
        return None
    return (cfg.CACHE_REDIS_URL or cfg.REDIS_URL or "").strip() or None


async def check_database(cfg: Settings) -> CheckResult:
    return await run_check(
        "database", probe_database, timeout=cfg.HEALTH_CHECK_TIMEOUT_SECONDS
    )


async def check_redis(cfg: Settings) -> CheckResult:
    url = _redis_url(cfg)
    if url is None:
        return CheckResult(DISABLED, required=False)
    timeout = cfg.HEALTH_CHECK_TIMEOUT_SECONDS
    return await run_check(
        "redis",
        lambda: probe_redis(url, timeout),
        timeout=timeout,
        required=cfg.HEALTH_REDIS_REQUIRED,
    )


async def check_vector_db(cfg: Settings) -> CheckResult:
    if cfg.VECTOR_DB_TYPE != "pgvector":
        return CheckResult(SKIPPED, required=False)
    return await run_check(
        "vector_db", probe_pgvector, timeout=cfg.HEALTH_CHECK_TIMEOUT_SECONDS
    )


def overall_status(checks: Dict[str, CheckResult], breakers: Dict[str, Any]) -> str:
    """``not_ready`` if a required check failed, ``degraded`` if anything else is
    unhealthy, otherwise ``ready``."""
    if any(c.required and c.status == DOWN for c in checks.values()):
        return NOT_READY
    if any(c.status == DEGRADED for c in checks.values()):
        return DEGRADED
    if any(b.get("state") != "closed" for b in breakers.values()):
        return DEGRADED
    return READY


async def collect_readiness(cfg: Settings) -> Dict[str, Any]:
    """Run all checks concurrently and build the readiness payload."""
    results = await asyncio.gather(
        check_database(cfg), check_redis(cfg), check_vector_db(cfg)
    )
    checks = dict(zip(("database", "redis", "vector_db"), results))
    breakers = {
        name: {
            "state": snap["state"],
            "consecutive_failures": snap["consecutive_failures"],
        }
        for name, snap in circuit_breaker_states().items()
    }
    return {
        "status": overall_status(checks, breakers),
        "version": cfg.API_VERSION,
        "checks": {name: result.to_dict() for name, result in checks.items()},
        "circuit_breakers": breakers,
    }


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #


@router.get(
    "/health",
    summary="Health check",
    responses={
        200: {
            "description": "The service is running",
            "content": {
                "application/json": {
                    "example": {"status": "healthy", "version": "1.0.0"}
                }
            },
        }
    },
)
async def health_check() -> Dict[str, str]:
    """Report that the service is running (liveness).

    Needs no token and is not rate limited. It does not check any dependency;
    use `GET /health/ready` for that.
    """
    return {"status": "healthy", "version": default_settings.API_VERSION}


_READY_EXAMPLE = {
    "status": "ready",
    "version": "1.0.0",
    "checks": {
        "database": {"status": "ok", "required": True, "latency_ms": 2.1},
        "redis": {"status": "ok", "required": False, "latency_ms": 0.8},
        "vector_db": {"status": "ok", "required": True, "latency_ms": 3.4},
    },
    "circuit_breakers": {},
}


@router.get(
    "/health/ready",
    summary="Readiness check",
    responses={
        200: {
            "description": (
                "Ready: every required dependency works. `status` is `degraded` "
                "when an optional one (Redis) is down or a circuit breaker is open."
            ),
            "content": {"application/json": {"example": _READY_EXAMPLE}},
        },
        503: {
            "description": "Not ready: a required dependency (database, vector DB) failed",
            "content": {
                "application/json": {
                    "example": {
                        **_READY_EXAMPLE,
                        "status": "not_ready",
                        "checks": {
                            **_READY_EXAMPLE["checks"],
                            "database": {
                                "status": "down",
                                "required": True,
                                "latency_ms": 2000.3,
                                "reason": "timeout",
                            },
                        },
                    }
                }
            },
        },
    },
)
async def readiness_check() -> JSONResponse:
    """Check the database, Redis and the vector database (readiness).

    The checks run concurrently with a short timeout each. Needs no token and
    is not rate limited. The body lists each component's status and latency and
    the circuit breaker states, never connection details or error messages.
    """
    payload = await collect_readiness(default_settings)
    status_code = 503 if payload["status"] == NOT_READY else 200
    return JSONResponse(payload, status_code=status_code, headers=_NO_CACHE_HEADERS)

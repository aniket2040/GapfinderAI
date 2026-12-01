"""Tests for the health check endpoints (task 28.2, Requirement 10.8).

The dependency probes are replaced with fakes, so no database or Redis is
needed. The probes that run SQL are tested against a fake session.
"""

import asyncio
import time

import httpx
import pytest
from fastapi import FastAPI

from backend.api.routes import health
from backend.core import resilience
from backend.core.config import Settings
from backend.core.rate_limit import RateLimitPolicy
from backend.core.resilience import CircuitBreaker, get_circuit_breaker

SECRET = "postgresql://admin:hunter2@db-internal.example.com:5432/gapfinder"


def make_settings(**overrides) -> Settings:
    values = {
        "CACHE_ENABLED": True,
        "REDIS_URL": "redis://redis-internal.example.com:6379/0",
        "CACHE_REDIS_URL": None,
        "VECTOR_DB_TYPE": "pgvector",
        "HEALTH_CHECK_TIMEOUT_SECONDS": 0.5,
        "HEALTH_REDIS_REQUIRED": False,
    }
    values.update(overrides)
    return Settings(**values)


async def ok_probe(*_args, **_kwargs):
    return None


def failing_probe(message: str = SECRET):
    async def probe(*_args, **_kwargs):
        raise ConnectionError(message)

    return probe


@pytest.fixture(autouse=True)
def clean_breakers():
    resilience.reset_circuit_breakers()
    yield
    resilience.reset_circuit_breakers()


@pytest.fixture
def probes(monkeypatch):
    """Healthy probes, with settings that enable Redis; returns a configure function."""

    def configure(cfg=None, **fakes):
        monkeypatch.setattr(health, "default_settings", cfg or make_settings())
        monkeypatch.setattr(health, "probe_database", fakes.get("database", ok_probe))
        monkeypatch.setattr(health, "probe_redis", fakes.get("redis", ok_probe))
        monkeypatch.setattr(health, "probe_pgvector", fakes.get("vector", ok_probe))

    configure()
    return configure


@pytest.fixture
async def client():
    app = FastAPI()
    app.include_router(health.router)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


# --------------------------------------------------------------------------- #
# Liveness
# --------------------------------------------------------------------------- #


async def test_liveness_never_touches_dependencies(client, monkeypatch):
    for name in ("probe_database", "probe_redis", "probe_pgvector"):
        monkeypatch.setattr(health, name, failing_probe("dependency was called"))

    resp = await client.get("/health")

    assert resp.status_code == 200
    assert resp.json()["status"] == "healthy"


# --------------------------------------------------------------------------- #
# Readiness
# --------------------------------------------------------------------------- #


async def test_ready_when_all_dependencies_work(client, probes):
    resp = await client.get("/health/ready")

    body = resp.json()
    assert resp.status_code == 200
    assert body["status"] == "ready"
    assert resp.headers["cache-control"] == "no-store"
    for name in ("database", "redis", "vector_db"):
        assert body["checks"][name]["status"] == "ok"
        assert body["checks"][name]["latency_ms"] >= 0
    assert body["checks"]["database"]["required"] is True
    assert body["checks"]["redis"]["required"] is False
    assert body["circuit_breakers"] == {}


async def test_database_failure_is_503_without_leaking_details(client, probes):
    probes(database=failing_probe())

    resp = await client.get("/health/ready")

    body = resp.json()
    assert resp.status_code == 503
    assert body["status"] == "not_ready"
    assert body["checks"]["database"]["status"] == "down"
    assert body["checks"]["database"]["reason"] == "unreachable"
    assert body["checks"]["redis"]["status"] == "ok"
    for leaked in ("hunter2", "db-internal", "postgresql://", "ConnectionError"):
        assert leaked not in resp.text


async def test_redis_failure_is_degraded_but_still_ready(client, probes):
    probes(redis=failing_probe())

    resp = await client.get("/health/ready")

    body = resp.json()
    assert resp.status_code == 200
    assert body["status"] == "degraded"
    assert body["checks"]["redis"]["status"] == "degraded"
    assert "hunter2" not in resp.text
    assert "redis-internal" not in resp.text


async def test_redis_failure_fails_readiness_when_required(client, probes):
    probes(make_settings(HEALTH_REDIS_REQUIRED=True), redis=failing_probe())

    resp = await client.get("/health/ready")

    assert resp.status_code == 503
    assert resp.json()["checks"]["redis"] == {
        "status": "down", "required": True,
        "latency_ms": resp.json()["checks"]["redis"]["latency_ms"],
        "reason": "unreachable",
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"CACHE_ENABLED": False},
        {"REDIS_URL": "", "CACHE_REDIS_URL": None},
    ],
)
async def test_redis_is_disabled_when_cache_is_off_or_unconfigured(
    client, probes, overrides
):
    # Redis would fail, but must not be called (and must not fail readiness even if required).
    probes(
        make_settings(HEALTH_REDIS_REQUIRED=True, **overrides),
        redis=failing_probe("redis was called"),
    )

    resp = await client.get("/health/ready")

    body = resp.json()
    assert resp.status_code == 200
    assert body["status"] == "ready"
    assert body["checks"]["redis"] == {"status": "disabled", "required": False}


async def test_non_pgvector_store_is_skipped(client, probes):
    probes(make_settings(VECTOR_DB_TYPE="pinecone"), vector=failing_probe())

    resp = await client.get("/health/ready")

    assert resp.status_code == 200
    assert resp.json()["checks"]["vector_db"]["status"] == "skipped"


async def test_vector_db_failure_is_503(client, probes):
    async def missing_extension():
        raise health.CheckFailed(health.REASON_EXTENSION_MISSING)

    probes(vector=missing_extension)

    resp = await client.get("/health/ready")

    body = resp.json()
    assert resp.status_code == 503
    assert body["checks"]["vector_db"]["status"] == "down"
    assert body["checks"]["vector_db"]["reason"] == "extension_missing"
    assert body["checks"]["database"]["status"] == "ok"


async def test_checks_run_concurrently_with_a_timeout_each(client, probes):
    async def slow(*_args, **_kwargs):
        await asyncio.sleep(5)

    probes(make_settings(HEALTH_CHECK_TIMEOUT_SECONDS=0.2), database=slow, redis=slow, vector=slow)

    started = time.perf_counter()
    resp = await client.get("/health/ready")
    elapsed = time.perf_counter() - started

    body = resp.json()
    assert resp.status_code == 503
    assert elapsed < 0.55  # three 0.2s timeouts in parallel, not in sequence
    assert {c["reason"] for c in body["checks"].values()} == {"timeout"}


async def test_circuit_breaker_states_are_reported(client, probes):
    get_circuit_breaker("llm").snapshot()
    tripped = CircuitBreaker("embeddings", failure_threshold=1)
    resilience._breakers["embeddings"] = tripped
    tripped._on_failure(tripped._before_call())

    resp = await client.get("/health/ready")

    body = resp.json()
    assert resp.status_code == 200  # an open breaker does not stop traffic
    assert body["status"] == "degraded"
    assert body["circuit_breakers"]["llm"]["state"] == "closed"
    assert body["circuit_breakers"]["embeddings"]["state"] == "open"
    assert body["circuit_breakers"]["embeddings"]["consecutive_failures"] == 0


# --------------------------------------------------------------------------- #
# SQL probes against a fake session
# --------------------------------------------------------------------------- #


class FakeResult:
    def __init__(self, row):
        self._row = row

    def first(self):
        return self._row


class FakeSession:
    def __init__(self, extension=True, table=True):
        self.extension = extension
        self.table = table
        self.statements = []
        self.closed = False

    async def execute(self, statement):
        sql = str(statement)
        self.statements.append(sql)
        if "pg_extension" in sql:
            return FakeResult((1,) if self.extension else None)
        if "embeddings" in sql and not self.table:
            raise RuntimeError(SECRET)
        return FakeResult((1,))

    async def close(self):
        self.closed = True


def use_session(monkeypatch, session):
    async def get_session():
        return session

    monkeypatch.setattr(health.DatabaseManager, "get_session", get_session)


async def test_database_probe_runs_select_1_and_closes_session(monkeypatch):
    session = FakeSession()
    use_session(monkeypatch, session)

    await health.probe_database()

    assert session.statements == ["SELECT 1"]
    assert session.closed


async def test_pgvector_probe_checks_extension_and_table(monkeypatch):
    session = FakeSession()
    use_session(monkeypatch, session)

    await health.probe_pgvector()

    assert "pg_extension" in session.statements[0]
    assert "embeddings" in session.statements[1]
    assert session.closed


@pytest.mark.parametrize(
    "session, reason",
    [
        (FakeSession(extension=False), "extension_missing"),
        (FakeSession(table=False), "table_unavailable"),
    ],
)
async def test_pgvector_probe_reports_fixed_reasons(monkeypatch, session, reason):
    use_session(monkeypatch, session)

    result = await health.run_check(
        "vector_db", health.probe_pgvector, timeout=1.0
    )

    assert result.status == "down"
    assert result.reason == reason
    assert session.closed
    assert SECRET not in str(result.to_dict())


# --------------------------------------------------------------------------- #
# Wiring in the real application
# --------------------------------------------------------------------------- #


def test_health_paths_are_exempt_from_rate_limit_and_https_redirect():
    cfg = Settings()
    policy = RateLimitPolicy(cfg)
    for path in ("/health", "/health/ready"):
        assert policy.match("GET", path) is None
        assert path in cfg.https_redirect_exempt_paths


def test_health_endpoints_are_public_in_the_real_app():
    from backend.main import app

    paths = app.openapi()["paths"]
    for path in ("/health", "/health/ready"):
        assert "security" not in paths[path]["get"]
        assert "401" not in paths[path]["get"]["responses"]
    assert "503" in paths["/health/ready"]["get"]["responses"]

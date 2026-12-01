"""End-to-end API tests for the gap analysis endpoints (task 16.2, Req 5.1, 5.2).

The requests go through the real application (``backend.main.app``): real
routers, auth (register + login issue real JWTs), permission checks,
``GapReportService`` and ``GapAnalyzer`` with the full gap workflow. Only
infrastructure is replaced:

* ``get_db_session``: one in-memory SQLite engine per test, sessions made
  like production and committed/rolled back like the real dependency.
* ``get_token_revocation_store``: in-memory store (Redis is not available).
* ``get_gap_report_service``: the real service on the request's session,
  without chat model or retrieval (the deterministic fallbacks run) and
  with a controllable clock shared by the analyzer and the cache.

Quiz results are seeded directly in the database: three completed attempts
on days 0-2 with evaluated answers on three topics.

* Weak: 0, 20, 40 (average 20%, improving)
* Mid: 50, 60, 50 (average 53.3%, stable)
* Strong: 100, 80, 60 (average 80%, declining)

``tests/unit/test_gap_api.py`` covers each endpoint on a bare router; these
tests cover the endpoints in the application and how they work together.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import AsyncIterator, Optional

import httpx
import pytest
import pytest_asyncio
from fastapi import Depends
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from backend.ai.gap_analyzer import GapAnalyzer
from backend.database.base import get_db_session
from backend.main import app
from backend.models.analytics import GapReport
from backend.models.quiz import AttemptStatus
from backend.services.gap_service import GapReportService, get_gap_report_service
from backend.services.token_revocation import (
    InMemoryTokenRevocationStore,
    get_token_revocation_store,
)
from tests.unit.test_gap_performance import T0, Seeder, sqlite_metadata

PASSWORD = "correct horse battery"
TTL = 3600
# Per-attempt scores (days 0, 1, 2) of each seeded topic
SCORES = {
    "Weak": (0.0, 0.2, 0.4),
    "Mid": (0.5, 0.6, 0.5),
    "Strong": (1.0, 0.8, 0.6),
}


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2024, 2, 1, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now


async def _no_sleep(_delay: float) -> None:
    return None


class Env:
    """Client, database and clock of one test."""

    def __init__(self, client: httpx.AsyncClient, factory: async_sessionmaker) -> None:
        self.client = client
        self.factory = factory
        self.clock = Clock()

    async def account(self, name: str) -> tuple[uuid.UUID, dict[str, str]]:
        """Register and log in through the auth API; returns (user id, headers)."""
        email = f"{name}-{uuid.uuid4().hex[:8]}@example.com"
        resp = await self.client.post(
            "/api/auth/register",
            json={"email": email, "password": PASSWORD, "full_name": name.title()},
        )
        assert resp.status_code == 201, resp.text
        user_id = uuid.UUID(resp.json()["id"])
        resp = await self.client.post(
            "/api/auth/login", json={"email": email, "password": PASSWORD}
        )
        assert resp.status_code == 200, resp.text
        return user_id, {"Authorization": f"Bearer {resp.json()['access_token']}"}

    async def seed_results(self, user_id: uuid.UUID) -> dict[str, uuid.UUID]:
        """Topics Weak/Mid/Strong with SCORES, plus Untouched (no answers)."""
        user = SimpleNamespace(id=user_id)
        async with self.factory() as session:
            s = Seeder(session)
            topics = {name: await s.topic(user, name)
                      for name in (*SCORES, "Untouched")}
            questions = {name: await s.question(user, topics[name]) for name in SCORES}
            for day in range(3):
                attempt = await s.attempt(user, day)
                for name, scores in SCORES.items():
                    await s.answer(attempt, questions[name], scores[day])
            await session.commit()
        return {name: t.id for name, t in topics.items()}

    async def add_answer(self, user_id: uuid.UUID, topic_id: uuid.UUID, score: float,
                         day: int, *, status=AttemptStatus.COMPLETED,
                         evaluated_at: Optional[datetime] = None) -> None:
        """One more evaluated answer on ``topic_id`` in a new attempt on ``day``."""
        user = SimpleNamespace(id=user_id)
        topic = SimpleNamespace(id=topic_id, hierarchy_level=1)
        async with self.factory() as session:
            s = Seeder(session)
            question = await s.question(user, topic)
            attempt = await s.attempt(user, day, status=status)
            answer = await s.answer(attempt, question, score)
            if evaluated_at is not None:
                answer.evaluated_at = evaluated_at
            await session.commit()

    async def reports(self, user_id: Optional[uuid.UUID] = None) -> int:
        stmt = select(func.count()).select_from(GapReport)
        if user_id is not None:
            stmt = stmt.where(GapReport.user_id == user_id)
        async with self.factory() as session:
            return await session.scalar(stmt)

    async def get(self, url: str, headers: dict[str, str], **params) -> httpx.Response:
        return await self.client.get(url, headers=headers, params=params or None)


@pytest_asyncio.fixture
async def env() -> AsyncIterator[Env]:
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as conn:
        await conn.run_sync(sqlite_metadata().create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession,
                                 expire_on_commit=False, autoflush=False)

    # httpx's ASGITransport does not run the lifespan, so the app never
    # connects to PostgreSQL.
    transport = httpx.ASGITransport(app=app)
    client = httpx.AsyncClient(transport=transport, base_url="http://test")
    state = Env(client, factory)
    store = InMemoryTokenRevocationStore()

    async def override_db() -> AsyncIterator[AsyncSession]:
        async with factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    async def override_service(
        session: AsyncSession = Depends(get_db_session),
    ) -> GapReportService:
        analyzer = GapAnalyzer(session, now=state.clock, sleep=_no_sleep)
        return GapReportService(analyzer, ttl_seconds=TTL, now=state.clock)

    app.dependency_overrides.update({
        get_db_session: override_db,
        get_token_revocation_store: lambda: store,
        get_gap_report_service: override_service,
    })
    try:
        yield state
    finally:
        app.dependency_overrides.clear()
        await client.aclose()
        await engine.dispose()


def _code(resp: httpx.Response) -> Optional[str]:
    detail = resp.json().get("detail")
    return detail.get("code") if isinstance(detail, dict) else None


def _entry(report: dict, topic_id: uuid.UUID) -> dict:
    return next(t for t in report["topics"] if t["topic_id"] == str(topic_id))


# --------------------------------------------------------------------------- #
# 1. Gap report generation (Req 5.1)
# --------------------------------------------------------------------------- #


async def test_gap_report_scores_and_classifies_topics(env: Env):
    user_id, headers = await env.account("alice")
    topics = await env.seed_results(user_id)

    resp = await env.get("/api/gaps/analysis", headers)
    assert resp.status_code == 200, resp.text
    report = resp.json()["report"]
    assert report["user_id"] == str(user_id) and report["has_data"] is True
    assert report["weak_topic_ids"] == [str(topics["Weak"])]
    assert report["medium_topic_ids"] == [str(topics["Mid"])]
    assert report["strong_topic_ids"] == [str(topics["Strong"])]

    expected = {"Weak": (20.0, "weak"), "Mid": (53.333, "medium"), "Strong": (80.0, "strong")}
    for name, (pct, level) in expected.items():
        entry = _entry(report, topics[name])
        assert entry["score_pct"] == pytest.approx(pct, abs=1e-2), name
        assert entry["level"] == level
        assert entry["explanation"]
        assert len(entry["evidence"]) == 3  # one evaluated answer per attempt

    summary = report["summary"]
    assert (summary["weak"], summary["medium"], summary["strong"]) == (1, 1, 1)
    assert summary["answers"] == 9 and summary["attempts"] == 3
    assert summary["overall_score_pct"] == pytest.approx(51.11, abs=1e-2)
    assert report["recommendations"]
    assert all(r["reason"] for r in report["recommendations"])
    assert summary["recommendations"] == len(report["recommendations"])
    assert await env.reports(user_id) == 1


async def test_reports_are_per_user(env: Env):
    alice_id, alice = await env.account("alice")
    topics = await env.seed_results(alice_id)
    bob_id, bob = await env.account("bob")

    resp = await env.get("/api/gaps/analysis", bob)
    assert resp.status_code == 200, resp.text
    report = resp.json()["report"]
    assert report["user_id"] == str(bob_id)
    assert report["has_data"] is False and report["topics"] == []
    assert report["summary"]["answers"] == 0 and report["warnings"]
    assert str(topics["Weak"]) not in resp.text

    # Bob's report does not affect Alice's
    data = (await env.get("/api/gaps/analysis", alice)).json()
    assert data["cache"]["cached"] is False
    assert data["report"]["summary"]["answers"] == 9


# --------------------------------------------------------------------------- #
# 2. Trend calculation (Req 5.2)
# --------------------------------------------------------------------------- #


async def test_trends_per_topic_and_overall(env: Env):
    user_id, headers = await env.account("alice")
    topics = await env.seed_results(user_id)

    resp = await env.get("/api/gaps/trends", headers)
    assert resp.status_code == 200, resp.text
    assert resp.headers["cache-control"] == "private, no-cache"
    data = resp.json()
    by_id = {t["topic_id"]: t for t in data["topics"]}
    assert set(by_id) == {str(topics[n]) for n in SCORES}  # untouched topic omitted

    for name, direction in (("Weak", "improving"), ("Mid", "stable"),
                            ("Strong", "declining")):
        trend = by_id[str(topics[name])]["trend"]
        assert trend["direction"] == direction, name
        assert trend["n_points"] == 3
        assert trend["recent_scores"] == pytest.approx([s * 100 for s in SCORES[name]])
    assert by_id[str(topics["Weak"])]["trend"]["slope"] == pytest.approx(20.0)
    assert by_id[str(topics["Strong"])]["trend"]["slope"] == pytest.approx(-20.0)
    assert data["overall_trend"]["n_points"] == 3
    # Trends are computed on the fly and never stored
    assert await env.reports() == 0


async def test_trends_follow_new_attempts(env: Env):
    user_id, headers = await env.account("alice")
    topics = await env.seed_results(user_id)
    mid = str(topics["Mid"])

    trend = (await env.get("/api/gaps/trends", headers, topic_ids=[mid])).json()
    assert trend["topics"][0]["trend"]["direction"] == "stable"

    # Two strong later attempts turn the stable topic into an improving one
    for day, score in ((3, 0.9), (4, 1.0)):
        await env.add_answer(user_id, topics["Mid"], score, day)
    data = (await env.get("/api/gaps/trends", headers, topic_ids=[mid])).json()
    entry = data["topics"][0]
    assert entry["trend"]["n_points"] == 5
    assert entry["trend"]["direction"] == "improving"
    assert entry["answered"] == 5


async def test_trends_time_range_and_completed_only(env: Env):
    user_id, headers = await env.account("alice")
    topics = await env.seed_results(user_id)
    weak = str(topics["Weak"])
    await env.add_answer(user_id, topics["Weak"], 1.0, 5, status=AttemptStatus.IN_PROGRESS)

    data = (await env.get("/api/gaps/trends", headers, topic_ids=[weak])).json()
    assert data["topics"][0]["trend"]["n_points"] == 4

    data = (await env.get("/api/gaps/trends", headers, topic_ids=[weak],
                          completed_only="true")).json()
    assert data["topics"][0]["trend"]["n_points"] == 3
    assert data["filters"]["completed_only"] is True

    # Attempts on days 1 and 2 only
    data = (await env.get("/api/gaps/trends", headers, topic_ids=[weak],
                          since=(T0 + timedelta(days=1)).isoformat(),
                          until=(T0 + timedelta(days=2, hours=1)).isoformat())).json()
    trend = data["topics"][0]["trend"]
    assert trend["n_points"] == 2
    assert trend["recent_scores"] == pytest.approx([20.0, 40.0])

    # A single attempt is not enough for a trend
    data = (await env.get("/api/gaps/trends", headers, topic_ids=[weak],
                          until=(T0 + timedelta(hours=1)).isoformat())).json()
    assert data["topics"][0]["trend"]["direction"] == "insufficient_data"


# --------------------------------------------------------------------------- #
# 3. Topic filtering
# --------------------------------------------------------------------------- #


async def test_analysis_topic_filter(env: Env):
    user_id, headers = await env.account("alice")
    topics = await env.seed_results(user_id)
    wanted = [str(topics["Weak"]), str(topics["Strong"])]

    resp = await env.get("/api/gaps/analysis", headers, topic_ids=wanted)
    assert resp.status_code == 200, resp.text
    report = resp.json()["report"]
    assert {t["topic_id"] for t in report["topics"]} == set(wanted)
    assert set(report["filters"]["topic_ids"]) == set(wanted)
    assert report["medium_topic_ids"] == []
    assert report["summary"]["answers"] == 6
    for rec in report["recommendations"]:
        assert set(rec.get("topic_ids") or []) <= set(wanted)


async def test_topic_detail_endpoint(env: Env):
    user_id, headers = await env.account("alice")
    topics = await env.seed_results(user_id)

    resp = await env.get(f"/api/gaps/topics/{topics['Weak']}", headers)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["topic_id"] == str(topics["Weak"])
    assert data["topic"]["level"] == "weak" and data["topic"]["evidence"]
    assert data["topic"]["trend"]["direction"] == "improving"
    assert isinstance(data["topic"]["misconceptions"], list)
    assert all(str(topics["Weak"]) in r["topic_ids"] for r in data["recommendations"])

    data = (await env.get(f"/api/gaps/topics/{topics['Untouched']}", headers)).json()
    assert data["topic"]["level"] == "insufficient_data"
    assert data["topic"]["misconceptions"] == []


async def test_other_users_topics_are_not_found(env: Env):
    alice_id, _ = await env.account("alice")
    topics = await env.seed_results(alice_id)
    bob_id, bob = await env.account("bob")
    bob_topics = await env.seed_results(bob_id)
    alice_topic = str(topics["Weak"])

    for url, params in (
        ("/api/gaps/analysis", {"topic_ids": [alice_topic]}),
        ("/api/gaps/analysis", {"topic_ids": [str(uuid.uuid4())]}),
        ("/api/gaps/trends", {"topic_ids": [alice_topic]}),
        (f"/api/gaps/topics/{alice_topic}", {}),
        (f"/api/gaps/topics/{uuid.uuid4()}", {}),
    ):
        resp = await env.get(url, bob, **params)
        assert resp.status_code == 404, (url, resp.text)
        assert _code(resp) == "TOPICS_NOT_FOUND"

    # Mixed with one of Bob's own topics, Alice's topic is ignored in trends
    data = (await env.get("/api/gaps/trends", bob,
                          topic_ids=[str(bob_topics["Weak"]), alice_topic])).json()
    assert [t["topic_id"] for t in data["topics"]] == [str(bob_topics["Weak"])]
    assert data["warnings"]
    assert await env.reports() == 0


async def test_invalid_filters_are_rejected(env: Env):
    user_id, headers = await env.account("alice")
    await env.seed_results(user_id)

    for url in ("/api/gaps/analysis", "/api/gaps/trends"):
        resp = await env.get(url, headers, since="2024-01-05T00:00:00Z",
                             until="2024-01-01T00:00:00Z")
        assert resp.status_code == 422 and _code(resp) == "INVALID_GAP_REQUEST", url
        resp = await env.get(url, headers,
                             topic_ids=[str(uuid.uuid4()) for _ in range(51)])
        assert resp.status_code == 422 and _code(resp) == "INVALID_GAP_REQUEST", url
        for params in ({"topic_ids": ["nope"]}, {"since": "yesterday"}):
            resp = await env.get(url, headers, **params)
            assert resp.status_code == 422, (url, params)
            assert isinstance(resp.json()["detail"], list)
    assert (await env.get("/api/gaps/topics/not-a-uuid", headers)).status_code == 422
    assert await env.reports() == 0


# --------------------------------------------------------------------------- #
# 4. Caching behavior
# --------------------------------------------------------------------------- #


async def test_report_is_cached_until_ttl(env: Env):
    user_id, headers = await env.account("alice")
    await env.seed_results(user_id)

    first = await env.get("/api/gaps/analysis", headers)
    cache = first.json()["cache"]
    assert cache["cached"] is False and cache["source"] == "computed"
    assert cache["gap_report_id"] is not None
    assert first.headers["cache-control"] == f"private, max-age={TTL}"
    generated = datetime.fromisoformat(cache["generated_at"])
    assert datetime.fromisoformat(cache["expires_at"]) - generated == timedelta(seconds=TTL)

    env.clock.now += timedelta(minutes=30)
    hit = await env.get("/api/gaps/analysis", headers)
    assert hit.json()["cache"]["cached"] is True
    assert hit.json()["cache"]["source"] == "cache"
    assert hit.json()["cache"]["gap_report_id"] == cache["gap_report_id"]
    assert hit.json()["report"] == first.json()["report"]
    assert hit.headers["cache-control"] == f"private, max-age={TTL - 1800}"
    assert await env.reports() == 1

    env.clock.now += timedelta(minutes=30)  # exactly at the TTL
    expired = (await env.get("/api/gaps/analysis", headers)).json()["cache"]
    assert expired["cached"] is False and expired["source"] == "computed"
    assert expired["gap_report_id"] != cache["gap_report_id"]
    assert await env.reports() == 2


async def test_refresh_and_new_evidence_bypass_cache(env: Env):
    user_id, headers = await env.account("alice")
    topics = await env.seed_results(user_id)
    first = (await env.get("/api/gaps/analysis", headers)).json()["cache"]

    refreshed = (await env.get("/api/gaps/analysis", headers, refresh="true")).json()
    assert refreshed["cache"]["cached"] is False
    assert refreshed["cache"]["gap_report_id"] != first["gap_report_id"]
    assert await env.reports() == 2

    # An answer evaluated after the report invalidates it
    env.clock.now += timedelta(minutes=5)
    await env.add_answer(user_id, topics["Weak"], 1.0, 3, evaluated_at=env.clock.now)
    data = (await env.get("/api/gaps/analysis", headers)).json()
    assert data["cache"]["cached"] is False
    assert data["report"]["summary"]["answers"] == 10
    assert (await env.get("/api/gaps/analysis", headers)).json()["cache"]["cached"] is True
    assert await env.reports() == 3


async def test_filtered_requests_do_not_touch_cache(env: Env):
    user_id, headers = await env.account("alice")
    topics = await env.seed_results(user_id)
    cached_id = (await env.get("/api/gaps/analysis", headers)).json()["cache"]["gap_report_id"]

    for params in ({"topic_ids": [str(topics["Weak"])]}, {"completed_only": "true"},
                   {"since": (T0 + timedelta(days=1)).isoformat()}):
        resp = await env.get("/api/gaps/analysis", headers, **params)
        assert resp.status_code == 200, (params, resp.text)
        cache = resp.json()["cache"]
        assert cache["cached"] is False and cache["source"] == "uncached", params
        assert cache["gap_report_id"] is None and cache["expires_at"] is None
        assert resp.headers["cache-control"] == "private, no-cache"
    assert await env.reports() == 1

    # The unfiltered report is still the cached one
    hit = (await env.get("/api/gaps/analysis", headers)).json()["cache"]
    assert hit["cached"] is True and hit["gap_report_id"] == cached_id


async def test_topic_detail_uses_fresh_cached_report(env: Env):
    user_id, headers = await env.account("alice")
    topics = await env.seed_results(user_id)

    # Without a report: computed for the topic alone and not stored
    resp = await env.get(f"/api/gaps/topics/{topics['Strong']}", headers)
    assert resp.json()["cache"]["source"] == "uncached"
    assert resp.headers["cache-control"] == "private, no-cache"
    assert await env.reports() == 0

    analysis = (await env.get("/api/gaps/analysis", headers)).json()
    env.clock.now += timedelta(minutes=10)
    resp = await env.get(f"/api/gaps/topics/{topics['Strong']}", headers)
    data = resp.json()
    assert data["cache"]["cached"] is True
    assert data["cache"]["gap_report_id"] == analysis["cache"]["gap_report_id"]
    assert resp.headers["cache-control"] == f"private, max-age={TTL - 600}"
    assert data["topic"]["score_pct"] == _entry(analysis["report"], topics["Strong"])["score_pct"]

    # Once the report expires, the detail is computed again
    env.clock.now += timedelta(seconds=TTL)
    data = (await env.get(f"/api/gaps/topics/{topics['Strong']}", headers)).json()
    assert data["cache"]["cached"] is False and data["cache"]["source"] == "uncached"
    assert await env.reports() == 1


async def test_cache_is_per_user(env: Env):
    alice_id, alice = await env.account("alice")
    bob_id, bob = await env.account("bob")
    await env.seed_results(alice_id)
    await env.seed_results(bob_id)

    a = (await env.get("/api/gaps/analysis", alice)).json()
    b = (await env.get("/api/gaps/analysis", bob)).json()
    assert b["cache"]["cached"] is False
    assert b["cache"]["gap_report_id"] != a["cache"]["gap_report_id"]
    assert b["report"]["user_id"] == str(bob_id)
    assert await env.reports(alice_id) == 1 and await env.reports(bob_id) == 1


# --------------------------------------------------------------------------- #
# 5. Authentication
# --------------------------------------------------------------------------- #


async def test_endpoints_require_a_valid_token(env: Env):
    paths = ("/api/gaps/analysis", "/api/gaps/trends", f"/api/gaps/topics/{uuid.uuid4()}")
    for headers in ({}, {"Authorization": "Bearer not-a-jwt"}):
        for path in paths:
            resp = await env.client.get(path, headers=headers)
            assert resp.status_code == 401, (path, resp.text)
            assert resp.headers.get("www-authenticate") == "Bearer"

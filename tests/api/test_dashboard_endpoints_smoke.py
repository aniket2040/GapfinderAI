"""Smoke tests for the dashboard endpoints (task 21.2).

Requests go through the real application with real auth. Only infrastructure
is replaced (one in-memory SQLite database per test, in-memory token
revocation store, ``get_dashboard_service`` with a fixed clock). Task 21.3
(``test_dashboard_endpoints.py``) can reuse ``Env``, ``env`` and ``seed``
by importing them from this module.

Seed (attempts on days 0, 7, 14; clock at day 20): Up 20/50/90 (improving),
Flat 30/30/30 (weak, stagnant), Down 90/60/30 (declining), Top 100 on day 14.
"""

import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import AsyncIterator, Optional

import httpx
import pytest_asyncio
from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from backend.database.base import Base, get_db_session
from backend.main import app
from backend.services.dashboard_service import DashboardService, get_dashboard_service
from backend.services.token_revocation import (
    InMemoryTokenRevocationStore,
    get_token_revocation_store,
)
from tests.unit.test_gap_performance import T0, Seeder, sqlite_metadata

PASSWORD = "correct horse battery"
NOW = T0 + timedelta(days=20)
SCORES = {"Up": (0.2, 0.5, 0.9), "Flat": (0.3, 0.3, 0.3), "Down": (0.9, 0.6, 0.3)}


class Env:
    """Client and database of one test."""

    def __init__(self, client: httpx.AsyncClient, factory: async_sessionmaker) -> None:
        self.client = client
        self.factory = factory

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

    async def seed(self, user_id: uuid.UUID) -> dict[str, uuid.UUID]:
        """Topics Up/Flat/Down (3 attempts) and Top (one attempt); returns ids by name."""
        user = SimpleNamespace(id=user_id)
        async with self.factory() as session:
            s = Seeder(session)
            topics = {n: await s.topic(user, n) for n in (*SCORES, "Top")}
            questions = {n: await s.question(user, t) for n, t in topics.items()}
            for i, day in enumerate((0, 7, 14)):
                attempt = await s.attempt(user, day)
                for name, values in SCORES.items():
                    await s.answer(attempt, questions[name], values[i])
                if i == 2:
                    await s.answer(attempt, questions["Top"], 1.0)
            await session.commit()
        return {n: t.id for n, t in topics.items()}

    async def get(self, path: str, headers: dict[str, str], **params) -> httpx.Response:
        return await self.client.get(f"/api/dashboard{path}", headers=headers,
                                     params=params or None)


@pytest_asyncio.fixture
async def env() -> AsyncIterator[Env]:
    engine = create_async_engine("sqlite+aiosqlite://", poolclass=StaticPool,
                                 connect_args={"check_same_thread": False})
    base = sqlite_metadata()
    # sqlite_metadata() has no plan/activity tables; add them the same way.
    for name in ("revision_plans", "study_activities"):
        table = Base.metadata.tables[name].to_metadata(base)
        table.c.id.server_default = None
        table.c.metadata.server_default = None
    async with engine.begin() as conn:
        await conn.run_sync(base.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession,
                                 expire_on_commit=False, autoflush=False)

    # httpx's ASGITransport does not run the lifespan, so the app never
    # connects to PostgreSQL.
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                               base_url="http://test")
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
    ) -> DashboardService:
        return DashboardService(session, now=lambda: NOW)

    app.dependency_overrides.update({
        get_db_session: override_db,
        get_token_revocation_store: lambda: store,
        get_dashboard_service: override_service,
    })
    try:
        yield Env(client, factory)
    finally:
        app.dependency_overrides.clear()
        await client.aclose()
        await engine.dispose()


def _code(resp: httpx.Response) -> Optional[str]:
    detail = resp.json().get("detail")
    return detail.get("code") if isinstance(detail, dict) else None


async def test_overview_summarises_seeded_results(env: Env):
    user_id, headers = await env.account("alice")
    await env.seed(user_id)
    resp = await env.get("/overview", headers)
    assert resp.status_code == 200, resp.text
    assert resp.headers["cache-control"] == "private, no-cache"
    body = resp.json()
    assert body["has_data"] is True
    assert body["performance"]["attempts"] == 3
    assert body["performance"]["total_answered"] == 10
    dist = body["topic_distribution"]
    assert dist["total_topics"] == 4
    # Levels use each topic's mean score: Flat 30, Up 53, Down 60, Top 100
    assert dist["counts"] == {"weak": 1, "medium": 2, "strong": 1, "insufficient_data": 0}
    assert body["improvement"]["most_improved_topic"]["topic_name"] == "Up"
    assert body["improvement"]["most_declined_topic"]["topic_name"] == "Down"
    assert body["attention"]["needs_attention"] >= 1
    assert body["study"]["tracking_enabled"] is False


async def test_topics_lists_levels_and_remaining_gaps(env: Env):
    user_id, headers = await env.account("bob")
    await env.seed(user_id)
    body = (await env.get("/topics", headers)).json()
    assert set(body["levels"]) == {"weak", "medium", "strong", "insufficient_data"}
    assert [t["topic_name"] for t in body["levels"]["weak"]] == ["Flat"]
    assert {t["topic_name"] for t in body["levels"]["medium"]} == {"Up", "Down"}
    assert [t["topic_name"] for t in body["levels"]["strong"]] == ["Top"]
    # Strong topics have no gap; largest gap first
    assert [t["topic_name"] for t in body["remaining_gaps"]] == ["Flat", "Up", "Down"]
    assert body["remaining_gaps"][0]["remaining_gap_pct"] == 41.0


async def test_trends_return_series_with_improvement(env: Env):
    user_id, headers = await env.account("carol")
    ids = await env.seed(user_id)
    body = (await env.get("/trends", headers)).json()
    assert len(body["overall"]["points"]) == 3
    by_name = {t["topic_name"]: t for t in body["topics"]}
    assert [p["score_pct"] for p in by_name["Up"]["points"]] == [20.0, 50.0, 90.0]
    assert by_name["Up"]["trend"]["direction"] == "improving"
    assert by_name["Up"]["improvement"]["change_pct"] == 70.0
    assert by_name["Down"]["improvement"]["significance"] == "significant_decline"

    one = (await env.get("/trends", headers, topic_ids=str(ids["Up"]))).json()
    assert [t["topic_name"] for t in one["topics"]] == ["Up"]
    assert one["filters"]["topic_ids"] == [str(ids["Up"])]


async def test_insights_are_ranked_with_evidence(env: Env):
    user_id, headers = await env.account("dave")
    await env.seed(user_id)
    body = (await env.get("/insights", headers)).json()
    items = body["insights"]
    assert body["total"] == len(items) > 0
    assert [i["priority"] for i in items] == list(range(1, len(items) + 1))
    assert items[0]["severity"] == "high"
    assert all(i["message"] and isinstance(i["evidence"], dict) for i in items)
    flat = next(i for i in items if i["topic_name"] == "Flat")
    assert flat["type"] == "needs_attention"
    assert sum(body["counts_by_severity"].values()) == body["total"]


async def test_empty_account_and_error_paths(env: Env):
    _, headers = await env.account("erin")
    overview = (await env.get("/overview", headers)).json()
    assert overview["has_data"] is False and overview["performance"]["attempts"] == 0
    insights = (await env.get("/insights", headers)).json()
    assert [i["type"] for i in insights["insights"]] == ["no_data"]

    resp = await env.get("/trends", headers, since="2024-02-01T00:00:00",
                         until="2024-01-01T00:00:00")
    assert resp.status_code == 422 and _code(resp) == "INVALID_DASHBOARD_REQUEST"

    assert (await env.client.get("/api/dashboard/overview")).status_code == 401


async def test_users_only_see_their_own_data(env: Env):
    owner_id, _ = await env.account("frank")
    await env.seed(owner_id)
    _, other_headers = await env.account("gina")
    body = (await env.get("/topics", other_headers)).json()
    assert body["has_data"] is False and body["total_topics"] == 0

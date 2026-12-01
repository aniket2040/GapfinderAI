"""End-to-end API tests for the revision plan endpoints (task 18.2, Req 6.1, 6.3, 6.4).

The requests go through the real application (``backend.main.app``): real
routers, auth (register + login issue real JWTs), permission checks and
``RevisionPlanGenerator`` with the full revision planning workflow. Only
infrastructure is replaced:

* ``get_db_session``: one in-memory SQLite engine per test, sessions made
  like production and committed/rolled back like the real dependency.
* ``get_token_revocation_store``: in-memory store (Redis is not available).
* ``get_plan_generator``: the real service on the request's session with a
  fixed clock, no retry sleep, and a real ``GapAnalyzer`` (no chat model or
  retrieval, so the deterministic fallbacks run) for ``reanalyze``.

Gap reports come from the real ``GapAnalyzer`` on seeded quiz results
(attempts on days 0-2), as in ``tests/integration/test_revision_planning.py``:

* Algebra: 20, 30, 40 -> 30% (weak), importance 0.5.
* Calculus: 10, 10, 10 -> 10% (weak), importance 1.0, prerequisite Algebra.
* Geometry: 60, 60, 60 -> 60% (medium), importance 0.8.
* Statistics: 90, 90, 90 -> 90% (strong, never planned).

Priorities: Calculus 0.93 (rank 1), Algebra 0.64 (rank 2), Geometry 0.44
(rank 3). Algebra is studied first because it is Calculus' prerequisite.
With 300 minutes the split is Algebra 95, Calculus 139, Geometry 66.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from typing import AsyncIterator, Optional

import httpx
import pytest_asyncio
from fastapi import Depends
from sqlalchemy import MetaData, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from backend.ai.gap_analyzer import GapAnalyzer
from backend.ai.plan_generator import RevisionPlanGenerator
from backend.database.base import Base, get_db_session
from backend.main import app
from backend.models.analytics import RevisionPlan, StudyActivity
from backend.services.plan_service import get_plan_generator
from backend.services.token_revocation import (
    InMemoryTokenRevocationStore,
    get_token_revocation_store,
)
from tests.unit.test_gap_performance import Seeder  # also registers the JSONB DDL hook

PASSWORD = "correct horse battery"
TOTAL = 300
START = date(2024, 2, 1)
TABLES = ("users", "documents", "content_chunks", "topics", "topic_content_mappings",
          "questions", "quizzes", "quiz_attempts", "answers", "gap_reports",
          "revision_plans", "study_activities")
# Per-attempt scores (days 0, 1, 2) and importance of each seeded topic
SCORES = {
    "Algebra": ((0.2, 0.3, 0.4), 0.5),
    "Calculus": ((0.1, 0.1, 0.1), 1.0),
    "Geometry": ((0.6, 0.6, 0.6), 0.8),
    "Statistics": ((0.9, 0.9, 0.9), 1.0),
}


def sqlite_metadata() -> MetaData:
    metadata = MetaData()
    for name in TABLES:
        table = Base.metadata.tables[name].to_metadata(metadata)
        table.c.id.server_default = None
        if "metadata" in table.c:
            table.c.metadata.server_default = None
        for index in list(table.indexes):
            if index.dialect_options["postgresql"].get("using") == "gin":
                table.indexes.discard(index)
    return metadata


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2024, 2, 1, 9, 0, tzinfo=timezone.utc)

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
        self.next_day = 3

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
        """Topics of SCORES with three completed attempts; returns name -> topic id."""
        user = SimpleNamespace(id=user_id)
        async with self.factory() as session:
            s = Seeder(session)
            topics = {}
            for name, (_, importance) in SCORES.items():
                t = await s.topic(user, name)
                t.importance = importance
                topics[name] = t
            topics["Calculus"].metadata_ = {"prerequisites": [str(topics["Algebra"].id)]}
            await session.flush()
            questions = {name: await s.question(user, t) for name, t in topics.items()}
            for day in range(3):
                attempt = await s.attempt(user, day)
                for name, (scores, _) in SCORES.items():
                    await s.answer(attempt, questions[name], scores[day])
            await session.commit()
            self._questions = {name: q.id for name, q in questions.items()}
        return {name: t.id for name, t in topics.items()}

    async def quiz(self, user_id: uuid.UUID, topic_id: uuid.UUID, score: float) -> None:
        """One more completed attempt with one evaluated answer on ``topic_id``."""
        user = SimpleNamespace(id=user_id)
        topic = SimpleNamespace(id=topic_id, hierarchy_level=1)
        async with self.factory() as session:
            s = Seeder(session)
            question = await s.question(user, topic)
            attempt = await s.attempt(user, self.next_day)
            self.next_day += 1
            await s.answer(attempt, question, score)
            await session.commit()

    async def analyze(self, user_id: uuid.UUID) -> uuid.UUID:
        """Run and store a real gap analysis; returns the gap report id."""
        async with self.factory() as session:
            result = await GapAnalyzer(session, now=self.clock,
                                       sleep=_no_sleep).analyze_gaps(user_id)
        assert result.gap_report_id is not None
        return result.gap_report_id

    async def count(self, model, plan_id: Optional[str] = None) -> int:
        stmt = select(func.count()).select_from(model)
        if plan_id is not None:
            column = RevisionPlan.id if model is RevisionPlan else StudyActivity.plan_id
            stmt = stmt.where(column == uuid.UUID(plan_id))
        async with self.factory() as session:
            return await session.scalar(stmt)

    async def generate(self, headers: dict[str, str], **body) -> httpx.Response:
        body.setdefault("time_available", TOTAL)
        return await self.client.post("/api/plans/generate", json=body, headers=headers)

    async def complete(self, headers: dict[str, str], plan_id: str, activity_id: str,
                       body: Optional[dict] = None) -> httpx.Response:
        url = f"/api/plans/{plan_id}/activities/{activity_id}/complete"
        if body is None:
            return await self.client.post(url, headers=headers)
        return await self.client.post(url, json=body, headers=headers)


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

    async def override_generator(
        session: AsyncSession = Depends(get_db_session),
    ) -> RevisionPlanGenerator:
        analyzer = GapAnalyzer(session, now=state.clock, sleep=_no_sleep)
        return RevisionPlanGenerator(
            session, gap_analyzer=analyzer, clock=lambda: state.clock.now.date(),
            now=state.clock, sleep=_no_sleep,
        )

    app.dependency_overrides.update({
        get_db_session: override_db,
        get_token_revocation_store: lambda: store,
        get_plan_generator: override_generator,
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


def _topic(plan: dict, topic_id: uuid.UUID) -> dict:
    return next(t for t in plan["plan"]["topics"] if t["topic_id"] == str(topic_id))


async def _planned(env: Env, name: str = "alice"):
    """Account with seeded results, one gap report and one generated plan."""
    user_id, headers = await env.account(name)
    topics = await env.seed_results(user_id)
    report_id = await env.analyze(user_id)
    resp = await env.generate(headers, gap_report_id=str(report_id))
    assert resp.status_code == 201, resp.text
    return user_id, headers, topics, report_id, resp.json()


# --------------------------------------------------------------------------- #
# 1. Plan generation (Req 6.1, 6.3)
# --------------------------------------------------------------------------- #


async def test_generate_plan_prioritizes_and_allocates_time(env: Env):
    user_id, _, topics, report_id, plan = await _planned(env)

    assert plan["user_id"] == str(user_id) and plan["gap_report_id"] == str(report_id)
    assert plan["status"] == "active" and plan["revision"] == 1
    assert plan["total_minutes"] == TOTAL and plan["changes"] is None
    data = plan["plan"]
    # Priority: Calculus is the most urgent gap, but its prerequisite comes first.
    assert [t["topic_id"] for t in data["topics"]] == [
        str(topics["Algebra"]), str(topics["Calculus"]), str(topics["Geometry"])]
    assert [t["rank"] for t in data["topics"]] == [2, 1, 3]
    assert [t["level"] for t in data["topics"]] == ["weak", "weak", "medium"]
    assert [t["minutes"] for t in data["topics"]] == [95, 139, 66]
    assert sum(t["minutes"] for t in data["topics"]) == TOTAL
    assert str(topics["Statistics"]) not in {t["topic_id"] for t in data["topics"]}
    assert data["start_date"] == START.isoformat()
    assert data["progress"] == {"completed_activities": 0, "completed_minutes": 0,
                                "remaining_minutes": TOTAL}
    assert await env.count(RevisionPlan) == 1


async def test_generated_activities_have_estimated_minutes(env: Env):
    _, _, topics, _, plan = await _planned(env)
    acts = plan["activities"]

    assert acts and await env.count(StudyActivity, plan["id"]) == len(acts)
    assert plan["progress"] == {"total": len(acts), "completed": 0, "pending": len(acts)}
    for a in acts:
        assert a["plan_id"] == plan["id"] and a["title"] and a["description"]
        assert a["estimated_minutes"] > 0 and a["status"] == "pending"
        assert a["completed"] is False and a["completed_at"] is None
        assert a["activity_type"] in {"study", "review", "practice"}
    assert {a["kind"] for a in acts} == {"activity", "spaced_review"}
    # The study sessions add up to each topic's allocation.
    for name in ("Algebra", "Calculus", "Geometry"):
        minutes = sum(a["estimated_minutes"] for a in acts
                      if a["kind"] == "activity" and a["topic_id"] == str(topics[name]))
        assert minutes == _topic(plan, topics[name])["minutes"], name
    dates = [a["scheduled_date"] for a in acts]
    assert dates == sorted(dates) and dates[0] == START.isoformat()


async def test_generate_defaults_to_latest_report(env: Env):
    user_id, headers = await env.account("alice")
    topics = await env.seed_results(user_id)
    old = await env.analyze(user_id)
    env.clock.now += timedelta(hours=1)
    for _ in range(3):
        await env.quiz(user_id, topics["Calculus"], 1.0)
    newer = await env.analyze(user_id)
    assert newer != old

    resp = await env.generate(headers, time_available=120)
    assert resp.status_code == 201, resp.text
    plan = resp.json()
    assert plan["gap_report_id"] == str(newer)
    assert _topic(plan, topics["Calculus"])["level"] == "medium"
    assert sum(t["minutes"] for t in plan["plan"]["topics"]) == 120


async def test_generate_validation_errors(env: Env):
    user_id, headers = await env.account("alice")
    await env.seed_results(user_id)
    report_id = str(await env.analyze(user_id))

    for body in ({"gap_report_id": report_id},  # time_available missing
                 {"gap_report_id": report_id, "time_available": 0},
                 {"gap_report_id": report_id, "time_available": -5},
                 {"gap_report_id": "not-a-uuid", "time_available": 60},
                 {"time_available": 60, "daily_minutes": 0},
                 {"time_available": 60, "exam_date": "someday"},
                 {"time_available": 60, "unknown": 1}):
        resp = await env.client.post("/api/plans/generate", json=body, headers=headers)
        assert resp.status_code == 422, (body, resp.text)
        assert isinstance(resp.json()["detail"], list), body

    # Rejected by the planner: exam before the start date
    resp = await env.generate(headers, gap_report_id=report_id,
                              exam_date=(START - timedelta(days=1)).isoformat())
    assert resp.status_code == 422 and _code(resp) == "INVALID_PLAN_REQUEST", resp.text
    assert await env.count(RevisionPlan) == 0


async def test_generate_without_or_with_foreign_report_is_not_found(env: Env):
    alice_id, alice = await env.account("alice")
    await env.seed_results(alice_id)
    alice_report = await env.analyze(alice_id)
    _, bob = await env.account("bob")

    for body in ({}, {"gap_report_id": str(alice_report)},
                 {"gap_report_id": str(uuid.uuid4())}):
        resp = await env.generate(bob, **body)
        assert resp.status_code == 404, (body, resp.text)
        assert _code(resp) == "GAP_REPORT_NOT_FOUND"
    assert await env.count(RevisionPlan) == 0


# --------------------------------------------------------------------------- #
# 2. Listing and details
# --------------------------------------------------------------------------- #


async def test_list_and_get_are_user_scoped(env: Env):
    alice_id, alice, _, report_id, first = await _planned(env)
    env.clock.now += timedelta(minutes=5)
    resp = await env.generate(alice, gap_report_id=str(report_id), time_available=60)
    second = resp.json()
    _, bob, _, _, bob_plan = await _planned(env, "bob")

    resp = await env.client.get("/api/plans", headers=alice)
    assert resp.status_code == 200, resp.text
    plans = resp.json()["plans"]
    assert [p["id"] for p in plans] == [second["id"], first["id"]]  # newest first
    assert plans[1]["topic_count"] == 3 and plans[1]["total_minutes"] == TOTAL
    assert plans[1]["status"] == "active" and plans[1]["revision"] == 1
    assert "activities" not in plans[1]
    resp = await env.client.get("/api/plans", headers=alice, params={"status": "completed"})
    assert resp.json()["plans"] == []
    resp = await env.client.get("/api/plans", headers=alice, params={"status": "bogus"})
    assert resp.status_code == 422

    resp = await env.client.get(f"/api/plans/{first['id']}", headers=alice)
    assert resp.status_code == 200, resp.text
    detail = resp.json()
    assert detail["id"] == first["id"] and detail["user_id"] == str(alice_id)
    assert detail["activities"] == first["activities"]
    assert detail["plan"]["topics"] == first["plan"]["topics"]

    # Bob only sees his own plan; Alice's plans are not found for him.
    bob_list = (await env.client.get("/api/plans", headers=bob)).json()["plans"]
    assert [p["id"] for p in bob_list] == [bob_plan["id"]]
    for plan_id in (first["id"], str(uuid.uuid4())):
        resp = await env.client.get(f"/api/plans/{plan_id}", headers=bob)
        assert resp.status_code == 404 and _code(resp) == "PLAN_NOT_FOUND", resp.text
    assert (await env.client.get("/api/plans/not-a-uuid", headers=bob)).status_code == 422


async def test_list_plans_is_paginated_with_limit_and_offset(env: Env):
    _, headers, _, report_id, first = await _planned(env)
    ids = [first["id"]]
    for _ in range(2):
        env.clock.now += timedelta(minutes=5)
        ids.append((await env.generate(headers, gap_report_id=str(report_id),
                                       time_available=60)).json()["id"])
    newest_first = list(reversed(ids))

    def listed(**params):
        return env.client.get("/api/plans", headers=headers, params=params)

    assert [p["id"] for p in (await listed()).json()["plans"]] == newest_first
    assert [p["id"] for p in (await listed(limit=2)).json()["plans"]] == newest_first[:2]
    page = await listed(limit=2, offset=2)
    assert [p["id"] for p in page.json()["plans"]] == newest_first[2:]
    assert (await listed(offset=3)).json()["plans"] == []
    for bad in ({"limit": 0}, {"limit": 201}, {"offset": -1}):
        assert (await listed(**bad)).status_code == 422, bad


# --------------------------------------------------------------------------- #
# 3. Activity completion tracking (Req 6.4)
# --------------------------------------------------------------------------- #


async def test_complete_activity_records_progress(env: Env):
    _, headers, _, _, plan = await _planned(env)
    first = plan["activities"][0]

    resp = await env.complete(headers, plan["id"], first["id"],
                              {"duration_minutes": 25, "notes": "done"})
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["already_completed"] is False and data["plan_status"] == "active"
    assert data["pending_count"] == len(plan["activities"]) - 1
    act = data["activity"]
    assert act["id"] == first["id"] and act["status"] == "completed"
    assert act["completed"] is True and act["completed_at"] is not None
    assert act["duration_minutes"] == 25 and act["notes"] == "done"
    assert act["estimated_minutes"] == first["estimated_minutes"]

    # Idempotent: completing again changes nothing.
    again = await env.complete(headers, plan["id"], first["id"], {"duration_minutes": 99})
    assert again.status_code == 200, again.text
    assert again.json()["already_completed"] is True
    assert again.json()["activity"]["duration_minutes"] == 25
    assert again.json()["pending_count"] == data["pending_count"]

    detail = (await env.client.get(f"/api/plans/{plan['id']}", headers=headers)).json()
    assert detail["progress"]["completed"] == 1
    done = next(a for a in detail["activities"] if a["id"] == first["id"])
    assert done["status"] == "completed" and done["notes"] == "done"

    # Invalid body values are rejected by the schema.
    for body in ({"duration_minutes": -1}, {"extra": True}):
        resp = await env.complete(headers, plan["id"], plan["activities"][1]["id"], body)
        assert resp.status_code == 422, body


async def test_complete_unknown_or_foreign_activity_is_not_found(env: Env):
    _, alice, _, _, plan = await _planned(env)
    _, bob, _, _, bob_plan = await _planned(env, "bob")
    alice_act = plan["activities"][0]["id"]

    cases = (
        (alice, plan["id"], str(uuid.uuid4()), "ACTIVITY_NOT_FOUND"),
        # Bob's activity through Alice's plan
        (alice, plan["id"], bob_plan["activities"][0]["id"], "ACTIVITY_NOT_FOUND"),
        # Alice's plan and activity as Bob
        (bob, plan["id"], alice_act, "PLAN_NOT_FOUND"),
        (alice, str(uuid.uuid4()), alice_act, "PLAN_NOT_FOUND"),
    )
    for headers, plan_id, activity_id, code in cases:
        resp = await env.complete(headers, plan_id, activity_id)
        assert resp.status_code == 404, (plan_id, activity_id, resp.text)
        assert _code(resp) == code

    detail = (await env.client.get(f"/api/plans/{plan['id']}", headers=alice)).json()
    assert detail["progress"]["completed"] == 0


async def test_plan_completes_with_last_activity(env: Env):
    _, headers, _, _, plan = await _planned(env)
    acts = plan["activities"]

    for i, a in enumerate(acts):
        resp = await env.complete(headers, plan["id"], a["id"])
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["pending_count"] == len(acts) - i - 1
        expected = "completed" if i == len(acts) - 1 else "active"
        assert data["plan_status"] == expected, i

    detail = (await env.client.get(f"/api/plans/{plan['id']}", headers=headers)).json()
    assert detail["status"] == "completed"
    assert detail["progress"] == {"total": len(acts), "completed": len(acts), "pending": 0}
    listed = (await env.client.get("/api/plans", headers=headers,
                                   params={"status": "completed"})).json()["plans"]
    assert [p["id"] for p in listed] == [plan["id"]]


# --------------------------------------------------------------------------- #
# 4. Plan updates (Req 6.4)
# --------------------------------------------------------------------------- #


async def test_update_keeps_completed_and_replans_from_newer_report(env: Env):
    user_id, headers, topics, report_id, plan = await _planned(env)
    done = [a for a in plan["activities"] if a["kind"] == "activity"][:2]
    for a in done:
        assert (await env.complete(headers, plan["id"], a["id"])).status_code == 200
    done_minutes = sum(a["estimated_minutes"] for a in done)

    # Three perfect Calculus quizzes: (10 * 3 + 100 * 3) / 6 = 55% -> medium.
    env.clock.now += timedelta(days=1)
    for _ in range(3):
        await env.quiz(user_id, topics["Calculus"], 1.0)
    newer = await env.analyze(user_id)

    resp = await env.client.put(f"/api/plans/{plan['id']}", json={}, headers=headers)
    assert resp.status_code == 200, resp.text
    updated = resp.json()
    assert updated["id"] == plan["id"] and updated["revision"] == 2
    assert updated["status"] == "active"
    assert updated["gap_report_id"] == str(newer)

    # Completed activities are kept; the rest is replaced by revision 2.
    kept = [a for a in updated["activities"] if a["completed"]]
    assert {a["id"] for a in kept} == {a["id"] for a in done}
    assert all(a["revision"] == 1 for a in kept)
    pending = [a for a in updated["activities"] if not a["completed"]]
    assert pending and all(a["revision"] == 2 for a in pending)
    old_ids = {a["id"] for a in plan["activities"]} - {a["id"] for a in done}
    assert not old_ids & {a["id"] for a in pending}
    assert await env.count(StudyActivity, plan["id"]) == len(updated["activities"])

    # The remaining budget is re-planned around the new results.
    remaining = TOTAL - done_minutes
    assert sum(t["minutes"] for t in updated["plan"]["topics"]) == remaining
    assert updated["total_minutes"] == TOTAL
    assert updated["plan"]["start_date"] == (START + timedelta(days=1)).isoformat()
    calc_before = _topic(plan, topics["Calculus"])
    calc_after = _topic(updated, topics["Calculus"])
    assert calc_after["level"] == "medium" and calc_before["level"] == "weak"
    assert calc_after["minutes"] < calc_before["minutes"]

    changes = updated["changes"]
    assert changes["revision"] == 2
    assert changes["gap_report_id"] == {"from": str(report_id), "to": str(newer)}
    assert changes["completed_activities"] == 2
    assert changes["completed_minutes"] == done_minutes
    assert changes["remaining_minutes"] == remaining
    assert changes["replaced_pending"] == len(plan["activities"]) - 2
    assert changes["new_sessions"] == len(pending)
    assert str(topics["Calculus"]) in {c["topic_id"] for c in changes["topic_changes"]}
    assert updated["plan"]["history"] == [changes]

    # The stored plan matches the update response.
    detail = (await env.client.get(f"/api/plans/{plan['id']}", headers=headers)).json()
    assert detail["revision"] == 2 and detail["changes"] is None
    assert detail["activities"] == updated["activities"]


async def test_update_with_reanalyze_and_explicit_time(env: Env):
    user_id, headers, topics, report_id, plan = await _planned(env)
    env.clock.now += timedelta(hours=2)
    for _ in range(3):
        await env.quiz(user_id, topics["Calculus"], 1.0)

    resp = await env.client.put(f"/api/plans/{plan['id']}", headers=headers,
                                json={"reanalyze": True, "time_available": 120})
    assert resp.status_code == 200, resp.text
    updated = resp.json()
    assert updated["gap_report_id"] not in (None, str(report_id))
    assert _topic(updated, topics["Calculus"])["level"] == "medium"
    assert sum(t["minutes"] for t in updated["plan"]["topics"]) == 120
    assert updated["changes"]["remaining_minutes"] == 120


async def test_update_errors(env: Env):
    _, alice, _, _, plan = await _planned(env)
    bob_id, bob = await env.account("bob")
    await env.seed_results(bob_id)
    bob_report = await env.analyze(bob_id)

    # Another user's plan, or an unknown plan
    for headers, plan_id in ((bob, plan["id"]), (alice, str(uuid.uuid4()))):
        resp = await env.client.put(f"/api/plans/{plan_id}", json={}, headers=headers)
        assert resp.status_code == 404 and _code(resp) == "PLAN_NOT_FOUND", resp.text
    # Another user's gap report
    resp = await env.client.put(f"/api/plans/{plan['id']}", headers=alice,
                                json={"gap_report_id": str(bob_report)})
    assert resp.status_code == 404 and _code(resp) == "GAP_REPORT_NOT_FOUND", resp.text
    # Schema errors
    for body in ({"time_available": -1}, {"daily_minutes": 0}, {"unknown": 1}):
        resp = await env.client.put(f"/api/plans/{plan['id']}", json=body, headers=alice)
        assert resp.status_code == 422 and isinstance(resp.json()["detail"], list), body

    detail = (await env.client.get(f"/api/plans/{plan['id']}", headers=alice)).json()
    assert detail["revision"] == 1 and detail["activities"] == plan["activities"]


async def test_update_of_completed_plan_is_rejected(env: Env):
    _, headers, _, _, plan = await _planned(env)
    for a in plan["activities"]:
        assert (await env.complete(headers, plan["id"], a["id"])).status_code == 200

    resp = await env.client.put(f"/api/plans/{plan['id']}", json={}, headers=headers)
    assert resp.status_code == 422 and _code(resp) == "INVALID_PLAN_REQUEST", resp.text
    detail = (await env.client.get(f"/api/plans/{plan['id']}", headers=headers)).json()
    assert detail["status"] == "completed" and detail["revision"] == 1


# --------------------------------------------------------------------------- #
# 5. Authentication
# --------------------------------------------------------------------------- #


async def test_endpoints_require_a_valid_token(env: Env):
    pid, aid = uuid.uuid4(), uuid.uuid4()
    calls = (
        ("POST", "/api/plans/generate", {"time_available": 60}),
        ("GET", "/api/plans", None),
        ("GET", f"/api/plans/{pid}", None),
        ("PUT", f"/api/plans/{pid}", {}),
        ("POST", f"/api/plans/{pid}/activities/{aid}/complete", None),
    )
    for headers in ({}, {"Authorization": "Bearer not-a-jwt"}):
        for method, path, body in calls:
            resp = await env.client.request(method, path, json=body, headers=headers)
            assert resp.status_code == 401, (method, path, resp.text)
            assert resp.headers.get("www-authenticate") == "Bearer"

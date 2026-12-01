"""Tests for the gap analysis endpoints (task 16.1, Req 5.1-5.6).

The real router, ``GapReportService`` and ``GapAnalyzer`` (no chat model or
retrieval, so the deterministic fallbacks run) on in-memory SQLite, with a
controllable clock shared by the analyzer and the cache.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import AsyncIterator

import httpx
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy import func, select

from backend.ai.gap_analyzer import GapAnalyzer
from backend.api.dependencies import get_current_user
from backend.api.routes import gaps as gap_routes
from backend.models.analytics import GapReport
from backend.services.gap_service import GapReportService, get_gap_report_service
from tests.unit.test_gap_analyzer_service import MID_MISCONCEPTION, seed
from tests.unit.test_gap_performance import T0, Seeder, session  # noqa: F401 - fixture

TTL = 3600


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2024, 2, 1, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now


@pytest_asyncio.fixture
async def env(session) -> AsyncIterator[dict]:  # noqa: F811
    w = await seed(session)
    clock = Clock()
    state = {"user": w["me"]}
    app = FastAPI()
    app.include_router(gap_routes.router, prefix="/api")
    app.dependency_overrides[get_current_user] = lambda: state["user"]
    app.dependency_overrides[get_gap_report_service] = lambda: GapReportService(
        GapAnalyzer(session, now=clock, sleep=_no_sleep), ttl_seconds=TTL, now=clock)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        yield {"client": client, "session": session, "clock": clock, "state": state, **w}


async def _no_sleep(_: float) -> None:
    return None


async def report_count(session) -> int:
    return await session.scalar(select(func.count()).select_from(GapReport))


def topic_entry(report: dict, topic) -> dict:
    return next(t for t in report["topics"] if t["topic_id"] == str(topic.id))


# --------------------------------------------------------------------------- #
# /api/gaps/analysis
# --------------------------------------------------------------------------- #


async def test_analysis_miss_then_hit(env):
    client, session = env["client"], env["session"]
    resp = await client.get("/api/gaps/analysis")
    assert resp.status_code == 200, resp.text
    data = resp.json()
    report, cache = data["report"], data["cache"]
    assert cache["cached"] is False and cache["source"] == "computed"
    assert cache["gap_report_id"] is not None
    assert resp.headers["cache-control"] == f"private, max-age={TTL}"
    assert report["weak_topic_ids"] == [str(env["weak"].id)]
    assert report["medium_topic_ids"] == [str(env["mid"].id)]
    assert report["strong_topic_ids"] == [str(env["strong"].id)]
    weak = topic_entry(report, env["weak"])
    assert weak["level"] == "weak" and weak["evidence"] and weak["explanation"]
    assert weak["trend"]["direction"] == "improving"
    assert isinstance(weak["misconceptions"], list)
    assert report["recommendations"] and all(r["reason"] for r in report["recommendations"])
    assert await report_count(session) == 1

    env["clock"].now += timedelta(minutes=10)
    again = await client.get("/api/gaps/analysis")
    assert again.status_code == 200
    hit = again.json()
    assert hit["cache"]["cached"] is True and hit["cache"]["source"] == "cache"
    assert hit["cache"]["gap_report_id"] == cache["gap_report_id"]
    assert hit["report"] == report
    assert again.headers["cache-control"] == f"private, max-age={TTL - 600}"
    assert await report_count(session) == 1


async def test_refresh_forces_recompute(env):
    client, session = env["client"], env["session"]
    first = (await client.get("/api/gaps/analysis")).json()
    resp = await client.get("/api/gaps/analysis", params={"refresh": "true"})
    data = resp.json()
    assert data["cache"]["cached"] is False
    assert data["cache"]["gap_report_id"] != first["cache"]["gap_report_id"]
    assert await report_count(session) == 2


async def test_cache_expires_after_ttl(env):
    client, clock = env["client"], env["clock"]
    first = (await client.get("/api/gaps/analysis")).json()
    clock.now += timedelta(seconds=TTL)
    data = (await client.get("/api/gaps/analysis")).json()
    assert data["cache"]["cached"] is False
    assert data["cache"]["gap_report_id"] != first["cache"]["gap_report_id"]


async def test_new_evaluated_answer_invalidates_cache(env):
    client, session, clock = env["client"], env["session"], env["clock"]
    first = (await client.get("/api/gaps/analysis")).json()
    assert first["report"]["summary"]["answers"] == 9

    # An answer evaluated after the report was generated
    clock.now += timedelta(minutes=5)
    s = Seeder(session)
    q = await s.question(env["me"], env["weak"])
    att = await s.attempt(env["me"], 3)
    ans = await s.answer(att, q, 1.0)
    ans.evaluated_at = clock.now
    await session.commit()

    data = (await client.get("/api/gaps/analysis")).json()
    assert data["cache"]["cached"] is False
    assert data["report"]["summary"]["answers"] == 10
    # The new report is fresh again
    assert (await client.get("/api/gaps/analysis")).json()["cache"]["cached"] is True


async def test_filtered_analysis_is_not_cached_or_stored(env):
    client, session = env["client"], env["session"]
    await client.get("/api/gaps/analysis")
    resp = await client.get("/api/gaps/analysis",
                            params={"topic_ids": [str(env["weak"].id), str(env["mid"].id)],
                                    "completed_only": "true"})
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["cache"] == {"cached": False, "source": "uncached", "gap_report_id": None,
                             "generated_at": data["cache"]["generated_at"],
                             "expires_at": None}
    assert resp.headers["cache-control"] == "private, no-cache"
    assert {t["topic_id"] for t in data["report"]["topics"]} == {
        str(env["weak"].id), str(env["mid"].id)}
    assert data["report"]["filters"]["completed_only"] is True
    assert await report_count(session) == 1
    # The unfiltered cache is still used afterwards
    assert (await client.get("/api/gaps/analysis")).json()["cache"]["cached"] is True


async def test_analysis_time_range(env):
    resp = await env["client"].get("/api/gaps/analysis",
                                   params={"since": (T0 + timedelta(days=1)).isoformat()})
    assert resp.status_code == 200, resp.text
    assert resp.json()["report"]["summary"]["attempts"] == 2


async def test_analysis_errors(env):
    client = env["client"]
    resp = await client.get("/api/gaps/analysis", params={"topic_ids": [str(env["foreign"].id)]})
    assert resp.status_code == 404
    assert resp.json()["detail"]["code"] == "TOPICS_NOT_FOUND"

    resp = await client.get("/api/gaps/analysis", params={
        "since": "2024-01-05T00:00:00Z", "until": "2024-01-01T00:00:00Z"})
    assert resp.status_code == 422
    assert resp.json()["detail"]["code"] == "INVALID_GAP_REQUEST"

    assert (await client.get("/api/gaps/analysis",
                             params={"topic_ids": "nope"})).status_code == 422
    assert (await client.get("/api/gaps/analysis",
                             params={"since": "yesterday"})).status_code == 422


async def test_no_data_user_gets_empty_report(env):
    env["state"]["user"] = await Seeder(env["session"]).user()
    await env["session"].commit()
    data = (await env["client"].get("/api/gaps/analysis")).json()
    assert data["report"]["has_data"] is False and data["report"]["topics"] == []
    assert data["report"]["warnings"]


# --------------------------------------------------------------------------- #
# /api/gaps/trends
# --------------------------------------------------------------------------- #


async def test_trends_default_and_filtered(env):
    client, session = env["client"], env["session"]
    resp = await client.get("/api/gaps/trends")
    assert resp.status_code == 200, resp.text
    data = resp.json()
    by_id = {t["topic_id"]: t for t in data["topics"]}
    assert set(by_id) == {str(env["weak"].id), str(env["mid"].id), str(env["strong"].id)}
    assert by_id[str(env["weak"].id)]["trend"]["direction"] == "improving"
    assert by_id[str(env["weak"].id)]["trend"]["n_points"] == 3
    assert data["overall_trend"]["n_points"] == 3
    assert await report_count(session) == 0

    resp = await client.get("/api/gaps/trends", params={
        "topic_ids": [str(env["untouched"].id), str(env["foreign"].id)]})
    data = resp.json()
    assert [t["topic_id"] for t in data["topics"]] == [str(env["untouched"].id)]
    assert data["topics"][0]["trend"]["direction"] == "insufficient_data"
    assert data["warnings"]  # the foreign topic was ignored

    resp = await client.get("/api/gaps/trends", params={"topic_ids": [str(env["foreign"].id)]})
    assert resp.status_code == 404
    assert resp.json()["detail"]["code"] == "TOPICS_NOT_FOUND"


# --------------------------------------------------------------------------- #
# /api/gaps/topics/{topic_id}
# --------------------------------------------------------------------------- #


async def test_topic_detail_from_cached_report(env):
    client = env["client"]
    analysis = (await client.get("/api/gaps/analysis")).json()
    report_id = analysis["cache"]["gap_report_id"]

    resp = await client.get(f"/api/gaps/topics/{env['weak'].id}")
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["cache"]["cached"] is True and data["cache"]["gap_report_id"] == report_id
    assert data["topic"] == topic_entry(analysis["report"], env["weak"])
    assert data["recommendations"]
    assert all(str(env["weak"].id) in r["topic_ids"] for r in data["recommendations"])

    # A medium topic has no misconceptions in the report; they are added
    data = (await client.get(f"/api/gaps/topics/{env['mid'].id}")).json()
    assert data["cache"]["cached"] is True
    assert MID_MISCONCEPTION in [m["description"] for m in data["topic"]["misconceptions"]]


async def test_topic_detail_computed_without_fresh_report(env):
    client, session = env["client"], env["session"]
    resp = await client.get(f"/api/gaps/topics/{env['mid'].id}")
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["cache"]["cached"] is False and data["cache"]["source"] == "uncached"
    assert resp.headers["cache-control"] == "private, no-cache"
    assert data["topic"]["level"] == "medium" and data["topic"]["evidence"]
    assert MID_MISCONCEPTION in [m["description"] for m in data["topic"]["misconceptions"]]
    assert await report_count(session) == 0

    # A topic without answers is not in the cached report: computed
    await client.get("/api/gaps/analysis")
    data = (await client.get(f"/api/gaps/topics/{env['untouched'].id}")).json()
    assert data["cache"]["cached"] is False
    assert data["topic"]["level"] == "insufficient_data"
    assert data["topic"]["misconceptions"] == []


async def test_topic_detail_errors(env):
    client = env["client"]
    for tid in (env["foreign"].id, uuid.uuid4()):
        resp = await client.get(f"/api/gaps/topics/{tid}")
        assert resp.status_code == 404
        assert resp.json()["detail"]["code"] == "TOPICS_NOT_FOUND"
    assert (await client.get("/api/gaps/topics/not-a-uuid")).status_code == 422


# --------------------------------------------------------------------------- #
# Auth and wiring
# --------------------------------------------------------------------------- #


async def test_requires_authentication():
    app = FastAPI()
    app.include_router(gap_routes.router, prefix="/api")
    app.dependency_overrides[get_gap_report_service] = lambda: None
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        for path in ("/api/gaps/analysis", "/api/gaps/trends",
                     f"/api/gaps/topics/{uuid.uuid4()}"):
            assert (await client.get(path)).status_code == 401


def test_routes_are_registered_in_main_app():
    from backend.main import app

    paths = {getattr(r, "path", None) for r in app.routes}
    assert {"/api/gaps/analysis", "/api/gaps/trends", "/api/gaps/topics/{topic_id}"} <= paths

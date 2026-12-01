"""API tests for the dashboard endpoints (task 21.3, Req 8.1-8.4).

Requests go through the real application with real auth; only infrastructure
is replaced (see ``test_dashboard_endpoints_smoke.py``, whose ``env`` fixture
and helpers are reused here).

Seed (``Env.seed``; attempts on days 0, 7, 14 completing 30 minutes after they
start, clock at day 20, strong threshold 71, weak threshold 40):

========  ===============  ======================================================
Topic     Scores           Derived values
========  ===============  ======================================================
Up        20 / 50 / 90     mean 53.3333 (medium), change +70, slope 35, up weak->strong
Flat      30 / 30 / 30     mean 30 (weak), change 0, stable, needs attention + stagnant
Down      90 / 60 / 30     mean 60 (medium), change -60, slope -30, down strong->weak
Top       100 (day 14)     one attempt: strong, no change/rate, low confidence
========  ===============  ======================================================

Overall attempt means: 46.6667, 46.6667, 62.5 (change 15.8333, slope 7.91665,
r^2 0.75). Ten answers, mean 53.0. Last attempt is 5.9792 days before the clock.
"""

import uuid
from datetime import datetime, timedelta, timezone
from types import MappingProxyType, SimpleNamespace
from typing import Optional, Sequence

import pytest
from fastapi import Depends
from sqlalchemy import delete, text

import backend.core.permissions as permissions
from backend.core.permissions import Permission
from backend.database.base import get_db_session
from backend.main import app
from backend.models.analytics import ActivityType, StudyActivity
from backend.models.quiz import AttemptStatus
from backend.models.user import User, UserRole
from backend.services.dashboard_service import (
    MSG_INTERNAL,
    DashboardService,
    DashboardServiceError,
    DashboardUnavailableError,
    DashboardValidationError,
    get_dashboard_service,
)
from tests.api.test_dashboard_endpoints_smoke import (  # noqa: F401
    NOW,
    Env,
    _code,
    env,
)
from tests.unit.test_gap_performance import T0, Seeder

ENDPOINTS = ["overview", "topics", "trends", "insights"]

# Attempt times of the seed: completed 30 minutes after they start
A1, A2, A3 = (T0 + timedelta(days=d, minutes=30) for d in (0, 7, 14))


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def when(value: str) -> datetime:
    """Parse a datetime of a response; naive values are UTC."""
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def iso(value: datetime) -> str:
    return value.isoformat()


def named(items: Sequence[dict], key: str = "topic_name") -> dict[str, dict]:
    return {item[key]: item for item in items}


def scores(series: dict) -> list[float]:
    return [p["score_pct"] for p in series["points"]]


async def ok(env: Env, path: str, headers: dict[str, str], **params) -> dict:
    resp = await env.get(path, headers, **params)
    assert resp.status_code == 200, resp.text
    return resp.json()


async def make_topics(env: Env, user_id: uuid.UUID, *names: str) -> dict[str, uuid.UUID]:
    user = SimpleNamespace(id=user_id)
    async with env.factory() as session:
        s = Seeder(session)
        topics = {name: (await s.topic(user, name)).id for name in names}
        await session.commit()
    return topics


async def add_results(
    env: Env,
    user_id: uuid.UUID,
    topic_ids: dict[str, uuid.UUID],
    rows: Sequence[tuple[float, dict[str, float]]],
    status: AttemptStatus = AttemptStatus.COMPLETED,
) -> None:
    """One attempt per ``(day, {topic name: score})`` row, one answer per topic."""
    user = SimpleNamespace(id=user_id)
    async with env.factory() as session:
        s = Seeder(session)
        questions = {name: await s.question(user, SimpleNamespace(id=tid))
                     for name, tid in topic_ids.items()}
        for day, values in rows:
            attempt = await s.attempt(user, day, status=status)
            for name, value in values.items():
                await s.answer(attempt, questions[name], value)
        await session.commit()


async def add_study(env: Env, user_id: uuid.UUID, topic_id: uuid.UUID, day: float,
                    minutes: Optional[int]) -> None:
    async with env.factory() as session:
        session.add(StudyActivity(
            id=uuid.uuid4(), user_id=user_id, topic_id=topic_id,
            activity_type=ActivityType.STUDY, completed_at=T0 + timedelta(days=day),
            duration_minutes=minutes, metadata_={}))
        await session.commit()


async def seeded(env: Env, name: str = "alice"):
    user_id, headers = await env.account(name)
    return user_id, headers, await env.seed(user_id)


async def seeded_with_study(env: Env):
    """Seed plus study: Up 30 (day 3), 60 (day 10), untimed (day 11); Top 15 (day 1)."""
    user_id, headers, ids = await seeded(env)
    await add_study(env, user_id, ids["Up"], 3, 30)
    await add_study(env, user_id, ids["Up"], 10, 60)
    await add_study(env, user_id, ids["Up"], 11, None)
    await add_study(env, user_id, ids["Top"], 1, 15)
    return user_id, headers, ids


# --------------------------------------------------------------------------- #
# Metric calculations (Req 8.2, 8.3)
# --------------------------------------------------------------------------- #


async def test_overview_exact_metrics(env: Env):
    _, headers, ids = await seeded(env)
    body = await ok(env, "/overview", headers)

    assert body["has_data"] is True
    assert when(body["generated_at"]) == NOW
    assert body["filters"] == {"topic_ids": None, "since": None, "until": None,
                               "completed_only": False}

    perf = body["performance"]
    assert perf["overall_score_pct"] == pytest.approx(53.0)  # 5.3 / 10 answers
    assert perf["total_answered"] == 10 and perf["attempts"] == 3
    assert perf["overall_baseline_pct"] == pytest.approx(46.6667, abs=1e-4)
    assert perf["overall_current_pct"] == pytest.approx(62.5)
    assert perf["overall_change_pct"] == pytest.approx(15.8333, abs=1e-4)
    trend = perf["overall_trend"]
    assert trend["direction"] == "improving" and trend["n_points"] == 3
    assert trend["slope"] == pytest.approx(7.91665, abs=1e-3)
    assert trend["r_squared"] == pytest.approx(0.75, abs=1e-3)
    assert trend["span_days"] == pytest.approx(14.0)
    assert trend["recent_scores"] == pytest.approx([46.6667, 46.6667, 62.5], abs=1e-4)

    dist = body["topic_distribution"]
    assert dist["total_topics"] == 4
    assert dist["counts"] == {"weak": 1, "medium": 2, "strong": 1, "insufficient_data": 0}
    assert dist["percentages"] == {"weak": 25.0, "medium": 50.0, "strong": 25.0,
                                   "insufficient_data": 0.0}

    imp = body["improvement"]
    assert imp["tracked_topics"] == 3  # Top has a single attempt
    assert imp["significant_improvements"] == 1 and imp["significant_declines"] == 1
    assert imp["average_change_pct"] == pytest.approx(3.3333, abs=1e-4)  # (70 - 60 + 0) / 3
    assert imp["average_remaining_gap_pct"] == pytest.approx(20.5)  # (0 + 41 + 41 + 0) / 4
    assert imp["most_improved_topic"] == {"topic_id": str(ids["Up"]), "topic_name": "Up"}
    assert imp["most_declined_topic"] == {"topic_id": str(ids["Down"]), "topic_name": "Down"}

    assert body["attention"] == {"needs_attention": 2, "stagnant": 1}  # Down, Flat; Flat
    assert body["study"] == {
        "tracking_enabled": False, "total_study_minutes": 0, "activities_completed": 0,
        "untimed_activities": 0, "correlation": None, "direction": "none", "strength": None,
    }


async def test_topics_exact_levels_and_remaining_gaps(env: Env):
    _, headers, ids = await seeded(env)
    body = await ok(env, "/topics", headers)

    assert body["has_data"] is True and body["total_topics"] == 4
    assert body["total_answered"] == 10
    assert body["overall_score_pct"] == pytest.approx(53.0)
    assert body["counts"] == {"weak": 1, "medium": 2, "strong": 1, "insufficient_data": 0}
    assert body["percentages"] == {"weak": 25.0, "medium": 50.0, "strong": 25.0,
                                   "insufficient_data": 0.0}
    levels = body["levels"]
    assert list(levels) == ["weak", "medium", "strong", "insufficient_data"]
    assert levels["insufficient_data"] == []

    flat = levels["weak"][0]
    assert flat == {
        "topic_id": str(ids["Flat"]), "topic_name": "Flat", "score_pct": pytest.approx(30.0),
        "answered": 3, "level": "weak", "low_confidence": False,
        "remaining_gap_pct": pytest.approx(41.0),
    }
    # Lowest score first within a level
    assert [(t["topic_name"], t["score_pct"], t["remaining_gap_pct"])
            for t in levels["medium"]] == [
        ("Up", pytest.approx(53.3333, abs=1e-4), pytest.approx(17.6667, abs=1e-4)),
        ("Down", pytest.approx(60.0), pytest.approx(11.0)),
    ]
    top = levels["strong"][0]
    assert top["topic_name"] == "Top" and top["answered"] == 1
    assert top["level"] == "strong" and top["low_confidence"] is True  # fewer than 3 answers
    assert top["remaining_gap_pct"] == 0.0

    # Strong topics have no gap; the largest gap comes first
    assert [(g["topic_name"], g["remaining_gap_pct"]) for g in body["remaining_gaps"]] == [
        ("Flat", pytest.approx(41.0)),
        ("Up", pytest.approx(17.6667, abs=1e-4)),
        ("Down", pytest.approx(11.0)),
    ]


async def test_topics_for_selected_topics_and_untouched_topic(env: Env):
    user_id, headers, ids = await seeded(env)
    untouched = (await make_topics(env, user_id, "Untouched"))["Untouched"]

    body = await ok(env, "/topics", headers, topic_ids=[str(ids["Up"]), str(ids["Top"])])
    assert body["total_topics"] == 2 and body["total_answered"] == 4
    assert body["overall_score_pct"] == pytest.approx(65.0)  # (0.2 + 0.5 + 0.9 + 1.0) / 4
    assert body["counts"] == {"weak": 0, "medium": 1, "strong": 1, "insufficient_data": 0}
    assert [t["topic_name"] for t in body["remaining_gaps"]] == ["Up"]

    # A requested topic without answers is listed as insufficient data
    body = await ok(env, "/topics", headers, topic_ids=str(untouched))
    assert body["has_data"] is False and body["total_topics"] == 1
    assert body["counts"]["insufficient_data"] == 1
    assert [t["topic_name"] for t in body["levels"]["insufficient_data"]] == ["Untouched"]
    assert body["remaining_gaps"] == [] and body["overall_score_pct"] is None


async def test_trends_improvement_metrics_per_topic(env: Env):
    _, headers, _ = await seeded(env)
    body = await ok(env, "/trends", headers)
    imp = named(body["topics"])

    up = imp["Up"]["improvement"]
    assert up["attempts"] == 3
    assert (up["baseline_score_pct"], up["current_score_pct"]) == (
        pytest.approx(20.0), pytest.approx(90.0))
    assert up["change_pct"] == pytest.approx(70.0)
    assert up["rate_per_attempt"] == pytest.approx(35.0)
    assert up["rate_per_week"] == pytest.approx(35.0)  # 70 points over 14 days
    assert up["direction"] == "improving"
    assert (up["baseline_level"], up["current_level"], up["level_change"]) == (
        "weak", "strong", "up")
    assert up["remaining_gap_pct"] == 0.0
    assert up["significance"] == "significant_improvement"
    assert up["needs_attention"] is False and up["stagnant"] is False
    assert when(up["last_attempt_at"]) == A3
    assert up["days_since_last_attempt"] == pytest.approx(6 - 0.5 / 24, abs=1e-3)

    flat = imp["Flat"]["improvement"]
    assert flat["change_pct"] == pytest.approx(0.0)
    assert flat["rate_per_attempt"] == pytest.approx(0.0)
    assert flat["rate_per_week"] == pytest.approx(0.0)
    assert flat["direction"] == "stable"
    assert (flat["baseline_level"], flat["current_level"], flat["level_change"]) == (
        "weak", "weak", "same")
    assert flat["remaining_gap_pct"] == pytest.approx(41.0)
    assert flat["significance"] == "none"
    assert flat["needs_attention"] is True and flat["stagnant"] is True

    down = imp["Down"]["improvement"]
    assert down["change_pct"] == pytest.approx(-60.0)
    assert down["rate_per_attempt"] == pytest.approx(-30.0)
    assert down["rate_per_week"] == pytest.approx(-30.0)  # -60 points over 14 days
    assert down["direction"] == "declining"
    assert (down["baseline_level"], down["current_level"], down["level_change"]) == (
        "strong", "weak", "down")
    assert down["remaining_gap_pct"] == pytest.approx(41.0)
    assert down["significance"] == "significant_decline"
    assert down["needs_attention"] is True and down["stagnant"] is False

    top = imp["Top"]["improvement"]  # a single attempt gives no change or rate
    assert top["attempts"] == 1
    assert (top["baseline_score_pct"], top["current_score_pct"]) == (
        pytest.approx(100.0), pytest.approx(100.0))
    assert top["change_pct"] is None and top["rate_per_attempt"] is None
    assert top["rate_per_week"] is None and top["level_change"] is None
    assert top["direction"] == "insufficient_data"
    assert top["significance"] == "insufficient_data"
    assert top["remaining_gap_pct"] == 0.0
    assert top["needs_attention"] is False and top["stagnant"] is False

    summary = body["improvement_summary"]
    assert summary["tracked_topics"] == 3
    assert (summary["significant_improvements"], summary["significant_declines"]) == (1, 1)
    assert summary["most_improved_topic"]["topic_name"] == "Up"
    assert summary["most_declined_topic"]["topic_name"] == "Down"


async def test_level_changes_without_significance_and_stagnant_medium_topic(env: Env):
    user_id, headers = await env.account("heidi")
    ids = await make_topics(env, user_id, "Rise", "Fall", "Steady")
    await add_results(env, user_id, ids, [
        (0, {"Rise": 0.35, "Fall": 0.45, "Steady": 0.55}),
        (7, {"Rise": 0.40, "Fall": 0.40, "Steady": 0.55}),
        (14, {"Rise": 0.45, "Fall": 0.35, "Steady": 0.55}),
    ])
    topics = named((await ok(env, "/trends", headers))["topics"])

    rise = topics["Rise"]["improvement"]  # weak -> medium, +10: below the 15 point threshold
    assert rise["change_pct"] == pytest.approx(10.0)
    assert rise["rate_per_attempt"] == pytest.approx(5.0)
    assert rise["rate_per_week"] == pytest.approx(5.0)
    assert rise["level_change"] == "up" and rise["significance"] == "none"
    assert rise["direction"] == "improving" and rise["needs_attention"] is False

    fall = topics["Fall"]["improvement"]
    assert fall["change_pct"] == pytest.approx(-10.0)
    assert fall["level_change"] == "down" and fall["significance"] == "none"
    assert fall["direction"] == "declining" and fall["needs_attention"] is True

    steady = topics["Steady"]["improvement"]  # medium and flat: stagnant but not weak
    assert steady["level_change"] == "same" and steady["direction"] == "stable"
    assert steady["stagnant"] is True and steady["needs_attention"] is False

    insights = (await ok(env, "/insights", headers))["insights"]
    assert [(i["type"], i["severity"], i["topic_name"]) for i in insights] == [
        ("needs_attention", "high", "Fall"),
        ("level_down", "medium", "Fall"),
        ("stagnant", "medium", "Steady"),
        ("level_up", "info", "Rise"),
    ]
    stagnant = insights[2]["evidence"]
    assert stagnant["attempts"] == 3 and stagnant["direction"] == "stable"
    assert stagnant["rate_per_attempt"] == pytest.approx(0.0)
    assert insights[1]["evidence"]["baseline_level"] == "medium"
    assert insights[1]["evidence"]["current_level"] == "weak"
    assert insights[3]["evidence"]["current_level"] == "medium"


# --------------------------------------------------------------------------- #
# Trend analysis (Req 8.1)
# --------------------------------------------------------------------------- #


async def test_trends_per_topic_points_and_trend_values(env: Env):
    _, headers, _ = await seeded(env)
    body = await ok(env, "/trends", headers)
    assert body["has_data"] is True and body["attempts"] == 3
    assert body["target_score_pct"] == 71.0
    assert [t["topic_name"] for t in body["topics"]] == ["Down", "Flat", "Top", "Up"]
    topics = named(body["topics"])

    expected = {  # scores, direction, slope, r^2, change
        "Up": ([20, 50, 90], "improving", 35.0, 0.9932, 70.0),
        "Flat": ([30, 30, 30], "stable", 0.0, 1.0, 0.0),
        "Down": ([90, 60, 30], "declining", -30.0, 1.0, -60.0),
    }
    for name, (values, direction, slope, r2, change) in expected.items():
        series = topics[name]
        assert scores(series) == pytest.approx(values)
        assert [p["answered"] for p in series["points"]] == [1, 1, 1]
        trend = series["trend"]
        assert trend["direction"] == direction and trend["n_points"] == 3
        assert trend["slope"] == pytest.approx(slope)
        assert trend["r_squared"] == pytest.approx(r2, abs=1e-3)
        assert (trend["first_score"], trend["last_score"]) == (
            pytest.approx(values[0]), pytest.approx(values[-1]))
        assert trend["change"] == pytest.approx(change)
        assert trend["span_days"] == pytest.approx(14.0)
        assert trend["recent_scores"] == pytest.approx(values)
        assert [when(p["at"]) for p in series["points"]] == [A1, A2, A3]

    # Level and score of a topic come from all of its answers
    assert (topics["Up"]["level"], topics["Up"]["score_pct"]) == (
        "medium", pytest.approx(53.3333, abs=1e-4))
    assert (topics["Flat"]["level"], topics["Down"]["level"], topics["Top"]["level"]) == (
        "weak", "medium", "strong")

    top = topics["Top"]  # one attempt: not enough points for a trend
    assert scores(top) == pytest.approx([100.0])
    assert top["trend"] == {
        "direction": "insufficient_data", "n_points": 1, "slope": 0.0, "r_squared": 0.0,
        "first_score": pytest.approx(100.0), "last_score": pytest.approx(100.0),
        "change": None, "span_days": None, "recent_scores": [pytest.approx(100.0)],
    }


async def test_trends_overall_series(env: Env):
    _, headers, _ = await seeded(env)
    body = await ok(env, "/trends", headers)
    overall = body["overall"]

    assert scores(overall) == pytest.approx([46.6667, 46.6667, 62.5], abs=1e-4)
    assert [p["answered"] for p in overall["points"]] == [3, 3, 4]
    assert [when(p["at"]) for p in overall["points"]] == [A1, A2, A3]
    assert overall["baseline_pct"] == pytest.approx(46.6667, abs=1e-4)
    assert overall["current_pct"] == pytest.approx(62.5)
    assert overall["change_pct"] == pytest.approx(15.8333, abs=1e-4)
    trend = overall["trend"]
    assert trend["direction"] == "improving"
    assert trend["slope"] == pytest.approx(7.91665, abs=1e-3)
    assert trend["r_squared"] == pytest.approx(0.75, abs=1e-3)
    assert trend["change"] == pytest.approx(15.8333, abs=1e-4)
    assert (trend["first_score"], trend["last_score"]) == (
        pytest.approx(46.6667, abs=1e-4), pytest.approx(62.5))
    assert trend["span_days"] == pytest.approx(14.0)

    # Topic points refer to the same attempts as the overall points
    attempt_ids = [p["attempt_id"] for p in overall["points"]]
    assert len(set(attempt_ids)) == 3
    for series in body["topics"]:
        assert [p["attempt_id"] for p in series["points"]] == attempt_ids[-len(series["points"]):]


async def test_trends_for_selected_topics_only_use_their_answers(env: Env):
    _, headers, ids = await seeded(env)
    body = await ok(env, "/trends", headers, topic_ids=[str(ids["Up"]), str(ids["Down"])])
    assert [t["topic_name"] for t in body["topics"]] == ["Down", "Up"]
    # Attempt means of Up and Down only: (20 + 90) / 2, (50 + 60) / 2, (90 + 30) / 2
    assert scores(body["overall"]) == pytest.approx([55.0, 55.0, 60.0])
    assert body["overall"]["change_pct"] == pytest.approx(5.0)
    assert body["improvement_summary"]["tracked_topics"] == 2


async def test_trends_have_stable_direction_for_two_equal_points_and_noise(env: Env):
    user_id, headers = await env.account("ivan")
    ids = await make_topics(env, user_id, "Noisy", "Pair")
    await add_results(env, user_id, ids, [
        (0, {"Noisy": 0.1, "Pair": 0.5}),
        (3, {"Noisy": 0.9, "Pair": 0.5}),
        (6, {"Noisy": 0.1}),
        (9, {"Noisy": 0.9}),
    ])
    topics = named((await ok(env, "/trends", headers))["topics"])
    # Large slope but a poor fit (r^2 below 0.5) counts as stable
    assert topics["Noisy"]["trend"]["direction"] == "stable"
    assert topics["Noisy"]["trend"]["r_squared"] < 0.5
    assert topics["Pair"]["trend"]["direction"] == "stable"
    assert topics["Pair"]["trend"]["n_points"] == 2
    assert topics["Pair"]["improvement"]["stagnant"] is False  # needs three attempts


# --------------------------------------------------------------------------- #
# Date range, completed_only and topic filters
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("since", [
    iso(A2),  # inclusive lower bound
    "2024-01-08T12:30:00Z",
    "2024-01-08T12:30:00",  # naive is UTC
    "2024-01-08T14:30:00+02:00",  # same instant with an offset
])
async def test_since_is_inclusive_and_naive_is_utc(env: Env, since: str):
    _, headers, _ = await seeded(env)
    body = await ok(env, "/trends", headers, since=since)

    assert body["attempts"] == 2
    topics = named(body["topics"])
    assert [t["topic_name"] for t in body["topics"]] == ["Down", "Flat", "Top", "Up"]
    assert scores(topics["Up"]) == pytest.approx([50.0, 90.0])
    assert scores(topics["Down"]) == pytest.approx([60.0, 30.0])
    assert scores(topics["Flat"]) == pytest.approx([30.0, 30.0])
    assert scores(topics["Top"]) == pytest.approx([100.0])
    assert scores(body["overall"]) == pytest.approx([46.6667, 62.5], abs=1e-4)
    assert when(body["filters"]["since"]) == A2

    up = topics["Up"]["improvement"]  # 50 -> 90 over 7 days
    assert up["attempts"] == 2 and up["change_pct"] == pytest.approx(40.0)
    assert up["rate_per_attempt"] == pytest.approx(40.0)
    assert up["rate_per_week"] == pytest.approx(40.0)
    assert (up["baseline_level"], up["current_level"], up["level_change"]) == (
        "medium", "strong", "up")
    assert up["significance"] == "significant_improvement"
    assert topics["Up"]["trend"]["direction"] == "improving"
    down = topics["Down"]["improvement"]
    assert (down["baseline_level"], down["level_change"]) == ("medium", "down")
    assert down["significance"] == "significant_decline"
    # Two attempts are not enough to be stagnant, but Flat is still weak
    assert topics["Flat"]["improvement"]["stagnant"] is False
    assert topics["Flat"]["improvement"]["needs_attention"] is True


async def test_since_one_second_after_an_attempt_excludes_it(env: Env):
    _, headers, _ = await seeded(env)
    body = await ok(env, "/trends", headers, since=iso(A2 + timedelta(seconds=1)))
    assert body["attempts"] == 1
    assert {t["topic_name"]: scores(t) for t in body["topics"]} == {
        "Down": pytest.approx([30.0]), "Flat": pytest.approx([30.0]),
        "Top": pytest.approx([100.0]), "Up": pytest.approx([90.0]),
    }
    assert body["improvement_summary"]["tracked_topics"] == 0
    assert body["overall"]["change_pct"] is None

    overview = await ok(env, "/overview", headers, since=iso(A2 + timedelta(seconds=1)))
    assert overview["performance"]["total_answered"] == 4
    assert overview["performance"]["overall_score_pct"] == pytest.approx(62.5)
    assert overview["performance"]["overall_change_pct"] is None
    assert overview["improvement"]["average_change_pct"] is None
    assert overview["improvement"]["most_improved_topic"] is None

    insights = (await ok(env, "/insights", headers,
                         since=iso(A2 + timedelta(seconds=1))))["insights"]
    # One attempt: no trend yet, so weak topics still need attention
    assert [(i["type"], i["topic_name"]) for i in insights] == [
        ("needs_attention", "Down"), ("needs_attention", "Flat")]
    assert insights[0]["evidence"]["direction"] == "insufficient_data"


@pytest.mark.parametrize("until", [iso(A2), "2024-01-08T12:30:00Z", "2024-01-08T12:30:00"])
async def test_until_is_inclusive(env: Env, until: str):
    _, headers, _ = await seeded(env)
    body = await ok(env, "/trends", headers, until=until)

    assert body["attempts"] == 2
    topics = named(body["topics"])
    assert sorted(topics) == ["Down", "Flat", "Up"]  # Top was only answered on day 14
    assert scores(topics["Up"]) == pytest.approx([20.0, 50.0])
    assert scores(topics["Down"]) == pytest.approx([90.0, 60.0])
    up = topics["Up"]["improvement"]
    assert up["change_pct"] == pytest.approx(30.0)
    assert (up["baseline_level"], up["current_level"]) == ("weak", "medium")
    assert up["significance"] == "significant_improvement"
    down = topics["Down"]["improvement"]
    assert (down["baseline_level"], down["current_level"], down["level_change"]) == (
        "strong", "medium", "down")
    assert down["significance"] == "significant_decline"


async def test_until_one_second_before_an_attempt_excludes_it(env: Env):
    _, headers, _ = await seeded(env)
    body = await ok(env, "/trends", headers, until=iso(A2 - timedelta(seconds=1)))
    assert body["attempts"] == 1
    assert scores(named(body["topics"])["Up"]) == pytest.approx([20.0])

    overview = await ok(env, "/overview", headers, until=iso(A2 - timedelta(seconds=1)))
    assert overview["performance"]["total_answered"] == 3
    assert overview["topic_distribution"]["total_topics"] == 3


async def test_since_equal_until_selects_a_single_attempt(env: Env):
    _, headers, _ = await seeded(env)
    body = await ok(env, "/topics", headers, since=iso(A2), until=iso(A2))
    assert body["total_answered"] == 3
    assert {t["topic_name"]: t["level"] for lv in body["levels"].values() for t in lv} == {
        "Up": "medium", "Flat": "weak", "Down": "medium"}


async def test_date_window_in_the_middle_applies_to_every_endpoint(env: Env):
    _, headers, _ = await seeded(env)
    window = {"since": iso(T0 + timedelta(days=3)), "until": iso(T0 + timedelta(days=10))}
    # Only the attempt of day 7 is inside
    overview = await ok(env, "/overview", headers, **window)
    assert overview["performance"]["attempts"] == 1
    assert overview["performance"]["total_answered"] == 3
    assert overview["performance"]["overall_score_pct"] == pytest.approx(46.6667, abs=1e-4)
    topics = await ok(env, "/topics", headers, **window)
    assert topics["total_answered"] == 3 and topics["counts"]["strong"] == 0
    trends = await ok(env, "/trends", headers, **window)
    assert trends["attempts"] == 1 and len(trends["overall"]["points"]) == 1
    assert (await ok(env, "/insights", headers, **window))["has_data"] is True


@pytest.mark.parametrize("params", [
    {"since": "2024-02-01T00:00:00"},  # after every attempt
    {"until": "2023-12-31T00:00:00"},  # before every attempt
    {"topic_ids": str(uuid.uuid4())},  # a topic that does not exist
])
async def test_empty_selection_gives_empty_results(env: Env, params: dict):
    _, headers, _ = await seeded(env)

    overview = await ok(env, "/overview", headers, **params)
    assert overview["has_data"] is False
    perf = overview["performance"]
    assert perf["attempts"] == 0 and perf["total_answered"] == 0
    assert perf["overall_score_pct"] is None and perf["overall_change_pct"] is None
    assert perf["overall_trend"]["direction"] == "insufficient_data"
    assert perf["overall_trend"]["n_points"] == 0
    dist = overview["topic_distribution"]
    assert dist["total_topics"] == 0
    assert dist["counts"] == {"weak": 0, "medium": 0, "strong": 0, "insufficient_data": 0}
    assert dist["percentages"] == {"weak": 0.0, "medium": 0.0, "strong": 0.0,
                                   "insufficient_data": 0.0}
    assert overview["improvement"]["tracked_topics"] == 0
    assert overview["improvement"]["most_improved_topic"] is None
    assert overview["attention"] == {"needs_attention": 0, "stagnant": 0}

    topics = await ok(env, "/topics", headers, **params)
    assert topics["has_data"] is False and topics["total_topics"] == 0
    assert topics["overall_score_pct"] is None and topics["remaining_gaps"] == []
    assert all(v == [] for v in topics["levels"].values())

    trends = await ok(env, "/trends", headers, **params)
    assert trends["has_data"] is False and trends["attempts"] == 0
    assert trends["topics"] == [] and trends["overall"]["points"] == []
    assert trends["overall"]["baseline_pct"] is None
    assert trends["target_score_pct"] == 71.0

    insights = await ok(env, "/insights", headers, **params)
    assert insights["has_data"] is False and insights["total"] == 1
    assert insights["insights"][0]["type"] == "no_data"
    assert insights["insights"][0]["severity"] == "info"
    assert insights["counts_by_severity"] == {"high": 0, "medium": 0, "low": 0, "info": 1}


async def test_completed_only_excludes_attempts_in_progress(env: Env):
    user_id, headers, ids = await seeded(env)
    # An unfinished attempt on day 16 (time = start, there is no completion time)
    await add_results(env, user_id, {"Up": ids["Up"]}, [(16, {"Up": 1.0})],
                      status=AttemptStatus.IN_PROGRESS)

    everything = await ok(env, "/trends", headers)
    assert everything["attempts"] == 4
    up = named(everything["topics"])["Up"]
    assert scores(up) == pytest.approx([20.0, 50.0, 90.0, 100.0])
    assert when(up["points"][-1]["at"]) == T0 + timedelta(days=16)
    assert up["improvement"]["change_pct"] == pytest.approx(80.0)
    assert up["improvement"]["days_since_last_attempt"] == pytest.approx(4.0)
    assert scores(everything["overall"])[-1] == pytest.approx(100.0)

    for value in ("true", "1"):
        done = await ok(env, "/trends", headers, completed_only=value)
        assert done["filters"]["completed_only"] is True
        assert done["attempts"] == 3
        assert scores(named(done["topics"])["Up"]) == pytest.approx([20.0, 50.0, 90.0])

    for value in ("false", "0"):
        again = await ok(env, "/trends", headers, completed_only=value)
        assert again["filters"]["completed_only"] is False and again["attempts"] == 4

    overview = await ok(env, "/overview", headers)
    assert overview["performance"]["total_answered"] == 11
    overview = await ok(env, "/overview", headers, completed_only="true")
    assert overview["performance"]["total_answered"] == 10
    topics = await ok(env, "/topics", headers, completed_only="true")
    assert topics["total_answered"] == 10
    assert topics["overall_score_pct"] == pytest.approx(53.0)


async def test_topic_ids_repeated_and_filtered(env: Env):
    _, headers, ids = await seeded(env)
    picked = [str(ids["Flat"]), str(ids["Top"])]
    for endpoint in ("trends", "topics", "overview"):
        body = await ok(env, f"/{endpoint}", headers, topic_ids=picked)
        assert body["filters"]["topic_ids"] == picked
    topics = await ok(env, "/topics", headers, topic_ids=picked)
    assert topics["total_topics"] == 2 and topics["total_answered"] == 4
    trends = await ok(env, "/trends", headers, topic_ids=picked)
    assert [t["topic_name"] for t in trends["topics"]] == ["Flat", "Top"]

    insights = await ok(env, "/insights", headers, topic_ids=str(ids["Flat"]))
    assert [(i["type"], i["topic_name"]) for i in insights["insights"]] == [
        ("needs_attention", "Flat")]


async def test_unknown_and_foreign_topic_ids_are_ignored(env: Env):
    _, headers, ids = await seeded(env)
    other_id, _ = await env.account("judy")
    foreign = (await make_topics(env, other_id, "Foreign"))["Foreign"]
    await add_results(env, other_id, {"Foreign": foreign}, [(0, {"Foreign": 1.0})])
    unknown = uuid.uuid4()
    requested = [str(ids["Up"]), str(unknown), str(foreign)]

    body = await ok(env, "/topics", headers, topic_ids=requested)
    assert body["total_topics"] == 1 and body["total_answered"] == 3
    assert [t["topic_name"] for t in body["levels"]["medium"]] == ["Up"]
    assert body["filters"]["topic_ids"] == requested  # the echo shows the request
    trends = await ok(env, "/trends", headers, topic_ids=requested)
    assert [t["topic_name"] for t in trends["topics"]] == ["Up"]
    assert (await ok(env, "/overview", headers, topic_ids=requested))[
        "topic_distribution"]["total_topics"] == 1

    only_foreign = await ok(env, "/topics", headers, topic_ids=str(foreign))
    assert only_foreign["has_data"] is False and only_foreign["total_topics"] == 0


@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_filters_are_echoed_on_every_endpoint(env: Env, endpoint: str):
    _, headers, ids = await seeded(env)
    unknown = uuid.uuid4()
    resp = await env.get(f"/{endpoint}", headers,
                         topic_ids=[str(ids["Up"]), str(unknown)],
                         since="2024-01-08T14:30:00+02:00", until="2024-01-16T00:00:00",
                         completed_only="true")
    assert resp.status_code == 200, resp.text
    echo = resp.json()["filters"]
    assert echo["topic_ids"] == [str(ids["Up"]), str(unknown)]
    assert when(echo["since"]) == A2  # same instant
    assert when(echo["until"]) == datetime(2024, 1, 16, tzinfo=timezone.utc)
    assert echo["completed_only"] is True

    plain = (await env.get(f"/{endpoint}", headers)).json()["filters"]
    assert plain == {"topic_ids": None, "since": None, "until": None, "completed_only": False}


# --------------------------------------------------------------------------- #
# Insights (Req 8.4)
# --------------------------------------------------------------------------- #


async def test_insights_ranking_priorities_and_evidence(env: Env):
    _, headers, ids = await seeded(env)
    body = await ok(env, "/insights", headers)

    assert body["has_data"] is True and body["total"] == 5
    items = body["insights"]
    assert [(i["priority"], i["type"], i["severity"], i["topic_name"]) for i in items] == [
        (1, "needs_attention", "high", "Down"),
        (2, "needs_attention", "high", "Flat"),
        (3, "significant_decline", "high", "Down"),
        (4, "significant_improvement", "info", "Up"),
        (5, "overall_progress", "info", None),
    ]
    assert body["counts_by_severity"] == {"high": 3, "medium": 0, "low": 0, "info": 2}
    assert [i["topic_id"] for i in items] == [
        str(ids["Down"]), str(ids["Flat"]), str(ids["Down"]), str(ids["Up"]), None]
    assert all(i["message"] for i in items)
    assert "Down" in items[0]["message"] and "Flat" in items[1]["message"]

    down_attention = items[0]["evidence"]
    assert down_attention["attempts"] == 3
    assert down_attention["baseline_score_pct"] == pytest.approx(90.0)
    assert down_attention["current_score_pct"] == pytest.approx(30.0)
    assert down_attention["change_pct"] == pytest.approx(-60.0)
    assert down_attention["remaining_gap_pct"] == pytest.approx(41.0)
    assert down_attention["direction"] == "declining"
    assert down_attention["stagnant"] is False

    flat = items[1]["evidence"]  # stagnant weak topic: one insight, not two
    assert flat["direction"] == "stable" and flat["stagnant"] is True
    assert flat["change_pct"] == pytest.approx(0.0)
    assert "has not improved over 3 attempts" in items[1]["message"]
    assert not any(i["type"] == "stagnant" for i in items)

    decline = items[2]["evidence"]
    assert decline["rate_per_attempt"] == pytest.approx(-30.0)
    assert decline["rate_per_week"] == pytest.approx(-30.0)
    assert decline["significance"] == "significant_decline"
    assert "60.0 points" in items[2]["message"]

    gain = items[3]["evidence"]
    assert gain["change_pct"] == pytest.approx(70.0)
    assert gain["rate_per_attempt"] == pytest.approx(35.0)
    assert gain["significance"] == "significant_improvement"
    assert "70.0 points" in items[3]["message"]

    overall = items[4]["evidence"]
    assert overall["overall_baseline_pct"] == pytest.approx(46.6667, abs=1e-4)
    assert overall["overall_current_pct"] == pytest.approx(62.5)
    assert overall["overall_change_pct"] == pytest.approx(15.8333, abs=1e-4)
    assert overall["significant_change_pct"] == pytest.approx(15.0)


async def test_insights_inactive_weak_topics_with_the_fixed_clock(env: Env):
    _, headers, _ = await seeded(env)
    # Until the first attempt: the last attempt of every topic is ~20 days before the clock
    body = await ok(env, "/insights", headers, until=iso(A1))
    items = body["insights"]
    assert [(i["type"], i["severity"], i["topic_name"]) for i in items] == [
        ("needs_attention", "high", "Flat"),
        ("needs_attention", "high", "Up"),
        ("inactive", "medium", "Flat"),
        ("inactive", "medium", "Up"),
    ]  # Down scored 90 and is strong, so it is not inactive
    for item in items[2:]:
        assert item["evidence"]["days_since_last_attempt"] == pytest.approx(
            20 - 0.5 / 24, abs=1e-3)
        assert item["evidence"]["current_level"] == "weak"
        assert item["evidence"]["attempts"] == 1
    assert "20 days" in items[2]["message"]
    assert body["counts_by_severity"] == {"high": 2, "medium": 2, "low": 0, "info": 0}

    # Recent attempts are not inactive
    recent = await ok(env, "/insights", headers)
    assert not any(i["type"] == "inactive" for i in recent["insights"])


async def test_insights_inactive_and_almost_there_for_medium_topics(env: Env):
    user_id, headers = await env.account("karl")
    ids = await make_topics(env, user_id, "Old", "Close")
    await add_results(env, user_id, {"Old": ids["Old"]}, [(2, {"Old": 0.5})])
    await add_results(env, user_id, {"Close": ids["Close"]}, [(15, {"Close": 0.64})])

    body = await ok(env, "/insights", headers)
    assert [(i["priority"], i["type"], i["severity"], i["topic_name"])
            for i in body["insights"]] == [
        (1, "inactive", "low", "Old"),  # medium topics are only low priority
        (2, "almost_there", "low", "Close"),
    ]
    inactive, close = body["insights"]
    assert inactive["evidence"]["days_since_last_attempt"] == pytest.approx(
        18 - 0.5 / 24, abs=1e-3)
    assert inactive["evidence"]["current_level"] == "medium"
    assert close["evidence"]["remaining_gap_pct"] == pytest.approx(7.0)  # 71 - 64
    assert close["evidence"]["current_score_pct"] == pytest.approx(64.0)
    assert body["counts_by_severity"] == {"high": 0, "medium": 0, "low": 2, "info": 0}


async def test_insights_with_a_single_topic_selected(env: Env):
    _, headers, ids = await seeded(env)
    body = await ok(env, "/insights", headers, topic_ids=str(ids["Up"]))
    assert [(i["type"], i["topic_name"]) for i in body["insights"]] == [
        ("significant_improvement", "Up"), ("overall_progress", None)]
    # Up alone: overall 20 -> 90
    assert body["insights"][1]["evidence"]["overall_change_pct"] == pytest.approx(70.0)


# --------------------------------------------------------------------------- #
# Study time (Req 8.4, 8.5 through the dashboard)
# --------------------------------------------------------------------------- #


async def test_overview_study_summary(env: Env):
    _, headers, _ = await seeded_with_study(env)
    study = (await ok(env, "/overview", headers))["study"]

    assert study["tracking_enabled"] is True
    assert study["total_study_minutes"] == 105  # 30 + 60 + 15; the untimed one adds none
    assert study["activities_completed"] == 4
    assert study["untimed_activities"] == 1
    # Six intervals: Up 30 and 60 minutes with +30 and +40, the others 0 minutes
    assert study["correlation"] == pytest.approx(0.8576, abs=1e-3)
    assert study["direction"] == "positive" and study["strength"] == "strong"


async def test_study_summary_with_topic_filter_has_too_few_intervals(env: Env):
    _, headers, ids = await seeded_with_study(env)
    study = (await ok(env, "/overview", headers, topic_ids=str(ids["Up"])))["study"]
    assert study["tracking_enabled"] is True
    assert study["total_study_minutes"] == 90 and study["activities_completed"] == 3
    assert study["untimed_activities"] == 1
    # Two intervals are fewer than the three needed for a correlation
    assert study["correlation"] is None
    assert study["direction"] == "none" and study["strength"] is None

    insights = (await ok(env, "/insights", headers, topic_ids=str(ids["Up"])))["insights"]
    assert not any(i["type"].startswith("study_time") for i in insights)

    top = (await ok(env, "/overview", headers, topic_ids=str(ids["Top"])))["study"]
    assert top["total_study_minutes"] == 15 and top["activities_completed"] == 1


async def test_study_summary_respects_the_date_range(env: Env):
    _, headers, _ = await seeded_with_study(env)
    # From day 5: the activities of day 1 and 3 drop out, as does the first attempt
    study = (await ok(env, "/overview", headers,
                      since=iso(T0 + timedelta(days=5))))["study"]
    assert study["total_study_minutes"] == 60
    assert study["activities_completed"] == 2 and study["untimed_activities"] == 1
    # Three intervals (Up 60 minutes +40, Flat 0 +0, Down 0 -30)
    assert study["correlation"] == pytest.approx(0.9042, abs=1e-3)
    assert study["direction"] == "positive" and study["strength"] == "strong"

    none = (await ok(env, "/overview", headers, since="2024-02-01T00:00:00"))["study"]
    assert none["tracking_enabled"] is False and none["total_study_minutes"] == 0


async def test_insight_study_time_effective(env: Env):
    _, headers, _ = await seeded_with_study(env)
    body = await ok(env, "/insights", headers)

    assert body["total"] == 6
    last = body["insights"][-1]
    assert (last["priority"], last["type"], last["severity"]) == (6, "study_time_effective",
                                                                  "info")
    assert last["topic_id"] is None and last["topic_name"] is None
    assert "strong correlation" in last["message"]
    ev = last["evidence"]
    assert ev["correlation"] == pytest.approx(0.8576, abs=1e-3)
    assert ev["strength"] == "strong" and ev["intervals"] == 6
    assert ev["total_study_minutes"] == 105
    assert ev["average_change_with_study"] == pytest.approx(35.0)
    assert ev["average_change_without_study"] == pytest.approx(-15.0)
    assert body["counts_by_severity"] == {"high": 3, "medium": 0, "low": 0, "info": 3}


async def test_insight_study_time_ineffective(env: Env):
    user_id, headers, ids = await seeded(env)
    # Studying the declining topic did not help: negative correlation
    await add_study(env, user_id, ids["Down"], 3, 60)
    await add_study(env, user_id, ids["Down"], 10, 60)
    body = await ok(env, "/insights", headers)

    assert [(i["priority"], i["type"], i["severity"]) for i in body["insights"]] == [
        (1, "needs_attention", "high"), (2, "needs_attention", "high"),
        (3, "significant_decline", "high"), (4, "study_time_ineffective", "low"),
        (5, "significant_improvement", "info"), (6, "overall_progress", "info"),
    ]
    item = body["insights"][3]
    assert "negative correlation" in item["message"]
    assert item["evidence"]["correlation"] == pytest.approx(-0.838, abs=2e-3)
    assert item["evidence"]["strength"] == "strong"
    assert item["evidence"]["total_study_minutes"] == 120
    assert body["counts_by_severity"] == {"high": 3, "medium": 0, "low": 1, "info": 2}

    study = (await ok(env, "/overview", headers))["study"]
    assert study["direction"] == "negative" and study["strength"] == "strong"


# --------------------------------------------------------------------------- #
# Cache headers and per-user isolation
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_cache_control_header(env: Env, endpoint: str):
    _, headers, _ = await seeded(env)
    resp = await env.get(f"/{endpoint}", headers)
    assert resp.status_code == 200
    assert resp.headers["cache-control"] == "private, no-cache"

    _, empty_headers = await env.account("empty")
    resp = await env.get(f"/{endpoint}", empty_headers)
    assert resp.status_code == 200
    assert resp.headers["cache-control"] == "private, no-cache"


async def test_users_see_only_their_own_results_and_study(env: Env):
    owner_id, owner_headers, ids = await seeded_with_study(env)
    other_id, other_headers = await env.account("lena")
    mine = (await make_topics(env, other_id, "Mine"))["Mine"]
    await add_results(env, other_id, {"Mine": mine}, [(3, {"Mine": 0.8})])

    overview = await ok(env, "/overview", other_headers)
    assert overview["performance"]["attempts"] == 1
    assert overview["performance"]["total_answered"] == 1
    assert overview["performance"]["overall_score_pct"] == pytest.approx(80.0)
    assert overview["topic_distribution"]["counts"]["strong"] == 1
    assert overview["study"]["tracking_enabled"] is False
    assert overview["study"]["total_study_minutes"] == 0
    trends = await ok(env, "/trends", other_headers)
    assert [t["topic_name"] for t in trends["topics"]] == ["Mine"]
    insights = await ok(env, "/insights", other_headers)
    assert not any(i["type"].startswith("study_time") for i in insights["insights"])

    # The owner's topic ids give the other user nothing
    stolen = await ok(env, "/topics", other_headers, topic_ids=[str(i) for i in ids.values()])
    assert stolen["has_data"] is False and stolen["total_topics"] == 0
    stolen = await ok(env, "/overview", other_headers, topic_ids=str(ids["Up"]))
    assert stolen["study"]["tracking_enabled"] is False

    # The owner's numbers do not change
    again = await ok(env, "/overview", owner_headers)
    assert again["performance"]["total_answered"] == 10
    assert again["study"]["total_study_minutes"] == 105
    assert named((await ok(env, "/topics", owner_headers))["levels"]["strong"]) == {
        "Top": pytest.approx(
            {"topic_id": str(ids["Top"]), "topic_name": "Top", "score_pct": 100.0,
             "answered": 1, "level": "strong", "low_confidence": True,
             "remaining_gap_pct": 0.0})}


# --------------------------------------------------------------------------- #
# Authentication and authorization
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize("headers", [
    {},
    {"Authorization": "Bearer not-a-real-token"},
    {"Authorization": "Bearer "},
    {"Authorization": "Basic dXNlcjpwYXNz"},
])
async def test_missing_or_invalid_token_is_401(env: Env, endpoint: str, headers: dict):
    resp = await env.get(f"/{endpoint}", headers)
    assert resp.status_code == 401
    assert resp.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_revoked_token_is_401(env: Env, endpoint: str):
    _, headers = await env.account("mona")
    assert (await env.get(f"/{endpoint}", headers)).status_code == 200
    resp = await env.client.post("/api/auth/logout", headers=headers)
    assert resp.status_code == 204
    assert (await env.get(f"/{endpoint}", headers)).status_code == 401


async def test_token_of_a_deleted_user_is_401(env: Env):
    user_id, headers = await env.account("nick")
    async with env.factory() as session:
        await session.execute(delete(User).where(User.id == user_id))
        await session.commit()
    for endpoint in ENDPOINTS:
        assert (await env.get(f"/{endpoint}", headers)).status_code == 401


@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_role_without_read_own_data_is_403(
    env: Env, monkeypatch: pytest.MonkeyPatch, endpoint: str
):
    # Every real role has READ_OWN_DATA, so withdraw it from students.
    user_id, headers, _ = await seeded(env)
    assert (await env.get(f"/{endpoint}", headers)).status_code == 200
    monkeypatch.setattr(permissions, "ROLE_PERMISSIONS", MappingProxyType({
        UserRole.STUDENT: frozenset({Permission.WRITE_OWN_DATA}),
        UserRole.TEACHER: permissions.ROLE_PERMISSIONS[UserRole.TEACHER],
        UserRole.ADMIN: permissions.ROLE_PERMISSIONS[UserRole.ADMIN],
    }))
    resp = await env.get(f"/{endpoint}", headers)
    assert resp.status_code == 403
    assert resp.json()["detail"] == "Insufficient permissions"

    # Teachers and admins keep access to their own dashboard
    for role in (UserRole.TEACHER, UserRole.ADMIN):
        async with env.factory() as session:
            user = await session.get(User, user_id)
            user.role = role
            await session.commit()
        assert (await env.get(f"/{endpoint}", headers)).status_code == 200


# --------------------------------------------------------------------------- #
# Invalid filters (422)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize("params", [
    {"since": "2024-02-01T00:00:00", "until": "2024-01-01T00:00:00"},
    {"since": "2024-01-02T00:00:00Z", "until": "2024-01-01T23:59:59Z"},
    # Inverted only once offsets are applied: 00:00Z (naive) vs 23:00Z the day before
    {"since": "2024-01-02T00:00:00", "until": "2024-01-01T21:00:00-02:00"},
])
async def test_since_after_until_is_422(env: Env, endpoint: str, params: dict):
    _, headers, _ = await seeded(env)
    resp = await env.get(f"/{endpoint}", headers, **params)
    assert resp.status_code == 422, resp.text
    assert _code(resp) == "INVALID_DASHBOARD_REQUEST"
    assert resp.json()["detail"]["message"] == "'since' must not be after 'until'."


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize("since, until", [
    ("2024-01-02T00:00:00+05:00", "2024-01-01T20:00:00Z"),  # 19:00Z <= 20:00Z
    ("2024-01-02T00:00:00", "2024-01-01T23:00:00-02:00"),  # 00:00Z <= 01:00Z
    ("2024-01-02T00:00:00Z", "2024-01-02T00:00:00"),  # equal instants
])
async def test_range_is_compared_as_instants(env: Env, endpoint: str, since: str, until: str):
    _, headers, _ = await seeded(env)
    assert (await env.get(f"/{endpoint}", headers, since=since, until=until)).status_code == 200


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize("params", [
    {"topic_ids": "not-a-uuid"},
    {"topic_ids": [str(uuid.uuid4()), "12345"]},
    {"since": "yesterday"},
    {"until": "2024-13-45T00:00:00"},
    {"completed_only": "maybe"},
])
async def test_malformed_filters_are_422(env: Env, endpoint: str, params: dict):
    _, headers, _ = await seeded(env)
    resp = await env.get(f"/{endpoint}", headers, **params)
    assert resp.status_code == 422, resp.text
    assert isinstance(resp.json()["detail"], list)  # FastAPI's standard validation error


@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_at_most_50_topics(env: Env, endpoint: str):
    _, headers, _ = await seeded(env)
    fifty = [str(uuid.uuid4()) for _ in range(50)]
    resp = await env.get(f"/{endpoint}", headers, topic_ids=fifty)
    assert resp.status_code == 200, resp.text
    assert resp.json()["has_data"] is False
    assert resp.json()["filters"]["topic_ids"] == fifty

    resp = await env.get(f"/{endpoint}", headers, topic_ids=fifty + [str(uuid.uuid4())])
    assert resp.status_code == 422
    assert _code(resp) == "INVALID_DASHBOARD_REQUEST"
    assert "50" in resp.json()["detail"]["message"]


# --------------------------------------------------------------------------- #
# Service failures (503, 422)
# --------------------------------------------------------------------------- #


class FlakyService(DashboardService):
    """A service whose selected queries raise ``error``; the others work."""

    def __init__(self, session, error: DashboardServiceError, failing: set[str]) -> None:
        super().__init__(session, now=lambda: NOW)
        self._error = error
        self._failing = failing

    async def get_performance_over_time(self, *args, **kwargs):
        if "performance" in self._failing:
            raise self._error
        return await super().get_performance_over_time(*args, **kwargs)

    async def get_topic_distribution(self, *args, **kwargs):
        if "distribution" in self._failing:
            raise self._error
        return await super().get_topic_distribution(*args, **kwargs)

    async def get_improvement_metrics(self, *args, **kwargs):
        if "improvement" in self._failing:
            raise self._error
        return await super().get_improvement_metrics(*args, **kwargs)

    async def get_study_time_correlation(self, *args, **kwargs):
        if "study" in self._failing:
            raise self._error
        return await super().get_study_time_correlation(*args, **kwargs)


def fail(error: DashboardServiceError, *failing: str) -> None:
    async def provide(session=Depends(get_db_session)) -> DashboardService:
        return FlakyService(session, error, set(failing))

    app.dependency_overrides[get_dashboard_service] = provide  # the env fixture clears it


# Which service queries each endpoint runs
USES = {
    "overview": {"performance", "distribution", "improvement", "study"},
    "topics": {"distribution"},
    "trends": {"performance", "improvement"},
    "insights": {"improvement", "study"},
}


@pytest.mark.parametrize("endpoint, query", [
    (e, q) for e in ENDPOINTS for q in ("performance", "distribution", "improvement", "study")
])
async def test_unavailable_service_gives_503_with_retry_after(env: Env, endpoint: str,
                                                              query: str):
    _, headers, _ = await seeded(env)
    fail(DashboardUnavailableError("Try again later.", retryable=True), query)
    resp = await env.get(f"/{endpoint}", headers)
    if query in USES[endpoint]:
        assert resp.status_code == 503, resp.text
        assert resp.json()["detail"] == {"code": "DASHBOARD_UNAVAILABLE",
                                         "message": "Try again later."}
        assert resp.headers["retry-after"] == "30"
    else:
        assert resp.status_code == 200, resp.text
        assert resp.headers["cache-control"] == "private, no-cache"


@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_non_retryable_failure_has_no_retry_after(env: Env, endpoint: str):
    _, headers, _ = await seeded(env)
    fail(DashboardUnavailableError("Broken.", retryable=False),
         "performance", "distribution", "improvement", "study")
    resp = await env.get(f"/{endpoint}", headers)
    assert resp.status_code == 503
    assert _code(resp) == "DASHBOARD_UNAVAILABLE"
    assert "retry-after" not in resp.headers


@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_validation_error_of_the_service_is_422(env: Env, endpoint: str):
    _, headers, _ = await seeded(env)
    fail(DashboardValidationError("Bad request."),
         "performance", "distribution", "improvement", "study")
    resp = await env.get(f"/{endpoint}", headers)
    assert resp.status_code == 422
    assert resp.json()["detail"] == {"code": "INVALID_DASHBOARD_REQUEST",
                                     "message": "Bad request."}


async def test_database_failure_is_503_without_internal_details(env: Env):
    _, headers, _ = await seeded(env)
    async with env.factory() as session:
        await session.execute(text("DROP TABLE answers"))
        await session.commit()
    for endpoint in ENDPOINTS:
        resp = await env.get(f"/{endpoint}", headers)
        assert resp.status_code == 503, resp.text
        assert resp.headers["retry-after"] == "30"
        detail = resp.json()["detail"]
        assert detail == {"code": "DASHBOARD_UNAVAILABLE", "message": MSG_INTERNAL}
        assert "answers" not in resp.text and "sqlite" not in resp.text.lower()

"""Tests for the gap analysis workflow (task 15.2, Req 5.1, 5.2, 5.3, 10.1, 11.3).

Runs on in-memory SQLite; every scenario runs through both the plain runner
and the compiled LangGraph graph.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from backend.ai.gap.performance import PerformanceConfig, TopicLevel, TrendDirection
from backend.ai.workflows.gap_workflow import (
    MSG_INVALID_REQUEST,
    MSG_NO_RESULTS,
    MSG_TOPICS_NOT_FOUND,
    NODES,
    GapWorkflowDeps,
    build_gap_analysis_workflow,
    build_gap_report_payload,
    run_gap_analysis,
)
from tests.unit.test_gap_performance import T0, Seeder, session  # noqa: F401 - fixture

NOW = datetime(2024, 2, 1, tzinfo=timezone.utc)


async def graph_runner(state: dict, deps: GapWorkflowDeps) -> dict:
    return await build_gap_analysis_workflow(deps).ainvoke(state)


RUNNERS = pytest.mark.parametrize("run", [run_gap_analysis, graph_runner],
                                  ids=["plain", "graph"])


def deps_for(session) -> GapWorkflowDeps:
    return GapWorkflowDeps(session=session, now=lambda: NOW)


async def seed_world(session):
    """Weak (0, 20, 40 -> improving), mid (50, 60, 50), strong (60, 80, 100)
    over three completed attempts, plus another user's data."""
    s = Seeder(session)
    me, other = await s.user(), await s.user()
    weak, mid, strong = (await s.topic(me, "Weak"), await s.topic(me, "Mid"),
                         await s.topic(me, "Strong"))
    untouched = await s.topic(me, "Untouched")
    qw, qm, qs = (await s.question(me, weak), await s.question(me, mid),
                  await s.question(me, strong))
    for day, (w, m, st) in enumerate([(0.0, 0.5, 0.6), (0.2, 0.6, 0.8), (0.4, 0.5, 1.0)]):
        att = await s.attempt(me, day)
        await s.answer(att, qw, w)
        await s.answer(att, qm, m)
        await s.answer(att, qs, st)
    foreign = await s.topic(other, "Foreign")
    oq = await s.question(other, foreign)
    await s.answer(await s.attempt(other, 0), oq, 1.0)
    await session.commit()
    return dict(me=me, other=other, weak=weak, mid=mid, strong=strong,
                untouched=untouched, foreign=foreign)


def test_nodes_layout():
    assert [n for n, _ in NODES] == [
        "fetch_attempts", "group_by_topic", "classify_topics", "analyze_trends",
        "fetch_errors", "rag_retrieve", "llm_analyze_errors", "identify_misconceptions",
        "cross_topic_analysis", "llm_synthesize", "generate_recommendations",
        "save_gap_report"]


@RUNNERS
async def test_classification_trends_and_evidence(session, run):
    w = await seed_world(session)
    out = await run({"user_id": str(w["me"].id)}, deps_for(session))

    assert out.get("error") is None and out["has_data"] is True
    assert out["weak_topic_ids"] == [w["weak"].id]
    assert out["medium_topic_ids"] == [w["mid"].id]
    assert out["strong_topic_ids"] == [w["strong"].id]
    assert out["insufficient_topic_ids"] == []
    perfs = out["performances"]
    assert set(perfs) == {w["weak"].id, w["mid"].id, w["strong"].id}  # user-scoped
    assert perfs[w["weak"].id].score_pct == pytest.approx(20.0)
    assert perfs[w["weak"].id].level is TopicLevel.WEAK
    assert len(perfs[w["weak"].id].evidence) == 3
    assert "weak" in perfs[w["weak"].id].explanation
    assert out["topic_names"][w["mid"].id] == "Mid"
    assert len(out["records_by_topic"][w["strong"].id]) == 3
    assert out["overall_score_pct"] == pytest.approx(51.1111, abs=1e-3)

    trends = out["trends"]
    assert trends[w["weak"].id].direction is TrendDirection.IMPROVING
    assert trends[w["weak"].id].slope == pytest.approx(20.0)
    assert trends[w["mid"].id].direction is TrendDirection.STABLE
    # Overall per attempt: 36.67, 53.33, 63.33 -> improving
    overall = out["overall_trend"]
    assert overall.n_points == 3 and overall.direction is TrendDirection.IMPROVING
    assert overall.first_score == pytest.approx(36.6667, abs=1e-3)


@RUNNERS
async def test_user_isolation(session, run):
    w = await seed_world(session)
    out = await run({"user_id": w["other"].id}, deps_for(session))
    assert list(out["performances"]) == [w["foreign"].id]
    assert out["strong_topic_ids"] == [w["foreign"].id]


@RUNNERS
async def test_topic_filter_includes_topics_without_answers(session, run):
    w = await seed_world(session)
    out = await run({"user_id": w["me"].id,
                     "topic_ids": [str(w["untouched"].id), w["weak"].id, w["foreign"].id]},
                    deps_for(session))
    assert out.get("error") is None
    assert out["analyzed_topic_ids"] == [w["untouched"].id, w["weak"].id]
    assert out["insufficient_topic_ids"] == [w["untouched"].id]
    assert out["performances"][w["untouched"].id].topic_name == "Untouched"
    assert out["trends"][w["untouched"].id].direction is TrendDirection.INSUFFICIENT_DATA
    assert any("not found" in m for m in out["warnings"])  # foreign topic dropped
    assert all(r.topic_id == w["weak"].id for r in out["records"])


@RUNNERS
async def test_only_foreign_topics_is_an_error(session, run):
    w = await seed_world(session)
    out = await run({"user_id": w["me"].id, "topic_ids": [w["foreign"].id]},
                    deps_for(session))
    assert out["error"] == MSG_TOPICS_NOT_FOUND
    assert out.get("performances") is None


@RUNNERS
async def test_no_data_gives_empty_analysis_with_warning(session, run):
    me = await Seeder(session).user()
    await session.commit()
    out = await run({"user_id": me.id}, deps_for(session))
    assert out.get("error") is None and out["has_data"] is False
    assert out["warnings"] == [MSG_NO_RESULTS]
    assert out["performances"] == {} and out["weak_topic_ids"] == []
    assert out["overall_score_pct"] is None
    assert out["overall_trend"].direction is TrendDirection.INSUFFICIENT_DATA


@RUNNERS
async def test_time_range_and_custom_config(session, run):
    w = await seed_world(session)
    cfg = PerformanceConfig(weak_max_pct=50, strong_min_pct=90)
    out = await run({"user_id": w["me"].id, "since": (T0 + timedelta(days=2)).isoformat(),
                     "analysis_config": cfg}, deps_for(session))
    # Only the last attempt: weak 40, mid 50 (both weak at <= 50), strong 100
    assert set(out["weak_topic_ids"]) == {w["weak"].id, w["mid"].id}
    assert out["strong_topic_ids"] == [w["strong"].id]
    assert out["overall_trend"].n_points == 1


@RUNNERS
@pytest.mark.parametrize("state", [
    {},
    {"user_id": "not-a-uuid"},
    {"user_id": None},
    {"user_id": str(uuid.uuid4()), "topic_ids": []},
    {"user_id": str(uuid.uuid4()), "topic_ids": "abc"},
    {"user_id": str(uuid.uuid4()), "since": "yesterday"},
    {"user_id": str(uuid.uuid4()), "since": "2024-02-01", "until": "2024-01-01"},
    {"user_id": str(uuid.uuid4()), "completed_only": "yes"},
    {"user_id": str(uuid.uuid4()), "analysis_config": {"weak_max_pct": 10}},
])
async def test_invalid_inputs(session, run, state):
    out = await run(dict(state), deps_for(session))
    assert out["error"] == MSG_INVALID_REQUEST
    assert out.get("records") is None


@RUNNERS
async def test_payload_is_json_safe(session, run):
    w = await seed_world(session)
    out = await run({"user_id": w["me"].id,
                     "topic_ids": [w["weak"].id, w["untouched"].id]}, deps_for(session))
    payload = build_gap_report_payload(out)
    assert json.loads(json.dumps(payload)) == payload
    assert payload["generated_at"] == NOW.isoformat()
    assert payload["user_id"] == str(w["me"].id)
    assert payload["summary"]["weak"] == 1 and payload["summary"]["insufficient_data"] == 1
    assert payload["summary"]["answers"] == 3 and payload["summary"]["attempts"] == 3
    weak, untouched = payload["topics"]
    assert weak["topic_id"] == str(w["weak"].id) and weak["level"] == "weak"
    assert weak["trend"]["direction"] == "improving" and len(weak["evidence"]) == 3
    assert untouched["score_pct"] is None and untouched["level"] == "insufficient_data"
    assert payload["weak_topic_ids"] == [str(w["weak"].id)]


async def test_empty_payload_is_json_safe(session):
    me = await Seeder(session).user()
    await session.commit()
    out = await run_gap_analysis({"user_id": me.id}, deps_for(session))
    payload = build_gap_report_payload(out)
    assert json.loads(json.dumps(payload)) == payload
    assert payload["has_data"] is False and payload["topics"] == []

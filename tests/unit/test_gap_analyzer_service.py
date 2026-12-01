"""Tests for the Gap Analyzer service (task 15.5, Req 5.1-5.6).

In-memory SQLite, the real compiled workflow, no chat model or retrieval
(the deterministic fallbacks run).
"""

from __future__ import annotations

import json
import uuid
from datetime import timedelta

import pytest
from sqlalchemy import func, select

from backend.ai.gap.performance import TrendDirection
from backend.ai.gap_analyzer import (
    MSG_INTERNAL,
    GapAnalysisUnavailableError,
    GapAnalysisValidationError,
    GapAnalyzer,
    GapTopicsNotFoundError,
    IGapAnalyzer,
    TimeRange,
)
from backend.ai.workflows.gap_workflow import (
    MSG_NO_RESULTS,
    GapWorkflowDeps,
    run_gap_analysis,
)
from backend.models.analytics import GapReport
from tests.unit.test_gap_performance import T0, Seeder, session  # noqa: F401 - fixture
from tests.unit.test_gap_workflow import NOW

MID_MISCONCEPTION = "Confuses mitosis with meiosis"


async def seed(session):
    """Weak (0, 20, 40), mid (50, 60, 50; grader misconception on each),
    strong (60, 80, 100) over attempts on days 0-2; another user's topic."""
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
        await s.answer(att, qm, m, details={"misconceptions": [MID_MISCONCEPTION]})
        await s.answer(att, qs, st)
    foreign = await s.topic(other, "Foreign")
    oq = await s.question(other, foreign)
    await s.answer(await s.attempt(other, 0), oq, 1.0)
    await session.commit()
    return dict(me=me, other=other, weak=weak, mid=mid, strong=strong,
                untouched=untouched, foreign=foreign)


class Sleeps:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


def analyzer(session, **kw) -> GapAnalyzer:
    return GapAnalyzer(session, now=lambda: NOW, **kw)


async def report_count(session) -> int:
    return await session.scalar(select(func.count()).select_from(GapReport))


# --------------------------------------------------------------------------- #
# analyze_gaps
# --------------------------------------------------------------------------- #


def test_implements_interface():
    assert issubclass(GapAnalyzer, IGapAnalyzer)


async def test_analyze_gaps_persists_and_commits(session):
    w = await seed(session)
    svc = analyzer(session)
    result = await svc.analyze_gaps(str(w["me"].id))

    assert result.has_data and result.gap_report_id is not None
    assert result.weak_topic_ids == [w["weak"].id]
    assert result.medium_topic_ids == [w["mid"].id]
    assert result.strong_topic_ids == [w["strong"].id]
    assert result.trends[w["weak"].id].direction is TrendDirection.IMPROVING
    assert set(result.misconceptions) == {w["weak"].id}  # weak topics only
    assert result.recommendations
    assert json.loads(json.dumps(result.report)) == result.report
    assert result.report["generated_at"] == NOW.isoformat()

    await session.rollback()  # committed data survives a rollback
    row = await session.get(GapReport, result.gap_report_id)
    assert row is not None and row.user_id == w["me"].id
    assert row.report_data == result.report
    assert row.weak_topic_ids == [str(w["weak"].id)]
    assert row.medium_topic_ids == [str(w["mid"].id)]
    assert row.strong_topic_ids == [str(w["strong"].id)]
    assert row.metadata_["has_data"] is True

    latest = await svc.get_latest_report(w["me"].id)
    assert latest is not None and latest.id == result.gap_report_id
    assert latest.report == result.report
    assert await svc.get_latest_report(w["other"].id) is None


async def test_analyze_gaps_without_persist_writes_nothing(session):
    w = await seed(session)
    result = await analyzer(session).analyze_gaps(w["me"].id, persist=False)
    assert result.gap_report_id is None and result.report["has_data"] is True
    assert await report_count(session) == 0


async def test_time_range_and_topic_filter(session):
    w = await seed(session)
    svc = analyzer(session)
    latest_only = await svc.analyze_gaps(
        w["me"].id, TimeRange(start=T0 + timedelta(days=1, hours=12)), persist=False)
    assert latest_only.report["summary"]["attempts"] == 1
    assert latest_only.report["filters"]["since"] is not None
    # Day 2 only: weak 40% -> still weak, strong 100%
    assert latest_only.performances[w["weak"].id].score_pct == pytest.approx(40.0)

    first_only = await svc.analyze_gaps(w["me"].id, TimeRange(end=T0 + timedelta(hours=12)),
                                        persist=False)
    assert first_only.report["summary"]["attempts"] == 1
    assert first_only.performances[w["weak"].id].score_pct == pytest.approx(0.0)

    scoped = await svc.analyze_gaps(w["me"].id, topic_ids=[w["mid"].id, w["foreign"].id],
                                    persist=False)
    assert list(scoped.performances) == [w["mid"].id]
    assert any("not found" in m for m in scoped.warnings)


async def test_no_data_report_is_stored(session):
    me = await Seeder(session).user()
    await session.commit()
    result = await analyzer(session).analyze_gaps(me.id)
    assert result.has_data is False and MSG_NO_RESULTS in result.warnings
    assert result.gap_report_id is not None
    row = await session.get(GapReport, result.gap_report_id)
    assert row.weak_topic_ids == [] and row.report_data["has_data"] is False


@pytest.mark.parametrize("kwargs", [
    {"user_id": "not-a-uuid"},
    {"time_range": TimeRange(start=T0 + timedelta(days=2), end=T0)},
    {"time_range": "yesterday"},
    {"topic_ids": []},
    {"topic_ids": "abc"},
])
async def test_analyze_gaps_validation_errors(session, kwargs):
    w = await seed(session)
    args = {"user_id": w["me"].id, **kwargs}
    with pytest.raises(GapAnalysisValidationError) as exc:
        await analyzer(session).analyze_gaps(**args)
    assert exc.value.retryable is False
    assert await report_count(session) == 0


async def test_foreign_topics_raise_not_found(session):
    w = await seed(session)
    sleeps = Sleeps()
    with pytest.raises(GapTopicsNotFoundError):
        await analyzer(session, sleep=sleeps).analyze_gaps(
            w["me"].id, topic_ids=[w["foreign"].id])
    assert sleeps.delays == []  # not retried
    assert await report_count(session) == 0


class FlakyAnalyzer(GapAnalyzer):
    """Raises an unexpected error on the first ``failures`` workflow runs."""

    def __init__(self, *args, failures: int, **kw) -> None:
        super().__init__(*args, **kw)
        self.failures = failures
        self.runs = 0

    async def _invoke(self, state, last_node=None):
        self.runs += 1
        if self.runs <= self.failures:
            raise RuntimeError("database connection lost")
        return await super()._invoke(state, last_node)


async def test_unexpected_error_is_retried_with_backoff(session):
    w = await seed(session)
    sleeps = Sleeps()
    svc = FlakyAnalyzer(session, failures=2, now=lambda: NOW, sleep=sleeps,
                        retry_base_delay=0.1, max_attempts=3)
    result = await svc.analyze_gaps(w["me"].id)
    assert svc.runs == 3 and sleeps.delays == pytest.approx([0.1, 0.2])
    assert result.gap_report_id is not None
    assert await report_count(session) == 1


async def test_persistent_error_raises_unavailable(session):
    w = await seed(session)
    sleeps = Sleeps()
    svc = FlakyAnalyzer(session, failures=99, now=lambda: NOW, sleep=sleeps, max_attempts=2)
    with pytest.raises(GapAnalysisUnavailableError) as exc:
        await svc.analyze_gaps(w["me"].id)
    assert exc.value.retryable is True and exc.value.user_message == MSG_INTERNAL
    assert svc.runs == 2 and len(sleeps.delays) == 1
    assert await report_count(session) == 0


# --------------------------------------------------------------------------- #
# identify_misconceptions
# --------------------------------------------------------------------------- #


async def test_identify_misconceptions_for_non_weak_topic(session):
    w = await seed(session)
    found = await analyzer(session).identify_misconceptions(str(w["me"].id), str(w["mid"].id))
    assert [m.description for m in found] == [MID_MISCONCEPTION]
    assert all(m.topic_id == w["mid"].id for m in found)
    assert await report_count(session) == 0  # nothing stored


async def test_identify_misconceptions_edge_cases(session):
    w = await seed(session)
    svc = analyzer(session)
    assert await svc.identify_misconceptions(w["me"].id, w["untouched"].id) == []
    with pytest.raises(GapTopicsNotFoundError):
        await svc.identify_misconceptions(w["me"].id, w["foreign"].id)
    with pytest.raises(GapAnalysisValidationError):
        await svc.identify_misconceptions(w["me"].id, "nope")


async def test_workflow_misconception_topic_override(session):
    w = await seed(session)
    deps = GapWorkflowDeps(session=session, now=lambda: NOW)
    default = await run_gap_analysis({"user_id": w["me"].id}, deps)
    assert set(default["misconceptions"]) == {w["weak"].id}
    assert default["gap_report"] is not None and default["gap_report_id"] is None

    forced = await run_gap_analysis(
        {"user_id": w["me"].id, "misconception_topic_ids": [w["mid"].id, w["foreign"].id]},
        deps)
    assert set(forced["misconceptions"]) == {w["weak"].id, w["mid"].id}  # foreign ignored
    assert [m.description for m in forced["misconceptions"][w["mid"].id]] == [MID_MISCONCEPTION]
    mid = next(t for t in forced["gap_report"]["topics"] if t["topic_id"] == str(w["mid"].id))
    assert mid["misconceptions"][0]["description"] == MID_MISCONCEPTION


# --------------------------------------------------------------------------- #
# get_performance_trends
# --------------------------------------------------------------------------- #


async def test_get_performance_trends(session):
    w = await seed(session)
    svc = analyzer(session)
    trends = await svc.get_performance_trends(
        w["me"].id, [str(w["mid"].id), w["weak"].id, w["untouched"].id, w["foreign"].id])
    assert list(trends) == [str(w["mid"].id), str(w["weak"].id), str(w["untouched"].id)]
    assert trends[str(w["weak"].id)].direction is TrendDirection.IMPROVING
    assert trends[str(w["weak"].id)].slope == pytest.approx(20.0)
    assert trends[str(w["mid"].id)].direction is TrendDirection.STABLE
    assert trends[str(w["untouched"].id)].direction is TrendDirection.INSUFFICIENT_DATA

    assert await svc.get_performance_trends(w["me"].id, []) == {}
    with pytest.raises(GapTopicsNotFoundError):
        await svc.get_performance_trends(w["me"].id, [w["foreign"].id])
    with pytest.raises(GapAnalysisValidationError):
        await svc.get_performance_trends(w["me"].id, ["bad"])
    assert await report_count(session) == 0

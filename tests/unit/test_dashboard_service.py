"""Tests for the dashboard data aggregation (task 21.1, Req 8.1-8.6)."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import AsyncIterator, Optional

import pytest
import pytest_asyncio
from sqlalchemy import MetaData
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from backend.ai.gap.performance import TopicLevel, TrendDirection
from backend.database.base import Base
from backend.models.analytics import ActivityType, StudyActivity
from backend.services.dashboard_service import (
    LEVEL_DOWN,
    LEVEL_UP,
    NO_SIGNIFICANT_CHANGE,
    SIGNIFICANCE_INSUFFICIENT_DATA,
    SIGNIFICANT_DECLINE,
    SIGNIFICANT_IMPROVEMENT,
    CORRELATION_POSITIVE,
    STRENGTH_STRONG,
    DashboardConfig,
    DashboardFilters,
    DashboardService,
    DashboardUnavailableError,
    DashboardValidationError,
    classify_change,
    pearson_correlation,
)
# Importing the module also registers the JSONB -> JSON compile hook for SQLite.
from tests.unit.test_gap_performance import T0, Seeder, sqlite_metadata  # noqa: F401

NOW = T0 + timedelta(days=20)


@pytest_asyncio.fixture
async def session() -> AsyncIterator[AsyncSession]:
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
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as s:
        yield s
    await engine.dispose()


def service(session: AsyncSession, **kwargs) -> DashboardService:
    return DashboardService(session, now=lambda: NOW, **kwargs)


async def add_study(session, user, topic, day: float, minutes: Optional[int]) -> None:
    session.add(StudyActivity(
        id=uuid.uuid4(), user_id=user.id, topic_id=topic.id,
        activity_type=ActivityType.STUDY, completed_at=T0 + timedelta(days=day),
        duration_minutes=minutes, metadata_={}))
    await session.flush()


async def seed(session):
    """Improving, flat-weak, declining and strong topics over three attempts."""
    s = Seeder(session)
    me, other = await s.user(), await s.user()
    up, flat, down, top = [await s.topic(me, n) for n in ("Up", "Flat", "Down", "Top")]
    qs = {t.id: await s.question(me, t) for t in (up, flat, down, top)}
    scores = {up: (0.2, 0.5, 0.9), flat: (0.3, 0.3, 0.3), down: (0.9, 0.6, 0.3)}
    for i, day in enumerate((0, 7, 14)):
        att = await s.attempt(me, day)
        for topic, values in scores.items():
            await s.answer(att, qs[topic.id], values[i])
        if i == 2:
            await s.answer(att, qs[top.id], 1.0)
    # Another user's data must never show up.
    ot = await s.topic(other, "Foreign")
    oq = await s.question(other, ot)
    for day in (0, 7):
        await s.answer(await s.attempt(other, day), oq, 1.0)
    await session.commit()
    return me, other, up, flat, down, top, ot


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #


def test_pearson_correlation():
    assert pearson_correlation([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
    assert pearson_correlation([1, 2, 3], [6, 4, 2]) == pytest.approx(-1.0)
    assert pearson_correlation([1, 1, 1], [1, 2, 3]) is None
    assert pearson_correlation([1], [1]) is None
    with pytest.raises(ValueError):
        pearson_correlation([1, 2], [1])


def test_classify_change_and_config_validation():
    assert classify_change(15, 2) == SIGNIFICANT_IMPROVEMENT
    assert classify_change(-15, 2) == SIGNIFICANT_DECLINE
    assert classify_change(14.9, 3) == NO_SIGNIFICANT_CHANGE
    assert classify_change(None, 1) == SIGNIFICANCE_INSUFFICIENT_DATA
    assert classify_change(30, 5, DashboardConfig(significant_change_pct=40)) \
        == NO_SIGNIFICANT_CHANGE
    with pytest.raises(ValueError):
        DashboardConfig(significant_change_pct=0)
    with pytest.raises(ValueError):
        DashboardConfig(negligible_correlation_max=0.5, weak_correlation_max=0.3)


# --------------------------------------------------------------------------- #
# Queries
# --------------------------------------------------------------------------- #


async def test_performance_over_time(session):
    me, _, up, flat, down, top, _ = await seed(session)
    result = await service(session).get_performance_over_time(me.id)

    assert result.has_data and result.attempts == 3
    assert [t.topic_name for t in result.topics] == ["Down", "Flat", "Top", "Up"]
    by_id = {t.topic_id: t for t in result.topics}
    assert [p.score_pct for p in by_id[up.id].points] == pytest.approx([20, 50, 90])
    assert by_id[up.id].trend.direction is TrendDirection.IMPROVING
    assert by_id[down.id].trend.direction is TrendDirection.DECLINING
    assert by_id[flat.id].trend.direction is TrendDirection.STABLE
    assert by_id[top.id].trend.direction is TrendDirection.INSUFFICIENT_DATA
    # Overall: attempt means (0.2+0.3+0.9)/3, (0.5+0.3+0.6)/3, (0.9+0.3+0.3+1.0)/4
    assert [p.score_pct for p in result.overall_points] == pytest.approx(
        [46.6667, 46.6667, 62.5], abs=1e-3)


async def test_performance_over_time_without_data(session):
    s = Seeder(session)
    user = await s.user()
    await session.commit()
    result = await service(session).get_performance_over_time(user.id)
    assert not result.has_data and result.topics == [] and result.attempts == 0
    assert result.overall_trend.direction is TrendDirection.INSUFFICIENT_DATA


async def test_topic_distribution(session):
    me, _, up, flat, down, top, _ = await seed(session)
    dist = await service(session).get_topic_distribution(me.id)

    assert dist.total_topics == 4 and dist.total_answered == 10
    assert dist.counts[TopicLevel.WEAK] == 1
    assert dist.counts[TopicLevel.MEDIUM] == 2
    assert dist.counts[TopicLevel.STRONG] == 1
    assert dist.counts[TopicLevel.INSUFFICIENT_DATA] == 0
    assert dist.percentages[TopicLevel.MEDIUM] == pytest.approx(50.0)
    assert [t.topic_id for t in dist.topics_by_level[TopicLevel.WEAK]] == [flat.id]
    medium = dist.topics_by_level[TopicLevel.MEDIUM]
    assert [t.topic_id for t in medium] == [up.id, down.id]  # lowest score first (53.3, 60)
    assert medium[1].remaining_gap_pct == pytest.approx(71 - 60)
    assert dist.topics_by_level[TopicLevel.STRONG][0].remaining_gap_pct == 0.0
    assert dist.overall_score_pct == pytest.approx(53.0)  # (1.6 + 0.9 + 1.8 + 1.0) / 10


async def test_distribution_with_requested_topics_lists_untouched_and_hides_foreign(session):
    s = Seeder(session)
    me, other = await s.user(), await s.user()
    used, untouched = await s.topic(me, "Used"), await s.topic(me, "Untouched")
    foreign = await s.topic(other, "Foreign")
    q = await s.question(me, used)
    await s.answer(await s.attempt(me, 0), q, 1.0)
    await session.commit()

    svc = service(session)
    dist = await svc.get_topic_distribution(
        me.id, DashboardFilters(topic_ids=[str(used.id), untouched.id, foreign.id]))
    assert dist.total_topics == 2
    assert dist.counts[TopicLevel.INSUFFICIENT_DATA] == 1
    assert dist.topics_by_level[TopicLevel.INSUFFICIENT_DATA][0].topic_id == untouched.id

    only_foreign = await svc.get_topic_distribution(
        me.id, DashboardFilters(topic_ids=[foreign.id]))
    assert only_foreign.total_topics == 0 and not only_foreign.has_data
    assert all(v == 0.0 for v in only_foreign.percentages.values())


async def test_improvement_metrics(session):
    me, _, up, flat, down, top, _ = await seed(session)
    metrics = await service(session).get_improvement_metrics(me.id)
    by_id = {t.topic_id: t for t in metrics.topics}

    u = by_id[up.id]
    assert (u.baseline_score_pct, u.current_score_pct) == pytest.approx((20, 90))
    assert u.change_pct == pytest.approx(70)
    assert u.rate_per_attempt == pytest.approx(35)
    assert u.rate_per_week == pytest.approx(35)  # 70 points over 14 days
    assert u.significance == SIGNIFICANT_IMPROVEMENT
    assert u.baseline_level is TopicLevel.WEAK and u.current_level is TopicLevel.STRONG
    assert u.level_change == LEVEL_UP and u.remaining_gap_pct == 0.0
    assert not u.needs_attention and not u.stagnant
    assert u.days_since_last_attempt == pytest.approx(6 - 0.5 / 24, abs=1e-3)

    d = by_id[down.id]
    assert d.change_pct == pytest.approx(-60) and d.significance == SIGNIFICANT_DECLINE
    assert d.level_change == LEVEL_DOWN and d.current_level is TopicLevel.WEAK
    assert d.needs_attention and d.remaining_gap_pct == pytest.approx(41)

    f = by_id[flat.id]
    assert f.significance == NO_SIGNIFICANT_CHANGE
    assert f.needs_attention and f.stagnant

    t = by_id[top.id]  # a single attempt: no change or rate
    assert t.attempts == 1 and t.change_pct is None and t.rate_per_attempt is None
    assert t.significance == SIGNIFICANCE_INSUFFICIENT_DATA and not t.needs_attention

    s = metrics.summary
    assert metrics.target_score_pct == 71.0
    assert s.tracked_topics == 3
    assert (s.significant_improvements, s.significant_declines) == (1, 1)
    assert s.most_improved_topic_id == up.id and s.most_declined_topic_id == down.id
    assert s.average_change_pct == pytest.approx((70 - 60 + 0) / 3, abs=1e-3)
    assert s.overall_change_pct == pytest.approx(62.5 - 46.6667, abs=1e-3)


async def test_date_range_and_completed_only_filters(session):
    me, _, up, *_ = await seed(session)
    svc = service(session)
    late = await svc.get_improvement_metrics(
        me.id, DashboardFilters(since=T0 + timedelta(days=5)))  # attempts 2 and 3
    entry = next(t for t in late.topics if t.topic_id == up.id)
    assert entry.attempts == 2 and entry.baseline_score_pct == pytest.approx(50)

    naive = await svc.get_performance_over_time(
        me.id, DashboardFilters(until=datetime(2024, 1, 3)))  # naive = UTC
    assert naive.attempts == 1

    done = await svc.get_performance_over_time(me.id, DashboardFilters(completed_only=True))
    assert done.attempts == 3


async def test_study_time_correlation(session):
    me, _, up, flat, down, top, _ = await seed(session)
    await add_study(session, me, up, 3, 30)
    await add_study(session, me, up, 10, 60)
    await add_study(session, me, up, 11, None)  # untimed: counted, no minutes
    await add_study(session, me, top, 1, 15)  # no interval: single attempt
    await session.commit()

    result = await service(session).get_study_time_correlation(me.id)
    assert result.tracking_enabled
    assert result.total_study_minutes == 105
    assert result.activities_completed == 4 and result.untimed_activities == 1
    assert len(result.intervals) == 6  # 2 per topic with three attempts
    up_stats = next(t for t in result.topics if t.topic_id == up.id)
    assert up_stats.study_minutes == 90 and up_stats.activities_completed == 3
    assert up_stats.minutes_by_activity_type == {"study": 90}
    assert up_stats.score_change_pct == pytest.approx(70)
    assert up_stats.study_minutes_in_intervals == 90
    assert result.correlation == pytest.approx(0.857, abs=1e-2)
    assert result.direction == CORRELATION_POSITIVE and result.strength == STRENGTH_STRONG
    assert result.intervals_with_study == 2 and result.intervals_without_study == 4
    assert result.average_change_with_study == pytest.approx(35.0)
    assert result.average_change_without_study == pytest.approx(-15.0)


async def test_study_time_correlation_without_tracking_or_enough_intervals(session):
    me, _, up, *_ = await seed(session)
    svc = service(session)
    none = await svc.get_study_time_correlation(me.id)
    assert not none.tracking_enabled and none.total_study_minutes == 0
    assert none.correlation is None and none.strength is None
    assert none.intervals_with_study == 0

    few = await svc.get_study_time_correlation(
        me.id, DashboardFilters(topic_ids=[up.id]))  # two intervals < 3
    assert len(few.intervals) == 2 and few.correlation is None

    # Planned but not completed activities do not enable tracking.
    session.add(StudyActivity(
        id=uuid.uuid4(), user_id=me.id, topic_id=up.id, activity_type=ActivityType.REVIEW,
        scheduled_date=T0.date(), duration_minutes=45, metadata_={}))
    await session.commit()
    assert not (await svc.get_study_time_correlation(me.id)).tracking_enabled


async def test_study_activities_of_other_users_are_ignored(session):
    me, other, up, *_, foreign = await seed(session)
    await add_study(session, other, foreign, 3, 500)
    await session.commit()
    result = await service(session).get_study_time_correlation(me.id)
    assert not result.tracking_enabled and result.total_study_minutes == 0
    assert all(t.topic_id != foreign.id for t in result.topics)


async def test_user_scoping(session):
    me, other, *_, foreign = await seed(session)
    svc = service(session)
    for result in (await svc.get_performance_over_time(me.id),
                   await svc.get_improvement_metrics(me.id)):
        assert all(t.topic_id != foreign.id for t in result.topics)
    theirs = await svc.get_topic_distribution(other.id)
    assert theirs.total_topics == 1 and theirs.total_answered == 2


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


async def test_validation_errors(session):
    svc = service(session)
    with pytest.raises(DashboardValidationError):
        await svc.get_topic_distribution("not-a-uuid")
    with pytest.raises(DashboardValidationError):
        await svc.get_topic_distribution(uuid.uuid4(), DashboardFilters(topic_ids=["bad"]))
    with pytest.raises(DashboardValidationError):
        await svc.get_improvement_metrics(
            uuid.uuid4(), DashboardFilters(since=T0 + timedelta(days=2), until=T0))


class _BrokenSession:
    async def execute(self, *args, **kwargs):
        raise RuntimeError("connection string postgres://secret@host")


async def test_database_failure_gives_user_safe_error():
    svc = DashboardService(_BrokenSession(), now=lambda: NOW)  # type: ignore[arg-type]
    with pytest.raises(DashboardUnavailableError) as info:
        await svc.get_performance_over_time(uuid.uuid4())
    assert info.value.retryable
    assert "secret" not in info.value.user_message

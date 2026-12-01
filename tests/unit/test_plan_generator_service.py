"""Tests for the Revision Plan Generator service (task 17.5, Req 6.1-6.6)."""

from __future__ import annotations

import itertools
import uuid
from datetime import date, datetime, timedelta, timezone
from typing import AsyncIterator, Optional

import pytest
import pytest_asyncio
from sqlalchemy import MetaData, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from backend.ai.gap_analyzer import GapAnalyzer
from backend.ai.plan_generator import (
    MSG_NO_GAP_REPORT,
    MSG_PLAN_NOT_ACTIVE,
    MSG_TIME_REQUIRED,
    STATUS_COMPLETED,
    STATUS_PENDING,
    STATUS_UNSCHEDULED,
    IRevisionPlanGenerator,
    PlanActivityNotFoundError,
    PlanGapReportNotFoundError,
    PlanNotFoundError,
    PlanUnavailableError,
    PlanValidationError,
    RevisionPlanGenerator,
)
from backend.ai.plan.scheduling import KIND_ACTIVITY, KIND_SPACED_REVIEW
from backend.database.base import Base
from backend.models.analytics import GapReport, PlanStatus, RevisionPlan, StudyActivity
from backend.models.topic import Topic
from backend.models.user import User
from tests.unit.test_gap_performance import Seeder  # also registers the JSONB DDL hook
from tests.unit.test_gap_workflow import NOW

TABLES = ("users", "documents", "content_chunks", "topics", "topic_content_mappings",
          "questions", "quizzes", "quiz_attempts", "answers", "gap_reports",
          "revision_plans", "study_activities")

START = date(2024, 2, 1)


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


@pytest_asyncio.fixture
async def session() -> AsyncIterator[AsyncSession]:
    engine = create_async_engine("sqlite+aiosqlite://", poolclass=StaticPool,
                                 connect_args={"check_same_thread": False})
    async with engine.begin() as conn:
        await conn.run_sync(sqlite_metadata().create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as s:
        yield s
    await engine.dispose()


def ticking_now():
    counter = itertools.count()
    base = datetime(2024, 2, 1, 9, 0, tzinfo=timezone.utc)
    return lambda: base + timedelta(minutes=next(counter))


async def no_sleep(_: float) -> None:
    return None


def generator(session: AsyncSession, **kwargs) -> RevisionPlanGenerator:
    kwargs.setdefault("clock", lambda: START)
    kwargs.setdefault("now", ticking_now())
    kwargs.setdefault("sleep", no_sleep)
    return RevisionPlanGenerator(session, **kwargs)


def entry(topic: Topic, level: str, score: float) -> dict:
    return {"topic_id": str(topic.id), "topic_name": topic.name, "level": level,
            "score_pct": score}


async def save_report(session: AsyncSession, user: User, *entries: dict,
                      hour: int = 0) -> GapReport:
    r = GapReport(id=uuid.uuid4(), user_id=user.id,
                  report_data={"version": 1, "topics": list(entries)},
                  weak_topic_ids=[], medium_topic_ids=[], strong_topic_ids=[],
                  generated_at=datetime(2024, 1, 1, hour, tzinfo=timezone.utc), metadata_={})
    session.add(r)
    await session.commit()
    return r


async def setup(session: AsyncSession):
    s = Seeder(session)
    me = await s.user()
    algebra = await s.topic(me, "Algebra")
    calculus = await s.topic(me, "Calculus")
    calculus.metadata_ = {"prerequisites": [str(algebra.id)]}
    await session.commit()
    report = await save_report(session, me, entry(calculus, "weak", 10),
                               entry(algebra, "weak", 30))
    return s, me, algebra, calculus, report


async def count(session: AsyncSession, model) -> int:
    return await session.scalar(select(func.count()).select_from(model))


# --------------------------------------------------------------------------- #
# generate_plan
# --------------------------------------------------------------------------- #


async def test_generate_plan_persists_plan_and_activities(session):
    _, me, algebra, calculus, report = await setup(session)
    gen = generator(session)
    assert isinstance(gen, IRevisionPlanGenerator)
    result = await gen.generate_plan(me.id, report, timedelta(hours=4))

    assert result.status is PlanStatus.ACTIVE and result.revision == 1
    assert result.gap_report_id == report.id and result.total_minutes == 240
    plan = result.plan
    # Priority, dependencies, time (Req 6.1, 6.6, 6.2)
    assert [t["topic_name"] for t in plan["topics"]] == ["Algebra", "Calculus"]
    assert [t["rank"] for t in plan["topics"]] == [2, 1]
    assert plan["dependencies"] == {str(calculus.id): [str(algebra.id)]}
    assert sum(t["minutes"] for t in plan["topics"]) == 240
    assert plan["start_date"] == START.isoformat() and plan["checkpoints"]
    assert plan["progress"] == {"completed_activities": 0, "completed_minutes": 0,
                                "remaining_minutes": 240}
    assert plan["history"] == []

    # One StudyActivity row per scheduled session (Req 6.3, 6.5)
    assert len(result.activities) == len(plan["schedule"])
    assert await count(session, StudyActivity) == len(plan["schedule"])
    assert {a.kind for a in result.activities} == {KIND_ACTIVITY, KIND_SPACED_REVIEW}
    assert all(a.status == STATUS_PENDING and a.estimated_minutes > 0 and a.title
               for a in result.activities)
    dates = [a.scheduled_date for a in result.activities]
    assert dates == sorted(dates) and dates[0] == START
    planned = sum(a.estimated_minutes for a in result.activities if a.kind == KIND_ACTIVITY)
    assert planned == 240

    stored = await session.get(RevisionPlan, result.plan_id)
    assert stored.total_time_minutes == 240
    assert stored.estimated_completion_date == result.estimated_completion_date
    assert result.state is not None and result.state["allocations"]


async def test_generate_plan_uses_latest_report_and_total_minutes(session):
    _, me, algebra, calculus, _old = await setup(session)
    newer = await save_report(session, me, entry(algebra, "medium", 60), hour=5)
    result = await generator(session).generate_plan(me.id, total_minutes=120)
    assert result.gap_report_id == newer.id
    assert [t["topic_name"] for t in result.plan["topics"]] == ["Algebra"]
    assert result.plan["topics"][0]["minutes"] == 120


async def test_exam_date_leaves_unscheduled_rows_without_date(session):
    _, me, *_rest, report = await setup(session)
    result = await generator(session).generate_plan(
        me.id, report.id, total_minutes=300, exam_date=START + timedelta(days=1),
        daily_minutes=60)
    unscheduled = [a for a in result.activities if a.status == STATUS_UNSCHEDULED]
    assert unscheduled and len(unscheduled) == len(result.plan["unscheduled_activities"])
    assert all(a.scheduled_date is None for a in unscheduled)
    assert result.activities[-len(unscheduled):] == unscheduled
    assert any("not enough time" in w for w in result.warnings)
    assert result.plan["daily_minutes"] == 60


async def test_generate_plan_errors(session):
    s, me, *_rest, report = await setup(session)
    gen = generator(session)
    with pytest.raises(PlanValidationError) as exc:
        await gen.generate_plan(me.id, report)
    assert exc.value.user_message == MSG_TIME_REQUIRED
    for kwargs in ({"total_minutes": -1}, {"total_minutes": 60, "daily_minutes": 0},
                   {"total_minutes": 60, "exam_date": "not-a-date"},
                   {"time_available": "1h"}):
        with pytest.raises(PlanValidationError):
            await gen.generate_plan(me.id, report, **kwargs)
    with pytest.raises(PlanValidationError):  # exam before start (workflow error)
        await gen.generate_plan(me.id, report, total_minutes=60,
                                exam_date=START - timedelta(days=1))
    with pytest.raises(PlanValidationError):
        await gen.generate_plan("nope", report, total_minutes=60)

    other = await s.user()
    await session.commit()
    with pytest.raises(PlanGapReportNotFoundError):  # another user's report
        await gen.generate_plan(other.id, report, total_minutes=60)
    with pytest.raises(PlanGapReportNotFoundError) as exc:  # no report at all
        await gen.generate_plan(other.id, total_minutes=60)
    assert exc.value.user_message == MSG_NO_GAP_REPORT
    assert exc.value.retryable is False
    assert await count(session, RevisionPlan) == 0


async def test_unexpected_failure_is_retried_then_unavailable(session, monkeypatch):
    _, me, *_rest, report = await setup(session)
    gen = generator(session, max_attempts=2)
    calls = []

    async def boom(state):
        calls.append(state)
        raise RuntimeError("db down")

    monkeypatch.setattr(gen, "_invoke", boom)
    with pytest.raises(PlanUnavailableError) as exc:
        await gen.generate_plan(me.id, report, total_minutes=60)
    assert exc.value.retryable is True and len(calls) == 2
    assert await count(session, RevisionPlan) == 0


# --------------------------------------------------------------------------- #
# complete_activity / get_plan / list_plans
# --------------------------------------------------------------------------- #


async def test_complete_activity_is_idempotent_and_user_scoped(session):
    s, me, *_rest, report = await setup(session)
    gen = generator(session)
    result = await gen.generate_plan(me.id, report, total_minutes=60)
    first = result.activities[0]

    done = await gen.complete_activity(result.plan_id, first.id, me.id,
                                       duration_minutes=25, notes="ok")
    assert done.activity.status == STATUS_COMPLETED and not done.already_completed
    assert done.activity.duration_minutes == 25 and done.activity.notes == "ok"
    assert done.activity.estimated_minutes == first.estimated_minutes
    assert done.pending_count == len(result.activities) - 1
    assert done.plan_status is PlanStatus.ACTIVE

    again = await gen.complete_activity(result.plan_id, first.id, me.id, duration_minutes=1)
    assert again.already_completed and again.activity.duration_minutes == 25

    other = await s.user()
    await session.commit()
    with pytest.raises(PlanNotFoundError):
        await gen.complete_activity(result.plan_id, first.id, other.id)
    with pytest.raises(PlanActivityNotFoundError):
        await gen.complete_activity(result.plan_id, uuid.uuid4(), me.id)
    with pytest.raises(PlanValidationError):
        await gen.complete_activity(result.plan_id, first.id, me.id, duration_minutes=-5)

    fetched = await gen.get_plan(result.plan_id, me.id)
    assert [a.status for a in fetched.activities].count(STATUS_COMPLETED) == 1
    with pytest.raises(PlanNotFoundError):
        await gen.get_plan(result.plan_id, other.id)


async def test_completing_every_activity_completes_the_plan(session):
    _, me, *_rest, report = await setup(session)
    gen = generator(session)
    result = await gen.generate_plan(me.id, report, total_minutes=30)
    for a in result.activities:
        last = await gen.complete_activity(result.plan_id, a.id, me.id)
    assert last.pending_count == 0 and last.plan_status is PlanStatus.COMPLETED
    with pytest.raises(PlanValidationError) as exc:
        await gen.update_plan(result.plan_id, user_id=me.id)
    assert exc.value.user_message == MSG_PLAN_NOT_ACTIVE


async def test_list_plans_newest_first_with_status_filter(session):
    _, me, *_rest, report = await setup(session)
    gen = generator(session)
    p1 = await gen.generate_plan(me.id, report, total_minutes=30)
    p2 = await gen.generate_plan(me.id, report, total_minutes=60)
    plans = await gen.list_plans(me.id)
    assert [p.plan_id for p in plans] == [p2.plan_id, p1.plan_id]
    assert plans[0].activities == []
    assert await gen.list_plans(me.id, PlanStatus.COMPLETED) == []


# --------------------------------------------------------------------------- #
# update_plan (Req 6.4)
# --------------------------------------------------------------------------- #


async def test_update_keeps_completed_and_replans_remaining_from_new_report(session):
    _, me, algebra, calculus, report = await setup(session)
    gen = generator(session)
    plan = await gen.generate_plan(me.id, report, total_minutes=240)
    work = [a for a in plan.activities if a.kind == KIND_ACTIVITY]
    first = work[0]
    await gen.complete_activity(plan.plan_id, first.id, me.id, duration_minutes=40)

    # New quiz results: Calculus improved to medium, Algebra mastered.
    newer = await save_report(session, me, entry(calculus, "medium", 60), hour=5)
    updated = await gen.update_plan(plan.plan_id, newer, user_id=me.id,
                                    start_date=START + timedelta(days=2))

    assert updated.plan_id == plan.plan_id and updated.revision == 2
    assert updated.gap_report_id == newer.id
    assert updated.total_minutes == 240  # 40 done + 200 re-planned
    assert updated.plan["total_minutes"] == 200
    assert [t["topic_name"] for t in updated.plan["topics"]] == ["Calculus"]

    completed = updated.completed_activities
    assert [a.id for a in completed] == [first.id] and completed[0].revision == 1
    pending = updated.pending_activities
    assert pending and all(a.revision == 2 for a in pending)
    assert all(a.topic_id == calculus.id for a in pending)
    assert min(a.scheduled_date for a in pending) == START + timedelta(days=2)
    rows = (await session.scalars(select(StudyActivity))).all()
    assert len(rows) == len(updated.activities)  # old pending rows are gone

    change = updated.changes
    assert change == updated.plan["history"][-1]
    assert change["revision"] == 2
    assert change["gap_report_id"] == {"from": str(report.id), "to": str(newer.id)}
    assert change["completed_activities"] == 1 and change["completed_minutes"] == 40
    assert change["remaining_minutes"] == 200
    assert change["replaced_pending"] == len(plan.activities) - 1
    assert change["new_sessions"] == len(pending)
    assert change["topics_removed"] == [str(algebra.id)] and change["topics_added"] == []
    (calc_change,) = change["topic_changes"]
    assert (calc_change["level_before"], calc_change["level_after"]) == ("weak", "medium")
    assert updated.plan["progress"]["completed_minutes"] == 40

    # A second update with the same report appends to the history.
    again = await gen.update_plan(plan.plan_id, total_minutes=100)  # owner by default
    assert again.revision == 3 and len(again.plan["history"]) == 2
    assert again.total_minutes == 140 and again.plan["total_minutes"] == 100


async def test_update_keeps_exam_and_daily_limit_and_completes_when_nothing_left(session):
    _, me, algebra, calculus, report = await setup(session)
    gen = generator(session)
    exam = START + timedelta(days=20)
    plan = await gen.generate_plan(me.id, report, total_minutes=60, exam_date=exam,
                                   daily_minutes=45)
    first = plan.activities[0]
    await gen.complete_activity(plan.plan_id, first.id, me.id)
    same = await gen.update_plan(plan.plan_id, user_id=me.id)
    assert same.plan["exam_date"] == exam.isoformat()
    assert same.plan["daily_minutes"] == 45

    mastered = await save_report(session, me, hour=6)
    done = await gen.update_plan(plan.plan_id, mastered, user_id=me.id)
    assert done.pending_activities == [] and done.status is PlanStatus.COMPLETED
    assert any("nothing to revise" in w for w in done.warnings)


async def test_update_errors(session):
    s, me, *_rest, report = await setup(session)
    gen = generator(session)
    plan = await gen.generate_plan(me.id, report, total_minutes=60)
    other = await s.user()
    await session.commit()
    with pytest.raises(PlanNotFoundError):
        await gen.update_plan(plan.plan_id, user_id=other.id)
    with pytest.raises(PlanNotFoundError):
        await gen.update_plan(uuid.uuid4(), user_id=me.id)
    with pytest.raises(PlanNotFoundError):  # unknown plan, owner lookup
        await gen.update_plan(uuid.uuid4())
    with pytest.raises(PlanValidationError):  # reanalyze without a gap analyzer
        await gen.update_plan(plan.plan_id, user_id=me.id, reanalyze=True)
    foreign = await save_report(session, other)
    with pytest.raises(PlanGapReportNotFoundError):
        await gen.update_plan(plan.plan_id, foreign, user_id=me.id)
    # A failed update changes nothing.
    fetched = await gen.get_plan(plan.plan_id, me.id)
    assert fetched.revision == 1 and len(fetched.activities) == len(plan.activities)


async def test_update_with_reanalyze_uses_new_quiz_results(session):
    s, me, algebra, calculus, _report = await setup(session)
    qa, qc = await s.question(me, algebra), await s.question(me, calculus)
    for day in range(3):
        att = await s.attempt(me, day)
        await s.answer(att, qa, 0.2)
        await s.answer(att, qc, 0.1)
    await session.commit()
    analyzer = GapAnalyzer(session, now=lambda: NOW)
    first = await analyzer.analyze_gaps(me.id)
    gen = generator(session, gap_analyzer=analyzer)
    plan = await gen.generate_plan(me.id, first.gap_report_id, total_minutes=120)

    for day in range(3, 9):  # Calculus answered perfectly from now on
        att = await s.attempt(me, day)
        await s.answer(att, qc, 1.0)
    await session.commit()
    updated = await gen.update_plan(plan.plan_id, user_id=me.id, reanalyze=True)
    assert updated.gap_report_id not in (None, first.gap_report_id)
    levels = {t["topic_name"]: t["level"] for t in updated.plan["topics"]}
    assert levels["Algebra"] == "weak" and levels.get("Calculus") != "weak"
    assert await count(session, GapReport) == 3  # seed + two analyses

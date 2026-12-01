"""End-to-end revision planning workflow (task 31.3).

Pipeline through the public service API, on in-memory SQLite:

    quiz results -> ``GapAnalyzer`` -> stored ``GapReport``
    -> ``RevisionPlanGenerator.generate_plan`` -> stored ``RevisionPlan`` and
       ``StudyActivity`` rows
    -> ``complete_activity`` / ``get_plan`` / ``update_plan`` / ``list_plans``

Seed data and fixtures come from ``test_revision_planning`` (Algebra and
Calculus weak, Geometry medium, Statistics strong, Calculus requires Algebra).
Nothing shared is modified; everything specific to this file is defined here.

Requirements: 6.1 (priority from the gap report), 6.3 (activities with time
estimates), 6.5 (spaced repetition intervals).
"""

from __future__ import annotations

import uuid
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone

import pytest
import pytest_asyncio
from sqlalchemy import select

from backend.ai.plan.scheduling import KIND_ACTIVITY, KIND_SPACED_REVIEW
from backend.ai.plan_generator import (
    PlanActivityNotFoundError,
    PlanNotFoundError,
    PlanValidationError,
    RevisionPlanGenerator,
)
from backend.models.analytics import ActivityType, GapReport, PlanStatus, RevisionPlan, StudyActivity
from tests.integration.test_revision_planning import (  # noqa: F401 - fixtures
    START,
    TOTAL,
    World,
    analyze,
    report,
    session,
    world,
)

SR_INTERVALS = (1, 3, 7, 14)  # SM-2 style base intervals (days) between reviews
COMPLETED_AT = datetime(2024, 2, 2, 9, 0, tzinfo=timezone.utc)


# --------------------------------------------------------------------------- #
# Local helpers and fixtures
# --------------------------------------------------------------------------- #


def new_generator(session) -> RevisionPlanGenerator:
    return RevisionPlanGenerator(session, clock=lambda: START,
                                 now=lambda: COMPLETED_AT)


async def stored_rows(session, plan_id: uuid.UUID) -> list[StudyActivity]:
    result = await session.execute(
        select(StudyActivity).where(StudyActivity.plan_id == plan_id))
    return list(result.scalars())


def meta(row: StudyActivity) -> dict:
    return dict(row.metadata_ or {})


@pytest_asyncio.fixture
async def gap_row(session, report) -> GapReport:
    row = await session.get(GapReport, report.gap_report_id)
    assert row is not None
    return row


@pytest_asyncio.fixture
async def generator(session) -> RevisionPlanGenerator:
    return new_generator(session)


@pytest_asyncio.fixture
async def plan(generator, world, gap_row):
    """Plan generated from the stored gap report (no exam date)."""
    return await generator.generate_plan(world.me.id, gap_row, total_minutes=TOTAL)


# --------------------------------------------------------------------------- #
# Gap report -> revision plan -> scheduling (Req 6.1, 6.3)
# --------------------------------------------------------------------------- #


async def test_gap_report_becomes_stored_plan_with_scheduled_activities(
        session, world: World, report, plan):
    stored = await session.get(RevisionPlan, plan.plan_id)
    assert stored.user_id == world.me.id
    assert stored.gap_report_id == report.gap_report_id
    assert stored.status is PlanStatus.ACTIVE
    assert stored.total_time_minutes == TOTAL

    rows = await stored_rows(session, plan.plan_id)
    assert rows and all(r.user_id == world.me.id for r in rows)
    # Only the weak and medium topics of this user are planned; the strong
    # topic and the other user's topic of the same name are not.
    assert {r.topic_id for r in rows} == {world.algebra.id, world.calculus.id,
                                          world.geometry.id}
    # Everything is dated on or after the start date, none is completed yet.
    assert all(r.scheduled_date is not None and r.scheduled_date >= START for r in rows)
    assert all(r.completed_at is None for r in rows)
    assert stored.estimated_completion_date >= max(r.scheduled_date for r in rows)

    data = stored.plan_data
    assert data["gap_report_id"] == str(report.gap_report_id)
    assert data["progress"] == {"completed_activities": 0, "completed_minutes": 0,
                                "remaining_minutes": TOTAL}
    # Topics are listed in study order (prerequisite first); ``rank`` is the priority rank.
    assert [t["topic_name"] for t in data["topics"]] == ["Algebra", "Calculus", "Geometry"]
    assert [t["topic_name"] for t in sorted(data["topics"], key=lambda t: t["rank"])] == [
        "Calculus", "Algebra", "Geometry"]


async def test_activities_have_time_estimates_and_budget_is_respected(
        session, world: World, plan):
    rows = await stored_rows(session, plan.plan_id)
    per_topic: dict[uuid.UUID, int] = defaultdict(int)
    for r in rows:
        m = meta(r)
        assert r.duration_minutes and r.duration_minutes > 0
        assert m["estimated_minutes"] == r.duration_minutes
        assert m["title"] and m["description"]
        if m["kind"] == KIND_ACTIVITY:  # spaced reviews are extra time
            per_topic[r.topic_id] += r.duration_minutes
    planned = {t["topic_id"]: t["minutes"] for t in plan.plan["topics"]}
    assert per_topic == {uuid.UUID(k): v for k, v in planned.items()}
    assert sum(per_topic.values()) == TOTAL
    # Priority drives time: Calculus > Algebra > Geometry.
    assert per_topic[world.calculus.id] > per_topic[world.algebra.id] > \
        per_topic[world.geometry.id]


async def test_scheduling_orders_prerequisite_first_and_respects_daily_capacity(
        session, world: World, plan):
    rows = await stored_rows(session, plan.plan_id)
    first_activity = {
        t: min(r.scheduled_date for r in rows
               if r.topic_id == t and meta(r)["kind"] == KIND_ACTIVITY)
        for t in (world.algebra.id, world.calculus.id)}
    last_algebra = max(r.scheduled_date for r in rows
                       if r.topic_id == world.algebra.id and meta(r)["kind"] == KIND_ACTIVITY)
    assert last_algebra <= first_activity[world.calculus.id]
    # The service returns activities sorted by date.
    dates = [a.scheduled_date for a in plan.activities]
    assert dates == sorted(dates)
    # No day is loaded beyond the planned daily capacity.
    capacity = plan.plan["daily_capacity_minutes"]
    per_day: dict[date, int] = defaultdict(int)
    for r in rows:
        per_day[r.scheduled_date] += r.duration_minutes
    assert capacity and max(per_day.values()) <= capacity


async def test_plan_is_readable_by_owner_only(session, generator, world: World, plan):
    again = await generator.get_plan(plan.plan_id, world.me.id)
    assert again.plan_id == plan.plan_id
    assert [a.id for a in again.activities] == [a.id for a in plan.activities]
    listed = await generator.list_plans(world.me.id, PlanStatus.ACTIVE)
    assert [p.plan_id for p in listed] == [plan.plan_id]
    assert await generator.list_plans(world.other.id) == []
    with pytest.raises(PlanNotFoundError):
        await generator.get_plan(plan.plan_id, world.other.id)


async def test_exam_date_bounds_the_stored_schedule(session, generator, world: World, gap_row):
    exam = START + timedelta(days=10)
    result = await generator.generate_plan(world.me.id, gap_row, total_minutes=TOTAL,
                                           exam_date=exam)
    rows = await stored_rows(session, result.plan_id)
    assert rows and all(r.scheduled_date < exam for r in rows)
    assert result.plan["exam_date"] == exam.isoformat()


# --------------------------------------------------------------------------- #
# Spaced repetition intervals (Req 6.5)
# --------------------------------------------------------------------------- #


async def test_spaced_reviews_are_stored_at_increasing_intervals(
        session, world: World, plan):
    rows = await stored_rows(session, plan.plan_id)
    for topic in (world.algebra, world.calculus, world.geometry):
        done = max(r.scheduled_date for r in rows
                   if r.topic_id == topic.id and meta(r)["kind"] == KIND_ACTIVITY)
        reviews = sorted((r for r in rows if r.topic_id == topic.id
                          and meta(r)["kind"] == KIND_SPACED_REVIEW),
                         key=lambda r: meta(r)["repetition"])
        assert [meta(r)["repetition"] for r in reviews] == [1, 2, 3, 4], topic.name
        assert all(r.activity_type is ActivityType.REVIEW for r in reviews)
        for r, base in zip(reviews, SR_INTERVALS):
            interval = meta(r)["interval_days"]
            # Never earlier than the base interval; a full day may push it back a bit.
            assert base <= interval <= base + 2, (topic.name, base, interval)
            assert r.scheduled_date == done + timedelta(days=interval)
        # Later repetitions are farther from the last study session.
        gaps = [meta(r)["interval_days"] for r in reviews]
        assert gaps == sorted(gaps) and len(set(gaps)) == len(gaps)


async def test_reviews_never_fall_after_the_exam(session, generator, world: World, gap_row):
    exam = START + timedelta(days=10)
    result = await generator.generate_plan(world.me.id, gap_row, total_minutes=TOTAL,
                                           exam_date=exam)
    rows = await stored_rows(session, result.plan_id)
    reviews = [r for r in rows if meta(r)["kind"] == KIND_SPACED_REVIEW]
    assert reviews and all(r.scheduled_date < exam for r in reviews)
    # Each topic still ends with a review on the last study day before the exam.
    for topic in (world.algebra, world.calculus, world.geometry):
        assert any(r.topic_id == topic.id and r.scheduled_date == exam - timedelta(days=1)
                   for r in reviews)


# --------------------------------------------------------------------------- #
# Activity completion tracking (Req 6.3)
# --------------------------------------------------------------------------- #


async def test_complete_activity_records_completion_and_is_idempotent(
        session, generator, world: World, plan):
    target = plan.activities[0]
    total = len(plan.activities)
    first = await generator.complete_activity(
        plan.plan_id, target.id, world.me.id, duration_minutes=17, notes="Did the worked examples")
    assert not first.already_completed
    assert first.pending_count == total - 1
    assert first.plan_status is PlanStatus.ACTIVE
    assert first.activity.completed and first.activity.status == "completed"
    assert first.activity.completed_at == COMPLETED_AT
    assert first.activity.duration_minutes == 17  # actual replaces the estimate

    row = await session.get(StudyActivity, target.id)
    # SQLite drops the time zone of stored datetimes.
    assert row.completed_at.replace(tzinfo=None) == COMPLETED_AT.replace(tzinfo=None)
    assert row.duration_minutes == 17 and row.notes == "Did the worked examples"
    assert meta(row)["estimated_minutes"] == target.estimated_minutes

    again = await generator.complete_activity(
        plan.plan_id, target.id, world.me.id, duration_minutes=99, notes="ignored")
    assert again.already_completed and again.pending_count == total - 1
    await session.refresh(row)
    assert row.duration_minutes == 17 and row.notes == "Did the worked examples"

    view = await generator.get_plan(plan.plan_id, world.me.id)
    assert [a.id for a in view.completed_activities] == [target.id]
    assert len(view.pending_activities) == total - 1


async def test_completion_is_user_scoped_and_validated(
        session, generator, world: World, plan):
    target = plan.activities[0]
    with pytest.raises(PlanNotFoundError):
        await generator.complete_activity(plan.plan_id, target.id, world.other.id)
    with pytest.raises(PlanActivityNotFoundError):
        await generator.complete_activity(plan.plan_id, uuid.uuid4(), world.me.id)
    with pytest.raises(PlanValidationError):
        await generator.complete_activity(plan.plan_id, target.id, world.me.id,
                                          duration_minutes=-5)
    await session.refresh(await session.get(StudyActivity, target.id))
    assert (await session.get(StudyActivity, target.id)).completed_at is None


async def test_update_plan_keeps_completed_work_and_replans_the_rest(
        session, generator, world: World, gap_row, plan):
    activities = [a for a in plan.activities if a.kind == KIND_ACTIVITY]
    done = activities[:2]
    for a in done:
        await generator.complete_activity(plan.plan_id, a.id, world.me.id,
                                          duration_minutes=a.estimated_minutes)
    completed_minutes = sum(a.estimated_minutes for a in done)
    pending_before = {a.id for a in plan.activities} - {a.id for a in done}

    updated = await generator.update_plan(plan.plan_id, gap_row, user_id=world.me.id)

    assert updated.plan_id == plan.plan_id and updated.revision == 2
    assert updated.status is PlanStatus.ACTIVE
    assert {a.id for a in updated.completed_activities} == {a.id for a in done}
    # Pending sessions were replaced by newly scheduled ones.
    assert pending_before.isdisjoint({a.id for a in updated.pending_activities})
    assert all(a.revision == 2 for a in updated.pending_activities)
    progress = updated.plan["progress"]
    assert progress["completed_activities"] == 2
    assert progress["completed_minutes"] == completed_minutes
    assert progress["remaining_minutes"] == TOTAL - completed_minutes
    assert updated.total_minutes == TOTAL
    assert updated.changes["replaced_pending"] == len(pending_before)
    assert len(updated.plan["history"]) == 1

    stored = await session.get(RevisionPlan, plan.plan_id)
    assert stored.total_time_minutes == TOTAL
    rows = await stored_rows(session, plan.plan_id)
    assert sum(1 for r in rows if r.completed_at is not None) == 2


async def test_completing_every_activity_completes_the_plan(
        session, generator, world: World, plan):
    last = None
    for a in plan.activities:
        last = await generator.complete_activity(plan.plan_id, a.id, world.me.id)
    assert last.pending_count == 0 and last.plan_status is PlanStatus.COMPLETED

    stored = await session.get(RevisionPlan, plan.plan_id)
    await session.refresh(stored)
    assert stored.status is PlanStatus.COMPLETED
    assert [p.plan_id for p in await generator.list_plans(world.me.id, PlanStatus.COMPLETED)] \
        == [plan.plan_id]
    assert await generator.list_plans(world.me.id, PlanStatus.ACTIVE) == []
    # A finished plan can no longer be re-planned.
    with pytest.raises(PlanValidationError):
        await generator.update_plan(plan.plan_id, user_id=world.me.id)

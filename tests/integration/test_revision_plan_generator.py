"""RevisionPlanGenerator end to end on in-memory SQLite (task 17.6, service level).

Same seed data as ``test_revision_planning`` (quiz results -> real
``GapAnalyzer`` -> stored ``GapReport``), but planning goes through the
public service API from the design (task 17.5)::

    generate_plan(user_id, gap_report, time_available, exam_date=None) -> RevisionPlan
    update_plan(plan_id, new_gap_report) -> RevisionPlan

and the assertions check what is persisted: the ``RevisionPlan`` row and
its ``StudyActivity`` rows.

The tests skip while ``backend.ai.plan_generator.RevisionPlanGenerator`` is
not implemented.

Requirements: 6.1, 6.2, 6.3, 6.4, 6.5, 6.6.
"""

from __future__ import annotations

import inspect
import uuid
from collections import defaultdict
from datetime import date, timedelta

import pytest
import pytest_asyncio
from sqlalchemy import select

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

plan_generator = pytest.importorskip("backend.ai.plan_generator")
RevisionPlanGenerator = getattr(plan_generator, "RevisionPlanGenerator", None)
pytestmark = pytest.mark.skipif(
    RevisionPlanGenerator is None,
    reason="RevisionPlanGenerator (task 17.5) is not implemented yet",
)


def make_generator(session):
    """Build the service; pass a fixed clock when the constructor accepts one."""
    params = inspect.signature(RevisionPlanGenerator).parameters
    kwargs = {}
    if "clock" in params:
        kwargs["clock"] = lambda: START
    return RevisionPlanGenerator(session, **kwargs)


async def gap_row(session, report_result) -> GapReport:
    return await session.get(GapReport, report_result.gap_report_id)


async def activities_of(session, plan: RevisionPlan) -> list[StudyActivity]:
    rows = await session.execute(
        select(StudyActivity).where(StudyActivity.plan_id == plan.id))
    return list(rows.scalars())


def minutes_by_topic(acts: list[StudyActivity]) -> dict[uuid.UUID, int]:
    out: dict[uuid.UUID, int] = defaultdict(int)
    for a in acts:
        out[a.topic_id] += a.duration_minutes or 0
    return out


@pytest_asyncio.fixture
async def generated(session, world, report):
    gen = make_generator(session)
    plan = await gen.generate_plan(str(world.me.id), await gap_row(session, report),
                                   timedelta(minutes=TOTAL))
    return gen, plan


async def test_generate_plan_persists_plan_and_activities(session, world, report, generated):
    _, plan = generated
    stored = await session.get(RevisionPlan, plan.id)
    assert stored is not None
    assert stored.user_id == world.me.id
    assert stored.gap_report_id == report.gap_report_id
    assert stored.total_time_minutes == TOTAL
    assert stored.status is PlanStatus.ACTIVE
    assert stored.plan_data
    acts = await activities_of(session, stored)
    assert acts
    assert all(a.user_id == world.me.id for a in acts)
    # Only weak and medium topics of this user are planned (Req 6.1).
    planned = {a.topic_id for a in acts}
    assert planned == {world.algebra.id, world.calculus.id, world.geometry.id}
    assert all(a.activity_type in set(ActivityType) for a in acts)
    assert all(a.scheduled_date is not None and a.scheduled_date >= START for a in acts)
    if stored.estimated_completion_date is not None:
        assert stored.estimated_completion_date >= max(a.scheduled_date for a in acts)


async def test_priority_drives_time_and_prerequisite_comes_first(session, world, generated):
    _, plan = generated
    acts = await activities_of(session, plan)
    minutes = minutes_by_topic(acts)
    # Calculus (priority 0.93) > Algebra (0.64) > Geometry (0.44) (Req 6.1, 6.2).
    assert minutes[world.calculus.id] > minutes[world.algebra.id] > minutes[world.geometry.id]
    # Algebra is Calculus' prerequisite (Req 6.6).
    first = {t: min(a.scheduled_date for a in acts if a.topic_id == t)
             for t in (world.algebra.id, world.calculus.id)}
    assert first[world.algebra.id] <= first[world.calculus.id]


async def test_spaced_reviews_are_scheduled_after_study(session, world, generated):
    _, plan = generated
    acts = await activities_of(session, plan)
    for topic in (world.algebra, world.calculus, world.geometry):
        dates = sorted({a.scheduled_date for a in acts if a.topic_id == topic.id
                        and a.activity_type is ActivityType.REVIEW})
        # Reviews repeat on several later days (Req 6.5).
        assert len(dates) >= 2, topic.name


async def test_exam_date_bounds_persisted_schedule(session, world, report):
    exam = START + timedelta(days=10)
    plan = await make_generator(session).generate_plan(
        str(world.me.id), await gap_row(session, report), timedelta(minutes=TOTAL),
        exam_date=exam)
    acts = await activities_of(session, plan)
    assert acts and all(a.scheduled_date < exam for a in acts)


async def test_update_plan_reflects_new_quiz_results(session, world: World, report, generated):
    gen, before = generated
    before_minutes = minutes_by_topic(await activities_of(session, before))
    for _ in range(3):  # Calculus 10% -> 55% (medium)
        await world.quiz({"calculus": 1.0})
    new_report = await analyze(session, world)

    after = await gen.update_plan(str(before.id), await gap_row(session, new_report))
    stored = await session.get(RevisionPlan, after.id)
    assert stored.user_id == world.me.id
    assert stored.gap_report_id == new_report.gap_report_id
    acts = await activities_of(session, stored)
    after_minutes = minutes_by_topic(acts)
    assert after_minutes[world.calculus.id] < before_minutes[world.calculus.id]
    assert after_minutes[world.algebra.id] > before_minutes[world.algebra.id]
    # Calculus is no longer weak, so no "learn from scratch" study block (Req 6.4).
    assert ActivityType.STUDY not in {a.activity_type for a in acts
                                      if a.topic_id == world.calculus.id}
    if after.id != before.id:
        old = await session.get(RevisionPlan, before.id)
        await session.refresh(old)
        assert old.status is not PlanStatus.ACTIVE

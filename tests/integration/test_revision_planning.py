"""Revision planning end to end on in-memory SQLite (task 17.6).

Pipeline: quiz results seeded in the database -> the real ``GapAnalyzer``
(compiled gap workflow, no chat model or retrieval, so the deterministic
fallbacks run) stores a ``GapReport`` -> the compiled revision planning
workflow (``build_revision_plan_workflow``) loads that report by id and
plans from it.

Seed data (user "me", attempts on days 0-2 after ``T0``):

* Algebra: 20, 30, 40 -> 30% (weak), importance 0.5.
* Calculus: 10, 10, 10 -> 10% (weak), importance 1.0, explicit prerequisite
  Algebra, grader misconception on every answer.
* Geometry: 60, 60, 60 -> 60% (medium), importance 0.8.
* Statistics: 90, 90, 90 -> 90% (strong, never planned).

Priorities (design formula): Calculus 0.7*0.9 + 0.3*1.0 = 0.93, Algebra
0.7*0.7 + 0.3*0.5 = 0.64, Geometry 0.5*0.4 + 0.3*0.8 = 0.44. So Calculus
ranks first but Algebra, its prerequisite, is studied first.

Another user has a topic with the same name and wrong answers; it must
never reach the plan.

Requirements: 6.1 (priority), 6.2 (time allocation), 6.3 (activities),
6.4 (updates from new quiz results), 6.5 (spaced repetition), 6.6
(dependencies).
"""

from __future__ import annotations

import uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from typing import AsyncIterator, Optional

import pytest
import pytest_asyncio
from sqlalchemy import MetaData
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from backend.ai.gap_analyzer import GapAnalysisResult, GapAnalyzer
from backend.ai.plan.scheduling import (
    CHECKPOINT_EXAM,
    CHECKPOINT_TOPIC,
    KIND_ACTIVITY,
    KIND_SPACED_REVIEW,
)
from backend.ai.workflows.plan_workflow import PlanWorkflowDeps, build_revision_plan_workflow
from backend.database.base import Base
from backend.models.analytics import ActivityType
from backend.models.topic import Topic
from backend.models.user import User
from tests.unit.test_gap_performance import T0, Seeder
from tests.unit.test_gap_workflow import NOW

TABLES = ("users", "documents", "content_chunks", "topics", "topic_content_mappings",
          "questions", "quizzes", "quiz_attempts", "answers", "gap_reports",
          "revision_plans", "study_activities")

START = date(2024, 2, 1)
TOTAL = 300
CALC_MISCONCEPTION = "Forgets the chain rule when differentiating composites"
INTERVALS = (1, 3, 7, 14)


def sqlite_metadata() -> MetaData:
    # The JSONB -> JSON DDL hook is registered by tests.unit.test_gap_performance.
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


# --------------------------------------------------------------------------- #
# Seeding
# --------------------------------------------------------------------------- #


@dataclass
class World:
    seeder: Seeder
    me: User
    other: User
    algebra: Topic
    calculus: Topic
    geometry: Topic
    statistics: Topic
    foreign: Topic
    questions: dict[str, object]
    next_day: int = 3

    @property
    def names(self) -> dict[uuid.UUID, str]:
        return {t.id: t.name for t in (self.algebra, self.calculus, self.geometry,
                                       self.statistics)}

    async def quiz(self, scores: dict[str, float]) -> None:
        """One more completed attempt with the given score per topic key."""
        attempt = await self.seeder.attempt(self.me, self.next_day)
        self.next_day += 1
        for key, score in scores.items():
            await self.seeder.answer(attempt, self.questions[key], score)
        await self.seeder.session.commit()


async def _topic(s: Seeder, user: User, name: str, importance: float,
                 prerequisites: Optional[list[Topic]] = None) -> Topic:
    t = await s.topic(user, name)
    t.importance = importance
    if prerequisites:
        t.metadata_ = {"prerequisites": [str(p.id) for p in prerequisites]}
    await s.session.flush()
    return t


async def seed(session: AsyncSession) -> World:
    s = Seeder(session)
    me, other = await s.user(), await s.user()
    algebra = await _topic(s, me, "Algebra", 0.5)
    calculus = await _topic(s, me, "Calculus", 1.0, [algebra])
    geometry = await _topic(s, me, "Geometry", 0.8)
    statistics = await _topic(s, me, "Statistics", 1.0)
    topics = {"algebra": algebra, "calculus": calculus, "geometry": geometry,
              "statistics": statistics}
    questions = {k: await s.question(me, t) for k, t in topics.items()}
    rows = [(0.2, 0.1, 0.6, 0.9), (0.3, 0.1, 0.6, 0.9), (0.4, 0.1, 0.6, 0.9)]
    for day, (a, c, g, st) in enumerate(rows):
        att = await s.attempt(me, day)
        await s.answer(att, questions["algebra"], a)
        await s.answer(att, questions["calculus"], c,
                       details={"misconceptions": [CALC_MISCONCEPTION]})
        await s.answer(att, questions["geometry"], g)
        await s.answer(att, questions["statistics"], st)
    foreign = await _topic(s, other, "Calculus", 1.0)
    fq = await s.question(other, foreign)
    await s.answer(await s.attempt(other, 0), fq, 0.0)
    await session.commit()
    return World(s, me, other, algebra, calculus, geometry, statistics, foreign, questions)


async def analyze(session: AsyncSession, w: World) -> GapAnalysisResult:
    result = await GapAnalyzer(session, now=lambda: NOW).analyze_gaps(w.me.id)
    assert result.gap_report_id is not None
    return result


async def plan(session: AsyncSession, w: World, report: GapAnalysisResult,
               **inputs) -> dict:
    deps = PlanWorkflowDeps(session=session, clock=lambda: START)
    state = {"user_id": str(w.me.id), "gap_report_id": str(report.gap_report_id),
             "total_minutes": TOTAL, **inputs}
    final = await build_revision_plan_workflow(deps).ainvoke(state)
    assert final.get("error") is None, final.get("error")
    return final


@pytest_asyncio.fixture
async def world(session) -> World:
    return await seed(session)


@pytest_asyncio.fixture
async def report(session, world) -> GapAnalysisResult:
    return await analyze(session, world)


def expected_split(priorities: list[float], total: int) -> list[int]:
    """Largest-remainder split, computed independently of the planner."""
    exact = [total * p / sum(priorities) for p in priorities]
    base = [int(x) for x in exact]
    for i in sorted(range(len(exact)), key=lambda i: (-(exact[i] - base[i]), i))[
            :total - sum(base)]:
        base[i] += 1
    return base


# --------------------------------------------------------------------------- #
# Gap report -> plan: prioritization, dependencies, time (Req 6.1, 6.2, 6.6)
# --------------------------------------------------------------------------- #


async def test_gap_report_feeds_the_plan(world, report):
    assert set(report.weak_topic_ids) == {world.algebra.id, world.calculus.id}
    assert report.medium_topic_ids == [world.geometry.id]
    assert report.strong_topic_ids == [world.statistics.id]


async def test_topics_prioritized_by_weakness_and_importance(session, world, report):
    final = await plan(session, world, report)
    ranked = final["prioritized_topics"]
    assert [p.topic.topic_id for p in ranked] == [
        world.calculus.id, world.algebra.id, world.geometry.id]
    assert [p.rank for p in ranked] == [1, 2, 3]
    assert [p.priority for p in ranked] == pytest.approx([0.93, 0.64, 0.44])
    assert [p.topic.level for p in ranked] == ["weak", "weak", "medium"]
    # Strong topics and other users' topics are never planned.
    planned = {p.topic.topic_id for p in ranked}
    assert world.statistics.id not in planned and world.foreign.id not in planned


async def test_prerequisite_is_studied_before_dependent(session, world, report):
    final = await plan(session, world, report)
    assert final["has_dependencies"] is True
    assert final["dependencies"][world.calculus.id] == frozenset({world.algebra.id})
    assert final["broken_dependencies"] == []
    order = [p.topic.topic_id for p in final["ordered_topics"]]
    assert order == [world.algebra.id, world.calculus.id, world.geometry.id]
    # The activities and the calendar keep that order: every Algebra activity
    # is placed no later than the first Calculus activity.
    acts = final["activities"]
    first_calc = min(a.order for a in acts if a.topic_id == world.calculus.id)
    assert all(a.order < first_calc for a in acts if a.topic_id == world.algebra.id)
    sessions = [s for s in final["schedule"] if s.kind == KIND_ACTIVITY]
    last_alg = max(s.day for s in sessions if s.topic_id == world.algebra.id)
    first_calc_day = min(s.day for s in sessions if s.topic_id == world.calculus.id)
    assert last_alg <= first_calc_day


async def test_time_allocated_proportionally_to_priority(session, world, report):
    final = await plan(session, world, report)
    allocs = final["allocations"]
    assert [a.topic.topic.topic_id for a in allocs] == [
        world.algebra.id, world.calculus.id, world.geometry.id]
    minutes = [a.minutes for a in allocs]
    assert sum(minutes) == TOTAL
    assert minutes == expected_split([0.64, 0.93, 0.44], TOTAL) == [95, 139, 66]
    # time_available as a timedelta gives the same split.
    again = await plan(session, world, report, total_minutes=None,
                       time_available=timedelta(hours=5))
    assert [a.minutes for a in again["allocations"]] == minutes


# --------------------------------------------------------------------------- #
# Activities (Req 6.3)
# --------------------------------------------------------------------------- #


async def test_activities_have_estimated_times_matching_allocations(session, world, report):
    final = await plan(session, world, report)
    acts = final["activities"]
    assert [a.id for a in acts] == [f"act-{i}" for i in range(1, len(acts) + 1)]
    per_topic: dict[uuid.UUID, int] = defaultdict(int)
    for a in acts:
        assert a.estimated_minutes > 0 and a.title and a.description
        per_topic[a.topic_id] += a.estimated_minutes
    assert per_topic == {a.topic.topic.topic_id: a.minutes for a in final["allocations"]}

    def kinds(topic: Topic) -> set[ActivityType]:
        return {a.activity_type for a in acts if a.topic_id == topic.id}

    # Weak topics: study, practice and review; medium: review and practice.
    assert kinds(world.calculus) == {ActivityType.STUDY, ActivityType.PRACTICE,
                                     ActivityType.REVIEW}
    assert kinds(world.geometry) == {ActivityType.REVIEW, ActivityType.PRACTICE}
    # The gap report's misconception becomes part of Calculus' review.
    (review,) = [a for a in acts if a.topic_id == world.calculus.id
                 and a.activity_type is ActivityType.REVIEW]
    assert CALC_MISCONCEPTION in review.misconceptions
    assert CALC_MISCONCEPTION in review.description


# --------------------------------------------------------------------------- #
# Spaced repetition and checkpoints (Req 6.5, 6.4)
# --------------------------------------------------------------------------- #


async def test_spaced_reviews_follow_sm2_intervals_without_exam(session, world, report):
    final = await plan(session, world, report)
    schedule = final["schedule"]
    assert final["start_date"] == START and final["unscheduled_activities"] == []
    assert [s.id for s in schedule] == [f"ses-{i}" for i in range(1, len(schedule) + 1)]
    assert [s.scheduled_date for s in schedule] == sorted(s.scheduled_date for s in schedule)
    for topic in (world.algebra, world.calculus, world.geometry):
        done = max(s.day for s in schedule
                   if s.kind == KIND_ACTIVITY and s.topic_id == topic.id)
        reviews = sorted((s for s in schedule if s.kind == KIND_SPACED_REVIEW
                          and s.topic_id == topic.id), key=lambda s: s.repetition)
        assert [r.repetition for r in reviews] == [1, 2, 3, 4]
        assert all(r.activity_type is ActivityType.REVIEW for r in reviews)
        # Each review is on its interval day, or at most 2 days later when full.
        for r, interval in zip(reviews, INTERVALS):
            assert r.interval_days == r.day - done
            assert interval <= r.interval_days <= interval + 2
            assert r.scheduled_date == START + timedelta(days=r.day)
    # One topic quiz checkpoint per topic, after its last activity.
    topic_quizzes = [c for c in final["checkpoints"] if c.kind == CHECKPOINT_TOPIC]
    assert [c.topic_ids[0] for c in topic_quizzes] == [
        world.algebra.id, world.calculus.id, world.geometry.id]
    assert final["estimated_completion_date"] >= max(s.scheduled_date for s in schedule)


async def test_exam_date_bounds_schedule_and_compresses_reviews(session, world, report):
    exam = START + timedelta(days=10)
    final = await plan(session, world, report, exam_date=exam.isoformat())
    last = exam - timedelta(days=1)
    schedule = final["schedule"]
    assert final["last_study_date"] == last
    assert all(s.scheduled_date <= last for s in schedule)
    assert final["unscheduled_activities"] == []
    # Reviews past the exam are dropped; each topic gets a final review on the
    # last study day instead.
    for topic in (world.algebra, world.calculus, world.geometry):
        reviews = [s for s in schedule if s.kind == KIND_SPACED_REVIEW
                   and s.topic_id == topic.id]
        assert any(r.scheduled_date == last for r in reviews)
        assert len(reviews) < len(INTERVALS) + 1
    assert any("dropped" in w for w in final["warnings"])
    (pre_exam,) = [c for c in final["checkpoints"] if c.kind == CHECKPOINT_EXAM]
    assert pre_exam.scheduled_date == last
    assert set(pre_exam.topic_ids) == {world.algebra.id, world.calculus.id,
                                       world.geometry.id}


async def test_too_little_time_before_exam_leaves_tail_unscheduled(session, world, report):
    exam = START + timedelta(days=1)  # one study day
    final = await plan(session, world, report, exam_date=exam, daily_minutes=60)
    unscheduled = final["unscheduled_activities"]
    assert unscheduled
    scheduled_ids = [s.activity_id for s in final["schedule"] if s.kind == KIND_ACTIVITY]
    all_ids = [a.id for a in final["activities"]]
    # Scheduled activities are a prefix of the plan, unscheduled ones the tail.
    assert all_ids == scheduled_ids + [a.id for a in unscheduled]
    assert all(s.scheduled_date == START for s in final["schedule"])
    assert any("not enough time" in w for w in final["warnings"])


# --------------------------------------------------------------------------- #
# Plan updates from new quiz results (Req 6.4), pipeline level
# --------------------------------------------------------------------------- #


async def test_new_quiz_results_change_the_next_plan(session, world, report):
    before = await plan(session, world, report)
    # Three perfect Calculus quizzes: (0.1 * 3 + 1.0 * 3) / 6 = 55% -> medium.
    for _ in range(3):
        await world.quiz({"calculus": 1.0})
    new_report = await analyze(session, world)
    assert new_report.gap_report_id != report.gap_report_id
    assert new_report.weak_topic_ids == [world.algebra.id]
    assert world.calculus.id in new_report.medium_topic_ids

    after = await plan(session, world, new_report)
    ranked = after["prioritized_topics"]
    assert [p.topic.topic_id for p in ranked] == [
        world.algebra.id, world.calculus.id, world.geometry.id]
    calc = next(p for p in ranked if p.topic.topic_id == world.calculus.id)
    assert calc.topic.level == "medium"
    assert calc.priority == pytest.approx(0.5 * 0.45 + 0.3)

    def minutes(state, topic):
        return next(a.minutes for a in state["allocations"]
                    if a.topic.topic.topic_id == topic.id)

    assert minutes(after, world.calculus) < minutes(before, world.calculus)
    assert minutes(after, world.algebra) > minutes(before, world.algebra)
    assert sum(a.minutes for a in after["allocations"]) == TOTAL
    # Calculus no longer gets a "learn from scratch" study block.
    assert ActivityType.STUDY not in {a.activity_type for a in after["activities"]
                                      if a.topic_id == world.calculus.id}
    # The prerequisite still comes first.
    assert after["ordered_topics"][0].topic.topic_id == world.algebra.id


async def test_mastering_every_gap_leaves_nothing_to_plan(session, world, report):
    for _ in range(12):
        await world.quiz({"algebra": 1.0, "calculus": 1.0, "geometry": 1.0})
    new_report = await analyze(session, world)
    assert new_report.weak_topic_ids == [] and new_report.medium_topic_ids == []
    final = await plan(session, world, new_report)
    assert final["prioritized_topics"] == [] and final["activities"] == []
    assert final["schedule"] == [] and final["checkpoints"] == []
    assert any("nothing to revise" in w for w in final["warnings"])

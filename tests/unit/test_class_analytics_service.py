"""Unit tests for ClassAnalyticsService (task 22.2, Req 9.1, 9.2, 9.3, 9.4, 9.6).

In-memory SQLite built from the real model metadata, like the class and
dashboard service tests.
"""

from __future__ import annotations

import dataclasses
import uuid
from datetime import timedelta, timezone
from typing import AsyncIterator, Optional, Union

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

import backend.services.class_analytics_service as module
from backend.ai.gap.performance import TopicLevel
from backend.models.quiz import AttemptStatus
from backend.models.topic import Topic
from backend.models.user import User, UserRole
from backend.services.class_analytics_service import (
    REASON_CLASS_TOO_SMALL,
    SEVERITY_HIGH,
    SEVERITY_MODERATE,
    ClassAnalyticsConfig,
    ClassAnalyticsFilters,
    ClassAnalyticsService,
    ClassNotFoundError,
    ClassUnavailableError,
    InvalidClassRequestError,
    normalize_topic_name,
)
from backend.services.class_service import ClassService
from tests.unit.test_class_service import class_metadata, make_user
from tests.unit.test_gap_performance import T0, Seeder

NOW = T0 + timedelta(days=30)

Entry = Union[float, tuple[float, dict]]


@pytest_asyncio.fixture
async def session() -> AsyncIterator[AsyncSession]:
    engine = create_async_engine("sqlite+aiosqlite://", poolclass=StaticPool,
                                 connect_args={"check_same_thread": False})
    async with engine.begin() as conn:
        await conn.run_sync(class_metadata().create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as s:
        yield s
    await engine.dispose()


async def no_sleep(_: float) -> None:
    return None


def analytics(session: AsyncSession, **kw) -> ClassAnalyticsService:
    return ClassAnalyticsService(session, now=lambda: NOW, sleep=no_sleep, **kw)


class Env:
    """A teacher, one class and helpers to add students with answers."""

    def __init__(self, session: AsyncSession, teacher: User, class_id: uuid.UUID) -> None:
        self.session = session
        self.teacher = teacher
        self.class_id = class_id
        self.seed = Seeder(session)
        self.topics: dict[tuple[uuid.UUID, str], Topic] = {}

    async def student(self, name: str, spec: Optional[dict[str, list[Entry]]] = None, *,
                      enroll: bool = True, day: int = 0,
                      status: AttemptStatus = AttemptStatus.COMPLETED) -> User:
        user = await self.seed.user()
        user.full_name = name
        await self.session.commit()
        if spec:
            await self.answers(user, spec, day=day, status=status)
        if enroll:
            await ClassService(self.session).enroll_students(
                self.teacher.id, self.class_id, student_ids=[user.id])
        return user

    async def answers(self, user: User, spec: dict[str, list[Entry]], *, day: int = 0,
                      status: AttemptStatus = AttemptStatus.COMPLETED) -> None:
        attempt = await self.seed.attempt(user, day, status)
        for topic_name, entries in spec.items():
            topic = self.topics.get((user.id, topic_name))
            if topic is None:
                topic = await self.seed.topic(user, topic_name)
                self.topics[(user.id, topic_name)] = topic
            for entry in entries:
                score, details = entry if isinstance(entry, tuple) else (entry, None)
                question = await self.seed.question(user, topic)
                await self.seed.answer(attempt, question, score, details=details)
        await self.session.commit()


async def make_env(session: AsyncSession, name: str = "Biology 10A") -> Env:
    teacher = await make_user(session, UserRole.TEACHER, "Teacher")
    info = await ClassService(session).create_class(teacher.id, name)
    return Env(session, teacher, info.id)


def mis(text: str) -> dict:
    return {"misconceptions": [text]}


async def populated(session: AsyncSession) -> tuple[Env, dict[str, User]]:
    """Five enrolled students (one without data) plus one outsider with data.

    Algebra (names differ in case/spacing): 0.2, 0.3, 0.1 weak, 0.9 strong.
    Geometry: 0.8, 0.5, 0.9. Calculus: one student only.
    """
    env = await make_env(session)
    people = {
        "ann": await env.student("Ann Secret", {
            "Algebra": [(0.2, mis("Adds exponents when multiplying bases"))] * 2,
            "Geometry": [0.8, 0.8], "Calculus": [0.3]}),
        "bob": await env.student("Bob Secret", {
            "  algebra ": [(0.3, mis("Adds exponents when multiplying bases"))] * 2,
            "Geometry": [0.5, 0.5]}),
        "cy": await env.student("Cy Secret", {
            "ALGEBRA": [(0.1, mis("Adds exponents when multiplying bases"))],
            "Geometry": [0.9]}),
        "dee": await env.student("Dee Secret", {"Algebra": [0.9, 0.9]}),
        "eve": await env.student("Eve Secret"),  # enrolled, no answers
    }
    people["outsider"] = await env.student("Out Sider", {"Algebra": [1.0] * 5}, enroll=False)
    return env, people


# --------------------------------------------------------------------------- #
# Helpers and config
# --------------------------------------------------------------------------- #


def test_normalize_topic_name():
    assert normalize_topic_name("  Linear   Algebra ") == "linear algebra"
    assert normalize_topic_name("ALGEBRA") == normalize_topic_name("algebra")
    assert normalize_topic_name(None) == ""


@pytest.mark.parametrize("kwargs", [
    {"min_students_for_topic_stats": 1}, {"weak_share_threshold": 0},
    {"weak_share_threshold": 0.8, "high_severity_share": 0.6},
    {"flag_min_gap_pct": 0}, {"flag_min_std_devs": -1}, {"flag_min_answers": 0},
    {"flag_min_class_size": 1}, {"min_students_per_misconception": 1},
])
def test_config_validation(kwargs):
    with pytest.raises(ValueError):
        ClassAnalyticsConfig(**kwargs)


# --------------------------------------------------------------------------- #
# aggregate_class_performance
# --------------------------------------------------------------------------- #


async def test_aggregate_matches_topics_by_name_and_scopes_to_class(session):
    env, _ = await populated(session)
    result = await analytics(session).aggregate_class_performance(
        env.teacher.id, env.class_id)

    assert result.students_enrolled == 5 and result.students_with_data == 4
    assert result.participation_pct == pytest.approx(80.0)
    assert result.has_data
    topics = {t.topic_key: t for t in result.topics}
    assert [t.topic_name for t in result.topics] == ["Algebra", "Calculus", "Geometry"]

    algebra = topics["algebra"]  # "  algebra " and "ALGEBRA" merged; outsider ignored
    assert algebra.students_with_data == 4 and not algebra.suppressed
    assert algebra.answered == 7  # 2 + 2 + 1 + 2
    assert algebra.mean_score_pct == pytest.approx((20 + 30 + 10 + 90) / 4)
    assert algebra.level is TopicLevel.WEAK
    assert (algebra.mastery.weak, algebra.mastery.medium, algebra.mastery.strong) == (3, 0, 1)
    assert algebra.mastery.weak_pct == pytest.approx(75.0)

    geometry = topics["geometry"]
    assert geometry.mean_score_pct == pytest.approx((80 + 50 + 90) / 3)
    assert geometry.level is TopicLevel.STRONG
    assert (geometry.mastery.weak, geometry.mastery.medium, geometry.mastery.strong) == (0, 1, 2)

    # Overall: mean of student overall scores: ann 0.2,0.2,0.8,0.8,0.3 -> 46%; bob 40%; cy 50%; dee 90%
    assert result.overall_score_pct == pytest.approx((46 + 40 + 50 + 90) / 4)
    assert result.total_answers == 13  # 5 + 4 + 2 + 2
    assert result.topic_level_counts[TopicLevel.WEAK] == 1
    assert result.topic_level_counts[TopicLevel.STRONG] == 1
    assert result.suppressed_topics == 1


async def test_small_topic_groups_are_suppressed(session):
    env, _ = await populated(session)
    result = await analytics(session).aggregate_class_performance(
        env.teacher.id, env.class_id)
    calculus = next(t for t in result.topics if t.topic_key == "calculus")
    assert calculus.suppressed and calculus.students_with_data == 1
    assert calculus.mean_score_pct is None and calculus.mastery is None
    assert calculus.answered is None
    assert calculus.level is TopicLevel.INSUFFICIENT_DATA
    assert "0.3" not in repr(calculus) and "30" not in repr(calculus)


async def test_class_of_two_reveals_no_scores(session):
    env = await make_env(session)
    await env.student("A", {"Algebra": [0.1, 0.2]})
    await env.student("B", {"Algebra": [0.9]})
    svc = analytics(session)
    result = await svc.aggregate_class_performance(env.teacher.id, env.class_id)
    assert result.students_with_data == 2
    assert result.overall_score_pct is None and result.total_answers is None
    assert result.overall_level is TopicLevel.INSUFFICIENT_DATA
    assert all(t.suppressed and t.mean_score_pct is None for t in result.topics)
    weak = await svc.identify_common_weak_topics(env.teacher.id, env.class_id)
    assert weak.topics == [] and weak.suppressed_topics == 1
    # A lower minimum shows the numbers.
    lenient = analytics(session, config=ClassAnalyticsConfig(min_students_for_topic_stats=2))
    shown = await lenient.aggregate_class_performance(env.teacher.id, env.class_id)
    assert shown.topics[0].mean_score_pct == pytest.approx(52.5)


async def test_aggregated_outputs_contain_no_student_identity(session):
    env, people = await populated(session)
    svc = analytics(session)
    results = [
        await svc.aggregate_class_performance(env.teacher.id, env.class_id),
        await svc.identify_common_weak_topics(env.teacher.id, env.class_id),
    ]
    report = await svc.generate_class_report(env.teacher.id, env.class_id)
    results.append(dataclasses.replace(report, flagged_students=None))
    for result in results:
        text = repr(result)
        for user in people.values():
            assert str(user.id) not in text
            assert user.full_name not in text
            assert user.email not in text
    assert "Secret" not in repr(results)


async def test_empty_class_and_class_without_answers(session):
    env = await make_env(session)
    svc = analytics(session)
    result = await svc.aggregate_class_performance(env.teacher.id, env.class_id)
    assert not result.has_data and result.students_enrolled == 0
    assert result.participation_pct == 0.0 and result.topics == []
    assert result.overall_score_pct is None

    await env.student("Quiet")
    result = await svc.aggregate_class_performance(env.teacher.id, env.class_id)
    assert result.students_enrolled == 1 and result.students_with_data == 0
    assert result.participation_pct == 0.0


# --------------------------------------------------------------------------- #
# identify_common_weak_topics
# --------------------------------------------------------------------------- #


async def test_common_weak_topics_ranked_with_severity_and_misconceptions(session):
    env, _ = await populated(session)
    # Trigonometry: 2 of 4 students weak (exactly 50%, included, moderate).
    for name, score in (("p", 0.1), ("q", 0.2), ("r", 0.9), ("s", 0.8)):
        await env.student(name, {"Trigonometry": [score]})
    result = await analytics(session).identify_common_weak_topics(
        env.teacher.id, env.class_id)

    assert [t.topic_key for t in result.topics] == ["algebra", "trigonometry"]
    algebra, trig = result.topics
    assert algebra.severity == SEVERITY_HIGH and algebra.weak_share_pct == pytest.approx(75.0)
    assert algebra.weak_students == 3 and algebra.students_with_data == 4
    assert algebra.class_level is TopicLevel.WEAK
    assert trig.severity == SEVERITY_MODERATE and trig.weak_share_pct == pytest.approx(50.0)
    assert result.weak_share_threshold_pct == 50.0
    # Misconception shared by three students (counts only).
    assert len(algebra.misconceptions) == 1
    m = algebra.misconceptions[0]
    assert m.description == "Adds exponents when multiplying bases"
    assert m.students_affected == 3 and m.occurrences == 5
    assert "grader" in m.sources
    assert trig.misconceptions == []
    assert not hasattr(m, "evidence")


async def test_misconception_below_student_minimum_is_hidden(session):
    env = await make_env(session)
    for i in range(3):
        await env.student(f"s{i}", {"Algebra": [(0.1, mis(f"Unique mistake {i}"))]})
    result = await analytics(session).identify_common_weak_topics(
        env.teacher.id, env.class_id)
    assert [t.topic_key for t in result.topics] == ["algebra"]
    assert result.topics[0].misconceptions == []
    lenient = analytics(session, config=ClassAnalyticsConfig(
        min_students_per_misconception=2))
    assert (await lenient.identify_common_weak_topics(
        env.teacher.id, env.class_id)).topics[0].misconceptions == []
    off = await analytics(session).identify_common_weak_topics(
        env.teacher.id, env.class_id, include_misconceptions=False)
    assert off.topics[0].misconceptions == []


async def test_weak_share_threshold_is_configurable(session):
    env = await make_env(session)
    for name, score in (("a", 0.1), ("b", 0.9), ("c", 0.9), ("d", 0.8)):
        await env.student(name, {"Algebra": [score]})
    assert (await analytics(session).identify_common_weak_topics(
        env.teacher.id, env.class_id)).topics == []
    low = analytics(session, config=ClassAnalyticsConfig(weak_share_threshold=0.25))
    assert [t.topic_key for t in (await low.identify_common_weak_topics(
        env.teacher.id, env.class_id)).topics] == ["algebra"]


async def test_no_common_weak_topics_when_class_is_strong(session):
    env = await make_env(session)
    for i in range(3):
        await env.student(f"s{i}", {"Algebra": [0.9]})
    result = await analytics(session).identify_common_weak_topics(
        env.teacher.id, env.class_id)
    assert result.has_data and result.topics == []


# --------------------------------------------------------------------------- #
# flag_struggling_students
# --------------------------------------------------------------------------- #


async def test_flags_students_far_behind_the_average(session):
    env = await make_env(session)
    for i in range(5):
        await env.student(f"Good {i}", {"Algebra": [0.8] * 5})
    weak = await env.student("Needs Help", {"Algebra": [0.1] * 3, "Geometry": [0.3, 0.4]})
    result = await analytics(session).flag_struggling_students(env.teacher.id, env.class_id)

    assert result.evaluated and result.contains_individual_data
    assert result.eligible_students == 6 and result.students_enrolled == 6
    assert result.class_average_pct == pytest.approx((5 * 80 + 20) / 6)
    assert len(result.flagged) == 1
    flagged = result.flagged[0]
    assert flagged.student_id == weak.id and flagged.full_name == "Needs Help"
    assert flagged.overall_score_pct == pytest.approx(20.0)
    assert flagged.gap_pct == pytest.approx(result.class_average_pct - 20.0)
    assert flagged.gap_std_devs == pytest.approx(flagged.gap_pct / result.std_dev_pct, abs=1e-3)
    assert flagged.answered == 5
    assert [(t.topic_name, t.level) for t in flagged.weakest_topics] == [
        ("Algebra", TopicLevel.WEAK), ("Geometry", TopicLevel.WEAK)]
    assert flagged.weakest_topics[0].score_pct == pytest.approx(10.0)


async def test_flagging_needs_a_big_enough_class_and_enough_answers(session):
    env = await make_env(session)
    for i in range(3):
        await env.student(f"Good {i}", {"Algebra": [0.9] * 5})
    await env.student("Low", {"Algebra": [0.0] * 5})
    svc = analytics(session)
    small = await svc.flag_struggling_students(env.teacher.id, env.class_id)
    assert not small.evaluated and small.reason == REASON_CLASS_TOO_SMALL
    assert small.flagged == [] and small.class_average_pct is None

    # A fifth student with too few answers is not eligible.
    await env.student("Few", {"Algebra": [0.0, 0.0]})
    still_small = await svc.flag_struggling_students(env.teacher.id, env.class_id)
    assert not still_small.evaluated and still_small.eligible_students == 4

    await env.student("Good 4", {"Algebra": [0.9] * 5})
    ok = await svc.flag_struggling_students(env.teacher.id, env.class_id)
    assert ok.evaluated and [f.full_name for f in ok.flagged] == ["Low"]


async def test_flag_thresholds_are_configurable(session):
    env = await make_env(session)
    for i in range(4):
        await env.student(f"Good {i}", {"Algebra": [0.8] * 5})
    await env.student("Slightly lower", {"Algebra": [0.7] * 5})
    default = await analytics(session).flag_struggling_students(env.teacher.id, env.class_id)
    assert default.flagged == []
    strict = analytics(session, config=ClassAnalyticsConfig(
        flag_min_gap_pct=5, flag_min_std_devs=0))
    result = await strict.flag_struggling_students(env.teacher.id, env.class_id)
    assert [f.full_name for f in result.flagged] == ["Slightly lower"]


async def test_uniform_class_flags_nobody(session):
    env = await make_env(session)
    for i in range(5):
        await env.student(f"S{i}", {"Algebra": [0.5] * 5})
    result = await analytics(session).flag_struggling_students(env.teacher.id, env.class_id)
    assert result.evaluated and result.flagged == [] and result.std_dev_pct == 0.0


# --------------------------------------------------------------------------- #
# generate_class_report
# --------------------------------------------------------------------------- #


async def test_class_report_combines_sections(session):
    env, _ = await populated(session)
    for i in range(3):  # five students with 5+ answers: flagging can run
        await env.student(f"Extra {i}", {"Algebra": [0.9] * 5, "Geometry": [0.9] * 5})
    await env.student("Behind", {"Algebra": [0.0] * 3, "Geometry": [0.0] * 3})
    report = await analytics(session).generate_class_report(env.teacher.id, env.class_id)

    assert report.class_name == "Biology 10A" and report.generated_at == NOW
    assert report.has_data
    s = report.summary
    assert s.students_enrolled == 9 and s.students_with_data == 8
    assert s.participation_pct == pytest.approx(800 / 9, abs=1e-3)
    assert s.topics_suppressed == 1 and s.topics_analyzed == 2
    assert s.common_weak_topic_count == len(report.common_weak_topics) == 1
    assert report.common_weak_topics[0].topic_key == "algebra"
    assert [t.topic_key for t in report.topic_mastery] == ["algebra", "calculus", "geometry"]
    assert [m.topic_key for m in report.common_misconceptions] == ["algebra"]
    assert report.common_misconceptions[0].misconception.students_affected == 3
    assert report.flagged_students.contains_individual_data
    assert s.flagged_student_count == len(report.flagged_students.flagged)
    assert "Behind" in [f.full_name for f in report.flagged_students.flagged]
    assert report.min_students_for_topic_stats == 3


async def test_report_for_empty_class(session):
    env = await make_env(session)
    report = await analytics(session).generate_class_report(env.teacher.id, env.class_id)
    assert not report.has_data and report.summary.students_enrolled == 0
    assert report.topic_mastery == [] and report.common_weak_topics == []
    assert report.common_misconceptions == []
    assert not report.flagged_students.evaluated and report.flagged_students.flagged == []


# --------------------------------------------------------------------------- #
# Filters
# --------------------------------------------------------------------------- #


async def test_date_filters_with_offsets_and_completed_only(session):
    env = await make_env(session)
    users = []
    for i in range(3):
        u = await env.student(f"s{i}", {"Algebra": [0.9]}, day=0)  # old, strong
        await env.answers(u, {"Algebra": [0.1]}, day=10)  # recent, weak
        await env.answers(u, {"Algebra": [0.1]}, day=12, status=AttemptStatus.IN_PROGRESS)
        users.append(u)
    svc = analytics(session)

    everything = await svc.aggregate_class_performance(env.teacher.id, env.class_id)
    assert everything.topics[0].answered == 9

    ist = timezone(timedelta(hours=5, minutes=30))
    since = (T0 + timedelta(days=5)).astimezone(ist)  # offset-aware input
    recent = await svc.aggregate_class_performance(
        env.teacher.id, env.class_id, ClassAnalyticsFilters(since=since))
    assert recent.topics[0].answered == 6
    assert recent.topics[0].mean_score_pct == pytest.approx(10.0)

    old = await svc.aggregate_class_performance(
        env.teacher.id, env.class_id,
        ClassAnalyticsFilters(until=T0 + timedelta(days=5)))
    assert old.topics[0].mean_score_pct == pytest.approx(90.0)

    done = await svc.aggregate_class_performance(
        env.teacher.id, env.class_id, ClassAnalyticsFilters(completed_only=True))
    assert done.topics[0].answered == 6
    # Naive datetimes are UTC.
    naive = await svc.aggregate_class_performance(
        env.teacher.id, env.class_id,
        ClassAnalyticsFilters(since=(T0 + timedelta(days=5)).replace(tzinfo=None)))
    assert naive.topics[0].answered == 6


async def test_topic_filter_matches_by_name_and_ignores_unknown_and_foreign(session):
    env, people = await populated(session)
    svc = analytics(session)
    geometry_id = env.topics[(people["ann"].id, "Geometry")].id
    outsider_algebra = env.topics[(people["outsider"].id, "Algebra")].id

    only = await svc.aggregate_class_performance(
        env.teacher.id, env.class_id,
        ClassAnalyticsFilters(topic_ids=[geometry_id, uuid.uuid4()]))
    assert [t.topic_key for t in only.topics] == ["geometry"]
    assert only.topics[0].students_with_data == 3  # matched in other students too

    # A topic of someone outside the class is ignored: nothing is left.
    foreign = await svc.aggregate_class_performance(
        env.teacher.id, env.class_id, ClassAnalyticsFilters(topic_ids=[outsider_algebra]))
    assert foreign.topics == [] and not foreign.has_data
    assert foreign.students_enrolled == 5
    empty = await svc.aggregate_class_performance(
        env.teacher.id, env.class_id, ClassAnalyticsFilters(topic_ids=[]))
    assert empty.topics == []
    weak = await svc.identify_common_weak_topics(
        env.teacher.id, env.class_id, ClassAnalyticsFilters(topic_ids=[geometry_id]))
    assert weak.topics == []


# --------------------------------------------------------------------------- #
# Ownership, validation and errors
# --------------------------------------------------------------------------- #


async def test_other_teachers_class_is_not_found(session):
    env, _ = await populated(session)
    other = await make_user(session, UserRole.TEACHER, "Other")
    svc = analytics(session)
    for call in (svc.aggregate_class_performance, svc.identify_common_weak_topics,
                 svc.flag_struggling_students, svc.generate_class_report):
        with pytest.raises(ClassNotFoundError):
            await call(other.id, env.class_id)
        with pytest.raises(ClassNotFoundError):
            await call(env.teacher.id, uuid.uuid4())


async def test_invalid_input_is_rejected(session):
    env = await make_env(session)
    svc = analytics(session)
    with pytest.raises(InvalidClassRequestError):
        await svc.aggregate_class_performance("nope", env.class_id)
    with pytest.raises(InvalidClassRequestError):
        await svc.aggregate_class_performance(env.teacher.id, "nope")
    with pytest.raises(InvalidClassRequestError):
        await svc.aggregate_class_performance(
            env.teacher.id, env.class_id, ClassAnalyticsFilters(topic_ids=["bad"]))
    with pytest.raises(InvalidClassRequestError):
        await svc.aggregate_class_performance(
            env.teacher.id, env.class_id,
            ClassAnalyticsFilters(since=T0 + timedelta(days=2), until=T0))


async def test_unexpected_failures_are_retried_then_reported_safely(session, monkeypatch):
    env, _ = await populated(session)
    calls = 0
    sleeps: list[float] = []

    async def broken(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise RuntimeError("database exploded: secret details")

    async def record_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(module, "fetch_topic_answer_records_by_user", broken)
    svc = ClassAnalyticsService(session, now=lambda: NOW, sleep=record_sleep,
                                max_attempts=3, retry_base_delay=0.1)
    with pytest.raises(ClassUnavailableError) as info:
        await svc.aggregate_class_performance(env.teacher.id, env.class_id)
    assert info.value.retryable and "secret" not in info.value.user_message
    assert calls == 3 and sleeps == [0.1, 0.2]
    with pytest.raises(ValueError):
        ClassAnalyticsService(session, max_attempts=0)


async def test_transient_failure_recovers_on_retry(session, monkeypatch):
    env, _ = await populated(session)
    real = module.fetch_topic_answer_records_by_user
    state = {"failed": False}

    async def flaky(*args, **kwargs):
        if not state["failed"]:
            state["failed"] = True
            raise RuntimeError("temporary")
        return await real(*args, **kwargs)

    monkeypatch.setattr(module, "fetch_topic_answer_records_by_user", flaky)
    result = await analytics(session).aggregate_class_performance(
        env.teacher.id, env.class_id)
    assert result.students_with_data == 4

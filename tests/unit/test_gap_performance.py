"""Tests for topic performance aggregation, classification and trends
(task 15.1, Req 5.1, 5.2, 5.3, 11.3)."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import AsyncIterator, Optional

import pytest
import pytest_asyncio
from sqlalchemy import MetaData
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.pool import StaticPool

from backend.ai.gap.performance import (
    AnswerRecord,
    AttemptScorePoint,
    PerformanceConfig,
    TopicLevel,
    TrendDirection,
    aggregate_topic_scores,
    analyze_trend,
    build_attempt_series,
    calculate_topic_scores,
    classify_score,
    classify_topic,
    fetch_topic_answer_records,
    linear_regression,
)
from backend.database.base import Base
from backend.models.quiz import (
    Answer,
    AttemptStatus,
    DifficultyLevel,
    Question,
    QuestionType,
    Quiz,
    QuizAttempt,
)
from backend.models.topic import Topic
from backend.models.user import User, UserRole

T0 = datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc)


# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "pct, level",
    [
        (0, TopicLevel.WEAK),
        (40, TopicLevel.WEAK),
        (40.0000000001, TopicLevel.WEAK),  # float noise absorbed
        (40.5, TopicLevel.MEDIUM),
        (41, TopicLevel.MEDIUM),
        (70, TopicLevel.MEDIUM),
        (70.5, TopicLevel.MEDIUM),
        (71, TopicLevel.STRONG),
        (100, TopicLevel.STRONG),
    ],
)
def test_classify_score_boundaries(pct, level):
    assert classify_score(pct) is level


def test_classify_with_custom_thresholds_and_insufficient_data():
    cfg = PerformanceConfig(weak_max_pct=50, strong_min_pct=80, min_answers=3)
    assert classify_score(50, cfg) is TopicLevel.WEAK
    assert classify_score(79.9, cfg) is TopicLevel.MEDIUM
    assert classify_topic(90, 2, cfg) is TopicLevel.INSUFFICIENT_DATA
    assert classify_topic(None, 5, cfg) is TopicLevel.INSUFFICIENT_DATA
    assert classify_topic(90, 3, cfg) is TopicLevel.STRONG


def test_config_validation():
    with pytest.raises(ValueError):
        PerformanceConfig(weak_max_pct=80, strong_min_pct=70)
    with pytest.raises(ValueError):
        PerformanceConfig(min_answers=0)


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #


def rec(topic, attempt, score, *, qtype="multiple_choice", difficulty="medium",
        minutes=0, attempt_at=None) -> AnswerRecord:
    return AnswerRecord(
        answer_id=uuid.uuid4(), question_id=uuid.uuid4(), attempt_id=attempt,
        topic_id=topic, score=score, question_type=qtype, difficulty=difficulty,
        attempt_at=attempt_at or T0, answered_at=T0 + timedelta(minutes=minutes),
    )


def test_aggregate_math_breakdowns_and_evidence():
    topic, a1, a2 = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    records = [
        rec(topic, a1, 1.0, difficulty="easy", minutes=1),
        rec(topic, a1, 0.5, qtype="short_answer", difficulty="hard", minutes=2),
        rec(topic, a2, 0.0, qtype="true_false", difficulty="hard", minutes=3),
        rec(topic, a2, 0.7, qtype="short_answer", minutes=4),
    ]
    perf = aggregate_topic_scores(records)[topic]
    assert perf.answered == 4
    assert perf.total_score == pytest.approx(2.2)
    assert perf.score_pct == pytest.approx(55.0)
    # weights 1, 2, 2, 1.5 -> (1 + 1 + 0 + 1.05) / 6.5
    assert perf.weighted_score_pct == pytest.approx(305 / 6.5, abs=1e-3)
    assert perf.level is TopicLevel.MEDIUM and not perf.low_confidence
    assert (perf.correct, perf.partial, perf.incorrect) == (1, 2, 1)
    assert perf.by_question_type["short_answer"].answered == 2
    assert perf.by_question_type["short_answer"].score_pct == pytest.approx(60.0)
    assert perf.by_difficulty["hard"].score_pct == pytest.approx(25.0)
    assert perf.attempts == 2
    assert perf.last_attempted_at == T0 + timedelta(minutes=4)
    assert [e.score for e in perf.evidence] == [0.7, 0.0, 0.5, 1.0]  # newest first
    assert "55%" in perf.explanation and "medium" in perf.explanation


def test_aggregate_evidence_cap_low_confidence_and_requested_topics():
    t1, t2, missing = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    a = uuid.uuid4()
    records = [rec(t1, a, 0.2, minutes=i) for i in range(5)] + [rec(t2, a, 1.0)]
    cfg = PerformanceConfig(max_evidence=2)
    perfs = aggregate_topic_scores(records, cfg)
    assert set(perfs) == {t1, t2}
    assert len(perfs[t1].evidence) == 2 and perfs[t1].level is TopicLevel.WEAK
    assert perfs[t2].level is TopicLevel.STRONG and perfs[t2].low_confidence

    only = aggregate_topic_scores(records, cfg, topic_ids=[t2, missing])
    assert list(only) == [t2, missing]
    assert only[missing].level is TopicLevel.INSUFFICIENT_DATA
    assert only[missing].answered == 0 and only[missing].evidence == []


# --------------------------------------------------------------------------- #
# Regression and trends
# --------------------------------------------------------------------------- #


def test_linear_regression_known_values():
    exact = linear_regression([(0, 1), (1, 3), (2, 5)])
    assert exact.slope == pytest.approx(2) and exact.intercept == pytest.approx(1)
    assert exact.r_squared == pytest.approx(1)

    # x = 1..5, y = 2, 4, 5, 4, 5: slope 0.6, intercept 2.2, r^2 0.6
    fit = linear_regression([(1, 2), (2, 4), (3, 5), (4, 4), (5, 5)])
    assert fit.slope == pytest.approx(0.6)
    assert fit.intercept == pytest.approx(2.2)
    assert fit.r_squared == pytest.approx(0.6)


def test_linear_regression_degenerate_inputs():
    assert linear_regression([]).n == 0
    one = linear_regression([(3, 7)])
    assert (one.slope, one.intercept, one.r_squared) == (0.0, 7.0, 0.0)
    same_x = linear_regression([(1, 2), (1, 4)])
    assert same_x.slope == 0.0 and same_x.intercept == pytest.approx(3)
    flat = linear_regression([(0, 5), (1, 5), (2, 5)])
    assert flat.slope == 0.0 and flat.r_squared == 1.0


def points(*scores: float) -> list[AttemptScorePoint]:
    return [AttemptScorePoint(uuid.uuid4(), T0 + timedelta(days=i), s, 1)
            for i, s in enumerate(scores)]


def test_trend_directions():
    up = analyze_trend(points(30, 45, 60, 80))
    assert up.direction is TrendDirection.IMPROVING
    assert up.slope == pytest.approx(16.5) and up.change == pytest.approx(50)
    assert up.first_score == 30 and up.last_score == 80 and up.span_days == pytest.approx(3)

    assert analyze_trend(points(90, 70, 50)).direction is TrendDirection.DECLINING
    assert analyze_trend(points(50, 51, 50, 51)).direction is TrendDirection.STABLE
    # Large slope but noisy fit (low r^2) -> stable
    noisy = analyze_trend(points(10, 90, 10, 90, 20))
    assert noisy.r_squared < 0.5 and noisy.direction is TrendDirection.STABLE


def test_trend_insufficient_data_and_time_ordering():
    single = analyze_trend(points(55))
    assert single.direction is TrendDirection.INSUFFICIENT_DATA
    assert single.n_points == 1 and single.first_score == 55
    assert analyze_trend([]).direction is TrendDirection.INSUFFICIENT_DATA

    shuffled = list(reversed(points(20, 50, 80)))
    trend = analyze_trend(shuffled)
    assert trend.direction is TrendDirection.IMPROVING
    assert trend.recent_scores == [20, 50, 80]


def test_build_attempt_series_one_point_per_attempt():
    topic, a1, a2 = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    records = [
        rec(topic, a2, 1.0, attempt_at=T0 + timedelta(days=1)),
        rec(topic, a1, 0.0, attempt_at=T0),
        rec(topic, a1, 0.5, attempt_at=T0),
    ]
    series = build_attempt_series(records)[topic]
    assert [p.attempt_id for p in series] == [a1, a2]
    assert [p.score_pct for p in series] == [25.0, 100.0]
    assert [p.answered for p in series] == [2, 1]


# --------------------------------------------------------------------------- #
# Database queries (in-memory SQLite)
# --------------------------------------------------------------------------- #

TABLES = ("users", "documents", "content_chunks", "topics", "topic_content_mappings",
          "questions", "quizzes", "quiz_attempts", "answers", "gap_reports")


@compiles(JSONB, "sqlite")
def _jsonb_as_json_on_sqlite(type_, compiler, **kw):  # pragma: no cover - DDL hook
    return "JSON"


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


class Seeder:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def user(self) -> User:
        u = User(id=uuid.uuid4(), email=f"{uuid.uuid4().hex}@example.com",
                 password_hash="x", full_name="Student", role=UserRole.STUDENT)
        self.session.add(u)
        await self.session.flush()
        return u

    async def topic(self, user: User, name: str, parent: Optional[Topic] = None) -> Topic:
        t = Topic(id=uuid.uuid4(), user_id=user.id, name=name, importance=1.0,
                  hierarchy_level=parent.hierarchy_level + 1 if parent else 1,
                  parent_topic_id=parent.id if parent else None, metadata_={})
        self.session.add(t)
        await self.session.flush()
        return t

    async def question(self, user: User, topic: Topic,
                       difficulty=DifficultyLevel.MEDIUM, *,
                       qtype=QuestionType.MULTIPLE_CHOICE, text: str = "Q?",
                       options: Optional[dict] = None, correct: str = "A",
                       model_answer: Optional[str] = None, explanation: str = "e",
                       citations: Optional[list] = None) -> Question:
        if options is None and qtype == QuestionType.MULTIPLE_CHOICE:
            options = {"A": "a", "B": "b"}
        q = Question(id=uuid.uuid4(), user_id=user.id, topic_id=topic.id,
                     question_type=qtype, difficulty=difficulty,
                     question_text=text, options=options, correct_answer=correct,
                     model_answer=model_answer, explanation=explanation,
                     source_chunks=[], citations=citations or [], metadata_={})
        self.session.add(q)
        await self.session.flush()
        return q

    async def attempt(self, user: User, day: int,
                      status=AttemptStatus.COMPLETED) -> QuizAttempt:
        quiz = Quiz(id=uuid.uuid4(), user_id=user.id, title="quiz", configuration={},
                    question_ids=[], metadata_={})
        start = T0 + timedelta(days=day)
        a = QuizAttempt(id=uuid.uuid4(), quiz_id=quiz.id, user_id=user.id, started_at=start,
                        completed_at=start + timedelta(minutes=30)
                        if status == AttemptStatus.COMPLETED else None,
                        status=status, metadata_={})
        self.session.add_all([quiz, a])
        await self.session.flush()
        return a

    async def answer(self, attempt: QuizAttempt, question: Question,
                     score: Optional[float], status: str = "completed", *,
                     student_answer: str = "A", feedback: Optional[str] = None,
                     details: Optional[dict] = None, citations: Optional[list] = None,
                     minutes: int = 0) -> Answer:
        at = attempt.started_at + timedelta(minutes=minutes)
        ans = Answer(id=uuid.uuid4(), attempt_id=attempt.id, question_id=question.id,
                     student_answer=student_answer, submitted_at=at,
                     evaluation_score=score, evaluation_feedback=feedback,
                     evaluation_citations=citations, partial_credit_details=details,
                     evaluated_at=at if score is not None else None,
                     metadata_={"evaluation_status": status})
        self.session.add(ans)
        await self.session.flush()
        return ans


async def test_fetch_excludes_pending_failed_and_other_users(session):
    s = Seeder(session)
    me, other = await s.user(), await s.user()
    topic = await s.topic(me, "Cells")
    other_topic = await s.topic(other, "Other")
    q1, q2, q3 = [await s.question(me, topic) for _ in range(3)]
    oq = await s.question(other, other_topic)
    att = await s.attempt(me, 0)
    other_att = await s.attempt(other, 0)
    good = await s.answer(att, q1, 0.8)
    await s.answer(att, q2, None, status="pending")
    await s.answer(att, q3, 0.0, status="failed")
    await s.answer(other_att, oq, 1.0)
    await session.commit()

    records = await fetch_topic_answer_records(session, me.id)
    assert [r.answer_id for r in records] == [good.id]
    r = records[0]
    assert r.topic_id == topic.id and r.topic_name == "Cells"
    assert r.question_type == "multiple_choice" and r.difficulty == "medium"
    assert r.score == pytest.approx(0.8)
    assert await fetch_topic_answer_records(session, other.id) != []
    assert await fetch_topic_answer_records(session, me.id, topic_ids=[]) == []


async def test_fetch_filters_time_status_and_topics(session):
    s = Seeder(session)
    me = await s.user()
    t1, t2 = await s.topic(me, "A"), await s.topic(me, "B")
    q1, q2 = await s.question(me, t1), await s.question(me, t2)
    old, new = await s.attempt(me, 0), await s.attempt(me, 10)
    running = await s.attempt(me, 20, status=AttemptStatus.IN_PROGRESS)
    await s.answer(old, q1, 0.1)
    await s.answer(new, q1, 0.9)
    await s.answer(new, q2, 0.5)
    await s.answer(running, q1, 1.0)
    await session.commit()

    assert len(await fetch_topic_answer_records(session, me.id)) == 4
    assert len(await fetch_topic_answer_records(session, me.id, completed_only=True)) == 3
    since = await fetch_topic_answer_records(session, me.id, since=T0 + timedelta(days=5))
    assert {r.attempt_id for r in since} == {new.id, running.id}
    until = await fetch_topic_answer_records(session, me.id, until=T0 + timedelta(days=5))
    assert {r.attempt_id for r in until} == {old.id}
    only_t2 = await fetch_topic_answer_records(session, me.id, topic_ids=[t2.id])
    assert [r.topic_id for r in only_t2] == [t2.id]


async def test_calculate_topic_scores_end_to_end(session):
    s = Seeder(session)
    me, other = await s.user(), await s.user()
    weak, mid, strong = (await s.topic(me, "Weak"), await s.topic(me, "Mid"),
                         await s.topic(me, "Strong"))
    untouched = await s.topic(me, "Untouched")
    foreign = await s.topic(other, "Foreign")
    qw, qm, qs = (await s.question(me, weak), await s.question(me, mid),
                  await s.question(me, strong))
    attempts = [await s.attempt(me, d) for d in range(3)]
    for att, (w, m, st) in zip(attempts, [(0.0, 0.5, 0.6), (0.2, 0.6, 0.8), (0.4, 0.5, 1.0)]):
        await s.answer(att, qw, w)
        await s.answer(att, qm, m)
        await s.answer(att, qs, st)
    await session.commit()

    summary = await calculate_topic_scores(session, me.id)
    perfs = summary.performances
    assert set(perfs) == {weak.id, mid.id, strong.id}
    assert perfs[weak.id].score_pct == pytest.approx(20.0)
    assert perfs[mid.id].score_pct == pytest.approx(53.3333, abs=1e-3)
    assert perfs[strong.id].score_pct == pytest.approx(80.0)
    assert summary.weak_topic_ids == [weak.id]
    assert summary.medium_topic_ids == [mid.id]
    assert summary.strong_topic_ids == [strong.id]
    assert perfs[weak.id].attempts == 3 and len(perfs[weak.id].evidence) == 3

    assert summary.trends[weak.id].direction is TrendDirection.IMPROVING
    assert summary.trends[weak.id].slope == pytest.approx(20.0)
    assert summary.trends[weak.id].n_points == 3
    assert summary.trends[strong.id].direction is TrendDirection.IMPROVING
    assert summary.trends[mid.id].direction is TrendDirection.STABLE

    requested = await calculate_topic_scores(
        session, me.id, topic_ids=[weak.id, untouched.id, foreign.id])
    assert list(requested.performances) == [weak.id, untouched.id, foreign.id]
    assert requested.performances[untouched.id].topic_name == "Untouched"
    assert requested.performances[foreign.id].topic_name is None  # not the user's topic
    assert set(requested.insufficient_topic_ids) == {untouched.id, foreign.id}
    assert requested.trends[untouched.id].direction is TrendDirection.INSUFFICIENT_DATA

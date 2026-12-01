"""Tests for the quiz attempt service (task 12.2, Req 3.1).

Runs on in-memory SQLite with copies of the real tables.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import AsyncIterator, Optional

import pytest
import pytest_asyncio
from sqlalchemy import MetaData, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.pool import StaticPool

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
from backend.models.user import User, UserRole
from backend.services.attempt_service import (
    END_REASON_EXPIRED,
    AttemptExpiredError,
    AttemptNotActiveError,
    AttemptNotFoundError,
    AttemptService,
    QuizEmptyError,
    QuizNotFoundError,
    resolve_time_limit_minutes,
)

TABLES = ("users", "documents", "topics", "questions", "quizzes", "quiz_attempts", "answers")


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


async def make_factory():
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as conn:
        await conn.run_sync(sqlite_metadata().create_all)
    return engine, async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


def make_user() -> User:
    return User(id=uuid.uuid4(), email=f"{uuid.uuid4().hex}@example.com",
                password_hash="x", full_name="Student", role=UserRole.STUDENT)


def make_question(user_id: uuid.UUID, n: int) -> Question:
    return Question(
        id=uuid.uuid4(), user_id=user_id, topic_id=uuid.uuid4(),
        question_type=QuestionType.MULTIPLE_CHOICE, difficulty=DifficultyLevel.MEDIUM,
        question_text=f"Question {n}?", options={"A": "a", "B": "b", "C": "c", "D": "d"},
        correct_answer="SECRET-correct", model_answer=None, explanation="SECRET-explanation",
        source_chunks=[], citations=[{"document_id": str(uuid.uuid4()), "file_name": "n.pdf",
                                      "chunk_index": n, "snippet": "text"}],
        metadata_={},
    )


async def seed_quiz(session: AsyncSession, user: User, n_questions: int = 3,
                    configuration: Optional[dict] = None) -> tuple[Quiz, list[Question]]:
    questions = [make_question(user.id, i) for i in range(n_questions)]
    quiz = Quiz(id=uuid.uuid4(), user_id=user.id, title="Biology quiz",
                configuration=configuration or {},
                question_ids=[str(q.id) for q in questions], metadata_={})
    session.add_all([*questions, quiz])
    await session.commit()
    return quiz, questions


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now


@pytest_asyncio.fixture
async def session() -> AsyncIterator[AsyncSession]:
    engine, factory = await make_factory()
    async with factory() as s:
        yield s
    await engine.dispose()


@pytest_asyncio.fixture
async def user(session) -> User:
    u = make_user()
    session.add(u)
    await session.commit()
    return u


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def service(session, clock) -> AttemptService:
    return AttemptService(session, default_timeout_minutes=60, now=clock)


# --------------------------------------------------------------------------- #
# start_attempt
# --------------------------------------------------------------------------- #


async def test_start_creates_in_progress_attempt(service, session, user, clock):
    quiz, questions = await seed_quiz(session, user)
    view = await service.start_attempt(user.id, quiz.id)

    assert view.created is True
    a = view.attempt
    assert a.status == AttemptStatus.IN_PROGRESS
    assert a.user_id == user.id and a.quiz_id == quiz.id
    assert view.attempt_number == 1
    assert a.metadata_["question_count"] == 3
    assert [q.id for q in view.questions] == [q.id for q in questions]
    assert view.answered_question_ids == []
    assert view.expires_at == clock.now + timedelta(minutes=60)
    stored = (await session.scalars(select(QuizAttempt))).all()
    assert len(stored) == 1


async def test_start_is_idempotent_while_in_progress(service, session, user):
    quiz, _ = await seed_quiz(session, user)
    first = await service.start_attempt(user.id, quiz.id)
    second = await service.start_attempt(user.id, quiz.id)
    assert second.created is False
    assert second.attempt.id == first.attempt.id
    assert len((await session.scalars(select(QuizAttempt))).all()) == 1


async def test_new_attempt_after_completion_gets_next_number(service, session, user):
    quiz, _ = await seed_quiz(session, user)
    first = await service.start_attempt(user.id, quiz.id)
    first.attempt.status = AttemptStatus.COMPLETED
    await session.commit()
    second = await service.start_attempt(user.id, quiz.id)
    assert second.created is True
    assert second.attempt.id != first.attempt.id
    assert second.attempt_number == 2


async def test_start_skips_deleted_questions_and_keeps_order(service, session, user):
    quiz, questions = await seed_quiz(session, user, 3)
    quiz.question_ids = [str(questions[2].id), str(uuid.uuid4()), str(questions[0].id)]
    await session.commit()
    view = await service.start_attempt(user.id, quiz.id)
    assert [q.id for q in view.questions] == [questions[2].id, questions[0].id]
    assert view.total_questions == 2


async def test_start_on_empty_quiz_is_rejected(service, session, user):
    quiz, _ = await seed_quiz(session, user, 0)
    with pytest.raises(QuizEmptyError):
        await service.start_attempt(user.id, quiz.id)


async def test_start_on_other_users_or_missing_quiz_is_not_found(service, session, user):
    other = make_user()
    session.add(other)
    quiz, _ = await seed_quiz(session, other)
    with pytest.raises(QuizNotFoundError):
        await service.start_attempt(user.id, quiz.id)
    with pytest.raises(QuizNotFoundError):
        await service.start_attempt(user.id, uuid.uuid4())


async def test_start_replaces_expired_attempt(service, session, user, clock):
    quiz, _ = await seed_quiz(session, user)
    first = await service.start_attempt(user.id, quiz.id)
    clock.now += timedelta(minutes=61)
    second = await service.start_attempt(user.id, quiz.id)
    assert second.created is True
    await session.refresh(first.attempt)
    assert first.attempt.status == AttemptStatus.ABANDONED
    assert first.attempt.metadata_["end_reason"] == END_REASON_EXPIRED
    assert first.attempt.completed_at is None


# --------------------------------------------------------------------------- #
# get_attempt
# --------------------------------------------------------------------------- #


async def test_get_returns_answers_in_quiz_order(service, session, user):
    quiz, questions = await seed_quiz(session, user)
    view = await service.start_attempt(user.id, quiz.id)
    for q in (questions[2], questions[0]):
        session.add(Answer(id=uuid.uuid4(), attempt_id=view.attempt.id, question_id=q.id,
                           student_answer="A", metadata_={}))
    await session.commit()

    got = await service.get_attempt(user.id, view.attempt.id)
    assert got.answered_question_ids == [questions[0].id, questions[2].id]
    assert got.total_questions == 3


async def test_get_other_users_attempt_is_not_found(service, session, user):
    quiz, _ = await seed_quiz(session, user)
    view = await service.start_attempt(user.id, quiz.id)
    with pytest.raises(AttemptNotFoundError):
        await service.get_attempt(uuid.uuid4(), view.attempt.id)


async def test_get_marks_expired_attempt_abandoned(service, session, user, clock):
    quiz, _ = await seed_quiz(session, user)
    view = await service.start_attempt(user.id, quiz.id)
    clock.now += timedelta(minutes=60)
    got = await service.get_attempt(user.id, view.attempt.id)
    assert got.attempt.status == AttemptStatus.ABANDONED
    assert got.end_reason == END_REASON_EXPIRED


# --------------------------------------------------------------------------- #
# Time limits and get_active_attempt_for_update
# --------------------------------------------------------------------------- #


def test_time_limit_prefers_quiz_configuration():
    quiz = Quiz(configuration={"time_limit_minutes": 15})
    assert resolve_time_limit_minutes(quiz, 120) == 15
    assert resolve_time_limit_minutes(Quiz(configuration={}), 120) == 120
    assert resolve_time_limit_minutes(Quiz(configuration={"time_limit_minutes": 0}), 0) is None
    assert resolve_time_limit_minutes(Quiz(configuration={"time_limit_minutes": "x"}), 5) == 5


async def test_no_limit_never_expires(session, user, clock):
    service = AttemptService(session, default_timeout_minutes=0, now=clock)
    quiz, _ = await seed_quiz(session, user)
    view = await service.start_attempt(user.id, quiz.id)
    assert view.expires_at is None
    clock.now += timedelta(days=30)
    got = await service.get_active_attempt_for_update(user.id, view.attempt.id)
    assert got.status == AttemptStatus.IN_PROGRESS


async def test_active_for_update(service, session, user, clock):
    quiz, _ = await seed_quiz(session, user)
    view = await service.start_attempt(user.id, quiz.id)
    attempt = await service.get_active_attempt_for_update(user.id, view.attempt.id)
    assert attempt.id == view.attempt.id

    with pytest.raises(AttemptNotFoundError):
        await service.get_active_attempt_for_update(uuid.uuid4(), view.attempt.id)

    clock.now += timedelta(minutes=90)
    with pytest.raises(AttemptExpiredError):
        await service.get_active_attempt_for_update(user.id, view.attempt.id)
    await session.rollback()  # the expiry was committed before raising
    await session.refresh(view.attempt)
    assert view.attempt.status == AttemptStatus.ABANDONED
    with pytest.raises(AttemptExpiredError):
        await service.get_active_attempt_for_update(user.id, view.attempt.id)


async def test_active_for_update_rejects_completed(service, session, user):
    quiz, _ = await seed_quiz(session, user)
    view = await service.start_attempt(user.id, quiz.id)
    view.attempt.status = AttemptStatus.COMPLETED
    await session.commit()
    with pytest.raises(AttemptNotActiveError) as info:
        await service.get_active_attempt_for_update(user.id, view.attempt.id)
    assert not isinstance(info.value, AttemptExpiredError)
    assert info.value.status == AttemptStatus.COMPLETED

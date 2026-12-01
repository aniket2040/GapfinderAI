"""Quiz attempt lifecycle: starting, reading and expiring attempts (Req 3.1).

``AttemptService`` holds the business logic behind
``POST /api/quizzes/{quiz_id}/attempts`` and ``GET /api/attempts/{attempt_id}``.
Routes stay thin and map the typed errors below to HTTP responses.

Ownership: a quiz or attempt that belongs to another user is reported as not
found, so callers cannot learn that it exists.

Starting is idempotent: if the user already has an unexpired in-progress
attempt for the quiz, that attempt is returned (``created`` is False)
instead of a new one. Two concurrent first requests can still both create an
attempt; the schema has no partial unique index to prevent it, and readers
always pick the most recent in-progress attempt.

Session management (time limits):

* The time limit is ``quiz.configuration["time_limit_minutes"]`` when it is a
  positive number, otherwise ``settings.ATTEMPT_TIMEOUT_MINUTES``. ``0``
  means no limit. The limit is copied into the attempt's metadata when the
  attempt starts, so later configuration changes do not affect it.
* ``expires_at = started_at + limit``.
* ``AttemptStatus`` has no "expired" value, so an in-progress attempt read
  after ``expires_at`` is marked ``ABANDONED`` with
  ``metadata["end_reason"] = "expired"`` and ``metadata["ended_at"]``.
  ``completed_at`` stays empty because the attempt was not completed. This
  happens lazily whenever the attempt is started, read or locked for update.

Other values kept in ``QuizAttempt.metadata_`` (no schema change needed):
``attempt_number`` (1-based count of the user's attempts at the quiz),
``question_count`` (questions available when the attempt started) and
``time_limit_minutes``.

The service commits its own changes, like ``QuizGenerator``, so a failure is
reported to the client instead of after the response is sent.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional

from fastapi import Depends
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.core.config import settings
from backend.core.logging import get_logger
from backend.database.base import get_db_session
from backend.models.quiz import Answer, AttemptStatus, Question, Quiz, QuizAttempt

logger = get_logger(__name__)

META_ATTEMPT_NUMBER = "attempt_number"
META_QUESTION_COUNT = "question_count"
META_TIME_LIMIT = "time_limit_minutes"
META_END_REASON = "end_reason"
META_ENDED_AT = "ended_at"
END_REASON_EXPIRED = "expired"
CONFIG_TIME_LIMIT = "time_limit_minutes"

MSG_QUIZ_NOT_FOUND = "Quiz not found."
MSG_ATTEMPT_NOT_FOUND = "Quiz attempt not found."
MSG_QUIZ_EMPTY = "This quiz has no questions left to answer."
MSG_ATTEMPT_EXPIRED = "The time limit for this quiz attempt has passed."
MSG_ATTEMPT_NOT_ACTIVE = "This quiz attempt is no longer in progress."
MSG_ATTEMPT_UNAVAILABLE = "Quiz attempts are not available right now. Please try again."


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class AttemptServiceError(Exception):
    """Base class; ``user_message`` is safe to show to the client."""

    def __init__(self, user_message: str) -> None:
        super().__init__(user_message)
        self.user_message = user_message


class QuizNotFoundError(AttemptServiceError):
    """The quiz does not exist or belongs to another user."""


class AttemptNotFoundError(AttemptServiceError):
    """The attempt does not exist or belongs to another user."""


class QuizEmptyError(AttemptServiceError):
    """None of the quiz's questions exist any more."""


class AttemptNotActiveError(AttemptServiceError):
    """The attempt is completed or abandoned (conflict)."""

    def __init__(self, user_message: str, status: AttemptStatus) -> None:
        super().__init__(user_message)
        self.status = status


class AttemptExpiredError(AttemptNotActiveError):
    """The attempt ran past its time limit and was abandoned."""

    def __init__(self, user_message: str = MSG_ATTEMPT_EXPIRED) -> None:
        super().__init__(user_message, AttemptStatus.ABANDONED)


class AttemptPersistenceError(AttemptServiceError):
    """The database rejected or failed a write."""


# --------------------------------------------------------------------------- #
# Result
# --------------------------------------------------------------------------- #


@dataclass
class AttemptView:
    """An attempt with what is needed to show it.

    ``questions`` are in quiz order and skip deleted questions.
    ``answers`` are in the same order as ``questions``.
    """

    attempt: QuizAttempt
    quiz: Quiz
    questions: list[Question]
    answers: list[Answer] = field(default_factory=list)
    expires_at: Optional[datetime] = None
    created: bool = False

    @property
    def answered_question_ids(self) -> list[uuid.UUID]:
        return [a.question_id for a in self.answers]

    @property
    def total_questions(self) -> int:
        return len(self.questions)

    @property
    def attempt_number(self) -> Optional[int]:
        value = (self.attempt.metadata_ or {}).get(META_ATTEMPT_NUMBER)
        return value if isinstance(value, int) else None

    @property
    def end_reason(self) -> Optional[str]:
        value = (self.attempt.metadata_ or {}).get(META_END_REASON)
        return value if isinstance(value, str) else None


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _aware(value: datetime) -> datetime:
    """Treat naive datetimes (e.g. from SQLite) as UTC."""
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


def _positive_number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if value > 0 else None


def resolve_time_limit_minutes(
    quiz: Quiz, default_minutes: Optional[int] = None
) -> Optional[float]:
    """The attempt time limit for ``quiz`` in minutes, or None for no limit."""
    configured = _positive_number((quiz.configuration or {}).get(CONFIG_TIME_LIMIT))
    if configured is not None:
        return configured
    default = settings.ATTEMPT_TIMEOUT_MINUTES if default_minutes is None else default_minutes
    return _positive_number(default)


def attempt_expires_at(attempt: QuizAttempt) -> Optional[datetime]:
    """When ``attempt`` expires, from the limit stored at start; None = never."""
    limit = _positive_number((attempt.metadata_ or {}).get(META_TIME_LIMIT))
    if limit is None or attempt.started_at is None:
        return None
    return _aware(attempt.started_at) + timedelta(minutes=limit)


def _parse_ids(raw_ids: Any) -> list[uuid.UUID]:
    ids: list[uuid.UUID] = []
    for raw in raw_ids or []:
        try:
            ids.append(uuid.UUID(str(raw)))
        except ValueError:
            logger.warning("Skipping invalid question id in quiz: %r", raw)
    return list(dict.fromkeys(ids))


# --------------------------------------------------------------------------- #
# Service
# --------------------------------------------------------------------------- #


class AttemptService:
    """Start, read and lock quiz attempts for one request's session."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        default_timeout_minutes: Optional[int] = None,
        now: Callable[[], datetime] = _utcnow,
    ) -> None:
        self._session = session
        self._default_timeout = default_timeout_minutes
        self._now = now

    @property
    def session(self) -> AsyncSession:
        """The session this service works on (shared with ``AnswerService``)."""
        return self._session

    def now(self) -> datetime:
        """The service's current time (injectable for tests)."""
        return self._now()

    # -- public API ---------------------------------------------------------- #

    async def start_attempt(self, user_id: uuid.UUID, quiz_id: uuid.UUID) -> AttemptView:
        """Return the user's active attempt at the quiz, or start a new one.

        Raises:
            QuizNotFoundError: the quiz does not exist or is not the user's.
            QuizEmptyError: none of the quiz's questions exist any more.
            AttemptPersistenceError: the database write failed.
        """
        quiz = await self._get_owned_quiz(user_id, quiz_id)
        questions = await self._load_questions(user_id, quiz)

        active = await self._latest_in_progress(user_id, quiz.id)
        if active is not None:
            if await self._expire_if_due(active):
                await self._commit()
            else:
                return await self._view(active, quiz, questions, created=False)

        if not questions:
            raise QuizEmptyError(MSG_QUIZ_EMPTY)

        previous = await self._session.scalar(
            select(func.count())
            .select_from(QuizAttempt)
            .where(QuizAttempt.user_id == user_id, QuizAttempt.quiz_id == quiz.id)
        )
        time_limit = resolve_time_limit_minutes(quiz, self._default_timeout)
        attempt = QuizAttempt(
            id=uuid.uuid4(),
            quiz_id=quiz.id,
            user_id=user_id,
            started_at=self._now(),
            status=AttemptStatus.IN_PROGRESS,
            metadata_={
                META_ATTEMPT_NUMBER: int(previous or 0) + 1,
                META_QUESTION_COUNT: len(questions),
                META_TIME_LIMIT: time_limit,
            },
        )
        self._session.add(attempt)
        await self._commit()
        logger.info(
            "Started quiz attempt",
            extra={"attempt_id": str(attempt.id), "quiz_id": str(quiz.id)},
        )
        return AttemptView(
            attempt=attempt,
            quiz=quiz,
            questions=questions,
            answers=[],
            expires_at=attempt_expires_at(attempt),
            created=True,
        )

    async def get_attempt(self, user_id: uuid.UUID, attempt_id: uuid.UUID) -> AttemptView:
        """Return the user's attempt, abandoning it first if it has expired.

        Raises:
            AttemptNotFoundError: the attempt does not exist or is not the user's.
            AttemptPersistenceError: marking an expired attempt failed.
        """
        attempt = await self._get_owned_attempt(user_id, attempt_id)
        if await self._expire_if_due(attempt):
            await self._commit()
        quiz = await self._session.get(Quiz, attempt.quiz_id)
        if quiz is None:  # pragma: no cover - attempts cascade with their quiz
            raise AttemptNotFoundError(MSG_ATTEMPT_NOT_FOUND)
        questions = await self._load_questions(user_id, quiz)
        return await self._view(attempt, quiz, questions, created=False)

    async def get_active_attempt_for_update(
        self, user_id: uuid.UUID, attempt_id: uuid.UUID
    ) -> QuizAttempt:
        """Lock and return an in-progress attempt so answers can be added.

        For answer submission (task 12.3). The row is locked with
        ``SELECT ... FOR UPDATE`` (ignored by SQLite) until the caller's
        transaction ends. An expired attempt is abandoned and committed
        before the error is raised, so the caller's later rollback keeps it.

        Raises:
            AttemptNotFoundError: the attempt does not exist or is not the user's.
            AttemptExpiredError: the time limit has passed.
            AttemptNotActiveError: the attempt is completed or abandoned.
        """
        attempt = await self._get_owned_attempt(user_id, attempt_id, for_update=True)
        if await self._expire_if_due(attempt):
            await self._commit()
            raise AttemptExpiredError()
        if attempt.status != AttemptStatus.IN_PROGRESS:
            if (attempt.metadata_ or {}).get(META_END_REASON) == END_REASON_EXPIRED:
                raise AttemptExpiredError()
            raise AttemptNotActiveError(MSG_ATTEMPT_NOT_ACTIVE, attempt.status)
        return attempt

    async def load_attempt_questions(
        self, user_id: uuid.UUID, attempt: QuizAttempt
    ) -> list[Question]:
        """The attempt's quiz questions in quiz order, skipping deleted ones."""
        quiz = await self._session.get(Quiz, attempt.quiz_id)
        if quiz is None:  # pragma: no cover - attempts cascade with their quiz
            raise AttemptNotFoundError(MSG_ATTEMPT_NOT_FOUND)
        return await self._load_questions(user_id, quiz)

    async def expire_if_due(self, attempt: QuizAttempt) -> bool:
        """Abandon ``attempt`` if it is in progress and past its limit.

        Does not commit. Returns True if the attempt was changed.
        """
        return await self._expire_if_due(attempt)

    # -- internals ----------------------------------------------------------- #

    async def _get_owned_quiz(self, user_id: uuid.UUID, quiz_id: uuid.UUID) -> Quiz:
        quiz = await self._session.scalar(
            select(Quiz).where(Quiz.id == quiz_id, Quiz.user_id == user_id)
        )
        if quiz is None:
            raise QuizNotFoundError(MSG_QUIZ_NOT_FOUND)
        return quiz

    async def _get_owned_attempt(
        self, user_id: uuid.UUID, attempt_id: uuid.UUID, *, for_update: bool = False
    ) -> QuizAttempt:
        stmt = select(QuizAttempt).where(
            QuizAttempt.id == attempt_id, QuizAttempt.user_id == user_id
        )
        if for_update:
            stmt = stmt.with_for_update()
        attempt = await self._session.scalar(stmt)
        if attempt is None:
            raise AttemptNotFoundError(MSG_ATTEMPT_NOT_FOUND)
        return attempt

    async def _latest_in_progress(
        self, user_id: uuid.UUID, quiz_id: uuid.UUID
    ) -> Optional[QuizAttempt]:
        return await self._session.scalar(
            select(QuizAttempt)
            .where(
                QuizAttempt.user_id == user_id,
                QuizAttempt.quiz_id == quiz_id,
                QuizAttempt.status == AttemptStatus.IN_PROGRESS,
            )
            .order_by(QuizAttempt.started_at.desc())
            .limit(1)
        )

    async def _load_questions(self, user_id: uuid.UUID, quiz: Quiz) -> list[Question]:
        ids = _parse_ids(quiz.question_ids)
        if not ids:
            return []
        rows = await self._session.scalars(
            select(Question).where(Question.id.in_(ids), Question.user_id == user_id)
        )
        by_id = {q.id: q for q in rows}
        return [by_id[i] for i in ids if i in by_id]

    async def _load_answers(
        self, attempt: QuizAttempt, questions: list[Question]
    ) -> list[Answer]:
        rows = await self._session.scalars(
            select(Answer).where(Answer.attempt_id == attempt.id)
        )
        by_question = {a.question_id: a for a in rows}
        return [by_question[q.id] for q in questions if q.id in by_question]

    async def _view(
        self,
        attempt: QuizAttempt,
        quiz: Quiz,
        questions: list[Question],
        *,
        created: bool,
    ) -> AttemptView:
        return AttemptView(
            attempt=attempt,
            quiz=quiz,
            questions=questions,
            answers=await self._load_answers(attempt, questions),
            expires_at=attempt_expires_at(attempt),
            created=created,
        )

    async def _expire_if_due(self, attempt: QuizAttempt) -> bool:
        if attempt.status != AttemptStatus.IN_PROGRESS:
            return False
        expires_at = attempt_expires_at(attempt)
        now = _aware(self._now())
        if expires_at is None or now < expires_at:
            return False
        attempt.status = AttemptStatus.ABANDONED
        attempt.metadata_ = {
            **(attempt.metadata_ or {}),
            META_END_REASON: END_REASON_EXPIRED,
            META_ENDED_AT: now.isoformat(),
        }
        logger.info("Quiz attempt expired", extra={"attempt_id": str(attempt.id)})
        return True

    async def _commit(self) -> None:
        try:
            await self._session.commit()
        except Exception as exc:
            await self._session.rollback()
            logger.exception("Saving quiz attempt failed")
            raise AttemptPersistenceError(MSG_ATTEMPT_UNAVAILABLE) from exc


async def get_attempt_service(
    session: AsyncSession = Depends(get_db_session),
) -> AttemptService:
    """FastAPI dependency: an ``AttemptService`` on the request's session."""
    return AttemptService(session)

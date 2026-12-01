"""Quiz Generator service (design: "4. Quiz Generator Component").

``QuizGenerator`` implements ``IQuizGenerator`` on top of the quiz
generation LangGraph workflow (``backend.ai.workflows.quiz_workflow``):

* ``generate_quiz`` runs the full graph (parse config -> ... -> save
  questions -> assemble quiz), commits and returns a
  ``QuizGenerationResult`` with the ``Quiz`` row, its questions in quiz
  order, and the non-fatal problems (warnings, failed and unfillable slots,
  skipped topics) (Req 3.1, 3.3, 3.4).
* ``generate_question`` runs the same graph for one slot of the given
  topic, difficulty and type, without creating a ``Quiz``, and returns the
  saved ``Question``.

Partial success: when some slots cannot be filled (no content, generation
or quality failure, seen before) but at least one question is saved, the
call succeeds. The quiz then has fewer questions than requested;
``QuizGenerationResult.is_partial`` is true, ``warnings`` explains it and
the quiz's ``metadata["generation"]`` stores the same report.

Errors: the workflow reports failures as a user-safe ``error`` message. The
service maps them to ``QuizGenerationServiceError`` subclasses carrying that
message:

* ``InsufficientContentQuizError``: the materials have no usable content
  for the selected topics, no question survived, or every question was seen
  before. Not retried.
* ``QuizTopicsNotFoundError`` and ``QuizValidationError``: unknown or
  foreign topics, invalid configuration or ids. Not retried.
* ``QuizGenerationUnavailableError``: unexpected exceptions, every slot
  failing in the LLM call, or a database failure on commit. Retried with
  exponential backoff (``sleep`` is injectable); raised once attempts run
  out. A missing chat model is reported with this class but not retried.

The service owns the transaction: it commits on success and rolls back on
every failure, including before a retry. The workflow itself only flushes.
"""

from __future__ import annotations

import asyncio
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Mapping, Optional, Union

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.ai.question_generator import QuestionStrategyRegistry, QuizConfiguration
from backend.ai.rag_engine import ChatModel, IRAGEngine
from backend.ai.workflows import quiz_workflow as wf
from backend.core.logging import get_logger
from backend.models.audit import AuditLogType
from backend.models.quiz import DifficultyLevel, Question, QuestionType, Quiz
from backend.services.audit_service import audit_log

logger = get_logger(__name__)

IdLike = Union[str, uuid.UUID]

MSG_INVALID_ID = "The given id is not valid."
MSG_INTERNAL = "Quiz generation failed due to an internal error. Please try again later."

_INSUFFICIENT_CONTENT_ERRORS = frozenset(
    {wf.MSG_NO_CONTENT, wf.MSG_NO_TOPIC_CONTENT, wf.MSG_NO_QUESTIONS, wf.MSG_ALL_SEEN}
)


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class QuizGenerationServiceError(Exception):
    """Quiz generation failed. ``user_message`` is safe to show."""

    def __init__(self, user_message: str, *, retryable: bool = False) -> None:
        super().__init__(user_message)
        self.user_message = user_message
        self.retryable = retryable


class InsufficientContentQuizError(QuizGenerationServiceError):
    """The user's materials do not yield any usable question."""


class QuizValidationError(QuizGenerationServiceError):
    """The request (configuration or ids) is invalid."""


class QuizTopicsNotFoundError(QuizGenerationServiceError):
    """A requested topic does not exist or belongs to another user."""


class QuizGenerationUnavailableError(QuizGenerationServiceError):
    """Generation failed for a reason that may go away (LLM, database)."""


# --------------------------------------------------------------------------- #
# Result
# --------------------------------------------------------------------------- #


@dataclass
class QuizGenerationResult:
    """A generated quiz, its questions in quiz order, and what was left out."""

    quiz: Quiz
    questions: list[Question]
    requested_count: int
    warnings: list[str] = field(default_factory=list)
    failed_slots: list[wf.FailedSlot] = field(default_factory=list)
    unfillable_slots: list[wf.UnfillableSlot] = field(default_factory=list)
    skipped_topics: list[wf.SkippedTopic] = field(default_factory=list)
    source_document_ids: list[uuid.UUID] = field(default_factory=list)

    @property
    def quiz_id(self) -> uuid.UUID:
        return self.quiz.id

    @property
    def is_partial(self) -> bool:
        """Whether fewer questions were generated than requested."""
        return len(self.questions) < self.requested_count


# --------------------------------------------------------------------------- #
# Interface
# --------------------------------------------------------------------------- #


def _audit_quiz_output(result: "QuizGenerationResult") -> dict[str, Any]:
    """What the audit trail keeps of a generated quiz (Req 11.1, 11.6)."""
    return {
        "quiz_id": result.quiz.id,
        "question_ids": [q.id for q in result.questions],
        "requested_count": result.requested_count,
        "partial": result.is_partial,
        "warnings": result.warnings,
        "failed_slots": len(result.failed_slots),
        "unfillable_slots": len(result.unfillable_slots),
        "skipped_topics": len(result.skipped_topics),
        "source_document_ids": result.source_document_ids,
    }


def _audit_question_output(question: Question) -> dict[str, Any]:
    """What the audit trail keeps of a generated question (Req 11.1, 11.6)."""
    return {
        "question_id": question.id,
        "topic_id": question.topic_id,
        "question_type": question.question_type,
        "difficulty": question.difficulty,
        "source_chunks": question.source_chunks,
    }


class IQuizGenerator(ABC):
    @abstractmethod
    async def generate_quiz(
        self,
        user_id: str,
        quiz_config: QuizConfiguration,
    ) -> QuizGenerationResult:
        """Generate a complete quiz based on configuration"""

    @abstractmethod
    async def generate_question(
        self,
        topic_id: str,
        difficulty: DifficultyLevel,
        question_type: QuestionType,
        user_id: str,
    ) -> Question:
        """Generate a single question for a specific topic"""


# --------------------------------------------------------------------------- #
# Service
# --------------------------------------------------------------------------- #


def _parse_id(value: IdLike) -> uuid.UUID:
    try:
        return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))
    except (ValueError, AttributeError, TypeError):
        raise QuizValidationError(MSG_INVALID_ID) from None


class QuizGenerator(IQuizGenerator):
    """``IQuizGenerator`` backed by the quiz generation workflow."""

    def __init__(
        self,
        session: AsyncSession,
        rag_engine: IRAGEngine,
        *,
        llm: Optional[ChatModel],
        strategies: Optional[QuestionStrategyRegistry] = None,
        workflow_config: Optional[wf.QuizWorkflowConfig] = None,
        max_attempts: int = 3,
        retry_base_delay: float = 0.5,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self._session = session
        self._llm = llm
        self._deps = wf.QuizWorkflowDeps(
            session=session,
            rag_engine=rag_engine,
            config=workflow_config or wf.QuizWorkflowConfig(),
            llm=llm,
            strategies=strategies,
        )
        self._graph: Any = None
        self._max_attempts = max_attempts
        self._retry_base_delay = retry_base_delay
        self._sleep = sleep

    # Public API --------------------------------------------------------

    @audit_log(
        AuditLogType.QUIZ_CREATED,
        "quiz_generated",
        component="quiz_generator",
        resource_type="quiz",
        resource_id=lambda arguments, result: result.quiz.id if result is not None else None,
        output=_audit_quiz_output,
    )
    async def generate_quiz(
        self,
        user_id: IdLike,
        quiz_config: Union[QuizConfiguration, Mapping[str, Any]],
        *,
        title: Optional[str] = None,
    ) -> QuizGenerationResult:
        """Generate, save and commit a quiz for the user (Req 3.1, 3.3, 3.4).

        ``quiz_config`` is a ``QuizConfiguration`` or a mapping of its
        fields. ``title`` overrides the generated "Quiz: <topics>" title.
        Returns a partial quiz (``is_partial``) when some slots could not be
        filled.

        Raises:
            InsufficientContentQuizError, QuizValidationError,
            QuizTopicsNotFoundError, QuizGenerationUnavailableError.
        """
        uid = _parse_id(user_id)
        state: wf.QuizGenerationState = {
            "user_id": uid,
            "request": quiz_config,
            "quiz_title": title,
        }
        result = await self._run(state, ref="quiz")
        quiz = await self._session.get(Quiz, result["quiz_id"])
        if quiz is None:  # pragma: no cover - the row was committed above
            raise QuizGenerationUnavailableError(MSG_INTERNAL)
        questions = await self._load_questions(result.get("saved_question_ids") or [])
        logger.info(
            "Generated quiz",
            extra={"quiz_id": str(quiz.id), "questions": len(questions),
                   "requested": result["quiz_config"].question_count},
        )
        return QuizGenerationResult(
            quiz=quiz,
            questions=questions,
            requested_count=result["quiz_config"].question_count,
            warnings=list(result.get("warnings") or []),
            failed_slots=list(result.get("failed_slots") or []),
            unfillable_slots=list(result.get("unfillable_slots") or []),
            skipped_topics=list(result.get("skipped_topics") or []),
            source_document_ids=list(result.get("source_document_ids") or []),
        )

    @audit_log(
        AuditLogType.QUESTION_GENERATED,
        "question_generated",
        component="quiz_generator",
        resource_type="question",
        resource_id=lambda arguments, result: result.id if result is not None else None,
        output=_audit_question_output,
    )
    async def generate_question(
        self,
        topic_id: IdLike,
        difficulty: Union[DifficultyLevel, str],
        question_type: Union[QuestionType, str],
        user_id: IdLike,
        *,
        exclude_seen_questions: bool = True,
    ) -> Question:
        """Generate, save and commit one question for a topic (no ``Quiz`` row).

        Raises the same errors as ``generate_quiz``.
        """
        uid = _parse_id(user_id)
        request = {
            "topic_ids": [str(_parse_id(topic_id))],
            "question_count": 1,
            "difficulty_distribution": {getattr(difficulty, "value", difficulty): 1.0},
            "question_type_distribution": {getattr(question_type, "value", question_type): 1.0},
            "exclude_seen_questions": exclude_seen_questions,
        }
        state: wf.QuizGenerationState = {
            "user_id": uid,
            "request": request,
            "skip_quiz_assembly": True,
        }
        result = await self._run(state, ref="question")
        questions = await self._load_questions(result.get("saved_question_ids") or [])
        if not questions:  # pragma: no cover - save_question errors in this case
            raise InsufficientContentQuizError(wf.MSG_NO_QUESTIONS)
        return questions[0]

    # Internals ---------------------------------------------------------

    def _workflow(self) -> Any:
        if self._graph is None:
            self._graph = wf.build_quiz_generation_workflow(self._deps)
        return self._graph

    def _classify(self, error: str, state: Mapping[str, Any]) -> QuizGenerationServiceError:
        """Map a workflow ``error`` message to a service error."""
        if error == wf.MSG_NO_QUESTIONS:
            failed = state.get("failed_slots") or []
            # Every slot failed in the LLM call: likely a provider outage
            if failed and all(f.reason == wf.REASON_GENERATION_FAILED for f in failed):
                return QuizGenerationUnavailableError(wf.MSG_GENERATION_FAILED, retryable=True)
        if error in _INSUFFICIENT_CONTENT_ERRORS:
            return InsufficientContentQuizError(error)
        if error == wf.MSG_TOPICS_NOT_FOUND:
            return QuizTopicsNotFoundError(error)
        if error.startswith(wf.MSG_INVALID_CONFIG):
            return QuizValidationError(error)
        if error == wf.MSG_GENERATION_UNAVAILABLE:
            # Without a chat model a retry cannot help
            return QuizGenerationUnavailableError(error, retryable=self._llm is not None)
        return QuizGenerationUnavailableError(error, retryable=True)

    async def _attempt(self, state: wf.QuizGenerationState) -> dict:
        try:
            result = await self._workflow().ainvoke(dict(state))
        except Exception:
            await self._session.rollback()
            raise
        error = result.get("error")
        if error:
            await self._session.rollback()
            raise self._classify(error, result)
        try:
            await self._session.commit()
        except Exception:
            await self._session.rollback()
            raise
        return result

    async def _run(self, state: wf.QuizGenerationState, *, ref: str) -> dict:
        """Run the workflow, retrying retryable failures with exponential backoff.

        Unexpected exceptions are retried too; after the last attempt they
        become ``QuizGenerationUnavailableError`` with a generic message so
        internal details never reach the caller.
        """
        for number in range(1, self._max_attempts + 1):
            try:
                return await self._attempt(state)
            except QuizGenerationServiceError as exc:
                if not exc.retryable or number == self._max_attempts:
                    raise
                logger.warning(
                    "Quiz generation (%s) failed (attempt %d/%d): %s",
                    ref, number, self._max_attempts, exc.user_message,
                )
            except Exception:
                logger.exception(
                    "Quiz generation (%s) raised (attempt %d/%d)",
                    ref, number, self._max_attempts,
                )
                if number == self._max_attempts:
                    raise QuizGenerationUnavailableError(MSG_INTERNAL, retryable=True) from None
            await self._sleep(self._retry_base_delay * 2 ** (number - 1))
        raise AssertionError("unreachable")  # pragma: no cover

    async def _load_questions(self, ids: list[uuid.UUID]) -> list[Question]:
        """Questions with ``ids``, in that order."""
        if not ids:
            return []
        rows = (await self._session.scalars(select(Question).where(Question.id.in_(ids)))).all()
        by_id = {q.id: q for q in rows}
        return [by_id[i] for i in ids if i in by_id]

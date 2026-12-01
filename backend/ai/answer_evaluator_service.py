"""Answer Evaluator service (design: "5. Answer Evaluator Component").

``AnswerEvaluator`` implements ``IAnswerEvaluator`` on top of the answer
evaluation LangGraph workflow (``backend.ai.workflows.evaluation_workflow``).
The graph is compiled once per evaluator and reused for every call.

Entry points:

* ``evaluate_answer(question_id, student_answer, user_id)``: ad hoc
  evaluation of an answer that is not stored. Returns the final
  ``EvaluationResult`` (the workflow's feedback, citations and confidence
  replace the strategy's own values). Nothing is written to the database.
* ``evaluate_stored_answer(answer_id, user_id=None, force=False)``:
  evaluates a stored ``Answer`` row, writes the result and commits. Returns
  a ``StoredEvaluation`` (status ``completed`` or ``skipped`` when the
  answer was already evaluated and ``force`` is not set).
* ``evaluate_attempt(quiz_attempt_id, user_id=None, force=False)``: runs
  ``evaluate_stored_answer`` for every answer of the attempt, in quiz
  question order. One failing answer does not stop the others; it is
  reported as a ``failed`` outcome.
* ``batch_evaluate(quiz_attempt_id, answers=None, user_id=None)``: the
  interface method. With ``answers`` (``(question_id, answer)`` pairs) each
  pair is evaluated ad hoc for the attempt's user and the results are
  returned in the same order; every question must belong to the attempt's
  quiz. Without ``answers`` it runs ``evaluate_attempt`` and returns the
  results of the answers that have an evaluation (new or earlier), in quiz
  order; failed answers are left out (use ``evaluate_attempt`` for the
  per-answer status).

Batch efficiency: the compiled graph, the dependencies (models, RAG engine)
and the attempt lookup are shared by all answers. Answers are evaluated one
after another: every workflow node uses the request's ``AsyncSession``,
which does not support concurrent operations, so running answers in
parallel would need one session per answer. MCQ and true/false answers make
no model calls, so only short answers take noticeable time.

Transactions: the workflow only flushes; this service commits. A stored
answer is committed on its own (``evaluate_attempt`` commits per answer), so
a later failure does not undo earlier results. When evaluation fails (LLM
and embeddings both unavailable) the workflow marks the answer
``metadata["evaluation_status"] = "failed"`` (flushed only); a retry
overwrites it, and after the last attempt the service commits it and raises
``EvaluationUnavailableError``. Errors that write nothing (not found,
unsupported type) do not roll back, so objects the caller loaded on the
shared session stay usable. An unexpected exception is rolled back and,
after the last attempt, the answer is marked failed on a best-effort basis.

Errors (``AnswerEvaluationServiceError``, ``user_message`` is safe to show):

* ``InvalidEvaluationRequestError``: malformed ids or answer. Not retried.
* ``EvaluationNotFoundError``: the answer, question or attempt does not
  exist or belongs to someone else. Not retried.
* ``UnsupportedQuestionTypeError``: no strategy for the question type. Not
  retried.
* ``EvaluationUnavailableError``: evaluation failed (both models failed) or
  an unexpected exception. Retried with exponential backoff (``sleep`` is
  injectable). Without any chat or embedding model a failed short answer is
  not retried, because a retry cannot help.

``InlineEvaluationTrigger`` is the ``AnswerEvaluationTrigger`` that runs
``evaluate_stored_answer`` right after an answer is submitted; see
``backend.services.evaluation_service.get_evaluation_trigger``.

Requirements: 4.1 (compare against the expected answer), 4.2 (partial
credit with feedback), 4.3 (citations for incorrect answers).
"""

from __future__ import annotations

import asyncio
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence, Union

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.ai.answer_evaluator import (
    EvaluationResult,
    EvaluationStrategyRegistry,
    ShortAnswerEvaluationConfig,
)
from backend.ai.rag_engine import ChatModel, IRAGEngine
from backend.ai.workflows import evaluation_workflow as wf
from backend.core.logging import get_logger
from backend.infrastructure.embeddings import IEmbeddingModel
from backend.models.audit import AuditLogType
from backend.models.quiz import Answer, Quiz, QuizAttempt
from backend.services.audit_service import audit_log
from backend.services.evaluation_service import (
    EVALUATION_COMPLETED,
    EVALUATION_FAILED,
    META_EVALUATION_STATUS,
)

logger = get_logger(__name__)

IdLike = Union[str, uuid.UUID]

# StoredEvaluation.status values
STATUS_COMPLETED = EVALUATION_COMPLETED
STATUS_FAILED = EVALUATION_FAILED
STATUS_SKIPPED = "skipped"

MSG_ATTEMPT_NOT_FOUND = "The quiz attempt was not found."
MSG_QUESTION_NOT_IN_ATTEMPT = "The question is not part of the quiz attempt."
MSG_INTERNAL = "Answer evaluation failed due to an internal error. Please try again later."


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class AnswerEvaluationServiceError(Exception):
    """Answer evaluation failed. ``user_message`` is safe to show."""

    def __init__(self, user_message: str, *, retryable: bool = False) -> None:
        super().__init__(user_message)
        self.user_message = user_message
        self.retryable = retryable


class InvalidEvaluationRequestError(AnswerEvaluationServiceError):
    """Malformed ids or answer text."""


class EvaluationNotFoundError(AnswerEvaluationServiceError):
    """The answer, question or attempt does not exist or is not the user's."""


class UnsupportedQuestionTypeError(AnswerEvaluationServiceError):
    """No evaluation strategy exists for the question type."""


class EvaluationUnavailableError(AnswerEvaluationServiceError):
    """Evaluation failed for a reason that may go away (models, database)."""


class _RecordedFailure(Exception):
    """The workflow recorded an evaluation failure on the answer (flushed)."""

    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.message = message
        self.retryable = retryable


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class StoredEvaluation:
    """Outcome of evaluating a stored answer.

    ``status`` is ``completed`` (evaluated now), ``skipped`` (evaluated
    earlier; ``result`` is rebuilt from the row) or ``failed`` (only in
    ``evaluate_attempt``; ``error`` holds the user-safe message). Plain ids
    instead of ORM objects, so the value stays usable after a rollback.
    """

    answer_id: uuid.UUID
    question_id: Optional[uuid.UUID]
    status: str
    result: Optional[EvaluationResult] = None
    error: Optional[str] = None


def result_from_answer(answer: Answer) -> Optional[EvaluationResult]:
    """``EvaluationResult`` from an evaluated ``Answer`` row, else None."""
    if answer.evaluation_score is None:
        return None
    details = dict(answer.partial_credit_details or {})
    score = float(answer.evaluation_score)
    return EvaluationResult(
        score=score,
        is_correct=bool(details.get("is_correct", score >= 1.0)),
        passed=bool(details.get("passed", score >= 1.0)),
        feedback=answer.evaluation_feedback or "",
        citations=[dict(c) for c in (answer.evaluation_citations or [])],
        confidence=float(answer.evaluation_confidence or 0.0),
        evaluation_method=str(details.get("evaluation_method", "")),
        reasoning=str(details.get("reasoning", "")),
        partial_credit_details=details,
        metadata=dict((answer.metadata_ or {}).get("evaluation") or {}),
    )


def _audit_result(result: Optional[EvaluationResult]) -> dict[str, Any]:
    """What the audit trail keeps of an evaluation (Req 11.2, 11.5, 11.6)."""
    if result is None:
        return {}
    return {
        "score": result.score,
        "is_correct": result.is_correct,
        "passed": result.passed,
        "evaluation_method": result.evaluation_method,
        "reasoning": result.reasoning,
        "feedback": result.feedback,
        "confidence": result.confidence,
        "citation_count": len(result.citations),
        "partial_credit_details": result.partial_credit_details,
    }


def _audit_evaluation_output(result: EvaluationResult) -> dict[str, Any]:
    return _audit_result(result)


def _audit_stored_output(stored: StoredEvaluation) -> dict[str, Any]:
    return {
        "answer_id": stored.answer_id,
        "question_id": stored.question_id,
        "status": stored.status,
        "error": stored.error,
        **_audit_result(stored.result),
    }


def _audit_confidence(result: Union[EvaluationResult, StoredEvaluation]) -> Optional[dict[str, Any]]:
    evaluation = result if isinstance(result, EvaluationResult) else result.result
    return None if evaluation is None else {"confidence": evaluation.confidence}


def final_result(state: Mapping[str, Any]) -> EvaluationResult:
    """The strategy result with the workflow's final feedback applied.

    Feedback, citations and confidence come from the feedback tail when it
    ran; the scenario and confidence label are added to
    ``partial_credit_details`` (as ``save_result`` stores them).
    """
    result: EvaluationResult = state["result"]
    details = dict(result.partial_credit_details or {})
    if state.get("feedback_scenario"):
        details["feedback_scenario"] = state["feedback_scenario"]
    if state.get("confidence_label"):
        details["confidence_label"] = state["confidence_label"]
    feedback = state.get("feedback")
    citations = state.get("citations")
    confidence = state.get("confidence")
    return replace(
        result,
        feedback=feedback if feedback is not None else result.feedback,
        citations=[dict(c) for c in (citations if citations is not None else result.citations)],
        confidence=float(confidence if confidence is not None else result.confidence),
        partial_credit_details=details,
    )


# --------------------------------------------------------------------------- #
# Interface
# --------------------------------------------------------------------------- #


class IAnswerEvaluator(ABC):
    @abstractmethod
    async def evaluate_answer(
        self,
        question_id: str,
        student_answer: str,
        user_id: str,
    ) -> EvaluationResult:
        """Evaluate a student's answer.

        Returns:
            EvaluationResult with score, feedback, citations, confidence
        """

    @abstractmethod
    async def batch_evaluate(
        self,
        quiz_attempt_id: str,
        answers: Optional[Sequence[tuple[str, str]]] = None,
    ) -> list[EvaluationResult]:
        """Evaluate multiple answers efficiently"""


# --------------------------------------------------------------------------- #
# Service
# --------------------------------------------------------------------------- #


def _parse_id(value: IdLike) -> uuid.UUID:
    try:
        return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))
    except (ValueError, AttributeError, TypeError):
        raise InvalidEvaluationRequestError(wf.MSG_INVALID_REQUEST) from None


class AnswerEvaluator(IAnswerEvaluator):
    """``IAnswerEvaluator`` backed by the answer evaluation workflow."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        rag_engine: Optional[IRAGEngine] = None,
        llm: Optional[ChatModel] = None,
        embedding_model: Optional[IEmbeddingModel] = None,
        short_answer_config: Optional[ShortAnswerEvaluationConfig] = None,
        strategies: Optional[EvaluationStrategyRegistry] = None,
        now: Optional[Callable[[], datetime]] = None,
        max_attempts: int = 3,
        retry_base_delay: float = 0.5,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self._session = session
        deps = wf.EvaluationWorkflowDeps(
            session=session,
            rag_engine=rag_engine,
            llm=llm,
            embedding_model=embedding_model,
            short_answer_config=short_answer_config,
            strategies=strategies,
        )
        if now is not None:
            deps.now = now
        self._deps = deps
        # Without any model a failed short answer cannot succeed on retry
        self._models_available = llm is not None or embedding_model is not None
        self._graph: Any = None
        self._max_attempts = max_attempts
        self._retry_base_delay = retry_base_delay
        self._sleep = sleep

    @property
    def session(self) -> AsyncSession:
        return self._session

    # Public API --------------------------------------------------------

    @audit_log(
        AuditLogType.ANSWER_EVALUATED,
        "answer_evaluated",
        component="answer_evaluator",
        resource_type="question",
        resource_id="question_id",
        output=_audit_evaluation_output,
        confidence=_audit_confidence,
    )
    async def evaluate_answer(
        self,
        question_id: IdLike,
        student_answer: str,
        user_id: IdLike,
    ) -> EvaluationResult:
        """Evaluate an answer to the user's question without saving it.

        Raises:
            InvalidEvaluationRequestError, EvaluationNotFoundError,
            UnsupportedQuestionTypeError, EvaluationUnavailableError.
        """
        if not isinstance(student_answer, str):
            raise InvalidEvaluationRequestError(wf.MSG_INVALID_REQUEST)
        state: wf.EvaluationState = {
            "question_id": _parse_id(question_id),
            "student_answer": student_answer,
            "user_id": _parse_id(user_id),
        }
        return await self._run_ad_hoc(state, ref=str(state["question_id"]))

    @audit_log(
        AuditLogType.ANSWER_EVALUATED,
        "stored_answer_evaluated",
        component="answer_evaluator",
        resource_type="answer",
        resource_id="answer_id",
        output=_audit_stored_output,
        confidence=_audit_confidence,
    )
    async def evaluate_stored_answer(
        self,
        answer_id: IdLike,
        *,
        user_id: Optional[IdLike] = None,
        force: bool = False,
    ) -> StoredEvaluation:
        """Evaluate a stored answer, save the result and commit.

        ``user_id``, when given, must own the answer's attempt. An answer
        that was already evaluated is skipped unless ``force`` is set.

        Raises:
            InvalidEvaluationRequestError, EvaluationNotFoundError,
            UnsupportedQuestionTypeError, EvaluationUnavailableError (the
            answer is then marked failed and that status is committed).
        """
        aid = _parse_id(answer_id)
        state: wf.EvaluationState = {"answer_id": aid, "force": bool(force)}
        if user_id is not None:
            state["user_id"] = _parse_id(user_id)

        for number in range(1, self._max_attempts + 1):
            last = number == self._max_attempts
            try:
                return await self._stored_once(state)
            except _RecordedFailure as failure:
                if failure.retryable and not last:
                    # The flushed "failed" status stays uncommitted; the
                    # retry's save_result overwrites it.
                    logger.warning(
                        "Answer evaluation failed (attempt %d/%d): %s",
                        number, self._max_attempts, failure.message,
                        extra={"answer_id": str(aid)},
                    )
                else:
                    await self._commit_failure_status(aid)
                    raise EvaluationUnavailableError(
                        failure.message, retryable=failure.retryable
                    ) from None
            except AnswerEvaluationServiceError as exc:
                if not exc.retryable or last:
                    raise
                logger.warning(
                    "Answer evaluation failed (attempt %d/%d): %s",
                    number, self._max_attempts, exc.user_message,
                    extra={"answer_id": str(aid)},
                )
            except Exception:
                await self._safe_rollback()
                logger.exception(
                    "Answer evaluation raised (attempt %d/%d)",
                    number, self._max_attempts,
                    extra={"answer_id": str(aid)},
                )
                if last:
                    await self._mark_failed(aid, wf.MSG_EVALUATION_FAILED)
                    raise EvaluationUnavailableError(MSG_INTERNAL, retryable=True) from None
            await self._sleep(self._retry_base_delay * 2 ** (number - 1))
        raise AssertionError("unreachable")  # pragma: no cover

    async def evaluate_attempt(
        self,
        quiz_attempt_id: IdLike,
        *,
        user_id: Optional[IdLike] = None,
        force: bool = False,
    ) -> list[StoredEvaluation]:
        """Evaluate and save every answer of the attempt, in quiz order.

        Each answer is committed on its own. Per-answer failures become
        ``failed`` outcomes.

        Raises:
            InvalidEvaluationRequestError, EvaluationNotFoundError (attempt).
        """
        attempt, order = await self._load_attempt(quiz_attempt_id, user_id)
        rows = (
            await self._session.scalars(select(Answer).where(Answer.attempt_id == attempt.id))
        ).all()
        # Plain ids: rollbacks during the loop expire the ORM objects
        pending = sorted(
            ((a.id, a.question_id, a.submitted_at) for a in rows),
            key=lambda r: (order.get(r[1], len(order)), r[2].timestamp() if r[2] else 0.0),
        )
        owner = attempt.user_id
        outcomes: list[StoredEvaluation] = []
        for answer_id, question_id, _ in pending:
            try:
                outcome = await self.evaluate_stored_answer(
                    answer_id, user_id=owner, force=force
                )
            except AnswerEvaluationServiceError as exc:
                outcome = StoredEvaluation(
                    answer_id=answer_id,
                    question_id=question_id,
                    status=STATUS_FAILED,
                    error=exc.user_message,
                )
            outcomes.append(outcome)
        logger.info(
            "Evaluated quiz attempt",
            extra={
                "attempt_id": str(attempt.id),
                "answers": len(outcomes),
                "failed": sum(o.status == STATUS_FAILED for o in outcomes),
            },
        )
        return outcomes

    async def batch_evaluate(
        self,
        quiz_attempt_id: IdLike,
        answers: Optional[Sequence[tuple[IdLike, str]]] = None,
        *,
        user_id: Optional[IdLike] = None,
    ) -> list[EvaluationResult]:
        """Evaluate several answers of one attempt (see the module docstring).

        With ``answers``: ad hoc results in input order, nothing saved; the
        first failure is raised. Without: stored answers are evaluated and
        saved, and the available results are returned in quiz order.

        Raises:
            InvalidEvaluationRequestError, EvaluationNotFoundError, and for
            ``answers`` also UnsupportedQuestionTypeError and
            EvaluationUnavailableError.
        """
        if answers is None:
            outcomes = await self.evaluate_attempt(quiz_attempt_id, user_id=user_id)
            return [o.result for o in outcomes if o.result is not None]

        attempt, order = await self._load_attempt(quiz_attempt_id, user_id)
        owner = attempt.user_id
        pairs: list[tuple[uuid.UUID, str]] = []
        for question_id, text in answers:
            qid = _parse_id(question_id)
            if not isinstance(text, str):
                raise InvalidEvaluationRequestError(wf.MSG_INVALID_REQUEST)
            if qid not in order:
                raise EvaluationNotFoundError(MSG_QUESTION_NOT_IN_ATTEMPT)
            pairs.append((qid, text))
        results: list[EvaluationResult] = []
        for qid, text in pairs:
            state: wf.EvaluationState = {
                "question_id": qid,
                "student_answer": text,
                "user_id": owner,
            }
            results.append(await self._run_ad_hoc(state, ref=str(qid)))
        return results

    # Internals ---------------------------------------------------------

    def _workflow(self) -> Any:
        if self._graph is None:
            self._graph = wf.build_evaluation_workflow(self._deps)
        return self._graph

    def _classify(self, error: str) -> AnswerEvaluationServiceError:
        """Map a workflow ``error`` (not a recorded failure) to a service error."""
        if error == wf.MSG_INVALID_REQUEST:
            return InvalidEvaluationRequestError(error)
        if error in (wf.MSG_ANSWER_NOT_FOUND, wf.MSG_QUESTION_NOT_FOUND):
            return EvaluationNotFoundError(error)
        if error == wf.MSG_UNSUPPORTED_TYPE:
            return UnsupportedQuestionTypeError(error)
        return EvaluationUnavailableError(error, retryable=self._models_available)

    async def _invoke(self, state: wf.EvaluationState) -> dict:
        return await self._workflow().ainvoke(dict(state))

    async def _stored_once(self, state: wf.EvaluationState) -> StoredEvaluation:
        final = await self._invoke(state)
        error = final.get("error")
        if error:
            if final.get("evaluation_error") is not None or final.get("saved"):
                raise _RecordedFailure(error, retryable=self._models_available)
            # Nothing was written: no rollback, so the caller's objects stay loaded
            raise self._classify(error)
        await self._session.commit()
        answer: Answer = final["answer"]
        if final.get("skipped"):
            return StoredEvaluation(
                answer_id=answer.id,
                question_id=answer.question_id,
                status=STATUS_SKIPPED,
                result=result_from_answer(answer),
            )
        return StoredEvaluation(
            answer_id=answer.id,
            question_id=answer.question_id,
            status=STATUS_COMPLETED,
            result=final_result(final),
        )

    async def _ad_hoc_once(self, state: wf.EvaluationState) -> EvaluationResult:
        final = await self._invoke(state)
        error = final.get("error")
        if error:
            if final.get("evaluation_error") is not None:
                raise EvaluationUnavailableError(error, retryable=self._models_available)
            raise self._classify(error)
        return final_result(final)

    async def _run_ad_hoc(self, state: wf.EvaluationState, *, ref: str) -> EvaluationResult:
        """Ad hoc evaluation with retries; no database writes."""
        for number in range(1, self._max_attempts + 1):
            last = number == self._max_attempts
            try:
                return await self._ad_hoc_once(state)
            except AnswerEvaluationServiceError as exc:
                if not exc.retryable or last:
                    raise
                logger.warning(
                    "Ad hoc evaluation of question %s failed (attempt %d/%d): %s",
                    ref, number, self._max_attempts, exc.user_message,
                )
            except Exception:
                logger.exception(
                    "Ad hoc evaluation of question %s raised (attempt %d/%d)",
                    ref, number, self._max_attempts,
                )
                if last:
                    raise EvaluationUnavailableError(MSG_INTERNAL, retryable=True) from None
            await self._sleep(self._retry_base_delay * 2 ** (number - 1))
        raise AssertionError("unreachable")  # pragma: no cover

    async def _load_attempt(
        self, quiz_attempt_id: IdLike, user_id: Optional[IdLike]
    ) -> tuple[QuizAttempt, dict[uuid.UUID, int]]:
        """The attempt (owned by ``user_id`` when given) and its quiz order."""
        attempt_id = _parse_id(quiz_attempt_id)
        uid = _parse_id(user_id) if user_id is not None else None
        attempt = await self._session.get(QuizAttempt, attempt_id)
        if attempt is None or (uid is not None and attempt.user_id != uid):
            raise EvaluationNotFoundError(MSG_ATTEMPT_NOT_FOUND)
        quiz = await self._session.get(Quiz, attempt.quiz_id)
        order: dict[uuid.UUID, int] = {}
        for index, raw in enumerate((quiz.question_ids if quiz else None) or []):
            try:
                order.setdefault(uuid.UUID(str(raw)), index)
            except ValueError:
                continue
        return attempt, order

    async def _commit_failure_status(self, answer_id: uuid.UUID) -> None:
        """Commit the failed status the workflow flushed (best effort)."""
        try:
            await self._session.commit()
        except Exception:
            await self._safe_rollback()
            logger.exception(
                "Recording the evaluation failure failed",
                extra={"answer_id": str(answer_id)},
            )

    async def _mark_failed(self, answer_id: uuid.UUID, message: str) -> None:
        """Mark an unevaluated answer failed after an unexpected error (best effort)."""
        try:
            answer = await self._session.get(Answer, answer_id)
            if answer is None or answer.evaluated_at is not None:
                return
            metadata = dict(answer.metadata_ or {})
            metadata[META_EVALUATION_STATUS] = EVALUATION_FAILED
            metadata[wf.META_EVALUATION_ERROR] = message
            answer.metadata_ = metadata
            await self._session.commit()
        except Exception:
            await self._safe_rollback()
            logger.exception(
                "Recording the evaluation failure failed",
                extra={"answer_id": str(answer_id)},
            )

    async def _safe_rollback(self) -> None:
        try:
            await self._session.rollback()
        except Exception:  # pragma: no cover - nothing more to do
            logger.exception("Rollback after a failed evaluation failed")


# --------------------------------------------------------------------------- #
# Trigger
# --------------------------------------------------------------------------- #


class InlineEvaluationTrigger:
    """``AnswerEvaluationTrigger`` that evaluates the answer immediately.

    ``evaluator_factory`` is called on the first ``trigger`` call, so model
    set-up errors happen inside ``trigger`` (the answer service logs them
    and the answer stays pending). Service errors (not found, unsupported
    type, evaluation unavailable) are logged and not raised; the answer is
    then ``pending`` or ``failed``.

    The trigger runs on the session of the evaluator, normally the request
    session, after the answer service has committed the answer. A rollback
    inside the evaluator expires the caller's loaded objects, so the answer
    row is reloaded afterwards; the caller can keep reading it (including
    the new ``evaluation_status``) without lazy loads.
    """

    def __init__(self, evaluator_factory: Callable[[], AnswerEvaluator]) -> None:
        self._factory = evaluator_factory
        self._evaluator: Optional[AnswerEvaluator] = None

    async def trigger(self, answer_id: uuid.UUID) -> None:
        if self._evaluator is None:
            self._evaluator = self._factory()
        evaluator = self._evaluator
        try:
            outcome = await evaluator.evaluate_stored_answer(answer_id)
        except AnswerEvaluationServiceError as exc:
            logger.warning(
                "Inline answer evaluation failed: %s",
                exc.user_message,
                extra={"answer_id": str(answer_id), "retryable": exc.retryable},
            )
        else:
            logger.debug(
                "Inline answer evaluation finished",
                extra={"answer_id": str(answer_id), "status": outcome.status},
            )
        await evaluator.session.get(Answer, answer_id, populate_existing=True)


# --------------------------------------------------------------------------- #
# Wiring
# --------------------------------------------------------------------------- #


def build_answer_evaluator(session: AsyncSession, **kwargs: Any) -> AnswerEvaluator:
    """An ``AnswerEvaluator`` on ``session`` with the app's models.

    Uses the process-wide chat model and re-ranker of ``quiz_service``. A
    misconfigured embedding model or vector store is logged and left out
    (objective questions still work; short answers fall back to LLM-only
    grading or fail). ``kwargs`` go to ``AnswerEvaluator``.
    """
    # Imported here to keep this module importable without the API stack
    from backend.ai.rag_engine import RAGEngine
    from backend.core.config import settings
    from backend.infrastructure.embeddings import EmbeddingError, get_embedding_model
    from backend.infrastructure.vector_store import VectorStoreError, get_vector_store
    from backend.services.quiz_service import _shared_chat_model, _shared_reranker

    llm = _shared_chat_model()
    embedding_model: Optional[IEmbeddingModel] = None
    rag_engine: Optional[IRAGEngine] = None
    try:
        embedding_model = get_embedding_model(settings)
    except EmbeddingError:
        logger.warning("Embedding model is misconfigured; short answers use LLM grading only")
    if embedding_model is not None:
        try:
            rag_engine = RAGEngine(
                embedding_model,
                get_vector_store(session),
                session=session,
                reranker=_shared_reranker(),
                rerank_candidate_multiplier=settings.RERANK_CANDIDATE_MULTIPLIER,
                max_context_tokens=settings.RAG_MAX_CONTEXT_TOKENS,
                llm=llm,
            )
        except VectorStoreError:
            logger.warning("Vector store is misconfigured; evaluating without retrieval")
    return AnswerEvaluator(
        session,
        rag_engine=rag_engine,
        llm=llm,
        embedding_model=embedding_model,
        **kwargs,
    )

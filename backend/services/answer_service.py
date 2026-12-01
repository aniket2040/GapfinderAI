"""Answer submission for quiz attempts (Req 4.1).

``AnswerService.submit_answer`` holds the logic behind
``POST /api/attempts/{attempt_id}/answers``:

1. Basic checks on the raw text (before touching the database): ``\\r\\n``
   and ``\\r`` become ``\\n``, surrounding whitespace is stripped, the result
   must be 1 to ``MAX_ANSWER_LENGTH`` characters, and control characters
   other than newline and tab are rejected.
2. The attempt is locked with ``AttemptService.get_active_attempt_for_update``
   (ownership, expiry and status checks happen there).
3. The question must be one of the attempt's quiz questions.
4. Per-type format check and normalization:

   * multiple choice: an option key, accepting ``"b"``, ``"B)"``, ``"B."``,
     ``"Option B"`` (same rules as the generator's answer-key parsing) or
     the exact text of one option (case- and whitespace-insensitive).
     Stored as the key, e.g. ``"B"``.
   * true/false: ``true/false/t/f/yes/no`` in any case, stored as
     ``"true"`` or ``"false"`` (the format of ``Question.correct_answer``).
   * short answer: the cleaned free text.

5. The answer is stored and committed, then the evaluation trigger is called.

Resubmission: while the attempt is in progress, answering a question again
overwrites the stored answer if it has not been evaluated yet
(``student_answer`` and ``submitted_at`` change, evaluation fields are
cleared, ``metadata["submission_count"]`` goes up). An answer that already
has an evaluation cannot be changed (``AnswerAlreadyEvaluatedError``).

Completion: answering the last unanswered question does not complete the
attempt; the result only reports progress. Completing an attempt is a
separate step (``POST /api/attempts/{id}/complete``, not implemented yet).

Evaluation: the answer is saved with ``metadata["evaluation_status"] =
"pending"``. A trigger failure is logged and does not fail the submission;
the answer stays pending.
"""

from __future__ import annotations

import re
import unicodedata
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from fastapi import Depends
from sqlalchemy import func, select

from backend.ai.prompts.question_prompts import normalize_option_text
from backend.core.logging import get_logger
from backend.models.quiz import Answer, Question, QuestionType
from backend.services.attempt_service import (
    MSG_ATTEMPT_UNAVAILABLE,
    AttemptPersistenceError,
    AttemptService,
    AttemptServiceError,
    get_attempt_service,
)
from backend.services.evaluation_service import (
    EVALUATION_PENDING,
    META_EVALUATION_STATUS,
    AnswerEvaluationTrigger,
    get_evaluation_trigger,
)

logger = get_logger(__name__)

MAX_ANSWER_LENGTH = 5000
META_SUBMISSION_COUNT = "submission_count"

MSG_EMPTY_ANSWER = "The answer must not be empty."
MSG_ANSWER_TOO_LONG = f"The answer must be at most {MAX_ANSWER_LENGTH} characters."
MSG_CONTROL_CHARS = "The answer contains characters that are not allowed."
MSG_MCQ_FORMAT = "Choose one of the options: {keys}."
MSG_MCQ_NO_OPTIONS = "This question has no options to choose from."
MSG_TF_FORMAT = "Answer true or false."
MSG_QUESTION_NOT_IN_QUIZ = "This question is not part of the quiz attempt."
MSG_ALREADY_EVALUATED = "This answer has already been evaluated and cannot be changed."

_ALLOWED_CONTROL = {"\n", "\t"}
_TRUE_WORDS = {"true", "t", "yes"}
_FALSE_WORDS = {"false", "f", "no"}
# Same shapes as the generator's answer-key parsing: "b", "B)", "B.", "Option B".
_OPTION_KEY_RE = re.compile(r"(?:option\s+)?(\w+)\s*[).:]?", re.IGNORECASE)


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class AnswerFormatError(AttemptServiceError):
    """The answer text is not valid for the question."""


class QuestionNotInQuizError(AttemptServiceError):
    """The question is not one of the attempt's quiz questions."""


class AnswerAlreadyEvaluatedError(AttemptServiceError):
    """The stored answer has an evaluation, so it cannot be replaced."""


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #


def clean_answer_text(raw: str) -> str:
    """Normalize line breaks, strip, and check length and characters.

    Raises:
        AnswerFormatError: empty, too long or containing control characters.
    """
    text = raw.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise AnswerFormatError(MSG_EMPTY_ANSWER)
    if len(text) > MAX_ANSWER_LENGTH:
        raise AnswerFormatError(MSG_ANSWER_TOO_LONG)
    if any(
        unicodedata.category(ch) == "Cc" and ch not in _ALLOWED_CONTROL for ch in text
    ):
        raise AnswerFormatError(MSG_CONTROL_CHARS)
    return text


def _normalize_mcq(question: Question, text: str) -> str:
    options = {str(k): str(v) for k, v in (question.options or {}).items()}
    if not options:
        raise AnswerFormatError(MSG_MCQ_NO_OPTIONS)
    keys_by_fold = {key.casefold(): key for key in options}

    match = _OPTION_KEY_RE.fullmatch(text)
    if match is not None:
        key = keys_by_fold.get(match.group(1).casefold())
        if key is not None:
            return key

    wanted = normalize_option_text(text)
    by_text = [key for key, value in options.items() if normalize_option_text(value) == wanted]
    if len(by_text) == 1:
        return by_text[0]
    raise AnswerFormatError(MSG_MCQ_FORMAT.format(keys=", ".join(options)))


def _normalize_true_false(text: str) -> str:
    word = text.casefold().rstrip(".!")
    if word in _TRUE_WORDS:
        return "true"
    if word in _FALSE_WORDS:
        return "false"
    raise AnswerFormatError(MSG_TF_FORMAT)


def normalize_answer(question: Question, raw: str) -> str:
    """Validate ``raw`` for ``question`` and return the form to store.

    Raises:
        AnswerFormatError: the answer is not valid for the question type.
    """
    text = clean_answer_text(raw)
    if question.question_type == QuestionType.MULTIPLE_CHOICE:
        return _normalize_mcq(question, text)
    if question.question_type == QuestionType.TRUE_FALSE:
        return _normalize_true_false(text)
    return text


# --------------------------------------------------------------------------- #
# Result
# --------------------------------------------------------------------------- #


@dataclass
class SubmittedAnswer:
    """A stored answer and the attempt's progress after storing it."""

    answer: Answer
    evaluation_status: str
    answered: int
    total: int
    updated: bool


# --------------------------------------------------------------------------- #
# Service
# --------------------------------------------------------------------------- #


class AnswerService:
    """Store answers for in-progress attempts and hand them to evaluation."""

    def __init__(
        self, attempts: AttemptService, trigger: AnswerEvaluationTrigger
    ) -> None:
        self._attempts = attempts
        self._session = attempts.session
        self._trigger = trigger

    async def submit_answer(
        self,
        user_id: uuid.UUID,
        attempt_id: uuid.UUID,
        question_id: uuid.UUID,
        raw_answer: str,
    ) -> SubmittedAnswer:
        """Validate, store and commit an answer, then trigger evaluation.

        Raises:
            AnswerFormatError: the answer is not valid for the question.
            AttemptNotFoundError: the attempt does not exist or is not the user's.
            AttemptExpiredError / AttemptNotActiveError: the attempt is over.
            QuestionNotInQuizError: the question is not in the attempt's quiz.
            AnswerAlreadyEvaluatedError: the stored answer was already evaluated.
            AttemptPersistenceError: the database write failed.
        """
        clean_answer_text(raw_answer)  # cheap checks before locking the attempt

        attempt = await self._attempts.get_active_attempt_for_update(user_id, attempt_id)
        try:
            questions = await self._attempts.load_attempt_questions(user_id, attempt)
            question = next((q for q in questions if q.id == question_id), None)
            if question is None:
                raise QuestionNotInQuizError(MSG_QUESTION_NOT_IN_QUIZ)
            normalized = normalize_answer(question, raw_answer)

            answer = await self._session.scalar(
                select(Answer).where(
                    Answer.attempt_id == attempt.id, Answer.question_id == question.id
                )
            )
            now = self._attempts.now()
            updated = answer is not None
            if answer is None:
                answer = Answer(
                    id=uuid.uuid4(),
                    attempt_id=attempt.id,
                    question_id=question.id,
                    student_answer=normalized,
                    submitted_at=now,
                    metadata_={
                        META_EVALUATION_STATUS: EVALUATION_PENDING,
                        META_SUBMISSION_COUNT: 1,
                    },
                )
                self._session.add(answer)
            else:
                if answer.evaluated_at is not None or answer.evaluation_score is not None:
                    raise AnswerAlreadyEvaluatedError(MSG_ALREADY_EVALUATED)
                _overwrite(answer, normalized, now)
        except AttemptServiceError:
            await self._session.rollback()  # release the attempt lock
            raise

        await self._commit()
        answered = await self._count_answered(attempt.id, [q.id for q in questions])
        logger.info(
            "Answer submitted",
            extra={
                "attempt_id": str(attempt.id),
                "question_id": str(question.id),
                "answer_id": str(answer.id),
                "updated": updated,
            },
        )

        await self._run_trigger(answer.id)
        return SubmittedAnswer(
            answer=answer,
            evaluation_status=_evaluation_status(answer),
            answered=answered,
            total=len(questions),
            updated=updated,
        )

    # -- internals ----------------------------------------------------------- #

    async def _count_answered(
        self, attempt_id: uuid.UUID, question_ids: list[uuid.UUID]
    ) -> int:
        if not question_ids:
            return 0
        count = await self._session.scalar(
            select(func.count())
            .select_from(Answer)
            .where(Answer.attempt_id == attempt_id, Answer.question_id.in_(question_ids))
        )
        return int(count or 0)

    async def _run_trigger(self, answer_id: uuid.UUID) -> None:
        try:
            await self._trigger.trigger(answer_id)
        except Exception:
            logger.warning(
                "Starting answer evaluation failed; answer stays pending",
                exc_info=True,
                extra={"answer_id": str(answer_id)},
            )

    async def _commit(self) -> None:
        try:
            await self._session.commit()
        except Exception as exc:
            await self._session.rollback()
            logger.exception("Saving answer failed")
            raise AttemptPersistenceError(MSG_ATTEMPT_UNAVAILABLE) from exc


def _overwrite(answer: Answer, normalized: str, now: datetime) -> None:
    previous = answer.metadata_ or {}
    count = previous.get(META_SUBMISSION_COUNT)
    answer.student_answer = normalized
    answer.submitted_at = now
    answer.evaluation_score = None
    answer.evaluation_feedback = None
    answer.evaluation_citations = None
    answer.evaluation_confidence = None
    answer.partial_credit_details = None
    answer.evaluated_at = None
    answer.metadata_ = {
        **previous,
        META_EVALUATION_STATUS: EVALUATION_PENDING,
        META_SUBMISSION_COUNT: (count if isinstance(count, int) else 1) + 1,
    }


def _evaluation_status(answer: Answer) -> str:
    value: Optional[object] = (answer.metadata_ or {}).get(META_EVALUATION_STATUS)
    return value if isinstance(value, str) else EVALUATION_PENDING


async def get_answer_service(
    attempts: AttemptService = Depends(get_attempt_service),
    trigger: AnswerEvaluationTrigger = Depends(get_evaluation_trigger),
) -> AnswerService:
    """FastAPI dependency: an ``AnswerService`` on the request's session."""
    return AnswerService(attempts, trigger)

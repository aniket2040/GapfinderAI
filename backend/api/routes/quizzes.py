"""Quiz endpoints.

Mounted under ``/api/quizzes`` by ``backend.main``.

``POST /api/quizzes/generate`` validates a quiz configuration, runs the quiz
generation workflow on the user's own materials (Req 3.1, 3.3, 3.4) and
returns 201 with the new ``quiz_id`` and a preview of its questions. The
preview never contains answers: no ``correct_answer``, ``model_answer``,
``explanation`` or key points. Each question lists the source sections it
was generated from (Req 3.2, 11.1).

A quiz with fewer questions than requested is still a success
(``is_partial`` is true); ``warnings``, ``failed_slots`` and
``skipped_topics`` explain what was left out.

``POST /api/quizzes/{quiz_id}/attempts`` starts an attempt at one of the
user's quizzes (201), or returns the attempt already in progress (200). See
``backend.services.attempt_service`` for time limits and expiry.

Every question also has ``confidence`` (0-1, how well its cited sources
support it), ``confidence_label`` and ``why_this_question`` saying why it was
asked (topic, difficulty, type, source sections), without the answer
(Req 11.1, 11.5). The results of a completed attempt carry
``confidence_label`` and an ``evaluation_explanation`` with the reasoning
behind the score (Req 11.2, 11.5).

Errors use the same shape as the materials endpoints::

    {"detail": {"code": "...", "message": "..."}}

* 422: invalid configuration (request validation, or rejected by the
  workflow) or not enough content in the materials.
* 404: a topic does not exist or belongs to another user.
* 503: the LLM or database is unavailable (``Retry-After`` when a retry
  may help).
"""

# No ``from __future__ import annotations``: the endpoint is wrapped by
# ``require_permission`` and FastAPI resolves string annotations against the
# wrapper's module globals.

import math
import uuid
from datetime import datetime
from typing import Annotated, Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.ai.explainability import explain_evaluation, explain_question
from backend.ai.question_generator import QuizConfiguration
from backend.ai.quiz_generator import (
    InsufficientContentQuizError,
    QuizGenerationResult,
    QuizGenerationServiceError,
    QuizGenerationUnavailableError,
    QuizGenerator,
    QuizTopicsNotFoundError,
    QuizValidationError,
)
from backend.ai.workflows import quiz_workflow as wf
from backend.api.dependencies import get_current_user, require_permission
from backend.core.logging import get_logger
from backend.core.metrics import record_event
from backend.core.permissions import Permission
from backend.core.sanitization import sanitize_text
from backend.models.quiz import (
    Answer,
    AttemptStatus,
    DifficultyLevel,
    Question,
    QuestionType,
)
from backend.models.user import User
from backend.services.attempt_service import (
    AttemptExpiredError,
    AttemptNotActiveError,
    AttemptNotFoundError,
    AttemptPersistenceError,
    AttemptService,
    AttemptServiceError,
    AttemptView,
    QuizEmptyError,
    QuizNotFoundError,
    get_attempt_service,
)
from backend.services.quiz_service import get_quiz_generator

logger = get_logger(__name__)

router = APIRouter(prefix="/quizzes", tags=["quizzes"])

MAX_TOPICS = 50
MAX_QUESTION_COUNT = wf.QuizWorkflowConfig().max_question_count
MAX_TITLE_LENGTH = 255
DISTRIBUTION_TOLERANCE = 1e-6
RETRY_AFTER_SECONDS = 30
# An answer counts as correct only with full credit (partial credit is < 1.0).
FULL_CREDIT_SCORE = 1.0

MSG_SLOT_RETRIEVAL_FAILED = "Content for this question could not be retrieved."

Fraction = Annotated[float, Field(ge=0.0, le=1.0)]


def _default_difficulty() -> dict[DifficultyLevel, float]:
    return {DifficultyLevel.MEDIUM: 1.0}


def _default_types() -> dict[QuestionType, float]:
    return {
        QuestionType.MULTIPLE_CHOICE: 0.6,
        QuestionType.SHORT_ANSWER: 0.3,
        QuestionType.TRUE_FALSE: 0.1,
    }


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #


class QuizGenerateRequest(BaseModel):
    """Configuration of a quiz to generate (design: "Quiz Configuration")."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "topic_ids": ["7c9e6679-7425-40de-944b-e07fc1f90ae7"],
                    "question_count": 10,
                    "difficulty_distribution": {"easy": 0.3, "medium": 0.5, "hard": 0.2},
                    "question_type_distribution": {
                        "multiple_choice": 0.6,
                        "short_answer": 0.3,
                        "true_false": 0.1,
                    },
                    "proportional_coverage": True,
                    "exclude_seen_questions": True,
                    "title": "Cell biology check",
                }
            ]
        },
    )

    topic_ids: list[uuid.UUID] = Field(
        ..., min_length=1, max_length=MAX_TOPICS, description="Topics to cover."
    )
    question_count: int = Field(
        ..., ge=1, le=MAX_QUESTION_COUNT, description="Number of questions requested."
    )
    difficulty_distribution: dict[DifficultyLevel, Fraction] = Field(
        default_factory=_default_difficulty,
        description="Share of questions per difficulty. Values add up to 1.0.",
    )
    question_type_distribution: dict[QuestionType, Fraction] = Field(
        default_factory=_default_types,
        description="Share of questions per question type. Values add up to 1.0.",
    )
    proportional_coverage: bool = Field(
        default=True, description="Spread questions over topics in proportion to their content."
    )
    exclude_seen_questions: bool = Field(
        default=True, description="Avoid questions the user has already answered."
    )
    title: Optional[str] = Field(default=None, max_length=MAX_TITLE_LENGTH)

    @field_validator("topic_ids")
    @classmethod
    def _dedupe_topics(cls, value: list[uuid.UUID]) -> list[uuid.UUID]:
        return list(dict.fromkeys(value))

    @field_validator("title")
    @classmethod
    def _clean_title(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        # Strips control characters and HTML-escapes the title (XSS).
        value = sanitize_text(value, max_length=MAX_TITLE_LENGTH)
        return value or None

    @model_validator(mode="after")
    def _check_distributions(self) -> "QuizGenerateRequest":
        for name in ("difficulty_distribution", "question_type_distribution"):
            distribution: dict[Any, float] = getattr(self, name)
            if not distribution:
                raise ValueError(f"{name} must not be empty")
            if abs(math.fsum(distribution.values()) - 1.0) > DISTRIBUTION_TOLERANCE:
                raise ValueError(f"{name} values must add up to 1.0")
        return self


class CitationPreview(BaseModel):
    """Source section a question was generated from (Req 3.2, 11.1)."""

    document_id: Optional[uuid.UUID] = None
    file_name: Optional[str] = None
    chunk_index: Optional[int] = None
    snippet: Optional[str] = None


class SourceReference(BaseModel):
    """A source section a question was written from (Req 11.1)."""

    document_id: Optional[str] = None
    file_name: Optional[str] = None
    chunk_index: Optional[int] = None
    relevance_score: Optional[float] = None


class QuestionExplanation(BaseModel):
    """Why a question was asked and how sure the generator is (Req 11.1, 11.5).

    Never contains the correct answer.
    """

    summary: str
    topic_id: Optional[str] = None
    topic_name: Optional[str] = None
    difficulty: str
    question_type: str
    sources: list[SourceReference] = Field(default_factory=list)
    factors: list[str] = Field(default_factory=list)
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    confidence_label: Optional[str] = None
    confidence_basis: Optional[str] = None


class EvaluationExplanation(BaseModel):
    """Reasoning behind an evaluation and its confidence (Req 11.2, 11.5).

    Fields are empty for answers evaluated before explanations were stored.
    """

    reasoning: Optional[str] = None
    method: Optional[str] = None
    method_description: Optional[str] = None
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    confidence_label: Optional[str] = None
    confidence_factors: list[str] = Field(default_factory=list)
    key_points_present: list[str] = Field(default_factory=list)
    key_points_missing: list[str] = Field(default_factory=list)
    misconceptions: list[str] = Field(default_factory=list)
    similarity: Optional[float] = None
    llm_score: Optional[float] = None
    rubric_score: Optional[float] = None
    weights: Optional[dict[str, Any]] = None


class QuestionPreview(BaseModel):
    """A question as shown before answering: no answers or explanations.

    ``why_this_question`` says why the question was asked (Req 11.1); ``confidence``
    (0-1) is the generator's confidence that it is grounded in the sources
    (Req 11.5).
    """

    id: uuid.UUID
    question_type: QuestionType
    difficulty: DifficultyLevel
    topic_id: uuid.UUID
    question_text: str
    options: Optional[dict[str, str]] = None
    citations: list[CitationPreview] = Field(default_factory=list)
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    confidence_label: Optional[str] = None
    why_this_question: Optional[QuestionExplanation] = None


class SlotFailure(BaseModel):
    """A requested question that was left out of the quiz."""

    index: int
    topic_id: uuid.UUID
    reason: str
    message: str


class SkippedTopicSummary(BaseModel):
    topic_id: uuid.UUID
    reason: str


class AttemptProgress(BaseModel):
    answered: int
    total: int


class AnswerResult(BaseModel):
    """Evaluation of one answer; only returned for completed attempts."""

    question_id: uuid.UUID
    student_answer: str
    submitted_at: datetime
    score: Optional[float] = None
    # Full credit; None until the answer is evaluated.
    is_correct: Optional[bool] = None
    feedback: Optional[str] = None
    confidence: Optional[float] = None
    confidence_label: Optional[str] = None
    # Reasoning behind the judgment (Req 11.2)
    evaluation_explanation: Optional[EvaluationExplanation] = None
    citations: list[CitationPreview] = Field(default_factory=list)
    evaluated_at: Optional[datetime] = None


class AttemptResponse(BaseModel):
    """A quiz attempt as seen by its owner.

    ``results`` and ``total_score`` are only set once the attempt is
    completed. In-progress attempts never include answers or feedback.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "attempt_id": "9f8e7d6c-5b4a-4392-8170-6f5e4d3c2b1a",
                    "quiz_id": "2b1a0f9e-8d7c-4b6a-9594-837261504f3e",
                    "quiz_title": "Cell biology check",
                    "status": "in_progress",
                    "attempt_number": 1,
                    "started_at": "2025-05-01T09:00:00Z",
                    "completed_at": None,
                    "expires_at": None,
                    "end_reason": None,
                    "questions": [
                        {
                            "id": "0b8f3c52-1a7d-4e6b-8c43-9d2e5f7a1b60",
                            "question_type": "multiple_choice",
                            "difficulty": "medium",
                            "topic_id": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
                            "question_text": "Which organelle makes proteins?",
                            "options": {"A": "Nucleus", "B": "Ribosome", "C": "Vacuole"},
                            "citations": [],
                        }
                    ],
                    "answered_question_ids": [],
                    "progress": {"answered": 0, "total": 1},
                    "total_score": None,
                    "results": None,
                }
            ]
        }
    )

    attempt_id: uuid.UUID
    quiz_id: uuid.UUID
    quiz_title: str
    status: AttemptStatus
    attempt_number: Optional[int] = None
    started_at: datetime
    completed_at: Optional[datetime] = None
    expires_at: Optional[datetime] = None
    # "expired" when the attempt was abandoned because its time limit passed
    end_reason: Optional[str] = None
    questions: list[QuestionPreview] = Field(default_factory=list)
    answered_question_ids: list[uuid.UUID] = Field(default_factory=list)
    progress: AttemptProgress
    total_score: Optional[float] = None
    results: Optional[list[AnswerResult]] = None


class QuizGenerateResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "quiz_id": "2b1a0f9e-8d7c-4b6a-9594-837261504f3e",
                    "title": "Cell biology check",
                    "requested_question_count": 10,
                    "generated_question_count": 9,
                    "is_partial": True,
                    "warnings": ["Only 9 of 10 questions could be generated."],
                    "questions": [
                        {
                            "id": "0b8f3c52-1a7d-4e6b-8c43-9d2e5f7a1b60",
                            "question_type": "multiple_choice",
                            "difficulty": "medium",
                            "topic_id": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
                            "question_text": "Which organelle makes proteins?",
                            "options": {"A": "Nucleus", "B": "Ribosome", "C": "Vacuole"},
                            "citations": [
                                {
                                    "document_id": "c0ffee00-1111-4222-8333-444455556666",
                                    "file_name": "cell-biology.pdf",
                                    "chunk_index": 12,
                                    "snippet": "Ribosomes assemble proteins...",
                                }
                            ],
                        }
                    ],
                    "failed_slots": [],
                    "skipped_topics": [],
                    "source_document_ids": ["c0ffee00-1111-4222-8333-444455556666"],
                }
            ]
        }
    )

    quiz_id: uuid.UUID
    title: str
    requested_question_count: int
    generated_question_count: int
    is_partial: bool
    warnings: list[str] = Field(default_factory=list)
    questions: list[QuestionPreview] = Field(default_factory=list)
    failed_slots: list[SlotFailure] = Field(default_factory=list)
    skipped_topics: list[SkippedTopicSummary] = Field(default_factory=list)
    source_document_ids: list[uuid.UUID] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Mapping helpers
# --------------------------------------------------------------------------- #


def _error(
    status_code: int, code: str, message: str, headers: Optional[dict[str, str]] = None
) -> HTTPException:
    return HTTPException(
        status_code=status_code,
        detail={"code": code, "message": message},
        headers=headers,
    )


def _citation_preview(raw: Any) -> Optional[CitationPreview]:
    if not isinstance(raw, dict):
        return None
    document_id = raw.get("document_id")
    try:
        doc_uuid = uuid.UUID(str(document_id)) if document_id else None
    except ValueError:
        doc_uuid = None
    chunk_index = raw.get("chunk_index")
    return CitationPreview(
        document_id=doc_uuid,
        file_name=raw.get("file_name") if isinstance(raw.get("file_name"), str) else None,
        chunk_index=chunk_index if isinstance(chunk_index, int) else None,
        snippet=raw.get("snippet") if isinstance(raw.get("snippet"), str) else None,
    )


def _question_preview(
    question: Question, quiz_config: Optional[dict[str, Any]] = None
) -> QuestionPreview:
    options = None
    if question.question_type == QuestionType.MULTIPLE_CHOICE and question.options:
        options = {str(k): str(v) for k, v in question.options.items()}
    citations = [
        c for c in (_citation_preview(raw) for raw in (question.citations or [])) if c
    ]
    explanation = explain_question(
        question_type=question.question_type,
        difficulty=question.difficulty,
        topic_id=question.topic_id,
        citations=question.citations,
        quiz_config=quiz_config,
    )
    return QuestionPreview(
        id=question.id,
        question_type=question.question_type,
        difficulty=question.difficulty,
        topic_id=question.topic_id,
        question_text=question.question_text,
        options=options,
        citations=citations,
        confidence=explanation["confidence"],
        confidence_label=explanation["confidence_label"],
        why_this_question=QuestionExplanation.model_validate(explanation),
    )


def _quiz_config(quiz: Any) -> Optional[dict[str, Any]]:
    config = getattr(quiz, "configuration", None)
    return config if isinstance(config, dict) else None


def _slot_failures(result: QuizGenerationResult) -> list[SlotFailure]:
    failures = [
        SlotFailure(index=f.index, topic_id=f.topic_id, reason=f.reason, message=f.message)
        for f in result.failed_slots
    ]
    for u in result.unfillable_slots:
        message = (
            MSG_SLOT_RETRIEVAL_FAILED
            if u.reason == wf.REASON_RETRIEVAL_FAILED
            else wf.MSG_NO_CONTENT
        )
        failures.append(
            SlotFailure(index=u.index, topic_id=u.topic_id, reason=u.reason, message=message)
        )
    failures.sort(key=lambda f: f.index)
    return failures


def _to_response(result: QuizGenerationResult) -> QuizGenerateResponse:
    config = _quiz_config(result.quiz)
    questions = [_question_preview(q, config) for q in result.questions]
    return QuizGenerateResponse(
        quiz_id=result.quiz_id,
        title=result.quiz.title,
        requested_question_count=result.requested_count,
        generated_question_count=len(questions),
        is_partial=result.is_partial,
        warnings=list(result.warnings),
        questions=questions,
        failed_slots=_slot_failures(result),
        skipped_topics=[
            SkippedTopicSummary(topic_id=s.topic_id, reason=s.reason)
            for s in result.skipped_topics
        ],
        source_document_ids=list(result.source_document_ids),
    )


def _answer_result(answer: Answer) -> AnswerResult:
    score = answer.evaluation_score
    citations = [
        c
        for c in (_citation_preview(raw) for raw in (answer.evaluation_citations or []))
        if c
    ]
    evaluation = explain_evaluation(answer.partial_credit_details, answer.evaluation_confidence)
    return AnswerResult(
        question_id=answer.question_id,
        student_answer=answer.student_answer,
        submitted_at=answer.submitted_at,
        score=score,
        is_correct=None if score is None else score >= FULL_CREDIT_SCORE,
        feedback=answer.evaluation_feedback,
        confidence=answer.evaluation_confidence,
        confidence_label=evaluation["confidence_label"],
        evaluation_explanation=EvaluationExplanation.model_validate(evaluation),
        citations=citations,
        evaluated_at=answer.evaluated_at,
    )


def attempt_response(view: AttemptView) -> AttemptResponse:
    """Map an ``AttemptView`` to the API response (shared with ``attempts``)."""
    attempt = view.attempt
    completed = attempt.status == AttemptStatus.COMPLETED
    return AttemptResponse(
        attempt_id=attempt.id,
        quiz_id=attempt.quiz_id,
        quiz_title=view.quiz.title,
        status=attempt.status,
        attempt_number=view.attempt_number,
        started_at=attempt.started_at,
        completed_at=attempt.completed_at,
        expires_at=view.expires_at if attempt.status == AttemptStatus.IN_PROGRESS else None,
        end_reason=view.end_reason,
        questions=[_question_preview(q, _quiz_config(view.quiz)) for q in view.questions],
        answered_question_ids=view.answered_question_ids,
        progress=AttemptProgress(
            answered=len(view.answers), total=view.total_questions
        ),
        total_score=attempt.total_score if completed else None,
        results=[_answer_result(a) for a in view.answers] if completed else None,
    )


def map_attempt_error(exc: AttemptServiceError) -> HTTPException:
    """Map attempt service errors to HTTP errors (shared with ``attempts``)."""
    if isinstance(exc, QuizNotFoundError):
        return _error(status.HTTP_404_NOT_FOUND, "QUIZ_NOT_FOUND", exc.user_message)
    if isinstance(exc, AttemptNotFoundError):
        return _error(status.HTTP_404_NOT_FOUND, "ATTEMPT_NOT_FOUND", exc.user_message)
    if isinstance(exc, QuizEmptyError):
        return _error(status.HTTP_409_CONFLICT, "QUIZ_EMPTY", exc.user_message)
    if isinstance(exc, AttemptNotActiveError):
        code = (
            "ATTEMPT_EXPIRED"
            if isinstance(exc, AttemptExpiredError)
            else "ATTEMPT_NOT_IN_PROGRESS"
        )
        return _error(status.HTTP_409_CONFLICT, code, exc.user_message)
    if not isinstance(exc, AttemptPersistenceError):
        logger.error("Unexpected attempt service error type %s", type(exc).__name__)
    return _error(
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "ATTEMPT_UNAVAILABLE",
        exc.user_message,
        {"Retry-After": str(RETRY_AFTER_SECONDS)},
    )


def _map_service_error(exc: QuizGenerationServiceError) -> HTTPException:
    if isinstance(exc, InsufficientContentQuizError):
        return _error(
            status.HTTP_422_UNPROCESSABLE_ENTITY, "INSUFFICIENT_CONTENT", exc.user_message
        )
    if isinstance(exc, QuizTopicsNotFoundError):
        return _error(status.HTTP_404_NOT_FOUND, "TOPICS_NOT_FOUND", exc.user_message)
    if isinstance(exc, QuizValidationError):
        return _error(
            status.HTTP_422_UNPROCESSABLE_ENTITY, "INVALID_QUIZ_CONFIGURATION", exc.user_message
        )
    headers = {"Retry-After": str(RETRY_AFTER_SECONDS)} if exc.retryable else None
    if not isinstance(exc, QuizGenerationUnavailableError):
        logger.error("Unexpected quiz generation error type %s", type(exc).__name__)
    return _error(
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "QUIZ_GENERATION_UNAVAILABLE",
        exc.user_message,
        headers,
    )


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #


@router.post(
    "/generate",
    response_model=QuizGenerateResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        404: {"description": "A topic was not found"},
        422: {"description": "Invalid configuration or not enough content"},
        503: {"description": "Question generation is temporarily unavailable"},
    },
)
@require_permission(Permission.WRITE_OWN_DATA)
async def generate_quiz(
    request: QuizGenerateRequest,
    current_user: User = Depends(get_current_user),
    generator: QuizGenerator = Depends(get_quiz_generator),
) -> QuizGenerateResponse:
    """Generate a quiz from the user's own materials for the given topics."""
    try:
        config = QuizConfiguration(
            topic_ids=[str(t) for t in request.topic_ids],
            question_count=request.question_count,
            difficulty_distribution=dict(request.difficulty_distribution),
            question_type_distribution=dict(request.question_type_distribution),
            proportional_coverage=request.proportional_coverage,
            exclude_seen_questions=request.exclude_seen_questions,
        )
    except ValueError as exc:  # pragma: no cover - the request model checks the same
        raise _error(
            status.HTTP_422_UNPROCESSABLE_ENTITY, "INVALID_QUIZ_CONFIGURATION", str(exc)
        ) from None

    # Read the id up front: on failure the generator rolls back the shared
    # session, which expires ``current_user`` (a lazy reload is not possible
    # under asyncio).
    user_id = current_user.id
    try:
        result = await generator.generate_quiz(user_id, config, title=request.title)
    except QuizGenerationServiceError as exc:
        logger.info(
            "Quiz generation failed for user %s: %s", user_id, type(exc).__name__
        )
        record_event("quiz_generations", "failure")
        raise _map_service_error(exc) from None

    record_event("quiz_generations", "success")
    return _to_response(result)


@router.post(
    "/{quiz_id}/attempts",
    response_model=AttemptResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        200: {"model": AttemptResponse, "description": "An attempt was already in progress"},
        404: {"description": "Quiz not found"},
        409: {"description": "The quiz has no questions left"},
        503: {"description": "The attempt could not be saved"},
    },
)
@require_permission(Permission.WRITE_OWN_DATA)
async def start_attempt(
    quiz_id: uuid.UUID,
    response: Response,
    current_user: User = Depends(get_current_user),
    service: AttemptService = Depends(get_attempt_service),
) -> AttemptResponse:
    """Start an attempt at one of the user's quizzes (Req 3.1).

    Returns 201 with a new attempt, or 200 with the user's attempt that is
    already in progress for this quiz.
    """
    try:
        view = await service.start_attempt(current_user.id, quiz_id)
    except AttemptServiceError as exc:
        raise map_attempt_error(exc) from None
    if not view.created:
        response.status_code = status.HTTP_200_OK
    return attempt_response(view)

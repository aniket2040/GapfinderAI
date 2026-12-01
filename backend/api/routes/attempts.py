"""Quiz attempt endpoints.

Mounted under ``/api/attempts`` by ``backend.main``.

``GET /api/attempts/{attempt_id}`` returns one of the user's attempts: status,
timestamps, question previews in quiz order, answered question ids and
progress. Per-answer results (score, feedback, citations) are included only
when the attempt is completed; in-progress attempts never expose correct
answers or feedback. An in-progress attempt past its time limit is marked
abandoned (``end_reason`` "expired") when read.

``POST /api/attempts/{attempt_id}/answers`` stores the answer to one question
of an in-progress attempt (Req 4.1) and starts its evaluation. Returns 201
for a new answer and 200 when an unevaluated answer was replaced. The
response holds the normalized answer, ``evaluation_status`` ("pending" until
the evaluator runs) and progress; it never contains correct answers. See
``backend.services.answer_service`` for format rules and resubmission.

Errors use ``{"detail": {"code": "...", "message": "..."}}``:

* 404 ``ATTEMPT_NOT_FOUND``: missing or another user's attempt.
* 404 ``QUESTION_NOT_IN_QUIZ``: the question is not in the attempt's quiz.
* 409 ``ATTEMPT_EXPIRED`` / ``ATTEMPT_NOT_IN_PROGRESS``: the attempt is over.
* 409 ``ANSWER_ALREADY_EVALUATED``: the answer cannot be changed any more.
* 422 ``INVALID_ANSWER_FORMAT``: the answer does not fit the question type.
* 503 ``ATTEMPT_UNAVAILABLE``: the database write failed.
"""

# No ``from __future__ import annotations``: see ``quizzes.py``.

import uuid
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel, ConfigDict, Field

from backend.api.dependencies import get_current_user, require_permission
from backend.core.metrics import record_event
from backend.api.routes.quizzes import (
    AttemptProgress,
    AttemptResponse,
    attempt_response,
    map_attempt_error,
)
from backend.core.permissions import Permission
from backend.models.audit import AuditLogType
from backend.models.user import User
from backend.services.audit_service import audit_log
from backend.services.answer_service import (
    MAX_ANSWER_LENGTH,
    AnswerAlreadyEvaluatedError,
    AnswerFormatError,
    AnswerService,
    QuestionNotInQuizError,
    SubmittedAnswer,
    get_answer_service,
)
from backend.services.attempt_service import (
    AttemptService,
    AttemptServiceError,
    get_attempt_service,
)

router = APIRouter(prefix="/attempts", tags=["attempts"])


class AnswerSubmitRequest(BaseModel):
    """One answer to a question of the attempt's quiz.

    ``answer`` is checked further against the question type (see
    ``backend.services.answer_service``); the length limit here applies to
    the raw text, before surrounding whitespace is stripped.
    """

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {"question_id": "0b8f3c52-1a7d-4e6b-8c43-9d2e5f7a1b60", "answer": "B"},
            ]
        },
    )

    question_id: uuid.UUID
    answer: str = Field(
        ...,
        min_length=1,
        max_length=MAX_ANSWER_LENGTH + 1000,
        description=(
            "Option key for multiple choice (for example `B`), `true` or `false` for "
            "true/false, free text for short answer."
        ),
    )


class AnswerSubmitResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "answer_id": "e4d3c2b1-0000-4000-8000-0000000000aa",
                    "attempt_id": "9f8e7d6c-5b4a-4392-8170-6f5e4d3c2b1a",
                    "question_id": "0b8f3c52-1a7d-4e6b-8c43-9d2e5f7a1b60",
                    "answer": "B",
                    "submitted_at": "2025-05-01T09:05:00Z",
                    "evaluation_status": "pending",
                    "progress": {"answered": 3, "total": 10},
                    "updated": False,
                }
            ]
        }
    )

    answer_id: uuid.UUID
    attempt_id: uuid.UUID
    question_id: uuid.UUID
    # As stored: option key for multiple choice, "true"/"false", or the text
    answer: str
    submitted_at: datetime
    evaluation_status: str
    progress: AttemptProgress
    # True when an earlier unevaluated answer to the question was replaced
    updated: bool


def _error(status_code: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status_code, detail={"code": code, "message": message})


def _map_answer_error(exc: AttemptServiceError) -> HTTPException:
    if isinstance(exc, AnswerFormatError):
        return _error(
            status.HTTP_422_UNPROCESSABLE_ENTITY, "INVALID_ANSWER_FORMAT", exc.user_message
        )
    if isinstance(exc, QuestionNotInQuizError):
        return _error(status.HTTP_404_NOT_FOUND, "QUESTION_NOT_IN_QUIZ", exc.user_message)
    if isinstance(exc, AnswerAlreadyEvaluatedError):
        return _error(status.HTTP_409_CONFLICT, "ANSWER_ALREADY_EVALUATED", exc.user_message)
    return map_attempt_error(exc)


def _submit_response(result: SubmittedAnswer) -> AnswerSubmitResponse:
    answer = result.answer
    return AnswerSubmitResponse(
        answer_id=answer.id,
        attempt_id=answer.attempt_id,
        question_id=answer.question_id,
        answer=answer.student_answer,
        submitted_at=answer.submitted_at,
        evaluation_status=result.evaluation_status,
        progress=AttemptProgress(answered=result.answered, total=result.total),
        updated=result.updated,
    )


@router.get(
    "/{attempt_id}",
    response_model=AttemptResponse,
    responses={
        404: {"description": "Attempt not found"},
        503: {"description": "The attempt could not be updated"},
    },
)
@audit_log(
    AuditLogType.RESOURCE_ACCESS,
    "quiz_attempt.read",
    component="attempts",
    resource_type="quiz_attempt",
    resource_id="attempt_id",
    include=("attempt_id",),
    capture_output=False,
)
@require_permission(Permission.READ_OWN_DATA)
async def get_attempt(
    attempt_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    service: AttemptService = Depends(get_attempt_service),
) -> AttemptResponse:
    """Return one of the user's quiz attempts."""
    try:
        view = await service.get_attempt(current_user.id, attempt_id)
    except AttemptServiceError as exc:
        raise map_attempt_error(exc) from None
    return attempt_response(view)


@router.post(
    "/{attempt_id}/answers",
    response_model=AnswerSubmitResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        200: {"model": AnswerSubmitResponse, "description": "An earlier answer was replaced"},
        404: {"description": "Attempt or question not found"},
        409: {"description": "The attempt is over or the answer was already evaluated"},
        422: {"description": "The answer format is invalid"},
        503: {"description": "The answer could not be saved"},
    },
)
@require_permission(Permission.WRITE_OWN_DATA)
async def submit_answer(
    attempt_id: uuid.UUID,
    request: AnswerSubmitRequest,
    response: Response,
    current_user: User = Depends(get_current_user),
    service: AnswerService = Depends(get_answer_service),
) -> AnswerSubmitResponse:
    """Store an answer to one question of an in-progress attempt (Req 4.1)."""
    try:
        result = await service.submit_answer(
            current_user.id, attempt_id, request.question_id, request.answer
        )
    except AttemptServiceError as exc:
        record_event("answers_submitted", "failure")
        raise _map_answer_error(exc) from None
    record_event("answers_submitted", "updated" if result.updated else "created")
    if result.updated:
        response.status_code = status.HTTP_200_OK
    return _submit_response(result)

"""Conversational assistant endpoints (Req 7.1, 7.6).

Mounted under ``/api/assistant`` by ``backend.main``. All endpoints need a
bearer token; a user only ever sees and uses their own sessions (the
caller's id is passed to every service call, so another user's session id
gives 404).

``POST /api/assistant/sessions`` (201) body (optional; may be omitted)::

    {"topic_id": "<uuid>" | null}   # focus the session on one of the user's topics

returns ``SessionResponse``: ``id``, ``user_id``, ``topic_id``,
``started_at``, ``ended_at``, ``is_active``.

``GET /api/assistant/sessions?topic_id=&limit=&offset=`` (200):
``SessionListResponse`` ``{"sessions": [SessionResponse, ...]}``, newest
first. ``limit`` is 1..200 (default 50), ``offset`` >= 0.

``POST /api/assistant/sessions/{session_id}/messages`` (201) body::

    {"question": "What do ribosomes do?"}   # 1..2000 characters

The assistant answers from the user's own materials and stores the question
and the answer as one pair (Req 7.6). Returns ``AnswerResponse``:
``session_id``, ``question_message_id``, ``answer_message_id``,
``question``, ``answer``, ``citations`` (source sections, Req 7.3),
``confidence`` with its ``confidence_label`` (high/medium/low, Req 11.5),
``answer_available`` (False when the materials hold no
answer; ``answer`` then says so, it is not an error), ``invalid_citations``,
``asked_at``, ``answered_at``.

``GET /api/assistant/sessions/{session_id}/messages?limit=`` (200):
``MessageListResponse`` ``{"session_id": ..., "messages": [Message, ...]}``,
oldest first; with ``limit`` (>= 1) only the newest ``limit`` messages.
``Message``: ``id``, ``session_id``, ``role`` (user|assistant), ``content``,
``citations``, ``timestamp``, ``metadata``.

Request bodies reject unknown fields. Errors use
``{"detail": {"code": "...", "message": "..."}}``:

* 404 ``ASSISTANT_NOT_FOUND``: the session (or topic) does not exist or is
  not the user's.
* 409 ``SESSION_ENDED``: the session was ended and accepts no questions.
* 422 ``INVALID_ASSISTANT_REQUEST``: a blank question or other values
  rejected by the service. Schema errors (malformed UUIDs, unknown fields,
  out-of-range numbers, a too long question) give FastAPI's standard 422.
* 503 ``ASSISTANT_UNAVAILABLE``: retrieval, generation or the database
  failed (``Retry-After`` when a retry may help). Nothing is stored for a
  failed question.
"""

# No ``from __future__ import annotations``: see ``quizzes.py``.

import uuid
from datetime import datetime
from typing import Any, Optional, Union

from fastapi import APIRouter, Body, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.ai.assistant_service import (
    MAX_QUESTION_CHARS,
    MAX_SESSION_PAGE_SIZE,
    Assistant,
    AssistantAnswer,
    AssistantNotFoundError,
    AssistantServiceError,
    AssistantSessionEndedError,
    InvalidAssistantRequestError,
    MessageInfo,
    SessionInfo,
)
from backend.ai.explainability import confidence_level
from backend.api.dependencies import get_current_user, require_permission
from backend.core.logging import get_logger
from backend.core.metrics import record_event
from backend.core.permissions import Permission
from backend.core.sanitization import strip_control_chars
from backend.models.user import User
from backend.services.assistant_service import get_assistant

logger = get_logger(__name__)

router = APIRouter(prefix="/assistant", tags=["assistant"])

RETRY_AFTER_SECONDS = 30
DEFAULT_SESSION_PAGE_SIZE = 50

JsonObject = dict[str, Any]


# --------------------------------------------------------------------------- #
# Request models
# --------------------------------------------------------------------------- #


class SessionStartRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"topic_id": "7c9e6679-7425-40de-944b-e07fc1f90ae7"}]},
    )

    topic_id: Optional[uuid.UUID] = None


class MessageRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"question": "What do ribosomes do?"}]},
    )

    question: str = Field(..., min_length=1, max_length=MAX_QUESTION_CHARS)

    @field_validator("question")
    @classmethod
    def _clean_question(cls, value: str) -> str:
        # Control characters (NUL etc.) are removed. The text is not
        # HTML-escaped: it is sent to the model as typed and shown back to
        # the user only. Blank questions are rejected by the service.
        return strip_control_chars(value)


# --------------------------------------------------------------------------- #
# Response models
# --------------------------------------------------------------------------- #


class SessionResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "id": "5d1c0b7e-3a2f-4c8d-9e6b-1f4a7b2c8d90",
                    "user_id": "3f2b8c1e-5d4a-4b7e-9c1a-2e6f8d0a1b34",
                    "topic_id": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
                    "started_at": "2025-05-01T09:00:00Z",
                    "ended_at": None,
                    "is_active": True,
                }
            ]
        }
    )

    id: uuid.UUID
    user_id: uuid.UUID
    topic_id: Optional[uuid.UUID] = None
    started_at: Optional[datetime] = None
    ended_at: Optional[datetime] = None
    is_active: bool


class SessionListResponse(BaseModel):
    sessions: list[SessionResponse]


class Message(BaseModel):
    id: uuid.UUID
    session_id: uuid.UUID
    role: str
    content: str
    citations: list[JsonObject] = Field(default_factory=list)
    timestamp: Optional[datetime] = None
    metadata: JsonObject = Field(default_factory=dict)


class MessageListResponse(BaseModel):
    session_id: uuid.UUID
    messages: list[Message]


class AnswerResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "session_id": "5d1c0b7e-3a2f-4c8d-9e6b-1f4a7b2c8d90",
                    "question_message_id": "a1b2c3d4-0000-4000-8000-000000000001",
                    "answer_message_id": "a1b2c3d4-0000-4000-8000-000000000002",
                    "question": "What do ribosomes do?",
                    "answer": "Ribosomes build proteins from amino acids [1].",
                    "citations": [
                        {
                            "document_id": "c0ffee00-1111-4222-8333-444455556666",
                            "file_name": "cell-biology.pdf",
                            "chunk_index": 12,
                        }
                    ],
                    "confidence": 0.87,
                    "confidence_label": "high",
                    "answer_available": True,
                    "invalid_citations": [],
                    "asked_at": "2025-05-01T09:01:00Z",
                    "answered_at": "2025-05-01T09:01:03Z",
                }
            ]
        }
    )

    session_id: uuid.UUID
    question_message_id: uuid.UUID
    answer_message_id: uuid.UUID
    question: str
    answer: str
    citations: list[JsonObject]
    confidence: float
    # "high", "medium" or "low" (Req 11.5)
    confidence_label: Optional[str] = None
    answer_available: bool
    invalid_citations: list[int]
    asked_at: Optional[datetime] = None
    answered_at: Optional[datetime] = None


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _error(
    status_code: int, code: str, message: str, headers: Optional[dict[str, str]] = None
) -> HTTPException:
    return HTTPException(
        status_code=status_code, detail={"code": code, "message": message}, headers=headers
    )


def _map_error(exc: AssistantServiceError) -> HTTPException:
    if isinstance(exc, InvalidAssistantRequestError):
        return _error(
            status.HTTP_422_UNPROCESSABLE_ENTITY, "INVALID_ASSISTANT_REQUEST", exc.user_message
        )
    if isinstance(exc, AssistantNotFoundError):
        return _error(status.HTTP_404_NOT_FOUND, "ASSISTANT_NOT_FOUND", exc.user_message)
    if isinstance(exc, AssistantSessionEndedError):
        return _error(status.HTTP_409_CONFLICT, "SESSION_ENDED", exc.user_message)
    headers = {"Retry-After": str(RETRY_AFTER_SECONDS)} if exc.retryable else None
    return _error(
        status.HTTP_503_SERVICE_UNAVAILABLE, "ASSISTANT_UNAVAILABLE", exc.user_message, headers
    )


def _session_response(info: SessionInfo) -> SessionResponse:
    return SessionResponse(
        id=info.id, user_id=info.user_id, topic_id=info.topic_id,
        started_at=info.started_at, ended_at=info.ended_at, is_active=info.is_active,
    )


def _message(info: MessageInfo) -> Message:
    return Message(
        id=info.id, session_id=info.session_id, role=info.role, content=info.content,
        citations=[dict(c) for c in info.citations], timestamp=info.timestamp,
        metadata=dict(info.metadata),
    )


def _answer_response(result: AssistantAnswer) -> AnswerResponse:
    return AnswerResponse(
        session_id=result.session_id, question_message_id=result.question_message_id,
        answer_message_id=result.answer_message_id, question=result.question,
        answer=result.answer, citations=[dict(c) for c in result.citations],
        confidence=result.confidence, confidence_label=confidence_level(result.confidence),
        answer_available=result.answer_available,
        invalid_citations=list(result.invalid_citations),
        asked_at=result.asked_at, answered_at=result.answered_at,
    )


_ERROR_RESPONSES: dict[Union[int, str], dict[str, Any]] = {
    404: {"description": "The session or topic was not found"},
    409: {"description": "The session has ended"},
    422: {"description": "Invalid request"},
    503: {"description": "The assistant is temporarily unavailable"},
}


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #


@router.post("/sessions", response_model=SessionResponse, status_code=status.HTTP_201_CREATED,
             responses=_ERROR_RESPONSES)
@require_permission(Permission.WRITE_OWN_DATA)
async def start_session(
    request: Optional[SessionStartRequest] = Body(None),
    current_user: User = Depends(get_current_user),
    service: Assistant = Depends(get_assistant),
) -> SessionResponse:
    """Start a conversation, optionally focused on one topic (Req 7.1)."""
    # Read plain values up front: a failed call rolls back the shared
    # session, which expires ``current_user``.
    user_id = current_user.id
    topic_id = request.topic_id if request is not None else None
    try:
        info = await service.start_session(user_id, topic_id)
    except AssistantServiceError as exc:
        logger.info("Assistant session start failed for user %s: %s", user_id,
                    type(exc).__name__)
        raise _map_error(exc) from None
    return _session_response(info)


@router.get("/sessions", response_model=SessionListResponse, responses=_ERROR_RESPONSES)
@require_permission(Permission.READ_OWN_DATA)
async def list_sessions(
    topic_id: Optional[uuid.UUID] = Query(None),
    limit: int = Query(DEFAULT_SESSION_PAGE_SIZE, ge=1, le=MAX_SESSION_PAGE_SIZE),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_current_user),
    service: Assistant = Depends(get_assistant),
) -> SessionListResponse:
    """The user's sessions, newest first."""
    user_id = current_user.id
    try:
        sessions = await service.list_sessions(user_id, topic_id, limit=limit, offset=offset)
    except AssistantServiceError as exc:
        raise _map_error(exc) from None
    return SessionListResponse(sessions=[_session_response(s) for s in sessions])


@router.post("/sessions/{session_id}/messages", response_model=AnswerResponse,
             status_code=status.HTTP_201_CREATED, responses=_ERROR_RESPONSES)
@require_permission(Permission.WRITE_OWN_DATA)
async def send_message(
    session_id: uuid.UUID,
    request: MessageRequest,
    current_user: User = Depends(get_current_user),
    service: Assistant = Depends(get_assistant),
) -> AnswerResponse:
    """Ask a question; the answer and its citations are stored with it (Req 7.1, 7.6)."""
    user_id = current_user.id
    try:
        result = await service.ask_question(session_id, request.question, user_id)
    except AssistantServiceError as exc:
        logger.info("Assistant question failed for user %s: %s", user_id, type(exc).__name__)
        record_event("assistant_questions", "failure")
        raise _map_error(exc) from None
    record_event("assistant_questions", "success")
    return _answer_response(result)


@router.get("/sessions/{session_id}/messages", response_model=MessageListResponse,
            responses=_ERROR_RESPONSES)
@require_permission(Permission.READ_OWN_DATA)
async def get_history(
    session_id: uuid.UUID,
    limit: Optional[int] = Query(None, ge=1),
    current_user: User = Depends(get_current_user),
    service: Assistant = Depends(get_assistant),
) -> MessageListResponse:
    """The session's conversation history, oldest first (Req 7.6)."""
    user_id = current_user.id
    try:
        messages = await service.get_history(session_id, user_id, limit)
    except AssistantServiceError as exc:
        raise _map_error(exc) from None
    return MessageListResponse(session_id=session_id, messages=[_message(m) for m in messages])

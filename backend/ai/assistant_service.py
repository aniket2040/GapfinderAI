"""Assistant service (design: "Assistant Service", "3. RAG Engine Component").

``Assistant`` implements ``IAssistant`` on top of the conversational
assistant LangGraph workflow (``backend.ai.workflows.assistant_workflow``).
The graph is compiled on first use and reused. The workflow does not touch
the database; this service owns the conversation state.

Entry points:

* ``start_session(user_id, topic_id=None)``: creates and commits an
  ``AssistantSession``, optionally focused on one of the user's topics
  (retrieval is then limited to that topic). Returns a ``SessionInfo``.
* ``ask_question(session_id, question, user_id)``: loads the earlier
  messages of the session (the last ``history_limit``, oldest first), runs
  the workflow (retrieve, format history, generate, extract citations) and
  stores the question and the answer as two ``AssistantMessage`` rows in one
  commit (Req 7.6: query-response pairs). Returns an ``AssistantAnswer``.
  A failed run stores nothing, so the history never holds a question
  without its answer.
* ``get_history(session_id, user_id, limit=None)``: stored messages, oldest
  first, as ``MessageInfo`` values.
* ``list_sessions(user_id, topic_id=None, limit=50, offset=0)``: newest
  first.
* ``end_session(session_id, user_id)``: sets ``ended_at``. Asking in an
  ended session raises ``AssistantSessionEndedError``.

Answers (requirements):

* 7.1 / 7.2: the workflow retrieves from the user's materials and combines
  all relevant sources into one answer.
* 7.3: ``AssistantAnswer.citations`` (also stored in
  ``AssistantMessage.citations``) lists the cited source sections.
* 7.4: when the materials hold no answer the workflow's reply is the fixed
  "not available in your materials" text. ``answer_available`` is False,
  the model is not called when nothing was retrieved, and the stored answer
  message is marked in its metadata. It is a normal answer, not an error.
* 7.5: the assistant prompt asks for analogies and examples taken from the
  sources; the grounding rules keep them inside the uploaded materials.

Stored answer metadata: ``confidence``, ``answer_available``,
``invalid_citations``, ``retrieved_chunk_ids`` and ``topic_id``.

Timestamps are set by the service (``now`` is injectable). The answer is
always later than its question, so the history order is stable even though
both rows are committed together.

Transactions: ``ask_question`` and the session methods commit; a failed
write is rolled back. Retryable failures are rolled back before the retry,
because a failed query can leave the database transaction unusable. The
rollback expires objects the caller loaded on the same session.

Errors (``AssistantServiceError``, ``user_message`` is safe to show):

* ``InvalidAssistantRequestError``: malformed ids or an empty or too long
  question. Not retried.
* ``AssistantNotFoundError``: the session or topic does not exist or belongs
  to someone else. Not retried.
* ``AssistantSessionEndedError``: the session was ended. Not retried.
* ``AssistantUnavailableError``: retrieval or generation failed, the
  database failed or an unexpected exception occurred. Retried with
  exponential backoff (``sleep`` is injectable) when ``retryable``. A
  missing chat model is not retried.

Requirements: 7.1, 7.2, 7.3, 7.4, 7.5 (7.6 through the stored messages),
10.1 (LangGraph orchestration).
"""

from __future__ import annotations

import asyncio
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Optional, Union

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.ai.rag_engine import IRAGEngine
from backend.ai.workflows import assistant_workflow as wf
from backend.core.logging import get_logger
from backend.models.assistant import AssistantMessage, AssistantSession, MessageRole
from backend.models.audit import AuditLogType
from backend.models.topic import Topic
from backend.services.audit_service import audit_log

logger = get_logger(__name__)

IdLike = Union[str, uuid.UUID]

MAX_QUESTION_CHARS = 2_000
DEFAULT_HISTORY_LIMIT = 20
DEFAULT_SESSION_PAGE_SIZE = 50
MAX_SESSION_PAGE_SIZE = 200

MSG_INVALID_REQUEST = wf.MSG_INVALID_REQUEST
MSG_QUESTION_TOO_LONG = f"The question is too long (at most {MAX_QUESTION_CHARS} characters)."
MSG_SESSION_NOT_FOUND = "The assistant session was not found."
MSG_TOPIC_NOT_FOUND = "The topic was not found."
MSG_SESSION_ENDED = "This assistant session has ended. Start a new session to ask more questions."
MSG_INTERNAL = "The assistant failed due to an internal error. Please try again later."

# Workflow errors that may go away on retry
_RETRYABLE_WORKFLOW_ERRORS = frozenset({wf.MSG_RETRIEVAL_FAILED, wf.MSG_GENERATION_FAILED})


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class AssistantServiceError(Exception):
    """The assistant failed. ``user_message`` is safe to show."""

    def __init__(self, user_message: str, *, retryable: bool = False) -> None:
        super().__init__(user_message)
        self.user_message = user_message
        self.retryable = retryable


class InvalidAssistantRequestError(AssistantServiceError):
    """Malformed ids, or an empty or too long question."""


class AssistantNotFoundError(AssistantServiceError):
    """The session or topic does not exist or is not the user's."""


class AssistantSessionEndedError(AssistantServiceError):
    """The session was ended and accepts no more questions."""


class AssistantUnavailableError(AssistantServiceError):
    """Retrieval, generation or the database failed."""


# --------------------------------------------------------------------------- #
# Values
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SessionInfo:
    """An assistant session as plain values."""

    id: uuid.UUID
    user_id: uuid.UUID
    topic_id: Optional[uuid.UUID]
    started_at: Optional[datetime]
    ended_at: Optional[datetime]

    @property
    def is_active(self) -> bool:
        return self.ended_at is None


@dataclass(frozen=True)
class MessageInfo:
    """A stored message as plain values."""

    id: uuid.UUID
    session_id: uuid.UUID
    role: str
    content: str
    citations: list[dict[str, Any]]
    timestamp: Optional[datetime]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AssistantAnswer:
    """Outcome of ``ask_question``.

    ``answer_available`` is False when the materials hold no answer; the
    ``answer`` then says so (Req 7.4). ``citations`` are the dicts stored in
    the answer message (see ``citation_to_dict``).
    """

    session_id: uuid.UUID
    question_message_id: uuid.UUID
    answer_message_id: uuid.UUID
    question: str
    answer: str
    citations: list[dict[str, Any]]
    confidence: float
    answer_available: bool
    invalid_citations: list[int] = field(default_factory=list)
    asked_at: Optional[datetime] = None
    answered_at: Optional[datetime] = None


def _audit_answer_output(result: AssistantAnswer) -> dict[str, Any]:
    """What the audit trail keeps of an assistant answer (Req 11.1, 11.5, 11.6)."""
    return {
        "answer_message_id": result.answer_message_id,
        "question_message_id": result.question_message_id,
        "answer": result.answer,
        "answer_available": result.answer_available,
        "confidence": result.confidence,
        "citations": result.citations,
        "invalid_citations": result.invalid_citations,
    }


def session_info(row: AssistantSession) -> SessionInfo:
    return SessionInfo(
        id=row.id,
        user_id=row.user_id,
        topic_id=row.topic_id,
        started_at=row.started_at,
        ended_at=row.ended_at,
    )


def message_info(row: AssistantMessage) -> MessageInfo:
    role = row.role.value if isinstance(row.role, MessageRole) else str(row.role)
    return MessageInfo(
        id=row.id,
        session_id=row.session_id,
        role=role,
        content=row.content,
        citations=[dict(c) for c in (row.citations or [])],
        timestamp=row.timestamp,
        metadata=dict(row.metadata_ or {}),
    )


# --------------------------------------------------------------------------- #
# Interface
# --------------------------------------------------------------------------- #


class IAssistant(ABC):
    @abstractmethod
    async def start_session(
        self, user_id: str, topic_id: Optional[str] = None
    ) -> SessionInfo:
        """Start a conversation, optionally focused on one topic"""

    @abstractmethod
    async def ask_question(
        self, session_id: str, question: str, user_id: str
    ) -> AssistantAnswer:
        """Answer a question from the user's materials, with citations.

        Returns:
            AssistantAnswer with the answer text, citations, confidence and
            whether the materials contained an answer
        """

    @abstractmethod
    async def get_history(
        self, session_id: str, user_id: str, limit: Optional[int] = None
    ) -> list[MessageInfo]:
        """Messages of a session, oldest first"""

    @abstractmethod
    async def list_sessions(
        self, user_id: str, topic_id: Optional[str] = None
    ) -> list[SessionInfo]:
        """The user's sessions, newest first"""

    @abstractmethod
    async def end_session(self, session_id: str, user_id: str) -> SessionInfo:
        """End a session"""


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #


def _parse_id(value: IdLike) -> uuid.UUID:
    try:
        return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))
    except (ValueError, AttributeError, TypeError):
        raise InvalidAssistantRequestError(MSG_INVALID_REQUEST) from None


def _parse_question(question: Any) -> str:
    if not isinstance(question, str) or not question.strip():
        raise InvalidAssistantRequestError(MSG_INVALID_REQUEST)
    text = question.strip()
    if len(text) > MAX_QUESTION_CHARS:
        raise InvalidAssistantRequestError(MSG_QUESTION_TOO_LONG)
    return text


def _parse_limit(value: Optional[int], *, maximum: Optional[int] = None) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise InvalidAssistantRequestError(MSG_INVALID_REQUEST)
    return min(value, maximum) if maximum else value


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


# --------------------------------------------------------------------------- #
# Service
# --------------------------------------------------------------------------- #


class Assistant(IAssistant):
    """``IAssistant`` backed by the conversational assistant workflow."""

    def __init__(
        self,
        session: AsyncSession,
        rag_engine: IRAGEngine,
        *,
        top_k: int = wf.DEFAULT_TOP_K,
        history_limit: int = DEFAULT_HISTORY_LIMIT,
        max_history_messages: int = wf.DEFAULT_MAX_HISTORY_MESSAGES,
        max_message_chars: int = wf.DEFAULT_MAX_MESSAGE_CHARS,
        now: Callable[[], datetime] = _utc_now,
        max_attempts: int = 3,
        retry_base_delay: float = 0.5,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if history_limit < 1:
            raise ValueError("history_limit must be at least 1")
        self._session = session
        self._deps = wf.AssistantWorkflowDeps(
            rag_engine=rag_engine,
            top_k=top_k,
            max_history_messages=max_history_messages,
            max_message_chars=max_message_chars,
        )
        self._history_limit = history_limit
        self._now = now
        self._graph: Any = None
        self._max_attempts = max_attempts
        self._retry_base_delay = retry_base_delay
        self._sleep = sleep

    @property
    def session(self) -> AsyncSession:
        return self._session

    # Public API --------------------------------------------------------

    async def start_session(
        self, user_id: IdLike, topic_id: Optional[IdLike] = None
    ) -> SessionInfo:
        """Create a session, focused on ``topic_id`` when given.

        Raises:
            InvalidAssistantRequestError, AssistantNotFoundError (the topic
            is not the user's), AssistantUnavailableError.
        """
        uid = _parse_id(user_id)
        tid = _parse_id(topic_id) if topic_id is not None else None

        async def once() -> SessionInfo:
            if tid is not None:
                owner = await self._session.scalar(select(Topic.user_id).where(Topic.id == tid))
                if owner != uid:
                    raise AssistantNotFoundError(MSG_TOPIC_NOT_FOUND)
            row = AssistantSession(
                id=uuid.uuid4(), user_id=uid, topic_id=tid,
                started_at=self._now(), metadata_={},
            )
            self._session.add(row)
            await self._session.commit()
            return session_info(row)

        info = await self._with_retries(once, ref=str(uid))
        logger.info(
            "Assistant session started",
            extra={"user_id": str(uid), "session_id": str(info.id),
                   "topic_id": str(tid) if tid else None},
        )
        return info

    @audit_log(
        AuditLogType.ASSISTANT_RESPONSE,
        "assistant_answered",
        component="assistant",
        resource_type="assistant_session",
        resource_id="session_id",
        output=_audit_answer_output,
        confidence=lambda result: {"confidence": result.confidence},
    )
    async def ask_question(
        self, session_id: IdLike, question: str, user_id: IdLike
    ) -> AssistantAnswer:
        """Answer ``question`` in the session and store the question and answer.

        Raises:
            InvalidAssistantRequestError, AssistantNotFoundError,
            AssistantSessionEndedError, AssistantUnavailableError (retrieval
            or generation failed; nothing is stored).
        """
        sid, uid = _parse_id(session_id), _parse_id(user_id)
        text = _parse_question(question)

        async def run() -> tuple[dict[str, Any], Optional[uuid.UUID]]:
            row = await self._load_session(sid, uid)
            if row.ended_at is not None:
                raise AssistantSessionEndedError(MSG_SESSION_ENDED)
            state: wf.AssistantState = {
                "user_id": uid,
                "question": text,
                "conversation_history": await self._load_history(sid),
            }
            if row.topic_id is not None:
                state["topic_id"] = row.topic_id
            final = await self._workflow().ainvoke(dict(state))
            error = final.get("error")
            if error:
                raise self._classify(error)
            if not isinstance(final.get("answer"), str) or not final["answer"].strip():
                raise AssistantUnavailableError(wf.MSG_GENERATION_FAILED, retryable=True)
            return final, row.topic_id

        final, topic_id = await self._with_retries(run, ref=str(sid))

        async def save() -> AssistantAnswer:
            return await self._store_exchange(sid, text, final, topic_id)

        answer = await self._with_retries(save, ref=str(sid))
        logger.info(
            "Assistant answered",
            extra={"session_id": str(sid), "citations": len(answer.citations),
                   "answer_available": answer.answer_available},
        )
        return answer

    async def get_history(
        self, session_id: IdLike, user_id: IdLike, limit: Optional[int] = None
    ) -> list[MessageInfo]:
        """The session's messages, oldest first (the last ``limit`` if given).

        Raises:
            InvalidAssistantRequestError, AssistantNotFoundError,
            AssistantUnavailableError.
        """
        sid, uid = _parse_id(session_id), _parse_id(user_id)
        count = _parse_limit(limit)

        async def once() -> list[MessageInfo]:
            await self._load_session(sid, uid)
            return [message_info(m) for m in await self._fetch_messages(sid, count)]

        return await self._with_retries(once, ref=str(sid))

    async def list_sessions(
        self,
        user_id: IdLike,
        topic_id: Optional[IdLike] = None,
        limit: int = DEFAULT_SESSION_PAGE_SIZE,
        offset: int = 0,
    ) -> list[SessionInfo]:
        """The user's sessions, newest first.

        Raises:
            InvalidAssistantRequestError, AssistantUnavailableError.
        """
        uid = _parse_id(user_id)
        tid = _parse_id(topic_id) if topic_id is not None else None
        page = _parse_limit(limit, maximum=MAX_SESSION_PAGE_SIZE)
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise InvalidAssistantRequestError(MSG_INVALID_REQUEST)

        async def once() -> list[SessionInfo]:
            query = select(AssistantSession).where(AssistantSession.user_id == uid)
            if tid is not None:
                query = query.where(AssistantSession.topic_id == tid)
            rows = await self._session.scalars(
                query.order_by(AssistantSession.started_at.desc(), AssistantSession.id.desc())
                .limit(page).offset(offset)
            )
            return [session_info(r) for r in rows.all()]

        return await self._with_retries(once, ref=str(uid))

    async def end_session(self, session_id: IdLike, user_id: IdLike) -> SessionInfo:
        """Set ``ended_at`` (an ended session stays as it is).

        Raises:
            InvalidAssistantRequestError, AssistantNotFoundError,
            AssistantUnavailableError.
        """
        sid, uid = _parse_id(session_id), _parse_id(user_id)

        async def once() -> SessionInfo:
            row = await self._load_session(sid, uid)
            if row.ended_at is None:
                row.ended_at = self._now()
                await self._session.commit()
            return session_info(row)

        return await self._with_retries(once, ref=str(sid))

    # Internals ---------------------------------------------------------

    def _workflow(self) -> Any:
        if self._graph is None:
            self._graph = wf.build_assistant_workflow(self._deps)
        return self._graph

    @staticmethod
    def _classify(error: str) -> AssistantServiceError:
        """Map a workflow ``error`` to a service error."""
        if error == wf.MSG_INVALID_REQUEST:
            return InvalidAssistantRequestError(error)
        return AssistantUnavailableError(error, retryable=error in _RETRYABLE_WORKFLOW_ERRORS)

    async def _load_session(self, session_id: uuid.UUID, user_id: uuid.UUID) -> AssistantSession:
        row = await self._session.get(AssistantSession, session_id)
        if row is None or row.user_id != user_id:
            raise AssistantNotFoundError(MSG_SESSION_NOT_FOUND)
        return row

    async def _fetch_messages(
        self, session_id: uuid.UUID, limit: Optional[int]
    ) -> list[AssistantMessage]:
        """Messages oldest first; with ``limit`` the newest ``limit`` of them."""
        query = select(AssistantMessage).where(AssistantMessage.session_id == session_id)
        if limit is None:
            rows = await self._session.scalars(
                query.order_by(AssistantMessage.timestamp, AssistantMessage.id)
            )
            return list(rows.all())
        rows = await self._session.scalars(
            query.order_by(AssistantMessage.timestamp.desc(), AssistantMessage.id.desc())
            .limit(limit)
        )
        return list(reversed(rows.all()))

    async def _load_history(self, session_id: uuid.UUID) -> list[dict[str, str]]:
        """Earlier messages as the workflow's ``role``/``content`` dicts."""
        messages = await self._fetch_messages(session_id, self._history_limit)
        return [
            {"role": m.role.value if isinstance(m.role, MessageRole) else str(m.role),
             "content": m.content}
            for m in messages
        ]

    async def _store_exchange(
        self,
        session_id: uuid.UUID,
        question: str,
        final: dict[str, Any],
        topic_id: Optional[uuid.UUID],
    ) -> AssistantAnswer:
        """Store the question and the answer in one commit."""
        asked_at = self._now()
        # The answer must sort after its question
        answered_at = max(self._now(), asked_at + timedelta(microseconds=1))
        citations = [dict(c) for c in (final.get("citations") or [])]
        invalid = [int(n) for n in (final.get("invalid_citations") or [])]
        available = bool(final.get("answer_available", True))
        confidence = float(final.get("confidence") or 0.0)
        question_row = AssistantMessage(
            id=uuid.uuid4(), session_id=session_id, role=MessageRole.USER,
            content=question, citations=None, timestamp=asked_at, metadata_={},
        )
        answer_row = AssistantMessage(
            id=uuid.uuid4(), session_id=session_id, role=MessageRole.ASSISTANT,
            content=final["answer"], citations=citations, timestamp=answered_at,
            metadata_={
                "confidence": confidence,
                "answer_available": available,
                "invalid_citations": invalid,
                "retrieved_chunk_ids": [
                    str(c.chunk_id) for c in (final.get("retrieved_chunks") or [])
                ],
                "topic_id": str(topic_id) if topic_id is not None else None,
            },
        )
        self._session.add_all([question_row, answer_row])
        await self._session.commit()
        return AssistantAnswer(
            session_id=session_id,
            question_message_id=question_row.id,
            answer_message_id=answer_row.id,
            question=question,
            answer=final["answer"],
            citations=citations,
            confidence=confidence,
            answer_available=available,
            invalid_citations=invalid,
            asked_at=asked_at,
            answered_at=answered_at,
        )

    async def _with_retries(self, fn: Callable[[], Awaitable[Any]], *, ref: str) -> Any:
        """Run ``fn``; retry retryable and unexpected failures with backoff.

        Retryable failures and unexpected exceptions are rolled back first.
        Non-retryable service errors (validation, not found, ended session)
        are raised at once without a rollback.
        """
        for number in range(1, self._max_attempts + 1):
            last = number == self._max_attempts
            try:
                return await fn()
            except AssistantServiceError as exc:
                if not exc.retryable or last:
                    if exc.retryable:
                        await self._safe_rollback()
                    raise
                await self._safe_rollback()
                logger.warning(
                    "Assistant failed (attempt %d/%d): %s",
                    number, self._max_attempts, exc.user_message, extra={"ref": ref},
                )
            except Exception:
                await self._safe_rollback()
                logger.exception(
                    "Assistant raised (attempt %d/%d)",
                    number, self._max_attempts, extra={"ref": ref},
                )
                if last:
                    raise AssistantUnavailableError(MSG_INTERNAL, retryable=True) from None
            await self._sleep(self._retry_base_delay * 2 ** (number - 1))
        raise AssertionError("unreachable")  # pragma: no cover

    async def _safe_rollback(self) -> None:
        try:
            await self._session.rollback()
        except Exception:  # pragma: no cover - nothing more to do
            logger.exception("Rollback after a failed assistant call failed")


# --------------------------------------------------------------------------- #
# Wiring
# --------------------------------------------------------------------------- #


def build_assistant(session: AsyncSession, **kwargs: Any) -> Assistant:
    """An ``Assistant`` on ``session`` with the app's models.

    Uses the process-wide chat model and re-ranker of ``quiz_service``.
    ``kwargs`` go to ``Assistant``.

    Raises:
        AssistantUnavailableError: the embedding model or vector store is
            misconfigured.
    """
    # Imported here to keep this module importable without the API stack
    from backend.ai.rag_engine import RAGEngine
    from backend.core.config import settings
    from backend.infrastructure.embeddings import EmbeddingError, get_embedding_model
    from backend.infrastructure.vector_store import VectorStoreError, get_vector_store
    from backend.services.quiz_service import _shared_chat_model, _shared_reranker

    try:
        embedding_model = get_embedding_model(settings)
        vector_store = get_vector_store(session)
    except (EmbeddingError, VectorStoreError):
        logger.exception("Assistant dependencies are misconfigured")
        raise AssistantUnavailableError(
            "The assistant is not available right now. Please try again later."
        ) from None
    rag_engine = RAGEngine(
        embedding_model,
        vector_store,
        session=session,
        reranker=_shared_reranker(),
        rerank_candidate_multiplier=settings.RERANK_CANDIDATE_MULTIPLIER,
        max_context_tokens=settings.RAG_MAX_CONTEXT_TOKENS,
        llm=_shared_chat_model(),
    )
    return Assistant(session, rag_engine, **kwargs)


__all__ = [
    "Assistant", "AssistantAnswer", "AssistantNotFoundError", "AssistantServiceError",
    "AssistantSessionEndedError", "AssistantUnavailableError", "IAssistant",
    "InvalidAssistantRequestError", "MessageInfo", "SessionInfo", "build_assistant",
]

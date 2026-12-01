"""Submission, status tracking and cancellation of Celery tasks (Req 1.2).

``TaskService`` is the one place the API (and other services that want to run
work asynchronously) go through:

* ``submit`` sends a task by name and records which user owns it.
* ``get_status`` returns a user-safe ``TaskStatusView``.
* ``cancel`` revokes a task (terminating it when it is running).

Ownership
---------
Celery task ids are not tied to users, so ``submit`` writes a record
``task:owner:<task_id>`` ``{"user_id", "task_name", "created_at",
"cancelled"}`` to Redis *before* the task is sent, with the same TTL as the
Celery results (``CELERY_RESULT_EXPIRES_SECONDS``). Status and cancel
requests read this record first. A task with no record (unknown id, belongs
to another user, or expired) raises ``TaskNotFoundError``, which the API
turns into 404, so ids cannot be probed. Only tasks submitted through
``TaskService.submit`` can be queried; tasks sent in any other way have no
owner and stay invisible.

The record also holds a ``cancelled`` flag. A task that is revoked before a
worker picks it up keeps the state ``PENDING`` in the result backend, so the
flag is what makes the status show ``revoked`` immediately.

Testing
-------
Both backing systems sit behind small interfaces:

* ``TaskOwnershipStore`` (``RedisTaskOwnershipStore`` /
  ``InMemoryTaskOwnershipStore``)
* ``TaskBackend`` (``CeleryTaskBackend`` / ``InMemoryTaskBackend``)

``get_task_service`` is a FastAPI dependency, so tests can use
``app.dependency_overrides[get_task_service] = lambda: TaskService(
InMemoryTaskOwnershipStore(), InMemoryTaskBackend())`` and need no Redis.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping, Optional, Sequence

from redis import asyncio as redis_asyncio
from redis.exceptions import RedisError

from backend.core.config import settings
from backend.core.logging import get_logger

logger = get_logger(__name__)

OWNER_KEY_PREFIX = "task:owner:"
# Signal sent to the pool child that runs a cancelled task. Right for the
# default prefork pool. The solo and threads pools cannot terminate a running
# task; for them the task finishes and only queued tasks are dropped.
REVOKE_SIGNAL = "SIGTERM"
MAX_ERROR_MESSAGE_LENGTH = 500
GENERIC_FAILURE_MESSAGE = "The task failed. Please try again later."
TIMEOUT_FAILURE_MESSAGE = "The task took too long and was stopped."
UNAVAILABLE_FAILURE_MESSAGE = "A required service was unavailable. Please try again later."
CANCELLED_MESSAGE = "The task was cancelled."


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class TaskServiceError(Exception):
    """Base class. ``user_message`` is safe to show to users."""

    user_message = "Task tracking is temporarily unavailable. Please try again."
    retryable = True

    def __init__(self, message: Optional[str] = None) -> None:
        super().__init__(message or self.user_message)


class TaskNotFoundError(TaskServiceError):
    """No such task for this user (unknown, someone else's, or expired)."""

    user_message = "Task not found."
    retryable = False


class TaskDispatchError(TaskServiceError):
    """The task could not be queued."""

    user_message = "The task could not be started. Please try again later."


class TaskStoreError(TaskServiceError):
    """The ownership store (Redis) is unavailable."""


class TaskBackendError(TaskServiceError):
    """The Celery broker or result backend is unavailable."""


# --------------------------------------------------------------------------- #
# Value types
# --------------------------------------------------------------------------- #


class TaskState(str, Enum):
    PENDING = "pending"
    STARTED = "started"
    PROGRESS = "progress"
    RETRY = "retry"
    SUCCESS = "success"
    FAILURE = "failure"
    REVOKED = "revoked"


_STATE_MAP: Mapping[str, TaskState] = {
    "PENDING": TaskState.PENDING,
    "RECEIVED": TaskState.PENDING,
    "STARTED": TaskState.STARTED,
    "PROGRESS": TaskState.PROGRESS,
    "RETRY": TaskState.RETRY,
    "SUCCESS": TaskState.SUCCESS,
    "FAILURE": TaskState.FAILURE,
    "REJECTED": TaskState.FAILURE,
    "IGNORED": TaskState.FAILURE,
    "REVOKED": TaskState.REVOKED,
}

FINISHED_STATES = frozenset({TaskState.SUCCESS, TaskState.FAILURE, TaskState.REVOKED})

# Failures whose message was written for users (see backend.workers.tasks).
_SAFE_ERROR_TYPES = frozenset({"TaskFailedError", "TransientTaskError"})
_TIMEOUT_ERROR_TYPES = frozenset({"SoftTimeLimitExceeded", "TimeLimitExceeded"})
_UNAVAILABLE_ERROR_TYPES = frozenset({"ConnectionError", "TimeoutError"})


@dataclass(frozen=True)
class TaskProgress:
    percent: int
    step: Optional[str] = None
    message: Optional[str] = None


@dataclass(frozen=True)
class TaskSnapshot:
    """Raw task state from the result backend.

    ``state`` is the Celery state name. ``meta`` is the ``PROGRESS`` meta,
    ``result`` the return value of a successful task, ``error_type`` and
    ``error_message`` describe the exception of a failed task. None of the
    error fields are shown to users as they are.
    """

    state: str
    meta: Optional[Mapping[str, Any]] = None
    result: Any = None
    error_type: Optional[str] = None
    error_message: Optional[str] = None


@dataclass(frozen=True)
class TaskStatusView:
    """User-safe status of one task."""

    task_id: str
    task_name: Optional[str]
    state: TaskState
    progress: Optional[TaskProgress] = None
    result: Any = None
    error: Optional[str] = None
    cancelled: bool = False

    @property
    def ready(self) -> bool:
        return self.state in FINISHED_STATES


@dataclass(frozen=True)
class SubmittedTask:
    task_id: str
    task_name: str


@dataclass(frozen=True)
class CancelResult:
    """Outcome of a cancel request.

    ``cancelled`` is True when the task is now (or already was) revoked and
    False when it had already finished, so there was nothing to cancel.
    """

    status: TaskStatusView
    cancelled: bool


@dataclass
class OwnerRecord:
    user_id: str
    task_name: str
    created_at: str
    cancelled: bool = False

    def dumps(self) -> str:
        return json.dumps(self.__dict__)

    @classmethod
    def loads(cls, raw: str) -> Optional["OwnerRecord"]:
        try:
            data = json.loads(raw)
            return cls(
                user_id=str(data["user_id"]),
                task_name=str(data.get("task_name", "")),
                created_at=str(data.get("created_at", "")),
                cancelled=bool(data.get("cancelled", False)),
            )
        except (ValueError, KeyError, TypeError, AttributeError):
            return None


# --------------------------------------------------------------------------- #
# Ownership store
# --------------------------------------------------------------------------- #


class TaskOwnershipStore(ABC):
    """Maps task ids to their owner for the lifetime of the task result."""

    @abstractmethod
    async def record(self, task_id: str, record: OwnerRecord, ttl_seconds: int) -> None:
        """Store the record. Raises ``TaskStoreError`` if unavailable."""

    @abstractmethod
    async def get(self, task_id: str) -> Optional[OwnerRecord]:
        """Return the record, or None if unknown or expired."""

    @abstractmethod
    async def mark_cancelled(self, task_id: str) -> None:
        """Set the ``cancelled`` flag, keeping the remaining TTL."""

    @abstractmethod
    async def delete(self, task_id: str) -> None:
        """Remove the record (used when dispatch fails)."""

    async def close(self) -> None:  # pragma: no cover - default no-op
        """Release resources."""


class InMemoryTaskOwnershipStore(TaskOwnershipStore):
    """Process-local store for tests and runs without Redis."""

    def __init__(self) -> None:
        self._records: dict[str, tuple[OwnerRecord, float]] = {}

    def _live(self, task_id: str) -> Optional[OwnerRecord]:
        entry = self._records.get(task_id)
        if entry is None:
            return None
        record, expires_at = entry
        if expires_at <= time.monotonic():
            del self._records[task_id]
            return None
        return record

    async def record(self, task_id: str, record: OwnerRecord, ttl_seconds: int) -> None:
        self._records[task_id] = (record, time.monotonic() + ttl_seconds)

    async def get(self, task_id: str) -> Optional[OwnerRecord]:
        return self._live(task_id)

    async def mark_cancelled(self, task_id: str) -> None:
        record = self._live(task_id)
        if record is not None:
            record.cancelled = True

    async def delete(self, task_id: str) -> None:
        self._records.pop(task_id, None)


class RedisTaskOwnershipStore(TaskOwnershipStore):
    """Redis store; records expire with the task results."""

    def __init__(self, client: Any, key_prefix: str = OWNER_KEY_PREFIX) -> None:
        self._client = client
        self._prefix = key_prefix

    @classmethod
    def from_url(cls, url: str) -> "RedisTaskOwnershipStore":
        return cls(redis_asyncio.from_url(url, decode_responses=True))

    def _key(self, task_id: str) -> str:
        return f"{self._prefix}{task_id}"

    async def record(self, task_id: str, record: OwnerRecord, ttl_seconds: int) -> None:
        try:
            await self._client.set(self._key(task_id), record.dumps(), ex=ttl_seconds)
        except RedisError as exc:
            raise TaskStoreError() from exc

    async def get(self, task_id: str) -> Optional[OwnerRecord]:
        try:
            raw = await self._client.get(self._key(task_id))
        except RedisError as exc:
            raise TaskStoreError() from exc
        return OwnerRecord.loads(raw) if raw else None

    async def mark_cancelled(self, task_id: str) -> None:
        record = await self.get(task_id)
        if record is None:
            return
        record.cancelled = True
        try:
            # xx: do not resurrect an expired record; keepttl: keep the expiry.
            await self._client.set(self._key(task_id), record.dumps(), xx=True, keepttl=True)
        except RedisError as exc:
            raise TaskStoreError() from exc

    async def delete(self, task_id: str) -> None:
        try:
            await self._client.delete(self._key(task_id))
        except RedisError as exc:
            raise TaskStoreError() from exc

    async def close(self) -> None:
        try:
            await self._client.aclose()
        except AttributeError:  # older redis-py
            await self._client.close()


# --------------------------------------------------------------------------- #
# Celery access
# --------------------------------------------------------------------------- #


class TaskBackend(ABC):
    """The parts of Celery the service needs."""

    @abstractmethod
    async def send(
        self, task_name: str, args: Sequence[Any], kwargs: Mapping[str, Any], task_id: str
    ) -> None:
        """Queue the task. Raises ``TaskBackendError`` on failure."""

    @abstractmethod
    async def get_snapshot(self, task_id: str) -> TaskSnapshot:
        """Current state from the result backend (``PENDING`` if nothing stored)."""

    @abstractmethod
    async def revoke(self, task_id: str, terminate: bool) -> None:
        """Revoke the task; also stop it when ``terminate`` and it is running."""


class CeleryTaskBackend(TaskBackend):
    """Real Celery. Its calls block, so they run in a worker thread."""

    def __init__(self, app: Any = None, signal: str = REVOKE_SIGNAL) -> None:
        self._app = app
        self._signal = signal

    @property
    def app(self) -> Any:
        if self._app is None:
            from backend.workers.celery_app import celery_app

            self._app = celery_app
        return self._app

    async def send(
        self, task_name: str, args: Sequence[Any], kwargs: Mapping[str, Any], task_id: str
    ) -> None:
        def _send() -> None:
            self.app.send_task(task_name, args=list(args), kwargs=dict(kwargs), task_id=task_id)

        try:
            await asyncio.to_thread(_send)
        except Exception as exc:
            logger.error("Could not send task %s: %s", task_name, type(exc).__name__)
            raise TaskDispatchError() from exc

    async def get_snapshot(self, task_id: str) -> TaskSnapshot:
        try:
            meta = await asyncio.to_thread(self.app.backend.get_task_meta, task_id)
        except Exception as exc:
            logger.error("Could not read task %s: %s", task_id, type(exc).__name__)
            raise TaskBackendError() from exc
        state = str(meta.get("status", "PENDING"))
        payload = meta.get("result")
        if state in ("FAILURE", "REJECTED", "IGNORED") or isinstance(payload, BaseException):
            error_type = type(payload).__name__ if payload is not None else None
            return TaskSnapshot(
                state=state, error_type=error_type,
                error_message=str(payload) if payload is not None else None,
            )
        if state == "SUCCESS":
            return TaskSnapshot(state=state, result=payload)
        return TaskSnapshot(state=state, meta=payload if isinstance(payload, dict) else None)

    async def revoke(self, task_id: str, terminate: bool) -> None:
        def _revoke() -> None:
            self.app.control.revoke(task_id, terminate=terminate, signal=self._signal)

        try:
            await asyncio.to_thread(_revoke)
        except Exception as exc:
            logger.error("Could not revoke task %s: %s", task_id, type(exc).__name__)
            raise TaskBackendError() from exc


@dataclass
class InMemoryTaskBackend(TaskBackend):
    """Records sent and revoked tasks; states are set by the test.

    ``snapshots`` maps task ids to ``TaskSnapshot``; ids without an entry are
    ``PENDING``. Set ``fail_send`` / ``fail_revoke`` / ``fail_read`` to raise
    the matching error.
    """

    snapshots: dict[str, TaskSnapshot] = field(default_factory=dict)
    sent: list[dict[str, Any]] = field(default_factory=list)
    revoked: list[tuple[str, bool]] = field(default_factory=list)
    fail_send: bool = False
    fail_revoke: bool = False
    fail_read: bool = False

    async def send(
        self, task_name: str, args: Sequence[Any], kwargs: Mapping[str, Any], task_id: str
    ) -> None:
        if self.fail_send:
            raise TaskDispatchError()
        self.sent.append(
            {"task_name": task_name, "args": list(args), "kwargs": dict(kwargs), "task_id": task_id}
        )

    async def get_snapshot(self, task_id: str) -> TaskSnapshot:
        if self.fail_read:
            raise TaskBackendError()
        return self.snapshots.get(task_id, TaskSnapshot(state="PENDING"))

    async def revoke(self, task_id: str, terminate: bool) -> None:
        if self.fail_revoke:
            raise TaskBackendError()
        self.revoked.append((task_id, terminate))


# --------------------------------------------------------------------------- #
# Service
# --------------------------------------------------------------------------- #


def _normalize_task_id(task_id: str) -> Optional[str]:
    """Canonical id for tasks created here (uuid4 strings), else None."""
    try:
        return str(uuid.UUID(str(task_id)))
    except (ValueError, AttributeError, TypeError):
        return None


def _progress_from_meta(meta: Optional[Mapping[str, Any]]) -> Optional[TaskProgress]:
    if not isinstance(meta, Mapping):
        return None
    try:
        percent = max(0, min(100, int(meta.get("percent", 0))))
    except (TypeError, ValueError):
        percent = 0
    step = meta.get("step")
    message = meta.get("message")
    return TaskProgress(
        percent=percent,
        step=str(step) if step is not None else None,
        message=str(message) if message is not None else None,
    )


def safe_error_message(error_type: Optional[str], error_message: Optional[str]) -> str:
    """User-safe text for a failed task; never the raw exception."""
    if error_type in _SAFE_ERROR_TYPES and error_message:
        return error_message[:MAX_ERROR_MESSAGE_LENGTH]
    if error_type in _TIMEOUT_ERROR_TYPES:
        return TIMEOUT_FAILURE_MESSAGE
    if error_type in _UNAVAILABLE_ERROR_TYPES:
        return UNAVAILABLE_FAILURE_MESSAGE
    return GENERIC_FAILURE_MESSAGE


class TaskService:
    """Submit, inspect and cancel tasks on behalf of users."""

    def __init__(
        self,
        ownership: TaskOwnershipStore,
        backend: TaskBackend,
        ttl_seconds: Optional[int] = None,
    ) -> None:
        self._ownership = ownership
        self._backend = backend
        self._ttl = ttl_seconds or settings.CELERY_RESULT_EXPIRES_SECONDS

    async def submit(
        self,
        task_name: str,
        user_id: Any,
        *,
        args: Sequence[Any] = (),
        kwargs: Optional[Mapping[str, Any]] = None,
    ) -> SubmittedTask:
        """Queue ``task_name`` and record ``user_id`` as its owner.

        ``task_name`` is one of the ``TASK_*`` constants of
        ``backend.workers.tasks``. Arguments must be JSON-safe.

        Raises:
            TaskDispatchError: the task could not be queued.
            TaskStoreError: the owner could not be recorded.
        """
        task_id = str(uuid.uuid4())
        record = OwnerRecord(
            user_id=str(user_id),
            task_name=task_name,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        # Record first: a task can finish before the record would be written.
        await self._ownership.record(task_id, record, self._ttl)
        try:
            await self._backend.send(task_name, args, kwargs or {}, task_id)
        except Exception:
            try:
                await self._ownership.delete(task_id)
            except TaskServiceError:
                logger.warning("Could not remove owner record of task %s", task_id)
            raise
        logger.info(
            "Submitted task %s [%s]", task_name, task_id, extra={"user_id": str(user_id)}
        )
        return SubmittedTask(task_id=task_id, task_name=task_name)

    async def get_status(self, task_id: str, user_id: Any) -> TaskStatusView:
        """Status of one of the user's tasks.

        Raises:
            TaskNotFoundError: unknown, expired or not owned by ``user_id``.
        """
        task_id, record = await self._owned(task_id, user_id)
        snapshot = await self._backend.get_snapshot(task_id)
        return self._view(task_id, record, snapshot)

    async def cancel(self, task_id: str, user_id: Any) -> CancelResult:
        """Cancel one of the user's tasks.

        Queued tasks are dropped; running tasks are terminated (the revoke
        is always sent with ``terminate=True``). A finished
        task is left alone (``cancelled`` False in the result). Cancelling
        twice is harmless.

        Raises:
            TaskNotFoundError: unknown, expired or not owned by ``user_id``.
            TaskBackendError: the revoke request could not be sent.
        """
        task_id, record = await self._owned(task_id, user_id)
        snapshot = await self._backend.get_snapshot(task_id)
        view = self._view(task_id, record, snapshot)
        if view.state is TaskState.REVOKED:
            return CancelResult(status=view, cancelled=True)
        if view.ready:
            return CancelResult(status=view, cancelled=False)

        # Always terminate: a task shown as PENDING may have been picked up
        # since the snapshot, and terminating one that is not running is
        # harmless.
        await self._backend.revoke(task_id, terminate=True)
        await self._ownership.mark_cancelled(task_id)
        record.cancelled = True
        logger.info(
            "Cancelled task %s [%s]", record.task_name, task_id, extra={"user_id": str(user_id)}
        )
        return CancelResult(status=self._view(task_id, record, snapshot), cancelled=True)

    # -- helpers ----------------------------------------------------------- #

    async def _owned(self, task_id: str, user_id: Any) -> tuple[str, OwnerRecord]:
        normalized = _normalize_task_id(task_id)
        if normalized is None:
            raise TaskNotFoundError()
        record = await self._ownership.get(normalized)
        if record is None or record.user_id != str(user_id):
            raise TaskNotFoundError()
        return normalized, record

    @staticmethod
    def _view(task_id: str, record: OwnerRecord, snapshot: TaskSnapshot) -> TaskStatusView:
        state = _STATE_MAP.get(snapshot.state.upper(), TaskState.PENDING)
        # A cancel request wins over states the task has not left behind yet.
        if record.cancelled and state not in (TaskState.SUCCESS, TaskState.FAILURE):
            state = TaskState.REVOKED

        progress: Optional[TaskProgress] = None
        result: Any = None
        error: Optional[str] = None
        if state is TaskState.PROGRESS:
            progress = _progress_from_meta(snapshot.meta)
        elif state is TaskState.SUCCESS:
            progress = TaskProgress(percent=100)
            result = snapshot.result
        elif state is TaskState.FAILURE:
            error = safe_error_message(snapshot.error_type, snapshot.error_message)
        elif state is TaskState.REVOKED:
            error = CANCELLED_MESSAGE
        elif state in (TaskState.PENDING, TaskState.STARTED):
            progress = TaskProgress(percent=0)

        return TaskStatusView(
            task_id=task_id,
            task_name=record.task_name or None,
            state=state,
            progress=progress,
            result=result,
            error=error,
            cancelled=state is TaskState.REVOKED,
        )


# --------------------------------------------------------------------------- #
# Process-wide instance (FastAPI dependency)
# --------------------------------------------------------------------------- #

_service: Optional[TaskService] = None


def get_task_service() -> TaskService:
    """Return the process-wide service (FastAPI dependency; override in tests)."""
    global _service
    if _service is None:
        _service = TaskService(
            RedisTaskOwnershipStore.from_url(settings.REDIS_URL), CeleryTaskBackend()
        )
    return _service


async def close_task_service() -> None:
    """Close the process-wide service's Redis connection, if one was created."""
    global _service
    if _service is not None:
        await _service._ownership.close()
        _service = None

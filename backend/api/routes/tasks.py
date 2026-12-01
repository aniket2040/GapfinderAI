"""Background task status and cancellation endpoints (Req 1.2).

Mounted under ``/api/tasks`` by ``backend.main``. All endpoints need a bearer
token. A user only sees and cancels tasks they started: the owner of every
task is recorded when it is submitted (``TaskService.submit``), and an
unknown, expired or foreign task id gives the same 404 ``TASK_NOT_FOUND``, so
ids cannot be probed.

``GET /api/tasks/{task_id}`` (200): ``TaskStatusResponse``::

    {
      "task_id": "<uuid>",
      "task_name": "gapfinder.quiz.generate_quiz" | null,
      "state": "pending|started|progress|retry|success|failure|revoked",
      "ready": false,                  # true for success, failure, revoked
      "progress": {"percent": 40, "step": "...", "message": "..." } | null,
      "result": {...} | null,          # the task's JSON result, on success
      "error": "..." | null,           # user-safe text, on failure or cancel
      "cancelled": false
    }

``progress`` is set while the task is pending/started (0 %), running
(reported values) and after success (100 %). ``error`` never contains
exception types, stack traces or other internals: it is the message of the
task's own user-facing errors, or a generic text.

``POST /api/tasks/{task_id}/cancel`` (200): ``TaskCancelResponse``
``{"cancelled": bool, "status": TaskStatusResponse}``. Queued tasks are
dropped and running tasks are terminated. ``cancelled`` is false when the
task had already finished. Cancelling twice is harmless.

Errors use ``{"detail": {"code": "...", "message": "..."}}``:

* 404 ``TASK_NOT_FOUND``
* 503 ``TASK_SERVICE_UNAVAILABLE``: Redis or the Celery broker is down
  (``Retry-After`` is set).
"""

# No ``from __future__ import annotations``: see ``quizzes.py``.

from typing import Any, Optional, Union

from fastapi import APIRouter, Depends, HTTPException, Path, status
from pydantic import BaseModel, ConfigDict

from backend.api.dependencies import get_current_user, require_permission
from backend.core.logging import get_logger
from backend.core.permissions import Permission
from backend.models.user import User
from backend.services.task_service import (
    TaskNotFoundError,
    TaskService,
    TaskServiceError,
    TaskState,
    TaskStatusView,
    get_task_service,
)

logger = get_logger(__name__)

router = APIRouter(prefix="/tasks", tags=["tasks"])

RETRY_AFTER_SECONDS = 10


# --------------------------------------------------------------------------- #
# Response models
# --------------------------------------------------------------------------- #


class TaskProgressResponse(BaseModel):
    percent: int
    step: Optional[str] = None
    message: Optional[str] = None


class TaskStatusResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "task_id": "9a8b7c6d-5e4f-4a3b-8c2d-1e0f9a8b7c6d",
                    "task_name": "gapfinder.document.process_document",
                    "state": "progress",
                    "ready": False,
                    "progress": {"percent": 40, "step": "embedding", "message": None},
                    "result": None,
                    "error": None,
                    "cancelled": False,
                }
            ]
        }
    )

    task_id: str
    task_name: Optional[str] = None
    state: TaskState
    ready: bool
    progress: Optional[TaskProgressResponse] = None
    result: Optional[Any] = None
    error: Optional[str] = None
    cancelled: bool = False


class TaskCancelResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "cancelled": True,
                    "status": {
                        "task_id": "9a8b7c6d-5e4f-4a3b-8c2d-1e0f9a8b7c6d",
                        "task_name": "gapfinder.document.process_document",
                        "state": "revoked",
                        "ready": True,
                        "progress": None,
                        "result": None,
                        "error": None,
                        "cancelled": True,
                    },
                }
            ]
        }
    )

    cancelled: bool
    status: TaskStatusResponse


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _error(
    status_code: int, code: str, message: str, headers: Optional[dict[str, str]] = None
) -> HTTPException:
    return HTTPException(
        status_code=status_code, detail={"code": code, "message": message}, headers=headers
    )


def _map_error(exc: TaskServiceError) -> HTTPException:
    if isinstance(exc, TaskNotFoundError):
        return _error(status.HTTP_404_NOT_FOUND, "TASK_NOT_FOUND", exc.user_message)
    headers = {"Retry-After": str(RETRY_AFTER_SECONDS)} if exc.retryable else None
    return _error(
        status.HTTP_503_SERVICE_UNAVAILABLE, "TASK_SERVICE_UNAVAILABLE", exc.user_message,
        headers,
    )


def _status_response(view: TaskStatusView) -> TaskStatusResponse:
    progress = None
    if view.progress is not None:
        progress = TaskProgressResponse(
            percent=view.progress.percent, step=view.progress.step,
            message=view.progress.message,
        )
    return TaskStatusResponse(
        task_id=view.task_id, task_name=view.task_name, state=view.state, ready=view.ready,
        progress=progress, result=view.result, error=view.error, cancelled=view.cancelled,
    )


_ERROR_RESPONSES: dict[Union[int, str], dict[str, Any]] = {
    404: {"description": "The task was not found"},
    503: {"description": "Task tracking is temporarily unavailable"},
}


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #


@router.get("/{task_id}", response_model=TaskStatusResponse, responses=_ERROR_RESPONSES)
@require_permission(Permission.READ_OWN_DATA)
async def get_task_status(
    task_id: str = Path(..., max_length=64),
    current_user: User = Depends(get_current_user),
    service: TaskService = Depends(get_task_service),
) -> TaskStatusResponse:
    """State, progress and result of one of the user's background tasks."""
    user_id = current_user.id
    try:
        view = await service.get_status(task_id, user_id)
    except TaskServiceError as exc:
        if not isinstance(exc, TaskNotFoundError):
            logger.error("Task status failed for user %s: %s", user_id, type(exc).__name__)
        raise _map_error(exc) from None
    return _status_response(view)


@router.post(
    "/{task_id}/cancel", response_model=TaskCancelResponse, responses=_ERROR_RESPONSES
)
@require_permission(Permission.WRITE_OWN_DATA)
async def cancel_task(
    task_id: str = Path(..., max_length=64),
    current_user: User = Depends(get_current_user),
    service: TaskService = Depends(get_task_service),
) -> TaskCancelResponse:
    """Cancel one of the user's tasks (terminates it if it is running)."""
    user_id = current_user.id
    try:
        result = await service.cancel(task_id, user_id)
    except TaskServiceError as exc:
        if not isinstance(exc, TaskNotFoundError):
            logger.error("Task cancel failed for user %s: %s", user_id, type(exc).__name__)
        raise _map_error(exc) from None
    return TaskCancelResponse(cancelled=result.cancelled, status=_status_response(result.status))

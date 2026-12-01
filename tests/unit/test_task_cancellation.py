"""Tests for task status, progress and cancellation (Req 10.8).

``TaskService`` runs with the in-memory ownership store and task backend, and
the real ``/api/tasks`` router is mounted on a small FastAPI app with the
current user overridden. No Redis, broker or worker is needed. The Celery
adapter is checked with a mocked Celery app.
"""

from __future__ import annotations

import uuid
from typing import AsyncIterator
from unittest.mock import MagicMock

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI

from backend.api.dependencies import get_current_user
from backend.api.routes import tasks as task_routes
from backend.models.user import User, UserRole
from backend.services.task_service import (
    CANCELLED_MESSAGE,
    GENERIC_FAILURE_MESSAGE,
    TIMEOUT_FAILURE_MESSAGE,
    UNAVAILABLE_FAILURE_MESSAGE,
    CeleryTaskBackend,
    InMemoryTaskBackend,
    InMemoryTaskOwnershipStore,
    TaskBackendError,
    TaskDispatchError,
    TaskNotFoundError,
    TaskService,
    TaskSnapshot,
    TaskState,
    get_task_service,
    safe_error_message,
)
from backend.workers.tasks import TASK_GENERATE_QUIZ

ALICE = uuid.uuid4()
BOB = uuid.uuid4()


def make_service() -> tuple[TaskService, InMemoryTaskBackend, InMemoryTaskOwnershipStore]:
    backend = InMemoryTaskBackend()
    store = InMemoryTaskOwnershipStore()
    return TaskService(store, backend, ttl_seconds=600), backend, store


@pytest_asyncio.fixture
async def env() -> AsyncIterator[dict]:
    service, backend, store = make_service()
    state = {"user": User(id=ALICE, role=UserRole.STUDENT)}
    app = FastAPI()
    app.include_router(task_routes.router, prefix="/api")
    app.dependency_overrides[get_current_user] = lambda: state["user"]
    app.dependency_overrides[get_task_service] = lambda: service
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        yield {"client": client, "service": service, "backend": backend, "state": state}


# --------------------------------------------------------------------------- #
# TaskService: submit
# --------------------------------------------------------------------------- #


async def test_submit_sends_task_and_records_owner():
    service, backend, store = make_service()

    submitted = await service.submit(TASK_GENERATE_QUIZ, ALICE, args=[str(ALICE), {"n": 1}])

    assert backend.sent == [
        {
            "task_name": TASK_GENERATE_QUIZ,
            "args": [str(ALICE), {"n": 1}],
            "kwargs": {},
            "task_id": submitted.task_id,
        }
    ]
    record = await store.get(submitted.task_id)
    assert record.user_id == str(ALICE) and record.cancelled is False


async def test_failed_dispatch_removes_owner_record():
    service, backend, store = make_service()
    backend.fail_send = True

    with pytest.raises(TaskDispatchError):
        await service.submit(TASK_GENERATE_QUIZ, ALICE)

    assert store._records == {}


# --------------------------------------------------------------------------- #
# TaskService: status and progress
# --------------------------------------------------------------------------- #


async def test_status_of_queued_task_is_pending_with_zero_progress():
    service, _, _ = make_service()
    task = await service.submit(TASK_GENERATE_QUIZ, ALICE)

    view = await service.get_status(task.task_id, ALICE)

    assert view.state is TaskState.PENDING and not view.ready
    assert view.progress.percent == 0
    assert view.task_name == TASK_GENERATE_QUIZ


async def test_status_reports_progress_meta_from_worker():
    service, backend, _ = make_service()
    task = await service.submit(TASK_GENERATE_QUIZ, ALICE)
    meta = {"percent": 140, "step": "generating_questions", "message": "Working"}
    backend.snapshots[task.task_id] = TaskSnapshot(state="PROGRESS", meta=meta)

    view = await service.get_status(task.task_id, ALICE)

    assert view.state is TaskState.PROGRESS
    assert (view.progress.percent, view.progress.step, view.progress.message) == (
        100, "generating_questions", "Working",
    )


async def test_status_of_successful_task_includes_result():
    service, backend, _ = make_service()
    task = await service.submit(TASK_GENERATE_QUIZ, ALICE)
    backend.snapshots[task.task_id] = TaskSnapshot(state="SUCCESS", result={"status": "completed"})

    view = await service.get_status(task.task_id, ALICE)

    assert view.ready and view.state is TaskState.SUCCESS
    assert view.result == {"status": "completed"}
    assert view.progress.percent == 100


async def test_failed_task_shows_user_safe_message_not_internals():
    service, backend, _ = make_service()
    task = await service.submit(TASK_GENERATE_QUIZ, ALICE)
    backend.snapshots[task.task_id] = TaskSnapshot(
        state="FAILURE",
        error_type="OperationalError",
        error_message='connection to "db.internal:5432" failed; password=hunter2',
    )

    view = await service.get_status(task.task_id, ALICE)

    assert view.state is TaskState.FAILURE
    assert view.error == GENERIC_FAILURE_MESSAGE


@pytest.mark.parametrize(
    "error_type, message, expected",
    [
        ("TaskFailedError", "Upload some materials first.", "Upload some materials first."),
        ("TransientTaskError", "Try again soon.", "Try again soon."),
        ("SoftTimeLimitExceeded", "SoftTimeLimitExceeded()", TIMEOUT_FAILURE_MESSAGE),
        ("TimeLimitExceeded", "", TIMEOUT_FAILURE_MESSAGE),
        ("ConnectionError", "redis://:pw@host", UNAVAILABLE_FAILURE_MESSAGE),
        ("KeyError", "secret", GENERIC_FAILURE_MESSAGE),
        (None, None, GENERIC_FAILURE_MESSAGE),
        ("TaskFailedError", None, GENERIC_FAILURE_MESSAGE),
    ],
)
def test_safe_error_message(error_type, message, expected):
    assert safe_error_message(error_type, message) == expected


def test_safe_error_message_is_truncated():
    assert len(safe_error_message("TaskFailedError", "x" * 5000)) == 500


# --------------------------------------------------------------------------- #
# TaskService: ownership
# --------------------------------------------------------------------------- #


async def test_other_users_task_is_not_found_for_status_and_cancel():
    service, backend, _ = make_service()
    task = await service.submit(TASK_GENERATE_QUIZ, ALICE)

    with pytest.raises(TaskNotFoundError):
        await service.get_status(task.task_id, BOB)
    with pytest.raises(TaskNotFoundError):
        await service.cancel(task.task_id, BOB)

    assert backend.revoked == []


@pytest.mark.parametrize("bad_id", ["", "not-a-uuid", "../etc/passwd", str(uuid.uuid4())])
async def test_unknown_or_malformed_task_id_is_not_found(bad_id):
    service, _, _ = make_service()

    with pytest.raises(TaskNotFoundError):
        await service.get_status(bad_id, ALICE)


async def test_expired_task_record_is_not_found():
    service, _, store = make_service()
    task = await service.submit(TASK_GENERATE_QUIZ, ALICE)
    record, _ = store._records[task.task_id]
    store._records[task.task_id] = (record, 0.0)  # already expired

    with pytest.raises(TaskNotFoundError):
        await service.get_status(task.task_id, ALICE)


# --------------------------------------------------------------------------- #
# TaskService: cancellation
# --------------------------------------------------------------------------- #


async def test_cancel_revokes_with_terminate_and_marks_revoked():
    service, backend, _ = make_service()
    task = await service.submit(TASK_GENERATE_QUIZ, ALICE)

    result = await service.cancel(task.task_id, ALICE)

    assert result.cancelled is True
    assert result.status.state is TaskState.REVOKED
    assert result.status.error == CANCELLED_MESSAGE
    assert backend.revoked == [(task.task_id, True)]
    # The flag makes later status reads show "revoked" although Celery still says PENDING.
    assert (await service.get_status(task.task_id, ALICE)).state is TaskState.REVOKED


async def test_cancel_running_task_is_terminated():
    service, backend, _ = make_service()
    task = await service.submit(TASK_GENERATE_QUIZ, ALICE)
    backend.snapshots[task.task_id] = TaskSnapshot(
        state="PROGRESS", meta={"percent": 40, "step": "generating_questions"}
    )

    result = await service.cancel(task.task_id, ALICE)

    assert result.cancelled is True and result.status.cancelled is True
    assert backend.revoked == [(task.task_id, True)]


@pytest.mark.parametrize(
    "snapshot",
    [TaskSnapshot(state="SUCCESS", result={}), TaskSnapshot(state="FAILURE", error_type="X")],
)
async def test_cancel_of_finished_task_does_nothing(snapshot):
    service, backend, _ = make_service()
    task = await service.submit(TASK_GENERATE_QUIZ, ALICE)
    backend.snapshots[task.task_id] = snapshot

    result = await service.cancel(task.task_id, ALICE)

    assert result.cancelled is False
    assert result.status.state is not TaskState.REVOKED
    assert backend.revoked == []


async def test_cancelling_twice_revokes_once():
    service, backend, _ = make_service()
    task = await service.submit(TASK_GENERATE_QUIZ, ALICE)

    await service.cancel(task.task_id, ALICE)
    second = await service.cancel(task.task_id, ALICE)

    assert second.cancelled is True
    assert len(backend.revoked) == 1


async def test_revoke_failure_raises_and_does_not_mark_cancelled():
    service, backend, _ = make_service()
    task = await service.submit(TASK_GENERATE_QUIZ, ALICE)
    backend.fail_revoke = True

    with pytest.raises(TaskBackendError):
        await service.cancel(task.task_id, ALICE)

    backend.fail_revoke = False
    assert (await service.get_status(task.task_id, ALICE)).state is TaskState.PENDING


async def test_task_that_finishes_before_cancel_keeps_its_result():
    service, backend, _ = make_service()
    task = await service.submit(TASK_GENERATE_QUIZ, ALICE)
    await service.cancel(task.task_id, ALICE)
    backend.snapshots[task.task_id] = TaskSnapshot(state="SUCCESS", result={"status": "completed"})

    view = await service.get_status(task.task_id, ALICE)

    assert view.state is TaskState.SUCCESS


# --------------------------------------------------------------------------- #
# CeleryTaskBackend (mocked Celery app)
# --------------------------------------------------------------------------- #


async def test_celery_backend_revoke_sends_terminate_signal():
    app = MagicMock()

    await CeleryTaskBackend(app).revoke("tid", terminate=True)

    app.control.revoke.assert_called_once_with("tid", terminate=True, signal="SIGTERM")


async def test_celery_backend_revoke_failure_is_a_backend_error():
    app = MagicMock()
    app.control.revoke.side_effect = OSError("broker down at redis://secret")

    with pytest.raises(TaskBackendError) as info:
        await CeleryTaskBackend(app).revoke("tid", terminate=True)

    assert "secret" not in str(info.value)


async def test_celery_backend_send_passes_task_id():
    app = MagicMock()

    await CeleryTaskBackend(app).send(TASK_GENERATE_QUIZ, ["a"], {"k": 1}, "tid")

    app.send_task.assert_called_once_with(
        TASK_GENERATE_QUIZ, args=["a"], kwargs={"k": 1}, task_id="tid"
    )


async def test_celery_backend_send_failure_is_a_dispatch_error():
    app = MagicMock()
    app.send_task.side_effect = OSError("broker down")

    with pytest.raises(TaskDispatchError):
        await CeleryTaskBackend(app).send(TASK_GENERATE_QUIZ, [], {}, "tid")


async def test_celery_backend_snapshot_maps_failure_and_progress():
    app = MagicMock()
    app.backend.get_task_meta.side_effect = [
        {"status": "FAILURE", "result": ValueError("secret detail")},
        {"status": "PROGRESS", "result": {"percent": 20, "step": "s"}},
        {"status": "SUCCESS", "result": {"status": "completed"}},
    ]
    backend = CeleryTaskBackend(app)

    failure = await backend.get_snapshot("t")
    progress = await backend.get_snapshot("t")
    success = await backend.get_snapshot("t")

    assert (failure.error_type, failure.error_message) == ("ValueError", "secret detail")
    assert progress.meta == {"percent": 20, "step": "s"}
    assert success.result == {"status": "completed"}


async def test_celery_backend_snapshot_read_failure_is_a_backend_error():
    app = MagicMock()
    app.backend.get_task_meta.side_effect = OSError("redis down")

    with pytest.raises(TaskBackendError):
        await CeleryTaskBackend(app).get_snapshot("t")


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #


async def test_get_status_endpoint_returns_progress(env):
    task = await env["service"].submit(TASK_GENERATE_QUIZ, ALICE)
    env["backend"].snapshots[task.task_id] = TaskSnapshot(
        state="PROGRESS", meta={"percent": 40, "step": "generating_questions", "message": "Hi"}
    )

    resp = await env["client"].get(f"/api/tasks/{task.task_id}")

    assert resp.status_code == 200, resp.text
    assert resp.json() == {
        "task_id": task.task_id,
        "task_name": TASK_GENERATE_QUIZ,
        "state": "progress",
        "ready": False,
        "progress": {"percent": 40, "step": "generating_questions", "message": "Hi"},
        "result": None,
        "error": None,
        "cancelled": False,
    }


async def test_get_status_endpoint_returns_result_on_success(env):
    task = await env["service"].submit(TASK_GENERATE_QUIZ, ALICE)
    env["backend"].snapshots[task.task_id] = TaskSnapshot(
        state="SUCCESS", result={"quiz_id": "q1", "status": "completed"}
    )

    data = (await env["client"].get(f"/api/tasks/{task.task_id}")).json()

    assert data["state"] == "success" and data["ready"] is True
    assert data["result"] == {"quiz_id": "q1", "status": "completed"}


async def test_failed_task_response_has_no_internals(env):
    task = await env["service"].submit(TASK_GENERATE_QUIZ, ALICE)
    env["backend"].snapshots[task.task_id] = TaskSnapshot(
        state="FAILURE",
        error_type="OperationalError",
        error_message="Traceback (most recent call last): File \"/srv/app.py\"",
    )

    resp = await env["client"].get(f"/api/tasks/{task.task_id}")

    assert resp.json()["error"] == GENERIC_FAILURE_MESSAGE
    assert "Traceback" not in resp.text and "OperationalError" not in resp.text


async def test_other_users_task_gives_404_for_status_and_cancel(env):
    task = await env["service"].submit(TASK_GENERATE_QUIZ, BOB)

    status_resp = await env["client"].get(f"/api/tasks/{task.task_id}")
    cancel_resp = await env["client"].post(f"/api/tasks/{task.task_id}/cancel")

    for resp in (status_resp, cancel_resp):
        assert resp.status_code == 404
        assert resp.json()["detail"]["code"] == "TASK_NOT_FOUND"
    # Same answer as for an id that never existed.
    missing = await env["client"].get(f"/api/tasks/{uuid.uuid4()}")
    assert missing.json() == status_resp.json()
    assert env["backend"].revoked == []


async def test_malformed_task_id_gives_404(env):
    resp = await env["client"].get("/api/tasks/not-a-task-id")

    assert resp.status_code == 404
    assert resp.json()["detail"]["code"] == "TASK_NOT_FOUND"


async def test_cancel_endpoint_revokes_task(env):
    task = await env["service"].submit(TASK_GENERATE_QUIZ, ALICE)

    resp = await env["client"].post(f"/api/tasks/{task.task_id}/cancel")

    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["cancelled"] is True
    assert data["status"]["state"] == "revoked"
    assert data["status"]["cancelled"] is True and data["status"]["ready"] is True
    assert data["status"]["error"] == CANCELLED_MESSAGE
    assert env["backend"].revoked == [(task.task_id, True)]
    after = (await env["client"].get(f"/api/tasks/{task.task_id}")).json()
    assert after["state"] == "revoked"


async def test_cancel_endpoint_on_finished_task_reports_not_cancelled(env):
    task = await env["service"].submit(TASK_GENERATE_QUIZ, ALICE)
    env["backend"].snapshots[task.task_id] = TaskSnapshot(state="SUCCESS", result={})

    resp = await env["client"].post(f"/api/tasks/{task.task_id}/cancel")

    assert resp.status_code == 200
    assert resp.json()["cancelled"] is False
    assert resp.json()["status"]["state"] == "success"
    assert env["backend"].revoked == []


async def test_backend_outage_gives_503_without_internals(env):
    task = await env["service"].submit(TASK_GENERATE_QUIZ, ALICE)
    env["backend"].fail_read = True

    resp = await env["client"].get(f"/api/tasks/{task.task_id}")

    assert resp.status_code == 503
    assert resp.json()["detail"]["code"] == "TASK_SERVICE_UNAVAILABLE"
    assert resp.headers["retry-after"] == "10"
    assert "Traceback" not in resp.text


async def test_revoke_outage_gives_503_and_task_is_not_cancelled(env):
    task = await env["service"].submit(TASK_GENERATE_QUIZ, ALICE)
    env["backend"].fail_revoke = True

    resp = await env["client"].post(f"/api/tasks/{task.task_id}/cancel")

    assert resp.status_code == 503
    env["backend"].fail_revoke = False
    after = (await env["client"].get(f"/api/tasks/{task.task_id}")).json()
    assert after["state"] == "pending"


async def test_overlong_task_id_is_rejected(env):
    resp = await env["client"].get("/api/tasks/" + "a" * 65)

    assert resp.status_code == 422

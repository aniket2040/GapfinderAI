"""Unit tests for the Celery tasks and the async runner (Req 10.8).

No Redis, database, LLM or worker is used: the services, the database session
and the document pipeline are replaced with in-memory fakes, and tasks are run
directly or in eager mode.
"""
import asyncio
import json
import uuid
from datetime import date, datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from celery.exceptions import Retry

from backend.ai.gap_analyzer import GapAnalysisServiceError
from backend.ai.plan_generator import RevisionPlanServiceError
from backend.ai.quiz_generator import QuizGenerationServiceError
from backend.database.base import DatabaseManager
from backend.infrastructure.embeddings import EmbeddingError
from backend.models.document import UploadStatus
from backend.workers import async_runner, tasks
from backend.workers.async_runner import run_async
from backend.workers.celery_app import (
    QUEUE_ANALYSIS,
    QUEUE_DOCUMENTS,
    QUEUE_PLANS,
    QUEUE_QUIZ,
    celery_app,
)
from backend.workers.tasks import (
    TASK_GENERATE_GAP_ANALYSIS,
    TASK_GENERATE_QUIZ,
    TASK_GENERATE_REVISION_PLAN,
    TASK_PROCESS_DOCUMENT,
    TaskFailedError,
    TransientTaskError,
    generate_gap_analysis_async,
    generate_quiz_async,
    generate_revision_plan_async,
    process_document_async,
    report_progress,
)

USER_ID = uuid.uuid4()
OTHER_ID = uuid.uuid4()


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture
def session(monkeypatch):
    """A fake DB session returned by ``DatabaseManager.get_session``."""
    fake = MagicMock()
    fake.rollback = AsyncMock()
    fake.close = AsyncMock()
    monkeypatch.setattr(DatabaseManager, "get_session", AsyncMock(return_value=fake))
    return fake


@pytest.fixture
def progress(monkeypatch):
    """Capture progress reports made by the task functions."""
    calls = []

    def fake_report(task, percent, step, message=None):
        calls.append((percent, step, message))

    monkeypatch.setattr(tasks, "report_progress", fake_report)
    return calls


def _patch(monkeypatch, module, name, value):
    monkeypatch.setattr(f"{module}.{name}", value)


def _quiz_result():
    q1, q2 = SimpleNamespace(id=uuid.uuid4()), SimpleNamespace(id=uuid.uuid4())
    return SimpleNamespace(
        quiz_id=uuid.uuid4(),
        questions=[q1, q2],
        requested_count=3,
        is_partial=True,
        warnings=["only two questions"],
    )


def _gap_result(report_id=None):
    return SimpleNamespace(
        gap_report_id=report_id,
        generated_at=datetime(2024, 5, 1, 12, 0, tzinfo=timezone.utc),
        has_data=True,
        overall_score_pct=61.5,
        weak_topic_ids=[uuid.uuid4()],
        medium_topic_ids=[],
        strong_topic_ids=["t3"],
        insufficient_topic_ids=[],
        warnings=[],
    )


def _plan_result():
    return SimpleNamespace(
        plan_id=uuid.uuid4(),
        gap_report_id=uuid.uuid4(),
        status=SimpleNamespace(value="active"),
        revision=1,
        total_minutes=300,
        estimated_completion_date=date(2024, 6, 1),
        activities=[1, 2, 3],
        plan={"topics": [{"id": "a"}, {"id": "b"}]},
        warnings=["w"],
    )


# --------------------------------------------------------------------------- #
# Task names and queue routing
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "name, queue",
    [
        (TASK_PROCESS_DOCUMENT, QUEUE_DOCUMENTS),
        (TASK_GENERATE_QUIZ, QUEUE_QUIZ),
        (TASK_GENERATE_GAP_ANALYSIS, QUEUE_ANALYSIS),
        (TASK_GENERATE_REVISION_PLAN, QUEUE_PLANS),
    ],
)
def test_task_is_registered_and_routed_to_its_queue(name, queue):
    assert name in celery_app.tasks
    assert celery_app.amqp.router.route({}, name)["queue"].name == queue


# --------------------------------------------------------------------------- #
# Task execution
# --------------------------------------------------------------------------- #


def test_process_document_returns_completed_result(monkeypatch, progress):
    doc_id = uuid.uuid4()
    pipeline = AsyncMock(
        return_value=SimpleNamespace(
            document_id=doc_id,
            status=UploadStatus.COMPLETED,
            chunk_count=7,
            error_message=None,
        )
    )
    _patch(monkeypatch, "backend.services.document_processing", "run_document_processing", pipeline)

    result = process_document_async(str(doc_id), str(USER_ID))

    pipeline.assert_awaited_once_with(doc_id)
    assert result["status"] == "completed"
    assert result["chunk_count"] == 7
    assert result["document_id"] == str(doc_id)
    json.dumps(result)
    assert [p[0] for p in progress] == [5, 10]


def test_process_document_failure_is_returned_not_raised(monkeypatch, progress):
    doc_id = uuid.uuid4()
    pipeline = AsyncMock(
        return_value=SimpleNamespace(
            document_id=doc_id,
            status=UploadStatus.FAILED,
            chunk_count=0,
            error_message="The file has no text.",
        )
    )
    _patch(monkeypatch, "backend.services.document_processing", "run_document_processing", pipeline)

    result = process_document_async(str(doc_id))

    assert result["status"] == "failed"
    assert result["error_message"] == "The file has no text."


def test_process_document_missing_document_is_skipped(monkeypatch, progress):
    _patch(
        monkeypatch,
        "backend.services.document_processing",
        "run_document_processing",
        AsyncMock(return_value=None),
    )

    result = process_document_async(str(uuid.uuid4()))

    assert result["status"] == "skipped"
    assert result["chunk_count"] == 0


def test_generate_quiz_passes_arguments_and_returns_json_safe_result(
    monkeypatch, session, progress
):
    outcome = _quiz_result()
    generator = MagicMock()
    generator.generate_quiz = AsyncMock(return_value=outcome)
    build = MagicMock(return_value=generator)
    _patch(monkeypatch, "backend.services.quiz_service", "build_quiz_generator", build)
    config = {"topic_ids": ["t1"], "question_count": 3}

    result = generate_quiz_async(str(USER_ID), config, "My quiz")

    build.assert_called_once_with(session)
    generator.generate_quiz.assert_awaited_once_with(USER_ID, config, title="My quiz")
    assert result == {
        "quiz_id": str(outcome.quiz_id),
        "question_ids": [str(q.id) for q in outcome.questions],
        "question_count": 2,
        "requested_count": 3,
        "is_partial": True,
        "warnings": ["only two questions"],
        "status": "completed",
    }
    json.dumps(result)
    session.close.assert_awaited_once()
    session.rollback.assert_not_awaited()
    assert [p[0] for p in progress] == [5, 20, 95]
    assert progress[1][1] == "generating_questions"


def test_gap_analysis_unfiltered_run_is_persisted(monkeypatch, session, progress):
    report_id = uuid.uuid4()
    analyzer = MagicMock()
    analyzer.analyze_gaps = AsyncMock(return_value=_gap_result(report_id))
    build = MagicMock(return_value=analyzer)
    _patch(monkeypatch, "backend.services.gap_service", "build_gap_analyzer", build)

    result = generate_gap_analysis_async(str(USER_ID))

    build.assert_called_once_with(session)
    analyzer.analyze_gaps.assert_awaited_once_with(
        USER_ID, None, topic_ids=None, completed_only=False, persist=True
    )
    assert result["persisted"] is True
    assert result["gap_report_id"] == str(report_id)
    assert result["generated_at"] == "2024-05-01T12:00:00+00:00"
    assert result["strong_topic_ids"] == ["t3"]
    assert result["status"] == "completed"
    json.dumps(result)
    session.close.assert_awaited_once()


def test_gap_analysis_filtered_run_is_not_persisted(monkeypatch, session, progress):
    analyzer = MagicMock()
    analyzer.analyze_gaps = AsyncMock(return_value=_gap_result(None))
    _patch(
        monkeypatch, "backend.services.gap_service", "build_gap_analyzer", MagicMock(return_value=analyzer)
    )

    result = generate_gap_analysis_async(
        str(USER_ID), ["topic-1"], "2024-01-01T00:00:00", "2024-02-01T00:00:00", True
    )

    args, kwargs = analyzer.analyze_gaps.await_args
    assert args[0] == USER_ID
    time_range = args[1]
    assert time_range.start == datetime(2024, 1, 1)
    assert time_range.end == datetime(2024, 2, 1)
    assert kwargs == {"topic_ids": ["topic-1"], "completed_only": True, "persist": False}
    assert result["persisted"] is False
    assert result["gap_report_id"] is None


def test_revision_plan_passes_arguments_and_returns_json_safe_result(
    monkeypatch, session, progress
):
    outcome = _plan_result()
    generator = MagicMock()
    generator.generate_plan = AsyncMock(return_value=outcome)
    _patch(
        monkeypatch, "backend.services.plan_service", "build_plan_generator", MagicMock(return_value=generator)
    )
    report_id = uuid.uuid4()

    result = generate_revision_plan_async(
        str(USER_ID), 300, str(report_id), "2024-06-30", "2024-05-01", 45
    )

    generator.generate_plan.assert_awaited_once_with(
        USER_ID,
        report_id,
        exam_date="2024-06-30",
        total_minutes=300,
        start_date="2024-05-01",
        daily_minutes=45,
    )
    assert result["plan_id"] == str(outcome.plan_id)
    assert result["plan_status"] == "active"
    assert result["estimated_completion_date"] == "2024-06-01"
    assert result["activity_count"] == 3
    assert result["topic_count"] == 2
    assert result["status"] == "completed"
    json.dumps(result)
    session.close.assert_awaited_once()


def test_revision_plan_defaults_to_latest_gap_report(monkeypatch, session, progress):
    generator = MagicMock()
    generator.generate_plan = AsyncMock(return_value=_plan_result())
    _patch(
        monkeypatch, "backend.services.plan_service", "build_plan_generator", MagicMock(return_value=generator)
    )

    generate_revision_plan_async(str(USER_ID), 120)

    assert generator.generate_plan.await_args.args == (USER_ID, None)


def test_tasks_run_through_eager_apply(monkeypatch, session):
    generator = MagicMock()
    generator.generate_quiz = AsyncMock(return_value=_quiz_result())
    _patch(
        monkeypatch, "backend.services.quiz_service", "build_quiz_generator", MagicMock(return_value=generator)
    )

    outcome = generate_quiz_async.apply(args=(str(USER_ID), {"question_count": 2}))

    assert outcome.successful()
    assert outcome.result["status"] == "completed"


# --------------------------------------------------------------------------- #
# Progress reporting
# --------------------------------------------------------------------------- #


def _task_stub(task_id="task-1", eager=False):
    return SimpleNamespace(
        request=SimpleNamespace(id=task_id, is_eager=eager), update_state=MagicMock()
    )


def test_report_progress_publishes_progress_state():
    task = _task_stub()

    report_progress(task, 40, "analyzing", "Working")

    task.update_state.assert_called_once_with(
        state="PROGRESS", meta={"percent": 40, "step": "analyzing", "message": "Working"}
    )


def test_report_progress_clamps_percent_and_omits_missing_message():
    task = _task_stub()

    report_progress(task, 150, "a")
    report_progress(task, -5, "b")

    assert task.update_state.call_args_list[0].kwargs["meta"] == {"percent": 100, "step": "a"}
    assert task.update_state.call_args_list[1].kwargs["meta"] == {"percent": 0, "step": "b"}


@pytest.mark.parametrize("task", [_task_stub(eager=True), _task_stub(task_id=None)])
def test_report_progress_skipped_for_eager_and_direct_calls(task):
    report_progress(task, 10, "x")

    task.update_state.assert_not_called()


def test_report_progress_failure_does_not_fail_the_task():
    task = _task_stub()
    task.update_state.side_effect = RuntimeError("backend down")

    report_progress(task, 10, "x")  # must not raise


def test_task_reports_progress_to_celery_when_running_in_a_worker(monkeypatch, session):
    generator = MagicMock()
    generator.generate_quiz = AsyncMock(return_value=_quiz_result())
    _patch(
        monkeypatch, "backend.services.quiz_service", "build_quiz_generator", MagicMock(return_value=generator)
    )
    update_state = MagicMock()
    monkeypatch.setattr(generate_quiz_async, "update_state", update_state)

    # A request with an id that is not eager looks like a real worker run.
    generate_quiz_async.push_request(id="worker-1", is_eager=False)
    try:
        generate_quiz_async.run(str(USER_ID), {"question_count": 2})
    finally:
        generate_quiz_async.pop_request()

    metas = [c.kwargs["meta"] for c in update_state.call_args_list]
    assert all(c.kwargs["state"] == "PROGRESS" for c in update_state.call_args_list)
    assert [m["percent"] for m in metas] == [5, 20, 95]
    assert all({"percent", "step"} <= set(m) for m in metas)


# --------------------------------------------------------------------------- #
# Error handling
# --------------------------------------------------------------------------- #


def _failing_quiz(monkeypatch, exc):
    generator = MagicMock()
    generator.generate_quiz = AsyncMock(side_effect=exc)
    _patch(
        monkeypatch, "backend.services.quiz_service", "build_quiz_generator", MagicMock(return_value=generator)
    )


def test_non_retryable_service_error_becomes_task_failed_error(monkeypatch, session, progress):
    _failing_quiz(
        monkeypatch, QuizGenerationServiceError("Upload some materials first.", retryable=False)
    )

    with pytest.raises(TaskFailedError, match="Upload some materials first."):
        generate_quiz_async(str(USER_ID), {"question_count": 2})

    session.rollback.assert_awaited_once()
    session.close.assert_awaited_once()


def test_retryable_service_error_becomes_transient_error(monkeypatch, session, progress):
    _failing_quiz(monkeypatch, QuizGenerationServiceError("Try again soon.", retryable=True))

    with pytest.raises(TransientTaskError, match="Try again soon.") as info:
        generate_quiz_async(str(USER_ID), {"question_count": 2})

    assert isinstance(info.value, ConnectionError)
    session.rollback.assert_awaited_once()
    session.close.assert_awaited_once()


def test_transient_error_is_retried_by_the_base_task(monkeypatch, session):
    calls = []
    generator = MagicMock()

    async def flaky(*args, **kwargs):
        calls.append(1)
        raise QuizGenerationServiceError("Try again soon.", retryable=True)

    generator.generate_quiz = flaky
    _patch(
        monkeypatch, "backend.services.quiz_service", "build_quiz_generator", MagicMock(return_value=generator)
    )

    # Eager mode surfaces the retry request to the caller.
    with pytest.raises(Retry) as info:
        generate_quiz_async.apply(args=(str(USER_ID), {"question_count": 2}))

    assert isinstance(info.value.exc, TransientTaskError)
    assert len(calls) == 1


def test_non_retryable_error_is_not_retried(monkeypatch, session):
    calls = []
    generator = MagicMock()

    async def failing(*args, **kwargs):
        calls.append(1)
        raise QuizGenerationServiceError("Invalid request.")

    generator.generate_quiz = failing
    _patch(
        monkeypatch, "backend.services.quiz_service", "build_quiz_generator", MagicMock(return_value=generator)
    )

    outcome = generate_quiz_async.apply(args=(str(USER_ID), {}), throw=False)

    assert outcome.failed()
    assert isinstance(outcome.result, TaskFailedError)
    assert len(calls) == 1


def test_service_error_without_user_message_gets_a_default_message():
    err = tasks._service_failure(RuntimeError())

    assert isinstance(err, TaskFailedError)
    assert str(err) == "The task failed."


def test_misconfigured_dependencies_give_a_user_safe_message(monkeypatch, session, progress):
    secret = "api key sk-secret-123 rejected"
    _patch(
        monkeypatch,
        "backend.services.quiz_service",
        "build_quiz_generator",
        MagicMock(side_effect=EmbeddingError(secret)),
    )

    with pytest.raises(TaskFailedError) as info:
        generate_quiz_async(str(USER_ID), {"question_count": 2})

    assert "sk-secret" not in str(info.value)
    session.close.assert_awaited_once()


def test_gap_analysis_service_error_maps_and_cleans_up(monkeypatch, session, progress):
    analyzer = MagicMock()
    analyzer.analyze_gaps = AsyncMock(
        side_effect=GapAnalysisServiceError("Unknown topic.", retryable=False)
    )
    _patch(
        monkeypatch, "backend.services.gap_service", "build_gap_analyzer", MagicMock(return_value=analyzer)
    )

    with pytest.raises(TaskFailedError, match="Unknown topic."):
        generate_gap_analysis_async(str(USER_ID), ["x"])

    session.rollback.assert_awaited_once()
    session.close.assert_awaited_once()


def test_revision_plan_service_error_maps_and_cleans_up(monkeypatch, session, progress):
    generator = MagicMock()
    generator.generate_plan = AsyncMock(
        side_effect=RevisionPlanServiceError("Temporary problem.", retryable=True)
    )
    _patch(
        monkeypatch, "backend.services.plan_service", "build_plan_generator", MagicMock(return_value=generator)
    )

    with pytest.raises(TransientTaskError, match="Temporary problem."):
        generate_revision_plan_async(str(USER_ID), 60)

    session.rollback.assert_awaited_once()
    session.close.assert_awaited_once()


def test_unexpected_error_rolls_back_closes_session_and_propagates(monkeypatch, session, progress):
    _failing_quiz(monkeypatch, ValueError("boom"))

    with pytest.raises(ValueError, match="boom"):
        generate_quiz_async(str(USER_ID), {"question_count": 2})

    session.rollback.assert_awaited_once()
    session.close.assert_awaited_once()


def test_session_is_closed_even_when_rollback_fails(monkeypatch, session, progress):
    session.rollback.side_effect = RuntimeError("connection lost")
    _failing_quiz(monkeypatch, ValueError("boom"))

    with pytest.raises(ValueError, match="boom"):
        generate_quiz_async(str(USER_ID), {"question_count": 2})

    session.close.assert_awaited_once()


@pytest.mark.parametrize(
    "call",
    [
        lambda: process_document_async("not-a-uuid"),
        lambda: generate_quiz_async("not-a-uuid", {}),
        lambda: generate_gap_analysis_async("not-a-uuid"),
        lambda: generate_revision_plan_async("not-a-uuid", 60),
        lambda: generate_revision_plan_async(str(USER_ID), 60, "bad-report-id"),
        lambda: generate_revision_plan_async(None, 60),
    ],
)
def test_invalid_ids_fail_with_user_safe_error_before_any_work(call, session):
    with pytest.raises(TaskFailedError) as info:
        call()

    assert "not valid" in str(info.value)
    assert "not-a-uuid" not in str(info.value)
    DatabaseManager.get_session.assert_not_awaited()


def test_invalid_dates_fail_before_any_work(session):
    with pytest.raises(TaskFailedError, match="date and time"):
        generate_gap_analysis_async(str(USER_ID), since="yesterday")
    with pytest.raises(TaskFailedError, match="date and time"):
        generate_gap_analysis_async(str(USER_ID), until="31/12/2024")

    DatabaseManager.get_session.assert_not_awaited()


def test_invalid_arguments_are_not_retried(session):
    outcome = generate_gap_analysis_async.apply(args=("not-a-uuid",), throw=False)

    assert outcome.failed()
    assert isinstance(outcome.result, TaskFailedError)


# --------------------------------------------------------------------------- #
# async_runner
# --------------------------------------------------------------------------- #


def test_run_async_returns_result():
    async def work():
        await asyncio.sleep(0)
        return 42

    assert run_async(work()) == 42


def test_run_async_propagates_exception_unchanged():
    class Boom(Exception):
        pass

    async def work():
        raise Boom("x")

    with pytest.raises(Boom, match="x"):
        run_async(work())


def test_run_async_reuses_one_loop_between_calls():
    async def current_loop():
        return asyncio.get_running_loop()

    assert run_async(current_loop()) is run_async(current_loop())


def test_run_async_inside_running_loop_uses_helper_thread():
    async def work():
        return "ok"

    async def caller():
        return run_async(work())

    assert asyncio.run(caller()) == "ok"


def test_interrupted_coroutine_is_cancelled_before_exception_propagates():
    state = {"started": False, "cancelled": False}

    async def long_running():
        state["started"] = True
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            state["cancelled"] = True
            raise

    def interrupt():
        raise KeyboardInterrupt()

    # The callback runs on the shared loop while the coroutine is waiting,
    # which is how a soft time limit or signal interrupts a running task.
    async_runner._get_loop().call_later(0.05, interrupt)
    with pytest.raises(KeyboardInterrupt):
        run_async(long_running())

    assert state == {"started": True, "cancelled": True}
    # The runner is still usable afterwards.
    async def after():
        return "ok"

    assert run_async(after()) == "ok"

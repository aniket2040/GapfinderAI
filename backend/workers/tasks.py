"""Celery tasks for long-running work.

* ``process_document_async``: ``gapfinder.documents.process_document`` (Req 1.2)
* ``generate_quiz_async``: ``gapfinder.quiz.generate_quiz`` (Req 3.1)
* ``generate_gap_analysis_async``:
  ``gapfinder.analysis.generate_gap_analysis`` (Req 5.1)
* ``generate_revision_plan_async``:
  ``gapfinder.plans.generate_revision_plan`` (Req 6.1)

The ``TASK_*`` constants hold the task names for ``celery_app.send_task`` (so
callers such as the API need not import this module).

Design
------
* Each task reuses the existing service (document processing pipeline,
  ``QuizGenerator``, ``GapAnalyzer``, ``RevisionPlanGenerator``), built the
  same way as for API requests (``build_*`` functions of ``backend.services``).
  Imports of those services happen inside the task so importing this module
  stays cheap.
* The services are async. ``backend.workers.async_runner.run_async`` runs
  them on a per-process event loop. Every task opens its own database
  session and closes it at the end.
* Arguments and results are JSON-safe (ids as strings, dates as ISO
  strings), as required by the Celery serializer.
* Progress: tasks call ``self.update_state(state="PROGRESS", meta={...})``
  through ``report_progress``. The meta is ``{"percent": 0..100, "step":
  <str>, "message": <str>}``. The state is skipped for eager and direct
  calls (no result backend round trip), and failures to report are only
  logged. Final results replace the state with ``SUCCESS``.
* Errors: the services raise errors with a user-safe ``user_message``.
  Errors flagged ``retryable`` become ``TransientTaskError`` (a
  ``ConnectionError``), so the base task retries them with backoff. Other
  service errors become ``TaskFailedError`` and fail the task at once. The
  message of both is safe to show to users. Document pipeline failures do
  not raise: the document is marked ``failed`` and the task returns
  ``{"status": "failed", ...}``.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import date, datetime
from typing import Any, AsyncIterator, Callable, Mapping, Optional, Sequence

from backend.core.logging import get_logger
from backend.workers.async_runner import run_async
from backend.workers.celery_app import (
    QUEUE_ANALYSIS,
    QUEUE_DOCUMENTS,
    QUEUE_PLANS,
    QUEUE_QUIZ,
    celery_app,
    task_name,
)

logger = get_logger(__name__)

TASK_PROCESS_DOCUMENT = task_name(QUEUE_DOCUMENTS, "process_document")
TASK_GENERATE_QUIZ = task_name(QUEUE_QUIZ, "generate_quiz")
TASK_GENERATE_GAP_ANALYSIS = task_name(QUEUE_ANALYSIS, "generate_gap_analysis")
TASK_GENERATE_REVISION_PLAN = task_name(QUEUE_PLANS, "generate_revision_plan")

STATE_PROGRESS = "PROGRESS"

# Result ``status`` values
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"
STATUS_SKIPPED = "skipped"

ProgressFn = Callable[[int, str, Optional[str]], None]


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class TaskFailedError(Exception):
    """The task failed for a reason a retry will not fix.

    The message is safe to show to users.
    """


class TransientTaskError(ConnectionError):
    """A service reported a temporary failure; the base task retries it.

    The message is safe to show to users.
    """


def _service_failure(exc: Exception) -> Exception:
    """Map a service error (``user_message``, ``retryable``) to a task error."""
    message = getattr(exc, "user_message", None) or str(exc) or "The task failed."
    if getattr(exc, "retryable", False):
        return TransientTaskError(message)
    return TaskFailedError(message)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def report_progress(
    task: Any, percent: int, step: str, message: Optional[str] = None
) -> None:
    """Publish a ``PROGRESS`` state for ``task`` (best effort).

    Nothing is sent for eager or direct calls, which have no result backend
    entry to update.
    """
    request = task.request
    if getattr(request, "is_eager", False) or not getattr(request, "id", None):
        return
    meta = {"percent": max(0, min(100, int(percent))), "step": step}
    if message is not None:
        meta["message"] = message
    try:
        task.update_state(state=STATE_PROGRESS, meta=meta)
    except Exception:
        logger.warning("Could not report progress for task %s", request.id, exc_info=True)


def _progress_for(task: Any) -> ProgressFn:
    def progress(percent: int, step: str, message: Optional[str] = None) -> None:
        report_progress(task, percent, step, message)

    return progress


@asynccontextmanager
async def task_session() -> AsyncIterator[Any]:
    """A new database session for one task; rolled back on error, always closed."""
    from backend.database.base import DatabaseManager

    session = await DatabaseManager.get_session()
    try:
        yield session
    except BaseException:
        try:
            await session.rollback()
        except Exception:
            logger.warning("Rollback after task error failed", exc_info=True)
        raise
    finally:
        await session.close()


def _parse_uuid(value: Any, name: str) -> uuid.UUID:
    try:
        return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))
    except (ValueError, AttributeError, TypeError):
        raise TaskFailedError(f"The {name} is not valid.") from None


def _parse_datetime(value: Any, name: str) -> Optional[datetime]:
    if value is None or isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        raise TaskFailedError(f"The {name} is not a valid date and time.") from None


def _iso(value: Any) -> Optional[str]:
    return value.isoformat() if isinstance(value, (datetime, date)) else None


def _strings(values: Optional[Sequence[Any]]) -> list[str]:
    return [str(v) for v in values or []]


# --------------------------------------------------------------------------- #
# Document processing (Req 1.2)
# --------------------------------------------------------------------------- #


async def _process_document(document_id: uuid.UUID, progress: ProgressFn) -> dict[str, Any]:
    from backend.services.document_processing import run_document_processing

    progress(10, "processing", "Extracting text and building embeddings")
    result = await run_document_processing(document_id)
    if result is None:
        # Missing document or a crash that was logged by the pipeline.
        return {
            "document_id": str(document_id),
            "status": STATUS_SKIPPED,
            "chunk_count": 0,
            "error_message": None,
        }
    return {
        "document_id": str(document_id),
        "status": (
            STATUS_COMPLETED if result.status.value == "completed" else STATUS_FAILED
        ),
        "document_status": result.status.value,
        "chunk_count": result.chunk_count,
        "error_message": result.error_message,
    }


@celery_app.task(name=TASK_PROCESS_DOCUMENT, bind=True)
def process_document_async(
    self, document_id: str, user_id: Optional[str] = None
) -> dict[str, Any]:
    """Extract, chunk, embed and store an uploaded document.

    Args:
        document_id: id of the stored ``Document``.
        user_id: uploader; only used for logging.

    Returns ``{"document_id", "status" (completed|failed|skipped),
    "document_status", "chunk_count", "error_message"}``. Pipeline errors
    are recorded on the document and not raised.
    """
    doc_id = _parse_uuid(document_id, "document id")
    progress = _progress_for(self)
    logger.info(
        "Processing document %s", doc_id, extra={"user_id": user_id, "task_id": self.request.id}
    )
    progress(5, "started", "Processing started")
    return run_async(_process_document(doc_id, progress))


# --------------------------------------------------------------------------- #
# Quiz generation (Req 3.1)
# --------------------------------------------------------------------------- #


async def _generate_quiz(
    user_id: uuid.UUID,
    quiz_config: Mapping[str, Any],
    title: Optional[str],
    progress: ProgressFn,
) -> dict[str, Any]:
    from backend.ai.quiz_generator import QuizGenerationServiceError
    from backend.infrastructure.embeddings import EmbeddingError
    from backend.infrastructure.vector_store import VectorStoreError
    from backend.services.quiz_service import build_quiz_generator

    async with task_session() as session:
        try:
            generator = build_quiz_generator(session)
        except (EmbeddingError, VectorStoreError):
            logger.exception("Quiz generation dependencies are misconfigured")
            raise TaskFailedError(
                "Quiz generation is not available right now. Please try again later."
            ) from None
        progress(20, "generating_questions", "Generating questions from your materials")
        try:
            result = await generator.generate_quiz(user_id, quiz_config, title=title)
        except QuizGenerationServiceError as exc:
            raise _service_failure(exc) from exc
        progress(95, "saving", "Quiz saved")
        return {
            "quiz_id": str(result.quiz_id),
            "question_ids": [str(q.id) for q in result.questions],
            "question_count": len(result.questions),
            "requested_count": result.requested_count,
            "is_partial": result.is_partial,
            "warnings": _strings(result.warnings),
            "status": STATUS_COMPLETED,
        }


@celery_app.task(name=TASK_GENERATE_QUIZ, bind=True)
def generate_quiz_async(
    self,
    user_id: str,
    quiz_config: dict[str, Any],
    title: Optional[str] = None,
) -> dict[str, Any]:
    """Generate and store a quiz for ``user_id``.

    Args:
        user_id: the student.
        quiz_config: ``QuizConfiguration`` fields as JSON: ``topic_ids``,
            ``question_count`` and optionally ``difficulty_distribution``,
            ``question_type_distribution``, ``proportional_coverage``,
            ``exclude_seen_questions``.
        title: optional quiz title.

    Returns ``{"quiz_id", "question_ids", "question_count",
    "requested_count", "is_partial", "warnings", "status"}``.

    Raises:
        TaskFailedError: invalid request or no usable content.
        TransientTaskError: temporary failure; retried with backoff.
    """
    uid = _parse_uuid(user_id, "user id")
    progress = _progress_for(self)
    progress(5, "started", "Quiz generation started")
    return run_async(_generate_quiz(uid, quiz_config, title, progress))


# --------------------------------------------------------------------------- #
# Gap analysis (Req 5.1)
# --------------------------------------------------------------------------- #


async def _generate_gap_analysis(
    user_id: uuid.UUID,
    topic_ids: Optional[Sequence[str]],
    since: Optional[datetime],
    until: Optional[datetime],
    completed_only: bool,
    progress: ProgressFn,
) -> dict[str, Any]:
    from backend.ai.gap_analyzer import GapAnalysisServiceError, TimeRange
    from backend.services.gap_service import build_gap_analyzer

    # Like the gap API, only the default (unfiltered) report is stored, so
    # filtered runs do not become the user's "latest report".
    persist = not topic_ids and since is None and until is None and not completed_only
    time_range = TimeRange(since, until) if (since or until) else None

    async with task_session() as session:
        analyzer = build_gap_analyzer(session)
        progress(20, "analyzing", "Analyzing quiz performance and misconceptions")
        try:
            result = await analyzer.analyze_gaps(
                user_id,
                time_range,
                topic_ids=topic_ids or None,
                completed_only=completed_only,
                persist=persist,
            )
        except GapAnalysisServiceError as exc:
            raise _service_failure(exc) from exc
        progress(95, "saving", "Gap report saved" if persist else "Gap analysis finished")
        return {
            "gap_report_id": str(result.gap_report_id) if result.gap_report_id else None,
            "generated_at": _iso(result.generated_at),
            "has_data": result.has_data,
            "overall_score_pct": result.overall_score_pct,
            "weak_topic_ids": _strings(result.weak_topic_ids),
            "medium_topic_ids": _strings(result.medium_topic_ids),
            "strong_topic_ids": _strings(result.strong_topic_ids),
            "insufficient_topic_ids": _strings(result.insufficient_topic_ids),
            "warnings": _strings(result.warnings),
            "persisted": persist,
            "status": STATUS_COMPLETED,
        }


@celery_app.task(name=TASK_GENERATE_GAP_ANALYSIS, bind=True)
def generate_gap_analysis_async(
    self,
    user_id: str,
    topic_ids: Optional[list[str]] = None,
    since: Optional[str] = None,
    until: Optional[str] = None,
    completed_only: bool = False,
) -> dict[str, Any]:
    """Run the gap analysis for ``user_id``.

    The report is stored (and so becomes the user's latest report) only when
    no filter is given. ``since`` and ``until`` are ISO 8601 datetimes.

    Returns ``{"gap_report_id" (None when not stored), "generated_at",
    "has_data", "overall_score_pct", "weak_topic_ids", "medium_topic_ids",
    "strong_topic_ids", "insufficient_topic_ids", "warnings", "persisted",
    "status"}``.

    Raises:
        TaskFailedError: invalid request or unknown topics.
        TransientTaskError: temporary failure; retried with backoff.
    """
    uid = _parse_uuid(user_id, "user id")
    start = _parse_datetime(since, "start of the time range")
    end = _parse_datetime(until, "end of the time range")
    progress = _progress_for(self)
    progress(5, "started", "Gap analysis started")
    return run_async(
        _generate_gap_analysis(uid, topic_ids, start, end, bool(completed_only), progress)
    )


# --------------------------------------------------------------------------- #
# Revision plan (Req 6.1)
# --------------------------------------------------------------------------- #


async def _generate_revision_plan(
    user_id: uuid.UUID,
    time_available: int,
    gap_report_id: Optional[uuid.UUID],
    exam_date: Optional[str],
    start_date: Optional[str],
    daily_minutes: Optional[int],
    progress: ProgressFn,
) -> dict[str, Any]:
    from backend.ai.plan_generator import RevisionPlanServiceError
    from backend.services.plan_service import build_plan_generator

    async with task_session() as session:
        generator = build_plan_generator(session)
        progress(20, "planning", "Prioritizing topics and scheduling study sessions")
        try:
            result = await generator.generate_plan(
                user_id,
                gap_report_id,
                exam_date=exam_date,
                total_minutes=time_available,
                start_date=start_date,
                daily_minutes=daily_minutes,
            )
        except RevisionPlanServiceError as exc:
            raise _service_failure(exc) from exc
        progress(95, "saving", "Revision plan saved")
        return {
            "plan_id": str(result.plan_id),
            "gap_report_id": str(result.gap_report_id) if result.gap_report_id else None,
            "plan_status": result.status.value,
            "revision": result.revision,
            "total_minutes": result.total_minutes,
            "estimated_completion_date": _iso(result.estimated_completion_date),
            "activity_count": len(result.activities),
            "topic_count": len(result.plan.get("topics") or []),
            "warnings": _strings(result.warnings),
            "status": STATUS_COMPLETED,
        }


@celery_app.task(name=TASK_GENERATE_REVISION_PLAN, bind=True)
def generate_revision_plan_async(
    self,
    user_id: str,
    time_available: int,
    gap_report_id: Optional[str] = None,
    exam_date: Optional[str] = None,
    start_date: Optional[str] = None,
    daily_minutes: Optional[int] = None,
) -> dict[str, Any]:
    """Generate and store a revision plan for ``user_id``.

    Args:
        user_id: the student.
        time_available: total study minutes.
        gap_report_id: gap report to plan from; default: the user's latest.
        exam_date, start_date: ISO dates (``YYYY-MM-DD``).
        daily_minutes: daily study limit.

    Returns ``{"plan_id", "gap_report_id", "plan_status", "revision",
    "total_minutes", "estimated_completion_date", "activity_count",
    "topic_count", "warnings", "status"}``.

    Raises:
        TaskFailedError: invalid request or no gap report.
        TransientTaskError: temporary failure; retried with backoff.
    """
    uid = _parse_uuid(user_id, "user id")
    report_id = _parse_uuid(gap_report_id, "gap report id") if gap_report_id else None
    progress = _progress_for(self)
    progress(5, "started", "Revision plan generation started")
    return run_async(
        _generate_revision_plan(
            uid, time_available, report_id, exam_date, start_date, daily_minutes, progress
        )
    )


__all__ = [
    "STATE_PROGRESS",
    "TASK_GENERATE_GAP_ANALYSIS",
    "TASK_GENERATE_QUIZ",
    "TASK_GENERATE_REVISION_PLAN",
    "TASK_PROCESS_DOCUMENT",
    "TaskFailedError",
    "TransientTaskError",
    "generate_gap_analysis_async",
    "generate_quiz_async",
    "generate_revision_plan_async",
    "process_document_async",
    "report_progress",
]

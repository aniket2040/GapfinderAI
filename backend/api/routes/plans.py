"""Revision plan endpoints (Req 6.1, 6.3, 6.4).

Mounted under ``/api/plans`` by ``backend.main``. All endpoints need a
bearer token; a user only ever sees and changes their own plans (the
caller's id is passed to every service call, so another user's plan or
activity id gives 404).

``POST /api/plans/generate`` (201) body::

    {
      "gap_report_id": "<uuid>" | null,   # default: the user's latest gap report
      "time_available": 600,              # required, total study minutes, 1..100000
      "exam_date": "2025-06-01" | null,   # nothing is scheduled after it
      "start_date": "2025-05-01" | null,  # default today
      "daily_minutes": 90 | null          # daily limit, 1..1440; default derived
    }

``GET /api/plans?status=active|completed|abandoned`` (200): ``PlanListResponse``
``{"plans": [PlanSummary, ...]}``, newest first, without activities.

``GET /api/plans/{plan_id}`` (200): ``PlanResponse``.

``PUT /api/plans/{plan_id}`` (200) re-plans the remaining (not completed)
work of an active plan. The body and every field are optional; ``{}`` (or
no body) re-plans from the
latest gap report with the remaining budget::

    {
      "gap_report_id": "<uuid>" | null,
      "reanalyze": false,                 # run a new gap analysis first
      "time_available": 300 | null,       # remaining minutes, 0..100000;
                                          # default: budget minus completed minutes
      "exam_date": ..., "start_date": ..., "daily_minutes": ...
    }

The response is a ``PlanResponse`` whose ``changes`` holds the change record
(revision, topics_added, topics_removed, topic_changes, replaced_pending,
new_sessions, completed/remaining minutes, ...).

``POST /api/plans/{plan_id}/activities/{activity_id}/complete`` (200) body
(optional; may be omitted)::

    {"duration_minutes": 25 | null, "notes": "..." | null}

returns ``ActivityCompletionResponse`` ``{"activity": Activity,
"plan_status": "...", "pending_count": n, "already_completed": bool}``.
Completing an already completed activity changes nothing. When the last
pending activity is done the plan becomes ``completed``.

``PlanResponse``: ``id``, ``user_id``, ``gap_report_id``, ``status``,
``revision``, ``total_minutes``, ``estimated_completion_date``,
``created_at``, ``updated_at``, ``plan`` (the stored ``plan_data`` JSON:
topics with minutes/priority, schedule, checkpoints, progress, history,
...), ``activities`` (``Activity`` list sorted by date, unscheduled last),
``progress`` (``total``, ``completed``, ``pending``), ``warnings`` and
``changes`` (only set by ``PUT``).

``Activity``: ``id``, ``plan_id``, ``topic_id``, ``topic_name``,
``activity_type`` (study|review|practice), ``kind`` (activity|spaced_review),
``title``, ``description``, ``scheduled_date``, ``estimated_minutes``,
``duration_minutes``, ``status`` (pending|unscheduled|completed),
``completed``, ``completed_at``, ``notes``, ``revision``, ``session_id``,
``activity_ref``, ``repetition``, ``citations``, ``rationale``.

``rationale`` (Req 11.4) says why an activity is in the plan, and every
entry of ``plan["topics"]`` gets a ``rationale`` saying why the topic has
its rank and study time. They are derived from the stored plan, so older
plans have them too. The activity returned by the completion endpoint has
no ``rationale``.

Request bodies reject unknown fields. Errors use
``{"detail": {"code": "...", "message": "..."}}``:

* 404 ``PLAN_NOT_FOUND``: no such plan for the user.
* 404 ``GAP_REPORT_NOT_FOUND``: no gap report to plan from (none stored, or
  not the user's).
* 404 ``ACTIVITY_NOT_FOUND``: the activity is not in the user's plan.
* 422 ``INVALID_PLAN_REQUEST``: invalid values rejected by the planner, or
  updating a plan that is not active. Schema errors (missing
  ``time_available``, malformed UUIDs/dates, unknown fields, out-of-range
  numbers) give FastAPI's standard 422.
* 503 ``PLAN_SERVICE_UNAVAILABLE``: unexpected failure (``Retry-After``
  when a retry may help).
"""

# No ``from __future__ import annotations``: see ``quizzes.py``.

import uuid
from datetime import date, datetime
from typing import Any, Optional, Union

from fastapi import APIRouter, Body, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.ai.explainability import explain_plan_activity, explain_plan_topic
from backend.ai.plan_generator import (
    ActivityCompletionResult,
    PlanActivityNotFoundError,
    PlanGapReportNotFoundError,
    PlanNotFoundError,
    PlanValidationError,
    RevisionPlanGenerator,
    RevisionPlanResult,
    RevisionPlanServiceError,
    StudyActivityView,
)
from backend.api.dependencies import get_current_user, require_permission
from backend.core.logging import get_logger
from backend.core.metrics import record_event
from backend.core.permissions import Permission
from backend.core.sanitization import sanitize_text
from backend.models.analytics import ActivityType, PlanStatus
from backend.models.audit import AuditLogType
from backend.models.user import User
from backend.services.audit_service import audit_log
from backend.services.plan_service import get_plan_generator

logger = get_logger(__name__)

router = APIRouter(prefix="/plans", tags=["plans"])

RETRY_AFTER_SECONDS = 30
DEFAULT_PLAN_PAGE_SIZE = 100
MAX_PLAN_PAGE_SIZE = 200
MAX_TOTAL_MINUTES = 100_000
MAX_DAILY_MINUTES = 24 * 60
MAX_NOTES_LENGTH = 2000

JsonObject = dict[str, Any]


# --------------------------------------------------------------------------- #
# Request models
# --------------------------------------------------------------------------- #


class PlanGenerateRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "time_available": 600,
                    "exam_date": "2025-06-01",
                    "start_date": "2025-05-01",
                    "daily_minutes": 90,
                }
            ]
        },
    )

    gap_report_id: Optional[uuid.UUID] = Field(
        default=None, description="Gap report to plan from. Default: the user's latest."
    )
    # Total study time in minutes
    time_available: int = Field(
        ..., ge=1, le=MAX_TOTAL_MINUTES, description="Total study time in minutes."
    )
    exam_date: Optional[date] = Field(
        default=None, description="Nothing is scheduled after this date."
    )
    start_date: Optional[date] = Field(default=None, description="Default: today.")
    daily_minutes: Optional[int] = Field(
        default=None, ge=1, le=MAX_DAILY_MINUTES, description="Daily study limit in minutes."
    )


class PlanUpdateRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [{"reanalyze": True, "time_available": 300, "daily_minutes": 60}]
        },
    )

    gap_report_id: Optional[uuid.UUID] = None
    reanalyze: bool = False
    # Remaining study time in minutes
    time_available: Optional[int] = Field(default=None, ge=0, le=MAX_TOTAL_MINUTES)
    exam_date: Optional[date] = None
    start_date: Optional[date] = None
    daily_minutes: Optional[int] = Field(default=None, ge=1, le=MAX_DAILY_MINUTES)


class ActivityCompleteRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"duration_minutes": 25, "notes": "Reviewed chapter 3."}]},
    )

    # Actual minutes spent; replaces the estimate
    duration_minutes: Optional[int] = Field(default=None, ge=0, le=MAX_DAILY_MINUTES)
    notes: Optional[str] = Field(default=None, max_length=MAX_NOTES_LENGTH)

    @field_validator("notes")
    @classmethod
    def _clean_notes(cls, value: Optional[str]) -> Optional[str]:
        # Strips control characters and HTML-escapes the notes (XSS).
        if value is None:
            return None
        return sanitize_text(value, multiline=True, max_length=MAX_NOTES_LENGTH)


# --------------------------------------------------------------------------- #
# Response models
# --------------------------------------------------------------------------- #


class Activity(BaseModel):
    id: uuid.UUID
    plan_id: Optional[uuid.UUID] = None
    topic_id: uuid.UUID
    topic_name: Optional[str] = None
    activity_type: ActivityType
    kind: str
    title: str
    description: str
    scheduled_date: Optional[date] = None
    estimated_minutes: int
    # Estimate while pending, actual minutes once completed
    duration_minutes: Optional[int] = None
    status: str
    completed: bool
    completed_at: Optional[datetime] = None
    notes: Optional[str] = None
    revision: int
    session_id: Optional[str] = None
    activity_ref: Optional[str] = None
    repetition: int = 0
    citations: list[JsonObject] = Field(default_factory=list)
    # Why this activity is in the plan (Req 11.4)
    rationale: Optional[str] = None


class PlanProgress(BaseModel):
    total: int
    completed: int
    pending: int


class PlanResponse(BaseModel):
    id: uuid.UUID
    user_id: uuid.UUID
    gap_report_id: Optional[uuid.UUID] = None
    status: PlanStatus
    revision: int
    total_minutes: int
    estimated_completion_date: Optional[date] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    # Stored plan_data: topics, schedule, checkpoints, progress, history, ...
    plan: JsonObject
    activities: list[Activity]
    progress: PlanProgress
    warnings: list[str]
    # Change record of this update (PUT only)
    changes: Optional[JsonObject] = None


class PlanSummary(BaseModel):
    id: uuid.UUID
    gap_report_id: Optional[uuid.UUID] = None
    status: PlanStatus
    revision: int
    total_minutes: int
    estimated_completion_date: Optional[date] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    exam_date: Optional[str] = None
    topic_count: int
    # plan_data["progress"]: completed_activities, completed_minutes, remaining_minutes
    progress: Optional[JsonObject] = None


class PlanListResponse(BaseModel):
    plans: list[PlanSummary]


class ActivityCompletionResponse(BaseModel):
    activity: Activity
    plan_status: PlanStatus
    pending_count: int
    already_completed: bool


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _error(
    status_code: int, code: str, message: str, headers: Optional[dict[str, str]] = None
) -> HTTPException:
    return HTTPException(
        status_code=status_code, detail={"code": code, "message": message}, headers=headers
    )


def _map_error(exc: RevisionPlanServiceError) -> HTTPException:
    if isinstance(exc, PlanGapReportNotFoundError):
        return _error(status.HTTP_404_NOT_FOUND, "GAP_REPORT_NOT_FOUND", exc.user_message)
    if isinstance(exc, PlanActivityNotFoundError):
        return _error(status.HTTP_404_NOT_FOUND, "ACTIVITY_NOT_FOUND", exc.user_message)
    if isinstance(exc, PlanNotFoundError):
        return _error(status.HTTP_404_NOT_FOUND, "PLAN_NOT_FOUND", exc.user_message)
    if isinstance(exc, PlanValidationError):
        return _error(
            status.HTTP_422_UNPROCESSABLE_ENTITY, "INVALID_PLAN_REQUEST", exc.user_message
        )
    headers = {"Retry-After": str(RETRY_AFTER_SECONDS)} if exc.retryable else None
    return _error(
        status.HTTP_503_SERVICE_UNAVAILABLE, "PLAN_SERVICE_UNAVAILABLE", exc.user_message,
        headers,
    )


def _topic_rationales(plan: JsonObject) -> dict[str, str]:
    """Add ``rationale`` to each topic of ``plan`` (in place) and return them by topic id."""
    topics = [t for t in plan.get("topics") or [] if isinstance(t, dict)]
    rationales: dict[str, str] = {}
    for topic in topics:
        text = topic.get("rationale")
        if not isinstance(text, str) or not text:
            text = explain_plan_topic(topic, len(topics))
            topic["rationale"] = text
        if topic.get("topic_id"):
            rationales[str(topic["topic_id"])] = text
    return rationales


def _activity(view: StudyActivityView, rationales: Optional[dict[str, str]] = None) -> Activity:
    topic_rationale = (rationales or {}).get(str(view.topic_id))
    return Activity(
        id=view.id, plan_id=view.plan_id, topic_id=view.topic_id, topic_name=view.topic_name,
        activity_type=view.activity_type, kind=view.kind, title=view.title,
        description=view.description, scheduled_date=view.scheduled_date,
        estimated_minutes=view.estimated_minutes, duration_minutes=view.duration_minutes,
        status=view.status, completed=view.completed, completed_at=view.completed_at,
        notes=view.notes, revision=view.revision, session_id=view.session_id,
        activity_ref=view.activity_ref, repetition=view.repetition,
        citations=[dict(c) for c in view.citations],
        rationale=(
            explain_plan_activity(
                kind=view.kind, activity_type=view.activity_type,
                repetition=view.repetition, topic_rationale=topic_rationale,
            )
            if rationales is not None
            else None
        ),
    )


def _plan_response(result: RevisionPlanResult) -> PlanResponse:
    # Copy the topics so the stored plan data is not changed
    plan = {**(result.plan or {})}
    if "topics" in plan:
        plan["topics"] = [dict(t) if isinstance(t, dict) else t for t in plan["topics"] or []]
    rationales = _topic_rationales(plan)
    activities = [_activity(a, rationales) for a in result.activities]
    completed = sum(1 for a in activities if a.completed)
    return PlanResponse(
        id=result.plan_id, user_id=result.user_id, gap_report_id=result.gap_report_id,
        status=result.status, revision=result.revision, total_minutes=result.total_minutes,
        estimated_completion_date=result.estimated_completion_date,
        created_at=result.created_at, updated_at=result.updated_at,
        plan=plan, activities=activities,
        progress=PlanProgress(total=len(activities), completed=completed,
                              pending=len(activities) - completed),
        warnings=list(result.warnings), changes=result.changes,
    )


def _plan_summary(result: RevisionPlanResult) -> PlanSummary:
    data = result.plan or {}
    progress = data.get("progress")
    exam = data.get("exam_date")
    return PlanSummary(
        id=result.plan_id, gap_report_id=result.gap_report_id, status=result.status,
        revision=result.revision, total_minutes=result.total_minutes,
        estimated_completion_date=result.estimated_completion_date,
        created_at=result.created_at, updated_at=result.updated_at,
        exam_date=str(exam) if exam is not None else None,
        topic_count=len(data.get("topics") or []),
        progress=dict(progress) if isinstance(progress, dict) else None,
    )


def _completion_response(result: ActivityCompletionResult) -> ActivityCompletionResponse:
    return ActivityCompletionResponse(
        activity=_activity(result.activity), plan_status=result.plan_status,
        pending_count=result.pending_count, already_completed=result.already_completed,
    )


_ERROR_RESPONSES: dict[Union[int, str], dict[str, Any]] = {
    404: {"description": "The plan, activity or gap report was not found"},
    422: {"description": "Invalid request"},
    503: {"description": "Revision planning is temporarily unavailable"},
}


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #


@router.post("/generate", response_model=PlanResponse, status_code=status.HTTP_201_CREATED,
             responses=_ERROR_RESPONSES)
@require_permission(Permission.WRITE_OWN_DATA)
async def generate_plan(
    request: PlanGenerateRequest,
    current_user: User = Depends(get_current_user),
    service: RevisionPlanGenerator = Depends(get_plan_generator),
) -> PlanResponse:
    """Generate and store a revision plan from a gap report (Req 6.1, 6.3)."""
    # Read the id up front: a failed call rolls back the shared session,
    # which expires ``current_user``.
    user_id = current_user.id
    try:
        result = await service.generate_plan(
            user_id, request.gap_report_id, exam_date=request.exam_date,
            total_minutes=request.time_available, start_date=request.start_date,
            daily_minutes=request.daily_minutes,
        )
    except RevisionPlanServiceError as exc:
        logger.info("Plan generation failed for user %s: %s", user_id, type(exc).__name__)
        record_event("revision_plans", "failure")
        raise _map_error(exc) from None
    record_event("revision_plans", "success")
    return _plan_response(result)


@router.get("", response_model=PlanListResponse, responses=_ERROR_RESPONSES)
@require_permission(Permission.READ_OWN_DATA)
async def list_plans(
    plan_status: Optional[PlanStatus] = Query(None, alias="status"),
    limit: int = Query(DEFAULT_PLAN_PAGE_SIZE, ge=1, le=MAX_PLAN_PAGE_SIZE,
                       description="Maximum number of plans to return."),
    offset: int = Query(0, ge=0, description="Number of newest plans to skip."),
    current_user: User = Depends(get_current_user),
    service: RevisionPlanGenerator = Depends(get_plan_generator),
) -> PlanListResponse:
    """The user's plans, newest first. Page with ``limit`` and ``offset``."""
    user_id = current_user.id
    try:
        results = await service.list_plans(user_id, plan_status, limit=limit, offset=offset)
    except RevisionPlanServiceError as exc:
        raise _map_error(exc) from None
    return PlanListResponse(plans=[_plan_summary(r) for r in results])


@router.get("/{plan_id}", response_model=PlanResponse, responses=_ERROR_RESPONSES)
@audit_log(
    AuditLogType.RESOURCE_ACCESS,
    "revision_plan.read",
    component="plans",
    resource_type="revision_plan",
    resource_id="plan_id",
    include=("plan_id",),
    capture_output=False,
)
@require_permission(Permission.READ_OWN_DATA)
async def get_plan(
    plan_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    service: RevisionPlanGenerator = Depends(get_plan_generator),
) -> PlanResponse:
    """One of the user's plans with its activities (Req 6.3)."""
    user_id = current_user.id
    try:
        result = await service.get_plan(plan_id, user_id)
    except RevisionPlanServiceError as exc:
        raise _map_error(exc) from None
    return _plan_response(result)


@router.put("/{plan_id}", response_model=PlanResponse, responses=_ERROR_RESPONSES)
@require_permission(Permission.WRITE_OWN_DATA)
async def update_plan(
    plan_id: uuid.UUID,
    request: Optional[PlanUpdateRequest] = Body(None),
    current_user: User = Depends(get_current_user),
    service: RevisionPlanGenerator = Depends(get_plan_generator),
) -> PlanResponse:
    """Re-plan the remaining work of an active plan (Req 6.4)."""
    user_id = current_user.id
    request = request or PlanUpdateRequest()
    try:
        result = await service.update_plan(
            plan_id, request.gap_report_id, user_id=user_id, reanalyze=request.reanalyze,
            total_minutes=request.time_available, exam_date=request.exam_date,
            start_date=request.start_date, daily_minutes=request.daily_minutes,
        )
    except RevisionPlanServiceError as exc:
        logger.info("Plan update failed for user %s: %s", user_id, type(exc).__name__)
        raise _map_error(exc) from None
    return _plan_response(result)


@router.post("/{plan_id}/activities/{activity_id}/complete",
             response_model=ActivityCompletionResponse, responses=_ERROR_RESPONSES)
@require_permission(Permission.WRITE_OWN_DATA)
async def complete_activity(
    plan_id: uuid.UUID,
    activity_id: uuid.UUID,
    request: Optional[ActivityCompleteRequest] = Body(None),
    current_user: User = Depends(get_current_user),
    service: RevisionPlanGenerator = Depends(get_plan_generator),
) -> ActivityCompletionResponse:
    """Mark an activity of the user's plan as done (Req 6.4)."""
    user_id = current_user.id
    body = request or ActivityCompleteRequest()
    try:
        result = await service.complete_activity(
            plan_id, activity_id, user_id,
            duration_minutes=body.duration_minutes, notes=body.notes,
        )
    except RevisionPlanServiceError as exc:
        raise _map_error(exc) from None
    return _completion_response(result)

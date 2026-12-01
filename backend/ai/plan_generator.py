"""Revision Plan Generator service (design: "7. Revision Plan Generator Component").

``RevisionPlanGenerator`` implements ``IRevisionPlanGenerator`` on top of the
revision planning LangGraph workflow (``backend.ai.workflows.plan_workflow``).
The compiled graph is built on first use and reused. The workflow only reads;
this service saves the plan and commits.

Entry points
------------
* ``generate_plan(user_id, gap_report=None, time_available=None,
  exam_date=None, *, total_minutes=None, start_date=None,
  daily_minutes=None)``: plans from a gap report (a ``GapReport`` row, its
  id, or None for the user's latest report) and stores one ``RevisionPlan``
  plus one ``StudyActivity`` row per scheduled session and per unscheduled
  activity, in one transaction. Study time is ``total_minutes`` or
  ``time_available`` (a ``timedelta``); one of them is required.
* ``update_plan(plan_id, new_gap_report=None, *, user_id=None, ...)``:
  re-plans the remaining work of an active plan in place (same plan id,
  Req 6.4). See "Plan updates". API callers pass ``user_id`` so another
  user's plan is not found; without it the plan's owner is used.
* ``complete_activity(plan_id, activity_id, user_id, *, duration_minutes=None,
  notes=None, completed_at=None)``: marks one activity done (idempotent).
  When no activity of an active plan is left, the plan becomes
  ``PlanStatus.COMPLETED``.
* ``get_plan(plan_id, user_id)`` and ``list_plans(user_id, status=None)``:
  read access for the API (task 18.1). Nothing is written.

All methods are user scoped: a plan, activity or gap report of another user
is reported as not found.

Stored data
-----------
``RevisionPlan.plan_data`` (JSON-safe, ``PLAN_DATA_VERSION``)::

    version, revision (1 for a new plan, +1 per update), gap_report_id,
    total_minutes (minutes planned in this revision), start_date, exam_date,
    daily_minutes (the requested limit or None), daily_capacity_minutes,
    last_study_date, estimated_completion_date,
    topics: [{topic_id, topic_name, level, score_pct, importance, priority,
              weakness, rank, order, minutes, share, prerequisite_ids}],
    has_dependencies, dependencies {topic_id: [prerequisite ids]},
    broken_dependencies [[prerequisite, dependent]],
    materials, activities, schedule, unscheduled_activities, checkpoints
      (the ``*_to_dict`` forms of ``backend.ai.plan``), warnings,
    progress: {completed_activities, completed_minutes, remaining_minutes},
    history: [change records, see below]

``RevisionPlan.total_time_minutes`` is the plan's whole study budget:
minutes already completed plus the minutes planned in the current revision.

``StudyActivity`` rows: ``topic_id``, ``activity_type``, ``scheduled_date``
(None for activities that do not fit before the exam), ``duration_minutes``
(the estimate while pending; the actual minutes once completed, when
given), ``completed_at`` and ``notes``. ``metadata`` holds ``kind``
(``activity`` or ``spaced_review``), ``title``, ``description``,
``estimated_minutes``, ``topic_name``, ``session_id`` / ``activity_id`` (the
workflow ids, unique within a revision), ``revision``, ``position``,
``repetition``, ``interval_days``, ``compressed``, ``citations`` and
``unscheduled``. The status is derived: ``completed`` (``completed_at`` set),
``unscheduled`` (no date) or ``pending``.

Plan updates (Req 6.4)
----------------------
``update_plan`` keeps the completed activities and replaces the pending
ones:

1. The gap report is ``new_gap_report`` when given, else, with
   ``reanalyze=True``, a new gap analysis (needs the ``gap_analyzer``
   passed to the constructor; it stores and commits its report first), else
   the user's latest stored report. New quiz results reach the plan through
   that report: topics that improved get a lower priority and less time,
   topics that became strong leave the plan.
2. Remaining time: ``total_minutes`` / ``time_available`` when given, else
   ``total_time_minutes`` minus the minutes of completed ``activity``
   sessions (spaced reviews are extra time and not counted), at least 0.
3. ``exam_date`` and ``daily_minutes`` default to the plan's values; the
   start date defaults to today (``clock``).
4. The workflow runs again; pending and unscheduled rows are deleted, the
   new sessions are inserted with the next revision number, and
   ``plan_data`` is replaced, keeping ``history`` plus one new change
   record::

       revision, updated_at, gap_report_id {"from", "to"},
       completed_activities, completed_minutes, remaining_minutes,
       replaced_pending, new_sessions, topics_added, topics_removed,
       topic_changes [{topic_id, topic_name, level_before, level_after,
                       score_before, score_after, minutes_before, minutes_after}]

   ``topic_changes`` lists topics in both revisions whose level, score or
   minutes changed. When no session is left pending and some were
   completed, the plan becomes ``COMPLETED``.

Only ``ACTIVE`` plans can be updated.

Errors (``RevisionPlanServiceError``, ``user_message`` is safe to show)
----------------------------------------------------------------------
* ``PlanValidationError``: malformed ids, missing or negative study time,
  bad dates (including an exam date before the start date), bad
  ``daily_minutes`` / ``duration_minutes``, updating a plan that is not
  active. Not retried.
* ``PlanNotFoundError``: unknown plan or another user's. Subclasses:
  ``PlanGapReportNotFoundError`` (no gap report, or not the user's) and
  ``PlanActivityNotFoundError``. Not retried.
* ``PlanUnavailableError``: unexpected failure (database or similar).
  Retried with exponential backoff (``sleep`` is injectable), after a
  rollback; ``retryable=True``.

Requirements: 6.1 (priority), 6.2 (time allocation), 6.3 (activities with
estimated time), 6.4 (updates from progress), 6.5 (spaced repetition),
6.6 (dependencies), 10.1 (LangGraph orchestration).
"""

from __future__ import annotations

import asyncio
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from enum import Enum
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence, Union

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.ai.plan.activities import (
    DEFAULT_ACTIVITY_CONFIG,
    ActivityConfig,
    PlannedActivity,
    activity_to_dict,
    materials_to_dict,
)
from backend.ai.plan.prioritization import DEFAULT_CONFIG, PrioritizationConfig, TopicAllocation
from backend.ai.plan.scheduling import (
    DEFAULT_SCHEDULING_CONFIG,
    KIND_ACTIVITY,
    MSG_EXAM_DATE_PASSED,
    ScheduledSession,
    SchedulingConfig,
    checkpoint_to_dict,
    parse_date,
    session_to_dict,
)
from backend.ai.workflows import plan_workflow as wf
from backend.core.logging import get_logger
from backend.models.analytics import ActivityType, GapReport, PlanStatus, RevisionPlan, StudyActivity
from backend.models.audit import AuditLogType
from backend.services.audit_service import audit_log

logger = get_logger(__name__)

IdLike = Union[str, uuid.UUID]
GapReportRef = Union[GapReport, str, uuid.UUID, None]

PLAN_DATA_VERSION = 1

MSG_INVALID_REQUEST = wf.MSG_INVALID_REQUEST
MSG_GAP_REPORT_NOT_FOUND = wf.MSG_GAP_REPORT_NOT_FOUND
MSG_NO_GAP_REPORT = (
    "No gap report is available yet. Take a quiz and run a gap analysis first."
)
MSG_PLAN_NOT_FOUND = "The revision plan was not found."
MSG_ACTIVITY_NOT_FOUND = "The study activity was not found."
MSG_PLAN_NOT_ACTIVE = "Only active revision plans can be updated."
MSG_TIME_REQUIRED = "Please give the total study time available for the plan."
MSG_INTERNAL = "Revision planning failed due to an internal error. Please try again later."

STATUS_PENDING = "pending"
STATUS_COMPLETED = "completed"
STATUS_UNSCHEDULED = "unscheduled"


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class RevisionPlanServiceError(Exception):
    """Revision planning failed. ``user_message`` is safe to show."""

    def __init__(self, user_message: str, *, retryable: bool = False) -> None:
        super().__init__(user_message)
        self.user_message = user_message
        self.retryable = retryable


class PlanValidationError(RevisionPlanServiceError):
    """Malformed request (ids, time, dates, limits) or a plan that is not active."""


class PlanNotFoundError(RevisionPlanServiceError):
    """The plan does not exist for the user."""


class PlanGapReportNotFoundError(PlanNotFoundError):
    """No gap report to plan from (none stored, or not the user's)."""


class PlanActivityNotFoundError(PlanNotFoundError):
    """The activity does not exist in the user's plan."""


class PlanUnavailableError(RevisionPlanServiceError):
    """Unexpected failure (database or similar); may go away on retry."""


# --------------------------------------------------------------------------- #
# Values
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class StudyActivityView:
    """A stored ``StudyActivity`` of a plan as plain values."""

    id: uuid.UUID
    plan_id: Optional[uuid.UUID]
    topic_id: uuid.UUID
    topic_name: Optional[str]
    activity_type: ActivityType
    kind: str  # activity | spaced_review
    title: str
    description: str
    scheduled_date: Optional[date]
    estimated_minutes: int
    duration_minutes: Optional[int]  # estimate while pending, actual once completed
    completed_at: Optional[datetime]
    notes: Optional[str]
    revision: int
    session_id: Optional[str] = None
    activity_ref: Optional[str] = None  # workflow activity id (act-n)
    repetition: int = 0
    citations: tuple[dict[str, Any], ...] = ()

    @property
    def status(self) -> str:
        if self.completed_at is not None:
            return STATUS_COMPLETED
        return STATUS_UNSCHEDULED if self.scheduled_date is None else STATUS_PENDING

    @property
    def completed(self) -> bool:
        return self.completed_at is not None


@dataclass(frozen=True)
class RevisionPlanResult:
    """A stored plan with its activities.

    ``plan`` is ``RevisionPlan.plan_data``; ``activities`` are the
    ``StudyActivity`` rows sorted by date (unscheduled last), revision and
    position. ``changes`` is the change record of the last ``update_plan``
    call (None for ``generate_plan``, ``get_plan``). ``state`` is the final
    workflow state when the workflow ran in this call (typed objects:
    ``allocations``, ``schedule``, ...), else None.
    """

    plan_id: uuid.UUID
    user_id: uuid.UUID
    gap_report_id: Optional[uuid.UUID]
    status: PlanStatus
    revision: int
    total_minutes: int
    estimated_completion_date: Optional[date]
    created_at: Optional[datetime]
    updated_at: Optional[datetime]
    plan: dict[str, Any]
    activities: list[StudyActivityView] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    changes: Optional[dict[str, Any]] = None
    state: Optional[dict[str, Any]] = field(default=None, repr=False, compare=False)

    @property
    def id(self) -> uuid.UUID:
        """Alias of ``plan_id`` (the ``RevisionPlan`` row id)."""
        return self.plan_id

    @property
    def pending_activities(self) -> list[StudyActivityView]:
        return [a for a in self.activities if not a.completed]

    @property
    def completed_activities(self) -> list[StudyActivityView]:
        return [a for a in self.activities if a.completed]


def _audit_plan_output(result: RevisionPlanResult) -> dict[str, Any]:
    """What the audit trail keeps of a revision plan (Req 11.4, 11.6)."""
    return {
        "plan_id": result.plan_id,
        "gap_report_id": result.gap_report_id,
        "status": result.status,
        "revision": result.revision,
        "total_minutes": result.total_minutes,
        "estimated_completion_date": result.estimated_completion_date,
        "topic_ids": [t.get("topic_id") for t in (result.plan or {}).get("topics") or []],
        "activities": len(result.activities),
        "warnings": result.warnings,
        "changes": result.changes,
    }


@dataclass(frozen=True)
class ActivityCompletionResult:
    """Outcome of ``complete_activity``.

    ``already_completed`` is True when the activity was done before (nothing
    changed). ``pending_count`` counts the plan's activities not yet done.
    """

    activity: StudyActivityView
    plan_status: PlanStatus
    pending_count: int
    already_completed: bool = False


# --------------------------------------------------------------------------- #
# Interface
# --------------------------------------------------------------------------- #


class IRevisionPlanGenerator(ABC):
    @abstractmethod
    async def generate_plan(
        self,
        user_id: IdLike,
        gap_report: GapReportRef,
        time_available: Optional[timedelta],
        exam_date: Optional[date] = None,
    ) -> RevisionPlanResult:
        """Generate and store a personalized revision plan.

        Args:
            user_id: User ID
            gap_report: Gap analysis to plan from (row, id, or None: latest)
            time_available: Total study time available
            exam_date: Optional exam date for deadline-aware planning

        Returns:
            The stored plan with scheduled activities and time allocations.
        """

    @abstractmethod
    async def update_plan(
        self,
        plan_id: IdLike,
        new_gap_report: GapReportRef = None,
    ) -> RevisionPlanResult:
        """Re-plan the remaining work of an existing plan based on new progress."""


# --------------------------------------------------------------------------- #
# Parsing and serialization
# --------------------------------------------------------------------------- #


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _parse_id(value: Any) -> uuid.UUID:
    try:
        return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))
    except (ValueError, AttributeError, TypeError):
        raise PlanValidationError(MSG_INVALID_REQUEST) from None


def _parse_date(value: Any) -> Optional[date]:
    try:
        return parse_date(value)
    except (TypeError, ValueError):
        raise PlanValidationError(MSG_INVALID_REQUEST) from None


def _parse_minutes(value: Any, *, allow_zero: bool) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < (0 if allow_zero else 1):
        raise PlanValidationError(MSG_INVALID_REQUEST)
    return value


def _study_minutes(total_minutes: Any, time_available: Any) -> Optional[int]:
    """Minutes from ``total_minutes`` or ``time_available``; None when neither."""
    if total_minutes is not None:
        return _parse_minutes(total_minutes, allow_zero=True)
    if time_available is None:
        return None
    if not isinstance(time_available, timedelta) or time_available < timedelta(0):
        raise PlanValidationError(MSG_INVALID_REQUEST)
    return int(time_available.total_seconds() // 60)


def _json(value: Any) -> Any:
    """UUID/date/datetime -> str, Enum -> value, containers recursively."""
    if isinstance(value, Enum):
        return _json(value.value)
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(_json(k)): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Not JSON-serialisable: {type(value).__name__}")


def allocation_to_dict(a: TopicAllocation, order: int,
                       dependencies: Mapping[uuid.UUID, Any]) -> dict[str, Any]:
    pt, pr = a.topic.topic, a.topic
    return {
        "topic_id": str(pt.topic_id), "topic_name": pt.name, "level": str(pt.level),
        "score_pct": pt.score_pct, "importance": pt.importance, "priority": pr.priority,
        "weakness": pr.weakness, "rank": pr.rank, "order": order, "minutes": a.minutes,
        "share": a.share,
        "prerequisite_ids": sorted(str(p) for p in dependencies.get(pt.topic_id) or ()),
    }


def build_plan_data(state: Mapping[str, Any], *, revision: int,
                    daily_minutes: Optional[int]) -> dict[str, Any]:
    """JSON-safe ``plan_data`` from a finished workflow state (no progress/history)."""
    deps = state.get("dependencies") or {}
    allocations = list(state.get("allocations") or [])
    return _json({
        "version": PLAN_DATA_VERSION,
        "revision": revision,
        "gap_report_id": state.get("gap_report_id"),
        "total_minutes": int(state.get("total_minutes") or 0),
        "start_date": state.get("start_date"),
        "exam_date": state.get("exam_date"),
        "daily_minutes": daily_minutes,
        "daily_capacity_minutes": state.get("daily_capacity_minutes"),
        "last_study_date": state.get("last_study_date"),
        "estimated_completion_date": state.get("estimated_completion_date"),
        "topics": [allocation_to_dict(a, i, deps) for i, a in enumerate(allocations, 1)],
        "has_dependencies": bool(state.get("has_dependencies")),
        "dependencies": {k: sorted(str(p) for p in v) for k, v in deps.items() if v},
        "broken_dependencies": [list(e) for e in state.get("broken_dependencies") or []],
        "materials": [materials_to_dict(m) for m in (state.get("materials") or {}).values()],
        "activities": [activity_to_dict(a) for a in state.get("activities") or []],
        "schedule": [session_to_dict(s) for s in state.get("schedule") or []],
        "unscheduled_activities": [activity_to_dict(a)
                                   for a in state.get("unscheduled_activities") or []],
        "checkpoints": [checkpoint_to_dict(c) for c in state.get("checkpoints") or []],
        "warnings": list(state.get("warnings") or []),
    })


def _session_row(s: ScheduledSession, *, user_id: uuid.UUID, plan_id: uuid.UUID,
                 revision: int, position: int) -> StudyActivity:
    data = session_to_dict(s)
    return StudyActivity(
        id=uuid.uuid4(), user_id=user_id, plan_id=plan_id, topic_id=s.topic_id,
        activity_type=s.activity_type, scheduled_date=s.scheduled_date,
        duration_minutes=s.estimated_minutes,
        metadata_={
            "kind": s.kind, "title": s.title, "description": s.description,
            "estimated_minutes": s.estimated_minutes, "topic_name": s.topic_name,
            "session_id": s.id, "activity_id": s.activity_id, "revision": revision,
            "position": position, "repetition": s.repetition,
            "interval_days": s.interval_days, "compressed": s.compressed,
            "citations": data["citations"], "unscheduled": False,
        },
    )


def _unscheduled_row(a: PlannedActivity, *, user_id: uuid.UUID, plan_id: uuid.UUID,
                     revision: int, position: int) -> StudyActivity:
    data = activity_to_dict(a)
    return StudyActivity(
        id=uuid.uuid4(), user_id=user_id, plan_id=plan_id, topic_id=a.topic_id,
        activity_type=a.activity_type, scheduled_date=None,
        duration_minutes=a.estimated_minutes,
        metadata_={
            "kind": KIND_ACTIVITY, "title": a.title, "description": a.description,
            "estimated_minutes": a.estimated_minutes, "topic_name": a.topic_name,
            "session_id": None, "activity_id": a.id, "revision": revision,
            "position": position, "repetition": 0, "interval_days": None,
            "compressed": False, "citations": data["citations"], "unscheduled": True,
        },
    )


def activity_rows(state: Mapping[str, Any], *, user_id: uuid.UUID, plan_id: uuid.UUID,
                  revision: int) -> list[StudyActivity]:
    """One row per scheduled session, then one per unscheduled activity."""
    rows = [_session_row(s, user_id=user_id, plan_id=plan_id, revision=revision, position=i)
            for i, s in enumerate(state.get("schedule") or [])]
    start = len(rows)
    rows += [_unscheduled_row(a, user_id=user_id, plan_id=plan_id, revision=revision,
                              position=start + i)
             for i, a in enumerate(state.get("unscheduled_activities") or [])]
    return rows


def activity_view(row: StudyActivity) -> StudyActivityView:
    m = dict(row.metadata_ or {})
    estimated = m.get("estimated_minutes")
    return StudyActivityView(
        id=row.id, plan_id=row.plan_id, topic_id=row.topic_id,
        topic_name=m.get("topic_name"), activity_type=ActivityType(row.activity_type),
        kind=str(m.get("kind") or KIND_ACTIVITY), title=str(m.get("title") or ""),
        description=str(m.get("description") or ""), scheduled_date=row.scheduled_date,
        estimated_minutes=int(estimated if estimated is not None else row.duration_minutes or 0),
        duration_minutes=row.duration_minutes, completed_at=row.completed_at,
        notes=row.notes, revision=int(m.get("revision") or 1),
        session_id=m.get("session_id"), activity_ref=m.get("activity_id"),
        repetition=int(m.get("repetition") or 0),
        citations=tuple(dict(c) for c in m.get("citations") or ()),
    )


def _sorted_views(rows: Sequence[StudyActivity]) -> list[StudyActivityView]:
    pairs = [(activity_view(r), int((r.metadata_ or {}).get("position") or 0)) for r in rows]
    pairs.sort(key=lambda p: (p[0].scheduled_date or date.max, p[0].revision, p[1]))
    return [v for v, _ in pairs]


def _completed_activity_minutes(rows: Sequence[StudyActivity]) -> int:
    """Minutes of completed ``activity`` sessions (actual, else the estimate)."""
    total = 0
    for r in rows:
        if r.completed_at is None or (r.metadata_ or {}).get("kind") != KIND_ACTIVITY:
            continue
        minutes = r.duration_minutes
        if minutes is None:
            minutes = (r.metadata_ or {}).get("estimated_minutes") or 0
        total += int(minutes)
    return total


def plan_changes(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    """Topics added, removed and changed between two ``plan_data`` revisions."""
    old = {t["topic_id"]: t for t in before.get("topics") or []}
    new = {t["topic_id"]: t for t in after.get("topics") or []}
    changed = []
    for tid, t in new.items():
        o = old.get(tid)
        if o is None:
            continue
        if (o.get("level"), o.get("score_pct"), o.get("minutes")) != (
                t.get("level"), t.get("score_pct"), t.get("minutes")):
            changed.append({
                "topic_id": tid, "topic_name": t.get("topic_name") or o.get("topic_name"),
                "level_before": o.get("level"), "level_after": t.get("level"),
                "score_before": o.get("score_pct"), "score_after": t.get("score_pct"),
                "minutes_before": o.get("minutes"), "minutes_after": t.get("minutes"),
            })
    return {
        "topics_added": [tid for tid in new if tid not in old],
        "topics_removed": [tid for tid in old if tid not in new],
        "topic_changes": changed,
    }


# --------------------------------------------------------------------------- #
# Service
# --------------------------------------------------------------------------- #


class RevisionPlanGenerator(IRevisionPlanGenerator):
    """``IRevisionPlanGenerator`` backed by the revision planning workflow.

    Args:
        session: database session; this service commits its writes.
        gap_analyzer: optional ``GapAnalyzer`` for ``update_plan(reanalyze=True)``.
        prioritization_config / activity_config / scheduling_config: planning
            settings passed to the workflow.
        clock: today's date (default start date of a plan or an update).
        now: current time (timestamps, default ``completed_at``).
        max_attempts / retry_base_delay / sleep: retries of unexpected failures.
    """

    def __init__(
        self,
        session: AsyncSession,
        *,
        gap_analyzer: Any = None,
        prioritization_config: PrioritizationConfig = DEFAULT_CONFIG,
        activity_config: ActivityConfig = DEFAULT_ACTIVITY_CONFIG,
        scheduling_config: SchedulingConfig = DEFAULT_SCHEDULING_CONFIG,
        clock: Callable[[], date] = date.today,
        now: Callable[[], datetime] = _utcnow,
        max_attempts: int = 3,
        retry_base_delay: float = 0.5,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self._session = session
        self._gap_analyzer = gap_analyzer
        self._deps = wf.PlanWorkflowDeps(
            session=session, prioritization_config=prioritization_config,
            activity_config=activity_config, scheduling_config=scheduling_config,
            clock=clock,
        )
        self._now = now
        self._graph: Any = None
        self._max_attempts = max_attempts
        self._retry_base_delay = retry_base_delay
        self._sleep = sleep

    @property
    def session(self) -> AsyncSession:
        return self._session

    # Public API --------------------------------------------------------

    @audit_log(
        AuditLogType.PLAN_GENERATED,
        "plan_generated",
        component="revision_plan_generator",
        resource_type="revision_plan",
        resource_id=lambda arguments, result: result.plan_id if result is not None else None,
        output=_audit_plan_output,
    )
    async def generate_plan(
        self,
        user_id: IdLike,
        gap_report: GapReportRef = None,
        time_available: Optional[timedelta] = None,
        exam_date: Union[date, str, None] = None,
        *,
        total_minutes: Optional[int] = None,
        start_date: Union[date, str, None] = None,
        daily_minutes: Optional[int] = None,
    ) -> RevisionPlanResult:
        """Plan from a gap report and store the plan and its activities.

        Args:
            user_id: the student.
            gap_report: a ``GapReport`` row or id of the user; None uses the
                user's latest stored report.
            time_available / total_minutes: total study time (one required;
                ``total_minutes`` wins when both are given).
            exam_date: nothing is scheduled after it (date or ISO string).
            start_date: first study day; default today (``clock``).
            daily_minutes: daily study limit; default derived.

        Raises:
            PlanValidationError, PlanGapReportNotFoundError, PlanUnavailableError.
        """
        uid = _parse_id(user_id)
        minutes = _study_minutes(total_minutes, time_available)
        if minutes is None:
            raise PlanValidationError(MSG_TIME_REQUIRED)
        exam, start = _parse_date(exam_date), _parse_date(start_date)
        daily = _parse_minutes(daily_minutes, allow_zero=False)
        report_ref = self._report_ref(gap_report)

        async def once() -> RevisionPlanResult:
            report_id = report_ref or await self._latest_report_id(uid)
            final = await self._invoke(self._state(uid, report_id, minutes, start, exam, daily))
            now = self._now()
            data = build_plan_data(final, revision=1, daily_minutes=daily)
            data["progress"] = {"completed_activities": 0, "completed_minutes": 0,
                                "remaining_minutes": minutes}
            data["history"] = []
            plan = RevisionPlan(
                id=uuid.uuid4(), user_id=uid, gap_report_id=final.get("gap_report_id"),
                plan_data=data, total_time_minutes=minutes,
                estimated_completion_date=final.get("estimated_completion_date"),
                status=PlanStatus.ACTIVE, metadata_={}, created_at=now, updated_at=now,
            )
            self._session.add(plan)
            await self._session.flush()
            rows = activity_rows(final, user_id=uid, plan_id=plan.id, revision=1)
            self._session.add_all(rows)
            await self._session.flush()
            result = self._result(plan, rows, state=final)
            await self._session.commit()
            return result

        result = await self._with_retries(once, write=True, ref=str(uid))
        logger.info("Revision plan generated",
                    extra={"user_id": str(uid), "plan_id": str(result.plan_id),
                           "activities": len(result.activities),
                           "topics": len(result.plan.get("topics") or [])})
        return result

    @audit_log(
        AuditLogType.PLAN_GENERATED,
        "plan_updated",
        component="revision_plan_generator",
        resource_type="revision_plan",
        resource_id="plan_id",
        output=_audit_plan_output,
    )
    async def update_plan(
        self,
        plan_id: IdLike,
        new_gap_report: GapReportRef = None,
        *,
        user_id: Optional[IdLike] = None,
        reanalyze: bool = False,
        total_minutes: Optional[int] = None,
        time_available: Optional[timedelta] = None,
        exam_date: Union[date, str, None] = None,
        start_date: Union[date, str, None] = None,
        daily_minutes: Optional[int] = None,
    ) -> RevisionPlanResult:
        """Re-plan the remaining work of an active plan (see "Plan updates").

        Args:
            plan_id: the plan.
            user_id: the caller; the plan must be theirs. API callers must
                pass it; None (internal use) acts as the plan's owner.
            new_gap_report: report to plan from (row or id) of the plan's
                owner; default: a new
                analysis with ``reanalyze=True``, else the latest report.
            total_minutes / time_available: remaining study time; default the
                plan budget minus completed activity minutes.
            exam_date / daily_minutes: default the plan's values.
            start_date: default today.

        Returns:
            The updated plan; ``changes`` holds the new change record.

        Raises:
            PlanValidationError, PlanNotFoundError, PlanGapReportNotFoundError,
            PlanUnavailableError.
        """
        pid = _parse_id(plan_id)
        if user_id is not None:
            uid = _parse_id(user_id)
        else:
            uid = await self._with_retries(lambda: self._plan_owner(pid), write=False,
                                           ref=str(pid))
        remaining_override = _study_minutes(total_minutes, time_available)
        exam_override, start = _parse_date(exam_date), _parse_date(start_date)
        daily_override = _parse_minutes(daily_minutes, allow_zero=False)
        report_ref = self._report_ref(new_gap_report)
        if not isinstance(reanalyze, bool) or (reanalyze and report_ref is None
                                               and self._gap_analyzer is None):
            raise PlanValidationError(MSG_INVALID_REQUEST)

        # Check the plan before a possibly expensive analysis.
        await self._with_retries(lambda: self._active_plan(pid, uid), write=False, ref=str(uid))
        if reanalyze and report_ref is None:
            report_ref = await self._reanalyze(uid)

        async def once() -> RevisionPlanResult:
            plan = await self._active_plan(pid, uid)
            rows = await self._plan_rows(pid, uid)
            done = [r for r in rows if r.completed_at is not None]
            pending = [r for r in rows if r.completed_at is None]
            completed_minutes = _completed_activity_minutes(done)
            old = dict(plan.plan_data or {})
            if remaining_override is not None:
                remaining = remaining_override
            else:
                remaining = max(0, int(plan.total_time_minutes or 0) - completed_minutes)
            exam = exam_override or _parse_date(old.get("exam_date"))
            daily = daily_override if daily_override is not None else old.get("daily_minutes")
            report_id = report_ref or await self._latest_report_id(uid)

            final = await self._invoke(self._state(uid, report_id, remaining, start, exam, daily))
            revision = int(old.get("revision") or 1) + 1
            now = self._now()
            for r in pending:
                await self._session.delete(r)
            await self._session.flush()
            new_rows = activity_rows(final, user_id=uid, plan_id=pid, revision=revision)
            self._session.add_all(new_rows)

            data = build_plan_data(final, revision=revision, daily_minutes=daily)
            completed_activities = sum(
                1 for r in done if (r.metadata_ or {}).get("kind") == KIND_ACTIVITY)
            data["progress"] = {"completed_activities": completed_activities,
                                "completed_minutes": completed_minutes,
                                "remaining_minutes": remaining}
            change = {
                "revision": revision, "updated_at": now.isoformat(),
                "gap_report_id": {"from": old.get("gap_report_id"),
                                  "to": data.get("gap_report_id")},
                "completed_activities": completed_activities,
                "completed_minutes": completed_minutes, "remaining_minutes": remaining,
                "replaced_pending": len(pending), "new_sessions": len(new_rows),
                **plan_changes(old, data),
            }
            data["history"] = list(old.get("history") or []) + [change]
            plan.plan_data = data
            plan.gap_report_id = final.get("gap_report_id")
            plan.total_time_minutes = completed_minutes + remaining
            plan.estimated_completion_date = final.get("estimated_completion_date")
            plan.updated_at = now
            if not new_rows and done:
                plan.status = PlanStatus.COMPLETED
            await self._session.flush()
            result = self._result(plan, done + new_rows, state=final, changes=change)
            await self._session.commit()
            return result

        result = await self._with_retries(once, write=True, ref=str(uid))
        logger.info("Revision plan updated",
                    extra={"user_id": str(uid), "plan_id": str(pid),
                           "revision": result.revision,
                           "replaced": (result.changes or {}).get("replaced_pending")})
        return result

    async def complete_activity(
        self,
        plan_id: IdLike,
        activity_id: IdLike,
        user_id: IdLike,
        *,
        duration_minutes: Optional[int] = None,
        notes: Optional[str] = None,
        completed_at: Optional[datetime] = None,
    ) -> ActivityCompletionResult:
        """Mark one activity of the user's plan as done.

        ``duration_minutes`` (actual minutes, >= 0) replaces the estimate in
        ``StudyActivity.duration_minutes``; ``notes`` are stored as given.
        Completing a completed activity changes nothing
        (``already_completed=True``). When the last pending activity of an
        active plan is done, the plan becomes ``COMPLETED``.

        Raises:
            PlanValidationError, PlanNotFoundError, PlanActivityNotFoundError,
            PlanUnavailableError.
        """
        pid, aid, uid = _parse_id(plan_id), _parse_id(activity_id), _parse_id(user_id)
        minutes = _parse_minutes(duration_minutes, allow_zero=True)
        if notes is not None and not isinstance(notes, str):
            raise PlanValidationError(MSG_INVALID_REQUEST)
        if completed_at is not None and not isinstance(completed_at, datetime):
            raise PlanValidationError(MSG_INVALID_REQUEST)

        async def once() -> ActivityCompletionResult:
            plan = await self._plan(pid, uid)
            rows = await self._plan_rows(pid, uid)
            row = next((r for r in rows if r.id == aid), None)
            if row is None:
                raise PlanActivityNotFoundError(MSG_ACTIVITY_NOT_FOUND)
            already = row.completed_at is not None
            if not already:
                row.completed_at = completed_at or self._now()
                if minutes is not None:
                    row.duration_minutes = minutes
                if notes is not None:
                    row.notes = notes
            pending = sum(1 for r in rows if r.completed_at is None)
            if not already:
                if pending == 0 and plan.status == PlanStatus.ACTIVE:
                    plan.status = PlanStatus.COMPLETED
                plan.updated_at = self._now()
                await self._session.flush()
            result = ActivityCompletionResult(activity_view(row), PlanStatus(plan.status),
                                              pending, already)
            if not already:
                await self._session.commit()
            return result

        return await self._with_retries(once, write=True, ref=str(uid))

    async def get_plan(self, plan_id: IdLike, user_id: IdLike) -> RevisionPlanResult:
        """The user's plan with its activities.

        Raises:
            PlanValidationError, PlanNotFoundError, PlanUnavailableError.
        """
        pid, uid = _parse_id(plan_id), _parse_id(user_id)

        async def once() -> RevisionPlanResult:
            plan = await self._plan(pid, uid)
            return self._result(plan, await self._plan_rows(pid, uid))

        return await self._with_retries(once, write=False, ref=str(uid))

    async def list_plans(self, user_id: IdLike,
                         status: Optional[PlanStatus] = None, *,
                         limit: Optional[int] = None,
                         offset: int = 0) -> list[RevisionPlanResult]:
        """The user's plans, newest first, without activities.

        ``limit`` (>= 1; ``None`` means all plans) and ``offset`` (>= 0) page
        the result.

        Raises:
            PlanValidationError, PlanUnavailableError.
        """
        uid = _parse_id(user_id)
        if status is not None:
            try:
                status = PlanStatus(status)
            except ValueError:
                raise PlanValidationError(MSG_INVALID_REQUEST) from None
        for value, minimum in ((limit, 1), (offset, 0)):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < minimum
            ):
                raise PlanValidationError(MSG_INVALID_REQUEST)

        async def once() -> list[RevisionPlanResult]:
            stmt = select(RevisionPlan).where(RevisionPlan.user_id == uid)
            if status is not None:
                stmt = stmt.where(RevisionPlan.status == status)
            stmt = stmt.order_by(RevisionPlan.created_at.desc(), RevisionPlan.id.desc())
            if limit is not None:
                stmt = stmt.limit(limit)
            if offset:
                stmt = stmt.offset(offset)
            return [self._result(p, []) for p in (await self._session.scalars(stmt)).all()]

        return await self._with_retries(once, write=False, ref=str(uid))

    # Internals ---------------------------------------------------------

    @staticmethod
    def _report_ref(ref: GapReportRef) -> Optional[uuid.UUID]:
        if ref is None:
            return None
        if isinstance(ref, GapReport):
            return _parse_id(ref.id)
        return _parse_id(ref)

    def _state(self, uid: uuid.UUID, report_id: uuid.UUID, minutes: int,
               start: Optional[date], exam: Optional[date],
               daily: Optional[int]) -> wf.RevisionPlanState:
        state: wf.RevisionPlanState = {"user_id": uid, "gap_report_id": report_id,
                                       "total_minutes": minutes}
        if start is not None:
            state["start_date"] = start
        if exam is not None:
            state["exam_date"] = exam
        if daily is not None:
            state["daily_minutes"] = daily
        return state

    async def _latest_report_id(self, uid: uuid.UUID) -> uuid.UUID:
        report_id = (await self._session.scalars(
            select(GapReport.id).where(GapReport.user_id == uid)
            .order_by(GapReport.generated_at.desc(), GapReport.id.desc()).limit(1)
        )).first()
        if report_id is None:
            raise PlanGapReportNotFoundError(MSG_NO_GAP_REPORT)
        return report_id

    async def _reanalyze(self, uid: uuid.UUID) -> uuid.UUID:
        from backend.ai.gap_analyzer import GapAnalysisServiceError

        try:
            result = await self._gap_analyzer.analyze_gaps(uid, persist=True)
        except GapAnalysisServiceError as exc:
            raise PlanUnavailableError(exc.user_message, retryable=exc.retryable) from None
        if result.gap_report_id is None:  # pragma: no cover - persist=True stores it
            raise PlanUnavailableError(MSG_INTERNAL, retryable=True)
        return result.gap_report_id

    async def _plan(self, pid: uuid.UUID, uid: uuid.UUID) -> RevisionPlan:
        plan = (await self._session.scalars(
            select(RevisionPlan).where(RevisionPlan.id == pid, RevisionPlan.user_id == uid)
        )).first()
        if plan is None:
            raise PlanNotFoundError(MSG_PLAN_NOT_FOUND)
        return plan

    async def _plan_owner(self, pid: uuid.UUID) -> uuid.UUID:
        owner = await self._session.scalar(
            select(RevisionPlan.user_id).where(RevisionPlan.id == pid))
        if owner is None:
            raise PlanNotFoundError(MSG_PLAN_NOT_FOUND)
        return owner

    async def _active_plan(self, pid: uuid.UUID, uid: uuid.UUID) -> RevisionPlan:
        plan = await self._plan(pid, uid)
        if PlanStatus(plan.status) != PlanStatus.ACTIVE:
            raise PlanValidationError(MSG_PLAN_NOT_ACTIVE)
        return plan

    async def _plan_rows(self, pid: uuid.UUID, uid: uuid.UUID) -> list[StudyActivity]:
        return list((await self._session.scalars(
            select(StudyActivity).where(StudyActivity.plan_id == pid,
                                        StudyActivity.user_id == uid)
        )).all())

    def _result(self, plan: RevisionPlan, rows: Sequence[StudyActivity], *,
                state: Optional[Mapping[str, Any]] = None,
                changes: Optional[dict[str, Any]] = None) -> RevisionPlanResult:
        data = dict(plan.plan_data or {})
        return RevisionPlanResult(
            plan_id=plan.id, user_id=plan.user_id, gap_report_id=plan.gap_report_id,
            status=PlanStatus(plan.status), revision=int(data.get("revision") or 1),
            total_minutes=int(plan.total_time_minutes),
            estimated_completion_date=plan.estimated_completion_date,
            created_at=plan.created_at, updated_at=plan.updated_at, plan=data,
            activities=_sorted_views(rows), warnings=list(data.get("warnings") or []),
            changes=changes, state=dict(state) if state is not None else None,
        )

    def _workflow(self) -> Any:
        if self._graph is None:
            self._graph = wf.build_revision_plan_workflow(self._deps)
        return self._graph

    async def _invoke(self, state: wf.RevisionPlanState) -> dict[str, Any]:
        final = await self._workflow().ainvoke(dict(state))
        error = final.get("error")
        if error:
            raise self._classify(error)
        return final

    @staticmethod
    def _classify(error: str) -> RevisionPlanServiceError:
        if error in (wf.MSG_INVALID_REQUEST, MSG_EXAM_DATE_PASSED):
            return PlanValidationError(error)
        if error == wf.MSG_GAP_REPORT_NOT_FOUND:
            return PlanGapReportNotFoundError(error)
        return PlanUnavailableError(error, retryable=True)

    async def _with_retries(self, fn: Callable[[], Awaitable[Any]], *,
                            write: bool, ref: str) -> Any:
        """Run ``fn``; retry unexpected and retryable failures with backoff.

        Failed writing calls are rolled back. Non-retryable service errors
        (validation, not found) happen before any write and are raised at
        once without a rollback.
        """
        for number in range(1, self._max_attempts + 1):
            last = number == self._max_attempts
            try:
                return await fn()
            except RevisionPlanServiceError as exc:
                if write and exc.retryable:
                    await self._safe_rollback()
                if not exc.retryable or last:
                    raise
                logger.warning("Revision planning failed (attempt %d/%d): %s",
                               number, self._max_attempts, exc.user_message,
                               extra={"user_id": ref})
            except Exception:
                await self._safe_rollback()
                logger.exception("Revision planning raised (attempt %d/%d)",
                                 number, self._max_attempts, extra={"user_id": ref})
                if last:
                    raise PlanUnavailableError(MSG_INTERNAL, retryable=True) from None
            await self._sleep(self._retry_base_delay * 2 ** (number - 1))
        raise AssertionError("unreachable")  # pragma: no cover

    async def _safe_rollback(self) -> None:
        try:
            await self._session.rollback()
        except Exception:  # pragma: no cover - nothing more to do
            logger.exception("Rollback after a failed revision planning call failed")


__all__ = [
    "ActivityCompletionResult", "IRevisionPlanGenerator", "MSG_ACTIVITY_NOT_FOUND",
    "MSG_GAP_REPORT_NOT_FOUND", "MSG_INTERNAL", "MSG_INVALID_REQUEST", "MSG_NO_GAP_REPORT",
    "MSG_PLAN_NOT_ACTIVE", "MSG_PLAN_NOT_FOUND", "MSG_TIME_REQUIRED", "PLAN_DATA_VERSION",
    "PlanActivityNotFoundError", "PlanGapReportNotFoundError", "PlanNotFoundError",
    "PlanUnavailableError", "PlanValidationError", "RevisionPlanGenerator",
    "RevisionPlanResult", "RevisionPlanServiceError", "STATUS_COMPLETED", "STATUS_PENDING",
    "STATUS_UNSCHEDULED", "StudyActivityView", "activity_rows", "activity_view",
    "allocation_to_dict", "build_plan_data", "plan_changes",
]

"""Revision planning workflow (design: "7. Revision Plan Generator Component",
"LangGraph Workflow: Revision Plan Generation").

Graph layout (tasks 17.2-17.4)::

    get_gap_report -> get_topic_metadata -> prioritize_topics
      -> reorder_topics -> allocate_time -> get_materials
      -> create_activities -> schedule_spaced_repetition
      -> add_checkpoints -> END

Any node that sets the user-safe ``error`` routes to END. ``NODES`` lists
the nodes in order. Saving the plan (17.5) is left to the service.

The planning maths lives in ``backend.ai.plan.prioritization``; these nodes
load the data, call it and record warnings.

1. ``get_gap_report``: validates the inputs (``user_id``,
   ``total_minutes`` >= 0 or ``time_available`` as a ``timedelta``,
   optional ``prioritization_config``) and loads the report: either
   ``gap_report_id`` (a ``GapReport`` row of this user, else
   ``MSG_GAP_REPORT_NOT_FOUND``) or an inline ``gap_report`` payload (as
   produced by ``build_gap_report_payload``). ``report_topics`` holds the
   weak and medium topics of the report (level, score, name) in report
   order; topics without a score are skipped.
2. ``get_topic_metadata``: loads every topic of the user (one query) for
   importance, names, parents and explicit prerequisites
   (``Topic.metadata["prerequisites"]``: a list of topic ids; unknown,
   foreign or malformed ids are ignored). Report topics that no longer
   exist are dropped with a warning. Writes ``plan_topics``
   (``PlanTopic`` per report topic) and ``prerequisite_map`` (direct
   prerequisites of every user topic, so chains through unplanned topics
   still count).
3. ``prioritize_topics``: ``prioritized_topics`` ranked by priority
   (Req 6.1). Nothing to plan is not an error: the lists are empty and
   ``MSG_NOTHING_TO_PLAN`` is added to ``warnings``.
4. ``reorder_topics``: ``dependencies`` (planned prerequisites per planned
   topic), ``has_dependencies`` and ``ordered_topics`` (Req 6.6). Without
   dependencies the order equals the ranking. Cycles are broken as in
   ``order_by_dependencies``; ``broken_dependencies`` lists the ignored
   (prerequisite, dependent) pairs and a warning is added.
5. ``allocate_time``: ``allocations`` in study order; minutes sum to
   ``total_minutes`` when there is at least one topic (Req 6.2).
6. ``get_materials`` / ``create_activities`` (``backend.ai.plan.activities``):
   ``materials`` per topic and ``activities`` with estimated minutes
   (Req 6.3).
7. ``schedule_spaced_repetition`` / ``add_checkpoints``
   (``backend.ai.plan.scheduling``): ``schedule`` (activities and SM-2
   spaced reviews on calendar days from ``start_date``, nothing after
   ``exam_date``), ``unscheduled_activities``, ``checkpoints`` and
   ``estimated_completion_date`` (Req 6.5, 6.4). The start date defaults
   to ``deps.clock()``.

Conventions follow ``gap_workflow``: nodes take the state and return a
partial update, dependencies are bound with ``functools.partial`` and the
workflow never writes to the database.

Requirements: 6.1 (priority), 6.2 (time allocation), 6.6 (dependencies),
10.1 (LangGraph orchestration).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import date, timedelta
from functools import partial
from typing import Any, Awaitable, Callable, Iterable, Mapping, Optional, TypedDict, Union

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.ai.plan.activities import DEFAULT_ACTIVITY_CONFIG, ActivityConfig
from backend.ai.plan.activities import create_activities, get_materials
from backend.ai.plan.prioritization import (
    DEFAULT_CONFIG,
    PLANNED_LEVELS,
    PlanTopic,
    PrioritizationConfig,
    build_dependency_map,
    order_by_dependencies,
)
from backend.ai.plan.prioritization import allocate_time as compute_allocations
from backend.ai.plan.prioritization import prioritize_topics as rank_topics
from backend.ai.plan.scheduling import (
    DEFAULT_SCHEDULING_CONFIG,
    SchedulingConfig,
    add_checkpoints,
    schedule_spaced_repetition,
)
from backend.core.logging import get_logger
from backend.models.analytics import GapReport
from backend.models.topic import Topic

logger = get_logger(__name__)

IdLike = Union[str, uuid.UUID]

MSG_INVALID_REQUEST = "Invalid revision plan request."
MSG_GAP_REPORT_NOT_FOUND = "The gap report was not found."
MSG_NOTHING_TO_PLAN = (
    "The gap report has no weak or medium topics, so there is nothing to revise yet."
)
MSG_TOPICS_MISSING = "{count} topic(s) from the gap report no longer exist and were skipped."
MSG_DEPENDENCY_CYCLE = (
    "Some topic prerequisites form a cycle; {count} prerequisite link(s) were ignored."
)

PREREQUISITES_KEY = "prerequisites"


@dataclass
class PlanWorkflowDeps:
    """Injected dependencies; the configs are used when the state has none.
    ``clock`` gives the default ``start_date`` (today)."""

    session: AsyncSession
    prioritization_config: PrioritizationConfig = DEFAULT_CONFIG
    activity_config: ActivityConfig = DEFAULT_ACTIVITY_CONFIG
    scheduling_config: SchedulingConfig = DEFAULT_SCHEDULING_CONFIG
    clock: Callable[[], date] = date.today


@dataclass(frozen=True)
class ReportTopic:
    """A weak or medium topic as recorded in the gap report."""

    topic_id: uuid.UUID
    level: str
    score_pct: float
    name: Optional[str] = None


class RevisionPlanState(TypedDict, total=False):
    # Inputs. Dataclass- and timedelta-typed fields are annotated Any so
    # LangGraph's schema building leaves them alone. (Not named ``config``:
    # LangGraph reserves that key.)
    user_id: IdLike
    gap_report_id: Optional[IdLike]  # load this GapReport (user scoped) ...
    gap_report: Optional[dict[str, Any]]  # ... or use this payload directly
    total_minutes: int  # total study time; or time_available
    time_available: Any  # Optional[timedelta]
    prioritization_config: Any  # Optional[PrioritizationConfig]
    # get_gap_report
    report_topics: Any  # list[ReportTopic], weak/medium topics in report order
    # get_topic_metadata
    topic_metadata: Any  # dict[UUID, Topic-derived dict], every user topic
    plan_topics: Any  # list[PlanTopic]
    prerequisite_map: Any  # dict[UUID, list[UUID]], direct prereqs of user topics
    # prioritize_topics (Req 6.1)
    prioritized_topics: Any  # list[PrioritizedTopic], by priority rank
    # reorder_topics (Req 6.6)
    dependencies: Any  # dict[UUID, frozenset[UUID]], planned prereqs only
    has_dependencies: bool
    broken_dependencies: Any  # list[tuple[UUID, UUID]] (prerequisite, dependent)
    ordered_topics: Any  # list[PrioritizedTopic], study order
    # allocate_time (Req 6.2)
    allocations: Any  # list[TopicAllocation], study order
    # Optional inputs for activities and scheduling
    activity_config: Any  # Optional[ActivityConfig]
    scheduling_config: Any  # Optional[SchedulingConfig]
    start_date: Any  # Optional[date | ISO str]; default deps.clock(); normalized to date
    exam_date: Any  # Optional[date | ISO str]; normalized to date
    daily_minutes: Optional[int]  # daily study limit; else derived
    # get_materials / create_activities (Req 6.3)
    materials: Any  # dict[UUID, TopicMaterials]
    activities: Any  # list[PlannedActivity], plan order
    # schedule_spaced_repetition (Req 6.5)
    schedule: Any  # list[ScheduledSession], by date
    unscheduled_activities: Any  # list[PlannedActivity] that do not fit before the exam
    daily_capacity_minutes: int
    last_study_date: Any  # Optional[date]
    estimated_completion_date: Any  # Optional[date]
    # add_checkpoints (Req 6.4)
    checkpoints: Any  # list[Checkpoint], by date
    # Non-fatal notes for the caller
    warnings: list[str]
    error: Optional[str]


NodeFn = Callable[[RevisionPlanState], Awaitable[dict[str, Any]]]


# --------------------------------------------------------------------------- #
# Input parsing
# --------------------------------------------------------------------------- #


def _to_uuid(value: IdLike) -> uuid.UUID:
    if isinstance(value, uuid.UUID):
        return value
    if not isinstance(value, str):
        raise TypeError("id must be a UUID or string")
    return uuid.UUID(value)


def _maybe_uuid(value: Any) -> Optional[uuid.UUID]:
    try:
        return _to_uuid(value)
    except (TypeError, ValueError, AttributeError):
        return None


def _total_minutes(state: Mapping[str, Any]) -> int:
    total = state.get("total_minutes")
    available = state.get("time_available")
    if total is None and available is not None:
        if not isinstance(available, timedelta):
            raise TypeError("time_available must be a timedelta")
        total = int(available.total_seconds() // 60)
    if isinstance(total, bool) or not isinstance(total, int):
        raise TypeError("total_minutes must be an int")
    if total < 0:
        raise ValueError("total_minutes must be >= 0")
    return total


def _config(state: Mapping[str, Any], deps: PlanWorkflowDeps) -> PrioritizationConfig:
    return state.get("prioritization_config") or deps.prioritization_config


def report_topics_from_payload(payload: Mapping[str, Any]) -> list[ReportTopic]:
    """Weak and medium topics of a gap report payload, in report order.

    Uses ``payload["topics"]`` (level and ``score_pct``); entries with an
    invalid id, another level or no score are skipped, duplicates keep the
    first entry.
    """
    out: list[ReportTopic] = []
    seen: set[uuid.UUID] = set()
    for entry in payload.get("topics") or []:
        if not isinstance(entry, Mapping):
            continue
        tid = _maybe_uuid(entry.get("topic_id"))
        level = str(entry.get("level") or "")
        score = entry.get("score_pct")
        if (tid is None or tid in seen or level not in PLANNED_LEVELS
                or isinstance(score, bool) or not isinstance(score, (int, float))):
            continue
        seen.add(tid)
        out.append(ReportTopic(tid, level, float(score), entry.get("topic_name")))
    return out


def prerequisite_ids(metadata: Any) -> list[uuid.UUID]:
    """Valid ids in ``metadata["prerequisites"]`` (other values ignored)."""
    raw = metadata.get(PREREQUISITES_KEY) if isinstance(metadata, Mapping) else None
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Iterable):
        return []
    return list(dict.fromkeys(p for p in map(_maybe_uuid, raw) if p is not None))


# --------------------------------------------------------------------------- #
# Nodes
# --------------------------------------------------------------------------- #


async def get_gap_report(state: RevisionPlanState, deps: PlanWorkflowDeps) -> dict:
    """Validate the request and load the gap report's weak/medium topics."""
    if state.get("error"):
        return {}
    try:
        user_id = _to_uuid(state["user_id"])
        total = _total_minutes(state)
        config = state.get("prioritization_config")
        if config is not None and not isinstance(config, PrioritizationConfig):
            raise TypeError("prioritization_config must be a PrioritizationConfig")
        raw_id = state.get("gap_report_id")
        report_id = _to_uuid(raw_id) if raw_id is not None else None
        payload = state.get("gap_report")
        if report_id is None and not isinstance(payload, Mapping):
            raise ValueError("gap_report_id or gap_report is required")
    except (KeyError, ValueError, TypeError, AttributeError):
        return {"error": MSG_INVALID_REQUEST}

    update: dict[str, Any] = {"user_id": user_id, "total_minutes": total,
                              "warnings": list(state.get("warnings") or [])}
    if report_id is not None:
        report = (await deps.session.execute(
            select(GapReport).where(GapReport.id == report_id, GapReport.user_id == user_id)
        )).scalar_one_or_none()
        if report is None:
            return {"error": MSG_GAP_REPORT_NOT_FOUND}
        payload = dict(report.report_data or {})
        update["gap_report_id"] = report_id
        update["gap_report"] = payload
    update["report_topics"] = report_topics_from_payload(payload)  # type: ignore[arg-type]
    return update


async def get_topic_metadata(state: RevisionPlanState, deps: PlanWorkflowDeps) -> dict:
    """Importance, names, parents and prerequisites of the user's topics."""
    if state.get("error"):
        return {}
    rows = (await deps.session.execute(
        select(Topic.id, Topic.name, Topic.parent_topic_id, Topic.importance,
               Topic.metadata_).where(Topic.user_id == state["user_id"])
    )).all()
    known = {r.id for r in rows}
    metadata: dict[uuid.UUID, dict[str, Any]] = {}
    prereqs: dict[uuid.UUID, list[uuid.UUID]] = {}
    for r in rows:
        parent = r.parent_topic_id if r.parent_topic_id in known else None
        explicit = tuple(p for p in prerequisite_ids(r.metadata_) if p in known and p != r.id)
        metadata[r.id] = {"name": r.name, "parent_id": parent,
                          "importance": r.importance, "prerequisite_ids": explicit}
        prereqs[r.id] = list(dict.fromkeys(([parent] if parent else []) + list(explicit)))

    plan_topics: list[PlanTopic] = []
    missing = 0
    for rt in state.get("report_topics") or []:
        meta = metadata.get(rt.topic_id)
        if meta is None:
            missing += 1
            continue
        importance = meta["importance"]
        plan_topics.append(PlanTopic(
            topic_id=rt.topic_id, level=rt.level, score_pct=rt.score_pct,
            importance=1.0 if importance is None else float(importance),
            name=meta["name"] or rt.name, parent_id=meta["parent_id"],
            prerequisite_ids=meta["prerequisite_ids"],
        ))
    update: dict[str, Any] = {"topic_metadata": metadata, "plan_topics": plan_topics,
                              "prerequisite_map": prereqs}
    if missing:
        update["warnings"] = list(state.get("warnings") or []) + [
            MSG_TOPICS_MISSING.format(count=missing)]
    return update


async def prioritize_topics(state: RevisionPlanState, deps: PlanWorkflowDeps) -> dict:
    """Weak and medium topics ranked by weakness and importance (Req 6.1)."""
    if state.get("error"):
        return {}
    ranked = rank_topics(state.get("plan_topics") or [], _config(state, deps))
    update: dict[str, Any] = {"prioritized_topics": ranked}
    if not ranked:
        update["warnings"] = list(state.get("warnings") or []) + [MSG_NOTHING_TO_PLAN]
    return update


async def reorder_topics(state: RevisionPlanState, deps: PlanWorkflowDeps) -> dict:
    """Study order respecting prerequisites, otherwise by rank (Req 6.6)."""
    if state.get("error"):
        return {}
    ranked = list(state.get("prioritized_topics") or [])
    dependency_map = build_dependency_map(
        (p.topic.topic_id for p in ranked), state.get("prerequisite_map") or {}
    )
    ordered = order_by_dependencies(ranked, dependency_map)
    update: dict[str, Any] = {
        "dependencies": ordered.dependencies,
        "has_dependencies": any(ordered.dependencies.values()),
        "broken_dependencies": list(ordered.broken_edges),
        "ordered_topics": list(ordered.topics),
    }
    if ordered.broken_edges:
        logger.warning("Prerequisite cycle in revision plan",
                       extra={"user_id": str(state.get("user_id")),
                              "broken": len(ordered.broken_edges)})
        update["warnings"] = list(state.get("warnings") or []) + [
            MSG_DEPENDENCY_CYCLE.format(count=len(ordered.broken_edges))]
    return update


async def allocate_time(state: RevisionPlanState, deps: PlanWorkflowDeps) -> dict:
    """Minutes per topic proportional to priority, in study order (Req 6.2)."""
    if state.get("error"):
        return {}
    allocations = compute_allocations(
        list(state.get("ordered_topics") or []), int(state.get("total_minutes") or 0),
        _config(state, deps),
    )
    return {"allocations": allocations}


# --------------------------------------------------------------------------- #
# Workflow assembly
# --------------------------------------------------------------------------- #

# Node names and functions in execution order.
NODES: list[tuple[str, Callable[..., Awaitable[dict]]]] = [
    ("get_gap_report", get_gap_report),
    ("get_topic_metadata", get_topic_metadata),
    ("prioritize_topics", prioritize_topics),
    ("reorder_topics", reorder_topics),
    ("allocate_time", allocate_time),
    ("get_materials", get_materials),
    ("create_activities", create_activities),
    ("schedule_spaced_repetition", schedule_spaced_repetition),
    ("add_checkpoints", add_checkpoints),
]


def bind_nodes(deps: PlanWorkflowDeps, last_node: Optional[str] = None
               ) -> list[tuple[str, NodeFn]]:
    """The nodes with ``deps`` bound; ``last_node`` truncates after it."""
    names = [name for name, _ in NODES]
    if last_node is not None and last_node not in names:
        raise ValueError(f"unknown node: {last_node}")
    end = names.index(last_node) + 1 if last_node is not None else len(NODES)
    return [(name, partial(fn, deps=deps)) for name, fn in NODES[:end]]


def build_revision_plan_workflow(deps: PlanWorkflowDeps, last_node: Optional[str] = None
                                 ) -> Any:
    """Compile the linear LangGraph graph; an error routes to END."""
    from langgraph.graph import END, StateGraph

    graph = StateGraph(RevisionPlanState)
    nodes = bind_nodes(deps, last_node)
    for name, fn in nodes:
        graph.add_node(name, fn)
    graph.set_entry_point(nodes[0][0])
    for (name, _), (next_name, _) in zip(nodes, nodes[1:]):
        graph.add_conditional_edges(
            name, lambda s, _next=next_name: END if s.get("error") else _next
        )
    graph.add_edge(nodes[-1][0], END)
    return graph.compile().with_config(recursion_limit=4 * len(nodes) + 10)


async def run_revision_planning(
    state: RevisionPlanState, deps: PlanWorkflowDeps, last_node: Optional[str] = None
) -> RevisionPlanState:
    """Run the nodes in order without LangGraph; stops at the first error."""
    current: RevisionPlanState = dict(state)  # type: ignore[assignment]
    for _name, fn in bind_nodes(deps, last_node):
        current.update(await fn(current))  # type: ignore[typeddict-item]
        if current.get("error"):
            break
    return current


__all__ = [
    "MSG_DEPENDENCY_CYCLE", "MSG_GAP_REPORT_NOT_FOUND", "MSG_INVALID_REQUEST",
    "MSG_NOTHING_TO_PLAN", "MSG_TOPICS_MISSING", "NODES", "PlanWorkflowDeps",
    "ReportTopic", "RevisionPlanState", "add_checkpoints", "allocate_time", "bind_nodes",
    "build_revision_plan_workflow", "create_activities", "get_gap_report",
    "get_materials", "get_topic_metadata", "schedule_spaced_repetition",
    "prerequisite_ids", "prioritize_topics", "reorder_topics",
    "report_topics_from_payload", "run_revision_planning",
]

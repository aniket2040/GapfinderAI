"""Study activity generation for revision plans (task 17.3, Req 6.3).

Every planned topic with allocated minutes gets concrete study activities
(``ActivityType``: study, review, practice), each with an estimated time.
The estimated minutes of a topic's activities add up exactly to the
topic's allocation (``TopicAllocation.minutes`` from
``backend.ai.plan.prioritization``).

Splitting a topic's minutes (``split_minutes``)
-----------------------------------------------
The activity mix depends on the topic level (``ActivityConfig``):

* weak:   study 50%, practice 30%, review 20% (learn, apply, consolidate)
* medium: review 50%, practice 50% (the basics are known)

Levels other than weak are treated as medium. Minutes are split with the
largest remainder method so they sum to the allocation. While any activity
would get fewer than ``min_activity_minutes`` (default 10), the last type
in the mix is dropped and the minutes are split again, so a short
allocation becomes fewer, longer activities (at least one activity always
remains). An activity longer than ``max_activity_minutes`` (default 60;
0 disables) is split into ``ceil(minutes / max)`` near-equal parts, so a
single sitting stays manageable and later scheduling (17.4) can spread
the parts over days.

Materials (``get_materials``)
-----------------------------
Per planned topic, from two sources:

1. The gap report (``GapReport.report_data`` as built by
   ``build_gap_report_payload``): the topic's misconceptions (description,
   correction, citations) and the recommendations naming the topic. The
   citations of its ``review_material``, ``address_misconception`` and
   ``revisit_prerequisite`` recommendations and of its misconceptions come
   first; the first ``practice`` recommendation's description becomes the
   practice hint.
2. Chunks mapped to the topic in ``topic_content_mappings``
   (``fetch_mapped_sources``: user scoped, best confidence first).

Citations are deduplicated by chunk and capped at ``max_citations``.
``TopicMaterials.origin`` is ``"report"`` when any citation comes from the
report, else ``"mapped"``, else ``"none"``.

Activities (``build_activities``)
---------------------------------
* study: the topic's sections (all citations; with several parts the
  citations are split in contiguous groups when there are at least as
  many citations as parts, otherwise every part gets all of them). Without
  materials the student is asked to read their notes on the topic.
* review: the top ``max_review_items`` misconceptions with corrections,
  citing the misconceptions' sources (correction markers renumbered);
  without misconceptions, a recap checked against the topic's sources.
* practice: the practice hint from the report, or practice questions on
  the topic.

Activities keep plan order (allocation order, then the topic's mix order,
then part), get ids ``act-1``.. and a 1-based ``order``.

State contract (for the planning graph, task 17.2)
--------------------------------------------------
Inputs read:

* ``user_id``: UUID or string.
* ``allocations``: ``list[TopicAllocation]`` in study order; topics with
  0 minutes get no materials and no activities.
* ``gap_report`` (optional): the report payload dict, a mapping holding
  it under ``"report_data"``, or a ``GapReport`` row.
* ``activity_config`` (optional): ``ActivityConfig``; else
  ``deps.activity_config``; else the default.
* ``error``: when set, both nodes do nothing.

Outputs:

* ``get_materials`` -> ``materials``: ``dict[UUID, TopicMaterials]``.
* ``create_activities`` -> ``activities``: ``list[PlannedActivity]``.

Both nodes take ``(state, deps)`` like the other workflows; ``deps`` needs
a ``session`` attribute (``AsyncSession`` or None to skip mapped chunks)
and may have ``activity_config``. ``make_activity_nodes(deps)`` binds them.
The nodes only read from the database.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, Awaitable, Callable, Iterable, Mapping, Optional, Sequence, Union

from backend.ai.gap.recommendations import (
    REC_ADDRESS_MISCONCEPTION,
    REC_PRACTICE,
    REC_REVIEW_MATERIAL,
    REC_REVISIT_PREREQUISITE,
    fetch_mapped_sources,
)
from backend.ai.plan.prioritization import (
    LEVEL_WEAK,
    TopicAllocation,
    _largest_remainder,
)
from backend.ai.prompts.feedback_templates import citation_key, merge_citations, remap_markers
from backend.ai.prompts.recommendation_templates import sources_list
from backend.core.logging import get_logger
from backend.models.analytics import ActivityType

logger = get_logger(__name__)

IdLike = Union[str, uuid.UUID]

MSG_INVALID_REQUEST = "Invalid revision plan request."

ORIGIN_REPORT = "report"
ORIGIN_MAPPED = "mapped"
ORIGIN_NONE = "none"

_SOURCE_REC_KINDS = (REC_REVIEW_MATERIAL, REC_ADDRESS_MISCONCEPTION, REC_REVISIT_PREREQUISITE)

# User-facing text. Replace the values to localize.
ACTIVITY_TEMPLATES: dict[str, str] = {
    "unknown_topic": "this topic",
    "part_suffix": " (part {part} of {parts})",
    "study_title": "Study {topic}",
    "study_with_sources": "Work through these sections of your materials on {topic}:\n{sources}",
    "study_without_sources": (
        "Read your notes on {topic} and write a short summary of the main ideas."
    ),
    "review_title": "Review {topic}",
    "review_misconceptions": "Go back over the mistakes found in {topic}:\n{items}",
    "review_item": "- {description}",
    "review_item_correction": "- {description} Correction: {correction}",
    "review_recap": (
        "Recap the key points of {topic} from memory, then check them against your materials."
    ),
    "review_recap_sources": (
        "Recap the key points of {topic} from memory, then check them against:\n{sources}"
    ),
    "practice_title": "Practice {topic}",
    "practice_default": (
        "Answer practice questions on {topic} and check your answers against your materials."
    ),
}


def _t(key: str, **values: Any) -> str:
    return ACTIVITY_TEMPLATES[key].format(**values) if values else ACTIVITY_TEMPLATES[key]


# --------------------------------------------------------------------------- #
# Configuration and data types
# --------------------------------------------------------------------------- #

Shares = tuple[tuple[ActivityType, float], ...]


@dataclass(frozen=True)
class ActivityConfig:
    """Activity mix per level, activity length limits and material limits."""

    weak_shares: Shares = (
        (ActivityType.STUDY, 0.5), (ActivityType.PRACTICE, 0.3), (ActivityType.REVIEW, 0.2))
    medium_shares: Shares = ((ActivityType.REVIEW, 0.5), (ActivityType.PRACTICE, 0.5))
    min_activity_minutes: int = 10
    max_activity_minutes: int = 60  # 0: never split an activity into parts
    max_citations: int = 5
    max_review_items: int = 3

    def __post_init__(self) -> None:
        for shares in (self.weak_shares, self.medium_shares):
            if not shares:
                raise ValueError("An activity mix needs at least one activity type")
            if any(s < 0 for _, s in shares):
                raise ValueError("Activity shares must be >= 0")
            if len({t for t, _ in shares}) != len(shares):
                raise ValueError("Activity types in a mix must be unique")
        if self.min_activity_minutes < 0 or self.max_activity_minutes < 0:
            raise ValueError("Activity minute limits must be >= 0")
        if 0 < self.max_activity_minutes < self.min_activity_minutes:
            raise ValueError("max_activity_minutes must be >= min_activity_minutes")
        if self.max_citations < 1 or self.max_review_items < 0:
            raise ValueError("Invalid material limits")

    def shares_for(self, level: object) -> Shares:
        return self.weak_shares if _level(level) == LEVEL_WEAK else self.medium_shares


DEFAULT_ACTIVITY_CONFIG = ActivityConfig()


@dataclass(frozen=True)
class TopicMaterials:
    """Study material for one planned topic."""

    topic_id: uuid.UUID
    topic_name: Optional[str]
    citations: tuple[dict[str, Any], ...] = ()  # renumbered 1..n
    origin: str = ORIGIN_NONE  # report | mapped | none
    # {"description", "correction", "severity", "citations"} from the report
    misconceptions: tuple[dict[str, Any], ...] = ()
    practice_hint: Optional[str] = None
    recommendation_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class PlannedActivity:
    id: str  # act-1..
    order: int  # 1-based position in the plan
    topic_id: uuid.UUID
    topic_name: Optional[str]
    level: str
    activity_type: ActivityType
    estimated_minutes: int
    title: str
    description: str
    citations: tuple[dict[str, Any], ...] = ()
    sequence: int = 1  # 1-based position within the topic
    part: int = 1
    parts: int = 1
    priority: float = 0.0
    topic_rank: int = 0
    misconceptions: tuple[str, ...] = ()


# --------------------------------------------------------------------------- #
# Minute splitting
# --------------------------------------------------------------------------- #


def _level(level: object) -> str:
    return str(getattr(level, "value", level))


def split_minutes(
    minutes: int, level: object, config: ActivityConfig = DEFAULT_ACTIVITY_CONFIG
) -> list[tuple[ActivityType, int]]:
    """Activity types with minutes summing to ``minutes`` (see module docstring)."""
    total = int(minutes)
    if total <= 0:
        return []
    mix = list(config.shares_for(level))
    while True:
        parts = _largest_remainder([s for _, s in mix], total)
        if len(mix) == 1 or min(parts) >= config.min_activity_minutes:
            return [(t, m) for (t, _), m in zip(mix, parts) if m > 0]
        mix.pop()


def split_session(minutes: int, max_minutes: int) -> list[int]:
    """Near-equal parts of at most ``max_minutes`` (0: one part)."""
    if minutes <= 0:
        return []
    if max_minutes <= 0 or minutes <= max_minutes:
        return [minutes]
    n = math.ceil(minutes / max_minutes)
    return _largest_remainder([1.0] * n, minutes)


# --------------------------------------------------------------------------- #
# Materials
# --------------------------------------------------------------------------- #


def report_data(gap_report: Any) -> Mapping[str, Any]:
    """The report payload from a payload dict, a ``{"report_data": ...}``
    mapping or a ``GapReport`` row; empty when missing."""
    if gap_report is None:
        return {}
    data = getattr(gap_report, "report_data", gap_report)
    if isinstance(data, Mapping) and isinstance(data.get("report_data"), Mapping):
        data = data["report_data"]
    return data if isinstance(data, Mapping) else {}


def _citations(items: Any) -> list[dict[str, Any]]:
    return [dict(c) for c in items or () if isinstance(c, Mapping)]


def _text(value: Any) -> str:
    return " ".join(str(value).split()) if value else ""


def materials_from_report(
    report: Mapping[str, Any], topic_id: uuid.UUID,
    config: ActivityConfig = DEFAULT_ACTIVITY_CONFIG,
) -> TopicMaterials:
    """Misconceptions, cited sources and practice hint for one topic."""
    key = str(topic_id)
    name: Optional[str] = None
    misconceptions: list[dict[str, Any]] = []
    for entry in report.get("topics") or ():
        if isinstance(entry, Mapping) and str(entry.get("topic_id")) == key:
            name = entry.get("topic_name") or None
            for m in entry.get("misconceptions") or ():
                if isinstance(m, Mapping) and _text(m.get("description")):
                    misconceptions.append({
                        "description": _text(m.get("description")),
                        "correction": _text(m.get("correction")) or None,
                        "severity": m.get("severity"),
                        "citations": _citations(m.get("citations")),
                    })
            break
    cited: list[dict[str, Any]] = []
    practice_hint: Optional[str] = None
    rec_ids: list[str] = []
    for rec in report.get("recommendations") or ():
        if not isinstance(rec, Mapping) or key not in [str(t) for t in rec.get("topic_ids") or ()]:
            continue
        if rec.get("id"):
            rec_ids.append(str(rec["id"]))
        if rec.get("kind") in _SOURCE_REC_KINDS:
            cited.extend(_citations(rec.get("citations")))
        elif rec.get("kind") == REC_PRACTICE and practice_hint is None:
            practice_hint = _text(rec.get("description")) or None
    for m in misconceptions:
        cited.extend(m["citations"])
    citations = merge_citations([], cited, max_total=config.max_citations)
    return TopicMaterials(
        topic_id=topic_id, topic_name=name, citations=tuple(citations),
        origin=ORIGIN_REPORT if citations else ORIGIN_NONE,
        misconceptions=tuple(misconceptions), practice_hint=practice_hint,
        recommendation_ids=tuple(rec_ids),
    )


def combine_materials(
    from_report: TopicMaterials, mapped: Sequence[Mapping[str, Any]],
    config: ActivityConfig = DEFAULT_ACTIVITY_CONFIG,
) -> TopicMaterials:
    """Report citations first, then mapped chunks; deduplicated and capped."""
    citations = merge_citations(list(from_report.citations), _citations(mapped),
                                max_total=config.max_citations)[: config.max_citations]
    report_keys = {citation_key(c) for c in from_report.citations}
    if any(citation_key(c) in report_keys for c in citations):
        origin = ORIGIN_REPORT
    else:
        origin = ORIGIN_MAPPED if citations else ORIGIN_NONE
    return TopicMaterials(
        topic_id=from_report.topic_id, topic_name=from_report.topic_name,
        citations=tuple(citations), origin=origin,
        misconceptions=from_report.misconceptions, practice_hint=from_report.practice_hint,
        recommendation_ids=from_report.recommendation_ids,
    )


# --------------------------------------------------------------------------- #
# Activities
# --------------------------------------------------------------------------- #


def _renumber(citations: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], ...]:
    return tuple(merge_citations([], list(citations)))


def _study_groups(citations: Sequence[dict[str, Any]], parts: int
                  ) -> list[tuple[dict[str, Any], ...]]:
    """Citations per study part: contiguous groups, or all for every part."""
    if parts <= 1 or len(citations) < parts:
        return [_renumber(citations)] * parts
    sizes = _largest_remainder([1.0] * parts, len(citations))
    groups, start = [], 0
    for size in sizes:
        groups.append(_renumber(citations[start:start + size]))
        start += size
    return groups


def _review_content(
    topic: str, materials: TopicMaterials, config: ActivityConfig
) -> tuple[str, tuple[dict[str, Any], ...], tuple[str, ...]]:
    items = list(materials.misconceptions)[: config.max_review_items]
    if not items:
        sources = materials.citations
        text = (_t("review_recap_sources", topic=topic, sources=sources_list(sources))
                if sources else _t("review_recap", topic=topic))
        return text, sources, ()
    final = merge_citations([], [c for m in items for c in m["citations"]],
                            max_total=config.max_citations)
    position = {citation_key(c): c["marker"] for c in final}
    lines = []
    for m in items:
        correction = m.get("correction")
        if correction:
            mapping = {c["marker"]: position[citation_key(c)] for c in m["citations"]
                       if isinstance(c.get("marker"), int) and citation_key(c) in position}
            correction = remap_markers(correction, mapping)
            lines.append(_t("review_item_correction", description=m["description"],
                            correction=correction))
        else:
            lines.append(_t("review_item", description=m["description"]))
    text = _t("review_misconceptions", topic=topic, items="\n".join(lines))
    if final:
        text += "\n" + sources_list(final)
    return text, tuple(final), tuple(m["description"] for m in items)


def topic_activities(
    allocation: TopicAllocation,
    materials: Optional[TopicMaterials] = None,
    config: ActivityConfig = DEFAULT_ACTIVITY_CONFIG,
) -> list[PlannedActivity]:
    """Activities for one topic (ids and plan order are set by ``build_activities``)."""
    pt = allocation.topic.topic
    mats = materials or TopicMaterials(topic_id=pt.topic_id, topic_name=pt.name)
    name = pt.name or mats.topic_name
    topic = name or _t("unknown_topic")
    level = _level(pt.level)
    out: list[PlannedActivity] = []
    for kind, minutes in split_minutes(allocation.minutes, level, config):
        sessions = split_session(minutes, config.max_activity_minutes)
        title = _t(f"{kind.value}_title", topic=topic)
        misconceptions: tuple[str, ...] = ()
        if kind is ActivityType.STUDY:
            groups = _study_groups(list(mats.citations), len(sessions))
            contents = [
                (_t("study_with_sources", topic=topic, sources=sources_list(g)) if g
                 else _t("study_without_sources", topic=topic), g)
                for g in groups
            ]
        elif kind is ActivityType.REVIEW:
            text, cites, misconceptions = _review_content(topic, mats, config)
            contents = [(text, cites)] * len(sessions)
        else:
            text = mats.practice_hint or _t("practice_default", topic=topic)
            contents = [(text, ())] * len(sessions)
        for part, (m, (text, cites)) in enumerate(zip(sessions, contents), 1):
            suffix = _t("part_suffix", part=part, parts=len(sessions)) \
                if len(sessions) > 1 else ""
            out.append(PlannedActivity(
                id="", order=0, topic_id=pt.topic_id, topic_name=name, level=level,
                activity_type=kind, estimated_minutes=m, title=title + suffix,
                description=text, citations=tuple(cites), sequence=len(out) + 1,
                part=part, parts=len(sessions), priority=allocation.topic.priority,
                topic_rank=allocation.topic.rank, misconceptions=misconceptions,
            ))
    return out


def build_activities(
    allocations: Iterable[TopicAllocation],
    materials: Optional[Mapping[uuid.UUID, TopicMaterials]] = None,
    config: ActivityConfig = DEFAULT_ACTIVITY_CONFIG,
) -> list[PlannedActivity]:
    """Activities of every allocation in plan order, numbered ``act-1``.."""
    mats = materials or {}
    out: list[PlannedActivity] = []
    seen: set[uuid.UUID] = set()
    for alloc in allocations:
        tid = alloc.topic.topic.topic_id
        if tid in seen:
            continue
        seen.add(tid)
        for a in topic_activities(alloc, mats.get(tid), config):
            n = len(out) + 1
            out.append(replace(a, id=f"act-{n}", order=n))
    return out


def activity_to_dict(a: PlannedActivity) -> dict[str, Any]:
    """JSON-safe form for ``RevisionPlan.plan_data``."""
    return {
        "id": a.id, "order": a.order, "topic_id": str(a.topic_id), "topic_name": a.topic_name,
        "level": a.level, "activity_type": a.activity_type.value,
        "estimated_minutes": a.estimated_minutes, "title": a.title,
        "description": a.description, "citations": [dict(c) for c in a.citations],
        "sequence": a.sequence, "part": a.part, "parts": a.parts, "priority": a.priority,
        "topic_rank": a.topic_rank, "misconceptions": list(a.misconceptions),
    }


def materials_to_dict(m: TopicMaterials) -> dict[str, Any]:
    return {
        "topic_id": str(m.topic_id), "topic_name": m.topic_name,
        "citations": [dict(c) for c in m.citations], "origin": m.origin,
        "misconceptions": [dict(x) for x in m.misconceptions],
        "practice_hint": m.practice_hint, "recommendation_ids": list(m.recommendation_ids),
    }


# --------------------------------------------------------------------------- #
# Workflow nodes
# --------------------------------------------------------------------------- #


def _to_uuid(value: IdLike) -> uuid.UUID:
    if isinstance(value, uuid.UUID):
        return value
    if not isinstance(value, str):
        raise TypeError("id must be a UUID or string")
    return uuid.UUID(value)


def _activity_config(state: Mapping[str, Any], deps: Any) -> ActivityConfig:
    cfg = state.get("activity_config") or getattr(deps, "activity_config", None)
    if cfg is None:
        return DEFAULT_ACTIVITY_CONFIG
    if not isinstance(cfg, ActivityConfig):
        raise TypeError("activity_config must be an ActivityConfig")
    return cfg


def _allocations(state: Mapping[str, Any]) -> list[TopicAllocation]:
    allocs = list(state.get("allocations") or [])
    if not all(isinstance(a, TopicAllocation) for a in allocs):
        raise TypeError("allocations must be TopicAllocation items")
    return allocs


async def get_materials(state: Mapping[str, Any], deps: Any) -> dict[str, Any]:
    """Study materials for every topic with allocated minutes (read only)."""
    if state.get("error"):
        return {}
    try:
        user_id = _to_uuid(state["user_id"])
        cfg = _activity_config(state, deps)
        allocs = _allocations(state)
    except (KeyError, ValueError, TypeError, AttributeError):
        return {"error": MSG_INVALID_REQUEST}
    report = report_data(state.get("gap_report"))
    session = getattr(deps, "session", None)
    materials: dict[uuid.UUID, TopicMaterials] = {}
    for alloc in allocs:
        tid = alloc.topic.topic.topic_id
        if alloc.minutes <= 0 or tid in materials:
            continue
        from_report = materials_from_report(report, tid, cfg)
        mapped = ()
        if session is not None:
            mapped = (await fetch_mapped_sources(session, user_id, tid, cfg.max_citations)
                      ).citations
        materials[tid] = combine_materials(from_report, mapped, cfg)
    logger.info("Loaded plan materials",
                extra={"user_id": str(user_id), "topics": len(materials)})
    return {"materials": materials}


async def create_activities(state: Mapping[str, Any], deps: Any = None) -> dict[str, Any]:
    """Study, review and practice activities with estimated minutes."""
    if state.get("error"):
        return {}
    try:
        cfg = _activity_config(state, deps)
        allocs = _allocations(state)
    except TypeError:
        return {"error": MSG_INVALID_REQUEST}
    return {"activities": build_activities(allocs, state.get("materials") or {}, cfg)}


NodeFn = Callable[[Mapping[str, Any]], Awaitable[dict[str, Any]]]


def make_activity_nodes(deps: Any) -> dict[str, NodeFn]:
    """``{"get_materials": ..., "create_activities": ...}`` bound to ``deps``."""
    return {
        "get_materials": partial(get_materials, deps=deps),
        "create_activities": partial(create_activities, deps=deps),
    }


__all__ = [
    "ACTIVITY_TEMPLATES", "ActivityConfig", "DEFAULT_ACTIVITY_CONFIG", "MSG_INVALID_REQUEST",
    "ORIGIN_MAPPED", "ORIGIN_NONE", "ORIGIN_REPORT", "PlannedActivity", "TopicMaterials",
    "activity_to_dict", "build_activities", "combine_materials", "create_activities",
    "get_materials", "make_activity_nodes", "materials_from_report", "materials_to_dict",
    "report_data", "split_minutes", "split_session", "topic_activities",
]

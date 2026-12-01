"""Topic prioritization, dependency ordering and time allocation (task 17.1).

Requirements 6.1 (prioritize by weakness and exam importance), 6.2 (allocate
time proportionally to priority) and 6.6 (respect topic dependencies and
prerequisites).

All functions are pure; the planning workflow loads the gap report and topic
metadata and passes them in.

Definitions
-----------
Planned topics
    Only ``weak`` and ``medium`` topics are planned. ``strong`` and
    ``insufficient_data`` topics are skipped by ``prioritize_topics``.

Priority (Req 6.1)
    ``weakness = 1 - score_pct / 100`` and ``importance`` is the syllabus
    importance in [0, 1] (both clamped). Following the design:

    * weak:   ``0.7 * weakness + 0.3 * importance``
    * medium: ``0.5 * weakness + 0.3 * importance``

    Weights live in ``PrioritizationConfig``. Ranking is by priority
    (descending), then score (ascending), then name and id, so equal inputs
    always give the same order.

Dependencies (Req 6.6)
    A topic's prerequisites are its parent topic (``parent_topic_id``) and
    any explicit prerequisite ids (e.g. ``Topic.metadata["prerequisites"]``).
    ``build_dependency_map`` keeps only prerequisites that are planned; when a
    prerequisite is not planned, the walk continues through it, so for
    ``A -> B -> C`` with only A and C planned, A still comes before C.

Ordering
    ``order_by_dependencies`` is Kahn's topological sort that always picks the
    highest-ranked topic whose planned prerequisites are already placed.
    Without dependencies the order equals the priority ranking. A cycle is
    broken by placing the highest-ranked remaining topic and ignoring its
    unmet prerequisites; the ignored edges are reported.

Time allocation (Req 6.2)
    ``allocate_time`` splits ``total_minutes`` (an integer) in proportion to
    priority with the largest remainder method, so the minutes add up exactly
    to the total. If every priority is zero the split is equal. With
    ``min_minutes > 0`` each funded topic first gets ``min_minutes`` and the
    rest is split by priority; if the total cannot cover every topic, only the
    highest-ranked ``total_minutes // min_minutes`` topics are funded and the
    others get 0 minutes (if not even one floor fits, the top-ranked topic
    gets the whole total).
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional, Sequence

_EPS = 1e-9

LEVEL_WEAK = "weak"
LEVEL_MEDIUM = "medium"
PLANNED_LEVELS = (LEVEL_WEAK, LEVEL_MEDIUM)


@dataclass(frozen=True)
class PrioritizationConfig:
    """Weights for the priority score and the per-topic time floor."""

    weak_weakness_weight: float = 0.7
    medium_weakness_weight: float = 0.5
    importance_weight: float = 0.3
    min_minutes: int = 0

    def __post_init__(self) -> None:
        weights = (self.weak_weakness_weight, self.medium_weakness_weight,
                   self.importance_weight)
        if any(w < 0 for w in weights):
            raise ValueError("Priority weights must be >= 0")
        if self.min_minutes < 0:
            raise ValueError("min_minutes must be >= 0")


DEFAULT_CONFIG = PrioritizationConfig()


# --------------------------------------------------------------------------- #
# Data types
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class PlanTopic:
    """A gap-report topic with the metadata needed for planning."""

    topic_id: uuid.UUID
    level: str  # "weak" | "medium" (other levels are skipped)
    score_pct: float  # topic score on the 0..100 scale
    importance: float = 1.0  # syllabus importance, 0..1
    name: Optional[str] = None
    parent_id: Optional[uuid.UUID] = None
    prerequisite_ids: tuple[uuid.UUID, ...] = ()


@dataclass(frozen=True)
class PrioritizedTopic:
    topic: PlanTopic
    priority: float
    weakness: float
    importance: float
    rank: int  # 1-based position in the priority ranking


@dataclass(frozen=True)
class OrderedTopics:
    """Topics in study order with the dependencies that shaped it."""

    topics: list[PrioritizedTopic]
    dependencies: dict[uuid.UUID, frozenset[uuid.UUID]]
    broken_edges: list[tuple[uuid.UUID, uuid.UUID]] = field(default_factory=list)
    # (prerequisite, dependent) pairs ignored to break cycles


@dataclass(frozen=True)
class TopicAllocation:
    topic: PrioritizedTopic
    minutes: int
    share: float  # minutes / total_minutes (0 when total is 0)


# --------------------------------------------------------------------------- #
# Priority (Req 6.1)
# --------------------------------------------------------------------------- #


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return low
    return max(low, min(high, float(value)))


def _level(level: object) -> str:
    return str(getattr(level, "value", level))


def priority_score(
    level: object,
    score_pct: float,
    importance: float,
    config: PrioritizationConfig = DEFAULT_CONFIG,
) -> float:
    """Priority of one weak or medium topic (see module docstring)."""
    lvl = _level(level)
    if lvl == LEVEL_WEAK:
        weakness_weight = config.weak_weakness_weight
    elif lvl == LEVEL_MEDIUM:
        weakness_weight = config.medium_weakness_weight
    else:
        raise ValueError(f"Only weak and medium topics are prioritized, got {lvl!r}")
    weakness = 1.0 - _clamp(score_pct, 0.0, 100.0) / 100.0
    return round(weakness_weight * weakness + config.importance_weight * _clamp(importance), 6)


def prioritize_topics(
    topics: Iterable[PlanTopic],
    config: PrioritizationConfig = DEFAULT_CONFIG,
) -> list[PrioritizedTopic]:
    """Weak and medium topics ranked by priority (highest first).

    Duplicate topic ids keep the first occurrence.
    """
    seen: set[uuid.UUID] = set()
    scored: list[tuple[PlanTopic, float]] = []
    for t in topics:
        if t.topic_id in seen or _level(t.level) not in PLANNED_LEVELS:
            continue
        seen.add(t.topic_id)
        scored.append((t, priority_score(t.level, t.score_pct, t.importance, config)))
    scored.sort(key=lambda x: (-x[1], _clamp(x[0].score_pct, 0.0, 100.0),
                               x[0].name or "", str(x[0].topic_id)))
    return [
        PrioritizedTopic(
            topic=t,
            priority=p,
            weakness=round(1.0 - _clamp(t.score_pct, 0.0, 100.0) / 100.0, 6),
            importance=_clamp(t.importance),
            rank=i,
        )
        for i, (t, p) in enumerate(scored, 1)
    ]


# --------------------------------------------------------------------------- #
# Dependencies (Req 6.6)
# --------------------------------------------------------------------------- #


def direct_prerequisites(topic: PlanTopic) -> list[uuid.UUID]:
    """Parent topic plus explicit prerequisites, without self references."""
    out = [topic.parent_id] if topic.parent_id else []
    out.extend(topic.prerequisite_ids)
    return [p for p in dict.fromkeys(out) if p != topic.topic_id]


def build_dependency_map(
    planned_ids: Iterable[uuid.UUID],
    prerequisites: Mapping[uuid.UUID, Iterable[uuid.UUID]],
) -> dict[uuid.UUID, frozenset[uuid.UUID]]:
    """Planned prerequisites of every planned topic.

    ``prerequisites`` maps any topic (planned or not) to its direct
    prerequisites. Unplanned prerequisites are walked through so planned
    topics further up the chain still count.
    """
    planned = list(dict.fromkeys(planned_ids))
    planned_set = set(planned)
    deps: dict[uuid.UUID, frozenset[uuid.UUID]] = {}
    for tid in planned:
        found: set[uuid.UUID] = set()
        visited: set[uuid.UUID] = {tid}
        stack = list(prerequisites.get(tid, ()))
        while stack:
            pid = stack.pop()
            if pid in visited:
                continue
            visited.add(pid)
            if pid in planned_set:
                found.add(pid)  # its own prerequisites are handled by its entry
            else:
                stack.extend(prerequisites.get(pid, ()))
        deps[tid] = frozenset(found)
    return deps


def order_by_dependencies(
    prioritized: Sequence[PrioritizedTopic],
    dependencies: Optional[Mapping[uuid.UUID, Iterable[uuid.UUID]]] = None,
) -> OrderedTopics:
    """Study order: prerequisites first, otherwise by priority rank.

    ``dependencies`` maps a topic to its prerequisites; ids that are not in
    ``prioritized`` are ignored. Without it, dependencies are derived from
    each topic's parent and explicit prerequisites via
    ``build_dependency_map``.
    """
    by_id = {p.topic.topic_id: p for p in prioritized}
    position = {p.topic.topic_id: i for i, p in enumerate(prioritized)}
    if dependencies is None:
        deps = build_dependency_map(
            by_id, {tid: direct_prerequisites(p.topic) for tid, p in by_id.items()}
        )
    else:
        deps = {
            tid: frozenset(d for d in dependencies.get(tid, ()) if d in by_id and d != tid)
            for tid in by_id
        }

    remaining = dict.fromkeys(by_id)  # insertion order = priority rank
    placed: set[uuid.UUID] = set()
    order: list[PrioritizedTopic] = []
    broken: list[tuple[uuid.UUID, uuid.UUID]] = []
    while remaining:
        ready = next((t for t in remaining if deps[t] <= placed), None)
        if ready is None:
            # Cycle: place the highest-ranked remaining topic anyway.
            ready = min(remaining, key=position.__getitem__)
            broken.extend(
                (d, ready) for d in sorted(deps[ready] - placed, key=position.__getitem__)
            )
        del remaining[ready]
        placed.add(ready)
        order.append(by_id[ready])
    return OrderedTopics(topics=order, dependencies=deps, broken_edges=broken)


# --------------------------------------------------------------------------- #
# Time allocation (Req 6.2)
# --------------------------------------------------------------------------- #


def _largest_remainder(weights: Sequence[float], total: int) -> list[int]:
    """Integer split of ``total`` proportional to ``weights`` summing to
    ``total``; ties in the remainder go to the earlier index."""
    if not weights or total <= 0:
        return [0] * len(weights)
    weight_sum = sum(weights)
    if weight_sum <= _EPS:
        weights = [1.0] * len(weights)
        weight_sum = float(len(weights))
    exact = [total * w / weight_sum for w in weights]
    base = [math.floor(x + _EPS) for x in exact]
    left = total - sum(base)
    by_remainder = sorted(range(len(weights)), key=lambda i: (-(exact[i] - base[i]), i))
    for i in by_remainder[:max(0, left)]:
        base[i] += 1
    return base


def allocate_time(
    topics: Sequence[PrioritizedTopic],
    total_minutes: int,
    config: PrioritizationConfig = DEFAULT_CONFIG,
) -> list[TopicAllocation]:
    """Minutes per topic proportional to priority, in the given order.

    The returned minutes always sum to ``total_minutes`` (when there is at
    least one topic). See the module docstring for ``min_minutes``.
    """
    if total_minutes < 0:
        raise ValueError("total_minutes must be >= 0")
    total = int(total_minutes)
    n = len(topics)
    if n == 0:
        return []

    funded = list(range(n))
    floor = config.min_minutes
    if floor > 0 and floor * n > total:
        # Fund the highest-ranked topics; if even one floor does not fit,
        # the top topic gets the whole (small) total.
        keep = total // floor
        if keep == 0:
            floor, keep = 0, 1
        funded = sorted(range(n), key=lambda i: (topics[i].rank, i))[:keep]
        funded.sort()
    minutes = [0] * n
    spare = total - floor * len(funded)
    extra = _largest_remainder([max(0.0, topics[i].priority) for i in funded], spare)
    for i, e in zip(funded, extra):
        minutes[i] = floor + e
    return [
        TopicAllocation(topic=t, minutes=m, share=round(m / total, 6) if total else 0.0)
        for t, m in zip(topics, minutes)
    ]


def plan_topics(
    topics: Iterable[PlanTopic],
    total_minutes: int,
    config: PrioritizationConfig = DEFAULT_CONFIG,
    dependencies: Optional[Mapping[uuid.UUID, Iterable[uuid.UUID]]] = None,
) -> tuple[OrderedTopics, list[TopicAllocation]]:
    """Prioritize, order by dependencies and allocate time in one call."""
    ordered = order_by_dependencies(prioritize_topics(topics, config), dependencies)
    return ordered, allocate_time(ordered.topics, total_minutes, config)


__all__ = [
    "DEFAULT_CONFIG", "LEVEL_MEDIUM", "LEVEL_WEAK", "OrderedTopics", "PLANNED_LEVELS",
    "PlanTopic", "PrioritizationConfig", "PrioritizedTopic", "TopicAllocation",
    "allocate_time", "build_dependency_map", "direct_prerequisites",
    "order_by_dependencies", "plan_topics", "prioritize_topics", "priority_score",
]

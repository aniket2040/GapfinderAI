"""Cross-topic patterns, conceptual gaps and study recommendations (task 15.4).

Requirements 5.5 (similar errors across topics -> conceptual
misunderstandings), 5.6 (recommendations for specific study material
sections), 11.4 (why a recommendation is made), 11.3 and 4.5 (evidence and
grounded sources).

Cross-topic patterns (``find_cross_topic_patterns``)
----------------------------------------------------
Only topics with evaluated answers take part. A pattern needs at least
``RecommendationConfig.min_pattern_topics`` (default 2) topics.

* ``similar_misconception``: misconceptions of different (weak) topics whose
  descriptions are similar. Similarity is the Jaccard index of their word
  sets (``normalize_description``, minus ``STOPWORDS``, which also holds the
  fixed words of the fallback descriptions such as "missing key idea").
  Pairs at or above ``similarity_threshold`` (default 0.5) are linked and
  linked groups (union-find) spanning 2+ topics become a pattern. Strength:
  mean similarity of the linked cross-topic pairs.
* ``question_type_weakness`` / ``difficulty_weakness``: in each topic, a
  question type (difficulty) with at least ``breakdown_min_answers`` answers
  scoring at or below the weak threshold (``PerformanceConfig.weak_max_pct``)
  while the other types (difficulties) of the same topic, also with at least
  ``breakdown_min_answers`` answers, score at least ``breakdown_gap_pct``
  (default 20) points higher. Strength: ``min(1, mean gap / 50)``.
* ``hierarchy_siblings``: 2+ weak topics with the same parent. Strength:
  weak siblings / all children of the parent.
* ``hierarchy_parent_child``: a weak topic with weak children. Strength:
  weak children / all children.
* ``declining_trend``: topics whose trend is ``declining``. Strength:
  ``min(1, mean(-slope) / 10)`` (slope in percentage points per attempt).

Patterns are sorted by strength (then kind and description), capped at
``max_patterns`` and numbered from 1 (``index``).

Conceptual gaps
---------------
``conceptual_gaps_from_llm`` validates the synthesis reply
(``backend.ai.prompts.gap_prompts``): pattern numbers outside the list are
dropped and a gap without a valid pattern is dropped (each gap must rest
on found evidence); topic numbers outside the list are dropped, and a gap
without valid topics takes the topics of its patterns.
``fallback_conceptual_gaps`` makes one gap per pattern with strength >=
``min_gap_strength``, with a fixed explanation per kind
(``recommendation_templates``); confidence is the pattern strength.

Recommendations (``build_recommendations``)
-------------------------------------------
Per weak topic (ascending score):

* ``address_misconception`` for its top ``misconception_recs_per_topic``
  misconceptions (correction and the misconception's citations);
* one ``review_material`` with the topic's study sources (``TopicSources``,
  Req 5.6, see below);
* one ``practice``: the weak question types when other types are not weak,
  otherwise general practice.

Per medium topic with a declining trend: ``review_material``. Other medium
topics get "keep practicing" and insufficient-data topics "take a quiz"
(both ``practice``); strong topics get none. Per conceptual gap, one
recommendation by the kind of its first pattern: similar misconception ->
``address_misconception``, question type/difficulty -> ``practice``,
hierarchy -> ``revisit_prerequisite`` (sources of the parent topic),
declining -> ``general``. With no evaluated answers there is a single
``general`` "take a quiz" recommendation.

Topic sources, in order of preference: citations of the topic's
misconceptions, then the chunks retrieved for them (``"cited"`` when any
misconception citation is included, else ``"context"``); else a topic
filtered RAG search with the topic name (``"search"``); else the chunks
mapped to the topic in ``topic_content_mappings`` with their document
names, best mapping confidence first (``"mapped"``); else ``"none"``
(the recommendation then asks to review notes on the topic). At most
``max_citations`` per topic. Citations in every recommendation are
deduplicated by chunk and renumbered 1..n; correction markers are rewritten
to the new numbers.

Priority (``priority_score`` in [0, 1])::

    score = 0.4 * KIND_WEIGHT[kind] + 0.4 * deficit + 0.2 * signal

``KIND_WEIGHT``: address_misconception 1.0, revisit_prerequisite 0.9,
review_material 0.85, practice 0.6, general 0.4. ``deficit`` is
``1 - score_pct / 100`` averaged over the recommendation's topics with
answers (0.5 when none has answers). ``signal``: misconception severity
(high 1.0, medium 0.6, low 0.3); review sources (cited 1.0, context/search/
mapped 0.7, none 0.3); practice of weak question types 0.7, general
practice 0.5, keep practicing / take a quiz 0.0; gaps: the gap confidence;
general 0.5. The "no answers yet" recommendation has score 1.0. Labels:
``high`` >= 0.7, ``medium`` >= 0.5, else ``low``. Sorted by score, then
kind order, then title; capped at ``max_recommendations``; ids ``rec-1``..

``estimated_minutes``: review 10 per cited section (10..45; 20 without
sources), misconception 10, practice 3 per question, prerequisite 30,
general 15, take a quiz 10.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping, Optional, Sequence

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.ai.gap.misconceptions import Misconception, normalize_description
from backend.ai.gap.performance import (
    PerformanceConfig,
    PerformanceTrend,
    TopicLevel,
    TopicPerformance,
    TrendDirection,
)
from backend.ai.prompts.feedback_templates import citation_key, merge_citations, remap_markers
from backend.ai.prompts.recommendation_templates import (
    difficulty_label,
    fmt_pct,
    join_names,
    question_type_label,
    render,
    sources_list,
)
from backend.ai.retrieval.citations import build_citations, make_snippet
from backend.ai.retrieval.types import RetrievedChunk
from backend.core.cache import cache_result
from backend.core.config import settings
from backend.models.document import ContentChunk, Document
from backend.models.topic import Topic, TopicContentMapping

# Pattern kinds
PATTERN_SIMILAR_MISCONCEPTION = "similar_misconception"
PATTERN_QUESTION_TYPE = "question_type_weakness"
PATTERN_DIFFICULTY = "difficulty_weakness"
PATTERN_SIBLINGS = "hierarchy_siblings"
PATTERN_PARENT_CHILD = "hierarchy_parent_child"
PATTERN_DECLINING = "declining_trend"
PATTERN_KINDS = (PATTERN_SIMILAR_MISCONCEPTION, PATTERN_QUESTION_TYPE, PATTERN_DIFFICULTY,
                 PATTERN_SIBLINGS, PATTERN_PARENT_CHILD, PATTERN_DECLINING)
_HIERARCHY_KINDS = (PATTERN_SIBLINGS, PATTERN_PARENT_CHILD)

# Recommendation kinds
REC_ADDRESS_MISCONCEPTION = "address_misconception"
REC_REVISIT_PREREQUISITE = "revisit_prerequisite"
REC_REVIEW_MATERIAL = "review_material"
REC_PRACTICE = "practice"
REC_GENERAL = "general"
REC_KINDS = (REC_ADDRESS_MISCONCEPTION, REC_REVISIT_PREREQUISITE, REC_REVIEW_MATERIAL,
             REC_PRACTICE, REC_GENERAL)
KIND_WEIGHT = {REC_ADDRESS_MISCONCEPTION: 1.0, REC_REVISIT_PREREQUISITE: 0.9,
               REC_REVIEW_MATERIAL: 0.85, REC_PRACTICE: 0.6, REC_GENERAL: 0.4}

# Source origins
SOURCE_CITED = "cited"
SOURCE_CONTEXT = "context"
SOURCE_SEARCH = "search"
SOURCE_MAPPED = "mapped"
SOURCE_NONE = "none"

GAP_SOURCE_LLM = "llm"
GAP_SOURCE_PATTERN = "pattern"

PRIORITY_HIGH_MIN = 0.7
PRIORITY_MEDIUM_MIN = 0.5
_SEVERITY_SIGNAL = {"high": 1.0, "medium": 0.6, "low": 0.3}
_SOURCE_SIGNAL = {SOURCE_CITED: 1.0, SOURCE_CONTEXT: 0.7, SOURCE_SEARCH: 0.7,
                  SOURCE_MAPPED: 0.7, SOURCE_NONE: 0.3}
_EPS = 1e-9

STOPWORDS = frozenset("""
a an the and or but of to in on at for from by with without as is are was were be been
being it its this that these those than then there their they he she his her we you your
i not no do does did doing has have had can could should would will may might must so
such into onto over under about between also only very more most less least same other
student students answer answers question questions think thinks believes believe
missing key idea repeatedly chose instead tends
""".split())


@dataclass(frozen=True)
class RecommendationConfig:
    """Thresholds and limits for cross-topic analysis and recommendations."""

    similarity_threshold: float = 0.5
    min_pattern_topics: int = 2
    breakdown_min_answers: int = 2
    breakdown_gap_pct: float = 20.0
    max_patterns: int = 10
    min_gap_strength: float = 0.3
    max_conceptual_gaps: int = 5
    max_prompt_misconceptions: int = 3
    llm_retries: int = 1
    misconception_recs_per_topic: int = 2
    max_citations: int = 3
    practice_questions: int = 5
    max_recommendations: int = 20

    def __post_init__(self) -> None:
        if not 0.0 < self.similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be in (0, 1]")
        if self.min_pattern_topics < 2:
            raise ValueError("min_pattern_topics must be >= 2")
        for name in ("breakdown_min_answers", "max_patterns", "max_conceptual_gaps",
                     "max_prompt_misconceptions", "max_citations", "practice_questions",
                     "max_recommendations"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        if self.breakdown_gap_pct < 0 or not 0 <= self.min_gap_strength <= 1:
            raise ValueError("Invalid pattern thresholds")
        if self.llm_retries < 0 or self.misconception_recs_per_topic < 0:
            raise ValueError("llm_retries and misconception_recs_per_topic must be >= 0")


DEFAULT_RECOMMENDATION_CONFIG = RecommendationConfig()


@dataclass(frozen=True)
class TopicNode:
    id: uuid.UUID
    name: Optional[str]
    parent_id: Optional[uuid.UUID]


@dataclass(frozen=True)
class CrossTopicPattern:
    index: int  # 1-based, after ranking
    kind: str
    description: str
    topic_ids: tuple[uuid.UUID, ...]
    topic_names: tuple[Optional[str], ...]
    evidence: tuple[dict[str, Any], ...]  # JSON-safe
    strength: float
    key: Optional[str] = None  # question type or difficulty
    parent_topic_id: Optional[uuid.UUID] = None
    parent_topic_name: Optional[str] = None


@dataclass(frozen=True)
class ConceptualGap:
    index: int
    description: str
    explanation: str
    topic_ids: tuple[uuid.UUID, ...]
    pattern_indices: tuple[int, ...]
    confidence: float
    source: str  # "llm" | "pattern"


@dataclass(frozen=True)
class TopicSources:
    citations: tuple[dict[str, Any], ...]
    origin: str  # cited | context | search | mapped | none


NO_SOURCES = TopicSources((), SOURCE_NONE)


@dataclass(frozen=True)
class Recommendation:
    id: str
    kind: str
    topic_ids: tuple[uuid.UUID, ...]
    topic_names: tuple[Optional[str], ...]
    title: str
    description: str
    reason: str
    citations: tuple[dict[str, Any], ...]
    priority: str
    priority_score: float
    estimated_minutes: int
    source_origin: Optional[str] = None
    pattern_indices: tuple[int, ...] = ()
    misconceptions: tuple[str, ...] = ()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def description_tokens(text: str) -> frozenset[str]:
    return frozenset(t for t in normalize_description(text).split()
                     if t not in STOPWORDS and len(t) > 1)


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _clamp01(value: Any) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if v != v else min(1.0, max(0.0, v))


def priority_label(score: float) -> str:
    if score >= PRIORITY_HIGH_MIN - _EPS:
        return "high"
    if score >= PRIORITY_MEDIUM_MIN - _EPS:
        return "medium"
    return "low"


def priority_score(kind: str, deficit: float, signal: float) -> float:
    return round(_clamp01(0.4 * KIND_WEIGHT[kind] + 0.4 * deficit + 0.2 * signal), 4)


def topic_deficit(topic_ids: Iterable[uuid.UUID],
                  performances: Mapping[uuid.UUID, TopicPerformance]) -> float:
    vals = [1.0 - performances[t].score_pct / 100.0 for t in topic_ids
            if t in performances and performances[t].answered]
    return _clamp01(sum(vals) / len(vals)) if vals else 0.5


# --------------------------------------------------------------------------- #
# Cross-topic patterns
# --------------------------------------------------------------------------- #


def _ordered(ids: Iterable[uuid.UUID], order: Sequence[uuid.UUID]) -> tuple[uuid.UUID, ...]:
    pos = {t: i for i, t in enumerate(order)}
    unique = list(dict.fromkeys(ids))
    return tuple(sorted(unique, key=lambda t: (pos.get(t, len(pos)), str(t))))


def find_similar_misconceptions(
    misconceptions: Mapping[uuid.UUID, Sequence[Misconception]],
    order: Sequence[uuid.UUID],
    names: Mapping[uuid.UUID, Optional[str]],
    cfg: RecommendationConfig,
) -> list[CrossTopicPattern]:
    items = [m for tid in _ordered(misconceptions, order) for m in misconceptions[tid]]
    tokens = [description_tokens(m.description) for m in items]
    parent = list(range(len(items)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    links: list[tuple[int, int, float]] = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if items[i].topic_id == items[j].topic_id:
                continue
            sim = jaccard(tokens[i], tokens[j])
            if sim >= cfg.similarity_threshold - _EPS:
                links.append((i, j, sim))
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(items)):
        groups.setdefault(find(i), []).append(i)
    out = []
    for members in groups.values():
        topics = _ordered((items[i].topic_id for i in members), order)
        if len(topics) < cfg.min_pattern_topics:
            continue
        member_set = set(members)
        sims = [s for i, j, s in links if i in member_set]
        # Lead description: most frequent, then most confident, then first.
        lead = items[min(members, key=lambda i: (-items[i].frequency, -items[i].confidence, i))]
        out.append(CrossTopicPattern(
            index=0, kind=PATTERN_SIMILAR_MISCONCEPTION,
            description=render("pattern_similar_misconception",
                               topics=join_names(names.get(t) for t in topics),
                               description=lead.description),
            topic_ids=topics, topic_names=tuple(names.get(t) for t in topics),
            evidence=tuple({"topic_id": str(items[i].topic_id),
                            "description": items[i].description,
                            "frequency": items[i].frequency,
                            "severity": items[i].severity} for i in sorted(members)),
            strength=round(sum(sims) / len(sims), 4),
        ))
    return out


def find_breakdown_weaknesses(
    performances: Mapping[uuid.UUID, TopicPerformance],
    order: Sequence[uuid.UUID],
    attr: str,
    names: Mapping[uuid.UUID, Optional[str]],
    perf_cfg: PerformanceConfig,
    cfg: RecommendationConfig,
) -> list[CrossTopicPattern]:
    """``attr`` is ``by_question_type`` or ``by_difficulty``."""
    kind = PATTERN_QUESTION_TYPE if attr == "by_question_type" else PATTERN_DIFFICULTY
    label_of = question_type_label if kind == PATTERN_QUESTION_TYPE else difficulty_label
    hits: dict[str, list[dict[str, Any]]] = {}
    for tid in _ordered(performances, order):
        perf = performances[tid]
        if not perf.answered:
            continue
        stats = getattr(perf, attr)
        for key, s in stats.items():
            if s.answered < cfg.breakdown_min_answers or s.score_pct > perf_cfg.weak_max_pct + _EPS:
                continue
            others = [o for k, o in stats.items() if k != key]
            other_n = sum(o.answered for o in others)
            if other_n < cfg.breakdown_min_answers:
                continue
            other_pct = sum(o.score_pct * o.answered for o in others) / other_n
            if other_pct - s.score_pct < cfg.breakdown_gap_pct - _EPS:
                continue
            hits.setdefault(key, []).append({
                "topic_id": tid, "answered": s.answered, "score_pct": s.score_pct,
                "other_answered": other_n, "other_score_pct": round(other_pct, 4),
            })
    out = []
    for key, evid in hits.items():
        if len(evid) < cfg.min_pattern_topics:
            continue
        topics = tuple(e["topic_id"] for e in evid)
        n = sum(e["answered"] for e in evid)
        on = sum(e["other_answered"] for e in evid)
        score = sum(e["score_pct"] * e["answered"] for e in evid) / n
        other = sum(e["other_score_pct"] * e["other_answered"] for e in evid) / on
        gap = sum(e["other_score_pct"] - e["score_pct"] for e in evid) / len(evid)
        topic_names = tuple(names.get(t) or performances[t].topic_name for t in topics)
        out.append(CrossTopicPattern(
            index=0, kind=kind, key=key,
            description=render(f"pattern_{kind}", label=label_of(key).capitalize(),
                               topics=join_names(topic_names), score=fmt_pct(score),
                               other=fmt_pct(other)),
            topic_ids=topics, topic_names=topic_names,
            evidence=tuple({**e, "topic_id": str(e["topic_id"])} for e in evid),
            strength=round(min(1.0, gap / 50.0), 4),
        ))
    return out


def find_hierarchy_patterns(
    weak_topic_ids: Sequence[uuid.UUID],
    hierarchy: Mapping[uuid.UUID, TopicNode],
    names: Mapping[uuid.UUID, Optional[str]],
    cfg: RecommendationConfig,
) -> list[CrossTopicPattern]:
    children: dict[uuid.UUID, list[uuid.UUID]] = {}
    for node in hierarchy.values():
        if node.parent_id is not None:
            children.setdefault(node.parent_id, []).append(node.id)
    weak = list(dict.fromkeys(weak_topic_ids))
    weak_set = set(weak)

    def name(t: uuid.UUID) -> Optional[str]:
        return names.get(t) or (hierarchy[t].name if t in hierarchy else None)

    out = []
    by_parent: dict[uuid.UUID, list[uuid.UUID]] = {}
    for t in weak:
        node = hierarchy.get(t)
        if node is not None and node.parent_id is not None:
            by_parent.setdefault(node.parent_id, []).append(t)
    for pid, sibs in by_parent.items():
        total = len(children.get(pid, [])) or len(sibs)
        if len(sibs) >= cfg.min_pattern_topics:
            out.append(CrossTopicPattern(
                index=0, kind=PATTERN_SIBLINGS,
                description=render("pattern_hierarchy_siblings", count=len(sibs),
                                   parent=name(pid) or render("unknown_topic"),
                                   topics=join_names(name(t) for t in sibs)),
                topic_ids=tuple(sibs), topic_names=tuple(name(t) for t in sibs),
                evidence=tuple({"topic_id": str(t), "parent_topic_id": str(pid),
                                "children": total} for t in sibs),
                strength=round(len(sibs) / total, 4),
                parent_topic_id=pid, parent_topic_name=name(pid),
            ))
        if pid in weak_set and 1 + len(sibs) >= cfg.min_pattern_topics:
            total_children = len(children.get(pid, [])) or len(sibs)
            out.append(CrossTopicPattern(
                index=0, kind=PATTERN_PARENT_CHILD,
                description=render("pattern_hierarchy_parent_child",
                                   parent=name(pid) or render("unknown_topic"),
                                   topics=join_names(name(t) for t in sibs)),
                topic_ids=(pid, *sibs), topic_names=(name(pid), *(name(t) for t in sibs)),
                evidence=tuple({"topic_id": str(t), "parent_topic_id": str(pid),
                                "children": total_children} for t in sibs),
                strength=round(len(sibs) / total_children, 4),
                parent_topic_id=pid, parent_topic_name=name(pid),
            ))
    return out


def find_declining_trends(
    trends: Mapping[uuid.UUID, PerformanceTrend],
    order: Sequence[uuid.UUID],
    names: Mapping[uuid.UUID, Optional[str]],
    cfg: RecommendationConfig,
) -> list[CrossTopicPattern]:
    topics = tuple(t for t in _ordered(trends, order)
                   if trends[t].direction is TrendDirection.DECLINING)
    if len(topics) < cfg.min_pattern_topics:
        return []
    slopes = [-trends[t].slope for t in topics]
    return [CrossTopicPattern(
        index=0, kind=PATTERN_DECLINING,
        description=render("pattern_declining_trend", count=len(topics),
                           topics=join_names(names.get(t) for t in topics)),
        topic_ids=topics, topic_names=tuple(names.get(t) for t in topics),
        evidence=tuple({"topic_id": str(t), "slope": trends[t].slope,
                        "first_score": trends[t].first_score,
                        "last_score": trends[t].last_score,
                        "n_points": trends[t].n_points} for t in topics),
        strength=round(min(1.0, max(0.0, sum(slopes) / len(slopes) / 10.0)), 4),
    )]


def rank_patterns(patterns: Iterable[CrossTopicPattern], limit: int) -> list[CrossTopicPattern]:
    kind_rank = {k: i for i, k in enumerate(PATTERN_KINDS)}
    ranked = sorted(patterns, key=lambda p: (-p.strength, kind_rank[p.kind], p.description))
    return [replace(p, index=i) for i, p in enumerate(ranked[:limit], 1)]


def find_cross_topic_patterns(
    *,
    performances: Mapping[uuid.UUID, TopicPerformance],
    trends: Mapping[uuid.UUID, PerformanceTrend],
    misconceptions: Mapping[uuid.UUID, Sequence[Misconception]],
    weak_topic_ids: Sequence[uuid.UUID],
    hierarchy: Mapping[uuid.UUID, TopicNode],
    order: Sequence[uuid.UUID],
    names: Mapping[uuid.UUID, Optional[str]],
    perf_cfg: PerformanceConfig,
    cfg: RecommendationConfig = DEFAULT_RECOMMENDATION_CONFIG,
) -> list[CrossTopicPattern]:
    """All pattern kinds, ranked and numbered (see the module docstring)."""
    with_data = {t: p for t, p in performances.items() if p.answered}
    found = (
        find_similar_misconceptions(misconceptions, order, names, cfg)
        + find_breakdown_weaknesses(with_data, order, "by_question_type", names, perf_cfg, cfg)
        + find_breakdown_weaknesses(with_data, order, "by_difficulty", names, perf_cfg, cfg)
        + find_hierarchy_patterns(weak_topic_ids, hierarchy, names, cfg)
        + find_declining_trends({t: tr for t, tr in trends.items() if t in with_data},
                                order, names, cfg)
    )
    return rank_patterns(found, cfg.max_patterns)


TOPIC_HIERARCHY_CACHE_NAMESPACE = "topic_hierarchy"


def _encode_hierarchy(hierarchy: Mapping[uuid.UUID, TopicNode]) -> list[list[Optional[str]]]:
    return [[str(n.id), n.name, str(n.parent_id) if n.parent_id else None]
            for n in hierarchy.values()]


def _decode_hierarchy(rows: Sequence[Sequence[Optional[str]]]) -> dict[uuid.UUID, TopicNode]:
    nodes = [TopicNode(uuid.UUID(r[0]), r[1], uuid.UUID(r[2]) if r[2] else None)
             for r in rows]  # type: ignore[arg-type]
    return {n.id: n for n in nodes}


@cache_result(
    TOPIC_HIERARCHY_CACHE_NAMESPACE,
    ttl=lambda: settings.CACHE_TOPIC_HIERARCHY_TTL_SECONDS,
    encode=_encode_hierarchy,
    decode=_decode_hierarchy,
)
async def fetch_topic_hierarchy(session: AsyncSession, user_id: uuid.UUID
                                ) -> dict[uuid.UUID, TopicNode]:
    """Every topic of the user (id, name, parent); read only.

    Cached per user in Redis. Call ``fetch_topic_hierarchy.invalidate(user_id)``
    after the user's topics change (done when syllabus topics are saved).
    """
    rows = await session.execute(
        select(Topic.id, Topic.name, Topic.parent_topic_id).where(Topic.user_id == user_id))
    return {r.id: TopicNode(r.id, r.name, r.parent_topic_id) for r in rows}


# --------------------------------------------------------------------------- #
# Conceptual gaps
# --------------------------------------------------------------------------- #


def _gap_explanation(p: CrossTopicPattern) -> str:
    label = ""
    if p.kind == PATTERN_QUESTION_TYPE and p.key:
        label = question_type_label(p.key)
    elif p.kind == PATTERN_DIFFICULTY and p.key:
        label = difficulty_label(p.key).capitalize()
    return render(f"gap_{p.kind}", label=label,
                  parent=p.parent_topic_name or render("unknown_topic"))


def fallback_conceptual_gaps(patterns: Sequence[CrossTopicPattern],
                             cfg: RecommendationConfig) -> list[ConceptualGap]:
    strong = [p for p in patterns if p.strength >= cfg.min_gap_strength - _EPS]
    return [
        ConceptualGap(index=i, description=p.description, explanation=_gap_explanation(p),
                      topic_ids=p.topic_ids, pattern_indices=(p.index,),
                      confidence=p.strength, source=GAP_SOURCE_PATTERN)
        for i, p in enumerate(strong[: cfg.max_conceptual_gaps], 1)
    ]


def conceptual_gaps_from_llm(
    items: Sequence[Any],
    patterns: Sequence[CrossTopicPattern],
    topic_order: Sequence[uuid.UUID],
    cfg: RecommendationConfig,
) -> list[ConceptualGap]:
    """Validate ``ConceptualGapItem``-like objects (description, explanation,
    topics, patterns, confidence); numbers are 1-based prompt indices."""
    by_index = {p.index: p for p in patterns}
    out: list[ConceptualGap] = []
    for item in items:
        pats = [n for n in dict.fromkeys(item.patterns) if n in by_index]
        description = " ".join(str(item.description or "").split())
        if not pats or not description:
            continue
        topics = [topic_order[n - 1] for n in dict.fromkeys(item.topics)
                  if 1 <= n <= len(topic_order)]
        if not topics:
            topics = [t for n in pats for t in by_index[n].topic_ids]
        explanation = " ".join(str(item.explanation or "").split()) \
            or _gap_explanation(by_index[pats[0]])
        out.append(ConceptualGap(
            index=len(out) + 1, description=description[:500], explanation=explanation[:800],
            topic_ids=tuple(dict.fromkeys(topics)), pattern_indices=tuple(pats),
            confidence=round(_clamp01(item.confidence), 4), source=GAP_SOURCE_LLM,
        ))
        if len(out) >= cfg.max_conceptual_gaps:
            break
    return out


# --------------------------------------------------------------------------- #
# Topic sources (Req 5.6)
# --------------------------------------------------------------------------- #


def chunk_citations(chunks: Sequence[RetrievedChunk]) -> list[dict[str, Any]]:
    return [
        {"marker": c.marker, "chunk_id": str(c.chunk_id), "document_id": str(c.document_id),
         "file_name": c.file_name, "chunk_index": c.chunk_index, "snippet": c.snippet,
         "relevance_score": c.relevance_score, "metadata": dict(c.metadata)}
        for c in build_citations(list(range(1, len(chunks) + 1)), chunks)
    ]


def initial_sources(misconceptions: Sequence[Misconception],
                    context: Sequence[RetrievedChunk], limit: int) -> TopicSources:
    """Misconception citations first, then the retrieved context chunks."""
    cited = [c for m in misconceptions for c in m.citations if isinstance(c, Mapping)]
    merged = merge_citations(cited, chunk_citations(context), max_total=limit)[:limit]
    if not merged:
        return NO_SOURCES
    cited_keys = {citation_key(c) for c in cited}
    origin = SOURCE_CITED if any(citation_key(c) in cited_keys for c in merged) \
        else SOURCE_CONTEXT
    return TopicSources(tuple(merged), origin)


async def fetch_mapped_sources(session: AsyncSession, user_id: uuid.UUID,
                               topic_id: uuid.UUID, limit: int) -> TopicSources:
    """Chunks mapped to the topic, with document names; user scoped, read only."""
    stmt = (
        select(ContentChunk.id, ContentChunk.document_id, ContentChunk.chunk_index,
               ContentChunk.content, ContentChunk.metadata_, Document.file_name,
               Document.document_type, TopicContentMapping.confidence_score)
        .join(ContentChunk, TopicContentMapping.chunk_id == ContentChunk.id)
        .join(Document, ContentChunk.document_id == Document.id)
        .join(Topic, TopicContentMapping.topic_id == Topic.id)
        .where(TopicContentMapping.topic_id == topic_id, Topic.user_id == user_id,
               Document.user_id == user_id)
        .order_by(TopicContentMapping.confidence_score.desc(), Document.file_name,
                  ContentChunk.chunk_index)
        .limit(limit)
    )
    rows = (await session.execute(stmt)).all()
    citations = []
    for i, r in enumerate(rows, 1):
        meta: dict[str, Any] = {"retrieval_method": "topic_mapping",
                                "document_type": getattr(r.document_type, "value",
                                                         r.document_type)}
        chunk_meta = r.metadata_ if isinstance(r.metadata_, Mapping) else {}
        if chunk_meta.get("section") is not None:
            meta["section"] = chunk_meta["section"]
        citations.append({
            "marker": i, "chunk_id": str(r.id), "document_id": str(r.document_id),
            "file_name": r.file_name, "chunk_index": r.chunk_index,
            "snippet": make_snippet(r.content or ""),
            "relevance_score": round(_clamp01(r.confidence_score), 4), "metadata": meta,
        })
    return TopicSources(tuple(citations), SOURCE_MAPPED) if citations else NO_SOURCES


# --------------------------------------------------------------------------- #
# Recommendations
# --------------------------------------------------------------------------- #


@dataclass
class _Draft:
    kind: str
    topic_ids: tuple[uuid.UUID, ...]
    title: str
    description: str
    reason: str
    score: float
    minutes: int
    citations: tuple[dict[str, Any], ...] = ()
    source_origin: Optional[str] = None
    pattern_indices: tuple[int, ...] = ()
    misconceptions: tuple[str, ...] = field(default_factory=tuple)


def _join_text(*parts: Optional[str]) -> str:
    return " ".join(p.strip() for p in parts if p and p.strip())


def _review_minutes(n: int) -> int:
    return min(45, max(10, 10 * n)) if n else 20


def _review_draft(tid: uuid.UUID, name: Optional[str], sources: TopicSources, lead: str,
                  deficit: float) -> _Draft:
    topic = name or render("unknown_topic")
    if sources.citations:
        title = render("title_review_material", topic=topic)
        desc = render("desc_review_sections", sources=sources_list(sources.citations))
        why = render(f"reason_sources_{sources.origin}", topic=topic)
    else:
        title = render("title_review_topic", topic=topic)
        desc = render("desc_review_topic", topic=topic)
        why = render("reason_no_sources", topic=topic)
    return _Draft(REC_REVIEW_MATERIAL, (tid,), title, desc, _join_text(lead, why),
                  priority_score(REC_REVIEW_MATERIAL, deficit, _SOURCE_SIGNAL[sources.origin]),
                  _review_minutes(len(sources.citations)), sources.citations, sources.origin)


def _misconception_draft(m: Misconception, name: Optional[str], perf: TopicPerformance,
                         deficit: float) -> _Draft:
    topic = name or render("unknown_topic")
    citations = merge_citations(list(m.citations))
    position = {citation_key(c): c["marker"] for c in citations}
    mapping: dict[int, int] = {}
    for old in m.citations:
        marker = old.get("marker") if isinstance(old, Mapping) else None
        if isinstance(marker, int) and not isinstance(marker, bool):
            mapping.setdefault(marker, position[citation_key(old)])
    correction = remap_markers(m.correction, mapping) if m.correction else ""
    parts = [render("desc_address_misconception", description=m.description)]
    if correction:
        parts.append(render("desc_correction", correction=correction))
    if citations:
        parts.append(render("desc_review_sections", sources=sources_list(citations)))
    reason = _join_text(
        render("reason_misconception", frequency=m.frequency, topic=topic, severity=m.severity),
        render("reason_weak_score", topic=topic, score=fmt_pct(perf.score_pct)))
    return _Draft(REC_ADDRESS_MISCONCEPTION, (m.topic_id,),
                  render("title_address_misconception", topic=topic), "\n".join(parts), reason,
                  priority_score(REC_ADDRESS_MISCONCEPTION, deficit,
                                 _SEVERITY_SIGNAL.get(m.severity, 0.6)),
                  10, tuple(citations), misconceptions=(m.description,))


def _practice_draft(perf: TopicPerformance, perf_cfg: PerformanceConfig,
                    cfg: RecommendationConfig, deficit: float) -> _Draft:
    topic = perf.topic_name or render("unknown_topic")
    stats = perf.by_question_type
    weak_types = [k for k, s in stats.items() if s.score_pct <= perf_cfg.weak_max_pct + _EPS]
    n = cfg.practice_questions
    if weak_types and len(weak_types) < len(stats):
        labels = join_names(question_type_label(k) for k in weak_types)
        details = join_names(render("reason_type_detail", score=fmt_pct(stats[k].score_pct),
                                    label=question_type_label(k)) for k in weak_types)
        return _Draft(REC_PRACTICE, (perf.topic_id,),
                      render("title_practice_types", types=labels, topic=topic),
                      render("desc_practice_types", count=n, types=labels, topic=topic),
                      render("reason_weak_types", details=details, topic=topic,
                             score=fmt_pct(perf.score_pct)),
                      priority_score(REC_PRACTICE, deficit, 0.7), 3 * n)
    return _Draft(REC_PRACTICE, (perf.topic_id,), render("title_practice", topic=topic),
                  render("desc_practice", count=n, topic=topic),
                  _join_text(render("reason_weak_score", topic=topic,
                                    score=fmt_pct(perf.score_pct)),
                             render("reason_practice", topic=topic)),
                  priority_score(REC_PRACTICE, deficit, 0.5), 3 * n)


def _gap_draft(
    gap: ConceptualGap,
    patterns: Mapping[int, CrossTopicPattern],
    performances: Mapping[uuid.UUID, TopicPerformance],
    misconceptions: Mapping[uuid.UUID, Sequence[Misconception]],
    sources: Mapping[uuid.UUID, TopicSources],
    names: Mapping[uuid.UUID, Optional[str]],
    cfg: RecommendationConfig,
) -> Optional[_Draft]:
    pats = [patterns[i] for i in gap.pattern_indices if i in patterns]
    if not pats:
        return None
    lead = pats[0]
    topics = gap.topic_ids
    pattern_names = {t: n for p in pats for t, n in zip(p.topic_ids, p.topic_names)}
    topic_text = join_names(names.get(t) or pattern_names.get(t) for t in topics)
    gap_text = _join_text(gap.description, gap.explanation)
    reason = render("reason_pattern", patterns=" ".join(p.description for p in pats))
    deficit = topic_deficit(topics, performances)
    signal = gap.confidence
    citations: list[dict[str, Any]] = []
    if lead.kind == PATTERN_SIMILAR_MISCONCEPTION:
        wanted = {(e["topic_id"], e["description"]) for e in lead.evidence}
        cited = [c for t in lead.topic_ids for m in misconceptions.get(t, [])
                 if (str(t), m.description) in wanted for c in m.citations]
        if not cited:
            cited = [c for t in topics for c in sources.get(t, NO_SOURCES).citations]
        citations = merge_citations(cited)[: cfg.max_citations]
        kind, minutes = REC_ADDRESS_MISCONCEPTION, 15
        title = render("title_gap_misconception", topics=topic_text)
        desc = render("desc_gap_misconception", gap=gap_text, topics=topic_text)
    elif lead.kind in (PATTERN_QUESTION_TYPE, PATTERN_DIFFICULTY):
        label = (question_type_label(lead.key or "") if lead.kind == PATTERN_QUESTION_TYPE
                 else difficulty_label(lead.key or ""))
        kind, minutes = REC_PRACTICE, 3 * cfg.practice_questions * max(1, len(topics))
        title = render("title_gap_practice", label=label)
        desc = render("desc_gap_practice", gap=gap_text, topics=topic_text)
    elif lead.kind in _HIERARCHY_KINDS and lead.parent_topic_id is not None:
        parent = lead.parent_topic_name or render("unknown_topic")
        children = tuple(t for t in topics if t != lead.parent_topic_id)
        topics = (lead.parent_topic_id, *children)
        citations = list(sources.get(lead.parent_topic_id, NO_SOURCES).citations)
        kind, minutes = REC_REVISIT_PREREQUISITE, 30
        title = render("title_gap_prerequisite", parent=parent)
        desc = render("desc_gap_prerequisite", gap=gap_text, parent=parent,
                      topics=join_names(names.get(t) for t in children) or parent)
        deficit = topic_deficit(topics, performances)
    else:
        cited = [c for t in topics for c in sources.get(t, NO_SOURCES).citations]
        citations = merge_citations(cited)[: cfg.max_citations]
        kind, minutes = REC_GENERAL, 15
        title = render("title_gap_general", topics=topic_text)
        desc = render("desc_gap_general", gap=gap_text, topics=topic_text)
    citations = merge_citations(citations)
    if citations:
        desc = "\n".join([desc, render("desc_review_sections", sources=sources_list(citations))])
    return _Draft(kind, tuple(topics), title, desc, reason,
                  priority_score(kind, deficit, signal), minutes, tuple(citations),
                  pattern_indices=tuple(p.index for p in pats))


def is_declining(trend: Optional[PerformanceTrend]) -> bool:
    return trend is not None and trend.direction is TrendDirection.DECLINING


def review_topic_ids(
    weak: Sequence[uuid.UUID], medium: Sequence[uuid.UUID],
    trends: Mapping[uuid.UUID, PerformanceTrend],
) -> list[uuid.UUID]:
    """Topics that get a ``review_material`` recommendation (the gaps)."""
    return list(dict.fromkeys(list(weak) + [t for t in medium if is_declining(trends.get(t))]))


def prerequisite_topic_ids(gaps: Sequence[ConceptualGap],
                           patterns: Sequence[CrossTopicPattern]) -> list[uuid.UUID]:
    by_index = {p.index: p for p in patterns}
    out = []
    for g in gaps:
        lead = next((by_index[i] for i in g.pattern_indices if i in by_index), None)
        if lead is not None and lead.kind in _HIERARCHY_KINDS and lead.parent_topic_id:
            out.append(lead.parent_topic_id)
    return list(dict.fromkeys(out))


def build_recommendations(
    *,
    has_data: bool,
    performances: Mapping[uuid.UUID, TopicPerformance],
    weak_topic_ids: Sequence[uuid.UUID],
    medium_topic_ids: Sequence[uuid.UUID],
    insufficient_topic_ids: Sequence[uuid.UUID],
    trends: Mapping[uuid.UUID, PerformanceTrend],
    misconceptions: Mapping[uuid.UUID, Sequence[Misconception]],
    patterns: Sequence[CrossTopicPattern],
    gaps: Sequence[ConceptualGap],
    sources: Mapping[uuid.UUID, TopicSources],
    names: Mapping[uuid.UUID, Optional[str]],
    perf_cfg: PerformanceConfig,
    cfg: RecommendationConfig = DEFAULT_RECOMMENDATION_CONFIG,
) -> list[Recommendation]:
    """Ranked recommendations (rules and priority in the module docstring)."""
    drafts: list[_Draft] = []
    if not has_data:
        drafts.append(_Draft(REC_GENERAL, (), render("title_get_started"),
                             render("desc_get_started"), render("reason_no_data"), 1.0, 10))
    for tid in weak_topic_ids:
        perf = performances.get(tid)
        if perf is None:
            continue
        name = names.get(tid) or perf.topic_name
        topic = name or render("unknown_topic")
        deficit = topic_deficit([tid], performances)
        for m in list(misconceptions.get(tid, []))[: cfg.misconception_recs_per_topic]:
            drafts.append(_misconception_draft(m, name, perf, deficit))
        drafts.append(_review_draft(
            tid, name, sources.get(tid, NO_SOURCES),
            render("reason_weak_score", topic=topic, score=fmt_pct(perf.score_pct)), deficit))
        drafts.append(_practice_draft(perf, perf_cfg, cfg, deficit))
    for tid in medium_topic_ids:
        perf = performances.get(tid)
        if perf is None:
            continue
        name = names.get(tid) or perf.topic_name
        topic = name or render("unknown_topic")
        deficit = topic_deficit([tid], performances)
        trend = trends.get(tid)
        if is_declining(trend):
            drafts.append(_review_draft(
                tid, name, sources.get(tid, NO_SOURCES),
                render("reason_declining", topic=topic, first=fmt_pct(trend.first_score),
                       last=fmt_pct(trend.last_score)), deficit))
        else:
            drafts.append(_Draft(REC_PRACTICE, (tid,), render("title_keep_practicing", topic=topic),
                                 render("desc_keep_practicing", topic=topic),
                                 render("reason_medium", topic=topic,
                                        score=fmt_pct(perf.score_pct)),
                                 priority_score(REC_PRACTICE, deficit, 0.0),
                                 3 * cfg.practice_questions))
    for tid in insufficient_topic_ids:
        perf = performances.get(tid)
        name = names.get(tid) or (perf.topic_name if perf else None)
        topic = name or render("unknown_topic")
        drafts.append(_Draft(REC_PRACTICE, (tid,), render("title_take_quiz", topic=topic),
                             render("desc_take_quiz", count=perf_cfg.confident_answers,
                                    topic=topic),
                             render("reason_insufficient", topic=topic),
                             priority_score(REC_PRACTICE, 0.5, 0.0), 10))
    by_index = {p.index: p for p in patterns}
    # Gaps giving the same kind of recommendation for the same topics (for
    # example weak siblings and weak parent with those children) are merged:
    # one recommendation listing every supporting pattern.
    gap_drafts: dict[tuple[str, frozenset[uuid.UUID]], _Draft] = {}
    for gap in gaps:
        d = _gap_draft(gap, by_index, performances, misconceptions, sources, names, cfg)
        if d is None:
            continue
        key = (d.kind, frozenset(d.topic_ids))
        prev = gap_drafts.get(key)
        if prev is None:
            gap_drafts[key] = d
            drafts.append(d)
            continue
        extra = [i for i in d.pattern_indices if i not in prev.pattern_indices]
        if extra:
            prev.pattern_indices += tuple(extra)
            prev.reason = render("reason_pattern", patterns=" ".join(
                by_index[i].description for i in prev.pattern_indices))
        prev.score = max(prev.score, d.score)

    kind_rank = {k: i for i, k in enumerate(REC_KINDS)}
    drafts.sort(key=lambda d: (-d.score, kind_rank[d.kind], d.title))
    out = []
    for i, d in enumerate(drafts[: cfg.max_recommendations], 1):
        topic_names = tuple(names.get(t) or (performances[t].topic_name if t in performances
                                             else None) for t in d.topic_ids)
        out.append(Recommendation(
            id=f"rec-{i}", kind=d.kind, topic_ids=d.topic_ids, topic_names=topic_names,
            title=d.title, description=d.description, reason=d.reason,
            citations=tuple(merge_citations(list(d.citations))), priority=priority_label(d.score),
            priority_score=d.score, estimated_minutes=int(d.minutes),
            source_origin=d.source_origin, pattern_indices=d.pattern_indices,
            misconceptions=d.misconceptions,
        ))
    return out


# --------------------------------------------------------------------------- #
# JSON forms
# --------------------------------------------------------------------------- #


def pattern_to_dict(p: CrossTopicPattern) -> dict[str, Any]:
    return {
        "index": p.index, "kind": p.kind, "description": p.description,
        "topic_ids": [str(t) for t in p.topic_ids], "topic_names": list(p.topic_names),
        "evidence": [dict(e) for e in p.evidence], "strength": p.strength, "key": p.key,
        "parent_topic_id": str(p.parent_topic_id) if p.parent_topic_id else None,
        "parent_topic_name": p.parent_topic_name,
    }


def gap_to_dict(g: ConceptualGap) -> dict[str, Any]:
    return {
        "index": g.index, "description": g.description, "explanation": g.explanation,
        "topic_ids": [str(t) for t in g.topic_ids], "pattern_indices": list(g.pattern_indices),
        "confidence": g.confidence, "source": g.source,
    }


def recommendation_to_dict(r: Recommendation) -> dict[str, Any]:
    return {
        "id": r.id, "kind": r.kind, "topic_ids": [str(t) for t in r.topic_ids],
        "topic_names": list(r.topic_names), "title": r.title, "description": r.description,
        "reason": r.reason, "citations": [dict(c) for c in r.citations],
        "priority": r.priority, "priority_score": r.priority_score,
        "estimated_minutes": r.estimated_minutes, "source_origin": r.source_origin,
        "pattern_indices": list(r.pattern_indices), "misconceptions": list(r.misconceptions),
    }


__all__ = [
    "DEFAULT_RECOMMENDATION_CONFIG", "ConceptualGap", "CrossTopicPattern", "KIND_WEIGHT",
    "NO_SOURCES", "PATTERN_DECLINING", "PATTERN_DIFFICULTY", "PATTERN_KINDS",
    "PATTERN_PARENT_CHILD", "PATTERN_QUESTION_TYPE", "PATTERN_SIBLINGS",
    "PATTERN_SIMILAR_MISCONCEPTION", "REC_ADDRESS_MISCONCEPTION", "REC_GENERAL", "REC_KINDS",
    "REC_PRACTICE", "REC_REVIEW_MATERIAL", "REC_REVISIT_PREREQUISITE", "Recommendation",
    "RecommendationConfig", "SOURCE_CITED", "SOURCE_CONTEXT", "SOURCE_MAPPED", "SOURCE_NONE",
    "SOURCE_SEARCH", "TopicNode", "TopicSources", "build_recommendations", "chunk_citations",
    "conceptual_gaps_from_llm", "description_tokens", "fallback_conceptual_gaps",
    "fetch_mapped_sources", "fetch_topic_hierarchy", "find_cross_topic_patterns",
    "gap_to_dict", "initial_sources", "jaccard", "pattern_to_dict", "prerequisite_topic_ids",
    "priority_label", "priority_score", "recommendation_to_dict", "review_topic_ids",
]

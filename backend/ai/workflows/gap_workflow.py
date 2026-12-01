"""Gap analysis workflow (design: "6. Gap Analyzer Component",
"LangGraph Workflow: Gap Analysis").

Graph layout (tasks 15.2, 15.3, 15.4)::

    fetch_attempts -> group_by_topic -> classify_topics -> analyze_trends
      -> fetch_errors -> rag_retrieve -> llm_analyze_errors
      -> identify_misconceptions -> cross_topic_analysis -> llm_synthesize
      -> generate_recommendations -> save_gap_report -> END

Any node that sets the user-safe ``error`` routes to END. ``NODES`` lists
the nodes in order. The design's "For Each Weak Topic" loop is meant to run inside a node
over ``weak_topic_ids`` (as the quiz workflow does per slot), so the graph
stays linear and ``run_gap_analysis`` stays equivalent to the compiled graph.

Nodes:

1. ``fetch_attempts``: validates the inputs (``user_id``; optional
   ``topic_ids``, ``since``/``until``, ``completed_only``,
   ``analysis_config``) and loads the user's evaluated answers with
   ``fetch_topic_answer_records`` (only the user's attempts and questions,
   see ``backend.ai.gap.performance``). Requested topics must belong to the
   user: unknown or foreign IDs are dropped with a warning; if none is left
   the request fails with ``MSG_TOPICS_NOT_FOUND``. No evaluated answers is
   not an error: the analysis is empty (``has_data=False``) and
   ``MSG_NO_RESULTS`` is added to ``warnings``, so callers can still show
   or save a "nothing analysed yet" report.
2. ``group_by_topic``: ``records_by_topic`` (topic id -> records, oldest
   first), ``topic_names`` and ``analyzed_topic_ids``: the requested topics
   in request order (including those without answers), or, without a
   filter, every topic with answers in order of first answer.
3. ``classify_topics``: ``aggregate_topic_scores`` and ``summarize_levels``
   (Req 5.1, 5.3). Each ``TopicPerformance`` carries its explanation and
   evidence (Req 11.3). Also writes ``overall_score_pct`` (mean of all
   counted answers, ``None`` without answers).
4. ``analyze_trends``: per-topic trends (``analyze_trends``, Req 5.2) and
   ``overall_trend``: one point per attempt with counted answers, valued at
   the mean score (percent) of all that attempt's counted answers in the
   analysis scope, classified with the same thresholds as topic trends.

Misconception nodes (task 15.3, Req 5.4, 4.5, 11.3; details and fallback
heuristics in ``backend.ai.gap.misconceptions``). Only weak topics are
analysed, as in the design; with no weak topics every node is a no-op and
``misconceptions`` is ``{}``.

5. ``fetch_errors``: ``error_records`` per weak topic: the most recent
   answers with score < 1 (``MisconceptionConfig.max_errors_per_topic``)
   with question, student answer, correct answer and grader details.
6. ``rag_retrieve``: ``misconception_context`` per topic with errors,
   from ``rag_engine.retrieve`` (query from the topic name, missed key
   points, grader misconceptions and question texts; ``topic_filter`` set
   to the topic). No engine gives empty context; a failure adds a warning.
7. ``llm_analyze_errors``: ``misconception_analysis`` per topic, using
   ``gap_prompts``; topics run concurrently (bounded by
   ``llm_concurrency``; no database access). An unparseable reply or a
   failed call is retried ``llm_retries`` times; a topic that still fails
   is left out and a warning is added.
8. ``identify_misconceptions``: ``misconceptions`` per weak topic:
   validated LLM findings (evidence and citations checked), or the grader
   and heuristic fallback; deduplicated and ranked.

Cross-topic analysis and recommendations (task 15.4, Req 5.5, 5.6, 11.4;
pattern definitions, recommendation rules and the priority formula are in
``backend.ai.gap.recommendations``). Without evaluated answers no patterns
or gaps are produced and the only recommendation is "take a quiz".

9. ``cross_topic_analysis``: ``topic_hierarchy`` (the user's topics with
   parents) and ``cross_topic_patterns``: similar misconceptions across
   topics, question-type and difficulty weaknesses shared by topics, weak
   siblings / weak parent with weak children, declining trends.
10. ``llm_synthesize``: ``conceptual_gaps`` from the patterns. With an LLM,
    the synthesis prompt (``gap_prompts.build_synthesis_messages``) is
    retried ``RecommendationConfig.llm_retries`` times on unparseable replies
    or call errors; gaps citing no valid pattern are dropped. Without an
    LLM, after failures (``MSG_SYNTHESIS_UNAVAILABLE``) or with no valid
    gap, one deterministic gap per pattern with enough strength.
11. ``generate_recommendations``: ``topic_sources`` (study sections per
    weak topic, declining medium topic and prerequisite parent; misconception
    citations / context, else a topic-filtered RAG search, else chunks
    mapped to the topic) and ranked ``recommendations`` with reasons and
    renumbered citations. A failed search adds ``MSG_SOURCES_UNAVAILABLE``.

12. ``save_gap_report``: ``gap_report`` = ``build_gap_report_payload``
    (JSON-safe dict for ``GapReport.report_data``). With the input
    ``persist=True`` (the service sets it; default False) a ``GapReport``
    row is added and flushed and its id written to ``gap_report_id``.

Optional input ``misconception_topic_ids``: topics analysed for
misconceptions in addition to the weak ones (used by
``GapAnalyzer.identify_misconceptions`` for topics of any level). Ids that
are not among the analysed topics are ignored. Default: weak topics only.

Conventions follow ``quiz_workflow``: nodes take the state and return a
partial update, dependencies are bound with ``functools.partial``, and the
workflow never commits (``save_gap_report`` only flushes; the service
commits).

Requirements: 5.1 (topic scores), 5.2 (trends), 5.3 (classification),
5.4 (misconceptions), 4.5 (grounding), 11.3 (evidence), 10.1 (LangGraph
orchestration).
"""

from __future__ import annotations

import asyncio
import uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from functools import partial
from typing import Any, Awaitable, Callable, Iterable, Mapping, Optional, TypedDict, Union

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.ai.gap.performance import (
    DEFAULT_CONFIG,
    AnswerRecord,
    AttemptScorePoint,
    PerformanceConfig,
    PerformanceTrend,
    TopicLevel,
    TopicPerformance,
    aggregate_topic_scores,
    analyze_trend,
    fetch_topic_answer_records,
    summarize_levels,
)
from backend.ai.gap.explanations import (
    explain_recommendation,
    explain_topic_classification,
)
from backend.ai.gap.misconceptions import (
    DEFAULT_MISCONCEPTION_CONFIG,
    ErrorRecord,
    Misconception,
    MisconceptionConfig,
    build_context_query,
    dedupe_and_rank,
    fallback_misconceptions,
    fetch_error_records,
    misconception_to_dict,
    misconceptions_from_llm,
)
from backend.ai.gap.performance import analyze_trends as compute_topic_trends
from backend.ai.gap.recommendations import (
    DEFAULT_RECOMMENDATION_CONFIG,
    NO_SOURCES,
    SOURCE_SEARCH,
    ConceptualGap,
    CrossTopicPattern,
    Recommendation,
    RecommendationConfig,
    TopicNode,
    TopicSources,
    build_recommendations,
    chunk_citations,
    conceptual_gaps_from_llm,
    fallback_conceptual_gaps,
    fetch_mapped_sources,
    fetch_topic_hierarchy,
    find_cross_topic_patterns,
    gap_to_dict,
    initial_sources,
    pattern_to_dict,
    prerequisite_topic_ids,
    recommendation_to_dict,
    review_topic_ids,
)
from backend.ai.prompts.gap_prompts import (
    ConceptualGapReply,
    MisconceptionAnalysisReply,
    MisconceptionItem,
    PromptResponseError,
    build_misconception_messages,
    build_synthesis_messages,
    parse_llm_json,
)
from backend.ai.rag_engine import ChatModel, IRAGEngine, _message_text
from backend.ai.retrieval.types import RetrievedChunk
from backend.core.logging import get_logger
from backend.models.analytics import GapReport
from backend.models.topic import Topic

logger = get_logger(__name__)

IdLike = Union[str, uuid.UUID]

MSG_INVALID_REQUEST = "Invalid gap analysis request."
MSG_TOPICS_NOT_FOUND = "The selected topics were not found."
MSG_NO_RESULTS = "No evaluated quiz results yet. Take a quiz to see your knowledge gaps."
MSG_TOPICS_IGNORED = "{count} selected topic(s) were not found and were ignored."
MSG_CONTEXT_UNAVAILABLE = (
    "Study material could not be searched for {count} weak topic(s); "
    "misconception corrections there are not linked to your materials."
)
MSG_ANALYSIS_UNAVAILABLE = (
    "Detailed error analysis was unavailable for {count} weak topic(s); "
    "showing patterns found by grading instead."
)
MSG_SYNTHESIS_UNAVAILABLE = (
    "The cross-topic summary was unavailable; showing the patterns found instead."
)
MSG_SOURCES_UNAVAILABLE = (
    "Study material could not be searched for {count} topic(s); "
    "showing material linked to those topics instead."
)

REPORT_VERSION = 1


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class GapWorkflowDeps:
    """Injected dependencies of the workflow nodes.

    ``rag_engine`` and ``llm`` are used by the misconception nodes (task
    15.3) and by ``llm_synthesize`` / ``generate_recommendations`` (task
    15.4); both are optional (no context, deterministic fallbacks).
    ``analysis_config`` is used when the state has none.
    """

    session: AsyncSession
    analysis_config: PerformanceConfig = DEFAULT_CONFIG
    rag_engine: Optional[IRAGEngine] = None
    llm: Optional[ChatModel] = None
    now: Callable[[], datetime] = _utcnow
    misconception_config: MisconceptionConfig = DEFAULT_MISCONCEPTION_CONFIG
    recommendation_config: RecommendationConfig = DEFAULT_RECOMMENDATION_CONFIG


class GapAnalysisState(TypedDict, total=False):
    # Inputs. Dataclass- and datetime-typed fields are annotated Any so
    # LangGraph's schema building leaves them alone. (Not named ``config``:
    # LangGraph reserves that key.)
    user_id: IdLike
    topic_ids: Optional[list[IdLike]]  # None: every topic with answers
    since: Any  # Optional[datetime | ISO string], inclusive, on attempt time
    until: Any  # Optional[datetime | ISO string], inclusive
    completed_only: bool
    analysis_config: Any  # Optional[PerformanceConfig]; deps default otherwise
    # Extra topics (besides weak ones) to analyse for misconceptions; only
    # analysed (owned) topics are used. None/omitted: weak topics only.
    misconception_topic_ids: Optional[list[IdLike]]
    persist: bool  # save_gap_report adds a GapReport row (flush only); default False
    # fetch_attempts: normalised inputs and the answer records
    generated_at: Any  # datetime (deps.now())
    requested_topic_ids: Optional[list[uuid.UUID]]  # owned requested topics
    records: Any  # list[AnswerRecord], ordered by attempt time
    has_data: bool
    # group_by_topic
    records_by_topic: Any  # dict[UUID, list[AnswerRecord]]
    topic_names: dict[uuid.UUID, str]
    analyzed_topic_ids: list[uuid.UUID]
    # classify_topics (Req 5.1, 5.3, 11.3)
    performances: Any  # dict[UUID, TopicPerformance]
    weak_topic_ids: list[uuid.UUID]  # each list by ascending score
    medium_topic_ids: list[uuid.UUID]
    strong_topic_ids: list[uuid.UUID]
    insufficient_topic_ids: list[uuid.UUID]
    overall_score_pct: Optional[float]
    # analyze_trends (Req 5.2)
    trends: Any  # dict[UUID, PerformanceTrend]
    overall_trend: Any  # PerformanceTrend (topic_id None)
    # Misconceptions for weak topics (task 15.3, Req 5.4)
    error_records: Any  # dict[UUID, list[ErrorRecord]], every weak topic
    misconception_context: Any  # dict[UUID, list[RetrievedChunk]], topics with errors
    misconception_analysis: Any  # dict[UUID, list[MisconceptionItem]], LLM successes only
    misconceptions: Any  # dict[UUID, list[Misconception]], every weak topic
    # Cross-topic analysis and recommendations (task 15.4, Req 5.5, 5.6, 11.4)
    topic_hierarchy: Any  # dict[UUID, TopicNode], every topic of the user
    cross_topic_patterns: Any  # list[CrossTopicPattern], ranked, index 1..n
    conceptual_gaps: Any  # list[ConceptualGap]
    topic_sources: Any  # dict[UUID, TopicSources], topics needing material
    recommendations: Any  # list[Recommendation], ranked
    # save_gap_report (task 15.5): JSON-safe payload; row id when persisted
    gap_report: Optional[dict[str, Any]]
    gap_report_id: Optional[uuid.UUID]
    # Non-fatal notes for the caller
    warnings: list[str]
    error: Optional[str]


NodeFn = Callable[[GapAnalysisState], Awaitable[dict[str, Any]]]


# --------------------------------------------------------------------------- #
# Input parsing
# --------------------------------------------------------------------------- #


def _to_uuid(value: IdLike) -> uuid.UUID:
    if isinstance(value, uuid.UUID):
        return value
    if not isinstance(value, str):
        raise TypeError("id must be a UUID or string")
    return uuid.UUID(value)


def _to_datetime(value: Any) -> Optional[datetime]:
    """None, a datetime or an ISO 8601 string; naive values are UTC."""
    if value is None:
        return None
    if isinstance(value, str):
        value = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    if not isinstance(value, datetime):
        raise TypeError("expected a datetime")
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


def _config(state: GapAnalysisState, deps: GapWorkflowDeps) -> PerformanceConfig:
    return state.get("analysis_config") or deps.analysis_config


# --------------------------------------------------------------------------- #
# Nodes
# --------------------------------------------------------------------------- #


async def fetch_attempts(state: GapAnalysisState, deps: GapWorkflowDeps) -> dict:
    """Validate the request and load the user's evaluated answers."""
    if state.get("error"):
        return {}
    try:
        user_id = _to_uuid(state["user_id"])
        raw_topics = state.get("topic_ids")
        topic_ids: Optional[list[uuid.UUID]] = None
        if raw_topics is not None:
            if isinstance(raw_topics, (str, bytes)) or not isinstance(raw_topics, Iterable):
                raise TypeError("topic_ids must be a list")
            topic_ids = list(dict.fromkeys(_to_uuid(t) for t in raw_topics))
            if not topic_ids:
                raise ValueError("topic_ids is empty")
        since = _to_datetime(state.get("since"))
        until = _to_datetime(state.get("until"))
        if since is not None and until is not None and since > until:
            raise ValueError("since is after until")
        completed_only = state.get("completed_only") or False
        if not isinstance(completed_only, bool):
            raise TypeError("completed_only must be a bool")
        config = state.get("analysis_config")
        if config is not None and not isinstance(config, PerformanceConfig):
            raise TypeError("analysis_config must be a PerformanceConfig")
        persist = state.get("persist") or False
        if not isinstance(persist, bool):
            raise TypeError("persist must be a bool")
        raw_extra = state.get("misconception_topic_ids")
        extra_ids: Optional[list[uuid.UUID]] = None
        if raw_extra is not None:
            if isinstance(raw_extra, (str, bytes)) or not isinstance(raw_extra, Iterable):
                raise TypeError("misconception_topic_ids must be a list")
            extra_ids = list(dict.fromkeys(_to_uuid(t) for t in raw_extra))
    except (KeyError, ValueError, TypeError, AttributeError):
        return {"error": MSG_INVALID_REQUEST}

    warnings = list(state.get("warnings") or [])
    topic_names: dict[uuid.UUID, str] = {}
    if topic_ids is not None:
        rows = await deps.session.execute(
            select(Topic.id, Topic.name).where(
                Topic.id.in_(topic_ids), Topic.user_id == user_id
            )
        )
        topic_names = {r.id: r.name for r in rows}
        owned = [t for t in topic_ids if t in topic_names]
        if not owned:
            return {"error": MSG_TOPICS_NOT_FOUND}
        if len(owned) < len(topic_ids):
            warnings.append(MSG_TOPICS_IGNORED.format(count=len(topic_ids) - len(owned)))
        topic_ids = owned

    records = await fetch_topic_answer_records(
        deps.session, user_id, topic_ids=topic_ids, since=since, until=until,
        completed_only=completed_only,
    )
    if not records:
        warnings.append(MSG_NO_RESULTS)
    logger.info(
        "Fetched answers for gap analysis",
        extra={"user_id": str(user_id), "records": len(records)},
    )
    return {
        "user_id": user_id,
        "since": since,
        "until": until,
        "completed_only": completed_only,
        "persist": persist,
        "misconception_topic_ids": extra_ids,
        "generated_at": deps.now(),
        "requested_topic_ids": topic_ids,
        "topic_names": topic_names,
        "records": records,
        "has_data": bool(records),
        "warnings": warnings,
    }


async def group_by_topic(state: GapAnalysisState, deps: GapWorkflowDeps) -> dict:
    """Records per topic, topic names and the ordered topics to analyse."""
    if state.get("error"):
        return {}
    records: list[AnswerRecord] = list(state.get("records") or [])
    by_topic: dict[uuid.UUID, list[AnswerRecord]] = defaultdict(list)
    names = dict(state.get("topic_names") or {})
    for r in records:
        by_topic[r.topic_id].append(r)
        if r.topic_name and r.topic_id not in names:
            names[r.topic_id] = r.topic_name
    requested = state.get("requested_topic_ids")
    analyzed = list(requested) if requested is not None else list(by_topic)
    return {
        "records_by_topic": dict(by_topic),
        "topic_names": names,
        "analyzed_topic_ids": analyzed,
    }


async def classify_topics(state: GapAnalysisState, deps: GapWorkflowDeps) -> dict:
    """Topic scores and weak/medium/strong classification with evidence."""
    if state.get("error"):
        return {}
    config = _config(state, deps)
    records: list[AnswerRecord] = list(state.get("records") or [])
    performances = aggregate_topic_scores(
        records, config, state.get("analyzed_topic_ids") or [], state.get("topic_names") or {}
    )
    levels = summarize_levels(performances)
    overall = (
        round(sum(r.score for r in records) / len(records) * 100.0, 4) if records else None
    )
    return {
        "performances": performances,
        "weak_topic_ids": levels[TopicLevel.WEAK],
        "medium_topic_ids": levels[TopicLevel.MEDIUM],
        "strong_topic_ids": levels[TopicLevel.STRONG],
        "insufficient_topic_ids": levels[TopicLevel.INSUFFICIENT_DATA],
        "overall_score_pct": overall,
    }


def overall_attempt_points(records: Iterable[AnswerRecord]) -> list[AttemptScorePoint]:
    """One point per attempt: mean score (percent) of its counted answers."""
    per: dict[uuid.UUID, list[AnswerRecord]] = defaultdict(list)
    for r in records:
        per[r.attempt_id].append(r)
    points = [
        AttemptScorePoint(
            attempt_id=attempt_id,
            at=rs[0].attempt_at,
            score_pct=round(sum(r.score for r in rs) / len(rs) * 100.0, 4),
            answered=len(rs),
        )
        for attempt_id, rs in per.items()
    ]
    points.sort(key=lambda p: (p.at, str(p.attempt_id)))
    return points


async def analyze_trends(state: GapAnalysisState, deps: GapWorkflowDeps) -> dict:
    """Per-topic and overall performance trends over attempts."""
    if state.get("error"):
        return {}
    config = _config(state, deps)
    records: list[AnswerRecord] = list(state.get("records") or [])
    trends = compute_topic_trends(records, config, state.get("analyzed_topic_ids") or [])
    overall = analyze_trend(overall_attempt_points(records), config, None)
    return {"trends": trends, "overall_trend": overall}


# --------------------------------------------------------------------------- #
# Misconceptions for weak topics (task 15.3)
# --------------------------------------------------------------------------- #


async def fetch_errors(state: GapAnalysisState, deps: GapWorkflowDeps) -> dict:
    """Error records (score < 1) for each weak topic, user scoped.

    Topics in ``misconception_topic_ids`` that were analysed (so owned by the
    user) are added after the weak topics, whatever their level.
    """
    if state.get("error"):
        return {}
    topics = list(state.get("weak_topic_ids") or [])
    analyzed = set(state.get("analyzed_topic_ids") or [])
    for tid in state.get("misconception_topic_ids") or []:
        if tid in analyzed and tid not in topics:
            topics.append(tid)
    if not topics:
        return {"error_records": {}}
    errors = await fetch_error_records(
        deps.session, state["user_id"], state.get("records") or [], topics,
        deps.misconception_config.max_errors_per_topic,
    )
    return {"error_records": errors}


async def rag_retrieve(state: GapAnalysisState, deps: GapWorkflowDeps) -> dict:
    """Source chunks per weak topic with errors (topic filtered, user scoped).

    Runs one topic at a time because the engine may share the workflow's
    session. A failed retrieval gives that topic no context and a warning.
    """
    if state.get("error"):
        return {}
    errors: Mapping[uuid.UUID, list[ErrorRecord]] = state.get("error_records") or {}
    topics = [t for t, errs in errors.items() if errs]
    if not topics or deps.rag_engine is None:
        return {"misconception_context": {t: [] for t in topics}}
    cfg = deps.misconception_config
    names = state.get("topic_names") or {}
    context: dict[uuid.UUID, list[RetrievedChunk]] = {}
    failed = 0
    for tid in topics:
        query = build_context_query(names.get(tid), errors[tid], cfg.max_query_chars)
        try:
            chunks = await deps.rag_engine.retrieve(
                query, state["user_id"], topic_filter=[tid], top_k=cfg.rag_top_k
            ) if query else []
        except Exception as exc:  # noqa: BLE001 - analysis continues without context
            logger.warning("Gap context retrieval failed: %s", exc, exc_info=True)
            chunks, failed = [], failed + 1
        context[tid] = list(chunks)[: cfg.rag_top_k]
    update: dict[str, Any] = {"misconception_context": context}
    if failed:
        update["warnings"] = list(state.get("warnings") or []) + [
            MSG_CONTEXT_UNAVAILABLE.format(count=failed)]
    return update


async def _analyze_topic(
    llm: ChatModel, topic_name: str, errors: list[ErrorRecord],
    chunks: list[RetrievedChunk], cfg: MisconceptionConfig,
) -> Optional[list[MisconceptionItem]]:
    messages = build_misconception_messages(
        topic_name=topic_name, errors=errors, chunks=chunks,
        max_items=cfg.max_misconceptions_per_topic, max_chars_per_chunk=cfg.max_chunk_chars,
    )
    for attempt in range(cfg.llm_retries + 1):
        try:
            reply = await llm.ainvoke(messages)
            return parse_llm_json(_message_text(reply), MisconceptionAnalysisReply).misconceptions
        except PromptResponseError as exc:
            logger.warning("Unparseable misconception reply (attempt %d): %s", attempt + 1, exc)
        except Exception as exc:  # noqa: BLE001 - provider errors vary
            logger.warning("Misconception analysis call failed (attempt %d): %s",
                           attempt + 1, exc, exc_info=True)
    return None


async def llm_analyze_errors(state: GapAnalysisState, deps: GapWorkflowDeps) -> dict:
    """LLM findings per weak topic with errors, ``llm_concurrency`` at a time.

    Only successful topics are stored; failed or skipped (no LLM) topics
    use the fallback in ``identify_misconceptions``.
    """
    if state.get("error"):
        return {}
    errors: Mapping[uuid.UUID, list[ErrorRecord]] = state.get("error_records") or {}
    topics = [t for t, errs in errors.items() if errs]
    if not topics or deps.llm is None:
        return {"misconception_analysis": {}}
    cfg = deps.misconception_config
    names = state.get("topic_names") or {}
    context = state.get("misconception_context") or {}
    semaphore = asyncio.Semaphore(cfg.llm_concurrency)

    async def run(tid: uuid.UUID) -> Optional[list[MisconceptionItem]]:
        async with semaphore:
            return await _analyze_topic(deps.llm, names.get(tid) or "this topic",  # type: ignore[arg-type]
                                        errors[tid], list(context.get(tid) or []), cfg)

    results = await asyncio.gather(*(run(t) for t in topics))
    analysis = {t: r for t, r in zip(topics, results) if r is not None}
    update: dict[str, Any] = {"misconception_analysis": analysis}
    failed = len(topics) - len(analysis)
    if failed:
        update["warnings"] = list(state.get("warnings") or []) + [
            MSG_ANALYSIS_UNAVAILABLE.format(count=failed)]
    return update


async def identify_misconceptions(state: GapAnalysisState, deps: GapWorkflowDeps) -> dict:
    """Final misconceptions per weak topic: validated LLM findings, or the
    grader/heuristic fallback when the LLM gave none; deduplicated, ranked."""
    if state.get("error"):
        return {}
    cfg = deps.misconception_config
    errors: Mapping[uuid.UUID, list[ErrorRecord]] = state.get("error_records") or {}
    analysis = state.get("misconception_analysis") or {}
    context = state.get("misconception_context") or {}
    names = state.get("topic_names") or {}
    out: dict[uuid.UUID, list[Misconception]] = {}
    for tid, errs in errors.items():
        found: list[Misconception] = []
        if errs and tid in analysis:
            found = misconceptions_from_llm(tid, analysis[tid], errs,
                                            list(context.get(tid) or []), names.get(tid))
        if errs and not found:
            found = fallback_misconceptions(tid, errs, names.get(tid))
        out[tid] = dedupe_and_rank(found, cfg.max_misconceptions_per_topic)
    return {"misconceptions": out}


# --------------------------------------------------------------------------- #
# Cross-topic analysis and recommendations (task 15.4)
# --------------------------------------------------------------------------- #


def _all_names(state: Mapping[str, Any]) -> dict[uuid.UUID, Optional[str]]:
    """Analysed topic names, plus hierarchy names (parents not analysed)."""
    names: dict[uuid.UUID, Optional[str]] = {
        t: n.name for t, n in (state.get("topic_hierarchy") or {}).items()}
    names.update(state.get("topic_names") or {})
    return names


async def cross_topic_analysis(state: GapAnalysisState, deps: GapWorkflowDeps) -> dict:
    """Deterministic patterns across topics (``find_cross_topic_patterns``)."""
    if state.get("error"):
        return {}
    if not state.get("has_data"):
        return {"topic_hierarchy": {}, "cross_topic_patterns": []}
    hierarchy = await fetch_topic_hierarchy(deps.session, state["user_id"])
    names = dict(state.get("topic_names") or {})
    for tid, node in hierarchy.items():
        names.setdefault(tid, node.name)
    patterns = find_cross_topic_patterns(
        performances=state.get("performances") or {},
        trends=state.get("trends") or {},
        misconceptions=state.get("misconceptions") or {},
        weak_topic_ids=list(state.get("weak_topic_ids") or []),
        hierarchy=hierarchy,
        order=list(state.get("analyzed_topic_ids") or []),
        names=names,
        perf_cfg=_config(state, deps),
        cfg=deps.recommendation_config,
    )
    return {"topic_hierarchy": hierarchy, "cross_topic_patterns": patterns}


def _synthesis_topics(state: Mapping[str, Any], cfg: RecommendationConfig
                      ) -> tuple[list[uuid.UUID], list[dict[str, Any]]]:
    performances: Mapping[uuid.UUID, TopicPerformance] = state.get("performances") or {}
    misconceptions = state.get("misconceptions") or {}
    order = [t for t in (state.get("analyzed_topic_ids") or []) if t in performances]
    rows = [{
        "name": performances[t].topic_name,
        "score_pct": performances[t].score_pct if performances[t].answered else None,
        "level": getattr(performances[t].level, "value", performances[t].level),
        "misconceptions": [m.description for m in
                           list(misconceptions.get(t) or [])[: cfg.max_prompt_misconceptions]],
    } for t in order]
    return order, rows


async def llm_synthesize(state: GapAnalysisState, deps: GapWorkflowDeps) -> dict:
    """Conceptual gaps from the patterns: validated LLM synthesis, else (no
    LLM, failed calls, or no valid gap) one gap per strong-enough pattern."""
    if state.get("error"):
        return {}
    patterns: list[CrossTopicPattern] = list(state.get("cross_topic_patterns") or [])
    cfg = deps.recommendation_config
    if not patterns:
        return {"conceptual_gaps": []}
    gaps: list[ConceptualGap] = []
    failed = False
    if deps.llm is not None:
        order, rows = _synthesis_topics(state, cfg)
        messages = build_synthesis_messages(topics=rows, patterns=patterns,
                                            max_items=cfg.max_conceptual_gaps)
        failed = True
        for attempt in range(cfg.llm_retries + 1):
            try:
                reply = await deps.llm.ainvoke(messages)
                items = parse_llm_json(_message_text(reply), ConceptualGapReply).gaps
            except PromptResponseError as exc:
                logger.warning("Unparseable synthesis reply (attempt %d): %s", attempt + 1, exc)
                continue
            except Exception as exc:  # noqa: BLE001 - provider errors vary
                logger.warning("Gap synthesis call failed (attempt %d): %s",
                               attempt + 1, exc, exc_info=True)
                continue
            failed = False
            gaps = conceptual_gaps_from_llm(items, patterns, order, cfg)
            break
    if not gaps:
        gaps = fallback_conceptual_gaps(patterns, cfg)
    update: dict[str, Any] = {"conceptual_gaps": gaps}
    if failed:
        update["warnings"] = list(state.get("warnings") or []) + [MSG_SYNTHESIS_UNAVAILABLE]
    return update


async def _search_sources(deps: GapWorkflowDeps, user_id: uuid.UUID, tid: uuid.UUID,
                          name: Optional[str], limit: int) -> TopicSources:
    chunks = await deps.rag_engine.retrieve(  # type: ignore[union-attr]
        name or "", user_id, topic_filter=[tid], top_k=limit)
    citations = chunk_citations(list(chunks)[:limit])
    return TopicSources(tuple(citations), SOURCE_SEARCH) if citations else NO_SOURCES


async def generate_recommendations(state: GapAnalysisState, deps: GapWorkflowDeps) -> dict:
    """Study sources for the gap topics (Req 5.6), then ranked recommendations.

    Sources per weak topic, declining medium topic and prerequisite (parent)
    topic of a hierarchy gap: misconception citations and retrieved context;
    else a topic-filtered RAG search (one topic at a time, the engine may
    share the session); else chunks mapped to the topic (read-only query).
    """
    if state.get("error"):
        return {}
    cfg = deps.recommendation_config
    user_id = state.get("user_id")
    trends = state.get("trends") or {}
    misconceptions = state.get("misconceptions") or {}
    context = state.get("misconception_context") or {}
    gaps: list[ConceptualGap] = list(state.get("conceptual_gaps") or [])
    patterns: list[CrossTopicPattern] = list(state.get("cross_topic_patterns") or [])
    names = _all_names(state)
    needed = list(dict.fromkeys(
        review_topic_ids(state.get("weak_topic_ids") or [], state.get("medium_topic_ids") or [],
                         trends)
        + prerequisite_topic_ids(gaps, patterns)))
    sources: dict[uuid.UUID, TopicSources] = {}
    failed = 0
    for tid in needed:
        found = initial_sources(list(misconceptions.get(tid) or []),
                                list(context.get(tid) or []), cfg.max_citations)
        if not found.citations and deps.rag_engine is not None and names.get(tid):
            try:
                found = await _search_sources(deps, user_id, tid, names.get(tid),
                                              cfg.max_citations)
            except Exception as exc:  # noqa: BLE001 - fall back to mapped material
                logger.warning("Recommendation source search failed: %s", exc, exc_info=True)
                failed += 1
        if not found.citations:
            found = await fetch_mapped_sources(deps.session, user_id, tid, cfg.max_citations)
        sources[tid] = found
    recommendations = build_recommendations(
        has_data=bool(state.get("has_data")),
        performances=state.get("performances") or {},
        weak_topic_ids=list(state.get("weak_topic_ids") or []),
        medium_topic_ids=list(state.get("medium_topic_ids") or []),
        insufficient_topic_ids=list(state.get("insufficient_topic_ids") or []),
        trends=trends, misconceptions=misconceptions, patterns=patterns, gaps=gaps,
        sources=sources, names=names, perf_cfg=_config(state, deps), cfg=cfg,
    )
    update: dict[str, Any] = {"topic_sources": sources, "recommendations": recommendations}
    if failed:
        update["warnings"] = list(state.get("warnings") or []) + [
            MSG_SOURCES_UNAVAILABLE.format(count=failed)]
    return update


# --------------------------------------------------------------------------- #
# Report payload
# --------------------------------------------------------------------------- #


def to_jsonable(value: Any) -> Any:
    """UUID -> str, datetime -> ISO string, Enum -> value, containers recursively."""
    if isinstance(value, Enum):
        return to_jsonable(value.value)
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(to_jsonable(k)): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [to_jsonable(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Not JSON-serialisable: {type(value).__name__}")


def trend_payload(trend: Optional[PerformanceTrend]) -> Optional[dict[str, Any]]:
    if trend is None:
        return None
    return to_jsonable(
        {
            "direction": trend.direction,
            "n_points": trend.n_points,
            "slope": trend.slope,
            "intercept": trend.intercept,
            "r_squared": trend.r_squared,
            "first_score": trend.first_score,
            "last_score": trend.last_score,
            "change": trend.change,
            "span_days": trend.span_days,
            "recent_scores": list(trend.recent_scores),
            "points": [
                {"attempt_id": p.attempt_id, "at": p.at, "score_pct": p.score_pct,
                 "answered": p.answered}
                for p in trend.points
            ],
        }
    )


def topic_payload(
    perf: TopicPerformance,
    trend: Optional[PerformanceTrend],
    misconceptions: Optional[Iterable[Misconception]] = None,
    config: PerformanceConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Topic entry; ``misconceptions`` is a list for weak topics (possibly
    empty) and None for topics that were not analysed for misconceptions.

    ``confidence`` (0-1), ``confidence_label`` and ``reasoning`` explain the
    classification (Req 11.3, 11.5); see ``backend.ai.gap.explanations``."""
    reasoning = explain_topic_classification(perf, config)
    payload = to_jsonable(
        {
            "topic_id": perf.topic_id,
            "topic_name": perf.topic_name,
            "level": perf.level,
            "score_pct": perf.score_pct if perf.answered else None,
            "weighted_score_pct": perf.weighted_score_pct,
            "answered": perf.answered,
            "low_confidence": perf.low_confidence,
            "correct": perf.correct,
            "partial": perf.partial,
            "incorrect": perf.incorrect,
            "attempts": perf.attempts,
            "last_attempted_at": perf.last_attempted_at,
            "by_question_type": {
                k: {"answered": v.answered, "score_pct": v.score_pct}
                for k, v in perf.by_question_type.items()
            },
            "by_difficulty": {
                k: {"answered": v.answered, "score_pct": v.score_pct}
                for k, v in perf.by_difficulty.items()
            },
            "explanation": perf.explanation,
            "evidence": [
                {"answer_id": e.answer_id, "question_id": e.question_id,
                 "attempt_id": e.attempt_id, "score": e.score,
                 "question_type": e.question_type, "difficulty": e.difficulty,
                 "answered_at": e.answered_at}
                for e in perf.evidence
            ],
            "trend": trend_payload(trend),
            "confidence": reasoning["confidence"],
            "confidence_label": reasoning["confidence_label"],
            "reasoning": reasoning,
        }
    )
    payload["misconceptions"] = (
        None if misconceptions is None
        else to_jsonable([misconception_to_dict(m) for m in misconceptions])
    )
    return payload


def recommendation_payload(
    rec: Recommendation, topics_by_id: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """Recommendation entry with ``confidence``, ``confidence_label`` and
    ``why_this_recommendation`` (why it is suggested, Req 11.4, 11.5)."""
    data = recommendation_to_dict(rec)
    confidence, explanation = explain_recommendation(data, topics_by_id)
    data["confidence"] = confidence
    data["confidence_label"] = explanation["confidence_label"]
    data["why_this_recommendation"] = explanation
    return data


def build_gap_report_payload(
    state: Mapping[str, Any], config: Optional[PerformanceConfig] = None
) -> dict[str, Any]:
    """JSON-safe report data from a finished analysis state.

    ``config`` (default: the state's ``analysis_config``, else the default)
    only feeds the classification reasoning and confidence.

    Topics follow ``analyzed_topic_ids`` order. Scores are percentages;
    ``score_pct`` is None for topics without answers. Each topic has
    ``misconceptions`` (list for weak topics, None otherwise).
    ``cross_topic_patterns``, ``conceptual_gaps`` and ``recommendations``
    are lists (empty when the nodes did not run or found nothing).
    """
    patterns: list[CrossTopicPattern] = list(state.get("cross_topic_patterns") or [])
    gaps: list[ConceptualGap] = list(state.get("conceptual_gaps") or [])
    recs: list[Recommendation] = list(state.get("recommendations") or [])
    config = state.get("analysis_config") or config or DEFAULT_CONFIG
    performances: Mapping[uuid.UUID, TopicPerformance] = state.get("performances") or {}
    trends: Mapping[uuid.UUID, PerformanceTrend] = state.get("trends") or {}
    misconceptions: Mapping[uuid.UUID, list[Misconception]] = state.get("misconceptions") or {}
    order = list(state.get("analyzed_topic_ids") or performances)
    records = state.get("records") or []
    ids = lambda key: list(state.get(key) or [])  # noqa: E731
    topic_entries = [
        topic_payload(performances[tid], trends.get(tid), misconceptions.get(tid), config)
        for tid in order
        if tid in performances
    ]
    topics_by_id = {entry["topic_id"]: entry for entry in topic_entries}
    payload = {
        "version": REPORT_VERSION,
        "user_id": state.get("user_id"),
        "generated_at": state.get("generated_at"),
        "filters": {
            "topic_ids": state.get("requested_topic_ids"),
            "since": state.get("since"),
            "until": state.get("until"),
            "completed_only": bool(state.get("completed_only")),
        },
        "has_data": bool(state.get("has_data")),
        "summary": {
            "topics": len(performances),
            "answers": len(records),
            "attempts": len({r.attempt_id for r in records}),
            "weak": len(ids("weak_topic_ids")),
            "medium": len(ids("medium_topic_ids")),
            "strong": len(ids("strong_topic_ids")),
            "insufficient_data": len(ids("insufficient_topic_ids")),
            "overall_score_pct": state.get("overall_score_pct"),
            "misconceptions": sum(len(v) for v in misconceptions.values()),
            "cross_topic_patterns": len(patterns),
            "conceptual_gaps": len(gaps),
            "recommendations": len(recs),
            "high_priority_recommendations": sum(1 for r in recs if r.priority == "high"),
        },
        "weak_topic_ids": ids("weak_topic_ids"),
        "medium_topic_ids": ids("medium_topic_ids"),
        "strong_topic_ids": ids("strong_topic_ids"),
        "insufficient_topic_ids": ids("insufficient_topic_ids"),
        "overall_trend": trend_payload(state.get("overall_trend")),
        "topics": topic_entries,
        "cross_topic_patterns": [pattern_to_dict(p) for p in patterns],
        "conceptual_gaps": [gap_to_dict(g) for g in gaps],
        "recommendations": [recommendation_payload(r, topics_by_id) for r in recs],
        "warnings": ids("warnings"),
    }
    return to_jsonable(payload)


async def save_gap_report(state: GapAnalysisState, deps: GapWorkflowDeps) -> dict:
    """Build the report payload; with ``persist`` also add a ``GapReport``.

    The row is only flushed (the caller commits). ``weak/medium/strong``
    columns hold the topic ids as strings; ``metadata`` holds the report
    version, ``has_data`` and the warnings count.
    """
    if state.get("error"):
        return {}
    payload = build_gap_report_payload(state, deps.analysis_config)
    update: dict[str, Any] = {"gap_report": payload, "gap_report_id": None}
    if not state.get("persist"):
        return update
    generated_at = state.get("generated_at") or deps.now()
    report = GapReport(
        id=uuid.uuid4(),
        user_id=state["user_id"],
        report_data=payload,
        weak_topic_ids=list(payload["weak_topic_ids"]),
        medium_topic_ids=list(payload["medium_topic_ids"]),
        strong_topic_ids=list(payload["strong_topic_ids"]),
        generated_at=generated_at,
        metadata_={"version": REPORT_VERSION, "has_data": payload["has_data"],
                   "warnings": len(payload["warnings"])},
    )
    deps.session.add(report)
    await deps.session.flush()
    logger.info("Saved gap report",
                extra={"user_id": str(state["user_id"]), "gap_report_id": str(report.id)})
    update["gap_report_id"] = report.id
    return update


# --------------------------------------------------------------------------- #
# Workflow assembly
# --------------------------------------------------------------------------- #

# Node names and functions in execution order.
NODES: list[tuple[str, Callable[..., Awaitable[dict]]]] = [
    ("fetch_attempts", fetch_attempts),
    ("group_by_topic", group_by_topic),
    ("classify_topics", classify_topics),
    ("analyze_trends", analyze_trends),
    ("fetch_errors", fetch_errors),
    ("rag_retrieve", rag_retrieve),
    ("llm_analyze_errors", llm_analyze_errors),
    ("identify_misconceptions", identify_misconceptions),
    ("cross_topic_analysis", cross_topic_analysis),
    ("llm_synthesize", llm_synthesize),
    ("generate_recommendations", generate_recommendations),
    ("save_gap_report", save_gap_report),
]


def bind_nodes(deps: GapWorkflowDeps, last_node: Optional[str] = None
               ) -> list[tuple[str, NodeFn]]:
    """The nodes with ``deps`` bound, ready for a graph or the runner.

    ``last_node`` truncates the list after that node (e.g.
    ``"identify_misconceptions"`` skips cross-topic analysis, synthesis,
    recommendations and saving).
    """
    names = [name for name, _ in NODES]
    if last_node is not None and last_node not in names:
        raise ValueError(f"unknown node: {last_node}")
    end = names.index(last_node) + 1 if last_node is not None else len(NODES)
    return [(name, partial(fn, deps=deps)) for name, fn in NODES[:end]]


def build_gap_analysis_workflow(deps: GapWorkflowDeps, last_node: Optional[str] = None) -> Any:
    """Compile the linear LangGraph graph; an error routes to END."""
    from langgraph.graph import END, StateGraph

    graph = StateGraph(GapAnalysisState)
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


async def run_gap_analysis(
    state: GapAnalysisState, deps: GapWorkflowDeps, last_node: Optional[str] = None
) -> GapAnalysisState:
    """Run the nodes in order without LangGraph; stops at the first error."""
    current: GapAnalysisState = dict(state)  # type: ignore[assignment]
    for _name, fn in bind_nodes(deps, last_node):
        current.update(await fn(current))  # type: ignore[typeddict-item]
        if current.get("error"):
            break
    return current

"""Wiring and caching of the gap analysis service for the API.

``get_gap_analyzer`` is the FastAPI dependency that builds a request-scoped
``GapAnalyzer`` on the request's database session with the process-wide chat
model and re-ranker of ``quiz_service``. ``get_gap_report_service`` wraps it
in a ``GapReportService`` (report caching, trends, topic details) for the
``/api/gaps`` endpoints. Tests replace either with
``app.dependency_overrides``.

Gap analysis works without models: a misconfigured embedding model or
vector store is logged and the analyzer runs without retrieval (study
sources fall back to chunks mapped to the topics); without a chat model the
misconception and synthesis steps use their deterministic fallbacks.

Report caching
--------------
The stored ``GapReport`` row is the cache; there is no separate cache
store. Only the default analysis (no topic, time or status filters) is
cached: ``get_analysis`` returns the user's latest stored report when

* it was generated less than ``ttl_seconds`` ago
  (``settings.GAP_REPORT_TTL_SECONDS``; 0 disables reuse),
* no answer of the user was evaluated after it was generated (new evidence
  invalidates it: ``max(coalesce(evaluated_at, submitted_at))`` of the
  user's evaluated answers is compared with ``generated_at``),
* it is an unfiltered report of the current payload version.

Otherwise the full analysis runs and is stored (``persist=True``), which
refreshes the cache. ``refresh=True`` forces a new analysis. Filtered
requests always run the analysis without storing it and are never cached:
filter combinations are many and rarely repeated, and storing them would
make them the "latest report" for the dashboard.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional, Sequence

from fastapi import Depends
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.ai.gap.misconceptions import misconception_to_dict
from backend.ai.gap_analyzer import (
    MSG_INTERNAL,
    MSG_TOPICS_NOT_FOUND,
    GapAnalysisResult,
    GapAnalysisUnavailableError,
    GapAnalyzer,
    GapTopicsNotFoundError,
    IdLike,
    StoredGapReport,
    TimeRange,
    _parse_id,
)
from backend.ai.rag_engine import IRAGEngine, RAGEngine
from backend.ai.workflows import gap_workflow as wf
from backend.core.config import settings
from backend.core.logging import get_logger
from backend.database.base import get_db_session
from backend.infrastructure.embeddings import EmbeddingError, get_embedding_model
from backend.infrastructure.vector_store import VectorStoreError, get_vector_store
from backend.models.quiz import Answer, QuizAttempt
from backend.models.topic import Topic
from backend.services.quiz_service import _shared_chat_model, _shared_reranker

logger = get_logger(__name__)

# Report sources in ``CacheInfo.source``
SOURCE_CACHE = "cache"  # latest stored report reused
SOURCE_COMPUTED = "computed"  # analysis run and stored
SOURCE_UNCACHED = "uncached"  # analysis run, not stored (filtered request)


def build_gap_analyzer(session: AsyncSession, **kwargs: Any) -> GapAnalyzer:
    """A ``GapAnalyzer`` on ``session`` with the app's models.

    ``kwargs`` go to ``GapAnalyzer``.
    """
    llm = _shared_chat_model()
    rag_engine: Optional[IRAGEngine] = None
    try:
        rag_engine = RAGEngine(
            get_embedding_model(settings),
            get_vector_store(session),
            session=session,
            reranker=_shared_reranker(),
            rerank_candidate_multiplier=settings.RERANK_CANDIDATE_MULTIPLIER,
            max_context_tokens=settings.RAG_MAX_CONTEXT_TOKENS,
            llm=llm,
        )
    except (EmbeddingError, VectorStoreError):
        logger.warning("Retrieval is misconfigured; gap analysis runs without it")
    return GapAnalyzer(session, rag_engine=rag_engine, llm=llm, **kwargs)


async def get_gap_analyzer(
    session: AsyncSession = Depends(get_db_session),
) -> GapAnalyzer:
    """FastAPI dependency: a ``GapAnalyzer`` on the request's session."""
    return build_gap_analyzer(session)


# --------------------------------------------------------------------------- #
# Values
# --------------------------------------------------------------------------- #


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _aware(value: Optional[datetime]) -> Optional[datetime]:
    """Naive datetimes (SQLite) are UTC."""
    if value is None:
        return None
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


@dataclass(frozen=True)
class AnalysisFilters:
    """Filters of ``get_analysis``; the default (all empty) is cacheable."""

    topic_ids: Optional[Sequence[IdLike]] = None
    since: Optional[datetime] = None
    until: Optional[datetime] = None
    completed_only: bool = False

    @property
    def is_default(self) -> bool:
        return (not self.topic_ids and self.since is None and self.until is None
                and not self.completed_only)

    @property
    def time_range(self) -> Optional[TimeRange]:
        if self.since is None and self.until is None:
            return None
        return TimeRange(self.since, self.until)


@dataclass(frozen=True)
class CacheInfo:
    """Where a report came from and how long it may be reused.

    ``expires_at`` / ``max_age_seconds`` are None for reports that are not
    cached (filtered requests or a TTL of 0).
    """

    cached: bool
    source: str
    gap_report_id: Optional[Any]
    generated_at: Optional[datetime]
    expires_at: Optional[datetime]
    max_age_seconds: Optional[int]


@dataclass(frozen=True)
class AnalysisView:
    report: dict[str, Any]  # JSON-safe payload (build_gap_report_payload)
    cache: CacheInfo


@dataclass(frozen=True)
class TrendsView:
    generated_at: datetime
    filters: dict[str, Any]
    topics: list[dict[str, Any]]  # topic_id, topic_name, level, score_pct, answered, trend
    overall_trend: Optional[dict[str, Any]]
    warnings: list[str]


@dataclass(frozen=True)
class TopicDetailView:
    topic: dict[str, Any]  # topic entry of the report payload
    recommendations: list[dict[str, Any]]
    cross_topic_patterns: list[dict[str, Any]]
    conceptual_gaps: list[dict[str, Any]]
    cache: CacheInfo
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Service
# --------------------------------------------------------------------------- #


class GapReportService:
    """Gap reports for the API: cached analysis, trends, topic details.

    Raises the ``GapAnalysisServiceError`` subclasses of the analyzer.
    """

    def __init__(
        self,
        analyzer: GapAnalyzer,
        *,
        ttl_seconds: int = 3600,
        now: Optional[Callable[[], datetime]] = None,
    ) -> None:
        if ttl_seconds < 0:
            raise ValueError("ttl_seconds must be >= 0")
        self._analyzer = analyzer
        self._ttl = ttl_seconds
        self._now = now or _utcnow

    @property
    def ttl_seconds(self) -> int:
        return self._ttl

    # Analysis ------------------------------------------------------------

    async def get_analysis(
        self,
        user_id: IdLike,
        filters: AnalysisFilters = AnalysisFilters(),
        *,
        refresh: bool = False,
    ) -> AnalysisView:
        """The user's gap report (see the module docstring for caching)."""
        uid = _parse_id(user_id)
        if not filters.is_default:
            result = await self._analyzer.analyze_gaps(
                uid, filters.time_range, topic_ids=filters.topic_ids,
                completed_only=filters.completed_only, persist=False,
            )
            return AnalysisView(result.report, self._uncached(result))
        if not refresh:
            stored = await self.fresh_report(uid)
            if stored is not None:
                return AnalysisView(stored.report, self._cache_info(
                    stored.id, stored.generated_at, cached=True))
        result = await self._analyzer.analyze_gaps(uid, persist=True)
        return AnalysisView(result.report, self._cache_info(
            result.gap_report_id, result.generated_at, cached=False))

    async def fresh_report(self, user_id: IdLike) -> Optional[StoredGapReport]:
        """The latest stored report if it may still be reused, else None."""
        if self._ttl == 0:
            return None
        uid = _parse_id(user_id)
        stored = await self._analyzer.get_latest_report(uid)
        if stored is None or not _is_default_report(stored.report):
            return None
        generated = _aware(stored.generated_at)
        if generated is None or self._now() >= generated + timedelta(seconds=self._ttl):
            return None
        latest = await self.latest_evidence_at(uid)
        if latest is not None and latest > generated:
            return None
        return stored

    async def latest_evidence_at(self, user_id: IdLike) -> Optional[datetime]:
        """When the user's newest evaluated answer was evaluated (or submitted)."""
        uid = _parse_id(user_id)
        stmt = (
            select(func.max(func.coalesce(Answer.evaluated_at, Answer.submitted_at)))
            .join(QuizAttempt, Answer.attempt_id == QuizAttempt.id)
            .where(QuizAttempt.user_id == uid, Answer.evaluation_score.is_not(None))
        )
        value = await self._db(lambda s: s.scalar(stmt))
        if isinstance(value, str):  # SQLite returns func.max of datetimes as text
            value = datetime.fromisoformat(value)
        return _aware(value)

    # Trends --------------------------------------------------------------

    async def get_trends(
        self,
        user_id: IdLike,
        topic_ids: Optional[Sequence[IdLike]] = None,
        time_range: Optional[TimeRange] = None,
        *,
        completed_only: bool = False,
    ) -> TrendsView:
        """Per-topic and overall trends (no LLM, nothing stored).

        Without ``topic_ids``: every topic with evaluated answers.
        """
        result = await self._analyzer.get_performance_overview(
            user_id, topic_ids, time_range, completed_only=completed_only)
        report = result.report
        topics = [
            {key: entry.get(key) for key in
             ("topic_id", "topic_name", "level", "score_pct", "answered", "trend")}
            for entry in report.get("topics") or []
        ]
        return TrendsView(
            generated_at=_aware(result.generated_at) or self._now(),
            filters=dict(report.get("filters") or {}),
            topics=topics,
            overall_trend=report.get("overall_trend"),
            warnings=list(report.get("warnings") or []),
        )

    # Topic details -------------------------------------------------------

    async def get_topic_detail(self, user_id: IdLike, topic_id: IdLike) -> TopicDetailView:
        """Gap details of one of the user's topics.

        From the fresh cached report when it contains the topic (topics not
        analysed for misconceptions there get them from
        ``identify_misconceptions``); otherwise a one-topic analysis that is
        not stored.

        Raises:
            GapTopicsNotFoundError: unknown topic or another user's.
        """
        uid, tid = _parse_id(user_id), _parse_id(topic_id)
        if not await self._owns_topic(uid, tid):
            raise GapTopicsNotFoundError(MSG_TOPICS_NOT_FOUND)
        key = str(tid)

        stored = await self.fresh_report(uid)
        entry = _topic_entry(stored.report, key) if stored is not None else None
        if stored is not None and entry is not None:
            entry = dict(entry)
            if entry.get("misconceptions") is None:
                found = await self._analyzer.identify_misconceptions(uid, tid)
                entry["misconceptions"] = wf.to_jsonable(
                    [misconception_to_dict(m) for m in found])
            return _detail(stored.report, entry, key, self._cache_info(
                stored.id, stored.generated_at, cached=True))

        result = await self._analyzer.analyze_topic(uid, tid)
        entry = _topic_entry(result.report, key)
        if entry is None:  # pragma: no cover - the requested topic is always analysed
            raise GapAnalysisUnavailableError(MSG_INTERNAL, retryable=True)
        entry = dict(entry)
        if entry.get("misconceptions") is None:
            entry["misconceptions"] = []
        return _detail(result.report, entry, key, self._uncached(result))

    # Internals -----------------------------------------------------------

    async def _owns_topic(self, uid: Any, tid: Any) -> bool:
        stmt = select(Topic.id).where(Topic.id == tid, Topic.user_id == uid)
        return await self._db(lambda s: s.scalar(stmt)) is not None

    async def _db(self, fn: Callable[[AsyncSession], Any]) -> Any:
        try:
            return await fn(self._analyzer.session)
        except Exception:
            logger.exception("Gap report query failed")
            raise GapAnalysisUnavailableError(MSG_INTERNAL, retryable=True) from None

    def _cache_info(self, report_id: Any, generated_at: Optional[datetime], *,
                    cached: bool) -> CacheInfo:
        generated = _aware(generated_at)
        source = SOURCE_CACHE if cached else SOURCE_COMPUTED
        if generated is None or self._ttl == 0:
            return CacheInfo(cached, source, report_id, generated, None, None)
        expires = generated + timedelta(seconds=self._ttl)
        remaining = max(0, int((expires - self._now()).total_seconds()))
        return CacheInfo(cached, source, report_id, generated, expires, remaining)

    @staticmethod
    def _uncached(result: GapAnalysisResult) -> CacheInfo:
        return CacheInfo(False, SOURCE_UNCACHED, None, _aware(result.generated_at), None, None)


def _is_default_report(report: dict[str, Any]) -> bool:
    filters = report.get("filters") or {}
    return (
        report.get("version") == wf.REPORT_VERSION
        and not filters.get("topic_ids")
        and filters.get("since") is None
        and filters.get("until") is None
        and not filters.get("completed_only")
    )


def _topic_entry(report: dict[str, Any], key: str) -> Optional[dict[str, Any]]:
    for entry in report.get("topics") or []:
        if entry.get("topic_id") == key:
            return entry
    return None


def _detail(report: dict[str, Any], entry: dict[str, Any], key: str,
            cache: CacheInfo) -> TopicDetailView:
    def related(name: str) -> list[dict[str, Any]]:
        return [item for item in report.get(name) or [] if key in (item.get("topic_ids") or [])]

    return TopicDetailView(
        topic=entry,
        recommendations=related("recommendations"),
        cross_topic_patterns=related("cross_topic_patterns"),
        conceptual_gaps=related("conceptual_gaps"),
        cache=cache,
        warnings=list(report.get("warnings") or []),
    )


async def get_gap_report_service(
    analyzer: GapAnalyzer = Depends(get_gap_analyzer),
) -> GapReportService:
    """FastAPI dependency: a ``GapReportService`` with the configured TTL."""
    return GapReportService(analyzer, ttl_seconds=settings.GAP_REPORT_TTL_SECONDS)

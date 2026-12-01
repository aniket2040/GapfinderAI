"""Gap Analyzer service (design: "6. Gap Analyzer Component").

``GapAnalyzer`` implements ``IGapAnalyzer`` on top of the gap analysis
LangGraph workflow (``backend.ai.workflows.gap_workflow``). Compiled graphs
are built on first use and reused.

Entry points:

* ``analyze_gaps(user_id, time_range=None, *, topic_ids=None,
  completed_only=False, persist=True)``: the full workflow (classification,
  trends, misconceptions for weak topics, cross-topic analysis,
  recommendations). With ``persist`` the report is stored as a
  ``GapReport`` row and committed. Returns a ``GapAnalysisResult`` with the
  JSON-safe report payload and typed access to the analysis objects. A user
  without evaluated answers gets an empty analysis (``has_data=False``,
  ``MSG_NO_RESULTS`` in ``warnings``), which is also stored.
* ``identify_misconceptions(user_id, topic_id)``: misconceptions of one
  topic of any level (the workflow is scoped to the topic, the topic is
  forced into misconception analysis with ``misconception_topic_ids``, and
  the run stops after ``identify_misconceptions``). Nothing is stored. A
  topic without wrong answers gives ``[]``.
* ``get_performance_trends(user_id, topic_ids)``: trends per topic (string
  keys) from the answer records only, without the LLM nodes. Unknown or
  foreign topics are left out; if none of the topics is the user's,
  ``GapTopicsNotFoundError``. An empty list gives ``{}``.
* ``get_performance_overview(user_id, topic_ids=None, time_range=None)``:
  scores, classification and trends only (workflow up to
  ``analyze_trends``, no LLM). Nothing is stored.
* ``analyze_topic(user_id, topic_id, time_range=None)``: the full workflow
  scoped to one topic, misconceptions included whatever its level. Nothing
  is stored.
* ``get_latest_report(user_id)``: the newest stored report, or None.

Transactions: the workflow only reads and flushes; this service commits
after a persisted analysis and rolls back on failure. Non-persisting calls
never commit.

Errors (``GapAnalysisServiceError``, ``user_message`` is safe to show):

* ``GapAnalysisValidationError``: malformed ids or time range. Not retried.
* ``GapTopicsNotFoundError``: none of the requested topics is the user's.
  Not retried.
* ``GapAnalysisUnavailableError``: an unexpected exception (database or
  similar). Retried with exponential backoff (``sleep`` is injectable);
  ``retryable=True``. LLM and retrieval failures inside the workflow are not
  errors: they become fallbacks and ``warnings``.

Requirements: 5.1 (topic scores), 5.2 (trends), 5.3 (classification),
5.4 (misconceptions), 5.5 (cross-topic patterns), 5.6 (recommendations),
10.1 (LangGraph orchestration).
"""

from __future__ import annotations

import asyncio
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Awaitable, Callable, Iterable, Mapping, Optional, Sequence, Union

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.ai.gap.misconceptions import (
    DEFAULT_MISCONCEPTION_CONFIG,
    Misconception,
    MisconceptionConfig,
)
from backend.ai.gap.performance import (
    DEFAULT_CONFIG,
    PerformanceConfig,
    PerformanceTrend,
    TopicPerformance,
    analyze_trends,
    fetch_topic_answer_records,
)
from backend.ai.gap.recommendations import (
    DEFAULT_RECOMMENDATION_CONFIG,
    ConceptualGap,
    CrossTopicPattern,
    Recommendation,
    RecommendationConfig,
)
from backend.ai.rag_engine import ChatModel, IRAGEngine
from backend.ai.workflows import gap_workflow as wf
from backend.core.cache import MISS, get_cache
from backend.core.config import settings
from backend.core.logging import get_logger
from backend.models.analytics import GapReport
from backend.models.audit import AuditLogType
from backend.models.topic import Topic
from backend.services.audit_service import audit_log

logger = get_logger(__name__)

IdLike = Union[str, uuid.UUID]

MSG_INVALID_REQUEST = wf.MSG_INVALID_REQUEST
MSG_TOPICS_NOT_FOUND = wf.MSG_TOPICS_NOT_FOUND
MSG_INTERNAL = "Gap analysis failed due to an internal error. Please try again later."

# Last workflow node for identify_misconceptions
_MISCONCEPTION_LAST_NODE = "identify_misconceptions"
# Last workflow node for get_performance_overview (no LLM nodes)
_TRENDS_LAST_NODE = "analyze_trends"


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class GapAnalysisServiceError(Exception):
    """Gap analysis failed. ``user_message`` is safe to show."""

    def __init__(self, user_message: str, *, retryable: bool = False) -> None:
        super().__init__(user_message)
        self.user_message = user_message
        self.retryable = retryable


class GapAnalysisValidationError(GapAnalysisServiceError):
    """Malformed ids, topic list or time range."""


class GapTopicsNotFoundError(GapAnalysisServiceError):
    """None of the requested topics exists for the user."""


class GapAnalysisUnavailableError(GapAnalysisServiceError):
    """Unexpected failure (database or similar); may go away on retry."""


# --------------------------------------------------------------------------- #
# Values
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class TimeRange:
    """Inclusive attempt-time window; either end may be open (None)."""

    start: Optional[datetime] = None
    end: Optional[datetime] = None


@dataclass(frozen=True)
class GapAnalysisResult:
    """Outcome of ``analyze_gaps``.

    ``report`` is the JSON-safe payload (``GapReport.report_data``);
    ``gap_report_id`` is set when it was stored. The other fields give typed
    access to the same analysis (UUID keys).
    """

    user_id: uuid.UUID
    report: dict[str, Any]
    gap_report_id: Optional[uuid.UUID]
    generated_at: Optional[datetime]
    has_data: bool
    performances: dict[uuid.UUID, TopicPerformance] = field(default_factory=dict)
    trends: dict[uuid.UUID, PerformanceTrend] = field(default_factory=dict)
    overall_trend: Optional[PerformanceTrend] = None
    overall_score_pct: Optional[float] = None
    weak_topic_ids: list[uuid.UUID] = field(default_factory=list)
    medium_topic_ids: list[uuid.UUID] = field(default_factory=list)
    strong_topic_ids: list[uuid.UUID] = field(default_factory=list)
    insufficient_topic_ids: list[uuid.UUID] = field(default_factory=list)
    misconceptions: dict[uuid.UUID, list[Misconception]] = field(default_factory=dict)
    cross_topic_patterns: list[CrossTopicPattern] = field(default_factory=list)
    conceptual_gaps: list[ConceptualGap] = field(default_factory=list)
    recommendations: list[Recommendation] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _audit_analysis_output(result: GapAnalysisResult) -> dict[str, Any]:
    """What the audit trail keeps of a gap analysis (Req 11.3, 11.6)."""
    return {
        "gap_report_id": result.gap_report_id,
        "has_data": result.has_data,
        "overall_score_pct": result.overall_score_pct,
        "weak_topic_ids": result.weak_topic_ids,
        "medium_topic_ids": result.medium_topic_ids,
        "strong_topic_ids": result.strong_topic_ids,
        "insufficient_topic_ids": result.insufficient_topic_ids,
        "recommendations": len(result.recommendations),
        "conceptual_gaps": len(result.conceptual_gaps),
        "warnings": result.warnings,
    }


@dataclass(frozen=True)
class StoredGapReport:
    """A stored ``GapReport`` as plain values."""

    id: uuid.UUID
    user_id: uuid.UUID
    generated_at: datetime
    report: dict[str, Any]
    weak_topic_ids: list[str]
    medium_topic_ids: list[str]
    strong_topic_ids: list[str]


# Redis cache of a user's latest stored report (``GapAnalyzer.get_latest_report``).
LATEST_REPORT_CACHE_NAMESPACE = "gap_report_latest"


def _encode_stored_report(stored: StoredGapReport) -> dict[str, Any]:
    return {
        "id": str(stored.id), "user_id": str(stored.user_id),
        "generated_at": stored.generated_at.isoformat() if stored.generated_at else None,
        "report": stored.report,
        "weak_topic_ids": [str(t) for t in stored.weak_topic_ids],
        "medium_topic_ids": [str(t) for t in stored.medium_topic_ids],
        "strong_topic_ids": [str(t) for t in stored.strong_topic_ids],
    }


def _decode_stored_report(data: Any) -> Optional[StoredGapReport]:
    """The stored report from its cached form; None if the entry is unusable."""
    try:
        generated = data["generated_at"]
        return StoredGapReport(
            id=uuid.UUID(data["id"]), user_id=uuid.UUID(data["user_id"]),
            generated_at=datetime.fromisoformat(generated) if generated else None,  # type: ignore[arg-type]
            report=dict(data["report"]),
            weak_topic_ids=list(data["weak_topic_ids"]),
            medium_topic_ids=list(data["medium_topic_ids"]),
            strong_topic_ids=list(data["strong_topic_ids"]),
        )
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


def result_from_state(state: Mapping[str, Any]) -> GapAnalysisResult:
    """``GapAnalysisResult`` from a finished workflow state."""
    report = state.get("gap_report")
    if report is None:
        report = wf.build_gap_report_payload(state)
    return GapAnalysisResult(
        user_id=state["user_id"],
        report=report,
        gap_report_id=state.get("gap_report_id"),
        generated_at=state.get("generated_at"),
        has_data=bool(state.get("has_data")),
        performances=dict(state.get("performances") or {}),
        trends=dict(state.get("trends") or {}),
        overall_trend=state.get("overall_trend"),
        overall_score_pct=state.get("overall_score_pct"),
        weak_topic_ids=list(state.get("weak_topic_ids") or []),
        medium_topic_ids=list(state.get("medium_topic_ids") or []),
        strong_topic_ids=list(state.get("strong_topic_ids") or []),
        insufficient_topic_ids=list(state.get("insufficient_topic_ids") or []),
        misconceptions={k: list(v) for k, v in (state.get("misconceptions") or {}).items()},
        cross_topic_patterns=list(state.get("cross_topic_patterns") or []),
        conceptual_gaps=list(state.get("conceptual_gaps") or []),
        recommendations=list(state.get("recommendations") or []),
        warnings=list(state.get("warnings") or []),
    )


# --------------------------------------------------------------------------- #
# Interface
# --------------------------------------------------------------------------- #


class IGapAnalyzer(ABC):
    @abstractmethod
    async def analyze_gaps(
        self,
        user_id: str,
        time_range: Optional[TimeRange] = None,
    ) -> GapAnalysisResult:
        """Analyze knowledge gaps for a user.

        Returns:
            The gap report with weak/medium/strong topics, trends,
            misconceptions and recommendations.
        """

    @abstractmethod
    async def identify_misconceptions(
        self,
        user_id: str,
        topic_id: str,
    ) -> list[Misconception]:
        """Identify specific misconceptions in a topic"""

    @abstractmethod
    async def get_performance_trends(
        self,
        user_id: str,
        topic_ids: list[str],
    ) -> dict[str, PerformanceTrend]:
        """Get performance trends over time for specified topics"""


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #


def _parse_id(value: IdLike) -> uuid.UUID:
    try:
        return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))
    except (ValueError, AttributeError, TypeError):
        raise GapAnalysisValidationError(MSG_INVALID_REQUEST) from None


def _parse_ids(values: Optional[Iterable[IdLike]]) -> Optional[list[uuid.UUID]]:
    if values is None:
        return None
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise GapAnalysisValidationError(MSG_INVALID_REQUEST)
    return list(dict.fromkeys(_parse_id(v) for v in values))


def _parse_range(time_range: Optional[TimeRange]) -> tuple[Optional[datetime], Optional[datetime]]:
    if time_range is None:
        return None, None
    if not isinstance(time_range, TimeRange):
        raise GapAnalysisValidationError(MSG_INVALID_REQUEST)
    try:
        start = wf._to_datetime(time_range.start)
        end = wf._to_datetime(time_range.end)
    except (TypeError, ValueError):
        raise GapAnalysisValidationError(MSG_INVALID_REQUEST) from None
    if start is not None and end is not None and start > end:
        raise GapAnalysisValidationError(MSG_INVALID_REQUEST)
    return start, end


# --------------------------------------------------------------------------- #
# Service
# --------------------------------------------------------------------------- #


class GapAnalyzer(IGapAnalyzer):
    """``IGapAnalyzer`` backed by the gap analysis workflow."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        rag_engine: Optional[IRAGEngine] = None,
        llm: Optional[ChatModel] = None,
        analysis_config: PerformanceConfig = DEFAULT_CONFIG,
        misconception_config: MisconceptionConfig = DEFAULT_MISCONCEPTION_CONFIG,
        recommendation_config: RecommendationConfig = DEFAULT_RECOMMENDATION_CONFIG,
        now: Optional[Callable[[], datetime]] = None,
        max_attempts: int = 3,
        retry_base_delay: float = 0.5,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self._session = session
        deps = wf.GapWorkflowDeps(
            session=session,
            analysis_config=analysis_config,
            rag_engine=rag_engine,
            llm=llm,
            misconception_config=misconception_config,
            recommendation_config=recommendation_config,
        )
        if now is not None:
            deps.now = now
        self._deps = deps
        self._graphs: dict[Optional[str], Any] = {}
        self._max_attempts = max_attempts
        self._retry_base_delay = retry_base_delay
        self._sleep = sleep

    @property
    def session(self) -> AsyncSession:
        return self._session

    # Public API --------------------------------------------------------

    @audit_log(
        AuditLogType.GAP_ANALYZED,
        "gap_analyzed",
        component="gap_analyzer",
        resource_type="gap_report",
        resource_id=lambda arguments, result: result.gap_report_id if result is not None else None,
        output=_audit_analysis_output,
    )
    async def analyze_gaps(
        self,
        user_id: IdLike,
        time_range: Optional[TimeRange] = None,
        *,
        topic_ids: Optional[Sequence[IdLike]] = None,
        completed_only: bool = False,
        persist: bool = True,
    ) -> GapAnalysisResult:
        """Run the full gap analysis; store and commit the report if ``persist``.

        Raises:
            GapAnalysisValidationError, GapTopicsNotFoundError,
            GapAnalysisUnavailableError.
        """
        uid = _parse_id(user_id)
        since, until = _parse_range(time_range)
        topics = _parse_ids(topic_ids)
        if topics is not None and not topics:
            raise GapAnalysisValidationError(MSG_INVALID_REQUEST)
        if not isinstance(completed_only, bool) or not isinstance(persist, bool):
            raise GapAnalysisValidationError(MSG_INVALID_REQUEST)
        state: wf.GapAnalysisState = {
            "user_id": uid, "topic_ids": topics, "since": since, "until": until,
            "completed_only": completed_only, "persist": persist,
        }

        async def once() -> GapAnalysisResult:
            final = await self._invoke(state)
            if persist:
                await self._session.commit()
            return result_from_state(final)

        result = await self._with_retries(once, write=persist, ref=str(uid))
        if persist:
            # After the commit; drops the cached "latest report" so the new one is seen.
            await get_cache().invalidate_user(uid, LATEST_REPORT_CACHE_NAMESPACE)
        logger.info(
            "Gap analysis finished",
            extra={"user_id": str(uid), "gap_report_id": str(result.gap_report_id),
                   "weak": len(result.weak_topic_ids), "has_data": result.has_data},
        )
        return result

    async def identify_misconceptions(
        self,
        user_id: IdLike,
        topic_id: IdLike,
    ) -> list[Misconception]:
        """Misconceptions of one of the user's topics, whatever its level.

        Raises:
            GapAnalysisValidationError, GapTopicsNotFoundError,
            GapAnalysisUnavailableError.
        """
        uid, tid = _parse_id(user_id), _parse_id(topic_id)
        state: wf.GapAnalysisState = {
            "user_id": uid, "topic_ids": [tid], "misconception_topic_ids": [tid],
            "persist": False,
        }

        async def once() -> list[Misconception]:
            final = await self._invoke(state, last_node=_MISCONCEPTION_LAST_NODE)
            return list((final.get("misconceptions") or {}).get(tid) or [])

        return await self._with_retries(once, write=False, ref=str(uid))

    async def get_performance_trends(
        self,
        user_id: IdLike,
        topic_ids: Sequence[IdLike],
        time_range: Optional[TimeRange] = None,
    ) -> dict[str, PerformanceTrend]:
        """Trends per requested topic of the user (string keys, request order).

        Topics without answers get an ``insufficient_data`` trend. Unknown
        or foreign topics are left out.

        Raises:
            GapAnalysisValidationError, GapTopicsNotFoundError (no requested
            topic is the user's), GapAnalysisUnavailableError.
        """
        uid = _parse_id(user_id)
        topics = _parse_ids(topic_ids)
        if topics is None:
            raise GapAnalysisValidationError(MSG_INVALID_REQUEST)
        since, until = _parse_range(time_range)
        if not topics:
            return {}

        async def once() -> dict[str, PerformanceTrend]:
            owned_rows = await self._session.scalars(
                select(Topic.id).where(Topic.id.in_(topics), Topic.user_id == uid))
            owned_set = set(owned_rows.all())
            owned = [t for t in topics if t in owned_set]
            if not owned:
                raise GapTopicsNotFoundError(MSG_TOPICS_NOT_FOUND)
            records = await fetch_topic_answer_records(
                self._session, uid, topic_ids=owned, since=since, until=until)
            trends = analyze_trends(records, self._deps.analysis_config, owned)
            return {str(t): trends[t] for t in owned}

        return await self._with_retries(once, write=False, ref=str(uid))

    async def get_performance_overview(
        self,
        user_id: IdLike,
        topic_ids: Optional[Sequence[IdLike]] = None,
        time_range: Optional[TimeRange] = None,
        *,
        completed_only: bool = False,
    ) -> GapAnalysisResult:
        """Scores, classification and trends only (no LLM, nothing stored).

        Runs the workflow up to ``analyze_trends``. Without ``topic_ids``
        every topic with evaluated answers is included; with them, the
        user's requested topics (foreign ones are ignored with a warning).
        ``misconceptions``, patterns and recommendations are empty.

        Raises:
            GapAnalysisValidationError, GapTopicsNotFoundError (no requested
            topic is the user's), GapAnalysisUnavailableError.
        """
        uid = _parse_id(user_id)
        since, until = _parse_range(time_range)
        topics = _parse_ids(topic_ids)
        if topics is not None and not topics:
            raise GapAnalysisValidationError(MSG_INVALID_REQUEST)
        if not isinstance(completed_only, bool):
            raise GapAnalysisValidationError(MSG_INVALID_REQUEST)
        state: wf.GapAnalysisState = {
            "user_id": uid, "topic_ids": topics, "since": since, "until": until,
            "completed_only": completed_only, "persist": False,
        }

        async def once() -> GapAnalysisResult:
            return result_from_state(await self._invoke(state, last_node=_TRENDS_LAST_NODE))

        return await self._with_retries(once, write=False, ref=str(uid))

    @audit_log(
        AuditLogType.GAP_ANALYZED,
        "topic_gap_analyzed",
        component="gap_analyzer",
        resource_type="topic",
        resource_id="topic_id",
        output=_audit_analysis_output,
    )
    async def analyze_topic(
        self,
        user_id: IdLike,
        topic_id: IdLike,
        time_range: Optional[TimeRange] = None,
    ) -> GapAnalysisResult:
        """Full analysis scoped to one topic, with misconceptions whatever
        its level (``misconception_topic_ids``). Nothing is stored.

        Raises:
            GapAnalysisValidationError, GapTopicsNotFoundError,
            GapAnalysisUnavailableError.
        """
        uid, tid = _parse_id(user_id), _parse_id(topic_id)
        since, until = _parse_range(time_range)
        state: wf.GapAnalysisState = {
            "user_id": uid, "topic_ids": [tid], "misconception_topic_ids": [tid],
            "since": since, "until": until, "persist": False,
        }

        async def once() -> GapAnalysisResult:
            return result_from_state(await self._invoke(state))

        return await self._with_retries(once, write=False, ref=str(uid))

    async def get_latest_report(self, user_id: IdLike) -> Optional[StoredGapReport]:
        """The user's newest stored report, or None.

        Raises:
            GapAnalysisValidationError, GapAnalysisUnavailableError.
        """
        uid = _parse_id(user_id)
        cache = get_cache()
        found = await cache.get(LATEST_REPORT_CACHE_NAMESPACE, uid)
        if found is not MISS:
            stored = _decode_stored_report(found)
            # The entry belongs to this user's key; the id check guards a bad entry.
            if stored is not None and stored.user_id == uid:
                return stored

        async def once() -> Optional[StoredGapReport]:
            row = (await self._session.scalars(
                select(GapReport).where(GapReport.user_id == uid)
                .order_by(GapReport.generated_at.desc(), GapReport.id.desc()).limit(1)
            )).first()
            if row is None:
                return None
            return StoredGapReport(
                id=row.id, user_id=row.user_id, generated_at=row.generated_at,
                report=dict(row.report_data or {}),
                weak_topic_ids=list(row.weak_topic_ids or []),
                medium_topic_ids=list(row.medium_topic_ids or []),
                strong_topic_ids=list(row.strong_topic_ids or []),
            )

        stored = await self._with_retries(once, write=False, ref=str(uid))
        if stored is not None:
            await cache.set(LATEST_REPORT_CACHE_NAMESPACE, uid, _encode_stored_report(stored),
                            ttl=settings.CACHE_GAP_REPORT_TTL_SECONDS)
        return stored

    # Internals ---------------------------------------------------------

    def _workflow(self, last_node: Optional[str] = None) -> Any:
        graph = self._graphs.get(last_node)
        if graph is None:
            graph = wf.build_gap_analysis_workflow(self._deps, last_node)
            self._graphs[last_node] = graph
        return graph

    async def _invoke(self, state: wf.GapAnalysisState,
                      last_node: Optional[str] = None) -> dict[str, Any]:
        final = await self._workflow(last_node).ainvoke(dict(state))
        error = final.get("error")
        if error:
            raise self._classify(error)
        return final

    @staticmethod
    def _classify(error: str) -> GapAnalysisServiceError:
        if error == wf.MSG_INVALID_REQUEST:
            return GapAnalysisValidationError(error)
        if error == wf.MSG_TOPICS_NOT_FOUND:
            return GapTopicsNotFoundError(error)
        return GapAnalysisUnavailableError(error, retryable=True)

    async def _with_retries(self, fn: Callable[[], Awaitable[Any]], *,
                            write: bool, ref: str) -> Any:
        """Run ``fn``; retry unexpected and retryable failures with backoff.

        Failed writing calls are rolled back. Non-retryable service errors
        (validation, not found) are raised at once without a rollback.
        """
        for number in range(1, self._max_attempts + 1):
            last = number == self._max_attempts
            try:
                return await fn()
            except GapAnalysisServiceError as exc:
                # Validation / not-found errors happen before any write
                if write and exc.retryable:
                    await self._safe_rollback()
                if not exc.retryable or last:
                    raise
                logger.warning("Gap analysis failed (attempt %d/%d): %s",
                               number, self._max_attempts, exc.user_message,
                               extra={"user_id": ref})
            except Exception:
                await self._safe_rollback()
                logger.exception("Gap analysis raised (attempt %d/%d)",
                                 number, self._max_attempts, extra={"user_id": ref})
                if last:
                    raise GapAnalysisUnavailableError(MSG_INTERNAL, retryable=True) from None
            await self._sleep(self._retry_base_delay * 2 ** (number - 1))
        raise AssertionError("unreachable")  # pragma: no cover

    async def _safe_rollback(self) -> None:
        try:
            await self._session.rollback()
        except Exception:  # pragma: no cover - nothing more to do
            logger.exception("Rollback after a failed gap analysis failed")


__all__ = [
    "GapAnalysisResult", "GapAnalysisServiceError", "GapAnalysisUnavailableError",
    "GapAnalysisValidationError", "GapAnalyzer", "GapTopicsNotFoundError", "IGapAnalyzer",
    "MSG_INTERNAL", "MSG_INVALID_REQUEST", "MSG_TOPICS_NOT_FOUND", "StoredGapReport",
    "TimeRange", "result_from_state",
]

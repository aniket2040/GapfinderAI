"""Gap analysis endpoints (Req 5.1-5.6, 11.3, 11.4).

Mounted under ``/api/gaps`` by ``backend.main``.

``GET /api/gaps/analysis`` returns the user's gap report: topic scores and
weak/medium/strong classification with evidence and explanations, trends,
misconceptions of weak topics, cross-topic patterns, conceptual gaps and
recommendations with reasons. Query parameters: ``topic_ids`` (repeatable),
``since`` / ``until`` (ISO 8601, inclusive, on attempt time),
``completed_only`` and ``refresh``. The unfiltered report is cached as the
stored ``GapReport`` (see ``backend.services.gap_service``); ``refresh=true``
recomputes it. Filtered reports are computed on every request and not
stored. ``cache`` in the response tells which happened.

``GET /api/gaps/trends`` returns per-topic and overall performance trends
(no LLM, nothing stored). Parameters: ``topic_ids`` (default: every topic
with evaluated answers), ``since``, ``until``, ``completed_only``.

``GET /api/gaps/topics/{topic_id}`` returns the gap details of one topic:
its report entry (score, level, explanation, evidence, trend,
misconceptions) and the recommendations, patterns and conceptual gaps that
involve it. Taken from the fresh cached report when it contains the topic,
otherwise computed for the topic alone (not stored).

``Cache-Control`` is ``private, max-age=<seconds left>`` for cached or
cacheable reports and ``private, no-cache`` otherwise.

Explainability (Req 11.3-11.5): each topic entry has ``confidence`` (0-1),
``confidence_label`` and ``reasoning`` (the rule applied, thresholds, answer
counts, distance to the nearest level boundary and factors that lower
confidence) next to its ``explanation`` and ``evidence``. Each
recommendation has ``confidence``, ``confidence_label`` and
``why_this_recommendation`` (why it is suggested: the topics and levels behind it,
misconceptions, source citations). Reports stored before this was added
lack these keys until they are recomputed.

The report body is typed at the top level; nested items (topics, patterns,
recommendations, ...) are plain JSON objects with the keys produced by
``backend.ai.workflows.gap_workflow.build_gap_report_payload``.

Errors use ``{"detail": {"code": "...", "message": "..."}}``:

* 404 ``TOPICS_NOT_FOUND``: no requested topic is the user's.
* 422 ``INVALID_GAP_REQUEST``: invalid filters (e.g. ``since`` after
  ``until``). Malformed UUIDs or datetimes give FastAPI's standard 422.
* 503 ``GAP_ANALYSIS_UNAVAILABLE``: database failure (``Retry-After`` when
  a retry may help).
"""

# No ``from __future__ import annotations``: see ``quizzes.py``.

import uuid
from datetime import datetime, timezone
from typing import Any, Optional, Union

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from pydantic import BaseModel

from backend.ai.gap_analyzer import (
    GapAnalysisServiceError,
    GapAnalysisValidationError,
    GapTopicsNotFoundError,
    TimeRange,
)
from backend.api.dependencies import get_current_user, require_permission
from backend.core.logging import get_logger
from backend.core.metrics import record_event
from backend.core.permissions import Permission
from backend.models.audit import AuditLogType
from backend.models.user import User
from backend.services.audit_service import audit_log
from backend.services.gap_service import (
    AnalysisFilters,
    CacheInfo,
    GapReportService,
    get_gap_report_service,
)

logger = get_logger(__name__)

router = APIRouter(prefix="/gaps", tags=["gaps"])

RETRY_AFTER_SECONDS = 30
MAX_TOPICS = 50

JsonObject = dict[str, Any]


# --------------------------------------------------------------------------- #
# Response models
# --------------------------------------------------------------------------- #


class CacheStatus(BaseModel):
    # True when a stored report was reused
    cached: bool
    # "cache", "computed" (analysed and stored) or "uncached" (not stored)
    source: str
    gap_report_id: Optional[uuid.UUID] = None
    generated_at: Optional[datetime] = None
    # When the report stops being reused; None if it is not cached
    expires_at: Optional[datetime] = None


class GapReportFilters(BaseModel):
    topic_ids: Optional[list[str]] = None
    since: Optional[str] = None
    until: Optional[str] = None
    completed_only: bool = False


class GapReportSummary(BaseModel):
    topics: int
    answers: int
    attempts: int
    weak: int
    medium: int
    strong: int
    insufficient_data: int
    overall_score_pct: Optional[float] = None
    misconceptions: int
    cross_topic_patterns: int
    conceptual_gaps: int
    recommendations: int
    high_priority_recommendations: int


class GapReportBody(BaseModel):
    version: int
    user_id: str
    generated_at: Optional[str] = None
    filters: GapReportFilters
    has_data: bool
    summary: GapReportSummary
    weak_topic_ids: list[str]
    medium_topic_ids: list[str]
    strong_topic_ids: list[str]
    insufficient_topic_ids: list[str]
    overall_trend: Optional[JsonObject] = None
    # Topic entries: score_pct, level, explanation, evidence, trend, misconceptions, ...
    topics: list[JsonObject]
    cross_topic_patterns: list[JsonObject]
    conceptual_gaps: list[JsonObject]
    # Each with title, description, reason, citations, priority, ...
    recommendations: list[JsonObject]
    warnings: list[str]


class GapAnalysisResponse(BaseModel):
    report: GapReportBody
    cache: CacheStatus


class TopicTrend(BaseModel):
    topic_id: str
    topic_name: Optional[str] = None
    level: str
    score_pct: Optional[float] = None
    answered: int
    # direction, n_points, slope, r_squared, change, recent_scores, points, ...
    trend: Optional[JsonObject] = None


class GapTrendsResponse(BaseModel):
    generated_at: datetime
    filters: GapReportFilters
    topics: list[TopicTrend]
    overall_trend: Optional[JsonObject] = None
    warnings: list[str]


class TopicGapResponse(BaseModel):
    topic_id: uuid.UUID
    # The topic's report entry (misconceptions always a list here)
    topic: JsonObject
    recommendations: list[JsonObject]
    cross_topic_patterns: list[JsonObject]
    conceptual_gaps: list[JsonObject]
    warnings: list[str]
    cache: CacheStatus


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _error(
    status_code: int, code: str, message: str, headers: Optional[dict[str, str]] = None
) -> HTTPException:
    return HTTPException(
        status_code=status_code, detail={"code": code, "message": message}, headers=headers
    )


def _map_error(exc: GapAnalysisServiceError) -> HTTPException:
    if isinstance(exc, GapTopicsNotFoundError):
        return _error(status.HTTP_404_NOT_FOUND, "TOPICS_NOT_FOUND", exc.user_message)
    if isinstance(exc, GapAnalysisValidationError):
        return _error(
            status.HTTP_422_UNPROCESSABLE_ENTITY, "INVALID_GAP_REQUEST", exc.user_message
        )
    headers = {"Retry-After": str(RETRY_AFTER_SECONDS)} if exc.retryable else None
    return _error(
        status.HTTP_503_SERVICE_UNAVAILABLE, "GAP_ANALYSIS_UNAVAILABLE", exc.user_message, headers
    )


def _check_filters(
    topic_ids: Optional[list[uuid.UUID]], since: Optional[datetime], until: Optional[datetime]
) -> None:
    if topic_ids is not None and len(topic_ids) > MAX_TOPICS:
        raise _error(status.HTTP_422_UNPROCESSABLE_ENTITY, "INVALID_GAP_REQUEST",
                     f"At most {MAX_TOPICS} topics can be selected.")
    if since is not None and until is not None and _cmp(since) > _cmp(until):
        raise _error(status.HTTP_422_UNPROCESSABLE_ENTITY, "INVALID_GAP_REQUEST",
                     "'since' must not be after 'until'.")


def _cmp(value: datetime) -> float:
    # Naive datetimes are UTC, like the analyzer treats them
    aware = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    return aware.timestamp()


def _cache_status(info: CacheInfo) -> CacheStatus:
    return CacheStatus(
        cached=info.cached, source=info.source, gap_report_id=info.gap_report_id,
        generated_at=info.generated_at, expires_at=info.expires_at,
    )


def _set_cache_headers(response: Response, info: CacheInfo) -> None:
    if info.max_age_seconds:
        response.headers["Cache-Control"] = f"private, max-age={info.max_age_seconds}"
    else:
        response.headers["Cache-Control"] = "private, no-cache"


def _time_range(since: Optional[datetime], until: Optional[datetime]) -> Optional[TimeRange]:
    return None if since is None and until is None else TimeRange(since, until)


_ERROR_RESPONSES: dict[Union[int, str], dict[str, Any]] = {
    404: {"description": "A topic was not found"},
    422: {"description": "Invalid filters"},
    503: {"description": "Gap analysis is temporarily unavailable"},
}


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #


@router.get("/analysis", response_model=GapAnalysisResponse, responses=_ERROR_RESPONSES)
@audit_log(
    AuditLogType.RESOURCE_ACCESS,
    "gap_analysis.read",
    component="gaps",
    resource_type="gap_report",
    resource_id=lambda arguments, result: result.cache.gap_report_id,
    include=("topic_ids", "since", "until", "completed_only", "refresh"),
    output=lambda result: {
        "gap_report_id": result.cache.gap_report_id,
        "cached": result.cache.cached,
    },
)
@require_permission(Permission.READ_OWN_DATA)
async def get_gap_analysis(
    response: Response,
    topic_ids: Optional[list[uuid.UUID]] = Query(None),
    since: Optional[datetime] = Query(None),
    until: Optional[datetime] = Query(None),
    completed_only: bool = Query(False),
    refresh: bool = Query(False),
    current_user: User = Depends(get_current_user),
    service: GapReportService = Depends(get_gap_report_service),
) -> GapAnalysisResponse:
    """The user's current gap report (Req 5.1-5.6)."""
    _check_filters(topic_ids, since, until)
    # Read the id up front: a failed analysis rolls back the shared session,
    # which expires ``current_user``.
    user_id = current_user.id
    filters = AnalysisFilters(topic_ids=topic_ids, since=since, until=until,
                              completed_only=completed_only)
    try:
        view = await service.get_analysis(user_id, filters, refresh=refresh)
    except GapAnalysisServiceError as exc:
        logger.info("Gap analysis failed for user %s: %s", user_id, type(exc).__name__)
        record_event("gap_analyses", "failure")
        raise _map_error(exc) from None
    record_event("gap_analyses", view.cache.source)
    _set_cache_headers(response, view.cache)
    return GapAnalysisResponse(
        report=GapReportBody.model_validate(view.report), cache=_cache_status(view.cache)
    )


@router.get("/trends", response_model=GapTrendsResponse, responses=_ERROR_RESPONSES)
@require_permission(Permission.READ_OWN_DATA)
async def get_gap_trends(
    response: Response,
    topic_ids: Optional[list[uuid.UUID]] = Query(None),
    since: Optional[datetime] = Query(None),
    until: Optional[datetime] = Query(None),
    completed_only: bool = Query(False),
    current_user: User = Depends(get_current_user),
    service: GapReportService = Depends(get_gap_report_service),
) -> GapTrendsResponse:
    """Performance trends per topic and overall (Req 5.2)."""
    _check_filters(topic_ids, since, until)
    user_id = current_user.id
    try:
        view = await service.get_trends(
            user_id, topic_ids or None, _time_range(since, until), completed_only=completed_only
        )
    except GapAnalysisServiceError as exc:
        raise _map_error(exc) from None
    response.headers["Cache-Control"] = "private, no-cache"
    return GapTrendsResponse(
        generated_at=view.generated_at,
        filters=GapReportFilters.model_validate(view.filters),
        topics=[TopicTrend.model_validate(t) for t in view.topics],
        overall_trend=view.overall_trend,
        warnings=view.warnings,
    )


@router.get("/topics/{topic_id}", response_model=TopicGapResponse,
            responses=_ERROR_RESPONSES)
@require_permission(Permission.READ_OWN_DATA)
async def get_topic_gaps(
    topic_id: uuid.UUID,
    response: Response,
    current_user: User = Depends(get_current_user),
    service: GapReportService = Depends(get_gap_report_service),
) -> TopicGapResponse:
    """Gap details of one topic (Req 5.1-5.4, 11.3, 11.4)."""
    user_id = current_user.id
    try:
        view = await service.get_topic_detail(user_id, topic_id)
    except GapAnalysisServiceError as exc:
        raise _map_error(exc) from None
    _set_cache_headers(response, view.cache)
    return TopicGapResponse(
        topic_id=topic_id,
        topic=view.topic,
        recommendations=view.recommendations,
        cross_topic_patterns=view.cross_topic_patterns,
        conceptual_gaps=view.conceptual_gaps,
        warnings=view.warnings,
        cache=_cache_status(view.cache),
    )

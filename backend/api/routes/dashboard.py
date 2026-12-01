"""Progress dashboard endpoints (Req 8.1-8.4, 8.6).

Mounted under ``/api/dashboard`` by ``backend.main``. All endpoints need a
bearer token and only read the caller's own data. Nothing is stored or
cached (``Cache-Control: private, no-cache``). Numbers come from
``backend.services.dashboard_service`` and the insight text from
``backend.services.dashboard_insights`` (deterministic, no LLM).

Every endpoint accepts the same optional query filters: ``topic_ids``
(repeatable, at most 50), ``since`` / ``until`` (ISO 8601, inclusive, on the
attempt time; naive values are UTC) and ``completed_only`` (only completed
attempts). Topic ids that are not the user's are ignored. The response
echoes the applied filters in ``filters``.

``GET /api/dashboard/overview``: summary metrics (Req 8.1-8.4)::

    {"generated_at", "filters", "has_data",
     "performance": {"overall_score_pct", "total_answered", "attempts",
                     "overall_baseline_pct", "overall_current_pct",
                     "overall_change_pct", "overall_trend": TrendInfo},
     "topic_distribution": {"total_topics", "counts": {"weak", "medium",
                            "strong", "insufficient_data"}, "percentages": {...}},
     "improvement": {"tracked_topics", "significant_improvements",
                     "significant_declines", "average_change_pct",
                     "average_remaining_gap_pct", "most_improved_topic",
                     "most_declined_topic"},   # topic refs: {topic_id, topic_name} | null
     "attention": {"needs_attention": n, "stagnant": n},
     "study": {"tracking_enabled", "total_study_minutes", "activities_completed",
               "untimed_activities", "correlation", "direction", "strength"}}

``GET /api/dashboard/topics``: topic performance (Req 8.3)::

    {"generated_at", "filters", "has_data", "total_topics", "total_answered",
     "overall_score_pct", "counts", "percentages",
     "levels": {"weak": [TopicSummary], "medium": [...], "strong": [...],
                "insufficient_data": [...]},      # lowest score first
     "remaining_gaps": [TopicSummary]}            # topics below strong, largest gap first

``TopicSummary``: ``topic_id``, ``topic_name``, ``score_pct``, ``answered``,
``level``, ``low_confidence``, ``remaining_gap_pct`` (points to the strong
threshold).

``GET /api/dashboard/trends``: time series (Req 8.1, 8.2)::

    {"generated_at", "filters", "has_data", "attempts", "target_score_pct",
     "overall": {"points": [ScorePoint], "trend": TrendInfo,
                 "baseline_pct", "current_pct", "change_pct"},
     "topics": [{"topic_id", "topic_name", "level", "score_pct",
                 "points": [ScorePoint], "trend": TrendInfo,
                 "improvement": TopicImprovement | null}],   # by topic name
     "improvement_summary": {...as in overview "improvement"}}

``ScorePoint``: ``attempt_id``, ``at``, ``score_pct``, ``answered``.
``TrendInfo``: ``direction`` (improving|declining|stable|insufficient_data),
``n_points``, ``slope`` (points per attempt), ``r_squared``,
``first_score``, ``last_score``, ``change``, ``span_days``,
``recent_scores``. ``TopicImprovement``: ``attempts``, baseline/current
score and level, ``change_pct``, ``rate_per_attempt``, ``rate_per_week``,
``direction``, ``level_change`` (up|down|same), ``remaining_gap_pct``,
``significance``, ``needs_attention``, ``stagnant``, ``last_attempt_at``,
``days_since_last_attempt``.

``GET /api/dashboard/insights``: actionable insights (Req 8.4, 8.6)::

    {"generated_at", "filters", "has_data", "total": n,
     "counts_by_severity": {"high", "medium", "low", "info"},
     "insights": [{"type", "severity", "priority", "topic_id", "topic_name",
                   "message", "evidence": {...numbers behind the message}}]}

Insights are ranked (``priority`` 1 is the most important). The types are
listed in ``backend.services.dashboard_insights``.

Errors use ``{"detail": {"code": "...", "message": "..."}}``:

* 422 ``INVALID_DASHBOARD_REQUEST``: invalid filters (``since`` after
  ``until``, more than 50 topics). Malformed UUIDs, datetimes or booleans
  give FastAPI's standard 422.
* 503 ``DASHBOARD_UNAVAILABLE``: database failure (``Retry-After`` when a
  retry may help).
"""

# No ``from __future__ import annotations``: see ``quizzes.py``.

import uuid
from datetime import datetime, timezone
from typing import Any, Optional, Union

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from pydantic import BaseModel, Field

from backend.ai.gap.performance import AttemptScorePoint, PerformanceTrend
from backend.api.dependencies import get_current_user, require_permission
from backend.core.logging import get_logger
from backend.core.permissions import Permission
from backend.models.user import User
from backend.services.dashboard_insights import (
    SEVERITY_HIGH,
    SEVERITY_INFO,
    SEVERITY_LOW,
    SEVERITY_MEDIUM,
    Insight,
    build_insights,
)
from backend.services.dashboard_service import (
    DashboardFilters,
    DashboardService,
    DashboardServiceError,
    DashboardValidationError,
    ImprovementMetrics,
    ImprovementSummary,
    StudyTimeCorrelation,
    TopicDistribution,
    TopicImprovement,
    TopicSummary,
    get_dashboard_service,
)

logger = get_logger(__name__)

router = APIRouter(prefix="/dashboard", tags=["dashboard"])

RETRY_AFTER_SECONDS = 30
MAX_TOPICS = 50

JsonObject = dict[str, Any]

_LEVELS = ("weak", "medium", "strong", "insufficient_data")


# --------------------------------------------------------------------------- #
# Response models
# --------------------------------------------------------------------------- #


class DashboardFiltersEcho(BaseModel):
    topic_ids: Optional[list[uuid.UUID]] = None
    since: Optional[datetime] = None
    until: Optional[datetime] = None
    completed_only: bool = False


class TopicRef(BaseModel):
    topic_id: uuid.UUID
    topic_name: Optional[str] = None


class ScorePoint(BaseModel):
    attempt_id: uuid.UUID
    at: datetime
    score_pct: float
    answered: int


class TrendInfo(BaseModel):
    direction: str
    n_points: int
    slope: float
    r_squared: float
    first_score: Optional[float] = None
    last_score: Optional[float] = None
    change: Optional[float] = None
    span_days: Optional[float] = None
    recent_scores: list[float] = Field(default_factory=list)


class TopicSummaryModel(BaseModel):
    topic_id: uuid.UUID
    topic_name: Optional[str] = None
    score_pct: float
    answered: int
    level: str
    low_confidence: bool
    remaining_gap_pct: float


class TopicImprovementModel(BaseModel):
    attempts: int
    baseline_score_pct: Optional[float] = None
    current_score_pct: Optional[float] = None
    change_pct: Optional[float] = None
    rate_per_attempt: Optional[float] = None
    rate_per_week: Optional[float] = None
    direction: str
    baseline_level: Optional[str] = None
    current_level: Optional[str] = None
    level_change: Optional[str] = None
    remaining_gap_pct: Optional[float] = None
    significance: str
    needs_attention: bool
    stagnant: bool
    last_attempt_at: Optional[datetime] = None
    days_since_last_attempt: Optional[float] = None


class ImprovementSummaryModel(BaseModel):
    tracked_topics: int
    significant_improvements: int
    significant_declines: int
    average_change_pct: Optional[float] = None
    average_remaining_gap_pct: Optional[float] = None
    most_improved_topic: Optional[TopicRef] = None
    most_declined_topic: Optional[TopicRef] = None


# Overview ------------------------------------------------------------------


class OverviewPerformance(BaseModel):
    overall_score_pct: Optional[float] = None
    total_answered: int
    attempts: int
    overall_baseline_pct: Optional[float] = None
    overall_current_pct: Optional[float] = None
    overall_change_pct: Optional[float] = None
    overall_trend: TrendInfo


class OverviewDistribution(BaseModel):
    total_topics: int
    counts: dict[str, int]
    percentages: dict[str, float]


class OverviewAttention(BaseModel):
    needs_attention: int
    stagnant: int


class StudySummary(BaseModel):
    tracking_enabled: bool
    total_study_minutes: int
    activities_completed: int
    untimed_activities: int
    correlation: Optional[float] = None
    direction: str
    strength: Optional[str] = None


class OverviewResponse(BaseModel):
    generated_at: datetime
    filters: DashboardFiltersEcho
    has_data: bool
    performance: OverviewPerformance
    topic_distribution: OverviewDistribution
    improvement: ImprovementSummaryModel
    attention: OverviewAttention
    study: StudySummary


# Topics --------------------------------------------------------------------


class TopicsResponse(BaseModel):
    generated_at: datetime
    filters: DashboardFiltersEcho
    has_data: bool
    total_topics: int
    total_answered: int
    overall_score_pct: Optional[float] = None
    counts: dict[str, int]
    percentages: dict[str, float]
    levels: dict[str, list[TopicSummaryModel]]
    remaining_gaps: list[TopicSummaryModel]


# Trends --------------------------------------------------------------------


class OverallSeries(BaseModel):
    points: list[ScorePoint]
    trend: TrendInfo
    baseline_pct: Optional[float] = None
    current_pct: Optional[float] = None
    change_pct: Optional[float] = None


class TopicSeries(BaseModel):
    topic_id: uuid.UUID
    topic_name: Optional[str] = None
    level: str
    score_pct: float
    points: list[ScorePoint]
    trend: TrendInfo
    improvement: Optional[TopicImprovementModel] = None


class TrendsResponse(BaseModel):
    generated_at: datetime
    filters: DashboardFiltersEcho
    has_data: bool
    attempts: int
    target_score_pct: float
    overall: OverallSeries
    topics: list[TopicSeries]
    improvement_summary: ImprovementSummaryModel


# Insights ------------------------------------------------------------------


class InsightModel(BaseModel):
    type: str
    severity: str
    priority: int
    topic_id: Optional[uuid.UUID] = None
    topic_name: Optional[str] = None
    message: str
    evidence: JsonObject


class InsightsResponse(BaseModel):
    generated_at: datetime
    filters: DashboardFiltersEcho
    has_data: bool
    total: int
    counts_by_severity: dict[str, int]
    insights: list[InsightModel]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _error(
    status_code: int, code: str, message: str, headers: Optional[dict[str, str]] = None
) -> HTTPException:
    return HTTPException(
        status_code=status_code, detail={"code": code, "message": message}, headers=headers
    )


def _map_error(exc: DashboardServiceError) -> HTTPException:
    if isinstance(exc, DashboardValidationError):
        return _error(status.HTTP_422_UNPROCESSABLE_ENTITY, "INVALID_DASHBOARD_REQUEST",
                      exc.user_message)
    headers = {"Retry-After": str(RETRY_AFTER_SECONDS)} if exc.retryable else None
    return _error(status.HTTP_503_SERVICE_UNAVAILABLE, "DASHBOARD_UNAVAILABLE",
                  exc.user_message, headers)


def _cmp(value: datetime) -> float:
    # Naive datetimes are UTC, like the service treats them
    aware = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    return aware.timestamp()


def get_dashboard_filters(
    topic_ids: Optional[list[uuid.UUID]] = Query(None),
    since: Optional[datetime] = Query(None),
    until: Optional[datetime] = Query(None),
    completed_only: bool = Query(False),
) -> DashboardFilters:
    """The query filters shared by all dashboard endpoints."""
    if topic_ids is not None and len(topic_ids) > MAX_TOPICS:
        raise _error(status.HTTP_422_UNPROCESSABLE_ENTITY, "INVALID_DASHBOARD_REQUEST",
                     f"At most {MAX_TOPICS} topics can be selected.")
    if since is not None and until is not None and _cmp(since) > _cmp(until):
        raise _error(status.HTTP_422_UNPROCESSABLE_ENTITY, "INVALID_DASHBOARD_REQUEST",
                     "'since' must not be after 'until'.")
    # ``topic_ids=`` repeated zero times is "no filter"
    return DashboardFilters(topic_ids=topic_ids or None, since=since, until=until,
                            completed_only=completed_only)


def _echo(filters: DashboardFilters) -> DashboardFiltersEcho:
    ids = [uuid.UUID(str(t)) for t in filters.topic_ids] if filters.topic_ids else None
    return DashboardFiltersEcho(topic_ids=ids, since=filters.since, until=filters.until,
                                completed_only=filters.completed_only)


def _point(p: AttemptScorePoint) -> ScorePoint:
    return ScorePoint(attempt_id=p.attempt_id, at=p.at, score_pct=p.score_pct,
                      answered=p.answered)


def _trend(t: PerformanceTrend) -> TrendInfo:
    return TrendInfo(
        direction=t.direction.value, n_points=t.n_points, slope=t.slope,
        r_squared=t.r_squared, first_score=t.first_score, last_score=t.last_score,
        change=t.change, span_days=t.span_days, recent_scores=list(t.recent_scores),
    )


def _topic_summary(s: TopicSummary) -> TopicSummaryModel:
    return TopicSummaryModel(
        topic_id=s.topic_id, topic_name=s.topic_name, score_pct=s.score_pct,
        answered=s.answered, level=s.level.value, low_confidence=s.low_confidence,
        remaining_gap_pct=s.remaining_gap_pct,
    )


def _improvement(t: TopicImprovement) -> TopicImprovementModel:
    return TopicImprovementModel(
        attempts=t.attempts, baseline_score_pct=t.baseline_score_pct,
        current_score_pct=t.current_score_pct, change_pct=t.change_pct,
        rate_per_attempt=t.rate_per_attempt, rate_per_week=t.rate_per_week,
        direction=t.direction.value,
        baseline_level=t.baseline_level.value if t.baseline_level else None,
        current_level=t.current_level.value if t.current_level else None,
        level_change=t.level_change, remaining_gap_pct=t.remaining_gap_pct,
        significance=t.significance, needs_attention=t.needs_attention,
        stagnant=t.stagnant, last_attempt_at=t.last_attempt_at,
        days_since_last_attempt=t.days_since_last_attempt,
    )


def _level_map(values: dict[Any, Any]) -> dict[str, Any]:
    """Enum-keyed dict to string keys; every level is present."""
    out = {getattr(k, "value", k): v for k, v in values.items()}
    return {level: out[level] for level in _LEVELS if level in out}


def _topic_ref(
    topic_id: Optional[uuid.UUID], metrics: ImprovementMetrics
) -> Optional[TopicRef]:
    if topic_id is None:
        return None
    name = next((t.topic_name for t in metrics.topics if t.topic_id == topic_id), None)
    return TopicRef(topic_id=topic_id, topic_name=name)


def _improvement_summary(
    summary: ImprovementSummary, metrics: ImprovementMetrics
) -> ImprovementSummaryModel:
    return ImprovementSummaryModel(
        tracked_topics=summary.tracked_topics,
        significant_improvements=summary.significant_improvements,
        significant_declines=summary.significant_declines,
        average_change_pct=summary.average_change_pct,
        average_remaining_gap_pct=summary.average_remaining_gap_pct,
        most_improved_topic=_topic_ref(summary.most_improved_topic_id, metrics),
        most_declined_topic=_topic_ref(summary.most_declined_topic_id, metrics),
    )


def _study_summary(study: StudyTimeCorrelation) -> StudySummary:
    return StudySummary(
        tracking_enabled=study.tracking_enabled,
        total_study_minutes=study.total_study_minutes,
        activities_completed=study.activities_completed,
        untimed_activities=study.untimed_activities,
        correlation=study.correlation, direction=study.direction, strength=study.strength,
    )


def _distribution_counts(dist: TopicDistribution) -> tuple[dict[str, int], dict[str, float]]:
    return _level_map(dist.counts), _level_map(dist.percentages)


def _insight(i: Insight) -> InsightModel:
    return InsightModel(
        type=i.type, severity=i.severity, priority=i.priority, topic_id=i.topic_id,
        topic_name=i.topic_name, message=i.message, evidence=dict(i.evidence),
    )


_ERROR_RESPONSES: dict[Union[int, str], dict[str, Any]] = {
    422: {"description": "Invalid filters"},
    503: {"description": "The dashboard is temporarily unavailable"},
}


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #


@router.get("/overview", response_model=OverviewResponse, responses=_ERROR_RESPONSES)
@require_permission(Permission.READ_OWN_DATA)
async def get_overview(
    response: Response,
    current_user: User = Depends(get_current_user),
    filters: DashboardFilters = Depends(get_dashboard_filters),
    service: DashboardService = Depends(get_dashboard_service),
) -> OverviewResponse:
    """Summary metrics of the user's progress (Req 8.1-8.4)."""
    # Read the id up front: a failed query rolls back the shared session,
    # which expires ``current_user``.
    user_id = current_user.id
    try:
        performance = await service.get_performance_over_time(user_id, filters)
        distribution = await service.get_topic_distribution(user_id, filters)
        metrics = await service.get_improvement_metrics(user_id, filters)
        study = await service.get_study_time_correlation(user_id, filters)
    except DashboardServiceError as exc:
        logger.info("Dashboard overview failed for user %s: %s", user_id, type(exc).__name__)
        raise _map_error(exc) from None
    response.headers["Cache-Control"] = "private, no-cache"
    counts, percentages = _distribution_counts(distribution)
    summary = metrics.summary
    return OverviewResponse(
        generated_at=metrics.generated_at,
        filters=_echo(filters),
        has_data=distribution.has_data,
        performance=OverviewPerformance(
            overall_score_pct=distribution.overall_score_pct,
            total_answered=distribution.total_answered,
            attempts=performance.attempts,
            overall_baseline_pct=summary.overall_baseline_pct,
            overall_current_pct=summary.overall_current_pct,
            overall_change_pct=summary.overall_change_pct,
            overall_trend=_trend(performance.overall_trend),
        ),
        topic_distribution=OverviewDistribution(
            total_topics=distribution.total_topics, counts=counts, percentages=percentages),
        improvement=_improvement_summary(summary, metrics),
        attention=OverviewAttention(
            needs_attention=sum(1 for t in metrics.topics if t.needs_attention),
            stagnant=sum(1 for t in metrics.topics if t.stagnant),
        ),
        study=_study_summary(study),
    )


@router.get("/topics", response_model=TopicsResponse, responses=_ERROR_RESPONSES)
@require_permission(Permission.READ_OWN_DATA)
async def get_topic_performance(
    response: Response,
    current_user: User = Depends(get_current_user),
    filters: DashboardFilters = Depends(get_dashboard_filters),
    service: DashboardService = Depends(get_dashboard_service),
) -> TopicsResponse:
    """Topic performance by level with the remaining gaps (Req 8.3)."""
    user_id = current_user.id
    try:
        distribution = await service.get_topic_distribution(user_id, filters)
    except DashboardServiceError as exc:
        logger.info("Dashboard topics failed for user %s: %s", user_id, type(exc).__name__)
        raise _map_error(exc) from None
    response.headers["Cache-Control"] = "private, no-cache"
    counts, percentages = _distribution_counts(distribution)
    levels = _level_map({
        level: [_topic_summary(s) for s in summaries]
        for level, summaries in distribution.topics_by_level.items()
    })
    gaps = [s for summaries in levels.values() for s in summaries if s.remaining_gap_pct > 0]
    gaps.sort(key=lambda s: (-s.remaining_gap_pct, (s.topic_name or "").lower(),
                             str(s.topic_id)))
    return TopicsResponse(
        generated_at=distribution.generated_at,
        filters=_echo(filters),
        has_data=distribution.has_data,
        total_topics=distribution.total_topics,
        total_answered=distribution.total_answered,
        overall_score_pct=distribution.overall_score_pct,
        counts=counts,
        percentages=percentages,
        levels=levels,
        remaining_gaps=gaps,
    )


@router.get("/trends", response_model=TrendsResponse, responses=_ERROR_RESPONSES)
@require_permission(Permission.READ_OWN_DATA)
async def get_trends(
    response: Response,
    current_user: User = Depends(get_current_user),
    filters: DashboardFilters = Depends(get_dashboard_filters),
    service: DashboardService = Depends(get_dashboard_service),
) -> TrendsResponse:
    """Performance over time per topic and overall (Req 8.1, 8.2)."""
    user_id = current_user.id
    try:
        performance = await service.get_performance_over_time(user_id, filters)
        metrics = await service.get_improvement_metrics(user_id, filters)
    except DashboardServiceError as exc:
        logger.info("Dashboard trends failed for user %s: %s", user_id, type(exc).__name__)
        raise _map_error(exc) from None
    response.headers["Cache-Control"] = "private, no-cache"
    by_topic = {t.topic_id: t for t in metrics.topics}
    summary = metrics.summary
    topics = []
    for series in performance.topics:
        improvement = by_topic.get(series.topic_id)
        topics.append(TopicSeries(
            topic_id=series.topic_id, topic_name=series.topic_name,
            level=series.level.value, score_pct=series.score_pct,
            points=[_point(p) for p in series.points], trend=_trend(series.trend),
            improvement=_improvement(improvement) if improvement else None,
        ))
    return TrendsResponse(
        generated_at=performance.generated_at,
        filters=_echo(filters),
        has_data=performance.has_data,
        attempts=performance.attempts,
        target_score_pct=metrics.target_score_pct,
        overall=OverallSeries(
            points=[_point(p) for p in performance.overall_points],
            trend=_trend(performance.overall_trend),
            baseline_pct=summary.overall_baseline_pct,
            current_pct=summary.overall_current_pct,
            change_pct=summary.overall_change_pct,
        ),
        topics=topics,
        improvement_summary=_improvement_summary(summary, metrics),
    )


@router.get("/insights", response_model=InsightsResponse, responses=_ERROR_RESPONSES)
@require_permission(Permission.READ_OWN_DATA)
async def get_insights(
    response: Response,
    current_user: User = Depends(get_current_user),
    filters: DashboardFilters = Depends(get_dashboard_filters),
    service: DashboardService = Depends(get_dashboard_service),
) -> InsightsResponse:
    """Ranked actionable insights (Req 8.4, 8.6)."""
    user_id = current_user.id
    try:
        metrics = await service.get_improvement_metrics(user_id, filters)
        study = await service.get_study_time_correlation(user_id, filters)
    except DashboardServiceError as exc:
        logger.info("Dashboard insights failed for user %s: %s", user_id, type(exc).__name__)
        raise _map_error(exc) from None
    response.headers["Cache-Control"] = "private, no-cache"
    insights = [_insight(i) for i in build_insights(metrics, study)]
    counts = {s: 0 for s in (SEVERITY_HIGH, SEVERITY_MEDIUM, SEVERITY_LOW, SEVERITY_INFO)}
    for item in insights:
        counts[item.severity] += 1
    return InsightsResponse(
        generated_at=metrics.generated_at,
        filters=_echo(filters),
        has_data=metrics.has_data,
        total=len(insights),
        counts_by_severity=counts,
        insights=insights,
    )

"""Progress dashboard data aggregation (task 21.1, Req 8.1-8.6).

``DashboardService`` answers the four dashboard queries from the user's
evaluated quiz answers (``backend.ai.gap.performance``) and completed study
activities. It returns plain frozen dataclasses; the API layer (task 21.2)
turns them into JSON and builds the actionable insights from the flags of
``get_improvement_metrics``.

Queries
-------
``get_performance_over_time`` (Req 8.1)
    Per topic, one point per quiz attempt (the topic's mean score in that
    attempt, in percent) with the trend from ``analyze_trend``, plus an
    overall series (mean score of all answers of each attempt).
``get_topic_distribution`` (Req 8.3)
    Weak / medium / strong / insufficient-data counts, shares and topics,
    classified with the thresholds of the gap analysis (weak <= 40,
    strong >= 71). Shares are fractions of all listed topics, in percent.
``get_improvement_metrics`` (Req 8.2, 8.4, 8.6)
    Per topic: baseline (first attempt) vs current (latest attempt) score,
    change, improvement rate (percentage points per attempt and per week),
    remaining gap to the strong threshold, level change and flags.
    ``significance`` is ``significant_improvement`` / ``significant_decline``
    when ``abs(change) >= DashboardConfig.significant_change_pct`` over at
    least two attempts. ``needs_attention`` means the current level is weak
    and the trend is not improving; ``stagnant`` means at least three
    attempts, a stable trend and a current level below strong.
``get_study_time_correlation`` (Req 8.5)
    Study tracking counts as enabled when the user has completed study
    activities. For every pair of consecutive attempts of a topic (an
    interval) the minutes of activities completed in ``(previous, next]``
    are paired with the score change between the two attempts. The Pearson
    correlation over all intervals (at least
    ``DashboardConfig.min_correlation_intervals``, otherwise ``None``) shows
    whether more study time goes with larger improvements. Activities
    without a duration count as activities but add no minutes.

Scoping and errors
------------------
Every query reads only rows owned by ``user_id``. Requested ``topic_ids``
that do not belong to the user are dropped silently (no information about
other users' topics); if none is left the result is empty. Naive datetimes
are UTC. Failures raise ``DashboardServiceError`` subclasses whose
``user_message`` is safe to show; details go to the log only.
"""

from __future__ import annotations

import math
import uuid
from collections import defaultdict
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Iterable, Optional, Sequence, Union

from fastapi import Depends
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
    TrendDirection,
    aggregate_topic_scores,
    analyze_trend,
    build_attempt_series,
    classify_score,
    fetch_topic_answer_records,
    summarize_levels,
)
from backend.core.logging import get_logger
from backend.database.base import get_db_session
from backend.models.analytics import StudyActivity
from backend.models.topic import Topic

logger = get_logger(__name__)

IdLike = Union[str, uuid.UUID]

MSG_INVALID_REQUEST = "The dashboard request is invalid. Check the topic ids and dates."
MSG_INTERNAL = "The dashboard could not be loaded due to an internal error. Please try again later."

# Significance of a change between baseline and current score (Req 8.4)
SIGNIFICANT_IMPROVEMENT = "significant_improvement"
SIGNIFICANT_DECLINE = "significant_decline"
NO_SIGNIFICANT_CHANGE = "none"
SIGNIFICANCE_INSUFFICIENT_DATA = "insufficient_data"

# Level movement between baseline and current
LEVEL_UP = "up"
LEVEL_DOWN = "down"
LEVEL_SAME = "same"

# Correlation labels
CORRELATION_POSITIVE = "positive"
CORRELATION_NEGATIVE = "negative"
CORRELATION_NONE = "none"
STRENGTH_WEAK = "weak"
STRENGTH_MODERATE = "moderate"
STRENGTH_STRONG = "strong"

_LEVEL_ORDER = {TopicLevel.WEAK: 0, TopicLevel.MEDIUM: 1, TopicLevel.STRONG: 2}
_EPS = 1e-9


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class DashboardServiceError(Exception):
    """A dashboard query failed. ``user_message`` is safe to show."""

    def __init__(self, user_message: str, *, retryable: bool = False) -> None:
        super().__init__(user_message)
        self.user_message = user_message
        self.retryable = retryable


class DashboardValidationError(DashboardServiceError):
    """Malformed topic ids or an invalid date range."""


class DashboardUnavailableError(DashboardServiceError):
    """Unexpected failure (database or similar); may go away on retry."""


# --------------------------------------------------------------------------- #
# Configuration and filters
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class DashboardConfig:
    """Thresholds of the dashboard aggregation."""

    significant_change_pct: float = 15.0  # |change| in percentage points
    min_stagnant_attempts: int = 3
    min_correlation_intervals: int = 3
    weak_correlation_max: float = 0.3  # |r| below: weak
    moderate_correlation_max: float = 0.6  # |r| below: moderate, else strong
    negligible_correlation_max: float = 0.1  # |r| below: no correlation

    def __post_init__(self) -> None:
        if self.significant_change_pct <= 0:
            raise ValueError("significant_change_pct must be > 0")
        if self.min_stagnant_attempts < 2:
            raise ValueError("min_stagnant_attempts must be >= 2")
        if self.min_correlation_intervals < 2:
            raise ValueError("min_correlation_intervals must be >= 2")
        if not (0 <= self.negligible_correlation_max < self.weak_correlation_max
                < self.moderate_correlation_max <= 1):
            raise ValueError("Invalid correlation thresholds")


DEFAULT_DASHBOARD_CONFIG = DashboardConfig()


@dataclass(frozen=True)
class DashboardFilters:
    """Optional filters shared by all queries.

    ``since`` / ``until`` are inclusive and apply to the attempt time
    (``completed_at``, else ``started_at``) and to study ``completed_at``.
    """

    topic_ids: Optional[Sequence[IdLike]] = None
    since: Optional[datetime] = None
    until: Optional[datetime] = None
    completed_only: bool = False


# --------------------------------------------------------------------------- #
# Result types
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class TopicTimeSeries:
    topic_id: uuid.UUID
    topic_name: Optional[str]
    points: list[AttemptScorePoint]  # oldest first
    trend: PerformanceTrend
    level: TopicLevel  # classification of the topic's overall mean score
    score_pct: float  # overall mean score of the topic


@dataclass(frozen=True)
class PerformanceOverTime:
    """Result of ``get_performance_over_time`` (Req 8.1)."""

    user_id: uuid.UUID
    generated_at: datetime
    has_data: bool
    attempts: int  # attempts with evaluated answers
    topics: list[TopicTimeSeries]  # ordered by topic name
    overall_points: list[AttemptScorePoint]
    overall_trend: PerformanceTrend


@dataclass(frozen=True)
class TopicSummary:
    topic_id: uuid.UUID
    topic_name: Optional[str]
    score_pct: float
    answered: int
    level: TopicLevel
    low_confidence: bool
    remaining_gap_pct: float  # points to the strong threshold, 0 when strong


@dataclass(frozen=True)
class TopicDistribution:
    """Result of ``get_topic_distribution`` (Req 8.3)."""

    user_id: uuid.UUID
    generated_at: datetime
    has_data: bool
    total_topics: int
    counts: dict[TopicLevel, int]  # all four levels present
    percentages: dict[TopicLevel, float]  # share of total_topics
    topics_by_level: dict[TopicLevel, list[TopicSummary]]  # lowest score first
    overall_score_pct: Optional[float]  # mean over all counted answers
    total_answered: int


@dataclass(frozen=True)
class TopicImprovement:
    topic_id: uuid.UUID
    topic_name: Optional[str]
    attempts: int
    baseline_score_pct: Optional[float]  # first attempt
    current_score_pct: Optional[float]  # latest attempt
    change_pct: Optional[float]  # current - baseline; None below 2 attempts
    rate_per_attempt: Optional[float]  # regression slope, points per attempt
    rate_per_week: Optional[float]  # change / elapsed weeks; None under 1 day
    direction: TrendDirection
    baseline_level: Optional[TopicLevel]
    current_level: Optional[TopicLevel]
    level_change: Optional[str]  # LEVEL_UP / LEVEL_DOWN / LEVEL_SAME
    remaining_gap_pct: Optional[float]  # points from current to strong threshold
    significance: str  # SIGNIFICANT_* / NO_SIGNIFICANT_CHANGE / insufficient_data
    needs_attention: bool
    stagnant: bool
    last_attempt_at: Optional[datetime]
    days_since_last_attempt: Optional[float]


@dataclass(frozen=True)
class ImprovementSummary:
    tracked_topics: int  # topics with at least two attempts
    significant_improvements: int
    significant_declines: int
    average_change_pct: Optional[float]
    average_remaining_gap_pct: Optional[float]
    overall_baseline_pct: Optional[float]
    overall_current_pct: Optional[float]
    overall_change_pct: Optional[float]
    most_improved_topic_id: Optional[uuid.UUID]  # largest positive change
    most_declined_topic_id: Optional[uuid.UUID]  # largest negative change


@dataclass(frozen=True)
class ImprovementMetrics:
    """Result of ``get_improvement_metrics`` (Req 8.2, 8.4, 8.6)."""

    user_id: uuid.UUID
    generated_at: datetime
    has_data: bool
    target_score_pct: float  # strong threshold used for remaining gaps
    significant_change_pct: float
    topics: list[TopicImprovement]  # ordered by topic name
    summary: ImprovementSummary


@dataclass(frozen=True)
class StudyInterval:
    """Study minutes between two consecutive attempts of a topic."""

    topic_id: uuid.UUID
    start: datetime
    end: datetime
    study_minutes: int
    score_change_pct: float


@dataclass(frozen=True)
class TopicStudyStats:
    topic_id: uuid.UUID
    topic_name: Optional[str]
    study_minutes: int
    activities_completed: int
    minutes_by_activity_type: dict[str, int]
    attempts: int
    score_change_pct: Optional[float]  # latest - first attempt in range
    intervals: int
    study_minutes_in_intervals: int


@dataclass(frozen=True)
class StudyTimeCorrelation:
    """Result of ``get_study_time_correlation`` (Req 8.5)."""

    user_id: uuid.UUID
    generated_at: datetime
    tracking_enabled: bool  # the user has completed study activities
    total_study_minutes: int
    activities_completed: int
    untimed_activities: int  # completed without a duration
    topics: list[TopicStudyStats]  # ordered by topic name
    intervals: list[StudyInterval]
    correlation: Optional[float]  # Pearson r, None when not computable
    direction: str  # CORRELATION_*; "none" when not computable
    strength: Optional[str]  # STRENGTH_*; None when not computable
    average_change_with_study: Optional[float]
    average_change_without_study: Optional[float]
    intervals_with_study: int
    intervals_without_study: int


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _aware(value: Optional[datetime]) -> Optional[datetime]:
    """Naive datetimes (SQLite, user input) are UTC."""
    if value is None:
        return None
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


def _round(value: float) -> float:
    return round(value, 4)


def _mean(values: Sequence[float]) -> Optional[float]:
    return _round(sum(values) / len(values)) if values else None


def pearson_correlation(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    """Pearson r of two equally long series; None for fewer than two pairs or
    zero variance in either series."""
    if len(xs) != len(ys):
        raise ValueError("Series must have the same length")
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= _EPS or syy <= _EPS:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))


def classify_change(
    change_pct: Optional[float],
    attempts: int,
    config: DashboardConfig = DEFAULT_DASHBOARD_CONFIG,
) -> str:
    """Significance of a baseline-to-current change (Req 8.4)."""
    if change_pct is None or attempts < 2:
        return SIGNIFICANCE_INSUFFICIENT_DATA
    if change_pct >= config.significant_change_pct - _EPS:
        return SIGNIFICANT_IMPROVEMENT
    if change_pct <= -config.significant_change_pct + _EPS:
        return SIGNIFICANT_DECLINE
    return NO_SIGNIFICANT_CHANGE


def _remaining_gap(score_pct: float, perf: PerformanceConfig) -> float:
    return _round(max(0.0, perf.strong_min_pct - score_pct))


def _overall_points(records: Iterable[AnswerRecord]) -> list[AttemptScorePoint]:
    """One point per attempt: mean score of all its answers, oldest first."""
    per_attempt: dict[uuid.UUID, list[AnswerRecord]] = defaultdict(list)
    for r in records:
        per_attempt[r.attempt_id].append(r)
    points = [
        AttemptScorePoint(
            attempt_id=attempt_id,
            at=rs[0].attempt_at,
            score_pct=_round(sum(r.score for r in rs) / len(rs) * 100.0),
            answered=len(rs),
        )
        for attempt_id, rs in per_attempt.items()
    ]
    points.sort(key=lambda p: (p.at, str(p.attempt_id)))
    return points


def _strength(r: float, config: DashboardConfig) -> tuple[str, Optional[str]]:
    magnitude = abs(r)
    if magnitude < config.negligible_correlation_max:
        return CORRELATION_NONE, STRENGTH_WEAK
    direction = CORRELATION_POSITIVE if r > 0 else CORRELATION_NEGATIVE
    if magnitude < config.weak_correlation_max:
        return direction, STRENGTH_WEAK
    if magnitude < config.moderate_correlation_max:
        return direction, STRENGTH_MODERATE
    return direction, STRENGTH_STRONG


@dataclass(frozen=True)
class _StudyRow:
    topic_id: uuid.UUID
    topic_name: Optional[str]
    activity_type: str
    completed_at: datetime
    minutes: Optional[int]


# --------------------------------------------------------------------------- #
# Service
# --------------------------------------------------------------------------- #


class DashboardService:
    """Dashboard queries for one request-scoped ``AsyncSession``."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        config: DashboardConfig = DEFAULT_DASHBOARD_CONFIG,
        performance_config: PerformanceConfig = DEFAULT_CONFIG,
        now: Optional[Callable[[], datetime]] = None,
    ) -> None:
        self._session = session
        self._config = config
        self._perf = performance_config
        self._now = now or _utcnow

    # Req 8.1 ---------------------------------------------------------------

    async def get_performance_over_time(
        self, user_id: IdLike, filters: DashboardFilters = DashboardFilters()
    ) -> PerformanceOverTime:
        """Per-topic and overall score series with trends."""
        uid = _parse_id(user_id)
        records, names = await self._load(uid, filters)
        series = build_attempt_series(records)
        performances = aggregate_topic_scores(records, self._perf, topic_names=names)
        topics = [
            TopicTimeSeries(
                topic_id=tid,
                topic_name=performances[tid].topic_name,
                points=points,
                trend=analyze_trend(points, self._perf, tid),
                level=performances[tid].level,
                score_pct=performances[tid].score_pct,
            )
            for tid, points in series.items()
        ]
        topics.sort(key=_name_key)
        overall = _overall_points(records)
        return PerformanceOverTime(
            user_id=uid,
            generated_at=self._now(),
            has_data=bool(records),
            attempts=len(overall),
            topics=topics,
            overall_points=overall,
            overall_trend=analyze_trend(overall, self._perf),
        )

    # Req 8.3 ---------------------------------------------------------------

    async def get_topic_distribution(
        self, user_id: IdLike, filters: DashboardFilters = DashboardFilters()
    ) -> TopicDistribution:
        """Weak / medium / strong topic counts, shares and members.

        With ``filters.topic_ids`` every owned requested topic is listed;
        topics without answers are ``insufficient_data``.
        """
        uid = _parse_id(user_id)
        records, names = await self._load(uid, filters)
        wanted = list(names) if filters.topic_ids is not None else None
        performances = aggregate_topic_scores(
            records, self._perf, topic_ids=wanted, topic_names=names)
        levels = summarize_levels(performances)
        total = len(performances)
        counts = {level: len(levels[level]) for level in TopicLevel}
        percentages = {
            level: _round(counts[level] * 100.0 / total) if total else 0.0
            for level in TopicLevel
        }
        by_level = {
            level: [self._topic_summary(performances[tid]) for tid in levels[level]]
            for level in TopicLevel
        }
        overall = (_round(sum(r.score for r in records) / len(records) * 100.0)
                   if records else None)
        return TopicDistribution(
            user_id=uid,
            generated_at=self._now(),
            has_data=bool(records),
            total_topics=total,
            counts=counts,
            percentages=percentages,
            topics_by_level=by_level,
            overall_score_pct=overall,
            total_answered=len(records),
        )

    # Req 8.2, 8.4, 8.6 -------------------------------------------------------

    async def get_improvement_metrics(
        self, user_id: IdLike, filters: DashboardFilters = DashboardFilters()
    ) -> ImprovementMetrics:
        """Improvement rates, remaining gaps and change flags per topic."""
        uid = _parse_id(user_id)
        records, names = await self._load(uid, filters)
        now = self._now()
        series = build_attempt_series(records)
        performances = aggregate_topic_scores(records, self._perf, topic_names=names)
        topics = [
            self._topic_improvement(tid, performances[tid].topic_name, points, now)
            for tid, points in series.items()
        ]
        topics.sort(key=_name_key)
        overall = _overall_points(records)
        return ImprovementMetrics(
            user_id=uid,
            generated_at=now,
            has_data=bool(records),
            target_score_pct=self._perf.strong_min_pct,
            significant_change_pct=self._config.significant_change_pct,
            topics=topics,
            summary=self._improvement_summary(topics, overall),
        )

    # Req 8.5 ---------------------------------------------------------------

    async def get_study_time_correlation(
        self, user_id: IdLike, filters: DashboardFilters = DashboardFilters()
    ) -> StudyTimeCorrelation:
        """Study time per topic and its correlation with score changes."""
        uid = _parse_id(user_id)
        records, names = await self._load(uid, filters)
        rows = await self._load_study(uid, filters, names)
        series = build_attempt_series(records)

        by_topic: dict[uuid.UUID, list[_StudyRow]] = defaultdict(list)
        for row in rows:
            by_topic[row.topic_id].append(row)

        intervals: list[StudyInterval] = []
        for tid, points in series.items():
            acts = by_topic.get(tid, [])
            for prev, cur in zip(points, points[1:]):
                minutes = sum(a.minutes or 0 for a in acts
                              if prev.at < a.completed_at <= cur.at)
                intervals.append(StudyInterval(
                    topic_id=tid, start=prev.at, end=cur.at, study_minutes=minutes,
                    score_change_pct=_round(cur.score_pct - prev.score_pct)))

        topic_names = dict(names)
        for row in rows:
            if row.topic_name:
                topic_names.setdefault(row.topic_id, row.topic_name)
        for r in records:
            if r.topic_name:
                topic_names.setdefault(r.topic_id, r.topic_name)

        stats = []
        for tid in sorted(set(by_topic) | set(series), key=str):
            acts = by_topic.get(tid, [])
            points = series.get(tid, [])
            mine = [i for i in intervals if i.topic_id == tid]
            by_type: dict[str, int] = defaultdict(int)
            for a in acts:
                by_type[a.activity_type] += a.minutes or 0
            stats.append(TopicStudyStats(
                topic_id=tid,
                topic_name=topic_names.get(tid),
                study_minutes=sum(a.minutes or 0 for a in acts),
                activities_completed=len(acts),
                minutes_by_activity_type=dict(sorted(by_type.items())),
                attempts=len(points),
                score_change_pct=(_round(points[-1].score_pct - points[0].score_pct)
                                  if len(points) >= 2 else None),
                intervals=len(mine),
                study_minutes_in_intervals=sum(i.study_minutes for i in mine),
            ))
        stats.sort(key=_name_key)

        correlation: Optional[float] = None
        direction, strength = CORRELATION_NONE, None
        if len(intervals) >= self._config.min_correlation_intervals:
            r = pearson_correlation([float(i.study_minutes) for i in intervals],
                                    [i.score_change_pct for i in intervals])
            if r is not None:
                correlation = _round(r)
                direction, strength = _strength(r, self._config)
        with_study = [i.score_change_pct for i in intervals if i.study_minutes > 0]
        without = [i.score_change_pct for i in intervals if i.study_minutes <= 0]
        return StudyTimeCorrelation(
            user_id=uid,
            generated_at=self._now(),
            tracking_enabled=bool(rows),
            total_study_minutes=sum(r.minutes or 0 for r in rows),
            activities_completed=len(rows),
            untimed_activities=sum(1 for r in rows if r.minutes is None),
            topics=stats,
            intervals=intervals,
            correlation=correlation,
            direction=direction,
            strength=strength,
            average_change_with_study=_mean(with_study),
            average_change_without_study=_mean(without),
            intervals_with_study=len(with_study),
            intervals_without_study=len(without),
        )

    # Internals -------------------------------------------------------------

    def _topic_summary(self, perf: TopicPerformance) -> TopicSummary:
        return TopicSummary(
            topic_id=perf.topic_id,
            topic_name=perf.topic_name,
            score_pct=perf.score_pct,
            answered=perf.answered,
            level=perf.level,
            low_confidence=perf.low_confidence,
            remaining_gap_pct=_remaining_gap(perf.score_pct, self._perf)
            if perf.level is not TopicLevel.INSUFFICIENT_DATA else 0.0,
        )

    def _topic_improvement(
        self,
        topic_id: uuid.UUID,
        name: Optional[str],
        points: list[AttemptScorePoint],
        now: datetime,
    ) -> TopicImprovement:
        trend = analyze_trend(points, self._perf, topic_id)
        n = len(points)
        baseline = points[0].score_pct if points else None
        current = points[-1].score_pct if points else None
        change = _round(current - baseline) if n >= 2 else None
        rate_week = None
        if change is not None and trend.span_days is not None and trend.span_days >= 1.0:
            rate_week = _round(change / trend.span_days * 7.0)
        base_level = classify_score(baseline, self._perf) if baseline is not None else None
        cur_level = classify_score(current, self._perf) if current is not None else None
        level_change = None
        if base_level is not None and cur_level is not None and n >= 2:
            diff = _LEVEL_ORDER[cur_level] - _LEVEL_ORDER[base_level]
            level_change = LEVEL_UP if diff > 0 else LEVEL_DOWN if diff < 0 else LEVEL_SAME
        last_at = points[-1].at if points else None
        return TopicImprovement(
            topic_id=topic_id,
            topic_name=name,
            attempts=n,
            baseline_score_pct=baseline,
            current_score_pct=current,
            change_pct=change,
            rate_per_attempt=trend.slope if n >= self._perf.trend_min_points else None,
            rate_per_week=rate_week,
            direction=trend.direction,
            baseline_level=base_level,
            current_level=cur_level,
            level_change=level_change,
            remaining_gap_pct=_remaining_gap(current, self._perf)
            if current is not None else None,
            significance=classify_change(change, n, self._config),
            needs_attention=cur_level is TopicLevel.WEAK
            and trend.direction is not TrendDirection.IMPROVING,
            stagnant=n >= self._config.min_stagnant_attempts
            and trend.direction is TrendDirection.STABLE
            and cur_level is not TopicLevel.STRONG,
            last_attempt_at=last_at,
            days_since_last_attempt=_round(max(0.0, (now - last_at).total_seconds()) / 86400.0)
            if last_at is not None else None,
        )

    def _improvement_summary(
        self, topics: list[TopicImprovement], overall: list[AttemptScorePoint]
    ) -> ImprovementSummary:
        changes = [(t, t.change_pct) for t in topics if t.change_pct is not None]
        gaps = [t.remaining_gap_pct for t in topics if t.remaining_gap_pct is not None]
        gains = [(c, str(t.topic_id), t) for t, c in changes if c > 0]
        losses = [(c, str(t.topic_id), t) for t, c in changes if c < 0]
        best = max(gains, key=lambda g: (g[0], g[1]))[2] if gains else None
        worst = min(losses, key=lambda g: (g[0], g[1]))[2] if losses else None
        o_base = overall[0].score_pct if overall else None
        o_cur = overall[-1].score_pct if overall else None
        return ImprovementSummary(
            tracked_topics=len(changes),
            significant_improvements=sum(
                1 for t in topics if t.significance == SIGNIFICANT_IMPROVEMENT),
            significant_declines=sum(
                1 for t in topics if t.significance == SIGNIFICANT_DECLINE),
            average_change_pct=_mean([c for _, c in changes]),
            average_remaining_gap_pct=_mean(gaps),
            overall_baseline_pct=o_base,
            overall_current_pct=o_cur,
            overall_change_pct=_round(o_cur - o_base) if len(overall) >= 2 else None,
            most_improved_topic_id=best.topic_id if best else None,
            most_declined_topic_id=worst.topic_id if worst else None,
        )

    async def _load(
        self, user_id: uuid.UUID, filters: DashboardFilters
    ) -> tuple[list[AnswerRecord], dict[uuid.UUID, str]]:
        """Evaluated answers (UTC-aware times) and topic names.

        Without ``filters.topic_ids`` the names dict is empty (names come
        from the records). With them it holds the owned requested topics;
        if there are none the records are empty.
        """
        topic_ids = _parse_ids(filters.topic_ids)
        since, until = _parse_range(filters.since, filters.until)

        async def run() -> tuple[list[AnswerRecord], dict[uuid.UUID, str]]:
            names: dict[uuid.UUID, str] = {}
            owned: Optional[list[uuid.UUID]] = None
            if topic_ids is not None:
                if not topic_ids:
                    return [], names
                rows = await self._session.execute(
                    select(Topic.id, Topic.name).where(
                        Topic.id.in_(topic_ids), Topic.user_id == user_id))
                found = {r.id: r.name for r in rows}
                owned = [tid for tid in topic_ids if tid in found]
                names = {tid: found[tid] for tid in owned}  # request order
                if not owned:
                    return [], names
            records = await fetch_topic_answer_records(
                self._session, user_id, topic_ids=owned, since=since, until=until,
                completed_only=filters.completed_only)
            return [
                replace(r, attempt_at=_aware(r.attempt_at),  # type: ignore[arg-type]
                        answered_at=_aware(r.answered_at))
                for r in records
            ], names

        return await self._guard(run)

    async def _load_study(
        self,
        user_id: uuid.UUID,
        filters: DashboardFilters,
        names: dict[uuid.UUID, str],
    ) -> list[_StudyRow]:
        topic_ids = _parse_ids(filters.topic_ids)
        since, until = _parse_range(filters.since, filters.until)
        if topic_ids is not None:
            topic_ids = [tid for tid in topic_ids if tid in names]
            if not topic_ids:
                return []

        async def run() -> list[_StudyRow]:
            stmt = (
                select(StudyActivity.topic_id, StudyActivity.activity_type,
                       StudyActivity.completed_at, StudyActivity.duration_minutes,
                       Topic.name)
                .join(Topic, StudyActivity.topic_id == Topic.id)
                .where(StudyActivity.user_id == user_id, Topic.user_id == user_id,
                       StudyActivity.completed_at.is_not(None))
                .order_by(StudyActivity.completed_at, StudyActivity.id)
            )
            if topic_ids is not None:
                stmt = stmt.where(StudyActivity.topic_id.in_(topic_ids))
            if since is not None:
                stmt = stmt.where(StudyActivity.completed_at >= since)
            if until is not None:
                stmt = stmt.where(StudyActivity.completed_at <= until)
            result = await self._session.execute(stmt)
            return [
                _StudyRow(
                    topic_id=row.topic_id,
                    topic_name=row.name,
                    activity_type=getattr(row.activity_type, "value", row.activity_type),
                    completed_at=_aware(row.completed_at),  # type: ignore[arg-type]
                    minutes=row.duration_minutes,
                )
                for row in result.all()
            ]

        return await self._guard(run)

    @staticmethod
    async def _guard(fn: Callable[[], Awaitable[Any]]) -> Any:
        try:
            return await fn()
        except DashboardServiceError:
            raise
        except Exception:
            logger.exception("Dashboard query failed")
            raise DashboardUnavailableError(MSG_INTERNAL, retryable=True) from None


# --------------------------------------------------------------------------- #
# Parsing and wiring
# --------------------------------------------------------------------------- #


def _name_key(item: Any) -> tuple[str, str]:
    return ((item.topic_name or "").lower(), str(item.topic_id))


def _parse_id(value: IdLike) -> uuid.UUID:
    try:
        return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))
    except (ValueError, AttributeError, TypeError):
        raise DashboardValidationError(MSG_INVALID_REQUEST) from None


def _parse_ids(values: Optional[Iterable[IdLike]]) -> Optional[list[uuid.UUID]]:
    if values is None:
        return None
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise DashboardValidationError(MSG_INVALID_REQUEST)
    return list(dict.fromkeys(_parse_id(v) for v in values))


def _parse_range(
    since: Optional[datetime], until: Optional[datetime]
) -> tuple[Optional[datetime], Optional[datetime]]:
    for value in (since, until):
        if value is not None and not isinstance(value, datetime):
            raise DashboardValidationError(MSG_INVALID_REQUEST)
    # Normalise to UTC: databases that ignore the offset (SQLite) would
    # otherwise compare the local wall-clock time.
    start, end = _aware(since), _aware(until)
    start = start.astimezone(timezone.utc) if start is not None else None
    end = end.astimezone(timezone.utc) if end is not None else None
    if start is not None and end is not None and start > end:
        raise DashboardValidationError(MSG_INVALID_REQUEST)
    return start, end


async def get_dashboard_service(
    session: AsyncSession = Depends(get_db_session),
) -> DashboardService:
    """FastAPI dependency: a ``DashboardService`` on the request's session."""
    return DashboardService(session)

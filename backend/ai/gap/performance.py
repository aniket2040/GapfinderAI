"""Topic performance aggregation, classification and trends (task 15.1).

Requirements 5.1 (topic scores), 5.2 (trends), 5.3 (classification) and
11.3 (evidence for classifications).

Pure helpers do the math; ``fetch_topic_answer_records`` and
``calculate_topic_scores`` read the database through an ``AsyncSession``.

Definitions
-----------
Counted answers
    An answer counts once it is evaluated: ``evaluation_score`` is not NULL
    and ``metadata["evaluation_status"]`` is not ``"failed"``. Pending answers
    (no score) are skipped. Answers from every attempt status count by
    default (an abandoned or in-progress attempt still produced evaluated
    results); ``completed_only=True`` restricts to completed attempts. Each
    answer is one outcome, so a question answered in two attempts counts
    twice. Only rows owned by the user are read (attempt and question
    ``user_id``).

Topic score (primary)
    ``score_pct = mean(evaluation_score) * 100`` over counted answers,
    rounded to 4 decimals. ``weighted_score_pct`` is a secondary,
    difficulty-weighted mean (easy 1.0, medium 1.5, hard 2.0 by default);
    classification always uses ``score_pct``.

Classification (Req 5.3)
    On the percentage scale: ``weak`` if ``pct <= 40``, ``strong`` if
    ``pct >= 71``, otherwise ``medium``. Medium is therefore the open
    interval (40, 71), so 40.5 and 70.5 are medium. A tolerance of 1e-9
    absorbs float noise at the boundaries. A topic with fewer than
    ``min_answers`` counted answers (default 1) is ``insufficient_data``.
    A classified topic with fewer than ``confident_answers`` (default 3)
    answers has ``low_confidence=True``.

Answer outcome counts
    ``correct``: full credit (score 1.0); ``incorrect``: score 0.0;
    ``partial``: anything in between.

Trends (Req 5.2)
    One point per attempt that has counted answers for the topic: the
    topic's mean score (percent) in that attempt. Points are ordered by
    attempt time (``completed_at``, falling back to ``started_at``) and the
    x axis is the attempt index 0..n-1, so ``slope`` is percentage points
    per attempt. The index is used instead of calendar days because several
    attempts on the same day would otherwise share an x value; elapsed days
    are reported separately (``span_days``). Direction is ``improving`` if
    ``slope >= +2`` and ``r_squared >= 0.5``, ``declining`` if
    ``slope <= -2`` and ``r_squared >= 0.5``, else ``stable``. Fewer than
    2 points gives ``insufficient_data``. Thresholds live in
    ``PerformanceConfig``.
"""

from __future__ import annotations

import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Iterable, Mapping, Optional, Sequence

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.quiz import Answer, AttemptStatus, Question, QuizAttempt
from backend.models.topic import Topic

_EPS = 1e-9

# Same key/value the evaluation workflow writes into ``Answer.metadata_``.
_META_EVALUATION_STATUS = "evaluation_status"
_EVALUATION_FAILED = "failed"


class TopicLevel(str, Enum):
    """Topic classification; the first three match ``PerformanceLevel``."""

    WEAK = "weak"
    MEDIUM = "medium"
    STRONG = "strong"
    INSUFFICIENT_DATA = "insufficient_data"


class TrendDirection(str, Enum):
    IMPROVING = "improving"
    DECLINING = "declining"
    STABLE = "stable"
    INSUFFICIENT_DATA = "insufficient_data"


DEFAULT_DIFFICULTY_WEIGHTS: Mapping[str, float] = {"easy": 1.0, "medium": 1.5, "hard": 2.0}


@dataclass(frozen=True)
class PerformanceConfig:
    """Thresholds for classification, confidence, evidence and trends."""

    weak_max_pct: float = 40.0
    strong_min_pct: float = 71.0
    min_answers: int = 1
    confident_answers: int = 3
    max_evidence: int = 10
    difficulty_weights: Mapping[str, float] = field(
        default_factory=lambda: dict(DEFAULT_DIFFICULTY_WEIGHTS)
    )
    trend_min_points: int = 2
    trend_slope_threshold: float = 2.0  # percentage points per attempt
    trend_min_r_squared: float = 0.5
    recent_scores: int = 5

    def __post_init__(self) -> None:
        if not 0 <= self.weak_max_pct < self.strong_min_pct <= 100:
            raise ValueError("Require 0 <= weak_max_pct < strong_min_pct <= 100")
        if self.min_answers < 1 or self.confident_answers < 1:
            raise ValueError("min_answers and confident_answers must be >= 1")
        if self.trend_min_points < 2:
            raise ValueError("trend_min_points must be >= 2")
        if self.trend_slope_threshold < 0 or not 0 <= self.trend_min_r_squared <= 1:
            raise ValueError("Invalid trend thresholds")


DEFAULT_CONFIG = PerformanceConfig()


# --------------------------------------------------------------------------- #
# Data types
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class AnswerRecord:
    """One evaluated answer joined with its question, topic and attempt."""

    answer_id: uuid.UUID
    question_id: uuid.UUID
    attempt_id: uuid.UUID
    topic_id: uuid.UUID
    score: float  # evaluation_score in [0, 1]
    question_type: str
    difficulty: str
    attempt_at: datetime  # attempt completed_at, else started_at
    answered_at: Optional[datetime] = None  # evaluated_at, else submitted_at
    topic_name: Optional[str] = None


@dataclass(frozen=True)
class EvidenceItem:
    """A quiz result supporting a topic classification (Req 11.3)."""

    answer_id: uuid.UUID
    question_id: uuid.UUID
    attempt_id: uuid.UUID
    score: float
    question_type: str
    difficulty: str
    answered_at: Optional[datetime]


@dataclass(frozen=True)
class BreakdownStats:
    answered: int
    score_pct: float


@dataclass(frozen=True)
class TopicPerformance:
    topic_id: uuid.UUID
    topic_name: Optional[str]
    answered: int
    total_score: float  # sum of evaluation scores
    score_pct: float  # primary score: mean(score) * 100
    weighted_score_pct: Optional[float]  # difficulty-weighted mean * 100
    level: TopicLevel
    low_confidence: bool
    correct: int
    partial: int
    incorrect: int
    by_question_type: dict[str, BreakdownStats]
    by_difficulty: dict[str, BreakdownStats]
    attempts: int  # distinct attempts with answers for this topic
    last_attempted_at: Optional[datetime]
    evidence: list[EvidenceItem]  # most recent first, capped
    explanation: str


@dataclass(frozen=True)
class RegressionResult:
    slope: float
    intercept: float
    r_squared: float
    n: int


@dataclass(frozen=True)
class AttemptScorePoint:
    """Topic score within one attempt."""

    attempt_id: uuid.UUID
    at: datetime
    score_pct: float
    answered: int


@dataclass(frozen=True)
class PerformanceTrend:
    topic_id: Optional[uuid.UUID]
    direction: TrendDirection
    n_points: int
    slope: float = 0.0  # percentage points per attempt
    intercept: float = 0.0
    r_squared: float = 0.0
    first_score: Optional[float] = None
    last_score: Optional[float] = None
    change: Optional[float] = None  # last - first, percentage points
    span_days: Optional[float] = None
    recent_scores: list[float] = field(default_factory=list)
    points: list[AttemptScorePoint] = field(default_factory=list)


@dataclass(frozen=True)
class TopicScoreSummary:
    performances: dict[uuid.UUID, TopicPerformance]
    trends: dict[uuid.UUID, PerformanceTrend]
    weak_topic_ids: list[uuid.UUID]
    medium_topic_ids: list[uuid.UUID]
    strong_topic_ids: list[uuid.UUID]
    insufficient_topic_ids: list[uuid.UUID]


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #


def classify_score(
    score_pct: float,
    config: PerformanceConfig = DEFAULT_CONFIG,
) -> TopicLevel:
    """weak if pct <= 40, strong if pct >= 71, else medium (Req 5.3)."""
    if score_pct <= config.weak_max_pct + _EPS:
        return TopicLevel.WEAK
    if score_pct >= config.strong_min_pct - _EPS:
        return TopicLevel.STRONG
    return TopicLevel.MEDIUM


def classify_topic(
    score_pct: Optional[float],
    answered: int,
    config: PerformanceConfig = DEFAULT_CONFIG,
) -> TopicLevel:
    if score_pct is None or answered < config.min_answers:
        return TopicLevel.INSUFFICIENT_DATA
    return classify_score(score_pct, config)


def _pct(mean_fraction: float) -> float:
    return round(mean_fraction * 100.0, 4)


def _outcome(score: float) -> str:
    if score >= 1.0 - _EPS:
        return "correct"
    if score <= _EPS:
        return "incorrect"
    return "partial"


def _breakdown(records: Sequence[AnswerRecord], key: str) -> dict[str, BreakdownStats]:
    groups: dict[str, list[float]] = defaultdict(list)
    for r in records:
        groups[getattr(r, key)].append(r.score)
    return {
        k: BreakdownStats(answered=len(v), score_pct=_pct(sum(v) / len(v)))
        for k, v in sorted(groups.items())
    }


def _explain(level: TopicLevel, score_pct: Optional[float], answered: int,
             config: PerformanceConfig) -> str:
    if level is TopicLevel.INSUFFICIENT_DATA:
        return (f"Only {answered} evaluated answer(s); at least {config.min_answers} "
                "needed to classify this topic.")
    rule = {
        TopicLevel.WEAK: f"<= {config.weak_max_pct:g}%",
        TopicLevel.MEDIUM: f"between {config.weak_max_pct:g}% and {config.strong_min_pct:g}%",
        TopicLevel.STRONG: f">= {config.strong_min_pct:g}%",
    }[level]
    text = (f"Average score {score_pct:g}% across {answered} evaluated answer(s) "
            f"is {rule}, so the topic is {level.value}.")
    if answered < config.confident_answers:
        text += " Low confidence: few answers."
    return text


def _sort_time(r: AnswerRecord) -> datetime:
    return r.answered_at or r.attempt_at


def summarize_topic(
    topic_id: uuid.UUID,
    records: Sequence[AnswerRecord],
    config: PerformanceConfig = DEFAULT_CONFIG,
    topic_name: Optional[str] = None,
) -> TopicPerformance:
    """Aggregate one topic's answer records (may be empty)."""
    n = len(records)
    total = sum(r.score for r in records)
    score_pct = _pct(total / n) if n else None
    weighted = None
    if n:
        weights = [config.difficulty_weights.get(r.difficulty, 1.0) for r in records]
        weight_sum = sum(weights)
        if weight_sum > 0:
            weighted = _pct(sum(w * r.score for w, r in zip(weights, records)) / weight_sum)
    level = classify_topic(score_pct, n, config)
    outcomes = defaultdict(int)
    for r in records:
        outcomes[_outcome(r.score)] += 1
    recent = sorted(records, key=_sort_time, reverse=True)
    name = topic_name or next((r.topic_name for r in records if r.topic_name), None)
    return TopicPerformance(
        topic_id=topic_id,
        topic_name=name,
        answered=n,
        total_score=round(total, 6),
        score_pct=score_pct if score_pct is not None else 0.0,
        weighted_score_pct=weighted,
        level=level,
        low_confidence=level is not TopicLevel.INSUFFICIENT_DATA
        and n < config.confident_answers,
        correct=outcomes["correct"],
        partial=outcomes["partial"],
        incorrect=outcomes["incorrect"],
        by_question_type=_breakdown(records, "question_type"),
        by_difficulty=_breakdown(records, "difficulty"),
        attempts=len({r.attempt_id for r in records}),
        last_attempted_at=_sort_time(recent[0]) if recent else None,
        evidence=[
            EvidenceItem(
                answer_id=r.answer_id, question_id=r.question_id, attempt_id=r.attempt_id,
                score=r.score, question_type=r.question_type, difficulty=r.difficulty,
                answered_at=r.answered_at,
            )
            for r in recent[: config.max_evidence]
        ],
        explanation=_explain(level, score_pct, n, config),
    )


def _group_by_topic(records: Iterable[AnswerRecord]) -> dict[uuid.UUID, list[AnswerRecord]]:
    groups: dict[uuid.UUID, list[AnswerRecord]] = defaultdict(list)
    for r in records:
        groups[r.topic_id].append(r)
    return groups


def aggregate_topic_scores(
    records: Iterable[AnswerRecord],
    config: PerformanceConfig = DEFAULT_CONFIG,
    topic_ids: Optional[Iterable[uuid.UUID]] = None,
    topic_names: Optional[Mapping[uuid.UUID, str]] = None,
) -> dict[uuid.UUID, TopicPerformance]:
    """Per-topic performance. Requested ``topic_ids`` without answers are
    included as ``insufficient_data``; with ``topic_ids`` set, other topics
    are dropped."""
    groups = _group_by_topic(records)
    wanted = list(dict.fromkeys(topic_ids)) if topic_ids is not None else list(groups)
    names = topic_names or {}
    return {
        tid: summarize_topic(tid, groups.get(tid, []), config, names.get(tid))
        for tid in wanted
    }


def linear_regression(points: Sequence[tuple[float, float]]) -> RegressionResult:
    """Ordinary least squares fit of y = slope * x + intercept.

    n == 0: all zeros. n == 1 or zero x variance: slope 0, intercept mean(y),
    r_squared 0. Zero y variance with x variance: slope 0, r_squared 1
    (the flat line fits exactly).
    """
    n = len(points)
    if n == 0:
        return RegressionResult(0.0, 0.0, 0.0, 0)
    mean_x = sum(x for x, _ in points) / n
    mean_y = sum(y for _, y in points) / n
    sxx = sum((x - mean_x) ** 2 for x, _ in points)
    if n < 2 or sxx <= _EPS:
        return RegressionResult(0.0, mean_y, 0.0, n)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in points)
    slope = sxy / sxx
    intercept = mean_y - slope * mean_x
    ss_tot = sum((y - mean_y) ** 2 for _, y in points)
    if ss_tot <= _EPS:
        return RegressionResult(0.0, mean_y, 1.0, n)
    ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in points)
    r_squared = max(0.0, min(1.0, 1.0 - ss_res / ss_tot))
    return RegressionResult(slope, intercept, r_squared, n)


def build_attempt_series(
    records: Iterable[AnswerRecord],
) -> dict[uuid.UUID, list[AttemptScorePoint]]:
    """Per topic: one point per attempt (mean topic score in that attempt),
    ordered by attempt time then attempt id."""
    per: dict[uuid.UUID, dict[uuid.UUID, list[AnswerRecord]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in records:
        per[r.topic_id][r.attempt_id].append(r)
    series: dict[uuid.UUID, list[AttemptScorePoint]] = {}
    for topic_id, attempts in per.items():
        points = [
            AttemptScorePoint(
                attempt_id=attempt_id,
                at=rs[0].attempt_at,
                score_pct=_pct(sum(r.score for r in rs) / len(rs)),
                answered=len(rs),
            )
            for attempt_id, rs in attempts.items()
        ]
        points.sort(key=lambda p: (p.at, str(p.attempt_id)))
        series[topic_id] = points
    return series


def analyze_trend(
    points: Sequence[AttemptScorePoint],
    config: PerformanceConfig = DEFAULT_CONFIG,
    topic_id: Optional[uuid.UUID] = None,
) -> PerformanceTrend:
    """Trend over time-ordered attempt points (x = attempt index)."""
    ordered = sorted(points, key=lambda p: (p.at, str(p.attempt_id)))
    n = len(ordered)
    scores = [p.score_pct for p in ordered]
    recent = scores[-config.recent_scores:] if config.recent_scores > 0 else []
    if n < config.trend_min_points:
        return PerformanceTrend(
            topic_id=topic_id, direction=TrendDirection.INSUFFICIENT_DATA, n_points=n,
            first_score=scores[0] if scores else None,
            last_score=scores[-1] if scores else None,
            recent_scores=recent, points=list(ordered),
        )
    fit = linear_regression([(float(i), s) for i, s in enumerate(scores)])
    if fit.r_squared >= config.trend_min_r_squared - _EPS:
        if fit.slope >= config.trend_slope_threshold - _EPS:
            direction = TrendDirection.IMPROVING
        elif fit.slope <= -config.trend_slope_threshold + _EPS:
            direction = TrendDirection.DECLINING
        else:
            direction = TrendDirection.STABLE
    else:
        direction = TrendDirection.STABLE
    span = (ordered[-1].at - ordered[0].at).total_seconds() / 86400.0
    return PerformanceTrend(
        topic_id=topic_id,
        direction=direction,
        n_points=n,
        slope=round(fit.slope, 6),
        intercept=round(fit.intercept, 6),
        r_squared=round(fit.r_squared, 6),
        first_score=scores[0],
        last_score=scores[-1],
        change=round(scores[-1] - scores[0], 4),
        span_days=round(span, 4),
        recent_scores=recent,
        points=list(ordered),
    )


def analyze_trends(
    records: Iterable[AnswerRecord],
    config: PerformanceConfig = DEFAULT_CONFIG,
    topic_ids: Optional[Iterable[uuid.UUID]] = None,
) -> dict[uuid.UUID, PerformanceTrend]:
    series = build_attempt_series(records)
    wanted = list(dict.fromkeys(topic_ids)) if topic_ids is not None else list(series)
    return {tid: analyze_trend(series.get(tid, []), config, tid) for tid in wanted}


def summarize_levels(
    performances: Mapping[uuid.UUID, TopicPerformance],
) -> dict[TopicLevel, list[uuid.UUID]]:
    """Topic IDs per level, each list ordered by ascending score."""
    out: dict[TopicLevel, list[uuid.UUID]] = {level: [] for level in TopicLevel}
    for p in sorted(performances.values(), key=lambda p: (p.score_pct, str(p.topic_id))):
        out[p.level].append(p.topic_id)
    return out


# --------------------------------------------------------------------------- #
# Database access
# --------------------------------------------------------------------------- #


def _is_failed(metadata: Optional[Mapping[str, object]]) -> bool:
    return (metadata or {}).get(_META_EVALUATION_STATUS) == _EVALUATION_FAILED


def _value(enum_or_str: object) -> str:
    return getattr(enum_or_str, "value", enum_or_str)  # type: ignore[return-value]


#: Users per query in ``fetch_topic_answer_records_by_user`` (bind parameter limits).
USER_BATCH_SIZE = 500


def _answer_records_stmt(
    *,
    user_id: Optional[uuid.UUID] = None,
    user_ids: Optional[Sequence[uuid.UUID]] = None,
    topic_ids: Optional[Sequence[uuid.UUID]] = None,
    since: Optional[datetime] = None,
    until: Optional[datetime] = None,
    completed_only: bool = False,
):
    """Select of evaluated answers of one user (``user_id``) or several (``user_ids``).

    Only the user's own attempts and questions are read. The first selected
    column after the answer data is ``QuizAttempt.user_id`` so that rows of
    several users can be grouped.
    """
    attempt_at = func.coalesce(QuizAttempt.completed_at, QuizAttempt.started_at)
    stmt = (
        select(
            Answer.id, Answer.question_id, Answer.attempt_id, Answer.evaluation_score,
            Answer.evaluated_at, Answer.submitted_at, Answer.metadata_,
            Question.topic_id, Question.question_type, Question.difficulty,
            Topic.name, QuizAttempt.completed_at, QuizAttempt.started_at,
            QuizAttempt.user_id.label("owner_id"),
        )
        .join(QuizAttempt, Answer.attempt_id == QuizAttempt.id)
        .join(Question, Answer.question_id == Question.id)
        .join(Topic, Question.topic_id == Topic.id)
        .where(Answer.evaluation_score.is_not(None))
        .order_by(attempt_at, Answer.submitted_at, Answer.id)
    )
    if user_id is not None:
        stmt = stmt.where(QuizAttempt.user_id == user_id, Question.user_id == user_id)
    else:
        stmt = stmt.where(
            QuizAttempt.user_id.in_(list(user_ids or [])),
            Question.user_id == QuizAttempt.user_id,
        )
    if topic_ids is not None:
        stmt = stmt.where(Question.topic_id.in_(list(topic_ids)))
    if since is not None:
        stmt = stmt.where(attempt_at >= since)
    if until is not None:
        stmt = stmt.where(attempt_at <= until)
    if completed_only:
        stmt = stmt.where(QuizAttempt.status == AttemptStatus.COMPLETED)
    return stmt


def _answer_record(row) -> Optional[AnswerRecord]:
    """The record of a result row, or ``None`` for a failed evaluation."""
    if _is_failed(row.metadata_):
        return None
    return AnswerRecord(
        answer_id=row.id,
        question_id=row.question_id,
        attempt_id=row.attempt_id,
        topic_id=row.topic_id,
        score=min(1.0, max(0.0, float(row.evaluation_score))),
        question_type=_value(row.question_type),
        difficulty=_value(row.difficulty),
        attempt_at=row.completed_at or row.started_at,
        answered_at=row.evaluated_at or row.submitted_at,
        topic_name=row.name,
    )


async def fetch_topic_answer_records(
    session: AsyncSession,
    user_id: uuid.UUID,
    *,
    topic_ids: Optional[Iterable[uuid.UUID]] = None,
    since: Optional[datetime] = None,
    until: Optional[datetime] = None,
    completed_only: bool = False,
) -> list[AnswerRecord]:
    """Evaluated answers of ``user_id`` with topic and attempt data.

    ``since``/``until`` (inclusive) filter on the attempt time
    (``completed_at``, else ``started_at``). Results are ordered by attempt
    time, then submission time.
    """
    wanted = list(topic_ids) if topic_ids is not None else None
    if wanted is not None and not wanted:
        return []
    stmt = _answer_records_stmt(
        user_id=user_id, topic_ids=wanted, since=since, until=until,
        completed_only=completed_only,
    )
    records = (_answer_record(row) for row in (await session.execute(stmt)).all())
    return [r for r in records if r is not None]


async def fetch_topic_answer_records_by_user(
    session: AsyncSession,
    user_ids: Iterable[uuid.UUID],
    *,
    topic_ids: Optional[Iterable[uuid.UUID]] = None,
    since: Optional[datetime] = None,
    until: Optional[datetime] = None,
    completed_only: bool = False,
) -> dict[uuid.UUID, list[AnswerRecord]]:
    """``fetch_topic_answer_records`` for many users in a few queries.

    Replaces one query per user (N+1) with one query per ``USER_BATCH_SIZE``
    users. Every requested user is a key (users without answers map to an
    empty list); each list is ordered like the single-user result.
    """
    ids = list(dict.fromkeys(user_ids))
    result: dict[uuid.UUID, list[AnswerRecord]] = {uid: [] for uid in ids}
    wanted = list(topic_ids) if topic_ids is not None else None
    if not ids or (wanted is not None and not wanted):
        return result
    for start in range(0, len(ids), USER_BATCH_SIZE):
        stmt = _answer_records_stmt(
            user_ids=ids[start:start + USER_BATCH_SIZE], topic_ids=wanted,
            since=since, until=until, completed_only=completed_only,
        )
        for row in (await session.execute(stmt)).all():
            record = _answer_record(row)
            if record is not None:
                result[row.owner_id].append(record)
    return result


async def calculate_topic_scores(
    session: AsyncSession,
    user_id: uuid.UUID,
    *,
    topic_ids: Optional[Iterable[uuid.UUID]] = None,
    since: Optional[datetime] = None,
    until: Optional[datetime] = None,
    completed_only: bool = False,
    config: PerformanceConfig = DEFAULT_CONFIG,
) -> TopicScoreSummary:
    """Topic scores, classifications and trends for a user (Req 5.1-5.3).

    Without ``topic_ids`` only topics with evaluated answers are returned.
    With ``topic_ids`` every requested topic is returned; topics without
    answers are ``insufficient_data``.
    """
    wanted = list(dict.fromkeys(topic_ids)) if topic_ids is not None else None
    records = await fetch_topic_answer_records(
        session, user_id, topic_ids=wanted, since=since, until=until,
        completed_only=completed_only,
    )
    names: dict[uuid.UUID, str] = {}
    if wanted:
        rows = await session.execute(
            select(Topic.id, Topic.name).where(Topic.id.in_(wanted), Topic.user_id == user_id)
        )
        names = {r.id: r.name for r in rows}
    performances = aggregate_topic_scores(records, config, wanted, names)
    trends = analyze_trends(records, config, list(performances))
    levels = summarize_levels(performances)
    return TopicScoreSummary(
        performances=performances,
        trends=trends,
        weak_topic_ids=levels[TopicLevel.WEAK],
        medium_topic_ids=levels[TopicLevel.MEDIUM],
        strong_topic_ids=levels[TopicLevel.STRONG],
        insufficient_topic_ids=levels[TopicLevel.INSUFFICIENT_DATA],
    )

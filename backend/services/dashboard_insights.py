"""Actionable dashboard insights (task 21.2, Req 8.4, 8.6).

Pure and deterministic: ``build_insights`` turns the flags of
``ImprovementMetrics`` (and optionally the ``StudyTimeCorrelation``) of the
dashboard service into a ranked list of ``Insight`` objects. There is no
database access and no LLM; the same input always gives the same text.

Insight types
-------------
``no_data`` (info)
    No evaluated answers yet.
``needs_attention`` (high)
    The topic's current level is weak and its trend is not improving. If the
    topic is also stagnant (``evidence["stagnant"]``) no separate
    ``stagnant`` insight is added.
``significant_decline`` (high)
    The score fell by at least ``significant_change_pct`` points between the
    first and the latest attempt.
``level_down`` (medium)
    The level dropped (for example medium to weak) without a significant
    decline.
``stagnant`` (medium)
    At least three attempts, a stable trend and a level below strong.
``inactive`` (medium for weak topics, low otherwise)
    A weak or medium topic was not attempted for ``inactive_days`` days.
``almost_there`` (low)
    A medium topic is within ``close_gap_pct`` points of the strong
    threshold (remaining gap, Req 8.4).
``significant_improvement`` (info)
    The score rose by at least ``significant_change_pct`` points.
``level_up`` (info)
    The level rose without a significant improvement.
``overall_progress`` (info) / ``overall_decline`` (medium)
    The mean score over all attempts changed significantly.
``study_time_effective`` (info) / ``study_time_ineffective`` (low)
    Study time correlates positively / negatively with score changes
    (moderate or strong correlation only).

Ranking
-------
Insights are sorted by severity (high, medium, low, info), then by type
order, then by topic name. ``priority`` is the 1-based rank in that order.
Every insight carries ``evidence``: the numbers behind the message.
"""

import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

from backend.ai.gap.performance import TopicLevel, TrendDirection
from backend.services.dashboard_service import (
    CORRELATION_NEGATIVE,
    CORRELATION_POSITIVE,
    LEVEL_DOWN,
    LEVEL_UP,
    SIGNIFICANT_DECLINE,
    SIGNIFICANT_IMPROVEMENT,
    STRENGTH_WEAK,
    ImprovementMetrics,
    StudyTimeCorrelation,
    TopicImprovement,
)

SEVERITY_HIGH = "high"
SEVERITY_MEDIUM = "medium"
SEVERITY_LOW = "low"
SEVERITY_INFO = "info"

INSIGHT_NO_DATA = "no_data"
INSIGHT_NEEDS_ATTENTION = "needs_attention"
INSIGHT_SIGNIFICANT_DECLINE = "significant_decline"
INSIGHT_LEVEL_DOWN = "level_down"
INSIGHT_STAGNANT = "stagnant"
INSIGHT_INACTIVE = "inactive"
INSIGHT_ALMOST_THERE = "almost_there"
INSIGHT_SIGNIFICANT_IMPROVEMENT = "significant_improvement"
INSIGHT_LEVEL_UP = "level_up"
INSIGHT_OVERALL_PROGRESS = "overall_progress"
INSIGHT_OVERALL_DECLINE = "overall_decline"
INSIGHT_STUDY_EFFECTIVE = "study_time_effective"
INSIGHT_STUDY_INEFFECTIVE = "study_time_ineffective"

DEFAULT_INACTIVE_DAYS = 14.0
DEFAULT_CLOSE_GAP_PCT = 10.0
UNNAMED_TOPIC = "Unnamed topic"

_SEVERITY_ORDER = {SEVERITY_HIGH: 0, SEVERITY_MEDIUM: 1, SEVERITY_LOW: 2, SEVERITY_INFO: 3}
_TYPE_ORDER = {
    t: i for i, t in enumerate((
        INSIGHT_NO_DATA, INSIGHT_NEEDS_ATTENTION, INSIGHT_SIGNIFICANT_DECLINE,
        INSIGHT_OVERALL_DECLINE, INSIGHT_LEVEL_DOWN, INSIGHT_STAGNANT, INSIGHT_INACTIVE,
        INSIGHT_ALMOST_THERE, INSIGHT_STUDY_INEFFECTIVE, INSIGHT_SIGNIFICANT_IMPROVEMENT,
        INSIGHT_LEVEL_UP, INSIGHT_OVERALL_PROGRESS, INSIGHT_STUDY_EFFECTIVE,
    ))
}


@dataclass(frozen=True)
class Insight:
    type: str
    severity: str
    priority: int  # 1 = most important
    message: str
    topic_id: Optional[uuid.UUID] = None
    topic_name: Optional[str] = None
    evidence: dict[str, Any] = field(default_factory=dict)


def _pts(value: Optional[float]) -> str:
    return f"{value:.1f}" if value is not None else "n/a"


def _days(value: float) -> str:
    return f"{value:.0f}"


def _evidence(t: TopicImprovement, *names: str) -> dict[str, Any]:
    """Selected fields of ``t`` (enums as plain strings)."""
    out: dict[str, Any] = {}
    for name in names:
        value = getattr(t, name)
        out[name] = value.value if hasattr(value, "value") else value
    return out


_BASE_EVIDENCE = ("attempts", "baseline_score_pct", "current_score_pct", "change_pct",
                  "remaining_gap_pct")


def build_insights(
    improvement: ImprovementMetrics,
    study: Optional[StudyTimeCorrelation] = None,
    *,
    inactive_days: float = DEFAULT_INACTIVE_DAYS,
    close_gap_pct: float = DEFAULT_CLOSE_GAP_PCT,
) -> list[Insight]:
    """Ranked actionable insights from the improvement metrics (Req 8.4, 8.6)."""
    raw: list[Insight] = []  # priority is assigned after sorting

    def add(type_: str, severity: str, message: str, topic: Optional[TopicImprovement] = None,
            evidence: Optional[dict[str, Any]] = None) -> None:
        raw.append(Insight(
            type=type_, severity=severity, priority=0, message=message,
            topic_id=topic.topic_id if topic else None,
            topic_name=(topic.topic_name or UNNAMED_TOPIC) if topic else None,
            evidence=evidence or {},
        ))

    if not improvement.has_data:
        add(INSIGHT_NO_DATA, SEVERITY_INFO,
            "No evaluated quiz answers yet. Take a quiz to see your progress and insights.")
        return _rank(raw)

    target = improvement.target_score_pct
    for t in improvement.topics:
        name = t.topic_name or UNNAMED_TOPIC
        declined = t.significance == SIGNIFICANT_DECLINE

        if t.needs_attention:
            evidence = _evidence(t, *_BASE_EVIDENCE, "direction", "stagnant")
            if t.stagnant:
                text = (f"{name} is still weak ({_pts(t.current_score_pct)}%) and has not "
                        f"improved over {t.attempts} attempts. It is {_pts(t.remaining_gap_pct)} "
                        f"points below the strong level ({_pts(target)}%). Review it first.")
            else:
                text = (f"{name} is weak ({_pts(t.current_score_pct)}%) and its trend is "
                        f"{t.direction.value}. It is {_pts(t.remaining_gap_pct)} points below "
                        f"the strong level ({_pts(target)}%). Focus on it next.")
            add(INSIGHT_NEEDS_ATTENTION, SEVERITY_HIGH, text, t, evidence)
        elif t.stagnant:
            add(INSIGHT_STAGNANT, SEVERITY_MEDIUM,
                f"{name} has stayed at about {_pts(t.current_score_pct)}% over {t.attempts} "
                f"attempts. Change how you study it; {_pts(t.remaining_gap_pct)} points remain "
                f"to the strong level.",
                t, _evidence(t, *_BASE_EVIDENCE, "direction", "rate_per_attempt"))

        if declined:
            add(INSIGHT_SIGNIFICANT_DECLINE, SEVERITY_HIGH,
                f"{name} dropped {_pts(abs(t.change_pct or 0.0))} points, from "
                f"{_pts(t.baseline_score_pct)}% to {_pts(t.current_score_pct)}%. Revisit the "
                f"material you studied earlier.",
                t, _evidence(t, *_BASE_EVIDENCE, "rate_per_attempt", "rate_per_week",
                             "significance"))
        elif t.level_change == LEVEL_DOWN:
            add(INSIGHT_LEVEL_DOWN, SEVERITY_MEDIUM,
                f"{name} fell from {t.baseline_level.value} to {t.current_level.value} "
                f"({_pts(t.baseline_score_pct)}% to {_pts(t.current_score_pct)}%).",
                t, _evidence(t, *_BASE_EVIDENCE, "baseline_level", "current_level"))

        if t.significance == SIGNIFICANT_IMPROVEMENT:
            add(INSIGHT_SIGNIFICANT_IMPROVEMENT, SEVERITY_INFO,
                f"{name} improved {_pts(t.change_pct)} points, from "
                f"{_pts(t.baseline_score_pct)}% to {_pts(t.current_score_pct)}%."
                + (f" {_pts(t.remaining_gap_pct)} points remain to the strong level."
                   if (t.remaining_gap_pct or 0) > 0 else " It is now strong."),
                t, _evidence(t, *_BASE_EVIDENCE, "rate_per_attempt", "rate_per_week",
                             "significance"))
        elif t.level_change == LEVEL_UP:
            add(INSIGHT_LEVEL_UP, SEVERITY_INFO,
                f"{name} moved up from {t.baseline_level.value} to {t.current_level.value} "
                f"({_pts(t.baseline_score_pct)}% to {_pts(t.current_score_pct)}%).",
                t, _evidence(t, *_BASE_EVIDENCE, "baseline_level", "current_level"))

        if (t.current_level is TopicLevel.MEDIUM and t.remaining_gap_pct is not None
                and 0 < t.remaining_gap_pct <= close_gap_pct
                and t.direction is not TrendDirection.DECLINING):
            add(INSIGHT_ALMOST_THERE, SEVERITY_LOW,
                f"{name} is only {_pts(t.remaining_gap_pct)} points below the strong level "
                f"({_pts(target)}%). A little more practice should get it there.",
                t, _evidence(t, *_BASE_EVIDENCE, "direction"))

        if (t.days_since_last_attempt is not None
                and t.days_since_last_attempt >= inactive_days
                and t.current_level in (TopicLevel.WEAK, TopicLevel.MEDIUM)):
            weak = t.current_level is TopicLevel.WEAK
            add(INSIGHT_INACTIVE, SEVERITY_MEDIUM if weak else SEVERITY_LOW,
                f"You have not practised {name} for {_days(t.days_since_last_attempt)} days "
                f"and it is still {t.current_level.value} ({_pts(t.current_score_pct)}%). "
                f"Schedule a review.",
                t, _evidence(t, "attempts", "current_score_pct", "current_level",
                             "days_since_last_attempt"))

    summary = improvement.summary
    threshold = improvement.significant_change_pct
    change = summary.overall_change_pct
    if change is not None and abs(change) >= threshold:
        evidence = {
            "overall_baseline_pct": summary.overall_baseline_pct,
            "overall_current_pct": summary.overall_current_pct,
            "overall_change_pct": change,
            "significant_change_pct": threshold,
        }
        if change > 0:
            add(INSIGHT_OVERALL_PROGRESS, SEVERITY_INFO,
                f"Your overall score rose {_pts(change)} points, from "
                f"{_pts(summary.overall_baseline_pct)}% to {_pts(summary.overall_current_pct)}%.",
                None, evidence)
        else:
            add(INSIGHT_OVERALL_DECLINE, SEVERITY_MEDIUM,
                f"Your overall score fell {_pts(abs(change))} points, from "
                f"{_pts(summary.overall_baseline_pct)}% to {_pts(summary.overall_current_pct)}%.",
                None, evidence)

    if (study is not None and study.tracking_enabled and study.correlation is not None
            and study.strength not in (None, STRENGTH_WEAK)):
        evidence = {
            "correlation": study.correlation,
            "strength": study.strength,
            "intervals": len(study.intervals),
            "total_study_minutes": study.total_study_minutes,
            "average_change_with_study": study.average_change_with_study,
            "average_change_without_study": study.average_change_without_study,
        }
        if study.direction == CORRELATION_POSITIVE:
            add(INSIGHT_STUDY_EFFECTIVE, SEVERITY_INFO,
                f"More study time goes with larger score gains ({study.strength} correlation, "
                f"r={study.correlation:.2f}). Keep up your study sessions.", None, evidence)
        elif study.direction == CORRELATION_NEGATIVE:
            add(INSIGHT_STUDY_INEFFECTIVE, SEVERITY_LOW,
                f"More study time has not gone with score gains ({study.strength} negative "
                f"correlation, r={study.correlation:.2f}). Try different activities, such as "
                f"practice questions.", None, evidence)

    return _rank(raw)


def _rank(items: list[Insight]) -> list[Insight]:
    ordered = sorted(items, key=lambda i: (
        _SEVERITY_ORDER[i.severity], _TYPE_ORDER[i.type],
        (i.topic_name or "").lower(), str(i.topic_id or ""),
    ))
    return [
        Insight(type=i.type, severity=i.severity, priority=n, message=i.message,
                topic_id=i.topic_id, topic_name=i.topic_name, evidence=i.evidence)
        for n, i in enumerate(ordered, start=1)
    ]

"""Confidence and reasoning for gap classifications and recommendations (task 26.2).

Requirements 11.3 (evidence for weakness classifications), 11.4 (why a
recommendation is made) and 11.5 (confidence scores).

Classification confidence
-------------------------
A heuristic in [0, 1] for how sure the system is that a topic's level is
right::

    sample = min(1, answered / (2 * confident_answers))
    margin = min(1, distance to the nearest level boundary / 20 points)
    confidence = sample * (0.5 + 0.5 * margin)

Few answers or a score close to a boundary (40% or 71% by default) lower it.
Topics with ``insufficient_data`` get 0.0.

Recommendation confidence
-------------------------
The mean confidence of the topics the recommendation is about, times
``UNGROUNDED_FACTOR`` (0.8) when it has no source citations. None when none
of its topics has a confidence.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from backend.ai.explainability import clamp01, confidence_level
from backend.ai.gap.performance import (
    DEFAULT_CONFIG,
    PerformanceConfig,
    TopicLevel,
    TopicPerformance,
)

__all__ = [
    "MARGIN_FULL_POINTS",
    "UNGROUNDED_FACTOR",
    "boundary_margin",
    "classification_confidence",
    "explain_recommendation",
    "explain_topic_classification",
]

MARGIN_FULL_POINTS = 20.0
UNGROUNDED_FACTOR = 0.8


def boundary_margin(
    level: TopicLevel, score_pct: float, config: PerformanceConfig = DEFAULT_CONFIG
) -> Optional[float]:
    """Percentage points between the score and the nearest level boundary."""
    if level is TopicLevel.WEAK:
        return max(0.0, config.weak_max_pct - score_pct)
    if level is TopicLevel.STRONG:
        return max(0.0, score_pct - config.strong_min_pct)
    if level is TopicLevel.MEDIUM:
        return max(0.0, min(score_pct - config.weak_max_pct, config.strong_min_pct - score_pct))
    return None


def classification_confidence(
    level: TopicLevel,
    score_pct: Optional[float],
    answered: int,
    config: PerformanceConfig = DEFAULT_CONFIG,
) -> float:
    """Confidence in [0, 1] that ``level`` is right (see the module docstring)."""
    if level is TopicLevel.INSUFFICIENT_DATA or score_pct is None or answered <= 0:
        return 0.0
    margin = boundary_margin(level, score_pct, config) or 0.0
    sample = min(1.0, answered / (2.0 * config.confident_answers))
    margin_factor = min(1.0, margin / MARGIN_FULL_POINTS)
    return round(sample * (0.5 + 0.5 * margin_factor), 4)


def explain_topic_classification(
    perf: TopicPerformance, config: PerformanceConfig = DEFAULT_CONFIG
) -> dict[str, Any]:
    """Structured reasoning for a topic's level, with its confidence (Req 11.3, 11.5)."""
    level = perf.level
    scored = level is not TopicLevel.INSUFFICIENT_DATA
    score = perf.score_pct if perf.answered else None
    confidence = classification_confidence(level, score, perf.answered, config)
    margin = boundary_margin(level, score, config) if score is not None else None
    rule = {
        TopicLevel.WEAK: f"weak: average score at or below {config.weak_max_pct:g}%",
        TopicLevel.MEDIUM: (
            f"medium: average score between {config.weak_max_pct:g}% and "
            f"{config.strong_min_pct:g}%"
        ),
        TopicLevel.STRONG: f"strong: average score at or above {config.strong_min_pct:g}%",
        TopicLevel.INSUFFICIENT_DATA: (
            f"insufficient_data: fewer than {config.min_answers} evaluated answer(s)"
        ),
    }[level]
    factors: list[str] = []
    if scored:
        factors.append(
            f"{perf.answered} evaluated answer(s): {perf.correct} correct, "
            f"{perf.partial} partial, {perf.incorrect} incorrect."
        )
        if perf.answered < config.confident_answers:
            factors.append(
                f"Only {perf.answered} answer(s); {config.confident_answers} or more give a "
                "more reliable classification."
            )
        if margin is not None and margin < 5.0:
            factors.append(
                f"The score is {margin:.1f} points from a level boundary, so a few more "
                "answers could change the level."
            )
    return {
        "summary": perf.explanation,
        "rule": rule,
        "thresholds": {
            "weak_max_pct": config.weak_max_pct,
            "strong_min_pct": config.strong_min_pct,
            "confident_answers": config.confident_answers,
        },
        "score_pct": score,
        "answered": perf.answered,
        "correct": perf.correct,
        "partial": perf.partial,
        "incorrect": perf.incorrect,
        "boundary_margin_pct": None if margin is None else round(margin, 4),
        "evidence_count": len(perf.evidence),
        "factors": factors,
        "confidence": confidence,
        "confidence_label": confidence_level(confidence),
    }


def explain_recommendation(
    recommendation: Mapping[str, Any],
    topics: Mapping[str, Mapping[str, Any]],
) -> tuple[Optional[float], dict[str, Any]]:
    """Confidence and "why this recommendation" for a recommendation dict.

    ``recommendation`` is ``recommendation_to_dict`` output and ``topics``
    the report's topic entries by topic id (with ``confidence``). Returns
    ``(confidence, explanation)``.
    """
    entries: list[dict[str, Any]] = []
    confidences: list[float] = []
    for tid in recommendation.get("topic_ids") or ():
        topic = topics.get(str(tid))
        if topic is None:
            continue
        entries.append(
            {
                "topic_id": str(tid),
                "topic_name": topic.get("topic_name"),
                "level": topic.get("level"),
                "score_pct": topic.get("score_pct"),
                "answered": topic.get("answered"),
                "confidence": topic.get("confidence"),
            }
        )
        value = clamp01(topic.get("confidence"))
        if value is not None:
            confidences.append(value)
    citations = list(recommendation.get("citations") or ())
    misconceptions = [str(m) for m in recommendation.get("misconceptions") or ()]
    confidence: Optional[float] = None
    if confidences:
        confidence = sum(confidences) / len(confidences)
        if not citations:
            confidence *= UNGROUNDED_FACTOR
        confidence = round(confidence, 4)

    factors: list[str] = []
    for entry in entries:
        name = entry["topic_name"] or "A topic"
        if entry["level"] and entry["score_pct"] is not None:
            factors.append(
                f"{name} is {entry['level']} ({entry['score_pct']:g}% over "
                f"{entry['answered']} answer(s))."
            )
    if misconceptions:
        factors.append(f"Targets {len(misconceptions)} misconception(s) found in your answers.")
    if citations:
        factors.append(f"Points to {len(citations)} source section(s) from your materials.")
    else:
        factors.append("No source section was found, so the suggestion is less grounded.")
    return confidence, {
        "summary": recommendation.get("reason") or "",
        "kind": recommendation.get("kind"),
        "priority": recommendation.get("priority"),
        "topics": entries,
        "misconceptions": misconceptions,
        "source_origin": recommendation.get("source_origin"),
        "citation_count": len(citations),
        "factors": factors,
        "confidence": confidence,
        "confidence_label": confidence_level(confidence),
    }

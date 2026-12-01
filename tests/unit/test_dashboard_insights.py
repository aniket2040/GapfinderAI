"""Unit tests for the dashboard insight builder (task 21.2, Req 8.4, 8.6)."""

import uuid
from datetime import datetime, timezone
from typing import Optional

from backend.ai.gap.performance import TopicLevel, TrendDirection
from backend.services.dashboard_insights import (
    INSIGHT_ALMOST_THERE,
    INSIGHT_INACTIVE,
    INSIGHT_LEVEL_DOWN,
    INSIGHT_LEVEL_UP,
    INSIGHT_NEEDS_ATTENTION,
    INSIGHT_NO_DATA,
    INSIGHT_OVERALL_DECLINE,
    INSIGHT_SIGNIFICANT_DECLINE,
    INSIGHT_SIGNIFICANT_IMPROVEMENT,
    INSIGHT_STAGNANT,
    INSIGHT_STUDY_EFFECTIVE,
    INSIGHT_STUDY_INEFFECTIVE,
    SEVERITY_HIGH,
    build_insights,
)
from backend.services.dashboard_service import (
    ImprovementMetrics,
    ImprovementSummary,
    StudyTimeCorrelation,
    TopicImprovement,
)

NOW = datetime(2024, 3, 1, tzinfo=timezone.utc)


def topic(name: str, **kw) -> TopicImprovement:
    base = dict(
        topic_id=uuid.uuid4(), topic_name=name, attempts=3, baseline_score_pct=50.0,
        current_score_pct=55.0, change_pct=5.0, rate_per_attempt=2.5, rate_per_week=None,
        direction=TrendDirection.IMPROVING, baseline_level=TopicLevel.MEDIUM,
        current_level=TopicLevel.MEDIUM, level_change="same", remaining_gap_pct=16.0,
        significance="none", needs_attention=False, stagnant=False,
        last_attempt_at=NOW, days_since_last_attempt=1.0,
    )
    base.update(kw)
    return TopicImprovement(**base)


def metrics(*topics: TopicImprovement, has_data: bool = True,
            overall_change: Optional[float] = None) -> ImprovementMetrics:
    summary = ImprovementSummary(
        tracked_topics=len(topics), significant_improvements=0, significant_declines=0,
        average_change_pct=None, average_remaining_gap_pct=None,
        overall_baseline_pct=50.0 if overall_change is not None else None,
        overall_current_pct=50.0 + overall_change if overall_change is not None else None,
        overall_change_pct=overall_change, most_improved_topic_id=None,
        most_declined_topic_id=None,
    )
    return ImprovementMetrics(
        user_id=uuid.uuid4(), generated_at=NOW, has_data=has_data, target_score_pct=71.0,
        significant_change_pct=15.0, topics=list(topics), summary=summary,
    )


def study(direction: str, strength: Optional[str], r: Optional[float]) -> StudyTimeCorrelation:
    return StudyTimeCorrelation(
        user_id=uuid.uuid4(), generated_at=NOW, tracking_enabled=True,
        total_study_minutes=300, activities_completed=5, untimed_activities=0, topics=[],
        intervals=[], correlation=r, direction=direction, strength=strength,
        average_change_with_study=10.0, average_change_without_study=1.0,
        intervals_with_study=4, intervals_without_study=2,
    )


def types(insights) -> list[str]:
    return [i.type for i in insights]


def test_no_data_gives_single_info_insight():
    result = build_insights(metrics(has_data=False))
    assert types(result) == [INSIGHT_NO_DATA]
    assert result[0].priority == 1 and result[0].topic_id is None


def test_needs_attention_and_stagnant_are_one_high_insight_with_evidence():
    weak = topic("Algebra", current_score_pct=30.0, current_level=TopicLevel.WEAK,
                 remaining_gap_pct=41.0, direction=TrendDirection.STABLE,
                 needs_attention=True, stagnant=True, baseline_score_pct=30.0,
                 change_pct=0.0, level_change="same")
    result = build_insights(metrics(weak))
    assert types(result) == [INSIGHT_NEEDS_ATTENTION]
    item = result[0]
    assert item.severity == SEVERITY_HIGH and item.topic_id == weak.topic_id
    assert "Algebra" in item.message and "30.0%" in item.message and "41.0" in item.message
    assert item.evidence["current_score_pct"] == 30.0
    assert item.evidence["remaining_gap_pct"] == 41.0
    assert item.evidence["direction"] == "stable"  # plain string, JSON friendly


def test_stagnant_medium_topic_and_almost_there():
    t = topic("Geometry", current_score_pct=65.0, remaining_gap_pct=6.0, stagnant=True,
              direction=TrendDirection.STABLE)
    assert set(types(build_insights(metrics(t)))) == {INSIGHT_STAGNANT, INSIGHT_ALMOST_THERE}


def test_significant_decline_and_level_down_are_exclusive():
    declined = topic("A", significance="significant_decline", change_pct=-30.0,
                     baseline_score_pct=90.0, current_score_pct=60.0,
                     direction=TrendDirection.DECLINING, level_change="down",
                     baseline_level=TopicLevel.STRONG)
    dropped = topic("B", level_change="down", baseline_level=TopicLevel.STRONG,
                    baseline_score_pct=75.0, current_score_pct=65.0, change_pct=-10.0,
                    remaining_gap_pct=6.0, direction=TrendDirection.DECLINING)
    result = build_insights(metrics(declined, dropped))
    assert types(result) == [INSIGHT_SIGNIFICANT_DECLINE, INSIGHT_LEVEL_DOWN]
    assert [i.severity for i in result] == ["high", "medium"]


def test_improvements_are_info_and_sorted_after_problems():
    better = topic("Up", significance="significant_improvement", change_pct=40.0,
                   baseline_score_pct=20.0, current_score_pct=60.0, remaining_gap_pct=11.0)
    up = topic("Lvl", level_change="up", baseline_level=TopicLevel.WEAK,
               baseline_score_pct=35.0, current_score_pct=45.0, change_pct=10.0,
               remaining_gap_pct=26.0)
    weak = topic("Weak", current_level=TopicLevel.WEAK, current_score_pct=20.0,
                 direction=TrendDirection.DECLINING, needs_attention=True)
    result = build_insights(metrics(better, up, weak))
    assert types(result) == [INSIGHT_NEEDS_ATTENTION, INSIGHT_SIGNIFICANT_IMPROVEMENT,
                             INSIGHT_LEVEL_UP]
    assert [i.priority for i in result] == [1, 2, 3]


def test_inactive_weak_topic_is_medium_and_recent_topic_is_ignored():
    idle = topic("Idle", current_level=TopicLevel.WEAK, current_score_pct=30.0,
                 days_since_last_attempt=30.0, direction=TrendDirection.IMPROVING)
    fresh = topic("Fresh", days_since_last_attempt=2.0)
    result = build_insights(metrics(idle, fresh))
    inactive = [i for i in result if i.type == INSIGHT_INACTIVE]
    assert len(inactive) == 1 and inactive[0].topic_name == "Idle"
    assert inactive[0].severity == "medium"
    assert inactive[0].evidence["days_since_last_attempt"] == 30.0


def test_overall_decline_and_study_correlation_insights():
    result = build_insights(
        metrics(overall_change=-20.0), study("negative", "moderate", -0.45))
    assert set(types(result)) == {INSIGHT_OVERALL_DECLINE, INSIGHT_STUDY_INEFFECTIVE}
    result = build_insights(metrics(), study("positive", "strong", 0.8))
    assert types(result) == [INSIGHT_STUDY_EFFECTIVE]
    assert result[0].evidence["correlation"] == 0.8
    # weak correlations and missing correlations give nothing
    assert build_insights(metrics(), study("positive", "weak", 0.2)) == []
    assert build_insights(metrics(), study("none", None, None)) == []


def test_output_is_deterministic():
    items = [topic("B", needs_attention=True, current_level=TopicLevel.WEAK),
             topic("A", needs_attention=True, current_level=TopicLevel.WEAK)]
    first = build_insights(metrics(*items))
    assert first == build_insights(metrics(*reversed(items)))
    assert [i.topic_name for i in first] == ["A", "B"]

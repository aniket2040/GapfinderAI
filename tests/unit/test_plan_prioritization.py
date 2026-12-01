"""Tests for topic prioritization, dependency ordering and time allocation
(task 17.1, Req 6.1, 6.2, 6.6)."""

from __future__ import annotations

import uuid

import pytest

from backend.ai.plan.prioritization import (
    PlanTopic,
    PrioritizationConfig,
    allocate_time,
    build_dependency_map,
    order_by_dependencies,
    plan_topics,
    prioritize_topics,
    priority_score,
)
from backend.models.analytics import PerformanceLevel


def _id(n: int) -> uuid.UUID:
    return uuid.UUID(int=n)


def _topic(n: int, level: str = "weak", score: float = 30.0, importance: float = 1.0,
           parent: int | None = None, prereqs: tuple[int, ...] = ()) -> PlanTopic:
    return PlanTopic(
        topic_id=_id(n), level=level, score_pct=score, importance=importance,
        name=f"T{n}", parent_id=_id(parent) if parent else None,
        prerequisite_ids=tuple(_id(p) for p in prereqs),
    )


def _ids(items) -> list[uuid.UUID]:
    out = []
    for i in items:
        while not isinstance(i, PlanTopic):
            i = i.topic  # TopicAllocation -> PrioritizedTopic -> PlanTopic
        out.append(i.topic_id)
    return out


# --------------------------------------------------------------------------- #
# Priority (Req 6.1)


class TestPriorityScore:
    def test_weak_formula(self):
        # 0.7 * (1 - 0.2) + 0.3 * 0.5
        assert priority_score("weak", 20.0, 0.5) == pytest.approx(0.71)

    def test_medium_formula(self):
        # 0.5 * (1 - 0.6) + 0.3 * 1.0
        assert priority_score("medium", 60.0, 1.0) == pytest.approx(0.5)

    def test_accepts_enum_level(self):
        assert priority_score(PerformanceLevel.WEAK, 0.0, 0.0) == pytest.approx(0.7)

    def test_clamps_inputs(self):
        assert priority_score("weak", -10.0, 2.0) == pytest.approx(1.0)
        assert priority_score("medium", 150.0, -1.0) == pytest.approx(0.0)

    def test_rejects_strong(self):
        with pytest.raises(ValueError):
            priority_score("strong", 90.0, 1.0)

    def test_weaker_and_more_important_rank_higher(self):
        assert priority_score("weak", 10.0, 0.5) > priority_score("weak", 30.0, 0.5)
        assert priority_score("weak", 30.0, 0.9) > priority_score("weak", 30.0, 0.1)


class TestPrioritizeTopics:
    def test_orders_by_priority_and_skips_other_levels(self):
        topics = [
            _topic(1, "medium", 60.0, 1.0),  # 0.5
            _topic(2, "weak", 10.0, 1.0),  # 0.93
            _topic(3, "strong", 90.0, 1.0),
            _topic(4, "insufficient_data", 0.0, 1.0),
            _topic(5, "weak", 40.0, 0.2),  # 0.48
        ]
        ranked = prioritize_topics(topics)
        assert _ids(ranked) == [_id(2), _id(1), _id(5)]
        assert [p.rank for p in ranked] == [1, 2, 3]
        assert ranked[0].weakness == pytest.approx(0.9)

    def test_ties_broken_deterministically(self):
        a, b = _topic(2, score=30.0), _topic(1, score=30.0)
        assert _ids(prioritize_topics([a, b])) == _ids(prioritize_topics([b, a]))

    def test_duplicates_keep_first(self):
        ranked = prioritize_topics([_topic(1, score=10.0), _topic(1, score=90.0, level="medium")])
        assert len(ranked) == 1 and ranked[0].topic.score_pct == 10.0

    def test_custom_weights(self):
        cfg = PrioritizationConfig(weak_weakness_weight=0.0, importance_weight=1.0)
        ranked = prioritize_topics([_topic(1, score=0.0, importance=0.1),
                                    _topic(2, score=40.0, importance=0.9)], cfg)
        assert _ids(ranked) == [_id(2), _id(1)]

    def test_config_validation(self):
        with pytest.raises(ValueError):
            PrioritizationConfig(importance_weight=-0.1)
        with pytest.raises(ValueError):
            PrioritizationConfig(min_minutes=-1)


# --------------------------------------------------------------------------- #
# Dependencies (Req 6.6)


class TestDependencyOrdering:
    def test_no_dependencies_keeps_priority_order(self):
        ranked = prioritize_topics([_topic(1, score=30), _topic(2, score=10), _topic(3, score=20)])
        ordered = order_by_dependencies(ranked)
        assert _ids(ordered.topics) == _ids(ranked)
        assert ordered.broken_edges == []

    def test_parent_before_child(self):
        # Child 2 is weaker (higher priority) but its parent 1 comes first.
        ranked = prioritize_topics([_topic(1, "medium", 60), _topic(2, score=5, parent=1)])
        assert _ids(ranked) == [_id(2), _id(1)]
        assert _ids(order_by_dependencies(ranked).topics) == [_id(1), _id(2)]

    def test_explicit_prerequisites(self):
        ranked = prioritize_topics([
            _topic(1, score=50), _topic(2, score=10, prereqs=(1,)), _topic(3, score=20),
        ])
        order = _ids(order_by_dependencies(ranked).topics)
        assert order.index(_id(1)) < order.index(_id(2))
        assert order[0] == _id(3)  # highest ready topic first

    def test_unplanned_prerequisite_is_ignored(self):
        ranked = prioritize_topics([_topic(2, score=10, parent=99), _topic(3, score=20)])
        ordered = order_by_dependencies(ranked)
        assert _ids(ordered.topics) == [_id(2), _id(3)]
        assert ordered.dependencies[_id(2)] == frozenset()

    def test_transitive_through_unplanned_topic(self):
        # 1 -> 50 (unplanned) -> 3: 1 must still come before 3.
        deps = build_dependency_map([_id(1), _id(3)], {_id(3): [_id(50)], _id(50): [_id(1)]})
        assert deps == {_id(1): frozenset(), _id(3): frozenset({_id(1)})}
        ranked = prioritize_topics([_topic(1, "medium", 60), _topic(3, score=5)])
        ordered = order_by_dependencies(ranked, deps)
        assert _ids(ordered.topics) == [_id(1), _id(3)]

    def test_chain(self):
        ranked = prioritize_topics([
            _topic(3, score=5, parent=2), _topic(2, score=20, parent=1), _topic(1, score=35),
        ])
        assert _ids(order_by_dependencies(ranked).topics) == [_id(1), _id(2), _id(3)]

    def test_cycle_is_broken_and_reported(self):
        ranked = prioritize_topics([_topic(1, score=10, prereqs=(2,)),
                                    _topic(2, score=30, prereqs=(1,))])
        ordered = order_by_dependencies(ranked)
        assert _ids(ordered.topics) == [_id(1), _id(2)]
        assert ordered.broken_edges == [(_id(2), _id(1))]

    def test_self_reference_ignored(self):
        ranked = prioritize_topics([_topic(1, prereqs=(1,))])
        ordered = order_by_dependencies(ranked)
        assert _ids(ordered.topics) == [_id(1)] and ordered.broken_edges == []


# --------------------------------------------------------------------------- #
# Time allocation (Req 6.2)


class TestAllocateTime:
    def test_proportional_and_exact_total(self):
        ranked = prioritize_topics([
            _topic(1, score=0.0, importance=1.0),  # 1.0
            _topic(2, "medium", 50.0, 0.0),  # 0.25
        ])
        alloc = allocate_time(ranked, 100)
        assert [a.minutes for a in alloc] == [80, 20]
        assert sum(a.minutes for a in alloc) == 100
        assert alloc[0].share == pytest.approx(0.8)

    def test_rounding_sums_to_total(self):
        ranked = prioritize_topics([_topic(i, score=30.0) for i in range(1, 4)])
        alloc = allocate_time(ranked, 100)
        assert sum(a.minutes for a in alloc) == 100
        assert sorted(a.minutes for a in alloc) == [33, 33, 34]

    def test_higher_priority_gets_at_least_as_much(self):
        ranked = prioritize_topics([_topic(1, score=5), _topic(2, score=25),
                                    _topic(3, "medium", 65, 0.3)])
        minutes = [a.minutes for a in allocate_time(ranked, 237)]
        assert minutes == sorted(minutes, reverse=True)
        assert sum(minutes) == 237

    def test_zero_priorities_split_equally(self):
        cfg = PrioritizationConfig(weak_weakness_weight=0.0, importance_weight=0.0)
        ranked = prioritize_topics([_topic(1), _topic(2)], cfg)
        assert [a.minutes for a in allocate_time(ranked, 60, cfg)] == [30, 30]

    def test_keeps_given_order(self):
        ranked = prioritize_topics([_topic(1, "medium", 60), _topic(2, score=5, parent=1)])
        ordered = order_by_dependencies(ranked)
        alloc = allocate_time(ordered.topics, 90)
        assert _ids(alloc) == [_id(1), _id(2)]
        assert alloc[1].minutes > alloc[0].minutes  # child has the higher priority

    def test_min_minutes_floor(self):
        cfg = PrioritizationConfig(min_minutes=15)
        ranked = prioritize_topics([_topic(1, score=0, importance=1.0),
                                    _topic(2, "medium", 70, 0.0)], cfg)
        alloc = allocate_time(ranked, 60, cfg)
        assert all(a.minutes >= 15 for a in alloc)
        assert sum(a.minutes for a in alloc) == 60

    def test_min_minutes_funds_top_ranked_when_short(self):
        cfg = PrioritizationConfig(min_minutes=30)
        ranked = prioritize_topics([_topic(1, score=40), _topic(2, score=5), _topic(3, score=20)], cfg)
        ordered = order_by_dependencies(ranked)
        by_id = {a.topic.topic.topic_id: a.minutes for a in allocate_time(ordered.topics, 70, cfg)}
        assert by_id[_id(1)] == 0
        assert by_id[_id(2)] >= 30 and by_id[_id(3)] >= 30
        assert sum(by_id.values()) == 70

    def test_total_smaller_than_one_floor(self):
        cfg = PrioritizationConfig(min_minutes=30)
        ranked = prioritize_topics([_topic(1, score=40), _topic(2, score=5)], cfg)
        alloc = allocate_time(ranked, 10, cfg)
        assert {a.topic.topic.topic_id: a.minutes for a in alloc} == {_id(2): 10, _id(1): 0}

    def test_edge_cases(self):
        assert allocate_time([], 60) == []
        ranked = prioritize_topics([_topic(1)])
        assert [a.minutes for a in allocate_time(ranked, 0)] == [0]
        assert allocate_time(ranked, 0)[0].share == 0.0
        with pytest.raises(ValueError):
            allocate_time(ranked, -1)


def test_plan_topics_end_to_end():
    topics = [
        _topic(1, "medium", 55, 0.8),
        _topic(2, "weak", 10, 1.0, parent=1),
        _topic(3, "weak", 35, 0.5),
        _topic(4, "strong", 90, 1.0),
    ]
    ordered, alloc = plan_topics(topics, 120)
    order = _ids(ordered.topics)
    assert set(order) == {_id(1), _id(2), _id(3)}
    assert order.index(_id(1)) < order.index(_id(2))
    assert _ids(alloc) == order
    assert sum(a.minutes for a in alloc) == 120

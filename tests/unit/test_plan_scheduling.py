"""Tests for spaced repetition scheduling and checkpoints (task 17.4, Req 6.5, 6.4)."""

from __future__ import annotations

import random
import uuid
from collections import defaultdict
from datetime import date, timedelta

import pytest

from backend.ai.plan.activities import PlannedActivity
from backend.ai.plan.scheduling import (
    CHECKPOINT_EXAM,
    CHECKPOINT_TOPIC,
    CHECKPOINT_WEEKLY,
    KIND_ACTIVITY,
    KIND_SPACED_REVIEW,
    MSG_EXAM_DATE_PASSED,
    MSG_INVALID_REQUEST,
    SchedulingConfig,
    add_checkpoints,
    build_checkpoints,
    checkpoint_to_dict,
    last_study_day,
    review_days,
    schedule_activities,
    schedule_spaced_repetition,
    session_to_dict,
)
from backend.models.analytics import ActivityType

START = date(2025, 3, 3)


def activities(*topics: tuple[str, list[int]]) -> list[PlannedActivity]:
    """Activities of named topics in plan order; one entry per minutes value."""
    out: list[PlannedActivity] = []
    for name, minutes in topics:
        tid = uuid.uuid5(uuid.NAMESPACE_DNS, name)
        for seq, m in enumerate(minutes, 1):
            n = len(out) + 1
            out.append(PlannedActivity(
                id=f"act-{n}", order=n, topic_id=tid, topic_name=name, level="weak",
                activity_type=ActivityType.STUDY, estimated_minutes=m,
                title=f"Study {name}", description="d", sequence=seq))
    return out


def reviews(sessions, name: str):
    return [s for s in sessions if s.kind == KIND_SPACED_REVIEW and s.topic_name == name]


class Deps:
    def __init__(self, today: date = START, scheduling_config=None) -> None:
        self.clock = lambda: today
        self.scheduling_config = scheduling_config


# --------------------------------------------------------------------------- #
# Pure logic
# --------------------------------------------------------------------------- #


def test_sm2_intervals_without_exam():
    result = schedule_activities(activities(("A", [30])), START)
    assert [s.day for s in reviews(result.sessions, "A")] == [1, 3, 7, 14]
    assert [s.interval_days for s in reviews(result.sessions, "A")] == [1, 3, 7, 14]
    assert [s.repetition for s in reviews(result.sessions, "A")] == [1, 2, 3, 4]
    assert all(s.activity_type is ActivityType.REVIEW for s in reviews(result.sessions, "A"))
    assert result.sessions[0].kind == KIND_ACTIVITY
    assert result.sessions[0].scheduled_date == START
    assert result.unscheduled == [] and result.warnings == []


def test_reviews_are_anchored_on_the_day_the_topic_is_finished():
    # 60/day: A takes days 0-1 (45 + 45), so its reviews start from day 1
    result = schedule_activities(activities(("A", [45, 45]), ("B", [30])), START,
                                 daily_minutes=60)
    acts = [s for s in result.sessions if s.kind == KIND_ACTIVITY]
    assert [(s.topic_name, s.day) for s in acts] == [("A", 0), ("A", 1), ("B", 2)]
    assert [s.day for s in reviews(result.sessions, "A")] == [2, 4, 8, 15]
    assert [s.day for s in reviews(result.sessions, "B")] == [3, 5, 9, 16]


def test_daily_capacity_is_respected_and_reviews_come_first():
    acts = activities(("A", [40]), ("B", [40]), ("C", [40]), ("D", [40]))
    result = schedule_activities(acts, START, daily_minutes=60)
    per_day = defaultdict(int)
    for s in result.sessions:
        per_day[s.day] += s.estimated_minutes
    assert max(per_day.values()) <= 60
    for day in per_day:
        kinds = [s.kind for s in result.sessions if s.day == day]
        assert kinds == sorted(kinds, key=lambda k: k != KIND_SPACED_REVIEW)
    # Plan order is kept
    order = [s.activity_id for s in result.sessions if s.kind == KIND_ACTIVITY]
    assert order == [a.id for a in acts]
    assert [s.id for s in result.sessions] == [f"ses-{i}" for i in
                                               range(1, len(result.sessions) + 1)]


def test_full_review_day_moves_review_later():
    # 15/day, 10-min reviews: A, B, C (5 each) all finish on day 0. Day 1
    # has room for one review, so B's and C's move to days 2 and 3.
    cfg = SchedulingConfig(review_intervals=(1,))
    result = schedule_activities(activities(("A", [5]), ("B", [5]), ("C", [5])), START,
                                 daily_minutes=15, config=cfg)
    got = [(r.topic_name, r.day, r.interval_days)
           for r in result.sessions if r.kind == KIND_SPACED_REVIEW]
    assert got == [("A", 1, 1), ("B", 2, 2), ("C", 3, 3)]
    assert result.overbooked_days == []
    # a review that finds no room keeps its due day and reports it
    cfg2 = SchedulingConfig(review_intervals=(1,), review_minutes=30)
    tight = schedule_activities(activities(("A", [20])), START, daily_minutes=20,
                                config=cfg2)
    assert tight.overbooked_days == [1]


def test_long_activity_gets_its_own_day():
    result = schedule_activities(activities(("A", [90]), ("B", [20])), START,
                                 daily_minutes=60)
    acts = [s for s in result.sessions if s.kind == KIND_ACTIVITY]
    assert [s.day for s in acts] == [0, 1]


def test_exam_drops_late_reviews_and_compresses_one():
    exam = START + timedelta(days=6)  # last study day = 5
    result = schedule_activities(activities(("A", [30])), START, exam)
    rs = reviews(result.sessions, "A")
    assert [(s.day, s.compressed) for s in rs] == [(1, False), (3, False), (5, True)]
    assert rs[-1].interval_days == 5
    assert result.dropped_reviews == 2 and result.compressed_reviews == 1
    assert any("dropped" in w for w in result.warnings)
    assert max(s.scheduled_date for s in result.sessions) < exam


def test_no_compression_when_disabled_or_last_day_already_reviewed():
    cfg = SchedulingConfig(compress_reviews=False)
    assert review_days(0, 5, cfg) == ([(1, 1, False), (3, 3, False)], 2)
    # review on day 3 already falls on the last study day: nothing added
    assert review_days(0, 3) == ([(1, 1, False), (3, 3, False)], 2)
    # topic finished on the last study day: no review possible
    assert review_days(5, 5) == ([], 4)


def test_last_study_day():
    assert last_study_day(START, None) is None
    assert last_study_day(START, START) == 0
    assert last_study_day(START, START + timedelta(days=3)) == 2
    assert last_study_day(START, START + timedelta(days=3),
                          SchedulingConfig(study_on_exam_day=True)) == 3
    with pytest.raises(ValueError):
        last_study_day(START, START - timedelta(days=1))


def test_capacity_is_derived_from_exam_and_warns_when_high():
    # 600 min over 4 study days -> at least 150/day
    exam = START + timedelta(days=5)
    acts = activities(*((f"T{i}", [50]) for i in range(12)))
    result = schedule_activities(acts, START, exam)
    assert result.unscheduled == []
    assert result.daily_capacity >= 150
    assert any("minutes of study per day" in w for w in result.warnings)
    assert max(s.day for s in result.sessions) <= 4


def test_not_enough_time_leaves_the_tail_unscheduled():
    exam = START + timedelta(days=2)  # study days 0-1
    acts = activities(("A", [60]), ("B", [60]), ("C", [60]))
    # 70/day: day 1 holds A's first review (10) and B (60); C does not fit
    result = schedule_activities(acts, START, exam, daily_minutes=70)
    assert [a.topic_name for a in result.unscheduled] == ["C"]
    assert any("not enough time" in w for w in result.warnings)
    assert all(s.day <= 1 for s in result.sessions)


def test_random_plans_never_pass_the_exam_or_capacity():
    rng = random.Random(7)
    for _ in range(200):
        acts = activities(*((f"T{i}", [rng.randint(5, 60) for _ in range(rng.randint(1, 3))])
                            for i in range(rng.randint(1, 6))))
        exam = START + timedelta(days=rng.randint(0, 20)) if rng.random() < 0.7 else None
        daily = rng.choice([None, 30, 60, 120])
        result = schedule_activities(acts, START, exam, daily)
        last = result.last_day
        per_day = defaultdict(int)
        for s in result.sessions:
            per_day[s.day] += s.estimated_minutes
            if last is not None:
                assert s.day <= last
        cap = result.daily_capacity
        assert sorted(d for d, m in per_day.items() if m > cap) == result.overbooked_days
        for day in per_day:
            acts_today = [s.estimated_minutes for s in result.sessions
                          if s.day == day and s.kind == KIND_ACTIVITY]
            # activities only exceed the capacity when one alone is longer
            assert sum(acts_today) <= cap or len(acts_today) == 1
        # every activity is scheduled exactly once or reported as unscheduled
        ids = [s.activity_id for s in result.sessions if s.kind == KIND_ACTIVITY]
        assert sorted(ids + [a.id for a in result.unscheduled]) == sorted(a.id for a in acts)
        # spaced reviews follow the topic's last activity
        done = {}
        for s in result.sessions:
            if s.kind == KIND_ACTIVITY:
                done[s.topic_id] = s.day
        for s in result.sessions:
            if s.kind == KIND_SPACED_REVIEW:
                assert s.day > done[s.topic_id]


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #


def test_checkpoints_per_topic_weekly_and_before_exam():
    exam = START + timedelta(days=10)  # last study day 9
    acts = activities(("A", [60]), ("B", [60]))
    result = schedule_activities(acts, START, exam, daily_minutes=70)
    cps = build_checkpoints(result.sessions, START, exam)
    kinds = [(c.kind, c.day) for c in cps]
    assert (CHECKPOINT_TOPIC, 0) in kinds and (CHECKPOINT_TOPIC, 1) in kinds
    assert (CHECKPOINT_WEEKLY, 6) in kinds
    assert kinds[-1] == (CHECKPOINT_EXAM, 9)
    exam_cp = cps[-1]
    assert set(exam_cp.topic_ids) == {a.topic_id for a in acts}
    assert exam_cp.scheduled_date < exam
    topic_a = next(c for c in cps if c.kind == CHECKPOINT_TOPIC)
    assert topic_a.after_session_id == next(
        s.id for s in result.sessions if s.activity_id == "act-1")
    assert [c.id for c in cps] == [f"chk-{i}" for i in range(1, len(cps) + 1)]
    assert [c.scheduled_date for c in cps] == sorted(c.scheduled_date for c in cps)


def test_weekly_checkpoint_skipped_on_pre_exam_day_and_none_without_sessions():
    exam = START + timedelta(days=7)  # last study day 6 = first weekly day
    result = schedule_activities(activities(("A", [30])), START, exam)
    cps = build_checkpoints(result.sessions, START, exam)
    assert [c.kind for c in cps if c.day == 6] == [CHECKPOINT_EXAM]
    assert build_checkpoints([], START, exam) == []


def test_serialization_is_json_safe():
    import json

    result = schedule_activities(activities(("A", [30])), START, START + timedelta(days=9))
    cps = build_checkpoints(result.sessions, START, START + timedelta(days=9))
    json.dumps([session_to_dict(s) for s in result.sessions])
    data = [checkpoint_to_dict(c) for c in cps]
    json.dumps(data)
    assert data[0]["scheduled_date"] == START.isoformat()


# --------------------------------------------------------------------------- #
# Nodes
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_nodes_use_clock_and_parse_dates():
    state = {"activities": activities(("A", [30]), ("B", [30])),
             "exam_date": (START + timedelta(days=14)).isoformat(), "warnings": ["w"]}
    update = await schedule_spaced_repetition(state, Deps())
    assert update["start_date"] == START
    assert update["exam_date"] == START + timedelta(days=14)
    assert update["last_study_date"] == START + timedelta(days=13)
    assert update["unscheduled_activities"] == []
    assert update["warnings"][0] == "w"
    state.update(update)
    cp = await add_checkpoints(state, Deps())
    assert cp["checkpoints"][-1].kind == CHECKPOINT_EXAM
    assert cp["estimated_completion_date"] == START + timedelta(days=13)


@pytest.mark.asyncio
async def test_unscheduled_topics_get_no_topic_checkpoint():
    state = {"activities": activities(("A", [60]), ("B", [60])), "start_date": START,
             "exam_date": START + timedelta(days=1), "daily_minutes": 60}
    state.update(await schedule_spaced_repetition(state, Deps()))
    assert [a.topic_name for a in state["unscheduled_activities"]] == ["B"]
    state.update(await add_checkpoints(state, Deps()))
    topic_cps = [c for c in state["checkpoints"] if c.kind == CHECKPOINT_TOPIC]
    assert [c.topic_ids for c in topic_cps] == [(uuid.uuid5(uuid.NAMESPACE_DNS, "A"),)]


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [
    {"start_date": "not a date"},
    {"daily_minutes": 0},
    {"daily_minutes": True},
    {"activities": ["x"]},
    {"scheduling_config": {"review_minutes": 5}},
])
async def test_invalid_scheduling_inputs(bad):
    state: dict = {"activities": [], **bad}
    assert (await schedule_spaced_repetition(state, Deps()))["error"] == MSG_INVALID_REQUEST


@pytest.mark.asyncio
async def test_exam_before_start_is_an_error_and_error_short_circuits():
    state = {"activities": [], "start_date": START, "exam_date": START - timedelta(days=1)}
    assert (await schedule_spaced_repetition(state, Deps()))["error"] == MSG_EXAM_DATE_PASSED
    assert await schedule_spaced_repetition({"error": "x"}, Deps()) == {}
    assert await add_checkpoints({"error": "x"}, Deps()) == {}


def test_config_validation():
    with pytest.raises(ValueError):
        SchedulingConfig(review_intervals=(3, 1))
    with pytest.raises(ValueError):
        SchedulingConfig(review_intervals=(0, 1))
    with pytest.raises(ValueError):
        SchedulingConfig(default_daily_minutes=120, max_daily_minutes=60)


def test_review_minutes_zero_disables_reviews():
    result = schedule_activities(activities(("A", [30])), START,
                                 config=SchedulingConfig(review_minutes=0))
    assert [s.kind for s in result.sessions] == [KIND_ACTIVITY]

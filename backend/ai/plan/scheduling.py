"""Calendar scheduling with spaced repetition and progress checkpoints
(task 17.4, Req 6.5; checkpoints support plan updates, Req 6.4).

Placing activities (``schedule_activities``)
--------------------------------------------
Days are numbered from ``start_date`` (day 0). Activities
(``PlannedActivity`` from ``backend.ai.plan.activities``) are placed in
plan order with a forward-only cursor, so the study order (priority and
prerequisites, Req 6.6) is kept: an activity goes on the cursor day when it
fits in the day's remaining capacity, otherwise the cursor moves to the
next day. A day with nothing on it takes any activity, so an activity
longer than the daily capacity still gets a day of its own.

Daily capacity:

* ``daily_minutes`` when given (an explicit limit);
* else, without an exam date, ``SchedulingConfig.default_daily_minutes``;
* else ``max(default_daily_minutes, ceil(activity minutes / study days))``
  capped at ``max_daily_minutes``. The default daily time is kept when it
  is enough, which front-loads the study so the spaced reviews have room
  before the exam. When reviews push activities past the last study day,
  the capacity grows by ``capacity_step`` up to ``max_daily_minutes``.
  A capacity above the default adds ``MSG_HIGH_DAILY_LOAD``.

Spaced reviews (SM-2 style)
---------------------------
When the last activity of a topic is placed (the topic's first full pass
is done, on its "anchor" day), short review sessions
(``ActivityType.REVIEW``, ``review_minutes`` each, ``kind="spaced_review"``)
are booked ``review_intervals`` days later (default 1, 3, 7, 14). Reviews
are pinned to their day and use its capacity, so later activities fill in
around them (a review can therefore push the next activity to the next
day). When the due day has no room left for a review (other reviews), it
moves up to ``max_review_delay_days`` later (never past the last study
day; later rather than earlier, since a slightly longer gap does less harm
to spacing than a shorter one); with no room in that window it stays on
the due day, which is then listed in ``ScheduleResult.overbooked_days``.
``interval_days`` is the actual distance from the anchor day. Reviews are anchored on the completion day rather than on the
topic's first activity because a review in the middle of the topic's own
study block repeats material the student is still learning. Topics whose
last activity could not be scheduled get no reviews. ``review_minutes=0``
disables spaced reviews.

Exam date
---------
Nothing is scheduled after the exam. The last study day is the day before
``exam_date`` (or the exam day itself when the exam is on ``start_date`` or
``study_on_exam_day`` is set). Reviews due after the last study day are
dropped; when ``compress_reviews`` is on (default) and the topic has no
review on the last study day yet, one compressed review is put on that day
so every topic finished before it gets a final pass before the exam
(``compressed=True``, ``interval_days`` = actual distance). Both are
reported in ``MSG_REVIEWS_DROPPED``. Activities that do not fit before the
exam go to ``unscheduled`` (with ``MSG_NOT_ENOUGH_TIME``); since the cursor
only moves forward, these are the tail of the plan.

Within a day, spaced reviews come first (warm-up), then activities in plan
order. Sessions get ids ``ses-1``.. in that order.

Checkpoints (``build_checkpoints``)
-----------------------------------
Checkpoints are reassessment points (a short quiz whose results feed plan
updates, Req 6.4). They are not ``StudyActivity`` rows (``ActivityType`` has
no checkpoint value), so they are kept in their own list and do not use
daily capacity:

* ``topic_quiz``: on the day a topic's activities are done, after its last
  activity session (not for topics with unscheduled activities);
* ``weekly_review``: every ``checkpoint_interval_days`` (day 6, 13, ..) up
  to the last session day, over the topics studied so far; skipped on the
  pre-exam day;
* ``pre_exam``: on the last study day before the exam, over all scheduled
  topics.

State contract
--------------
Inputs: ``activities`` (``list[PlannedActivity]``), ``materials``
(optional, citations for review sessions), ``start_date`` (``date`` or ISO
string; default ``deps.clock()``, else today), ``exam_date`` (optional,
must not be before ``start_date``), ``daily_minutes`` (optional int > 0),
``scheduling_config`` (optional; else ``deps.scheduling_config``).

``schedule_spaced_repetition`` writes ``start_date``, ``exam_date``
(normalized), ``schedule`` (``list[ScheduledSession]`` by date),
``unscheduled_activities``, ``daily_capacity_minutes``,
``last_study_date`` (None without exam), ``estimated_completion_date`` and
``warnings``. ``add_checkpoints`` writes ``checkpoints``
(``list[Checkpoint]`` by date) and moves ``estimated_completion_date`` to
the last checkpoint when later. Both do nothing when ``error`` is set and
never touch the database.
"""

from __future__ import annotations

import math
import uuid
from collections import defaultdict
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from functools import partial
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence

from backend.ai.plan.activities import PlannedActivity
from backend.ai.prompts.feedback_templates import merge_citations
from backend.ai.prompts.recommendation_templates import sources_list
from backend.core.logging import get_logger
from backend.models.analytics import ActivityType

logger = get_logger(__name__)

MSG_INVALID_REQUEST = "Invalid revision plan request."
MSG_EXAM_DATE_PASSED = "The exam date must not be before the plan start date."
MSG_NOT_ENOUGH_TIME = (
    "There is not enough time before the exam: {count} activity(ies) ({minutes} min) "
    "could not be scheduled. Increase the daily study time or start earlier."
)
MSG_HIGH_DAILY_LOAD = (
    "Finishing before the exam needs about {minutes} minutes of study per day."
)
MSG_REVIEWS_DROPPED = (
    "{dropped} spaced review(s) would fall after the exam and were dropped; "
    "{compressed} final review(s) were moved to {date}."
)

KIND_ACTIVITY = "activity"
KIND_SPACED_REVIEW = "spaced_review"
CHECKPOINT_TOPIC = "topic_quiz"
CHECKPOINT_WEEKLY = "weekly_review"
CHECKPOINT_EXAM = "pre_exam"
_CHECKPOINT_ORDER = {CHECKPOINT_TOPIC: 0, CHECKPOINT_WEEKLY: 1, CHECKPOINT_EXAM: 2}

# User-facing text. Replace the values to localize.
SCHEDULE_TEMPLATES: dict[str, str] = {
    "unknown_topic": "this topic",
    "review_title": "Spaced review {n} of {topic}",
    "review_description": (
        "Recall the key points of {topic} from memory, then check them against "
        "your materials."
    ),
    "review_description_sources": (
        "Recall the key points of {topic} from memory, then check them against:\n{sources}"
    ),
    "topic_checkpoint_title": "Checkpoint: quiz on {topic}",
    "topic_checkpoint_description": (
        "Take a short quiz on {topic} to measure your progress; the results update your plan."
    ),
    "weekly_checkpoint_title": "Weekly progress check",
    "weekly_checkpoint_description": (
        "Take a mixed quiz on the {count} topic(s) studied so far; the results update "
        "your plan."
    ),
    "exam_checkpoint_title": "Final check before the exam",
    "exam_checkpoint_description": (
        "Take a mixed quiz on all {count} planned topic(s) to find what still needs a "
        "quick review before the exam on {exam_date}."
    ),
}


def _t(key: str, **values: Any) -> str:
    return SCHEDULE_TEMPLATES[key].format(**values) if values else SCHEDULE_TEMPLATES[key]


# --------------------------------------------------------------------------- #
# Configuration and data types
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SchedulingConfig:
    review_intervals: tuple[int, ...] = (1, 3, 7, 14)  # days after the anchor day
    review_minutes: int = 10  # per spaced review; 0 disables reviews
    max_review_delay_days: int = 2  # a review may move this much later when its day is full
    default_daily_minutes: int = 60
    max_daily_minutes: int = 240  # cap for the derived capacity
    capacity_step: int = 10
    study_on_exam_day: bool = False
    compress_reviews: bool = True
    max_review_citations: int = 3
    checkpoint_interval_days: int = 7  # 0 disables weekly checkpoints
    topic_checkpoint_minutes: int = 10
    weekly_checkpoint_minutes: int = 20
    exam_checkpoint_minutes: int = 30

    def __post_init__(self) -> None:
        iv = self.review_intervals
        if any(isinstance(d, bool) or not isinstance(d, int) or d < 1 for d in iv):
            raise ValueError("review_intervals must be positive ints")
        if list(iv) != sorted(set(iv)):
            raise ValueError("review_intervals must be strictly increasing")
        if self.default_daily_minutes < 1 or self.capacity_step < 1:
            raise ValueError("default_daily_minutes and capacity_step must be >= 1")
        if self.max_daily_minutes < self.default_daily_minutes:
            raise ValueError("max_daily_minutes must be >= default_daily_minutes")
        if min(self.review_minutes, self.max_review_delay_days, self.max_review_citations,
               self.checkpoint_interval_days,
               self.topic_checkpoint_minutes, self.weekly_checkpoint_minutes,
               self.exam_checkpoint_minutes) < 0:
            raise ValueError("Scheduling limits must be >= 0")


DEFAULT_SCHEDULING_CONFIG = SchedulingConfig()


@dataclass(frozen=True)
class ScheduledSession:
    id: str  # ses-1.. in schedule order
    scheduled_date: date
    day: int  # 0-based offset from start_date
    kind: str  # activity | spaced_review
    activity_type: ActivityType
    topic_id: uuid.UUID
    topic_name: Optional[str]
    estimated_minutes: int
    title: str
    description: str
    activity_id: Optional[str] = None  # the PlannedActivity (kind=activity)
    repetition: int = 0  # 0: activity; n: n-th spaced review of the topic
    interval_days: Optional[int] = None  # days after the topic's anchor day
    compressed: bool = False  # moved earlier because of the exam
    citations: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class Checkpoint:
    id: str  # chk-1..
    scheduled_date: date
    day: int
    kind: str  # topic_quiz | weekly_review | pre_exam
    topic_ids: tuple[uuid.UUID, ...]
    title: str
    description: str
    estimated_minutes: int
    after_session_id: Optional[str] = None


@dataclass(frozen=True)
class ScheduleResult:
    sessions: list[ScheduledSession]
    unscheduled: list[PlannedActivity]
    daily_capacity: int
    last_day: Optional[int]  # last study day offset; None without exam
    dropped_reviews: int = 0
    compressed_reviews: int = 0
    warnings: list[str] = field(default_factory=list)
    # day offsets whose planned minutes exceed daily_capacity (stacked reviews,
    # or a single activity longer than the capacity)
    overbooked_days: list[int] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Scheduling
# --------------------------------------------------------------------------- #


def last_study_day(start: date, exam: Optional[date],
                   config: SchedulingConfig = DEFAULT_SCHEDULING_CONFIG) -> Optional[int]:
    """Offset of the last day with sessions; None without an exam date."""
    if exam is None:
        return None
    days = (exam - start).days
    if days < 0:
        raise ValueError("exam_date is before start_date")
    return days if days == 0 or config.study_on_exam_day else days - 1


def review_days(anchor: int, last_day: Optional[int],
                config: SchedulingConfig = DEFAULT_SCHEDULING_CONFIG
                ) -> tuple[list[tuple[int, int, bool]], int]:
    """``([(day, interval, compressed)], dropped)`` for a topic done on ``anchor``."""
    if config.review_minutes <= 0:
        return [], 0
    kept: list[tuple[int, int, bool]] = []
    dropped = 0
    for interval in config.review_intervals:
        day = anchor + interval
        if last_day is not None and day > last_day:
            dropped += 1
        else:
            kept.append((day, interval, False))
    if (dropped and config.compress_reviews and last_day is not None and anchor < last_day
            and (not kept or kept[-1][0] < last_day)):
        kept.append((last_day, last_day - anchor, True))
    return kept, dropped


def _review_session(a: PlannedActivity, day: int, n: int, interval: int, compressed: bool,
                    citations: Sequence[Mapping[str, Any]], minutes: int) -> ScheduledSession:
    topic = a.topic_name or _t("unknown_topic")
    cites = tuple(citations)
    text = (_t("review_description_sources", topic=topic, sources=sources_list(cites))
            if cites else _t("review_description", topic=topic))
    return ScheduledSession(
        id="", scheduled_date=date.min, day=day, kind=KIND_SPACED_REVIEW,
        activity_type=ActivityType.REVIEW, topic_id=a.topic_id, topic_name=a.topic_name,
        estimated_minutes=minutes, title=_t("review_title", n=n, topic=topic),
        description=text, repetition=n, interval_days=interval, compressed=compressed,
        citations=cites,
    )


def _review_citations(materials: Mapping[uuid.UUID, Any], topic_id: uuid.UUID,
                      limit: int) -> tuple[dict[str, Any], ...]:
    cites = getattr(materials.get(topic_id), "citations", None) or ()
    return tuple(merge_citations([], list(cites)[:limit])) if limit else ()


def _place(activities: Sequence[PlannedActivity], capacity: int, last_day: Optional[int],
           config: SchedulingConfig, materials: Mapping[uuid.UUID, Any]):
    used: dict[int, int] = defaultdict(int)
    last_index = {a.topic_id: i for i, a in enumerate(activities)}
    placed: list[tuple[int, int, int, ScheduledSession]] = []  # (day, group, seq, session)
    unscheduled: list[PlannedActivity] = []
    dropped = compressed = 0
    day = 0
    for i, a in enumerate(activities):
        if unscheduled:
            unscheduled.append(a)
            continue
        while used[day] and used[day] + a.estimated_minutes > capacity:
            day += 1
        if last_day is not None and day > last_day:
            unscheduled.append(a)
            continue
        used[day] += a.estimated_minutes
        placed.append((day, 1, len(placed), ScheduledSession(
            id="", scheduled_date=date.min, day=day, kind=KIND_ACTIVITY,
            activity_type=a.activity_type, topic_id=a.topic_id, topic_name=a.topic_name,
            estimated_minutes=a.estimated_minutes, title=a.title, description=a.description,
            activity_id=a.id, citations=tuple(a.citations),
        )))
        if last_index[a.topic_id] != i:
            continue
        days, n_dropped = review_days(day, last_day, config)
        dropped += n_dropped
        cites = _review_citations(materials, a.topic_id, config.max_review_citations)
        for n, (due, interval, is_compressed) in enumerate(days, 1):
            review_day = _review_slot(due, used, capacity, last_day, config)
            compressed += is_compressed
            used[review_day] += config.review_minutes
            placed.append((review_day, 0, len(placed), _review_session(
                a, review_day, n, interval + review_day - due, is_compressed, cites,
                config.review_minutes)))
    return placed, unscheduled, dropped, compressed


def _review_slot(due: int, used: Mapping[int, int], capacity: int, last_day: Optional[int],
                 config: SchedulingConfig) -> int:
    """First day from ``due`` (up to ``max_review_delay_days`` later, not past the
    last study day) with room for a review; else ``due`` (overbooked)."""
    limit = due + config.max_review_delay_days
    if last_day is not None:
        limit = min(limit, last_day)
    for d in range(due, limit + 1):
        if used.get(d, 0) + config.review_minutes <= capacity:
            return d
    return due


def schedule_activities(
    activities: Sequence[PlannedActivity],
    start_date: date,
    exam_date: Optional[date] = None,
    daily_minutes: Optional[int] = None,
    config: SchedulingConfig = DEFAULT_SCHEDULING_CONFIG,
    materials: Optional[Mapping[uuid.UUID, Any]] = None,
) -> ScheduleResult:
    """Activities and spaced reviews on calendar days (see module docstring)."""
    if daily_minutes is not None and daily_minutes < 1:
        raise ValueError("daily_minutes must be >= 1")
    last_day = last_study_day(start_date, exam_date, config)
    mats = materials or {}
    acts = list(activities)
    if daily_minutes is not None:
        capacity, derived = daily_minutes, False
    elif last_day is None:
        capacity, derived = config.default_daily_minutes, False
    else:
        need = math.ceil(sum(a.estimated_minutes for a in acts) / (last_day + 1))
        capacity = min(max(config.default_daily_minutes, need), config.max_daily_minutes)
        derived = True
    placed, unscheduled, dropped, compressed = _place(acts, capacity, last_day, config, mats)
    while derived and unscheduled and capacity < config.max_daily_minutes:
        capacity = min(config.max_daily_minutes, capacity + config.capacity_step)
        placed, unscheduled, dropped, compressed = _place(acts, capacity, last_day, config,
                                                          mats)

    placed.sort(key=lambda p: (p[0], p[1], p[2]))
    sessions = [replace(s, id=f"ses-{n}", scheduled_date=start_date + timedelta(days=d))
                for n, (d, _, _, s) in enumerate(placed, 1)]
    warnings: list[str] = []
    if derived and capacity > config.default_daily_minutes:
        warnings.append(MSG_HIGH_DAILY_LOAD.format(minutes=capacity))
    if unscheduled:
        warnings.append(MSG_NOT_ENOUGH_TIME.format(
            count=len(unscheduled), minutes=sum(a.estimated_minutes for a in unscheduled)))
    if dropped and last_day is not None:
        warnings.append(MSG_REVIEWS_DROPPED.format(
            dropped=dropped, compressed=compressed,
            date=(start_date + timedelta(days=last_day)).isoformat()))
    per_day: dict[int, int] = defaultdict(int)
    for s in sessions:
        per_day[s.day] += s.estimated_minutes
    overbooked = sorted(d for d, m in per_day.items() if m > capacity)
    return ScheduleResult(sessions, unscheduled, capacity, last_day, dropped, compressed,
                          warnings, overbooked)


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #


def build_checkpoints(
    sessions: Sequence[ScheduledSession],
    start_date: date,
    exam_date: Optional[date] = None,
    config: SchedulingConfig = DEFAULT_SCHEDULING_CONFIG,
    incomplete_topic_ids: Sequence[uuid.UUID] = (),
) -> list[Checkpoint]:
    """Topic, weekly and pre-exam checkpoints (see module docstring).

    Topics in ``incomplete_topic_ids`` (some activities unscheduled) get no
    ``topic_quiz``; the weekly and pre-exam checkpoints still cover them.
    """
    if not sessions:
        return []
    ordered = list(sessions)  # schedule order: by day, then within the day
    position = {id(s): i for i, s in enumerate(ordered)}
    ordered.sort(key=lambda s: (s.day, position[id(s)]))
    last_day = last_study_day(start_date, exam_date, config)
    skip = set(incomplete_topic_ids)
    drafts: list[tuple[int, str, tuple[uuid.UUID, ...], str, str, int, Optional[str]]] = []

    last_activity: dict[uuid.UUID, int] = {}  # topic -> index of its last activity
    for i, s in enumerate(ordered):
        if s.kind == KIND_ACTIVITY:
            last_activity[s.topic_id] = i
    for tid, i in sorted(last_activity.items(), key=lambda kv: kv[1]):
        if tid in skip:
            continue
        s = ordered[i]
        topic = s.topic_name or _t("unknown_topic")
        drafts.append((s.day, CHECKPOINT_TOPIC, (tid,),
                       _t("topic_checkpoint_title", topic=topic),
                       _t("topic_checkpoint_description", topic=topic),
                       config.topic_checkpoint_minutes, s.id))

    def until(day: int) -> tuple[tuple[uuid.UUID, ...], Optional[str]]:
        before = [s for s in ordered if s.day <= day]
        topics = tuple(dict.fromkeys(s.topic_id for s in before if s.kind == KIND_ACTIVITY))
        return topics, before[-1].id if before else None

    step = config.checkpoint_interval_days
    if step > 0:
        for day in range(step - 1, ordered[-1].day + 1, step):
            if day == last_day:
                continue  # the pre-exam checkpoint covers this day
            topics, after = until(day)
            if topics:
                drafts.append((day, CHECKPOINT_WEEKLY, topics, _t("weekly_checkpoint_title"),
                               _t("weekly_checkpoint_description", count=len(topics)),
                               config.weekly_checkpoint_minutes, after))
    if last_day is not None and exam_date is not None:
        topics, after = until(last_day)  # every session is on or before last_day
        drafts.append((last_day, CHECKPOINT_EXAM, topics, _t("exam_checkpoint_title"),
                       _t("exam_checkpoint_description", count=len(topics),
                          exam_date=exam_date.isoformat()),
                       config.exam_checkpoint_minutes, after))

    drafts.sort(key=lambda d: (d[0], _CHECKPOINT_ORDER[d[1]]))
    return [
        Checkpoint(id=f"chk-{n}", scheduled_date=start_date + timedelta(days=day), day=day,
                   kind=kind, topic_ids=topics, title=title, description=text,
                   estimated_minutes=minutes, after_session_id=after)
        for n, (day, kind, topics, title, text, minutes, after) in enumerate(drafts, 1)
    ]


# --------------------------------------------------------------------------- #
# Serialization
# --------------------------------------------------------------------------- #


def session_to_dict(s: ScheduledSession) -> dict[str, Any]:
    """JSON-safe form for ``RevisionPlan.plan_data``."""
    return {
        "id": s.id, "scheduled_date": s.scheduled_date.isoformat(), "day": s.day,
        "kind": s.kind, "activity_type": s.activity_type.value, "topic_id": str(s.topic_id),
        "topic_name": s.topic_name, "estimated_minutes": s.estimated_minutes,
        "title": s.title, "description": s.description, "activity_id": s.activity_id,
        "repetition": s.repetition, "interval_days": s.interval_days,
        "compressed": s.compressed, "citations": [dict(c) for c in s.citations],
    }


def checkpoint_to_dict(c: Checkpoint) -> dict[str, Any]:
    return {
        "id": c.id, "scheduled_date": c.scheduled_date.isoformat(), "day": c.day,
        "kind": c.kind, "topic_ids": [str(t) for t in c.topic_ids], "title": c.title,
        "description": c.description, "estimated_minutes": c.estimated_minutes,
        "after_session_id": c.after_session_id,
    }


# --------------------------------------------------------------------------- #
# Workflow nodes
# --------------------------------------------------------------------------- #


def parse_date(value: Any) -> Optional[date]:
    """``date``, ``datetime`` (its date) or ISO ``YYYY-MM-DD`` string; None stays None."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return date.fromisoformat(value.strip())
    raise TypeError("dates must be date objects or ISO strings")


def _scheduling_config(state: Mapping[str, Any], deps: Any) -> SchedulingConfig:
    cfg = state.get("scheduling_config") or getattr(deps, "scheduling_config", None)
    if cfg is None:
        return DEFAULT_SCHEDULING_CONFIG
    if not isinstance(cfg, SchedulingConfig):
        raise TypeError("scheduling_config must be a SchedulingConfig")
    return cfg


def _today(deps: Any) -> date:
    clock = getattr(deps, "clock", None)
    return parse_date(clock()) if clock is not None else date.today()  # type: ignore[return-value]


async def schedule_spaced_repetition(state: Mapping[str, Any], deps: Any = None
                                     ) -> dict[str, Any]:
    """Put activities and SM-2 spaced reviews on calendar days (Req 6.5)."""
    if state.get("error"):
        return {}
    try:
        cfg = _scheduling_config(state, deps)
        start = parse_date(state.get("start_date")) or _today(deps)
        exam = parse_date(state.get("exam_date"))
        daily = state.get("daily_minutes")
        if daily is not None and (isinstance(daily, bool) or not isinstance(daily, int)
                                  or daily < 1):
            raise ValueError("daily_minutes must be a positive int")
        activities = list(state.get("activities") or [])
        if not all(isinstance(a, PlannedActivity) for a in activities):
            raise TypeError("activities must be PlannedActivity items")
    except (ValueError, TypeError, AttributeError):
        return {"error": MSG_INVALID_REQUEST}
    if exam is not None and exam < start:
        return {"error": MSG_EXAM_DATE_PASSED}

    result = schedule_activities(activities, start, exam, daily, cfg,
                                 state.get("materials") or {})
    last = result.last_day
    end = max((s.scheduled_date for s in result.sessions), default=None)
    if result.unscheduled:
        logger.warning("Revision plan does not fit before the exam",
                       extra={"user_id": str(state.get("user_id")),
                              "unscheduled": len(result.unscheduled)})
    update: dict[str, Any] = {
        "start_date": start, "exam_date": exam, "schedule": result.sessions,
        "unscheduled_activities": result.unscheduled,
        "daily_capacity_minutes": result.daily_capacity,
        "last_study_date": start + timedelta(days=last) if last is not None else None,
        "estimated_completion_date": end,
    }
    if result.warnings:
        update["warnings"] = list(state.get("warnings") or []) + result.warnings
    return update


async def add_checkpoints(state: Mapping[str, Any], deps: Any = None) -> dict[str, Any]:
    """Progress checkpoints for later plan updates (Req 6.4)."""
    if state.get("error"):
        return {}
    try:
        cfg = _scheduling_config(state, deps)
        start = parse_date(state.get("start_date")) or _today(deps)
        exam = parse_date(state.get("exam_date"))
        sessions = list(state.get("schedule") or [])
        if not all(isinstance(s, ScheduledSession) for s in sessions):
            raise TypeError("schedule must be ScheduledSession items")
        incomplete = [a.topic_id for a in state.get("unscheduled_activities") or ()]
        checkpoints = build_checkpoints(sessions, start, exam, cfg, incomplete)
    except (ValueError, TypeError, AttributeError):
        return {"error": MSG_INVALID_REQUEST}
    end = parse_date(state.get("estimated_completion_date"))
    for c in checkpoints:
        if end is None or c.scheduled_date > end:
            end = c.scheduled_date
    return {"checkpoints": checkpoints, "estimated_completion_date": end}


NodeFn = Callable[[Mapping[str, Any]], Awaitable[dict[str, Any]]]


def make_scheduling_nodes(deps: Any) -> dict[str, NodeFn]:
    """``{"schedule_spaced_repetition": ..., "add_checkpoints": ...}`` bound to ``deps``."""
    return {
        "schedule_spaced_repetition": partial(schedule_spaced_repetition, deps=deps),
        "add_checkpoints": partial(add_checkpoints, deps=deps),
    }


__all__ = [
    "CHECKPOINT_EXAM", "CHECKPOINT_TOPIC", "CHECKPOINT_WEEKLY", "Checkpoint",
    "DEFAULT_SCHEDULING_CONFIG", "KIND_ACTIVITY", "KIND_SPACED_REVIEW", "MSG_EXAM_DATE_PASSED",
    "MSG_HIGH_DAILY_LOAD", "MSG_INVALID_REQUEST", "MSG_NOT_ENOUGH_TIME", "MSG_REVIEWS_DROPPED",
    "SCHEDULE_TEMPLATES", "ScheduleResult", "ScheduledSession", "SchedulingConfig",
    "add_checkpoints", "build_checkpoints", "checkpoint_to_dict", "last_study_day",
    "make_scheduling_nodes", "parse_date", "review_days", "schedule_activities",
    "schedule_spaced_repetition", "session_to_dict",
]

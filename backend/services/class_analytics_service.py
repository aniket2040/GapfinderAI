"""Class-level analytics for teachers (task 22.2, Req 9.1, 9.2, 9.3, 9.4, 9.6).

``ClassAnalyticsService`` aggregates the evaluated quiz answers of the
students enrolled in one of the teacher's classes. It reuses the per-student
analysis code (``backend.ai.gap.performance`` for scores, levels and the
weak / medium / strong thresholds, ``backend.ai.gap.misconceptions`` for
error patterns) and returns plain frozen dataclasses. The routes of task 22.3
turn them into JSON.

Public queries
--------------
``aggregate_class_performance`` (Req 9.1)
    Per topic: students with data, answered count, class mean score, level,
    and the mastery distribution (how many students are weak / medium /
    strong on the topic, by each student's own topic score). Plus the class
    overall score and participation (students with data vs enrolled).
``identify_common_weak_topics`` (Req 9.2)
    Topics where most students struggle, ranked by severity, with the common
    misconceptions behind them (Req 9.6).
``flag_struggling_students`` (Req 9.4)
    Students significantly behind the class average.
``generate_class_report`` (Req 9.6)
    All of the above in one report, loading the data once.

Ownership
---------
All queries go through ``ClassService``: a class that does not exist or
belongs to another teacher raises ``ClassNotFoundError``. Only students
enrolled in the class are read, and only their own rows
(``fetch_topic_answer_records_by_user`` reads each student's own attempts
and questions, in one query per batch of students).

Topic matching across students
------------------------------
Topics belong to one user (``Topic.user_id``), so the same syllabus topic
exists once per student with a different id. Class analytics therefore
match topics by **normalized name**: trimmed, inner whitespace collapsed,
case-insensitive (``normalize_topic_name``). Two topics of one student with
the same normalized name are merged. The displayed name is the most common
spelling in the class (ties: alphabetical). Topic hierarchy and
``full_path`` are not used. Results expose ``topic_key`` (the normalized
name); 22.3 should use it as the topic identifier in responses.

Filters (``DashboardFilters``): ``topic_ids`` are ids of topics owned by
enrolled students; they are resolved to normalized names and then matched
for every student. Unknown ids, and ids of topics owned by anyone outside
the class, are ignored; if none remains the result is empty (an explicit
empty list also gives an empty result). ``since`` / ``until`` (inclusive,
on the attempt time) and ``completed_only`` work as in the dashboard. Naive
datetimes are UTC, offsets are converted to UTC before querying.

Definitions
-----------
Student topic score
    Mean evaluation score (percent) of the student's counted answers on the
    topic, classified with ``classify_topic`` (weak <= 40, strong >= 71,
    otherwise medium; fewer than ``PerformanceConfig.min_answers`` answers is
    ``insufficient_data`` and the student does not count for the topic).
Class topic mean
    Mean of the student topic scores (every student weighs the same, however
    many questions they answered), classified with ``classify_score``.
Class overall score
    Mean of the students' overall scores (each the mean over all of the
    student's counted answers).
Participation
    ``students_with_data`` (at least one counted answer within the filters)
    over ``students_enrolled``.

Privacy (Req 9.3)
-----------------
* Aggregated outputs (``ClassPerformance``, ``CommonWeakTopics``, the report
  body) contain no student id, name or email, and no per-student score.
* ``ClassAnalyticsConfig.min_students_for_topic_stats`` (default 3): a topic
  with fewer students with data has its statistics suppressed
  (``suppressed=True``; mean, level, answered count and mastery
  distribution are ``None``). The same minimum applies to the class overall
  score. A topic is never named as a common weak topic below it. A class of
  one or two students therefore cannot reveal an individual's score through
  these outputs.
* A misconception is reported only when at least
  ``min_students_per_misconception`` (default 3) distinct students show it.
  It carries counts only, no evidence ids. Misconceptions come from the
  existing no-LLM code (grader misconceptions, missing key ideas and
  objective-question heuristics); no LLM is called. Extension point: an
  LLM-based per-student analysis could be merged in
  ``_collect_misconceptions``.
* Limits: a distribution such as "3 of 3 students weak" is still true of each
  student, and comparing two reports with different filters can narrow down
  a group. The thresholds reduce that risk, they do not remove it.
* The one exception is ``flag_struggling_students`` (Req 9.4): the teacher
  needs to know who needs help, so it returns each flagged student's id,
  name and scores. It is a separate result type
  (``contains_individual_data=True``) and the only place in the report that
  carries individual data.

Flagging rule (Req 9.4)
-----------------------
Eligible students have at least ``flag_min_answers`` counted answers
(default 5). Flagging runs only if there are at least
``flag_min_class_size`` eligible students (default 5); otherwise the result
is ``evaluated=False``. The class average is the mean of the eligible
students' overall scores. A student is flagged when
``gap = class_average - score`` is at least ``flag_min_gap_pct`` percentage
points (default 20) and at least ``flag_min_std_devs`` population standard
deviations of the eligible scores (default 1.0; 0 turns that test off).
Flagged students are ordered by gap, largest first.

Common weak topic rule (Req 9.2)
--------------------------------
A topic is a common weak topic when at least ``min_students_for_topic_stats``
students have data and the share of those students whose own topic level is
weak is at least ``weak_share_threshold`` (default 0.5, inclusive). Severity
is ``high`` when the share is at least ``high_severity_share`` (default
0.75), else ``moderate``. Ranking: higher share, lower class mean, more
students, then name.

Errors and retries
------------------
Errors are those of ``ClassService`` (``ClassNotFoundError``,
``InvalidClassRequestError`` for malformed ids or dates,
``ClassUnavailableError`` with ``retryable=True`` after ``max_attempts``
failed attempts); ``user_message`` is safe to show. Unexpected failures are
rolled back and retried with exponential backoff (``sleep`` is injectable);
the clock is injectable (``now``). The service only reads data.
"""

from __future__ import annotations

import asyncio
import statistics
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Iterable, Optional

from fastapi import Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.ai.gap.misconceptions import (
    DEFAULT_MISCONCEPTION_CONFIG,
    MisconceptionConfig,
    dedupe_and_rank,
    fallback_misconceptions,
    fetch_error_records,
    normalize_description,
)
from backend.ai.gap.performance import (
    DEFAULT_CONFIG,
    AnswerRecord,
    PerformanceConfig,
    TopicLevel,
    classify_score,
    classify_topic,
    fetch_topic_answer_records_by_user,
)
from backend.core.logging import get_logger
from backend.database.base import get_db_session
from backend.models.topic import Topic
from backend.models.user import User
from backend.services.class_service import (
    ClassNotFoundError,
    ClassService,
    ClassServiceError,
    ClassUnavailableError,
    IdLike,
    InvalidClassRequestError,
    _parse_id,
)
from backend.services.dashboard_service import (
    DashboardFilters,
    DashboardValidationError,
    _parse_ids,
    _parse_range,
)

logger = get_logger(__name__)

# The filters are the dashboard's: topic_ids, since, until, completed_only.
ClassAnalyticsFilters = DashboardFilters

MSG_INVALID_REQUEST = "The analytics request is invalid. Check the ids and dates."
MSG_INTERNAL = "Class analytics are not available right now. Please try again later."

SEVERITY_HIGH = "high"
SEVERITY_MODERATE = "moderate"

REASON_CLASS_TOO_SMALL = "class_too_small"
UNNAMED_TOPIC = "(unnamed topic)"

_EPS = 1e-9


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ClassAnalyticsConfig:
    """Thresholds and privacy limits of the class analytics."""

    # Privacy (Req 9.3)
    min_students_for_topic_stats: int = 3
    min_students_per_misconception: int = 3
    # Common weak topics (Req 9.2)
    weak_share_threshold: float = 0.5
    high_severity_share: float = 0.75
    max_misconceptions_per_topic: int = 5
    # Struggling students (Req 9.4)
    flag_min_gap_pct: float = 20.0
    flag_min_std_devs: float = 1.0
    flag_min_answers: int = 5
    flag_min_class_size: int = 5
    max_weakest_topics: int = 3

    def __post_init__(self) -> None:
        if self.min_students_for_topic_stats < 2:
            raise ValueError("min_students_for_topic_stats must be >= 2")
        if self.min_students_per_misconception < 2:
            raise ValueError("min_students_per_misconception must be >= 2")
        if not 0 < self.weak_share_threshold <= 1:
            raise ValueError("weak_share_threshold must be in (0, 1]")
        if not self.weak_share_threshold <= self.high_severity_share <= 1:
            raise ValueError("high_severity_share must be in [weak_share_threshold, 1]")
        if self.max_misconceptions_per_topic < 1:
            raise ValueError("max_misconceptions_per_topic must be >= 1")
        if self.flag_min_gap_pct <= 0:
            raise ValueError("flag_min_gap_pct must be > 0")
        if self.flag_min_std_devs < 0:
            raise ValueError("flag_min_std_devs must be >= 0")
        if self.flag_min_answers < 1:
            raise ValueError("flag_min_answers must be >= 1")
        if self.flag_min_class_size < 2:
            raise ValueError("flag_min_class_size must be >= 2")
        if self.max_weakest_topics < 1:
            raise ValueError("max_weakest_topics must be >= 1")


DEFAULT_CLASS_ANALYTICS_CONFIG = ClassAnalyticsConfig()


# --------------------------------------------------------------------------- #
# Result types (aggregated: no student identity or per-student score)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class MasteryDistribution:
    """Students per level on one topic, by each student's own topic score."""

    weak: int
    medium: int
    strong: int
    weak_pct: float
    medium_pct: float
    strong_pct: float


@dataclass(frozen=True)
class ClassTopicStats:
    """Class statistics for one topic. When ``suppressed`` (fewer than the
    minimum number of students), ``answered``, ``mean_score_pct``,
    ``mastery`` are ``None`` and ``level`` is ``insufficient_data``."""

    topic_key: str  # normalized topic name
    topic_name: str
    students_with_data: int
    suppressed: bool
    answered: Optional[int]
    mean_score_pct: Optional[float]
    level: TopicLevel
    mastery: Optional[MasteryDistribution]


@dataclass(frozen=True)
class ClassPerformance:
    """Result of ``aggregate_class_performance`` (Req 9.1)."""

    class_id: uuid.UUID
    generated_at: datetime
    has_data: bool
    students_enrolled: int
    students_with_data: int
    participation_pct: float
    overall_score_pct: Optional[float]  # None when too few students
    overall_level: TopicLevel
    total_answers: Optional[int]  # None when too few students
    topics: list[ClassTopicStats]  # ordered by topic name
    topic_level_counts: dict[TopicLevel, int]  # unsuppressed topics by class level
    suppressed_topics: int
    min_students_for_topic_stats: int


@dataclass(frozen=True)
class ClassMisconception:
    """A misconception shown by several students (counts only)."""

    description: str
    students_affected: int
    occurrences: int  # answers showing it, all students together
    sources: tuple[str, ...]  # "grader" / "heuristic" / "llm"


@dataclass(frozen=True)
class CommonWeakTopic:
    topic_key: str
    topic_name: str
    students_with_data: int
    weak_students: int
    weak_share_pct: float
    class_mean_score_pct: float
    class_level: TopicLevel
    severity: str  # SEVERITY_HIGH / SEVERITY_MODERATE
    misconceptions: list[ClassMisconception]


@dataclass(frozen=True)
class CommonWeakTopics:
    """Result of ``identify_common_weak_topics`` (Req 9.2, 9.6)."""

    class_id: uuid.UUID
    generated_at: datetime
    has_data: bool
    students_enrolled: int
    students_with_data: int
    weak_share_threshold_pct: float
    min_students_for_topic_stats: int
    topics: list[CommonWeakTopic]  # most severe first
    suppressed_topics: int  # topics hidden for lack of students


@dataclass(frozen=True)
class WeakTopicInfo:
    topic_name: str
    score_pct: float
    level: TopicLevel
    answered: int


@dataclass(frozen=True)
class FlaggedStudent:
    """One student well behind the class (individual data, Req 9.4)."""

    student_id: uuid.UUID
    full_name: str
    overall_score_pct: float
    class_average_pct: float
    gap_pct: float  # class average - student score
    gap_std_devs: Optional[float]  # None when the class has no spread
    answered: int
    weakest_topics: list[WeakTopicInfo]


@dataclass(frozen=True)
class FlaggedStudents:
    """Result of ``flag_struggling_students`` (Req 9.4).

    The only result that contains individual student data, which is why it
    is a separate type: ``contains_individual_data`` is always ``True``.
    ``evaluated`` is ``False`` (with ``reason``) when the class is too small.
    """

    class_id: uuid.UUID
    generated_at: datetime
    evaluated: bool
    reason: Optional[str]
    students_enrolled: int
    eligible_students: int
    class_average_pct: Optional[float]
    std_dev_pct: Optional[float]
    min_gap_pct: float
    min_std_devs: float
    min_answers: int
    flagged: list[FlaggedStudent]  # largest gap first
    contains_individual_data: bool = True


@dataclass(frozen=True)
class ReportMisconception:
    topic_key: str
    topic_name: str
    misconception: ClassMisconception


@dataclass(frozen=True)
class ClassReportSummary:
    students_enrolled: int
    students_with_data: int
    participation_pct: float
    overall_score_pct: Optional[float]
    overall_level: TopicLevel
    total_answers: Optional[int]
    topics_analyzed: int
    topics_suppressed: int
    topic_level_counts: dict[TopicLevel, int]
    common_weak_topic_count: int
    flagged_student_count: int  # a count only; the list is in the flagged section


@dataclass(frozen=True)
class ClassReport:
    """Class-level report (Req 9.6).

    Everything except ``flagged_students`` is aggregated and free of
    individual student data.
    """

    class_id: uuid.UUID
    class_name: str
    generated_at: datetime
    has_data: bool
    summary: ClassReportSummary
    topic_mastery: list[ClassTopicStats]
    common_weak_topics: list[CommonWeakTopic]
    common_misconceptions: list[ReportMisconception]
    flagged_students: FlaggedStudents  # individual data, clearly separated
    min_students_for_topic_stats: int
    min_students_per_misconception: int


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _round(value: float) -> float:
    return round(value, 4)


def _mean(values: Iterable[float]) -> Optional[float]:
    items = list(values)
    return _round(sum(items) / len(items)) if items else None


def normalize_topic_name(name: Optional[str]) -> str:
    """Key used to match one topic across students: trimmed, whitespace
    collapsed, case-insensitive."""
    return " ".join(str(name or "").split()).casefold()


@dataclass(frozen=True)
class _StudentTopic:
    key: str
    name: str
    topic_ids: tuple[uuid.UUID, ...]
    answered: int
    score_pct: float
    level: TopicLevel


@dataclass(frozen=True)
class _StudentData:
    student_id: uuid.UUID
    records: tuple[AnswerRecord, ...]
    answered: int
    overall_pct: float
    topics: dict[str, _StudentTopic]


@dataclass(frozen=True)
class _ClassData:
    class_id: uuid.UUID
    class_name: str
    enrolled: int
    students: list[_StudentData]  # students with data only


@dataclass(frozen=True)
class _TopicAgg:
    key: str
    name: str
    students: int  # students with a classified topic score
    answered: int
    mean_pct: float
    level: TopicLevel
    weak: int
    medium: int
    strong: int
    weak_students: tuple[uuid.UUID, ...]
    suppressed: bool


def _build_student(
    student_id: uuid.UUID,
    records: list[AnswerRecord],
    perf: PerformanceConfig,
) -> _StudentData:
    groups: dict[str, list[AnswerRecord]] = defaultdict(list)
    for r in records:
        groups[normalize_topic_name(r.topic_name)].append(r)
    topics: dict[str, _StudentTopic] = {}
    for key, rs in groups.items():
        score = _round(sum(r.score for r in rs) / len(rs) * 100.0)
        names = Counter(r.topic_name or "" for r in rs)
        name = sorted(names, key=lambda n: (-names[n], n))[0].strip() or UNNAMED_TOPIC
        topics[key] = _StudentTopic(
            key=key, name=name,
            topic_ids=tuple(dict.fromkeys(r.topic_id for r in rs)),
            answered=len(rs), score_pct=score,
            level=classify_topic(score, len(rs), perf),
        )
    return _StudentData(
        student_id=student_id, records=tuple(records), answered=len(records),
        overall_pct=_round(sum(r.score for r in records) / len(records) * 100.0),
        topics=topics,
    )


def _aggregate_topics(
    students: list[_StudentData],
    config: ClassAnalyticsConfig,
    perf: PerformanceConfig,
) -> list[_TopicAgg]:
    """One entry per topic with at least one classified student, by name."""
    by_key: dict[str, list[tuple[_StudentData, _StudentTopic]]] = defaultdict(list)
    for s in students:
        for key, st in s.topics.items():
            if st.level is not TopicLevel.INSUFFICIENT_DATA:
                by_key[key].append((s, st))
    out: list[_TopicAgg] = []
    for key, entries in by_key.items():
        spellings = Counter(st.name for _, st in entries)
        name = sorted(spellings, key=lambda n: (-spellings[n], n))[0]
        n = len(entries)
        suppressed = n < config.min_students_for_topic_stats
        mean = _round(sum(st.score_pct for _, st in entries) / n)
        weak = [s.student_id for s, st in entries if st.level is TopicLevel.WEAK]
        out.append(_TopicAgg(
            key=key, name=name, students=n,
            answered=sum(st.answered for _, st in entries), mean_pct=mean,
            level=classify_score(mean, perf), weak=len(weak),
            medium=sum(1 for _, st in entries if st.level is TopicLevel.MEDIUM),
            strong=sum(1 for _, st in entries if st.level is TopicLevel.STRONG),
            weak_students=tuple(weak), suppressed=suppressed,
        ))
    out.sort(key=lambda a: (a.name.lower(), a.key))
    return out


def _pct_of(part: int, whole: int) -> float:
    return _round(part * 100.0 / whole) if whole else 0.0


def _public_topic(agg: _TopicAgg) -> ClassTopicStats:
    if agg.suppressed:
        return ClassTopicStats(
            topic_key=agg.key, topic_name=agg.name, students_with_data=agg.students,
            suppressed=True, answered=None, mean_score_pct=None,
            level=TopicLevel.INSUFFICIENT_DATA, mastery=None)
    return ClassTopicStats(
        topic_key=agg.key, topic_name=agg.name, students_with_data=agg.students,
        suppressed=False, answered=agg.answered, mean_score_pct=agg.mean_pct,
        level=agg.level,
        mastery=MasteryDistribution(
            weak=agg.weak, medium=agg.medium, strong=agg.strong,
            weak_pct=_pct_of(agg.weak, agg.students),
            medium_pct=_pct_of(agg.medium, agg.students),
            strong_pct=_pct_of(agg.strong, agg.students)))


# --------------------------------------------------------------------------- #
# Service
# --------------------------------------------------------------------------- #


class ClassAnalyticsService:
    """Class analytics for one request-scoped ``AsyncSession``."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        config: ClassAnalyticsConfig = DEFAULT_CLASS_ANALYTICS_CONFIG,
        performance_config: PerformanceConfig = DEFAULT_CONFIG,
        misconception_config: MisconceptionConfig = DEFAULT_MISCONCEPTION_CONFIG,
        now: Callable[[], datetime] = _utc_now,
        max_attempts: int = 3,
        retry_base_delay: float = 0.2,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self._session = session
        self._config = config
        self._perf = performance_config
        self._misc = misconception_config
        self._now = now
        self._max_attempts = max_attempts
        self._retry_base_delay = retry_base_delay
        self._sleep = sleep
        self._classes = ClassService(
            session, now=now, max_attempts=max_attempts,
            retry_base_delay=retry_base_delay, sleep=sleep)

    # Req 9.1 ---------------------------------------------------------------

    async def aggregate_class_performance(
        self,
        teacher_id: IdLike,
        class_id: IdLike,
        filters: ClassAnalyticsFilters = ClassAnalyticsFilters(),
    ) -> ClassPerformance:
        """Class-wide topic statistics, mastery distribution and participation.

        Aggregated only; topics with too few students are suppressed.

        Raises:
            ClassNotFoundError: no such class, or it is another teacher's.
            InvalidClassRequestError: malformed ids, topic ids or dates.
            ClassUnavailableError: unexpected failure (``retryable``).
        """
        data = await self._load(teacher_id, class_id, filters)
        return self._performance(data, self._now())

    # Req 9.2, 9.6 ----------------------------------------------------------

    async def identify_common_weak_topics(
        self,
        teacher_id: IdLike,
        class_id: IdLike,
        filters: ClassAnalyticsFilters = ClassAnalyticsFilters(),
        *,
        include_misconceptions: bool = True,
    ) -> CommonWeakTopics:
        """Topics where most students struggle, most severe first.

        With ``include_misconceptions`` each topic lists the misconceptions
        shared by enough students (counts only).

        Raises:
            ClassNotFoundError, InvalidClassRequestError, ClassUnavailableError
            as for ``aggregate_class_performance``.
        """
        data = await self._load(teacher_id, class_id, filters)
        return await self._weak_topics(data, self._now(), include_misconceptions)

    # Req 9.4 ---------------------------------------------------------------

    async def flag_struggling_students(
        self,
        teacher_id: IdLike,
        class_id: IdLike,
        filters: ClassAnalyticsFilters = ClassAnalyticsFilters(),
    ) -> FlaggedStudents:
        """Students significantly behind the class average.

        PRIVACY EXCEPTION: this is the only query that returns individual
        student data (id, name, score, weakest topics). It exists so that the
        teacher can intervene (Req 9.4) and is kept apart from the aggregated
        results. Callers must show it only to the class's teacher.

        Raises:
            ClassNotFoundError, InvalidClassRequestError, ClassUnavailableError
            as for ``aggregate_class_performance``.
        """
        data = await self._load(teacher_id, class_id, filters)
        return await self._flagged(data, self._now())

    # Req 9.6 ---------------------------------------------------------------

    async def generate_class_report(
        self,
        teacher_id: IdLike,
        class_id: IdLike,
        filters: ClassAnalyticsFilters = ClassAnalyticsFilters(),
    ) -> ClassReport:
        """Report with summary, topic mastery distribution, common weak topics,
        common misconceptions, participation and the flagged students.

        The data is loaded once. Only ``flagged_students`` contains
        individual data; the rest is aggregated and privacy-suppressed.

        Raises:
            ClassNotFoundError, InvalidClassRequestError, ClassUnavailableError
            as for ``aggregate_class_performance``.
        """
        data = await self._load(teacher_id, class_id, filters)
        generated_at = self._now()
        performance = self._performance(data, generated_at)
        weak = await self._weak_topics(data, generated_at, True)
        flagged = await self._flagged(data, generated_at)
        misconceptions = [
            ReportMisconception(t.topic_key, t.topic_name, m)
            for t in weak.topics for m in t.misconceptions
        ]
        misconceptions.sort(key=lambda r: (
            -r.misconception.students_affected, -r.misconception.occurrences,
            r.topic_name.lower(), r.misconception.description.lower()))
        summary = ClassReportSummary(
            students_enrolled=performance.students_enrolled,
            students_with_data=performance.students_with_data,
            participation_pct=performance.participation_pct,
            overall_score_pct=performance.overall_score_pct,
            overall_level=performance.overall_level,
            total_answers=performance.total_answers,
            topics_analyzed=len(performance.topics) - performance.suppressed_topics,
            topics_suppressed=performance.suppressed_topics,
            topic_level_counts=performance.topic_level_counts,
            common_weak_topic_count=len(weak.topics),
            flagged_student_count=len(flagged.flagged),
        )
        return ClassReport(
            class_id=data.class_id,
            class_name=data.class_name,
            generated_at=generated_at,
            has_data=performance.has_data,
            summary=summary,
            topic_mastery=performance.topics,
            common_weak_topics=weak.topics,
            common_misconceptions=misconceptions,
            flagged_students=flagged,
            min_students_for_topic_stats=self._config.min_students_for_topic_stats,
            min_students_per_misconception=self._config.min_students_per_misconception,
        )

    # Builders --------------------------------------------------------------

    def _performance(self, data: _ClassData, generated_at: datetime) -> ClassPerformance:
        cfg = self._config
        aggs = _aggregate_topics(data.students, cfg, self._perf)
        with_data = len(data.students)
        enough = with_data >= cfg.min_students_for_topic_stats
        overall = _mean(s.overall_pct for s in data.students) if enough else None
        counts = {level: 0 for level in TopicLevel}
        for a in aggs:
            if not a.suppressed:
                counts[a.level] += 1
        return ClassPerformance(
            class_id=data.class_id,
            generated_at=generated_at,
            has_data=with_data > 0,
            students_enrolled=data.enrolled,
            students_with_data=with_data,
            participation_pct=_pct_of(with_data, data.enrolled),
            overall_score_pct=overall,
            overall_level=(classify_score(overall, self._perf)
                           if overall is not None else TopicLevel.INSUFFICIENT_DATA),
            total_answers=sum(s.answered for s in data.students) if enough else None,
            topics=[_public_topic(a) for a in aggs],
            topic_level_counts=counts,
            suppressed_topics=sum(1 for a in aggs if a.suppressed),
            min_students_for_topic_stats=cfg.min_students_for_topic_stats,
        )

    async def _weak_topics(
        self, data: _ClassData, generated_at: datetime, include_misconceptions: bool
    ) -> CommonWeakTopics:
        cfg = self._config
        aggs = _aggregate_topics(data.students, cfg, self._perf)
        common = [
            a for a in aggs
            if not a.suppressed
            and a.weak / a.students >= cfg.weak_share_threshold - _EPS
        ]
        common.sort(key=lambda a: (-(a.weak / a.students), a.mean_pct, -a.students,
                                   a.name.lower(), a.key))
        found: dict[str, list[ClassMisconception]] = {}
        if include_misconceptions and common:
            found = await self._with_retries(
                lambda: self._collect_misconceptions(data, common), ref="misconceptions")
        topics = [
            CommonWeakTopic(
                topic_key=a.key, topic_name=a.name,
                students_with_data=a.students, weak_students=a.weak,
                weak_share_pct=_pct_of(a.weak, a.students),
                class_mean_score_pct=a.mean_pct, class_level=a.level,
                severity=(SEVERITY_HIGH
                          if a.weak / a.students >= cfg.high_severity_share - _EPS
                          else SEVERITY_MODERATE),
                misconceptions=found.get(a.key, []),
            )
            for a in common
        ]
        return CommonWeakTopics(
            class_id=data.class_id,
            generated_at=generated_at,
            has_data=bool(data.students),
            students_enrolled=data.enrolled,
            students_with_data=len(data.students),
            weak_share_threshold_pct=_round(cfg.weak_share_threshold * 100.0),
            min_students_for_topic_stats=cfg.min_students_for_topic_stats,
            topics=topics,
            suppressed_topics=sum(1 for a in aggs if a.suppressed),
        )

    async def _collect_misconceptions(
        self, data: _ClassData, common: list[_TopicAgg]
    ) -> dict[str, list[ClassMisconception]]:
        """Misconceptions per common weak topic, shared by enough students.

        For each student who is weak on the topic, the existing error-record
        code finds their misconceptions (no LLM). Equal descriptions
        (``normalize_description``) are then counted across students; only
        those shown by ``min_students_per_misconception`` students are kept,
        as counts without any evidence ids.
        Extension point: merge LLM findings here.
        """
        cfg = self._config
        students = {s.student_id: s for s in data.students}
        result: dict[str, list[ClassMisconception]] = {}
        # (topic key, normalized description) -> students / occurrences / texts
        people: dict[tuple[str, str], set[uuid.UUID]] = defaultdict(set)
        counts: dict[tuple[str, str], int] = defaultdict(int)
        texts: dict[tuple[str, str], Counter] = defaultdict(Counter)
        sources: dict[tuple[str, str], set[str]] = defaultdict(set)
        for agg in common:
            for sid in agg.weak_students:
                student = students[sid]
                topic = student.topics[agg.key]
                errors = await fetch_error_records(
                    self._session, sid, student.records, topic.topic_ids,
                    self._misc.max_errors_per_topic)
                found = []
                for tid in topic.topic_ids:
                    found += fallback_misconceptions(tid, errors.get(tid, []), topic.name)
                for m in dedupe_and_rank(found):
                    key = (agg.key, normalize_description(m.description))
                    people[key].add(sid)
                    counts[key] += m.frequency
                    texts[key][m.description] += 1
                    sources[key].add(m.source)
        for key, who in people.items():
            if len(who) < cfg.min_students_per_misconception:
                continue
            topic_key = key[0]
            text = sorted(texts[key], key=lambda t: (-texts[key][t], t))[0]
            result.setdefault(topic_key, []).append(ClassMisconception(
                description=text, students_affected=len(who),
                occurrences=counts[key], sources=tuple(sorted(sources[key]))))
        for topic_key, items in result.items():
            items.sort(key=lambda m: (-m.students_affected, -m.occurrences,
                                      m.description.lower()))
            result[topic_key] = items[: cfg.max_misconceptions_per_topic]
        return result

    async def _flagged(self, data: _ClassData, generated_at: datetime) -> FlaggedStudents:
        cfg = self._config
        eligible = [s for s in data.students if s.answered >= cfg.flag_min_answers]

        def result(**kw: Any) -> FlaggedStudents:
            base: dict[str, Any] = dict(
                class_id=data.class_id, generated_at=generated_at,
                students_enrolled=data.enrolled, eligible_students=len(eligible),
                min_gap_pct=cfg.flag_min_gap_pct, min_std_devs=cfg.flag_min_std_devs,
                min_answers=cfg.flag_min_answers)
            base.update(kw)
            return FlaggedStudents(**base)

        if len(eligible) < cfg.flag_min_class_size:
            return result(evaluated=False, reason=REASON_CLASS_TOO_SMALL,
                          class_average_pct=None, std_dev_pct=None, flagged=[])

        scores = [s.overall_pct for s in eligible]
        average = sum(scores) / len(scores)
        spread = statistics.pstdev(scores)
        picked = []
        for s in eligible:
            gap = average - s.overall_pct
            if gap >= cfg.flag_min_gap_pct - _EPS \
                    and gap >= cfg.flag_min_std_devs * spread - _EPS:
                picked.append((gap, s))
        picked.sort(key=lambda p: (-p[0], str(p[1].student_id)))

        names: dict[uuid.UUID, str] = {}
        if picked:
            ids = [s.student_id for _, s in picked]

            async def load_names() -> dict[uuid.UUID, str]:
                rows = await self._session.execute(
                    select(User.id, User.full_name).where(User.id.in_(ids)))
                return {r.id: r.full_name for r in rows}

            names = await self._with_retries(load_names, ref="student_names")

        flagged = [
            FlaggedStudent(
                student_id=s.student_id,
                full_name=names.get(s.student_id, ""),
                overall_score_pct=s.overall_pct,
                class_average_pct=_round(average),
                gap_pct=_round(gap),
                gap_std_devs=_round(gap / spread) if spread > _EPS else None,
                answered=s.answered,
                weakest_topics=self._weakest(s),
            )
            for gap, s in picked
        ]
        flagged.sort(key=lambda f: (-f.gap_pct, f.full_name.lower(), str(f.student_id)))
        return result(evaluated=True, reason=None, class_average_pct=_round(average),
                      std_dev_pct=_round(spread), flagged=flagged)

    def _weakest(self, student: _StudentData) -> list[WeakTopicInfo]:
        topics = [t for t in student.topics.values()
                  if t.level in (TopicLevel.WEAK, TopicLevel.MEDIUM)]
        topics.sort(key=lambda t: (t.score_pct, t.name.lower(), t.key))
        return [WeakTopicInfo(t.name, t.score_pct, t.level, t.answered)
                for t in topics[: self._config.max_weakest_topics]]

    # Loading ---------------------------------------------------------------

    async def _load(
        self, teacher_id: IdLike, class_id: IdLike, filters: ClassAnalyticsFilters
    ) -> _ClassData:
        tid, cid = _parse_id(teacher_id), _parse_id(class_id)
        try:
            topic_ids = _parse_ids(filters.topic_ids)
            since, until = _parse_range(filters.since, filters.until)
        except DashboardValidationError:
            raise InvalidClassRequestError(MSG_INVALID_REQUEST) from None
        completed_only = bool(filters.completed_only)

        async def run() -> _ClassData:
            info = await self._classes.get_class(tid, cid)  # ownership check
            student_ids = await self._classes.list_student_ids(tid, cid)
            empty = _ClassData(cid, info.name, len(student_ids), [])
            if not student_ids:
                return empty
            keys: Optional[set[str]] = None
            if topic_ids is not None:
                rows = (await self._session.execute(
                    select(Topic.name).where(
                        Topic.id.in_(topic_ids), Topic.user_id.in_(student_ids))
                )).scalars().all() if topic_ids else []
                keys = {normalize_topic_name(n) for n in rows}
                if not keys:
                    return empty
            students: list[_StudentData] = []
            # One query per batch of students instead of one per student
            by_student = await fetch_topic_answer_records_by_user(
                self._session, student_ids, since=since, until=until,
                completed_only=completed_only)
            for sid in student_ids:
                records = by_student.get(sid, [])
                if keys is not None:
                    records = [r for r in records
                               if normalize_topic_name(r.topic_name) in keys]
                if records:
                    students.append(_build_student(sid, records, self._perf))
            return _ClassData(cid, info.name, len(student_ids), students)

        return await self._with_retries(run, ref="load_class")

    async def _with_retries(self, fn: Callable[[], Awaitable[Any]], *, ref: str) -> Any:
        """Run ``fn``; roll back and retry unexpected failures with backoff.

        Typed service errors (not found, invalid, unavailable) are raised at
        once.
        """
        for number in range(1, self._max_attempts + 1):
            try:
                return await fn()
            except ClassServiceError:
                raise
            except Exception:
                await self._safe_rollback()
                logger.exception(
                    "Class analytics query failed (attempt %d/%d)",
                    number, self._max_attempts, extra={"ref": ref},
                )
                if number == self._max_attempts:
                    raise ClassUnavailableError(MSG_INTERNAL, retryable=True) from None
            await self._sleep(self._retry_base_delay * 2 ** (number - 1))
        raise AssertionError("unreachable")  # pragma: no cover

    async def _safe_rollback(self) -> None:
        try:
            await self._session.rollback()
        except Exception:  # pragma: no cover - nothing more to do
            logger.exception("Rollback after a failed analytics query failed")


async def get_class_analytics_service(
    session: AsyncSession = Depends(get_db_session),
) -> ClassAnalyticsService:
    """FastAPI dependency: a ``ClassAnalyticsService`` on the request's session."""
    return ClassAnalyticsService(session)


__all__ = [
    "ClassAnalyticsConfig", "ClassAnalyticsFilters", "ClassAnalyticsService",
    "ClassMisconception", "ClassPerformance", "ClassReport", "ClassReportSummary",
    "ClassTopicStats", "CommonWeakTopic", "CommonWeakTopics",
    "DEFAULT_CLASS_ANALYTICS_CONFIG", "FlaggedStudent", "FlaggedStudents",
    "MasteryDistribution", "ReportMisconception", "SEVERITY_HIGH",
    "SEVERITY_MODERATE", "WeakTopicInfo", "get_class_analytics_service",
    "normalize_topic_name",
    # re-exported errors (same as ClassService)
    "ClassNotFoundError", "ClassUnavailableError", "InvalidClassRequestError",
]

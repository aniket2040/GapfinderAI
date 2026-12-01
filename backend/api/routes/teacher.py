"""Teacher endpoints: class management and class analytics (tasks 22.1, 22.3,
Req 9.1-9.4, 9.6).

Mounted under ``/api/teacher`` by ``backend.main``. All endpoints need a
bearer token and the ``MANAGE_CLASSES`` permission (teachers and admins;
students get 403). A teacher only sees and manages their own classes: the
caller's id is passed to every service call, so another teacher's class id
gives 404. The analytics endpoints are described at the end of this
docstring.

``POST /api/teacher/classes`` (201) body::

    {"name": "Biology 10A", "description": "optional"}   # name 1..200 chars (trimmed)

returns ``ClassResponse``: ``id``, ``teacher_id``, ``name``, ``description``,
``student_count``, ``created_at``, ``updated_at``. Names are unique per
teacher (case-insensitive).

``GET /api/teacher/classes?limit=&offset=`` (200): ``ClassListResponse``
``{"classes": [ClassResponse], "total", "limit", "offset"}`` ordered by
name. ``limit`` is 1..200 (default 50), ``offset`` >= 0.

``POST /api/teacher/classes/{class_id}/enroll`` (200) body::

    {"student_ids": ["<uuid>", ...], "emails": ["a@b.com", ...]}   # both optional

At least one reference and at most 100 in total. The request is idempotent.
Returns ``EnrollResponse``: ``class_id``, ``outcomes`` (one per reference,
ids first, then emails: ``reference``, ``status``, ``student_id``) and the
counts ``enrolled``, ``already_enrolled``, ``not_found``, ``not_a_student``.
``status`` is ``enrolled``, ``already_enrolled``, ``not_found`` or
``not_a_student``; ``student_id`` is only set for the first two. Only users
with the student role can be enrolled.

``GET /api/teacher/classes/{class_id}/students?limit=&offset=`` (200):
``StudentListResponse`` ``{"class_id", "students": [{"student_id",
"full_name", "email", "enrolled_at"}], "total", "limit", "offset"}`` ordered
by name. Identity only: no scores or other performance data (Req 9.3).
Responses are sent with ``Cache-Control: private, no-cache``.

Request bodies reject unknown fields. Errors use
``{"detail": {"code": "...", "message": "..."}}``:

* 404 ``CLASS_NOT_FOUND``: the class does not exist or is not the caller's.
* 409 ``CLASS_NAME_TAKEN``: the caller already has a class with this name.
* 422 ``INVALID_CLASS_REQUEST``: values rejected by the service (for example
  an enrolment without references). Schema errors (malformed UUIDs, unknown
  fields, out-of-range paging, an empty or too long name) give FastAPI's
  standard 422.
* 503 ``CLASS_UNAVAILABLE``: database failure (``Retry-After`` when a retry
  may help).

Class analytics (``backend.services.class_analytics_service``)
---------------------------------------------------------------
Three read-only endpoints under ``/api/teacher/classes/{class_id}``. They
share these optional query filters (same semantics as the dashboard):
``topic_ids`` (repeatable, at most 50, ids of topics owned by enrolled
students; unknown or foreign ids are ignored), ``since`` / ``until`` (ISO
8601, inclusive, on the attempt time; offsets are converted to UTC, naive
values are UTC; instants are compared) and ``completed_only`` (only
completed attempts). Topics are matched across students by normalized name,
so ``topic_key`` (trimmed, whitespace-collapsed, lower-cased name) is the
topic identifier in all responses; ``topic_name`` is the most common
spelling. The applied filters are echoed in ``filters``::

    "filters": {"topic_ids": [uuid] | null, "since": dt | null,
                "until": dt | null, "completed_only": bool}

Enum values are sent as strings: levels are ``weak``, ``medium``,
``strong`` or ``insufficient_data``.

``GET /classes/{class_id}/analytics`` (Req 9.1): class overview::

    {"class_id", "generated_at", "filters", "has_data",
     "students_enrolled", "students_with_data", "participation_pct",
     "overall_score_pct", "overall_level", "total_answers",
     "topics": [{"topic_key", "topic_name", "students_with_data",
                 "suppressed", "answered", "mean_score_pct", "level",
                 "mastery": {"weak", "medium", "strong",
                             "weak_pct", "medium_pct", "strong_pct"} | null}],
     "topic_level_counts": {"weak", "medium", "strong", "insufficient_data"},
     "suppressed_topics",
     "privacy": {"min_students_for_topic_stats", "contains_individual_data": false}}

Topics are ordered by name. ``mean_score_pct`` is the mean of the students'
own topic scores and ``mastery`` counts the students that are weak, medium
or strong on the topic. ``topic_level_counts`` counts the unsuppressed
topics by class level.

``GET /classes/{class_id}/weak-topics?include_misconceptions=true`` (Req
9.2, 9.6): topics where at least half of the students with data are weak,
most severe first::

    {"class_id", "generated_at", "filters", "has_data",
     "students_enrolled", "students_with_data", "weak_share_threshold_pct",
     "include_misconceptions", "suppressed_topics",
     "topics": [{"topic_key", "topic_name", "students_with_data",
                 "weak_students", "weak_share_pct", "class_mean_score_pct",
                 "class_level", "severity": "high" | "moderate",
                 "misconceptions": [{"description", "students_affected",
                                     "occurrences", "sources"}]}],
     "privacy": {...as above}}

``include_misconceptions=false`` skips the misconception analysis and
returns empty ``misconceptions`` lists.

``GET /classes/{class_id}/reports?include_flagged=true`` (Req 9.6, 9.4):
detailed class report::

    {"class_id", "class_name", "generated_at", "filters", "has_data",
     "summary": {"students_enrolled", "students_with_data",
                 "participation_pct", "overall_score_pct", "overall_level",
                 "total_answers", "topics_analyzed", "topics_suppressed",
                 "topic_level_counts", "common_weak_topic_count",
                 "flagged_student_count"},
     "topic_mastery": [ClassTopic as in /analytics],
     "common_weak_topics": [CommonWeakTopic as in /weak-topics],
     "common_misconceptions": [{"topic_key", "topic_name", "description",
                                "students_affected", "occurrences", "sources"}],
     "include_flagged": bool,
     "flagged_students": {"contains_individual_data": true, "evaluated",
                          "reason", "students_enrolled", "eligible_students",
                          "class_average_pct", "std_dev_pct", "min_gap_pct",
                          "min_std_devs", "min_answers",
                          "students": [{"student_id", "full_name",
                                        "overall_score_pct", "class_average_pct",
                                        "gap_pct", "gap_std_devs", "answered",
                                        "weakest_topics": [{"topic_name",
                                                            "score_pct", "level",
                                                            "answered"}]}]} | null,
     "privacy": {"min_students_for_topic_stats",
                 "min_students_per_misconception",
                 "contains_individual_data": bool}}

Privacy (Req 9.3, 9.4). Req 9.3 asks for aggregated class data without
individual student data, and Req 9.4 asks the teacher to be told which
students are struggling. Both are met by keeping the two apart:

* ``/analytics`` and ``/weak-topics`` are aggregated only. Their response
  models have no field for a student id, name, email or per-student score,
  and they are built by explicit conversion functions (never
  ``dataclasses.asdict``), so individual data cannot get in by accident.
  Statistics of topics with fewer than ``min_students_for_topic_stats``
  students with data are suppressed (``suppressed=true``, values ``null``),
  and a misconception is only listed when enough students show it.
* ``/reports`` carries individual data only inside ``flagged_students``,
  which is marked ``contains_individual_data=true``. Everything else in the
  report is aggregated like the two endpoints above. With
  ``include_flagged=false`` the section is ``null`` and the report holds no
  individual data (``privacy.contains_individual_data=false``); the
  ``summary.flagged_student_count`` is kept. ``flagged_students.evaluated``
  is false (with a ``reason``) for classes too small to flag anyone.
* The data is for the class's teacher only: responses are sent with
  ``Cache-Control: private, no-cache``.

Errors are those of the class endpoints above: 403 for students, 401 without
a token, 404 ``CLASS_NOT_FOUND`` (unknown class and another teacher's class
give the same response), 422 ``INVALID_CLASS_REQUEST`` (``since`` after
``until``, more than 50 ``topic_ids``) and 503 ``CLASS_UNAVAILABLE`` with
``Retry-After`` when a retry may help. Malformed UUIDs, datetimes or booleans
give FastAPI's standard 422.
"""

# No ``from __future__ import annotations``: see ``quizzes.py``.

import unicodedata
import uuid
from datetime import datetime, timezone
from typing import Any, Optional, Union

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.api.dependencies import get_current_user, require_permission
from backend.core.logging import get_logger
from backend.core.permissions import Permission
from backend.core.sanitization import sanitize_text
from backend.models.user import User
from backend.services.class_analytics_service import (
    ClassAnalyticsFilters,
    ClassAnalyticsService,
    ClassMisconception,
    ClassPerformance,
    ClassReport,
    ClassTopicStats,
    CommonWeakTopic,
    CommonWeakTopics,
    FlaggedStudent,
    FlaggedStudents,
    MasteryDistribution,
    ReportMisconception,
    get_class_analytics_service,
)
from backend.services.class_service import (
    DEFAULT_PAGE_SIZE,
    MAX_DESCRIPTION_CHARS,
    MAX_EMAIL_CHARS,
    MAX_ENROLL_BATCH,
    MAX_NAME_CHARS,
    MAX_PAGE_SIZE,
    ClassInfo,
    ClassNotFoundError,
    ClassService,
    ClassServiceError,
    DuplicateClassError,
    EnrollmentResult,
    InvalidClassRequestError,
    StudentInfo,
    get_class_service,
)

logger = get_logger(__name__)

router = APIRouter(prefix="/teacher", tags=["teacher"])

RETRY_AFTER_SECONDS = 30
MAX_TOPICS = 50


# --------------------------------------------------------------------------- #
# Request models
# --------------------------------------------------------------------------- #


class CreateClassRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        json_schema_extra={
            "examples": [{"name": "Biology 10A", "description": "Spring term, section A"}]
        },
    )

    name: str = Field(..., min_length=1, max_length=MAX_NAME_CHARS)
    description: Optional[str] = Field(default=None, max_length=MAX_DESCRIPTION_CHARS)

    @field_validator("name")
    @classmethod
    def _clean_name(cls, value: str) -> str:
        # Strips control characters and HTML-escapes the name (XSS). A name
        # that is blank after cleaning is rejected by the service.
        return sanitize_text(value, max_length=MAX_NAME_CHARS)

    @field_validator("description")
    @classmethod
    def _clean_description(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        return sanitize_text(value, multiline=True, max_length=MAX_DESCRIPTION_CHARS)


class EnrollRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "student_ids": ["3f2b8c1e-5d4a-4b7e-9c1a-2e6f8d0a1b34"],
                    "emails": ["grace@example.com"],
                }
            ]
        },
    )

    student_ids: list[uuid.UUID] = Field(default_factory=list, max_length=MAX_ENROLL_BATCH)
    emails: list[str] = Field(
        default_factory=list, max_length=MAX_ENROLL_BATCH
    )

    @field_validator("emails")
    @classmethod
    def _check_emails(cls, value: list[str]) -> list[str]:
        # Emails are only used as lookup keys, so they are not HTML-escaped.
        for email in value:
            if len(email) > MAX_EMAIL_CHARS:
                raise ValueError(f"Emails must be at most {MAX_EMAIL_CHARS} characters")
            if any(unicodedata.category(ch) == "Cc" for ch in email):
                raise ValueError("Emails must not contain control characters")
        return value


# --------------------------------------------------------------------------- #
# Response models
# --------------------------------------------------------------------------- #


class ClassResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "id": "d1e2f3a4-0000-4000-8000-00000000c1a5",
                    "teacher_id": "8a7b6c5d-4e3f-4a2b-9c1d-0e9f8a7b6c5d",
                    "name": "Biology 10A",
                    "description": "Spring term, section A",
                    "student_count": 24,
                    "created_at": "2025-03-01T08:00:00Z",
                    "updated_at": "2025-03-01T08:00:00Z",
                }
            ]
        }
    )

    id: uuid.UUID
    teacher_id: uuid.UUID
    name: str
    description: Optional[str] = None
    student_count: int
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class ClassListResponse(BaseModel):
    classes: list[ClassResponse]
    total: int
    limit: int
    offset: int


class EnrollmentOutcomeResponse(BaseModel):
    reference: str
    status: str
    student_id: Optional[uuid.UUID] = None


class EnrollResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "class_id": "d1e2f3a4-0000-4000-8000-00000000c1a5",
                    "outcomes": [
                        {
                            "reference": "grace@example.com",
                            "status": "enrolled",
                            "student_id": "3f2b8c1e-5d4a-4b7e-9c1a-2e6f8d0a1b34",
                        }
                    ],
                    "enrolled": 1,
                    "already_enrolled": 0,
                    "not_found": 0,
                    "not_a_student": 0,
                }
            ]
        }
    )

    class_id: uuid.UUID
    outcomes: list[EnrollmentOutcomeResponse]
    enrolled: int
    already_enrolled: int
    not_found: int
    not_a_student: int


class StudentResponse(BaseModel):
    student_id: uuid.UUID
    full_name: str
    email: str
    enrolled_at: Optional[datetime] = None


class StudentListResponse(BaseModel):
    class_id: uuid.UUID
    students: list[StudentResponse]
    total: int
    limit: int
    offset: int


# Analytics: aggregated models (no field can hold a student id, name, email or
# per-student score) -----------------------------------------------------------


class AnalyticsFiltersEcho(BaseModel):
    topic_ids: Optional[list[uuid.UUID]] = None
    since: Optional[datetime] = None
    until: Optional[datetime] = None
    completed_only: bool = False


class MasteryDistributionModel(BaseModel):
    weak: int
    medium: int
    strong: int
    weak_pct: float
    medium_pct: float
    strong_pct: float


class ClassTopicModel(BaseModel):
    topic_key: str
    topic_name: str
    students_with_data: int
    suppressed: bool
    answered: Optional[int] = None
    mean_score_pct: Optional[float] = None
    level: str
    mastery: Optional[MasteryDistributionModel] = None


class AggregatePrivacy(BaseModel):
    min_students_for_topic_stats: int
    contains_individual_data: bool = False


class ClassAnalyticsResponse(BaseModel):
    class_id: uuid.UUID
    generated_at: datetime
    filters: AnalyticsFiltersEcho
    has_data: bool
    students_enrolled: int
    students_with_data: int
    participation_pct: float
    overall_score_pct: Optional[float] = None
    overall_level: str
    total_answers: Optional[int] = None
    topics: list[ClassTopicModel]
    topic_level_counts: dict[str, int]
    suppressed_topics: int
    privacy: AggregatePrivacy


class MisconceptionModel(BaseModel):
    description: str
    students_affected: int
    occurrences: int
    sources: list[str]


class CommonWeakTopicModel(BaseModel):
    topic_key: str
    topic_name: str
    students_with_data: int
    weak_students: int
    weak_share_pct: float
    class_mean_score_pct: float
    class_level: str
    severity: str
    misconceptions: list[MisconceptionModel]


class WeakTopicsResponse(BaseModel):
    class_id: uuid.UUID
    generated_at: datetime
    filters: AnalyticsFiltersEcho
    has_data: bool
    students_enrolled: int
    students_with_data: int
    weak_share_threshold_pct: float
    include_misconceptions: bool
    suppressed_topics: int
    topics: list[CommonWeakTopicModel]
    privacy: AggregatePrivacy


# Report ----------------------------------------------------------------------


class ReportSummaryModel(BaseModel):
    students_enrolled: int
    students_with_data: int
    participation_pct: float
    overall_score_pct: Optional[float] = None
    overall_level: str
    total_answers: Optional[int] = None
    topics_analyzed: int
    topics_suppressed: int
    topic_level_counts: dict[str, int]
    common_weak_topic_count: int
    flagged_student_count: int


class ReportMisconceptionModel(MisconceptionModel):
    topic_key: str
    topic_name: str


class WeakTopicInfoModel(BaseModel):
    topic_name: str
    score_pct: float
    level: str
    answered: int


class FlaggedStudentModel(BaseModel):
    """Individual data (Req 9.4). Only used inside the report's flagged section."""

    student_id: uuid.UUID
    full_name: str
    overall_score_pct: float
    class_average_pct: float
    gap_pct: float
    gap_std_devs: Optional[float] = None
    answered: int
    weakest_topics: list[WeakTopicInfoModel]


class FlaggedStudentsSection(BaseModel):
    contains_individual_data: bool = True
    evaluated: bool
    reason: Optional[str] = None
    students_enrolled: int
    eligible_students: int
    class_average_pct: Optional[float] = None
    std_dev_pct: Optional[float] = None
    min_gap_pct: float
    min_std_devs: float
    min_answers: int
    students: list[FlaggedStudentModel]


class ReportPrivacy(BaseModel):
    min_students_for_topic_stats: int
    min_students_per_misconception: int
    contains_individual_data: bool


class ClassReportResponse(BaseModel):
    class_id: uuid.UUID
    class_name: str
    generated_at: datetime
    filters: AnalyticsFiltersEcho
    has_data: bool
    summary: ReportSummaryModel
    topic_mastery: list[ClassTopicModel]
    common_weak_topics: list[CommonWeakTopicModel]
    common_misconceptions: list[ReportMisconceptionModel]
    include_flagged: bool
    flagged_students: Optional[FlaggedStudentsSection] = None
    privacy: ReportPrivacy


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _error(
    status_code: int, code: str, message: str, headers: Optional[dict[str, str]] = None
) -> HTTPException:
    return HTTPException(
        status_code=status_code, detail={"code": code, "message": message}, headers=headers
    )


def _map_error(exc: ClassServiceError) -> HTTPException:
    if isinstance(exc, ClassNotFoundError):
        return _error(status.HTTP_404_NOT_FOUND, "CLASS_NOT_FOUND", exc.user_message)
    if isinstance(exc, DuplicateClassError):
        return _error(status.HTTP_409_CONFLICT, "CLASS_NAME_TAKEN", exc.user_message)
    if isinstance(exc, InvalidClassRequestError):
        return _error(status.HTTP_422_UNPROCESSABLE_ENTITY, "INVALID_CLASS_REQUEST",
                      exc.user_message)
    headers = {"Retry-After": str(RETRY_AFTER_SECONDS)} if exc.retryable else None
    return _error(status.HTTP_503_SERVICE_UNAVAILABLE, "CLASS_UNAVAILABLE",
                  exc.user_message, headers)


def _class(info: ClassInfo) -> ClassResponse:
    return ClassResponse(
        id=info.id, teacher_id=info.teacher_id, name=info.name,
        description=info.description, student_count=info.student_count,
        created_at=info.created_at, updated_at=info.updated_at,
    )


def _student(info: StudentInfo) -> StudentResponse:
    return StudentResponse(
        student_id=info.student_id, full_name=info.full_name, email=info.email,
        enrolled_at=info.enrolled_at,
    )


def _enrollment(result: EnrollmentResult) -> EnrollResponse:
    return EnrollResponse(
        class_id=result.class_id,
        outcomes=[
            EnrollmentOutcomeResponse(
                reference=o.reference, status=o.status.value, student_id=o.student_id)
            for o in result.outcomes
        ],
        enrolled=result.enrolled,
        already_enrolled=result.already_enrolled,
        not_found=result.not_found,
        not_a_student=result.not_a_student,
    )


def _cmp(value: datetime) -> float:
    # Naive datetimes are UTC, like the service treats them
    aware = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    return aware.timestamp()


def get_analytics_filters(
    topic_ids: Optional[list[uuid.UUID]] = Query(None),
    since: Optional[datetime] = Query(None),
    until: Optional[datetime] = Query(None),
    completed_only: bool = Query(False),
) -> ClassAnalyticsFilters:
    """The query filters shared by the class analytics endpoints.

    The values are checked by ``_check_filters`` inside the endpoint, after
    the permission check, so that a student always gets 403.
    """
    # ``topic_ids`` given zero times is "no filter"
    return ClassAnalyticsFilters(topic_ids=topic_ids or None, since=since, until=until,
                                 completed_only=completed_only)


def _check_filters(filters: ClassAnalyticsFilters) -> None:
    if filters.topic_ids is not None and len(filters.topic_ids) > MAX_TOPICS:
        raise _error(status.HTTP_422_UNPROCESSABLE_ENTITY, "INVALID_CLASS_REQUEST",
                     f"At most {MAX_TOPICS} topics can be selected.")
    if (filters.since is not None and filters.until is not None
            and _cmp(filters.since) > _cmp(filters.until)):
        raise _error(status.HTTP_422_UNPROCESSABLE_ENTITY, "INVALID_CLASS_REQUEST",
                     "'since' must not be after 'until'.")


def _echo(filters: ClassAnalyticsFilters) -> AnalyticsFiltersEcho:
    ids = [uuid.UUID(str(t)) for t in filters.topic_ids] if filters.topic_ids else None
    return AnalyticsFiltersEcho(topic_ids=ids, since=filters.since, until=filters.until,
                                completed_only=filters.completed_only)


def _level_counts(counts: dict[Any, int]) -> dict[str, int]:
    """Enum-keyed counts to string keys."""
    return {getattr(level, "value", str(level)): n for level, n in counts.items()}


def _mastery(m: MasteryDistribution) -> MasteryDistributionModel:
    return MasteryDistributionModel(
        weak=m.weak, medium=m.medium, strong=m.strong,
        weak_pct=m.weak_pct, medium_pct=m.medium_pct, strong_pct=m.strong_pct)


def _topic_stats(t: ClassTopicStats) -> ClassTopicModel:
    return ClassTopicModel(
        topic_key=t.topic_key, topic_name=t.topic_name,
        students_with_data=t.students_with_data, suppressed=t.suppressed,
        answered=t.answered, mean_score_pct=t.mean_score_pct, level=t.level.value,
        mastery=_mastery(t.mastery) if t.mastery is not None else None)


def _misconception(m: ClassMisconception) -> MisconceptionModel:
    return MisconceptionModel(
        description=m.description, students_affected=m.students_affected,
        occurrences=m.occurrences, sources=list(m.sources))


def _report_misconception(r: ReportMisconception) -> ReportMisconceptionModel:
    m = r.misconception
    return ReportMisconceptionModel(
        topic_key=r.topic_key, topic_name=r.topic_name, description=m.description,
        students_affected=m.students_affected, occurrences=m.occurrences,
        sources=list(m.sources))


def _weak_topic(t: CommonWeakTopic) -> CommonWeakTopicModel:
    return CommonWeakTopicModel(
        topic_key=t.topic_key, topic_name=t.topic_name,
        students_with_data=t.students_with_data, weak_students=t.weak_students,
        weak_share_pct=t.weak_share_pct, class_mean_score_pct=t.class_mean_score_pct,
        class_level=t.class_level.value, severity=t.severity,
        misconceptions=[_misconception(m) for m in t.misconceptions])


def _analytics(result: ClassPerformance, filters: ClassAnalyticsFilters
               ) -> ClassAnalyticsResponse:
    return ClassAnalyticsResponse(
        class_id=result.class_id, generated_at=result.generated_at,
        filters=_echo(filters), has_data=result.has_data,
        students_enrolled=result.students_enrolled,
        students_with_data=result.students_with_data,
        participation_pct=result.participation_pct,
        overall_score_pct=result.overall_score_pct,
        overall_level=result.overall_level.value, total_answers=result.total_answers,
        topics=[_topic_stats(t) for t in result.topics],
        topic_level_counts=_level_counts(result.topic_level_counts),
        suppressed_topics=result.suppressed_topics,
        privacy=AggregatePrivacy(
            min_students_for_topic_stats=result.min_students_for_topic_stats),
    )


def _weak_topics_response(
    result: CommonWeakTopics, filters: ClassAnalyticsFilters, include_misconceptions: bool
) -> WeakTopicsResponse:
    return WeakTopicsResponse(
        class_id=result.class_id, generated_at=result.generated_at,
        filters=_echo(filters), has_data=result.has_data,
        students_enrolled=result.students_enrolled,
        students_with_data=result.students_with_data,
        weak_share_threshold_pct=result.weak_share_threshold_pct,
        include_misconceptions=include_misconceptions,
        suppressed_topics=result.suppressed_topics,
        topics=[_weak_topic(t) for t in result.topics],
        privacy=AggregatePrivacy(
            min_students_for_topic_stats=result.min_students_for_topic_stats),
    )


def _flagged_student(s: FlaggedStudent) -> FlaggedStudentModel:
    return FlaggedStudentModel(
        student_id=s.student_id, full_name=s.full_name,
        overall_score_pct=s.overall_score_pct, class_average_pct=s.class_average_pct,
        gap_pct=s.gap_pct, gap_std_devs=s.gap_std_devs, answered=s.answered,
        weakest_topics=[
            WeakTopicInfoModel(topic_name=w.topic_name, score_pct=w.score_pct,
                               level=w.level.value, answered=w.answered)
            for w in s.weakest_topics
        ])


def _flagged_section(f: FlaggedStudents) -> FlaggedStudentsSection:
    return FlaggedStudentsSection(
        contains_individual_data=f.contains_individual_data, evaluated=f.evaluated,
        reason=f.reason, students_enrolled=f.students_enrolled,
        eligible_students=f.eligible_students, class_average_pct=f.class_average_pct,
        std_dev_pct=f.std_dev_pct, min_gap_pct=f.min_gap_pct,
        min_std_devs=f.min_std_devs, min_answers=f.min_answers,
        students=[_flagged_student(s) for s in f.flagged])


def _report(report: ClassReport, filters: ClassAnalyticsFilters,
            include_flagged: bool) -> ClassReportResponse:
    s = report.summary
    return ClassReportResponse(
        class_id=report.class_id, class_name=report.class_name,
        generated_at=report.generated_at, filters=_echo(filters),
        has_data=report.has_data,
        summary=ReportSummaryModel(
            students_enrolled=s.students_enrolled,
            students_with_data=s.students_with_data,
            participation_pct=s.participation_pct,
            overall_score_pct=s.overall_score_pct,
            overall_level=s.overall_level.value, total_answers=s.total_answers,
            topics_analyzed=s.topics_analyzed, topics_suppressed=s.topics_suppressed,
            topic_level_counts=_level_counts(s.topic_level_counts),
            common_weak_topic_count=s.common_weak_topic_count,
            flagged_student_count=s.flagged_student_count),
        topic_mastery=[_topic_stats(t) for t in report.topic_mastery],
        common_weak_topics=[_weak_topic(t) for t in report.common_weak_topics],
        common_misconceptions=[_report_misconception(r)
                               for r in report.common_misconceptions],
        include_flagged=include_flagged,
        # The only place where individual data can enter the response
        flagged_students=(_flagged_section(report.flagged_students)
                          if include_flagged else None),
        privacy=ReportPrivacy(
            min_students_for_topic_stats=report.min_students_for_topic_stats,
            min_students_per_misconception=report.min_students_per_misconception,
            contains_individual_data=include_flagged),
    )


_ERROR_RESPONSES: dict[Union[int, str], dict[str, Any]] = {
    403: {"description": "The user may not manage classes"},
    404: {"description": "The class does not exist or is not the caller's"},
    422: {"description": "Invalid request"},
    503: {"description": "Classes are temporarily unavailable"},
}


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #


@router.post(
    "/classes",
    response_model=ClassResponse,
    status_code=status.HTTP_201_CREATED,
    responses={**_ERROR_RESPONSES, 409: {"description": "Class name already used"}},
)
@require_permission(Permission.MANAGE_CLASSES)
async def create_class(
    body: CreateClassRequest,
    current_user: User = Depends(get_current_user),
    service: ClassService = Depends(get_class_service),
) -> ClassResponse:
    """Create a class owned by the caller (Req 9.1)."""
    # Read the id up front: a failed query rolls back the shared session,
    # which expires ``current_user``.
    teacher_id = current_user.id
    try:
        info = await service.create_class(teacher_id, body.name, body.description)
    except ClassServiceError as exc:
        logger.info("Create class failed for user %s: %s", teacher_id, type(exc).__name__)
        raise _map_error(exc) from None
    return _class(info)


@router.get("/classes", response_model=ClassListResponse, responses=_ERROR_RESPONSES)
@require_permission(Permission.MANAGE_CLASSES)
async def list_classes(
    response: Response,
    limit: int = Query(DEFAULT_PAGE_SIZE, ge=1, le=MAX_PAGE_SIZE),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_current_user),
    service: ClassService = Depends(get_class_service),
) -> ClassListResponse:
    """The caller's classes with student counts (Req 9.1)."""
    teacher_id = current_user.id
    try:
        page = await service.list_classes(teacher_id, limit=limit, offset=offset)
    except ClassServiceError as exc:
        logger.info("List classes failed for user %s: %s", teacher_id, type(exc).__name__)
        raise _map_error(exc) from None
    response.headers["Cache-Control"] = "private, no-cache"
    return ClassListResponse(
        classes=[_class(c) for c in page.classes],
        total=page.total, limit=page.limit, offset=page.offset,
    )


@router.post(
    "/classes/{class_id}/enroll",
    response_model=EnrollResponse,
    responses=_ERROR_RESPONSES,
)
@require_permission(Permission.MANAGE_CLASSES)
async def enroll_students(
    class_id: uuid.UUID,
    body: EnrollRequest,
    current_user: User = Depends(get_current_user),
    service: ClassService = Depends(get_class_service),
) -> EnrollResponse:
    """Enroll students by id and/or email; idempotent (Req 9.1)."""
    teacher_id = current_user.id
    try:
        result = await service.enroll_students(
            teacher_id, class_id, student_ids=body.student_ids, emails=body.emails)
    except ClassServiceError as exc:
        logger.info("Enroll failed for user %s: %s", teacher_id, type(exc).__name__)
        raise _map_error(exc) from None
    return _enrollment(result)


@router.get(
    "/classes/{class_id}/students",
    response_model=StudentListResponse,
    responses=_ERROR_RESPONSES,
)
@require_permission(Permission.MANAGE_CLASSES)
async def list_students(
    class_id: uuid.UUID,
    response: Response,
    limit: int = Query(DEFAULT_PAGE_SIZE, ge=1, le=MAX_PAGE_SIZE),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_current_user),
    service: ClassService = Depends(get_class_service),
) -> StudentListResponse:
    """Members of one of the caller's classes: identity only (Req 9.1, 9.3)."""
    teacher_id = current_user.id
    try:
        page = await service.list_students(teacher_id, class_id, limit=limit, offset=offset)
    except ClassServiceError as exc:
        logger.info("List students failed for user %s: %s", teacher_id, type(exc).__name__)
        raise _map_error(exc) from None
    response.headers["Cache-Control"] = "private, no-cache"
    return StudentListResponse(
        class_id=page.class_id,
        students=[_student(s) for s in page.students],
        total=page.total, limit=page.limit, offset=page.offset,
    )


# --------------------------------------------------------------------------- #
# Analytics endpoints (Req 9.1-9.4, 9.6)
# --------------------------------------------------------------------------- #


@router.get(
    "/classes/{class_id}/analytics",
    response_model=ClassAnalyticsResponse,
    responses=_ERROR_RESPONSES,
)
@require_permission(Permission.MANAGE_CLASSES)
async def get_class_analytics(
    class_id: uuid.UUID,
    response: Response,
    current_user: User = Depends(get_current_user),
    filters: ClassAnalyticsFilters = Depends(get_analytics_filters),
    service: ClassAnalyticsService = Depends(get_class_analytics_service),
) -> ClassAnalyticsResponse:
    """Class overview: participation, topic statistics and mastery (Req 9.1).

    Aggregated only: no student identity or per-student score (Req 9.3).
    """
    teacher_id = current_user.id
    _check_filters(filters)
    try:
        result = await service.aggregate_class_performance(teacher_id, class_id, filters)
    except ClassServiceError as exc:
        logger.info("Class analytics failed for user %s: %s", teacher_id, type(exc).__name__)
        raise _map_error(exc) from None
    response.headers["Cache-Control"] = "private, no-cache"
    return _analytics(result, filters)


@router.get(
    "/classes/{class_id}/weak-topics",
    response_model=WeakTopicsResponse,
    responses=_ERROR_RESPONSES,
)
@require_permission(Permission.MANAGE_CLASSES)
async def get_class_weak_topics(
    class_id: uuid.UUID,
    response: Response,
    include_misconceptions: bool = Query(True),
    current_user: User = Depends(get_current_user),
    filters: ClassAnalyticsFilters = Depends(get_analytics_filters),
    service: ClassAnalyticsService = Depends(get_class_analytics_service),
) -> WeakTopicsResponse:
    """Topics where many students struggle, with common misconceptions
    (Req 9.2, 9.6). Aggregated only (Req 9.3)."""
    teacher_id = current_user.id
    _check_filters(filters)
    try:
        result = await service.identify_common_weak_topics(
            teacher_id, class_id, filters, include_misconceptions=include_misconceptions)
    except ClassServiceError as exc:
        logger.info("Class weak topics failed for user %s: %s", teacher_id,
                    type(exc).__name__)
        raise _map_error(exc) from None
    response.headers["Cache-Control"] = "private, no-cache"
    return _weak_topics_response(result, filters, include_misconceptions)


@router.get(
    "/classes/{class_id}/reports",
    response_model=ClassReportResponse,
    responses=_ERROR_RESPONSES,
)
@require_permission(Permission.MANAGE_CLASSES)
async def get_class_report(
    class_id: uuid.UUID,
    response: Response,
    include_flagged: bool = Query(True),
    current_user: User = Depends(get_current_user),
    filters: ClassAnalyticsFilters = Depends(get_analytics_filters),
    service: ClassAnalyticsService = Depends(get_class_analytics_service),
) -> ClassReportResponse:
    """Detailed class report (Req 9.6, 9.4).

    Only the ``flagged_students`` section holds individual data (Req 9.4);
    ``include_flagged=false`` leaves it out (Req 9.3).
    """
    teacher_id = current_user.id
    _check_filters(filters)
    try:
        report = await service.generate_class_report(teacher_id, class_id, filters)
    except ClassServiceError as exc:
        logger.info("Class report failed for user %s: %s", teacher_id, type(exc).__name__)
        raise _map_error(exc) from None
    response.headers["Cache-Control"] = "private, no-cache"
    return _report(report, filters, include_flagged)

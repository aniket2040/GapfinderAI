"""Class management for teachers (task 22.1, Req 9.1, 9.3).

``ClassService`` holds the business logic behind the ``/api/teacher/classes``
endpoints: creating classes, listing them, enrolling students and listing a
class's students. The routes stay thin and map the typed errors below to HTTP
responses. Results are plain frozen dataclasses. Tasks 22.2-22.4 (class
analytics) build on ``get_class`` and ``list_student_ids``, which check the
teacher's ownership and give the member ids to aggregate over.

Ownership
---------
Every method takes the teacher's id and only reads rows of classes where
``Classroom.teacher_id`` equals it. A class that does not exist or belongs
to another teacher raises ``ClassNotFoundError``, so callers cannot tell the
two apart. Who may call the service (``MANAGE_CLASSES``) is decided by the
route, not here.

Classes
-------
* Names are trimmed, 1..``MAX_NAME_CHARS`` characters. A teacher cannot have
  two classes with the same name, compared case-insensitively
  (``DuplicateClassError``). The database also enforces the exact-match
  unique constraint, which catches concurrent duplicates.
* ``description`` is optional, trimmed, at most ``MAX_DESCRIPTION_CHARS``;
  blank becomes ``None``.
* Lists are ordered by name (case-insensitive), then id, with ``limit``
  (1..``MAX_PAGE_SIZE``) and ``offset`` (>= 0) paging; ``total`` is the full
  count.

Enrolment
---------
``enroll_students`` takes student ids and/or emails (at most
``MAX_ENROLL_BATCH`` in total) and returns one outcome per submitted
reference, ids first and then emails, in submission order:

* ``enrolled``: a new membership was created.
* ``already_enrolled``: the student was already in the class (also a second
  mention of the same student in one request). Re-sending a request changes
  nothing, so enrolment is idempotent.
* ``not_found``: no user has this id or email.
* ``not_a_student``: the user exists but is not a student (teachers and
  admins cannot be enrolled).

Privacy (Req 9.3): ``student_id`` is only set on ``enrolled`` and
``already_enrolled`` outcomes. A ``not_found`` or ``not_a_student`` outcome
carries only the reference the caller sent, so the service never discloses
anything about a non-student account beyond the status. Student listings
contain id, name, email and enrolment time only, no performance data.

Transactions and errors
-----------------------
The service commits its own writes. A failed operation is rolled back; an
unexpected failure is retried up to ``max_attempts`` times with exponential
backoff (``sleep`` is injectable) and then raised as
``ClassUnavailableError(retryable=True)``. The rollback expires objects the
caller loaded on the same session, so routes read plain ids first. Errors
(``ClassServiceError``, ``user_message`` is safe to show): ``ClassNotFoundError``,
``InvalidClassRequestError``, ``DuplicateClassError``, ``ClassUnavailableError``.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Awaitable, Callable, Iterable, Optional, Union

from fastapi import Depends
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.core.logging import get_logger
from backend.database.base import get_db_session
from backend.models.classroom import ClassEnrollment, Classroom
from backend.models.user import User, UserRole
from backend.services.user_repository import normalize_email

logger = get_logger(__name__)

IdLike = Union[str, uuid.UUID]

MAX_NAME_CHARS = 200
MAX_DESCRIPTION_CHARS = 2000
MAX_EMAIL_CHARS = 255
DEFAULT_PAGE_SIZE = 50
MAX_PAGE_SIZE = 200
MAX_ENROLL_BATCH = 100

MSG_CLASS_NOT_FOUND = "Class not found."
MSG_INVALID_REQUEST = "The class request is invalid."
MSG_NAME_TAKEN = "You already have a class with this name."
MSG_INTERNAL = "Classes are not available right now. Please try again later."


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class ClassServiceError(Exception):
    """A class operation failed. ``user_message`` is safe to show."""

    def __init__(self, user_message: str, *, retryable: bool = False) -> None:
        super().__init__(user_message)
        self.user_message = user_message
        self.retryable = retryable


class ClassNotFoundError(ClassServiceError):
    """The class does not exist or belongs to another teacher."""

    def __init__(self, user_message: str = MSG_CLASS_NOT_FOUND) -> None:
        super().__init__(user_message)


class InvalidClassRequestError(ClassServiceError):
    """Invalid name, description, paging values or enrolment batch."""


class DuplicateClassError(ClassServiceError):
    """The teacher already has a class with this name."""

    def __init__(self, user_message: str = MSG_NAME_TAKEN) -> None:
        super().__init__(user_message)


class ClassUnavailableError(ClassServiceError):
    """Unexpected failure (database or similar); may go away on retry."""


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #


class EnrollmentStatus(str, Enum):
    """Outcome of enrolling one submitted reference."""

    ENROLLED = "enrolled"
    ALREADY_ENROLLED = "already_enrolled"
    NOT_FOUND = "not_found"
    NOT_A_STUDENT = "not_a_student"


@dataclass(frozen=True)
class ClassInfo:
    id: uuid.UUID
    teacher_id: uuid.UUID
    name: str
    description: Optional[str]
    student_count: int
    created_at: Optional[datetime]
    updated_at: Optional[datetime]


@dataclass(frozen=True)
class ClassPage:
    classes: list[ClassInfo]
    total: int
    limit: int
    offset: int


@dataclass(frozen=True)
class StudentInfo:
    """A class member. Identity only, no performance data (Req 9.3)."""

    student_id: uuid.UUID
    full_name: str
    email: str
    enrolled_at: Optional[datetime]


@dataclass(frozen=True)
class StudentPage:
    class_id: uuid.UUID
    students: list[StudentInfo]
    total: int
    limit: int
    offset: int


@dataclass(frozen=True)
class EnrollmentOutcome:
    """Result for one submitted id or email.

    ``reference`` is what the caller sent (the id as text, or the email
    normalized to lower case). ``student_id`` is set only for ``enrolled`` and
    ``already_enrolled``.
    """

    reference: str
    status: EnrollmentStatus
    student_id: Optional[uuid.UUID] = None


@dataclass(frozen=True)
class EnrollmentResult:
    class_id: uuid.UUID
    outcomes: list[EnrollmentOutcome] = field(default_factory=list)

    def count(self, status: EnrollmentStatus) -> int:
        return sum(1 for o in self.outcomes if o.status is status)

    @property
    def enrolled(self) -> int:
        return self.count(EnrollmentStatus.ENROLLED)

    @property
    def already_enrolled(self) -> int:
        return self.count(EnrollmentStatus.ALREADY_ENROLLED)

    @property
    def not_found(self) -> int:
        return self.count(EnrollmentStatus.NOT_FOUND)

    @property
    def not_a_student(self) -> int:
        return self.count(EnrollmentStatus.NOT_A_STUDENT)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_id(value: IdLike) -> uuid.UUID:
    try:
        return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))
    except (ValueError, AttributeError, TypeError):
        raise InvalidClassRequestError(MSG_INVALID_REQUEST) from None


def _clean_name(name: Any) -> str:
    if not isinstance(name, str):
        raise InvalidClassRequestError("The class name must be text.")
    cleaned = name.strip()
    if not cleaned:
        raise InvalidClassRequestError("The class name must not be empty.")
    if len(cleaned) > MAX_NAME_CHARS:
        raise InvalidClassRequestError(
            f"The class name must be at most {MAX_NAME_CHARS} characters.")
    return cleaned


def _clean_description(description: Any) -> Optional[str]:
    if description is None:
        return None
    if not isinstance(description, str):
        raise InvalidClassRequestError("The description must be text.")
    cleaned = description.strip()
    if len(cleaned) > MAX_DESCRIPTION_CHARS:
        raise InvalidClassRequestError(
            f"The description must be at most {MAX_DESCRIPTION_CHARS} characters.")
    return cleaned or None


def _check_page(limit: int, offset: int) -> None:
    if (isinstance(limit, bool) or not isinstance(limit, int)
            or isinstance(offset, bool) or not isinstance(offset, int)
            or not 1 <= limit <= MAX_PAGE_SIZE or offset < 0):
        raise InvalidClassRequestError(
            f"limit must be 1..{MAX_PAGE_SIZE} and offset at least 0.")


def _normalize_emails(emails: Iterable[str]) -> list[str]:
    result: list[str] = []
    for email in emails:
        if not isinstance(email, str):
            raise InvalidClassRequestError(MSG_INVALID_REQUEST)
        cleaned = normalize_email(email)
        if not cleaned or len(cleaned) > MAX_EMAIL_CHARS:
            raise InvalidClassRequestError(MSG_INVALID_REQUEST)
        result.append(cleaned)
    return result


# --------------------------------------------------------------------------- #
# Service
# --------------------------------------------------------------------------- #


class ClassService:
    """Class management for one request-scoped ``AsyncSession``."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        now: Callable[[], datetime] = _utc_now,
        max_attempts: int = 3,
        retry_base_delay: float = 0.2,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self._session = session
        self._now = now
        self._max_attempts = max_attempts
        self._retry_base_delay = retry_base_delay
        self._sleep = sleep

    # Classes (Req 9.1) -----------------------------------------------------

    async def create_class(
        self, teacher_id: IdLike, name: str, description: Optional[str] = None
    ) -> ClassInfo:
        """Create a class owned by ``teacher_id``.

        Raises:
            InvalidClassRequestError: bad name or description.
            DuplicateClassError: the teacher already has a class of that name.
        """
        tid = _parse_id(teacher_id)
        clean_name = _clean_name(name)
        clean_description = _clean_description(description)

        async def run() -> ClassInfo:
            if await self._name_taken(tid, clean_name):
                raise DuplicateClassError()
            now = self._now()
            row = Classroom(
                id=uuid.uuid4(), teacher_id=tid, name=clean_name,
                description=clean_description, metadata_={},
                created_at=now, updated_at=now,
            )
            self._session.add(row)
            try:
                await self._session.commit()
            except IntegrityError:
                await self._session.rollback()
                # A concurrent request with the same name wins; anything else
                # is unexpected and goes through the retry path.
                if await self._name_taken(tid, clean_name):
                    raise DuplicateClassError() from None
                raise
            return self._info(row, 0)

        return await self._with_retries(run, ref="create_class")

    async def list_classes(
        self, teacher_id: IdLike, *, limit: int = DEFAULT_PAGE_SIZE, offset: int = 0
    ) -> ClassPage:
        """The teacher's classes with student counts, ordered by name."""
        tid = _parse_id(teacher_id)
        _check_page(limit, offset)

        async def run() -> ClassPage:
            total = (await self._session.execute(
                select(func.count(Classroom.id)).where(Classroom.teacher_id == tid)
            )).scalar_one()
            count = (
                select(func.count(ClassEnrollment.id))
                .where(ClassEnrollment.class_id == Classroom.id)
                .correlate(Classroom)
                .scalar_subquery()
            )
            rows = (await self._session.execute(
                select(Classroom, count.label("student_count"))
                .where(Classroom.teacher_id == tid)
                .order_by(func.lower(Classroom.name), Classroom.id)
                .limit(limit).offset(offset)
            )).all()
            return ClassPage(
                classes=[self._info(r[0], r[1]) for r in rows],
                total=total, limit=limit, offset=offset,
            )

        return await self._with_retries(run, ref="list_classes")

    async def get_class(self, teacher_id: IdLike, class_id: IdLike) -> ClassInfo:
        """One of the teacher's classes.

        Raises:
            ClassNotFoundError: no such class, or it is another teacher's.
        """
        tid, cid = _parse_id(teacher_id), _parse_id(class_id)

        async def run() -> ClassInfo:
            row = await self._load_class(tid, cid)
            return self._info(row, await self._student_count(cid))

        return await self._with_retries(run, ref="get_class")

    # Enrolment (Req 9.1) ---------------------------------------------------

    async def enroll_students(
        self,
        teacher_id: IdLike,
        class_id: IdLike,
        *,
        student_ids: Iterable[IdLike] = (),
        emails: Iterable[str] = (),
    ) -> EnrollmentResult:
        """Enroll students by id and/or email; returns one outcome per reference.

        Idempotent: students already in the class are reported as
        ``already_enrolled``. Only users with the student role are enrolled.

        Raises:
            ClassNotFoundError: no such class, or it is another teacher's.
            InvalidClassRequestError: no reference, more than
                ``MAX_ENROLL_BATCH``, or a malformed id or email.
        """
        tid, cid = _parse_id(teacher_id), _parse_id(class_id)
        ids = [_parse_id(v) for v in student_ids]
        mails = _normalize_emails(emails)
        if not ids and not mails:
            raise InvalidClassRequestError("Give at least one student id or email.")
        if len(ids) + len(mails) > MAX_ENROLL_BATCH:
            raise InvalidClassRequestError(
                f"At most {MAX_ENROLL_BATCH} students can be enrolled at once.")

        async def run() -> EnrollmentResult:
            await self._load_class(tid, cid)
            users_by_id: dict[uuid.UUID, User] = {}
            users_by_email: dict[str, User] = {}
            rows = (await self._session.execute(
                select(User).where(
                    (User.id.in_(ids)) | (func.lower(User.email).in_(mails)))
            )).scalars().all()
            for user in rows:
                users_by_id[user.id] = user
                users_by_email[normalize_email(user.email)] = user

            candidate_ids = [u.id for u in rows if u.role == UserRole.STUDENT]
            enrolled_ids: set[uuid.UUID] = set()
            if candidate_ids:
                enrolled_ids = set((await self._session.execute(
                    select(ClassEnrollment.student_id).where(
                        ClassEnrollment.class_id == cid,
                        ClassEnrollment.student_id.in_(candidate_ids))
                )).scalars().all())

            now = self._now()
            outcomes: list[EnrollmentOutcome] = []
            references: list[tuple[str, Optional[User]]] = (
                [(str(i), users_by_id.get(i)) for i in ids]
                + [(m, users_by_email.get(m)) for m in mails]
            )
            for reference, user in references:
                if user is None:
                    outcomes.append(EnrollmentOutcome(reference, EnrollmentStatus.NOT_FOUND))
                elif user.role != UserRole.STUDENT:
                    outcomes.append(
                        EnrollmentOutcome(reference, EnrollmentStatus.NOT_A_STUDENT))
                elif user.id in enrolled_ids:
                    outcomes.append(EnrollmentOutcome(
                        reference, EnrollmentStatus.ALREADY_ENROLLED, user.id))
                else:
                    self._session.add(ClassEnrollment(
                        id=uuid.uuid4(), class_id=cid, student_id=user.id,
                        enrolled_at=now))
                    enrolled_ids.add(user.id)
                    outcomes.append(
                        EnrollmentOutcome(reference, EnrollmentStatus.ENROLLED, user.id))
            # A concurrent enrolment of the same student violates the unique
            # constraint: the retry then reports it as already enrolled.
            await self._session.commit()
            return EnrollmentResult(class_id=cid, outcomes=outcomes)

        return await self._with_retries(run, ref="enroll_students")

    async def list_students(
        self,
        teacher_id: IdLike,
        class_id: IdLike,
        *,
        limit: int = DEFAULT_PAGE_SIZE,
        offset: int = 0,
    ) -> StudentPage:
        """Members of the class ordered by name; identity fields only.

        Raises:
            ClassNotFoundError: no such class, or it is another teacher's.
        """
        tid, cid = _parse_id(teacher_id), _parse_id(class_id)
        _check_page(limit, offset)

        async def run() -> StudentPage:
            await self._load_class(tid, cid)
            total = await self._student_count(cid)
            rows = (await self._session.execute(
                select(User.id, User.full_name, User.email, ClassEnrollment.enrolled_at)
                .join(ClassEnrollment, ClassEnrollment.student_id == User.id)
                .where(ClassEnrollment.class_id == cid)
                .order_by(func.lower(User.full_name), User.id)
                .limit(limit).offset(offset)
            )).all()
            return StudentPage(
                class_id=cid,
                students=[StudentInfo(r.id, r.full_name, r.email, r.enrolled_at)
                          for r in rows],
                total=total, limit=limit, offset=offset,
            )

        return await self._with_retries(run, ref="list_students")

    async def list_student_ids(
        self, teacher_id: IdLike, class_id: IdLike
    ) -> list[uuid.UUID]:
        """Ids of all members of the teacher's class (for class analytics).

        Raises:
            ClassNotFoundError: no such class, or it is another teacher's.
        """
        tid, cid = _parse_id(teacher_id), _parse_id(class_id)

        async def run() -> list[uuid.UUID]:
            await self._load_class(tid, cid)
            rows = (await self._session.execute(
                select(ClassEnrollment.student_id)
                .where(ClassEnrollment.class_id == cid)
                .order_by(ClassEnrollment.student_id)
            )).scalars().all()
            return list(rows)

        return await self._with_retries(run, ref="list_student_ids")

    # Internals -------------------------------------------------------------

    @staticmethod
    def _info(row: Classroom, student_count: int) -> ClassInfo:
        return ClassInfo(
            id=row.id, teacher_id=row.teacher_id, name=row.name,
            description=row.description, student_count=int(student_count),
            created_at=row.created_at, updated_at=row.updated_at,
        )

    async def _load_class(self, teacher_id: uuid.UUID, class_id: uuid.UUID) -> Classroom:
        row = (await self._session.execute(
            select(Classroom).where(
                Classroom.id == class_id, Classroom.teacher_id == teacher_id)
        )).scalar_one_or_none()
        if row is None:
            raise ClassNotFoundError()
        return row

    async def _student_count(self, class_id: uuid.UUID) -> int:
        return (await self._session.execute(
            select(func.count(ClassEnrollment.id))
            .where(ClassEnrollment.class_id == class_id)
        )).scalar_one()

    async def _name_taken(self, teacher_id: uuid.UUID, name: str) -> bool:
        found = (await self._session.execute(
            select(Classroom.id).where(
                Classroom.teacher_id == teacher_id,
                func.lower(Classroom.name) == name.lower()).limit(1)
        )).first()
        return found is not None

    async def _with_retries(self, fn: Callable[[], Awaitable[Any]], *, ref: str) -> Any:
        """Run ``fn``; retry unexpected failures with backoff.

        Typed service errors (not found, invalid, duplicate) are raised at
        once. Unexpected exceptions are rolled back first, because a failed
        query can leave the transaction unusable.
        """
        for number in range(1, self._max_attempts + 1):
            try:
                return await fn()
            except ClassServiceError:
                raise
            except Exception:
                await self._safe_rollback()
                logger.exception(
                    "Class operation failed (attempt %d/%d)",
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
            logger.exception("Rollback after a failed class operation failed")


async def get_class_service(
    session: AsyncSession = Depends(get_db_session),
) -> ClassService:
    """FastAPI dependency: a ``ClassService`` on the request's session."""
    return ClassService(session)


__all__ = [
    "ClassInfo", "ClassNotFoundError", "ClassPage", "ClassService",
    "ClassServiceError", "ClassUnavailableError", "DuplicateClassError",
    "EnrollmentOutcome", "EnrollmentResult", "EnrollmentStatus",
    "InvalidClassRequestError", "StudentInfo", "StudentPage", "get_class_service",
]

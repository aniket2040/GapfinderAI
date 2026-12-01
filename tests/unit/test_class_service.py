"""Unit tests for ClassService (task 22.1, Req 9.1, 9.3).

Uses an in-memory SQLite database built from the real model metadata.
"""

import uuid
from typing import AsyncIterator

import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from backend.database.base import Base
from backend.models.classroom import ClassEnrollment
from backend.models.user import User, UserRole
from backend.services.class_service import (
    MAX_ENROLL_BATCH,
    MAX_NAME_CHARS,
    ClassNotFoundError,
    ClassService,
    ClassUnavailableError,
    DuplicateClassError,
    EnrollmentStatus,
    InvalidClassRequestError,
)
from tests.unit.test_gap_performance import sqlite_metadata


def class_metadata():
    metadata = sqlite_metadata()
    for name in ("classes", "class_enrollments"):
        table = Base.metadata.tables[name].to_metadata(metadata)
        table.c.id.server_default = None
        if "metadata" in table.c:
            table.c.metadata.server_default = None
    return metadata


@pytest_asyncio.fixture
async def session() -> AsyncIterator[AsyncSession]:
    engine = create_async_engine("sqlite+aiosqlite://", poolclass=StaticPool,
                                 connect_args={"check_same_thread": False})
    async with engine.begin() as conn:
        await conn.run_sync(class_metadata().create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as s:
        yield s
    await engine.dispose()


async def make_user(session: AsyncSession, role: UserRole, name: str = "Person",
                    email: str = "") -> User:
    user = User(id=uuid.uuid4(), email=email or f"{uuid.uuid4().hex}@example.com",
                password_hash="x", full_name=name, role=role)
    session.add(user)
    await session.commit()
    return user


def service(session: AsyncSession, **kw) -> ClassService:
    async def no_sleep(_: float) -> None:
        return None

    return ClassService(session, sleep=no_sleep, **kw)


# --------------------------------------------------------------------------- #
# Classes
# --------------------------------------------------------------------------- #


async def test_create_trims_and_returns_class(session):
    teacher = await make_user(session, UserRole.TEACHER)
    info = await service(session).create_class(
        teacher.id, "  Biology 10A  ", "  morning group  ")
    assert info.name == "Biology 10A"
    assert info.description == "morning group"
    assert info.teacher_id == teacher.id and info.student_count == 0


async def test_blank_description_becomes_none(session):
    teacher = await make_user(session, UserRole.TEACHER)
    info = await service(session).create_class(teacher.id, "A", "   ")
    assert info.description is None


@pytest.mark.parametrize("name", ["", "   ", "x" * (MAX_NAME_CHARS + 1), None, 5])
async def test_invalid_names_rejected(session, name):
    teacher = await make_user(session, UserRole.TEACHER)
    with pytest.raises(InvalidClassRequestError):
        await service(session).create_class(teacher.id, name)


async def test_name_of_max_length_is_accepted(session):
    teacher = await make_user(session, UserRole.TEACHER)
    info = await service(session).create_class(teacher.id, "x" * MAX_NAME_CHARS)
    assert len(info.name) == MAX_NAME_CHARS


async def test_duplicate_name_same_teacher_rejected_case_insensitive(session):
    teacher = await make_user(session, UserRole.TEACHER)
    svc = service(session)
    await svc.create_class(teacher.id, "Maths")
    with pytest.raises(DuplicateClassError):
        await svc.create_class(teacher.id, " maths ")


async def test_same_name_for_different_teachers_is_allowed(session):
    t1 = await make_user(session, UserRole.TEACHER)
    t2 = await make_user(session, UserRole.TEACHER)
    svc = service(session)
    await svc.create_class(t1.id, "Maths")
    await svc.create_class(t2.id, "Maths")


async def test_list_classes_is_scoped_ordered_and_paged_with_counts(session):
    t1 = await make_user(session, UserRole.TEACHER)
    t2 = await make_user(session, UserRole.TEACHER)
    svc = service(session)
    for name in ("charlie", "Alpha", "bravo"):
        await svc.create_class(t1.id, name)
    await svc.create_class(t2.id, "Other")
    s1 = await make_user(session, UserRole.STUDENT)
    alpha = (await svc.list_classes(t1.id)).classes[0]
    await svc.enroll_students(t1.id, alpha.id, student_ids=[s1.id])

    page = await svc.list_classes(t1.id)
    assert [c.name for c in page.classes] == ["Alpha", "bravo", "charlie"]
    assert page.total == 3
    assert [c.student_count for c in page.classes] == [1, 0, 0]

    second = await svc.list_classes(t1.id, limit=2, offset=2)
    assert [c.name for c in second.classes] == ["charlie"]
    assert second.total == 3 and second.limit == 2 and second.offset == 2
    assert (await svc.list_classes(t1.id, limit=2, offset=10)).classes == []


@pytest.mark.parametrize("limit,offset", [(0, 0), (201, 0), (10, -1), (True, 0)])
async def test_invalid_paging_rejected(session, limit, offset):
    teacher = await make_user(session, UserRole.TEACHER)
    with pytest.raises(InvalidClassRequestError):
        await service(session).list_classes(teacher.id, limit=limit, offset=offset)


async def test_get_class_of_other_teacher_is_not_found(session):
    t1 = await make_user(session, UserRole.TEACHER)
    t2 = await make_user(session, UserRole.TEACHER)
    svc = service(session)
    info = await svc.create_class(t1.id, "Mine")
    assert (await svc.get_class(t1.id, info.id)).name == "Mine"
    with pytest.raises(ClassNotFoundError):
        await svc.get_class(t2.id, info.id)
    with pytest.raises(ClassNotFoundError):
        await svc.get_class(t1.id, uuid.uuid4())


async def test_malformed_ids_are_invalid_requests(session):
    with pytest.raises(InvalidClassRequestError):
        await service(session).get_class("not-a-uuid", uuid.uuid4())


# --------------------------------------------------------------------------- #
# Enrolment
# --------------------------------------------------------------------------- #


async def test_enroll_by_id_and_email_with_all_outcomes(session):
    teacher = await make_user(session, UserRole.TEACHER)
    other_teacher = await make_user(session, UserRole.TEACHER, email="boss@example.com")
    by_id = await make_user(session, UserRole.STUDENT)
    by_email = await make_user(session, UserRole.STUDENT, email="Kid@Example.com")
    svc = service(session)
    cls = await svc.create_class(teacher.id, "C")
    ghost = uuid.uuid4()

    result = await svc.enroll_students(
        teacher.id, cls.id,
        student_ids=[by_id.id, ghost, other_teacher.id],
        emails=[" KID@example.com ", "nobody@example.com", "boss@example.com"],
    )
    got = [(o.reference, o.status, o.student_id) for o in result.outcomes]
    assert got == [
        (str(by_id.id), EnrollmentStatus.ENROLLED, by_id.id),
        (str(ghost), EnrollmentStatus.NOT_FOUND, None),
        (str(other_teacher.id), EnrollmentStatus.NOT_A_STUDENT, None),
        ("kid@example.com", EnrollmentStatus.ENROLLED, by_email.id),
        ("nobody@example.com", EnrollmentStatus.NOT_FOUND, None),
        ("boss@example.com", EnrollmentStatus.NOT_A_STUDENT, None),
    ]
    assert (result.enrolled, result.already_enrolled,
            result.not_found, result.not_a_student) == (2, 0, 2, 2)


async def test_enrolment_is_idempotent(session):
    teacher = await make_user(session, UserRole.TEACHER)
    student = await make_user(session, UserRole.STUDENT, email="s@example.com")
    svc = service(session)
    cls = await svc.create_class(teacher.id, "C")

    first = await svc.enroll_students(teacher.id, cls.id, student_ids=[student.id])
    second = await svc.enroll_students(
        teacher.id, cls.id, student_ids=[student.id], emails=["s@example.com"])
    assert first.enrolled == 1
    assert [o.status for o in second.outcomes] == [EnrollmentStatus.ALREADY_ENROLLED] * 2
    rows = (await session.execute(select(ClassEnrollment))).scalars().all()
    assert len(rows) == 1


async def test_same_student_twice_in_one_request_is_enrolled_once(session):
    teacher = await make_user(session, UserRole.TEACHER)
    student = await make_user(session, UserRole.STUDENT, email="s@example.com")
    svc = service(session)
    cls = await svc.create_class(teacher.id, "C")
    result = await svc.enroll_students(
        teacher.id, cls.id, student_ids=[student.id], emails=["s@example.com"])
    assert [o.status for o in result.outcomes] == [
        EnrollmentStatus.ENROLLED, EnrollmentStatus.ALREADY_ENROLLED]
    assert (await svc.get_class(teacher.id, cls.id)).student_count == 1


async def test_enroll_into_other_teachers_class_is_not_found(session):
    t1 = await make_user(session, UserRole.TEACHER)
    t2 = await make_user(session, UserRole.TEACHER)
    student = await make_user(session, UserRole.STUDENT)
    svc = service(session)
    cls = await svc.create_class(t1.id, "C")
    with pytest.raises(ClassNotFoundError):
        await svc.enroll_students(t2.id, cls.id, student_ids=[student.id])
    assert (await svc.get_class(t1.id, cls.id)).student_count == 0


async def test_enroll_requires_references_and_respects_batch_limit(session):
    teacher = await make_user(session, UserRole.TEACHER)
    svc = service(session)
    cls = await svc.create_class(teacher.id, "C")
    with pytest.raises(InvalidClassRequestError):
        await svc.enroll_students(teacher.id, cls.id)
    with pytest.raises(InvalidClassRequestError):
        await svc.enroll_students(
            teacher.id, cls.id, emails=[f"a{i}@example.com" for i in range(MAX_ENROLL_BATCH + 1)])
    with pytest.raises(InvalidClassRequestError):
        await svc.enroll_students(teacher.id, cls.id, emails=["   "])


async def test_not_a_student_outcome_leaks_no_account_data(session):
    teacher = await make_user(session, UserRole.TEACHER)
    admin = await make_user(session, UserRole.ADMIN, name="Secret Admin",
                            email="admin@example.com")
    svc = service(session)
    cls = await svc.create_class(teacher.id, "C")
    result = await svc.enroll_students(teacher.id, cls.id, student_ids=[admin.id])
    (outcome,) = result.outcomes
    assert outcome.status is EnrollmentStatus.NOT_A_STUDENT
    assert outcome.student_id is None


# --------------------------------------------------------------------------- #
# Student listing
# --------------------------------------------------------------------------- #


async def test_list_students_ordered_by_name_paged_and_scoped(session):
    teacher = await make_user(session, UserRole.TEACHER)
    intruder = await make_user(session, UserRole.TEACHER)
    students = [await make_user(session, UserRole.STUDENT, name=n)
                for n in ("zoe", "Adam", "mia")]
    svc = service(session)
    cls = await svc.create_class(teacher.id, "C")
    await svc.enroll_students(teacher.id, cls.id, student_ids=[s.id for s in students])

    page = await svc.list_students(teacher.id, cls.id)
    assert [s.full_name for s in page.students] == ["Adam", "mia", "zoe"]
    assert page.total == 3
    assert all(s.enrolled_at is not None and s.email for s in page.students)

    paged = await svc.list_students(teacher.id, cls.id, limit=1, offset=1)
    assert [s.full_name for s in paged.students] == ["mia"]
    assert paged.total == 3

    with pytest.raises(ClassNotFoundError):
        await svc.list_students(intruder.id, cls.id)
    assert sorted(await svc.list_student_ids(teacher.id, cls.id)) == sorted(
        s.id for s in students)
    with pytest.raises(ClassNotFoundError):
        await svc.list_student_ids(intruder.id, cls.id)


# --------------------------------------------------------------------------- #
# Failure handling
# --------------------------------------------------------------------------- #


async def test_unexpected_failure_is_retried_then_unavailable(session, monkeypatch):
    teacher = await make_user(session, UserRole.TEACHER)
    calls = []

    async def boom(*_a, **_k):
        calls.append(1)
        raise RuntimeError("db down")

    svc = service(session, max_attempts=2)
    monkeypatch.setattr(session, "execute", boom)
    with pytest.raises(ClassUnavailableError) as info:
        await svc.list_classes(teacher.id)
    assert info.value.retryable is True
    assert len(calls) == 2
    assert "db down" not in info.value.user_message


# --------------------------------------------------------------------------- #
# Property: enrolment is idempotent for any mix of references
# --------------------------------------------------------------------------- #


async def _repeat_enrolment(picks: list[int]) -> None:
    engine = create_async_engine("sqlite+aiosqlite://", poolclass=StaticPool,
                                 connect_args={"check_same_thread": False})
    async with engine.begin() as conn:
        await conn.run_sync(class_metadata().create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    try:
        async with factory() as session:
            teacher = await make_user(session, UserRole.TEACHER)
            pool = [await make_user(session, UserRole.STUDENT) for _ in range(3)]
            pool += [await make_user(session, UserRole.TEACHER) for _ in range(3)]
            svc = service(session)
            cls = await svc.create_class(teacher.id, "C")
            ids = [pool[i].id for i in picks]

            await svc.enroll_students(teacher.id, cls.id, student_ids=ids)
            count = (await svc.get_class(teacher.id, cls.id)).student_count
            again = await svc.enroll_students(teacher.id, cls.id, student_ids=ids)

            assert count == len({pool[i].id for i in picks if i < 3})
            assert again.enrolled == 0
            assert (await svc.get_class(teacher.id, cls.id)).student_count == count
    finally:
        await engine.dispose()


@pytest.mark.parametrize("picks", [
    [0], [0, 0, 0], [0, 1, 2], [3], [0, 3, 4, 5], [2, 2, 5, 1, 1, 0, 3],
])
async def test_repeated_enrolment_changes_nothing(picks):
    """Requirement 9.1: any mix of students and non-students is idempotent."""
    await _repeat_enrolment(picks)

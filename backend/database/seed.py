"""Seed data for a fresh GapFinder AI database (task 32.2, Req 10.2).

Run after the migrations have been applied (``scripts/seed.sh`` does this inside
the production compose stack)::

    python -m backend.database.seed --profile admin
    python -m backend.database.seed --profile demo

Profiles:

``admin``  Creates the first administrator account. Needed on a new
           production database because self-registration only creates
           ``student`` and ``teacher`` accounts.
``demo``   Creates a demo teacher, two students, a class with both students
           enrolled, and a small topic tree for the first student. Meant for
           development and evaluation.

No credential has a default value: passwords are read from the environment
(``SEED_ADMIN_PASSWORD``, ``SEED_DEMO_PASSWORD``) and never logged. The seed is
idempotent. An existing account (matched case-insensitively by email) or row is
left untouched, so re-running it never overwrites a password changed since the
first run.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

import backend.models  # noqa: F401  (registers every model so relationships resolve)
from backend.models.classroom import ClassEnrollment, Classroom
from backend.models.topic import Topic
from backend.models.user import User, UserRole

PROFILE_ADMIN = "admin"
PROFILE_DEMO = "demo"

MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_BYTES = 72  # bcrypt ignores everything after 72 bytes

DEMO_TEACHER_EMAIL = "demo.teacher@example.com"
DEMO_STUDENT_EMAILS = ("demo.student1@example.com", "demo.student2@example.com")
DEMO_CLASS_NAME = "Demo Class"

# (name, description, importance, children)
_DEMO_TOPICS = (
    (
        "Mathematics",
        "Core mathematics syllabus",
        1.0,
        (
            ("Algebra", "Equations, inequalities and functions", 0.8, ()),
            ("Calculus", "Limits, derivatives and integrals", 0.9, ()),
        ),
    ),
)


class SeedError(Exception):
    """Invalid seed configuration (bad email, weak password, missing variable)."""


@dataclass
class SeedResult:
    """What a seed run created and what it found already in place."""

    created: list[str] = field(default_factory=list)
    existing: list[str] = field(default_factory=list)


# --------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------- #
def validate_email(email: str) -> str:
    """Return the lower-cased email, or raise ``SeedError`` if it is malformed."""
    value = (email or "").strip().lower()
    local, _, domain = value.partition("@")
    if not local or "." not in domain or " " in value or len(value) > 255:
        raise SeedError(f"Invalid email address: {email!r}")
    return value


def validate_password(password: str, label: str) -> str:
    """Apply the same length rules as ``POST /auth/register``."""
    if len(password or "") < MIN_PASSWORD_LENGTH:
        raise SeedError(f"{label} must be at least {MIN_PASSWORD_LENGTH} characters")
    if len(password.encode("utf-8")) > MAX_PASSWORD_BYTES:
        raise SeedError(f"{label} must be at most {MAX_PASSWORD_BYTES} bytes")
    return password


def _require_env(env: Mapping[str, str], name: str) -> str:
    value = env.get(name, "")
    if not value:
        raise SeedError(f"{name} must be set (it has no default)")
    return value


# --------------------------------------------------------------------- #
# Seeding
# --------------------------------------------------------------------- #
async def _get_user(session: AsyncSession, email: str) -> Optional[User]:
    result = await session.execute(select(User).where(func.lower(User.email) == email))
    return result.scalar_one_or_none()


async def _ensure_user(
    session: AsyncSession,
    result: SeedResult,
    *,
    email: str,
    password: str,
    full_name: str,
    role: UserRole,
) -> User:
    # Imported here so that validating arguments does not need passlib/jose.
    from backend.services.auth_service import hash_password

    user = await _get_user(session, email)
    if user is not None:
        result.existing.append(f"user {email}")
        return user
    user = User(
        email=email,
        password_hash=hash_password(password),
        full_name=full_name,
        role=role,
    )
    session.add(user)
    await session.flush()
    result.created.append(f"user {email} ({role.value})")
    return user


async def seed_admin(
    session: AsyncSession, *, email: str, password: str, full_name: str = "Administrator"
) -> SeedResult:
    """Create the administrator account if it does not exist."""
    email = validate_email(email)
    validate_password(password, "Admin password")
    result = SeedResult()
    await _ensure_user(
        session,
        result,
        email=email,
        password=password,
        full_name=full_name,
        role=UserRole.ADMIN,
    )
    await session.commit()
    return result


async def _ensure_topic(
    session: AsyncSession,
    result: SeedResult,
    *,
    user_id,
    parent: Optional[Topic],
    name: str,
    description: str,
    importance: float,
) -> Topic:
    query = select(Topic).where(Topic.user_id == user_id, Topic.name == name)
    query = query.where(
        Topic.parent_topic_id == parent.id if parent else Topic.parent_topic_id.is_(None)
    )
    topic = (await session.execute(query)).scalar_one_or_none()
    path = f"{parent.full_path} > {name}" if parent else name
    if topic is not None:
        result.existing.append(f"topic {path}")
        return topic
    topic = Topic(
        user_id=user_id,
        parent_topic_id=parent.id if parent else None,
        name=name,
        description=description,
        importance=importance,
        hierarchy_level=(parent.hierarchy_level + 1) if parent else 1,
        full_path=path,
    )
    session.add(topic)
    await session.flush()
    result.created.append(f"topic {path}")
    return topic


async def seed_demo(session: AsyncSession, *, password: str) -> SeedResult:
    """Create the demo teacher, students, class, enrollments and topics."""
    validate_password(password, "Demo password")
    result = SeedResult()

    teacher = await _ensure_user(
        session,
        result,
        email=DEMO_TEACHER_EMAIL,
        password=password,
        full_name="Demo Teacher",
        role=UserRole.TEACHER,
    )
    students = [
        await _ensure_user(
            session,
            result,
            email=email,
            password=password,
            full_name=f"Demo Student {index}",
            role=UserRole.STUDENT,
        )
        for index, email in enumerate(DEMO_STUDENT_EMAILS, start=1)
    ]

    classroom = (
        await session.execute(
            select(Classroom).where(
                Classroom.teacher_id == teacher.id, Classroom.name == DEMO_CLASS_NAME
            )
        )
    ).scalar_one_or_none()
    if classroom is None:
        classroom = Classroom(
            teacher_id=teacher.id,
            name=DEMO_CLASS_NAME,
            description="Sample class created by the seed script",
        )
        session.add(classroom)
        await session.flush()
        result.created.append(f"class {DEMO_CLASS_NAME!r}")
    else:
        result.existing.append(f"class {DEMO_CLASS_NAME!r}")

    for student in students:
        enrolled = (
            await session.execute(
                select(ClassEnrollment.id).where(
                    ClassEnrollment.class_id == classroom.id,
                    ClassEnrollment.student_id == student.id,
                )
            )
        ).scalar_one_or_none()
        if enrolled is None:
            session.add(ClassEnrollment(class_id=classroom.id, student_id=student.id))
            await session.flush()
            result.created.append(f"enrollment {student.email}")
        else:
            result.existing.append(f"enrollment {student.email}")

    async def add_topics(parent: Optional[Topic], specs) -> None:
        for name, description, importance, children in specs:
            topic = await _ensure_topic(
                session,
                result,
                user_id=students[0].id,
                parent=parent,
                name=name,
                description=description,
                importance=importance,
            )
            await add_topics(topic, children)

    await add_topics(None, _DEMO_TOPICS)

    await session.commit()
    return result


# --------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backend.database.seed",
        description="Insert seed data into the database (idempotent).",
    )
    parser.add_argument(
        "--profile",
        choices=(PROFILE_ADMIN, PROFILE_DEMO),
        default=PROFILE_ADMIN,
        help="admin: first administrator (default). demo: sample users, class and topics.",
    )
    parser.add_argument(
        "--allow-demo-in-production",
        action="store_true",
        help="Permit the demo profile when ENVIRONMENT=production.",
    )
    return parser


def _check_args(args: argparse.Namespace, env: Mapping[str, str]) -> None:
    if (
        args.profile == PROFILE_DEMO
        and env.get("ENVIRONMENT", "").lower() == "production"
        and not args.allow_demo_in_production
    ):
        raise SeedError(
            "The demo profile creates accounts with a shared password and is refused "
            "when ENVIRONMENT=production. Pass --allow-demo-in-production to override."
        )


async def run(args: argparse.Namespace, env: Mapping[str, str]) -> SeedResult:
    """Validate the configuration, then seed using a real database session."""
    _check_args(args, env)
    if args.profile == PROFILE_ADMIN:
        email = validate_email(_require_env(env, "SEED_ADMIN_EMAIL"))
        password = validate_password(
            _require_env(env, "SEED_ADMIN_PASSWORD"), "SEED_ADMIN_PASSWORD"
        )
        full_name = env.get("SEED_ADMIN_NAME") or "Administrator"
        runner = lambda s: seed_admin(  # noqa: E731
            s, email=email, password=password, full_name=full_name
        )
    else:
        password = validate_password(
            _require_env(env, "SEED_DEMO_PASSWORD"), "SEED_DEMO_PASSWORD"
        )
        runner = lambda s: seed_demo(s, password=password)  # noqa: E731

    from backend.database.base import DatabaseManager

    session = await DatabaseManager.get_session()
    try:
        return await runner(session)
    except Exception:
        await session.rollback()
        raise
    finally:
        await session.close()
        await DatabaseManager.dispose()


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = asyncio.run(run(args, os.environ))
    except SeedError as exc:
        print(f"seed: error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # database unreachable, schema missing, ...
        print(
            f"seed: failed: {type(exc).__name__}: {exc}\n"
            "Have the migrations been applied? (scripts/migrate.sh)",
            file=sys.stderr,
        )
        return 1

    for line in result.created:
        print(f"created   {line}")
    for line in result.existing:
        print(f"unchanged {line} (already exists)")
    print(f"seed ({args.profile}): {len(result.created)} created, {len(result.existing)} unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())

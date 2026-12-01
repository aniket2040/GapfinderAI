"""Tests for the seed data script (task 32.2, Req 10.2).

Runs on in-memory SQLite with copies of the real tables.
"""

from __future__ import annotations

import argparse
from typing import AsyncIterator

import pytest
import pytest_asyncio
from sqlalchemy import MetaData, func, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.pool import StaticPool

from backend.database import seed
from backend.database.base import Base
from backend.models.classroom import ClassEnrollment, Classroom
from backend.models.topic import Topic
from backend.models.user import User, UserRole
from backend.services.auth_service import verify_password

TABLES = ("users", "documents", "topics", "classes", "class_enrollments")


@compiles(JSONB, "sqlite")
def _jsonb_as_json_on_sqlite(type_, compiler, **kw):  # pragma: no cover - DDL hook
    return "JSON"


def sqlite_metadata() -> MetaData:
    metadata = MetaData()
    for name in TABLES:
        table = Base.metadata.tables[name].to_metadata(metadata)
        table.c.id.server_default = None
        if "metadata" in table.c:
            table.c.metadata.server_default = None
        for index in list(table.indexes):
            if index.dialect_options["postgresql"].get("using") == "gin":
                table.indexes.discard(index)
    return metadata


@pytest_asyncio.fixture
async def session() -> AsyncIterator[AsyncSession]:
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as conn:
        await conn.run_sync(sqlite_metadata().create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as s:
        yield s
    await engine.dispose()


async def count(session: AsyncSession, model) -> int:
    return (await session.execute(select(func.count()).select_from(model))).scalar_one()


# --------------------------------------------------------------------------- #
# admin profile
# --------------------------------------------------------------------------- #
async def test_seed_admin_creates_admin_with_hashed_password(session):
    result = await seed.seed_admin(session, email="  Admin@Example.com ", password="s3cret-pass")

    admin = (await session.execute(select(User))).scalar_one()
    assert admin.email == "admin@example.com"
    assert admin.role == UserRole.ADMIN
    assert admin.password_hash != "s3cret-pass"
    assert verify_password("s3cret-pass", admin.password_hash)
    assert len(result.created) == 1 and not result.existing


async def test_seed_admin_is_idempotent_and_keeps_existing_password(session):
    await seed.seed_admin(session, email="admin@example.com", password="first-password")
    result = await seed.seed_admin(session, email="ADMIN@example.com", password="other-password")

    admin = (await session.execute(select(User))).scalar_one()
    assert verify_password("first-password", admin.password_hash)
    assert not result.created and len(result.existing) == 1


@pytest.mark.parametrize("password", ["short", "x" * 73, "é" * 37])
async def test_seed_admin_rejects_bad_passwords(session, password):
    with pytest.raises(seed.SeedError):
        await seed.seed_admin(session, email="admin@example.com", password=password)
    assert await count(session, User) == 0


@pytest.mark.parametrize("email", ["", "no-at-sign", "a@b", "a b@example.com"])
async def test_seed_admin_rejects_bad_emails(session, email):
    with pytest.raises(seed.SeedError):
        await seed.seed_admin(session, email=email, password="long-enough-pass")


# --------------------------------------------------------------------------- #
# demo profile
# --------------------------------------------------------------------------- #
async def test_seed_demo_creates_users_class_enrollments_and_topics(session):
    result = await seed.seed_demo(session, password="demo-password")

    users = (await session.execute(select(User))).scalars().all()
    assert sorted(u.role.value for u in users) == ["student", "student", "teacher"]
    assert all(verify_password("demo-password", u.password_hash) for u in users)

    classroom = (await session.execute(select(Classroom))).scalar_one()
    assert classroom.name == seed.DEMO_CLASS_NAME
    assert await count(session, ClassEnrollment) == 2

    topics = {t.full_path: t for t in (await session.execute(select(Topic))).scalars()}
    assert set(topics) == {
        "Mathematics",
        "Mathematics > Algebra",
        "Mathematics > Calculus",
    }
    assert topics["Mathematics"].hierarchy_level == 1
    assert topics["Mathematics > Calculus"].hierarchy_level == 2
    assert topics["Mathematics > Calculus"].parent_topic_id == topics["Mathematics"].id
    assert result.created and not result.existing


async def test_seed_demo_is_idempotent(session):
    await seed.seed_demo(session, password="demo-password")
    result = await seed.seed_demo(session, password="demo-password")

    assert not result.created
    assert await count(session, User) == 3
    assert await count(session, Classroom) == 1
    assert await count(session, ClassEnrollment) == 2
    assert await count(session, Topic) == 3


# --------------------------------------------------------------------------- #
# command line checks (no database needed)
# --------------------------------------------------------------------------- #
def parse(*argv):
    return seed.build_parser().parse_args(list(argv))


def test_demo_profile_refused_in_production_without_flag():
    args = parse("--profile", "demo")
    with pytest.raises(seed.SeedError, match="production"):
        seed._check_args(args, {"ENVIRONMENT": "production"})

    seed._check_args(parse("--profile", "demo", "--allow-demo-in-production"),
                     {"ENVIRONMENT": "production"})
    seed._check_args(args, {"ENVIRONMENT": "development"})


async def test_run_requires_credentials_from_environment():
    for env in ({}, {"SEED_ADMIN_EMAIL": "admin@example.com"},
                {"SEED_ADMIN_EMAIL": "admin@example.com", "SEED_ADMIN_PASSWORD": "short"}):
        with pytest.raises(seed.SeedError):
            await seed.run(argparse.Namespace(profile="admin", allow_demo_in_production=False), env)

    with pytest.raises(seed.SeedError, match="SEED_DEMO_PASSWORD"):
        await seed.run(argparse.Namespace(profile="demo", allow_demo_in_production=False), {})

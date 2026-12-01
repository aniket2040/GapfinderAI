"""Integration tests for audit logging against PostgreSQL (Requirements 11.6).

Covers persistence of audit entries (including the JSONB fields that record
inputs, processing steps, outputs, confidence scores and token usage),
tracking of AI decisions end to end through ``@audit_log``, and
``query_audit_logs``.

Each test runs in one transaction on a single connection that is rolled back
at the end, so no rows are left behind. Sessions handed to ``AuditService``
join that transaction through a savepoint, which makes the service's own
``commit`` and ``rollback`` safe to exercise.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import delete, text, update
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

import backend.models  # noqa: F401 - registers every table on Base.metadata
from backend.core.config import settings
from backend.core.redaction import REDACTED
from backend.database.base import Base
from backend.models.audit import AuditLog, AuditLogType, AuditStatus
from backend.models.user import User
from backend.services.audit_service import (
    AuditService,
    audit_annotate,
    audit_log,
    audit_step,
    query_audit_logs,
)

pytestmark = pytest.mark.requires_db

UTC = timezone.utc
JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dBjftJeZ4CVPmB92K27uhbUJU1p1r"


@dataclass
class AuditEnv:
    db: AsyncSession  # for seeding and queries
    service: AuditService  # writes through its own sessions on the same transaction
    component: str  # unique per test, to ignore rows of other data in the table


async def _audit_schema_is_current(conn) -> bool:
    columns = (
        await conn.execute(
            text(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = 'audit_logs'"
            )
        )
    ).scalars()
    return {"status", "inputs", "processing_steps", "outputs"} <= set(columns)


@pytest.fixture
async def audit_env():
    engine = create_async_engine(settings.DATABASE_URL)
    async with engine.connect() as conn:
        trans = await conn.begin()
        if not await _audit_schema_is_current(conn):
            # A database that has not run migration 0004 yet. DDL is
            # transactional in PostgreSQL, so this is undone by the rollback.
            await conn.execute(text("DROP TABLE IF EXISTS audit_logs"))
        await conn.run_sync(Base.metadata.create_all)

        db = AsyncSession(bind=conn, expire_on_commit=False)
        opened: list[AsyncSession] = []

        async def factory() -> AsyncSession:
            session = AsyncSession(
                bind=conn, expire_on_commit=False, join_transaction_mode="create_savepoint"
            )
            opened.append(session)
            return session

        try:
            yield AuditEnv(db, AuditService(factory), f"t-{uuid.uuid4().hex[:12]}")
        finally:
            for session in opened:
                await session.close()
            await db.close()
            await trans.rollback()
    await engine.dispose()


async def _user(env: AuditEnv, name: str = "u") -> uuid.UUID:
    user = User(
        id=uuid.uuid4(), email=f"{uuid.uuid4().hex}@t.io", password_hash="x", full_name=name
    )
    env.db.add(user)
    await env.db.flush()
    return user.id


async def _set_created_at(env: AuditEnv, entry: AuditLog, when: datetime) -> None:
    """``created_at`` is the transaction time on the server; tests need distinct times."""
    await env.db.execute(update(AuditLog).where(AuditLog.id == entry.id).values(created_at=when))


async def _fetch(env: AuditEnv, entry_id: uuid.UUID) -> AuditLog:
    env.db.expire_all()
    row = await env.db.get(AuditLog, entry_id)
    assert row is not None, "audit entry was not persisted"
    return row


async def _raw(env: AuditEnv, entry_id: uuid.UUID) -> str:
    """The stored JSON columns as text, to check that secrets never reach the database."""
    result = await env.db.execute(
        text(
            "SELECT concat_ws(' ', event_name, description, inputs::text, "
            "processing_steps::text, outputs::text, confidence_scores::text, "
            "token_usage::text) FROM audit_logs WHERE id = :id"
        ),
        {"id": entry_id},
    )
    return result.scalar_one()


# --------------------------------------------------------------------------- #
# Audit log creation
# --------------------------------------------------------------------------- #


class TestAuditLogCreation:
    async def test_entry_is_persisted_with_all_fields(self, audit_env):
        env = audit_env
        user_id, resource_id = await _user(env), uuid.uuid4()

        entry = await env.service.record(
            AuditLogType.QUIZ_CREATED,
            "quiz.create",
            user_id=user_id,
            description="Created a quiz",
            component=env.component,
            inputs={"topic": "Calvin Cycle", "question_count": 5},
            processing_steps=[{"step": "retrieve", "chunks": 4}, {"step": "generate"}],
            outputs={"quiz_id": str(resource_id), "questions": [1, 2, 3]},
            ai_model_used="gemini-x",
            confidence_scores={"overall": 0.8, "per_question": [0.9, 0.7]},
            resource_type="quiz",
            resource_id=resource_id,
            execution_time_ms=42,
            token_usage={"prompt_tokens": 10, "completion_tokens": 5},
            user_ip="2001:db8::1",
            user_agent="pytest",
        )

        assert entry is not None
        row = await _fetch(env, entry.id)
        assert row is not entry  # read back from the database
        assert row.user_id == user_id
        assert row.event_type is AuditLogType.QUIZ_CREATED
        assert row.event_name == "quiz.create"
        assert row.description == "Created a quiz"
        assert row.component == env.component
        assert row.status == "success" and row.error_type is None
        assert row.inputs == {"topic": "Calvin Cycle", "question_count": 5}
        assert row.processing_steps == [{"step": "retrieve", "chunks": 4}, {"step": "generate"}]
        assert row.outputs == {"quiz_id": str(resource_id), "questions": [1, 2, 3]}
        assert row.ai_model_used == "gemini-x"
        assert row.confidence_scores == {"overall": 0.8, "per_question": [0.9, 0.7]}
        assert row.resource_type == "quiz" and row.resource_id == resource_id
        assert row.execution_time_ms == "42"
        assert row.token_usage == {"prompt_tokens": 10, "completion_tokens": 5}
        assert row.user_ip == "2001:db8::1" and row.user_agent == "pytest"
        assert row.created_at is not None

    async def test_user_action_and_resource_access_are_persisted(self, audit_env):
        env = audit_env
        user_id, doc_id = await _user(env), uuid.uuid4()

        action = await env.service.record_user_action(
            "profile.update", user_id=user_id, component=env.component
        )
        access = await env.service.record_resource_access(
            "document", doc_id, user_id=user_id, access="download", component=env.component
        )

        rows = await query_audit_logs(env.db, component=env.component)
        by_id = {r.id: r for r in rows}
        assert by_id[action.id].event_type is AuditLogType.USER_ACTION
        assert by_id[access.id].event_type is AuditLogType.RESOURCE_ACCESS
        assert by_id[access.id].resource_type == "document"
        assert by_id[access.id].resource_id == doc_id

    async def test_credentials_never_reach_the_database(self, audit_env):
        env = audit_env

        entry = await env.service.record(
            AuditLogType.USER_LOGIN,
            f"login with Bearer {JWT}",
            description="password=hunter2",
            component=env.component,
            inputs={"email": "a@b.io", "password": "hunter2", "api_key": "sk-abcdefghijklmnopqrstuv"},
            processing_steps=[{"step": "verify", "access_token": JWT}],
            outputs={"access_token": JWT, "token_type": "bearer"},
            token_usage={"prompt_tokens": 3},
        )

        raw = await _raw(env, entry.id)
        for secret in ("hunter2", JWT, "sk-abcdefghijklmnopqrstuv"):
            assert secret not in raw
        row = await _fetch(env, entry.id)
        assert row.inputs["password"] == REDACTED
        assert row.outputs["access_token"] == REDACTED
        assert row.inputs["email"] == "a@b.io"
        assert row.token_usage == {"prompt_tokens": 3}

    async def test_entry_written_in_callers_transaction_follows_its_rollback(self, audit_env):
        env = audit_env
        session = AsyncSession(
            bind=env.db.bind, expire_on_commit=False, join_transaction_mode="create_savepoint"
        )
        try:
            request_tx = await session.begin_nested()
            kept = await env.service.record(
                AuditLogType.USER_ACTION, "in-tx", component=env.component, session=session
            )
            assert kept is not None
            await session.flush()
            assert [r.id for r in await query_audit_logs(session, component=env.component)] == [
                kept.id
            ]

            await request_tx.rollback()

            assert await query_audit_logs(session, component=env.component) == []
        finally:
            await session.close()

    async def test_database_error_is_swallowed_and_later_entries_still_work(self, audit_env):
        env = audit_env

        # A user that does not exist violates the foreign key on commit.
        lost = await env.service.record(
            AuditLogType.USER_ACTION, "bad-user", user_id=uuid.uuid4(), component=env.component
        )
        later = await env.service.record(
            AuditLogType.USER_ACTION, "good", component=env.component
        )

        assert lost is None
        assert later is not None
        rows = await query_audit_logs(env.db, component=env.component)
        assert [r.event_name for r in rows] == ["good"]

    async def test_database_error_does_not_break_decorated_function(self, audit_env):
        env = audit_env

        @audit_log(
            AuditLogType.PLAN_GENERATED,
            component=env.component,
            user_id=lambda args, result: uuid.uuid4(),  # unknown user: the write fails
            service=env.service,
        )
        async def generate() -> dict:
            return {"plan": "ok"}

        assert await generate() == {"plan": "ok"}
        assert await query_audit_logs(env.db, component=env.component) == []

    async def test_entry_outlives_a_deleted_user(self, audit_env):
        env = audit_env
        user_id = await _user(env)
        entry = await env.service.record(
            AuditLogType.USER_ACTION, "x", user_id=user_id, component=env.component
        )

        await env.db.execute(delete(User).where(User.id == user_id))

        assert (await _fetch(env, entry.id)).user_id is None


# --------------------------------------------------------------------------- #
# AI decision tracking
# --------------------------------------------------------------------------- #


class TestAIDecisionTracking:
    async def test_successful_ai_call_is_tracked_end_to_end(self, audit_env):
        env = audit_env
        user_id = await _user(env)

        @audit_log(
            AuditLogType.ANSWER_EVALUATED,
            "answer.evaluate",
            component=env.component,
            resource_type="answer",
            resource_id="answer_id",
            confidence=lambda result: {"score": result["confidence"]},
            service=env.service,
        )
        async def evaluate(user_id: uuid.UUID, answer_id: uuid.UUID, answer_text: str) -> dict:
            audit_step("retrieve_context", chunks=3)
            audit_step("grade", rubric="key-points")
            audit_annotate(token_usage={"prompt_tokens": 120, "completion_tokens": 30})
            return {"score": 0.75, "confidence": 0.9, "feedback": "Good"}

        answer_id = uuid.uuid4()
        result = await evaluate(user_id, answer_id, "Plants split water")

        assert result["score"] == 0.75
        (row,) = await query_audit_logs(env.db, component=env.component)
        assert row.event_type is AuditLogType.ANSWER_EVALUATED
        assert row.event_name == "answer.evaluate"
        assert row.user_id == user_id
        assert row.status == "success"
        assert row.ai_model_used == settings.LLM_MODEL
        # inputs
        assert row.inputs == {
            "user_id": str(user_id),
            "answer_id": str(answer_id),
            "answer_text": "Plants split water",
        }
        # processing steps, in order
        assert [s["step"] for s in row.processing_steps] == ["retrieve_context", "grade"]
        assert row.processing_steps[0]["chunks"] == 3
        # outputs and decision details
        assert row.outputs == {"score": 0.75, "confidence": 0.9, "feedback": "Good"}
        assert row.confidence_scores == {"score": 0.9}
        assert row.token_usage == {"prompt_tokens": 120, "completion_tokens": 30}
        assert row.resource_type == "answer" and row.resource_id == answer_id
        assert int(row.execution_time_ms) >= 0

    async def test_failed_ai_call_is_tracked_and_exception_propagates(self, audit_env):
        env = audit_env
        user_id = await _user(env)

        class LLMUnavailable(Exception):
            pass

        @audit_log(AuditLogType.QUESTION_GENERATED, component=env.component, service=env.service)
        async def generate(user_id: uuid.UUID, api_key: str) -> None:
            audit_step("prompt_built")
            raise LLMUnavailable(f"quota exceeded for {JWT}")

        with pytest.raises(LLMUnavailable):
            await generate(user_id, "sk-abcdefghijklmnopqrstuv")

        (row,) = await query_audit_logs(env.db, component=env.component)
        assert row.status == "failure"
        assert row.error_type == "LLMUnavailable"
        assert row.user_id == user_id
        assert row.outputs == {"error": "LLMUnavailable"}
        assert row.inputs["api_key"] == REDACTED
        assert [s["step"] for s in row.processing_steps] == ["prompt_built"]
        assert JWT not in await _raw(env, row.id)

    async def test_ai_decisions_can_be_listed_by_type_with_their_details(self, audit_env):
        env = audit_env
        user_id = await _user(env)

        @audit_log(AuditLogType.GAP_ANALYZED, component=env.component, service=env.service)
        async def analyze(user_id: uuid.UUID) -> dict:
            audit_annotate(confidence_scores={"weak_topics": 0.6})
            return {"weak_topics": ["Light Reactions"]}

        @audit_log(AuditLogType.PLAN_GENERATED, component=env.component, service=env.service)
        async def plan(user_id: uuid.UUID) -> dict:
            return {"days": 7}

        await analyze(user_id)
        await plan(user_id)

        gaps = await query_audit_logs(
            env.db, user_id=user_id, event_type=AuditLogType.GAP_ANALYZED
        )
        assert len(gaps) == 1
        assert gaps[0].confidence_scores == {"weak_topics": 0.6}
        assert gaps[0].outputs == {"weak_topics": ["Light Reactions"]}
        assert gaps[0].ai_model_used == settings.LLM_MODEL


# --------------------------------------------------------------------------- #
# Audit query functionality
# --------------------------------------------------------------------------- #


class TestQueryAuditLogs:
    async def _seed(self, env: AuditEnv):
        """Entries of two users with distinct types, resources, status and times."""
        a, b = await _user(env, "a"), await _user(env, "b")
        r1, r2 = uuid.uuid4(), uuid.uuid4()
        base = datetime(2030, 1, 1, 12, 0, tzinfo=UTC)
        specs = [
            # name, type, user, resource_type, resource_id, status, offset in hours
            ("e0", AuditLogType.QUIZ_CREATED, a, "quiz", r1, "success", 0),
            ("e1", AuditLogType.ANSWER_EVALUATED, a, "answer", r2, "success", 1),
            ("e2", AuditLogType.QUIZ_CREATED, b, "quiz", r2, "failure", 2),
            ("e3", AuditLogType.USER_ACTION, b, None, None, "success", 3),
            ("e4", AuditLogType.QUIZ_CREATED, a, "quiz", r1, "failure", 4),
        ]
        entries = {}
        for name, etype, uid, rtype, rid, status, hours in specs:
            entry = await env.service.record(
                etype, name, user_id=uid, component=env.component,
                resource_type=rtype, resource_id=rid, status=status,
            )
            await _set_created_at(env, entry, base + timedelta(hours=hours))
            entries[name] = entry
        return a, b, r1, r2, base, entries

    @staticmethod
    def _names(rows) -> list[str]:
        return [r.event_name for r in rows]

    async def test_returns_newest_first(self, audit_env):
        env = audit_env
        await self._seed(env)

        rows = await query_audit_logs(env.db, component=env.component)

        assert self._names(rows) == ["e4", "e3", "e2", "e1", "e0"]

    async def test_filter_by_user(self, audit_env):
        env = audit_env
        a, b, *_ = await self._seed(env)

        assert self._names(await query_audit_logs(env.db, user_id=a)) == ["e4", "e1", "e0"]
        assert self._names(await query_audit_logs(env.db, user_id=str(b))) == ["e3", "e2"]

    async def test_filter_by_event_type(self, audit_env):
        env = audit_env
        await self._seed(env)

        rows = await query_audit_logs(
            env.db, component=env.component, event_type=AuditLogType.QUIZ_CREATED
        )

        assert self._names(rows) == ["e4", "e2", "e0"]

    async def test_filter_by_status(self, audit_env):
        env = audit_env
        await self._seed(env)

        failures = await query_audit_logs(env.db, component=env.component, status="failure")
        successes = await query_audit_logs(
            env.db, component=env.component, status=AuditStatus.SUCCESS
        )

        assert self._names(failures) == ["e4", "e2"]
        assert self._names(successes) == ["e3", "e1", "e0"]

    async def test_filter_by_resource(self, audit_env):
        env = audit_env
        _, _, r1, r2, *_ = await self._seed(env)

        by_id = await query_audit_logs(env.db, component=env.component, resource_id=r2)
        by_type = await query_audit_logs(env.db, component=env.component, resource_type="quiz")
        by_both = await query_audit_logs(
            env.db, component=env.component, resource_type="quiz", resource_id=str(r1)
        )

        assert self._names(by_id) == ["e2", "e1"]
        assert self._names(by_type) == ["e4", "e2", "e0"]
        assert self._names(by_both) == ["e4", "e0"]

    async def test_filter_by_component_excludes_other_components(self, audit_env):
        env = audit_env
        await self._seed(env)
        await env.service.record(AuditLogType.USER_ACTION, "other", component=f"{env.component}-x")

        rows = await query_audit_logs(env.db, component=f"{env.component}-x")

        assert self._names(rows) == ["other"]

    async def test_filters_combine_with_and(self, audit_env):
        env = audit_env
        a, *_ = await self._seed(env)

        rows = await query_audit_logs(
            env.db, component=env.component, user_id=a,
            event_type=AuditLogType.QUIZ_CREATED, status="failure",
        )

        assert self._names(rows) == ["e4"]

    async def test_time_range_is_since_inclusive_until_exclusive(self, audit_env):
        env = audit_env
        *_, base, _ = await self._seed(env)

        rows = await query_audit_logs(
            env.db, component=env.component,
            since=base + timedelta(hours=1), until=base + timedelta(hours=3),
        )
        only_since = await query_audit_logs(
            env.db, component=env.component, since=base + timedelta(hours=4)
        )
        only_until = await query_audit_logs(
            env.db, component=env.component, until=base + timedelta(hours=1)
        )

        assert self._names(rows) == ["e2", "e1"]
        assert self._names(only_since) == ["e4"]
        assert self._names(only_until) == ["e0"]

    async def test_limit_and_offset_page_through_results(self, audit_env):
        env = audit_env
        await self._seed(env)

        first = await query_audit_logs(env.db, component=env.component, limit=2)
        second = await query_audit_logs(env.db, component=env.component, limit=2, offset=2)
        last = await query_audit_logs(env.db, component=env.component, limit=2, offset=4)

        assert self._names(first) == ["e4", "e3"]
        assert self._names(second) == ["e2", "e1"]
        assert self._names(last) == ["e0"]

    async def test_limit_is_clamped(self, audit_env):
        env = audit_env
        await self._seed(env)

        at_least_one = await query_audit_logs(env.db, component=env.component, limit=0)
        huge = await query_audit_logs(env.db, component=env.component, limit=10**9)

        assert self._names(at_least_one) == ["e4"]
        assert len(huge) == 5

    async def test_unparsable_ids_match_nothing(self, audit_env):
        env = audit_env
        await self._seed(env)

        assert await query_audit_logs(env.db, component=env.component, user_id="nope") == []
        assert await query_audit_logs(env.db, component=env.component, resource_id="nope") == []

    async def test_no_match_returns_empty_list(self, audit_env):
        env = audit_env

        assert await query_audit_logs(env.db, component=env.component) == []
        assert await query_audit_logs(env.db, user_id=uuid.uuid4()) == []

    async def test_invalid_event_type_or_status_is_rejected(self, audit_env):
        env = audit_env

        with pytest.raises(ValueError):
            await query_audit_logs(env.db, event_type="not-a-type")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            await query_audit_logs(env.db, status="maybe")

    async def test_event_type_accepts_its_string_value(self, audit_env):
        env = audit_env
        await self._seed(env)

        rows = await query_audit_logs(
            env.db, component=env.component, event_type="user_action"  # type: ignore[arg-type]
        )

        assert self._names(rows) == ["e3"]

"""Tests for the query optimizations of task 27.2 (Req 10.2, 10.8).

Covers the index declarations (foreign keys, composite filter/sort indexes),
their match with migration 0005, and the batched answer-record query that
replaces one query per student.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from sqlalchemy import event
from sqlalchemy.schema import UniqueConstraint

import backend.models  # noqa: F401  (registers every model on Base.metadata)
from backend.ai.gap.performance import (
    USER_BATCH_SIZE,
    fetch_topic_answer_records,
    fetch_topic_answer_records_by_user,
)
from backend.database.base import Base
from backend.models.embedding import VectorBase
from backend.models.quiz import AttemptStatus
from tests.unit.test_gap_performance import T0, Seeder, session  # noqa: F401

MIGRATION = Path(__file__).resolve().parents[2] / "alembic" / "versions" / "0005_query_optimization_indexes.py"


def _all_tables():
    return [*Base.metadata.tables.values(), *VectorBase.metadata.tables.values()]


def _indexed_column_lists(table) -> list[list[str]]:
    """Leading-column lists of every index and unique constraint of ``table``."""
    lists = [[c.name for c in ix.columns] for ix in table.indexes]
    lists += [[c.name for c in con.columns]
              for con in table.constraints if isinstance(con, UniqueConstraint)]
    lists.append([c.name for c in table.primary_key.columns])
    return [cols for cols in lists if cols]


def _migration():
    spec = importlib.util.spec_from_file_location("migration_0005", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_foreign_key_column_leads_an_index():
    missing = []
    for table in _all_tables():
        leading = {cols[0] for cols in _indexed_column_lists(table) if cols}
        for fk in table.foreign_key_constraints:
            first = list(fk.columns)[0].name
            if first not in leading:
                missing.append(f"{table.name}.{first}")
    assert missing == []


@pytest.mark.parametrize("name,table,columns", [
    ("ix_documents_user_id_uploaded_at", "documents", ["user_id", "uploaded_at", "id"]),
    ("ix_revision_plans_user_id_created_at", "revision_plans", ["user_id", "created_at", "id"]),
    ("ix_quiz_attempts_user_id_quiz_id_status", "quiz_attempts", ["user_id", "quiz_id", "status"]),
    ("ix_gap_reports_user_id_generated_at", "gap_reports", ["user_id", "generated_at", "id"]),
    ("ix_assistant_sessions_user_id_started_at", "assistant_sessions", ["user_id", "started_at", "id"]),
    ("ix_audit_logs_event_type_created_at", "audit_logs", ["event_type", "created_at"]),
])
def test_composite_indexes_are_declared_on_the_models(name, table, columns):
    indexes = {ix.name: ix for ix in Base.metadata.tables[table].indexes}
    assert name in indexes
    assert [c.name for c in indexes[name].columns] == columns


def test_expression_indexes_are_declared_on_the_models():
    users = {ix.name: ix for ix in Base.metadata.tables["users"].indexes}
    classes = {ix.name: ix for ix in Base.metadata.tables["classes"].indexes}
    assert "lower(email)" in str(users["ix_users_email_lower"].expressions[0])
    assert "lower(name)" in str(classes["ix_classes_teacher_id_lower_name"].expressions[1])


def test_migration_0005_creates_exactly_the_model_indexes():
    migration = _migration()
    assert (migration.revision, migration.down_revision) == ("0005", "0004")
    by_name = {ix.name: (ix.table.name, len(list(ix.expressions)))
               for table in Base.metadata.tables.values() for ix in table.indexes}
    for name, table, columns in migration.INDEXES:
        assert by_name.get(name) == (table, len(columns)), name
    names = [name for name, _, _ in migration.INDEXES]
    assert len(names) == len(set(names))
    assert all(len(name) <= 63 for name in names)  # PostgreSQL identifier limit


# --------------------------------------------------------------------------- #
# Batched answer records (N+1 fix)
# --------------------------------------------------------------------------- #


async def _seed_students(session, count: int):
    seed = Seeder(session)
    students = []
    for index in range(count):
        user = await seed.user()
        topic = await seed.topic(user, f"Topic {index}")
        attempt = await seed.attempt(user, index)
        for score in (0.2, 0.8):
            await seed.answer(attempt, await seed.question(user, topic), score)
        students.append(user)
    # one student with no answers, one with an unfinished attempt
    students.append(await seed.user())
    running_user = await seed.user()
    running = await seed.attempt(running_user, 5, status=AttemptStatus.IN_PROGRESS)
    await seed.answer(running, await seed.question(running_user, await seed.topic(running_user, "T")), 1.0)
    students.append(running_user)
    await session.commit()
    return students


async def test_batched_records_match_per_user_queries(session):  # noqa: F811
    students = await _seed_students(session, 3)
    ids = [s.id for s in students]

    batched = await fetch_topic_answer_records_by_user(session, ids)

    assert list(batched) == ids
    for uid in ids:
        assert batched[uid] == await fetch_topic_answer_records(session, uid)
    assert batched[students[3].id] == []  # no answers: present but empty
    done = await fetch_topic_answer_records_by_user(session, ids, completed_only=True)
    assert done[students[4].id] == []
    assert len(batched[students[4].id]) == 1


async def test_batched_records_use_one_query_per_batch_not_per_user(session):  # noqa: F811
    students = await _seed_students(session, 4)
    ids = [s.id for s in students]
    statements: list[str] = []

    def count(conn, cursor, statement, *args):
        statements.append(statement)

    engine = session.bind.sync_engine
    event.listen(engine, "before_cursor_execute", count)
    try:
        await fetch_topic_answer_records_by_user(session, ids)
        batched = len(statements)
        statements.clear()
        for uid in ids:
            await fetch_topic_answer_records(session, uid)
        per_user = len(statements)
    finally:
        event.remove(engine, "before_cursor_execute", count)

    assert batched == 1
    assert per_user == len(ids)
    assert USER_BATCH_SIZE >= 100


async def test_batched_records_filters_and_empty_inputs(session):  # noqa: F811
    students = await _seed_students(session, 2)
    ids = [s.id for s in students[:2]]

    assert await fetch_topic_answer_records_by_user(session, []) == {}
    assert await fetch_topic_answer_records_by_user(session, ids, topic_ids=[]) == {i: [] for i in ids}
    late = await fetch_topic_answer_records_by_user(session, ids, since=T0.replace(year=T0.year + 1))
    assert late == {i: [] for i in ids}
    # users are never mixed: each record belongs to the user's own topic
    batched = await fetch_topic_answer_records_by_user(session, ids)
    assert {r.topic_name for r in batched[ids[0]]} == {"Topic 0"}
    assert {r.topic_name for r in batched[ids[1]]} == {"Topic 1"}

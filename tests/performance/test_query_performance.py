"""Query counts and response times of the class analytics queries (task 27.4, Req 10.8).

Runs on in-memory SQLite with a small seeded dataset, so it needs no server.
The main check is that the number of statements does not grow with the number
of students (the N+1 fix of task 27.2); the time bound is a loose safety net.
"""

from __future__ import annotations

import pytest

import backend.ai.gap.performance as performance
from backend.ai.gap.performance import (
    fetch_topic_answer_records,
    fetch_topic_answer_records_by_user,
)
from tests.performance.helpers import record_statements, stopwatch
from tests.unit.test_gap_performance import Seeder, session  # noqa: F401

ANSWERS_PER_STUDENT = 3


async def _seed_class(session, students: int):
    seed = Seeder(session)
    ids = []
    for index in range(students):
        user = await seed.user()
        topic = await seed.topic(user, f"Topic {index % 4}")
        attempt = await seed.attempt(user, index)
        for n in range(ANSWERS_PER_STUDENT):
            await seed.answer(attempt, await seed.question(user, topic), n / 4)
        ids.append(user.id)
    await session.commit()
    return ids


def _count_statements(session):
    return record_statements(session.bind.sync_engine)


async def test_statement_count_does_not_grow_with_class_size(session):  # noqa: F811
    ids = await _seed_class(session, 24)
    counts = {}
    for size in (3, 12, 24):
        with _count_statements(session) as log:
            records = await fetch_topic_answer_records_by_user(session, ids[:size])
        counts[size] = len(log)
        assert sum(len(rows) for rows in records.values()) == size * ANSWERS_PER_STUDENT

    assert counts == {3: 1, 12: 1, 24: 1}


async def test_the_per_student_loop_it_replaced_costs_one_statement_per_student(session):  # noqa: F811
    ids = await _seed_class(session, 12)

    with _count_statements(session) as log:
        for uid in ids:
            await fetch_topic_answer_records(session, uid)

    assert len(log) == len(ids)


async def test_large_classes_are_split_into_batches_of_the_configured_size(session, monkeypatch):  # noqa: F811
    ids = await _seed_class(session, 25)
    monkeypatch.setattr(performance, "USER_BATCH_SIZE", 10)

    with _count_statements(session) as log:
        records = await fetch_topic_answer_records_by_user(session, ids)

    assert len(log) == 3  # ceil(25 / 10)
    assert list(records) == ids


async def test_class_query_responds_quickly_on_a_small_seeded_class(session):  # noqa: F811
    ids = await _seed_class(session, 30)

    with stopwatch() as elapsed:
        for _ in range(10):
            records = await fetch_topic_answer_records_by_user(session, ids)

    assert len(records) == 30
    assert elapsed["seconds"] < 10  # normally a few milliseconds per call

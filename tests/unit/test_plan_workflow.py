"""Tests for the revision planning workflow nodes (task 17.2, Req 6.1, 6.2,
6.6, 10.1)."""

from __future__ import annotations

import uuid
from datetime import date, datetime, timedelta, timezone
from typing import AsyncIterator, Optional

import pytest
import pytest_asyncio
from sqlalchemy import MetaData
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.pool import StaticPool

from backend.ai.plan.prioritization import PrioritizationConfig
from backend.ai.workflows.plan_workflow import (
    MSG_DEPENDENCY_CYCLE,
    MSG_GAP_REPORT_NOT_FOUND,
    MSG_INVALID_REQUEST,
    MSG_NOTHING_TO_PLAN,
    MSG_TOPICS_MISSING,
    PlanWorkflowDeps,
    build_revision_plan_workflow,
    prerequisite_ids,
    report_topics_from_payload,
    run_revision_planning,
)
from backend.database.base import Base
from backend.models.analytics import GapReport
from backend.models.topic import Topic
from backend.models.user import User, UserRole

# content_chunks / topic_content_mappings: get_materials reads mapped chunks
TABLES = ("users", "documents", "content_chunks", "topics", "topic_content_mappings",
          "gap_reports")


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
    engine = create_async_engine("sqlite+aiosqlite://", poolclass=StaticPool,
                                 connect_args={"check_same_thread": False})
    async with engine.begin() as conn:
        await conn.run_sync(sqlite_metadata().create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as s:
        yield s
    await engine.dispose()


async def make_user(session: AsyncSession) -> User:
    u = User(id=uuid.uuid4(), email=f"{uuid.uuid4().hex}@example.com",
             password_hash="x", full_name="Student", role=UserRole.STUDENT)
    session.add(u)
    await session.flush()
    return u


async def make_topic(session: AsyncSession, user: User, name: str, *,
                     importance: float = 1.0, parent: Optional[Topic] = None,
                     prerequisites: Optional[list] = None) -> Topic:
    t = Topic(id=uuid.uuid4(), user_id=user.id, name=name, importance=importance,
              hierarchy_level=parent.hierarchy_level + 1 if parent else 1,
              parent_topic_id=parent.id if parent else None,
              metadata_={"prerequisites": prerequisites} if prerequisites is not None else {})
    session.add(t)
    await session.flush()
    return t


def entry(topic: Topic | uuid.UUID, level: str, score: Optional[float]) -> dict:
    tid = topic.id if isinstance(topic, Topic) else topic
    return {"topic_id": str(tid), "topic_name": getattr(topic, "name", None),
            "level": level, "score_pct": score}


def payload(*entries: dict) -> dict:
    return {"version": 1, "topics": list(entries)}


async def save_report(session: AsyncSession, user: User, data: dict) -> GapReport:
    r = GapReport(id=uuid.uuid4(), user_id=user.id, report_data=data,
                  weak_topic_ids=[], medium_topic_ids=[], strong_topic_ids=[],
                  generated_at=datetime(2024, 1, 1, tzinfo=timezone.utc), metadata_={})
    session.add(r)
    await session.flush()
    return r


def names(topics) -> list[str]:
    return [t.topic.name for t in topics]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def test_report_topics_from_payload_keeps_weak_and_medium_with_scores():
    a, b, c, d = (uuid.uuid4() for _ in range(4))
    out = report_topics_from_payload(payload(
        entry(a, "weak", 20), entry(b, "strong", 90), entry(c, "medium", None),
        entry(d, "medium", 55), entry(a, "medium", 60), {"topic_id": "bad", "level": "weak",
                                                         "score_pct": 1},
    ))
    assert [(t.topic_id, t.level, t.score_pct) for t in out] == [(a, "weak", 20.0),
                                                                 (d, "medium", 55.0)]


def test_prerequisite_ids_ignores_malformed_values():
    a = uuid.uuid4()
    assert prerequisite_ids({"prerequisites": [str(a), "nope", 3, a]}) == [a]
    assert prerequisite_ids({"prerequisites": "x"}) == []
    assert prerequisite_ids(None) == []


# --------------------------------------------------------------------------- #
# Workflow
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_plan_from_stored_report_prioritizes_and_allocates(session):
    user = await make_user(session)
    weak = await make_topic(session, user, "Weak", importance=0.5)
    medium = await make_topic(session, user, "Medium", importance=1.0)
    strong = await make_topic(session, user, "Strong")
    report = await save_report(session, user, payload(
        entry(medium, "medium", 60), entry(weak, "weak", 20), entry(strong, "strong", 90)))

    state = await run_revision_planning(
        {"user_id": str(user.id), "gap_report_id": str(report.id),
         "time_available": timedelta(hours=2)},
        PlanWorkflowDeps(session))

    assert state.get("error") is None
    assert state["total_minutes"] == 120
    # weak: 0.7*0.8 + 0.3*0.5 = 0.71; medium: 0.5*0.4 + 0.3*1 = 0.5
    assert names(state["prioritized_topics"]) == ["Weak", "Medium"]
    assert [p.priority for p in state["prioritized_topics"]] == pytest.approx([0.71, 0.5])
    assert state["has_dependencies"] is False
    assert names(state["ordered_topics"]) == ["Weak", "Medium"]
    minutes = [a.minutes for a in state["allocations"]]
    assert sum(minutes) == 120 and minutes[0] > minutes[1]
    assert state["warnings"] == []


@pytest.mark.asyncio
async def test_full_plan_schedules_activities_reviews_and_checkpoints(session):
    user = await make_user(session)
    a = await make_topic(session, user, "A")
    b = await make_topic(session, user, "B")
    start = date(2025, 3, 3)
    exam = start + timedelta(days=10)
    state = await run_revision_planning(
        {"user_id": user.id, "gap_report": payload(entry(a, "weak", 10), entry(b, "medium", 55)),
         "total_minutes": 120, "exam_date": exam},
        PlanWorkflowDeps(session, clock=lambda: start))

    assert state.get("error") is None
    assert state["start_date"] == start
    assert sum(x.estimated_minutes for x in state["activities"]) == 120
    planned = [s.activity_id for s in state["schedule"] if s.kind == "activity"]
    assert sorted(planned) == sorted(x.id for x in state["activities"])
    assert any(s.kind == "spaced_review" for s in state["schedule"])
    assert all(s.scheduled_date < exam for s in state["schedule"])
    assert state["checkpoints"][-1].kind == "pre_exam"
    assert state["estimated_completion_date"] == exam - timedelta(days=1)


@pytest.mark.asyncio
async def test_prerequisites_reorder_topics(session):
    user = await make_user(session)
    basics = await make_topic(session, user, "Basics")
    advanced = await make_topic(session, user, "Advanced", prerequisites=[str(basics.id)])
    parent = await make_topic(session, user, "Parent")
    child = await make_topic(session, user, "Child", parent=parent)
    # Advanced and Child rank higher but need Basics / Parent first.
    data = payload(entry(advanced, "weak", 0), entry(basics, "medium", 60),
                   entry(child, "weak", 10), entry(parent, "medium", 65))

    state = await run_revision_planning(
        {"user_id": user.id, "gap_report": data, "total_minutes": 100},
        PlanWorkflowDeps(session))

    assert names(state["prioritized_topics"]) == ["Advanced", "Child", "Basics", "Parent"]
    assert state["has_dependencies"] is True
    order = names(state["ordered_topics"])
    assert order.index("Basics") < order.index("Advanced")
    assert order.index("Parent") < order.index("Child")
    assert state["dependencies"][advanced.id] == frozenset({basics.id})
    assert names(a.topic for a in state["allocations"]) == order
    assert sum(a.minutes for a in state["allocations"]) == 100


@pytest.mark.asyncio
async def test_prerequisite_chain_through_unplanned_topic(session):
    user = await make_user(session)
    a = await make_topic(session, user, "A")
    b = await make_topic(session, user, "B", prerequisites=[str(a.id)])  # strong, unplanned
    c = await make_topic(session, user, "C", prerequisites=[str(b.id)])
    state = await run_revision_planning(
        {"user_id": user.id, "gap_report": payload(entry(c, "weak", 0), entry(a, "medium", 60),
                                                   entry(b, "strong", 95)),
         "total_minutes": 30},
        PlanWorkflowDeps(session))
    assert names(state["ordered_topics"]) == ["A", "C"]


@pytest.mark.asyncio
async def test_cycle_is_broken_with_warning(session):
    user = await make_user(session)
    x = await make_topic(session, user, "X")
    y = await make_topic(session, user, "Y", prerequisites=[str(x.id)])
    x.metadata_ = {"prerequisites": [str(y.id)]}
    await session.flush()
    state = await run_revision_planning(
        {"user_id": user.id, "gap_report": payload(entry(x, "weak", 10), entry(y, "weak", 30)),
         "total_minutes": 60},
        PlanWorkflowDeps(session))
    assert names(state["ordered_topics"]) == ["X", "Y"]
    assert state["broken_dependencies"] == [(y.id, x.id)]
    assert MSG_DEPENDENCY_CYCLE.format(count=1) in state["warnings"]


@pytest.mark.asyncio
async def test_other_users_topics_and_missing_topics_are_skipped(session):
    user, other = await make_user(session), await make_user(session)
    mine = await make_topic(session, user, "Mine")
    foreign = await make_topic(session, other, "Foreign")
    gone = uuid.uuid4()
    mine.metadata_ = {"prerequisites": [str(foreign.id)]}
    await session.flush()
    state = await run_revision_planning(
        {"user_id": user.id, "gap_report": payload(entry(mine, "weak", 10),
                                                   entry(foreign, "weak", 0),
                                                   entry(gone, "weak", 0)),
         "total_minutes": 45},
        PlanWorkflowDeps(session))
    assert names(state["ordered_topics"]) == ["Mine"]
    assert state["dependencies"][mine.id] == frozenset()
    assert MSG_TOPICS_MISSING.format(count=2) in state["warnings"]
    assert [a.minutes for a in state["allocations"]] == [45]


@pytest.mark.asyncio
async def test_nothing_to_plan_is_a_warning(session):
    user = await make_user(session)
    strong = await make_topic(session, user, "Strong")
    state = await run_revision_planning(
        {"user_id": user.id, "gap_report": payload(entry(strong, "strong", 95)),
         "total_minutes": 60},
        PlanWorkflowDeps(session))
    assert state.get("error") is None
    assert state["ordered_topics"] == [] and state["allocations"] == []
    assert MSG_NOTHING_TO_PLAN in state["warnings"]


@pytest.mark.asyncio
async def test_min_minutes_config_from_state(session):
    user = await make_user(session)
    t1 = await make_topic(session, user, "T1")
    t2 = await make_topic(session, user, "T2")
    state = await run_revision_planning(
        {"user_id": user.id, "gap_report": payload(entry(t1, "weak", 0), entry(t2, "medium", 70)),
         "total_minutes": 50, "prioritization_config": PrioritizationConfig(min_minutes=20)},
        PlanWorkflowDeps(session))
    minutes = [a.minutes for a in state["allocations"]]
    assert sum(minutes) == 50 and min(minutes) >= 20


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [
    {},
    {"total_minutes": 60},  # no report
    {"gap_report": {"topics": []}, "total_minutes": -1},
    {"gap_report": {"topics": []}, "total_minutes": "60"},
    {"gap_report": {"topics": []}, "time_available": 60},
    {"gap_report_id": "not-a-uuid", "total_minutes": 60},
    {"gap_report": {"topics": []}, "total_minutes": 60, "prioritization_config": {}},
])
async def test_invalid_requests(session, bad):
    user = await make_user(session)
    state = await run_revision_planning({"user_id": user.id, **bad}, PlanWorkflowDeps(session))
    assert state["error"] == MSG_INVALID_REQUEST
    assert "report_topics" not in state


@pytest.mark.asyncio
async def test_report_of_other_user_is_not_found(session):
    user, other = await make_user(session), await make_user(session)
    report = await save_report(session, other, payload())
    state = await run_revision_planning(
        {"user_id": user.id, "gap_report_id": report.id, "total_minutes": 60},
        PlanWorkflowDeps(session))
    assert state["error"] == MSG_GAP_REPORT_NOT_FOUND


@pytest.mark.asyncio
async def test_langgraph_matches_runner_and_stops_on_error(session):
    user = await make_user(session)
    base = await make_topic(session, user, "Base")
    top = await make_topic(session, user, "Top", prerequisites=[str(base.id)])
    request = {"user_id": user.id, "total_minutes": 90,
               "gap_report": payload(entry(top, "weak", 5), entry(base, "medium", 50))}
    deps = PlanWorkflowDeps(session)

    graph_state = await build_revision_plan_workflow(deps).ainvoke(dict(request))
    runner_state = await run_revision_planning(dict(request), deps)
    assert names(graph_state["ordered_topics"]) == names(runner_state["ordered_topics"]) \
        == ["Base", "Top"]
    assert [a.minutes for a in graph_state["allocations"]] == \
        [a.minutes for a in runner_state["allocations"]]
    assert [a.id for a in graph_state["activities"]] == \
        [a.id for a in runner_state["activities"]]
    assert [s.id for s in graph_state["schedule"]] == [s.id for s in runner_state["schedule"]]

    failed = await build_revision_plan_workflow(deps).ainvoke({"user_id": user.id})
    assert failed["error"] == MSG_INVALID_REQUEST
    assert not failed.get("allocations")  # LangGraph reports unset keys as None

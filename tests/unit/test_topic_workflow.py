"""Unit tests for the topic extraction LangGraph workflow (task 8.2, Req 2.1, 2.3, 10.1).

Uses an in-memory SQLite database, a real ``LocalFileStorage`` in a temp
directory, the real text extractor and a scripted fake chat model that
returns canned replies (no network).
"""

from __future__ import annotations

import json
import uuid
from typing import Any, AsyncIterator, Sequence

import pytest
import pytest_asyncio
from langchain_core.messages import AIMessage, BaseMessage
from sqlalchemy import MetaData, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.pool import StaticPool

from backend.ai.prompts.topic_prompts import ExtractedTopic
from backend.ai.workflows import topic_workflow as tw
from backend.ai.workflows.topic_workflow import (
    TopicWorkflowDeps,
    assemble_hierarchy,
    build_topic_extraction_workflow,
    build_topic_hierarchy_node,
    extract_outline,
    extract_topics_with_llm,
    parents_from_sections,
    parse_document_node,
    save_topics_to_db,
)
from backend.database.base import Base
from backend.infrastructure.file_storage import LocalFileStorage
from backend.models.document import Document, DocumentType, UploadStatus
from backend.models.topic import Topic
from backend.models.user import User, UserRole

SECRET_DETAIL = "sk-secret-key-123 internal host db01"

SYLLABUS = """\
MATHEMATICS 101
1 Calculus
1.1 Limits
1.2 Derivatives
2 Algebra
2.1 Linear equations
Grading: 40% exam
"""

EXTRACTION_REPLY = {
    "subject": "Mathematics 101",
    "topics": [
        {"name": "Calculus", "source_section": "1", "importance": 0.8},
        {"name": "Limits", "source_section": "1.1"},
        {"name": "Derivatives", "source_section": "1.2", "description": "Rates of change"},
        {"name": "Algebra", "source_section": "2"},
        {"name": "Linear equations", "source_section": "2.1"},
    ],
}

HIERARCHY_REPLY = {
    "topics": [
        {"name": "Calculus", "parent": None, "level": 1},
        {"name": "Limits", "parent": "Calculus", "level": 2},
        {"name": "Derivatives", "parent": "Calculus", "level": 2},
        {"name": "Algebra", "parent": None, "level": 1},
        {"name": "Linear equations", "parent": "Algebra", "level": 2},
    ]
}


@compiles(JSONB, "sqlite")
def _jsonb_as_json_on_sqlite(type_, compiler, **kw):  # pragma: no cover - DDL hook
    return "JSON"


def _sqlite_metadata() -> MetaData:
    metadata = MetaData()
    for name in ("users", "documents", "topics"):
        table = Base.metadata.tables[name].to_metadata(metadata)
        table.c.id.server_default = None
        table.c.metadata.server_default = None
        for index in list(table.indexes):
            if index.dialect_options["postgresql"].get("using") == "gin":
                table.indexes.discard(index)
    return metadata


class FakeChatModel:
    """Returns scripted replies in order; an Exception item is raised instead."""

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.calls: list[list[BaseMessage]] = []

    async def ainvoke(self, input: Sequence[BaseMessage], **kwargs: Any) -> Any:
        self.calls.append(list(input))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, dict):
            reply = json.dumps(reply)
        return AIMessage(content=reply)


# --------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------- #
@pytest_asyncio.fixture
async def factory() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as conn:
        await conn.run_sync(_sqlite_metadata().create_all)
    yield async_sessionmaker(
        engine, class_=AsyncSession, expire_on_commit=False, autoflush=False
    )
    await engine.dispose()


@pytest_asyncio.fixture
async def session(factory) -> AsyncIterator[AsyncSession]:
    async with factory() as s:
        yield s


@pytest.fixture
def storage(tmp_path) -> LocalFileStorage:
    return LocalFileStorage(tmp_path / "uploads")


async def _make_document(
    session: AsyncSession,
    storage: LocalFileStorage,
    content: bytes = SYLLABUS.encode(),
    document_type: DocumentType = DocumentType.SYLLABUS,
) -> Document:
    user = User(
        id=uuid.uuid4(),
        email=f"{uuid.uuid4().hex}@example.com",
        password_hash="x",
        full_name="Student",
        role=UserRole.STUDENT,
    )
    stored = await storage.upload(
        content, user_id=user.id, original_filename="syllabus.txt", content_type="text/plain"
    )
    doc = Document(
        id=uuid.uuid4(),
        user_id=user.id,
        file_name="syllabus.txt",
        file_path=stored.key,
        file_size=len(content),
        mime_type="text/plain",
        document_type=document_type,
        upload_status=UploadStatus.COMPLETED,
        metadata_={},
    )
    session.add_all([user, doc])
    await session.commit()
    return doc


async def _topics(factory, document_id) -> list[Topic]:
    async with factory() as s:
        rows = await s.scalars(
            select(Topic).where(Topic.syllabus_document_id == document_id)
        )
        return list(rows)


def _deps(session, storage, llm, **kw) -> TopicWorkflowDeps:
    return TopicWorkflowDeps(session=session, storage=storage, llm=llm, **kw)


def _topic(name: str, section: str | None = None) -> ExtractedTopic:
    return ExtractedTopic(name=name, source_section=section)


# --------------------------------------------------------------------- #
# End-to-end graph
# --------------------------------------------------------------------- #
async def test_workflow_saves_hierarchical_topics(factory, session, storage):
    """Req 2.1 / 2.3: a syllabus becomes a parent-child topic tree in the DB."""
    doc = await _make_document(session, storage)
    llm = FakeChatModel(EXTRACTION_REPLY, HIERARCHY_REPLY)
    graph = build_topic_extraction_workflow(session, storage, llm)

    result = await graph.ainvoke({"document_id": str(doc.id)})

    assert result.get("error") is None
    assert len(result["saved_topic_ids"]) == 5
    assert len(llm.calls) == 2
    # Syllabus text and outline reached the prompts
    assert "1.1 Limits" in llm.calls[0][1].content
    assert "Syllabus outline" in llm.calls[1][1].content

    topics = {t.name: t for t in await _topics(factory, doc.id)}
    assert set(topics) == {"Calculus", "Limits", "Derivatives", "Algebra", "Linear equations"}
    assert topics["Calculus"].parent_topic_id is None
    assert topics["Calculus"].hierarchy_level == 1
    assert topics["Calculus"].importance == 0.8
    assert topics["Limits"].parent_topic_id == topics["Calculus"].id
    assert topics["Limits"].hierarchy_level == 2
    assert topics["Limits"].full_path == "Calculus > Limits"
    assert topics["Linear equations"].parent_topic_id == topics["Algebra"].id
    assert topics["Derivatives"].description == "Rates of change"
    assert topics["Limits"].metadata_ == {"source_section": "1.1", "extraction_method": "llm"}
    assert all(t.user_id == doc.user_id for t in topics.values())


async def test_workflow_stops_after_failing_node(session, storage):
    doc = await _make_document(session, storage, document_type=DocumentType.NOTES)
    llm = FakeChatModel()
    graph = build_topic_extraction_workflow(session, storage, llm)

    result = await graph.ainvoke({"document_id": str(doc.id)})

    assert result["error"] == tw.MSG_NOT_SYLLABUS
    assert llm.calls == []
    assert result.get("saved_topic_ids") is None


async def test_workflow_hides_llm_error_details(factory, session, storage):
    """Req 10.7: provider error text never reaches the state."""
    doc = await _make_document(session, storage)
    llm = FakeChatModel(RuntimeError(SECRET_DETAIL))
    graph = build_topic_extraction_workflow(session, storage, llm)

    result = await graph.ainvoke({"document_id": str(doc.id)})

    assert result["error"] == tw.MSG_LLM_FAILED
    assert await _topics(factory, doc.id) == []


async def test_rerun_updates_topics_in_place(factory, session, storage):
    doc = await _make_document(session, storage)
    first = await build_topic_extraction_workflow(
        session, storage, FakeChatModel(EXTRACTION_REPLY, HIERARCHY_REPLY)
    ).ainvoke({"document_id": str(doc.id)})

    second = await build_topic_extraction_workflow(
        session, storage, FakeChatModel(EXTRACTION_REPLY, HIERARCHY_REPLY)
    ).ainvoke({"document_id": str(doc.id)})

    assert second["saved_topic_ids"] == first["saved_topic_ids"]
    assert len(await _topics(factory, doc.id)) == 5


# --------------------------------------------------------------------- #
# parse_document_node
# --------------------------------------------------------------------- #
async def test_parse_document_extracts_text_outline_and_owner(session, storage):
    doc = await _make_document(session, storage)

    out = await parse_document_node({"document_id": str(doc.id)}, _deps(session, storage, None))

    assert out["user_id"] == str(doc.user_id)
    assert "2.1 Linear equations" in out["document_text"]
    assert out["syllabus_outline"].splitlines() == [
        "MATHEMATICS 101",
        "1 Calculus",
        "1.1 Limits",
        "1.2 Derivatives",
        "2 Algebra",
        "2.1 Linear equations",
    ]


async def test_parse_document_uses_given_text_without_reading_storage(session, storage):
    doc = await _make_document(session, storage)
    await storage.delete(doc.file_path)

    out = await parse_document_node(
        {"document_id": str(doc.id), "document_text": "Unit 1: Optics"},
        _deps(session, storage, None),
    )

    assert out["document_text"] == "Unit 1: Optics"
    assert out["syllabus_outline"] == "Unit 1: Optics"


@pytest.mark.parametrize("document_id", ["not-a-uuid", None])
async def test_parse_document_rejects_invalid_id(session, storage, document_id):
    out = await parse_document_node({"document_id": document_id}, _deps(session, storage, None))
    assert out == {"error": tw.MSG_INVALID_DOCUMENT_ID}


async def test_parse_document_unknown_document(session, storage):
    out = await parse_document_node(
        {"document_id": str(uuid.uuid4())}, _deps(session, storage, None)
    )
    assert out == {"error": tw.MSG_DOCUMENT_NOT_FOUND}


async def test_parse_document_missing_file(session, storage):
    doc = await _make_document(session, storage)
    await storage.delete(doc.file_path)

    out = await parse_document_node({"document_id": str(doc.id)}, _deps(session, storage, None))

    assert out == {"error": tw.MSG_STORAGE}


async def test_parse_document_extraction_error_message(session, storage):
    doc = await _make_document(session, storage, content=b"\xff\xfe\x00bad")

    out = await parse_document_node({"document_id": str(doc.id)}, _deps(session, storage, None))

    assert out == {"error": "Text file must be UTF-8 encoded."}


def test_extract_outline_skips_body_text():
    text = "Course overview\nThis course covers many things in detail.\nWeek 3 Probability\nAssessment:\n"
    assert extract_outline(text).splitlines() == ["Week 3 Probability", "Assessment:"]


# --------------------------------------------------------------------- #
# extract_topics_with_llm
# --------------------------------------------------------------------- #
async def test_extract_topics_parses_and_dedupes(session, storage):
    reply = {
        "subject": "Physics",
        "topics": [{"name": "Optics"}, {"name": "  optics "}, {"name": "Waves"}],
    }
    llm = FakeChatModel(f"```json\n{json.dumps(reply)}\n```")

    out = await extract_topics_with_llm(
        {"document_text": "Optics, Waves"}, _deps(session, storage, llm)
    )

    assert out["subject"] == "Physics"
    assert [t.name for t in out["extracted_topics"]] == ["Optics", "Waves"]


async def test_extract_topics_retries_unparseable_reply(session, storage):
    llm = FakeChatModel("Sorry, here you go", EXTRACTION_REPLY)

    out = await extract_topics_with_llm({"document_text": SYLLABUS}, _deps(session, storage, llm))

    assert len(llm.calls) == 2
    assert len(out["extracted_topics"]) == 5


async def test_extract_topics_gives_up_after_retries(session, storage):
    llm = FakeChatModel("bad", "still bad")

    out = await extract_topics_with_llm(
        {"document_text": SYLLABUS}, _deps(session, storage, llm, llm_retries=1)
    )

    assert out == {"error": tw.MSG_LLM_FAILED}


async def test_extract_topics_empty_list_is_error(session, storage):
    llm = FakeChatModel({"subject": None, "topics": []})

    out = await extract_topics_with_llm({"document_text": "hello"}, _deps(session, storage, llm))

    assert out == {"error": tw.MSG_NO_TOPICS}


# --------------------------------------------------------------------- #
# build_topic_hierarchy_node and helpers
# --------------------------------------------------------------------- #
async def test_hierarchy_falls_back_to_section_numbers(session, storage):
    topics = [ExtractedTopic(**t) for t in EXTRACTION_REPLY["topics"]]
    llm = FakeChatModel("not json", "not json either")

    out = await build_topic_hierarchy_node(
        {"extracted_topics": topics}, _deps(session, storage, llm)
    )

    assert out["hierarchy_source"] == "fallback"
    paths = [p.full_path for p in out["topic_hierarchy"]]
    assert paths == [
        "Calculus",
        "Calculus > Limits",
        "Calculus > Derivatives",
        "Algebra",
        "Algebra > Linear equations",
    ]


def test_assemble_hierarchy_repairs_invalid_llm_output():
    topics = [_topic("A"), _topic("B"), _topic("C"), _topic("D"), _topic("E")]
    parents = {
        "a": "B",  # A <-> B cycle
        "b": "a",
        "c": "Unknown",  # parent not in the list
        "d": "D",  # self-parent
        # "e" missing from the reply
    }

    planned = assemble_hierarchy(topics, parents)

    assert sorted(p.name for p in planned) == ["A", "B", "C", "D", "E"]
    by_name = {p.name: p for p in planned}
    # Cycle broken: exactly one of A/B is a root, the other its child
    assert {by_name["A"].parent, by_name["B"].parent} in ({None, "A"}, {None, "B"})
    for name in "CDE":
        assert by_name[name].parent is None
        assert by_name[name].level == 1
    # Parents are listed before their children
    seen: set[str] = set()
    for p in planned:
        assert p.parent is None or p.parent in seen
        seen.add(p.name)


def test_assemble_hierarchy_levels_follow_depth():
    topics = [_topic("Root"), _topic("Mid"), _topic("Leaf")]
    planned = assemble_hierarchy(topics, {"mid": "root", "leaf": "MID"})

    assert [(p.name, p.level, p.full_path) for p in planned] == [
        ("Root", 1, "Root"),
        ("Mid", 2, "Root > Mid"),
        ("Leaf", 3, "Root > Mid > Leaf"),
    ]


def test_parents_from_sections_skips_missing_levels():
    topics = [_topic("Unit 1", "Unit 1"), _topic("Deep", "1.2.3"), _topic("Loose", None)]
    assert parents_from_sections(topics) == {"unit 1": None, "deep": "Unit 1", "loose": None}


# --------------------------------------------------------------------- #
# save_topics_to_db
# --------------------------------------------------------------------- #
async def test_save_topics_rolls_back_on_failure(factory, session, storage):
    doc = await _make_document(session, storage)
    # The rollback expires ``doc``; keep plain ids
    doc_id, user_id = doc.id, doc.user_id
    planned = assemble_hierarchy([_topic("Calculus"), _topic("Limits")], {"limits": "calculus"})
    # 1.5 violates the importance CHECK constraint
    planned[1] = tw.PlannedTopic(**{**planned[1].__dict__, "importance": 1.5})

    out = await save_topics_to_db(
        {"document_id": str(doc_id), "user_id": str(user_id), "topic_hierarchy": planned},
        _deps(session, storage, None),
    )

    assert out == {"error": tw.MSG_SAVE_FAILED}
    assert await _topics(factory, doc_id) == []

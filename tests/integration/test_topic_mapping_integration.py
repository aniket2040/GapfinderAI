"""End-to-end tests for topic extraction and content mapping (task 8.5).

Flow under test: a syllabus file in ``LocalFileStorage`` -> compiled topic
extraction graph -> ``Topic`` rows -> a notes document with content chunks
-> compiled content mapping graph -> ``TopicContentMapping`` rows with
confidence scores and review flags on unmapped chunks.

The database is an in-memory SQLite (same adaptation as the unit tests).
The chat model and the embedding model are deterministic fakes, so no
network is used.

Requirements: 2.1 (topic extraction), 2.2 (map content to topics),
2.4 (confidence scores).
"""

from __future__ import annotations

import hashlib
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

from backend.ai.prompts.topic_prompts import (
    TOPIC_EXTRACTION_SYSTEM_PROMPT,
    TOPIC_HIERARCHY_SYSTEM_PROMPT,
    TOPIC_RELEVANCE_SYSTEM_PROMPT,
)
from backend.ai.workflows.topic_mapping_workflow import (
    REASON_LOW_CONFIDENCE,
    REASON_NO_CANDIDATES,
    REVIEW_METADATA_KEY,
    ContentMappingConfig,
    ContentMappingDeps,
    build_content_mapping_workflow,
    cosine_similarity,
    run_content_mapping,
)
from backend.ai.workflows.topic_workflow import build_topic_extraction_workflow
from backend.database.base import Base
from backend.infrastructure.embeddings import IEmbeddingModel
from backend.infrastructure.file_storage import LocalFileStorage
from backend.models.document import ContentChunk, Document, DocumentType, UploadStatus
from backend.models.topic import MappingMethod, Topic, TopicContentMapping
from backend.models.user import User, UserRole

SYLLABUS = """\
BIOLOGY 101 SYLLABUS
1 Cell Biology
1.1 Photosynthesis
1.2 Mitochondria
2 Genetics
2.1 DNA replication
Assessment: final exam 60%, coursework 40%
"""

EXTRACTION_REPLY = {
    "subject": "Biology 101",
    "topics": [
        {"name": "Cell Biology", "source_section": "1"},
        {"name": "Photosynthesis", "source_section": "1.1", "description": "Light reactions"},
        {"name": "Mitochondria", "source_section": "1.2"},
        {"name": "Genetics", "source_section": "2", "importance": 0.9},
        {"name": "DNA replication", "source_section": "2.1"},
    ],
}

HIERARCHY_REPLY = {
    "topics": [
        {"name": "Cell Biology", "parent": None, "level": 1},
        {"name": "Photosynthesis", "parent": "Cell Biology", "level": 2},
        {"name": "Mitochondria", "parent": "Cell Biology", "level": 2},
        {"name": "Genetics", "parent": None, "level": 1},
        {"name": "DNA replication", "parent": "Genetics", "level": 2},
    ]
}

# Notes split into one chunk per paragraph.
NOTES_CHUNKS = [
    "Photosynthesis converts light energy into chemical energy. "
    "Photosynthesis takes place in the chloroplasts of plant cells.",
    "Mitochondria produce ATP through respiration. "
    "Mitochondria are often called the powerhouse of the cell.",
    "DNA replication copies the genome before division. "
    "DNA polymerase adds nucleotides to the new strand.",
    "Reminder: the exam is on Friday at nine in room four.",
]

# Relevance verdicts of the fake LLM per topic name.
RELEVANCE = {
    "Photosynthesis": {"is_relevant": True, "confidence": 0.9, "reasoning": "direct"},
    "Mitochondria": {"is_relevant": True, "confidence": 0.8, "reasoning": "direct"},
    # Relevant but weak: the combined score falls below min_confidence.
    "DNA replication": {"is_relevant": True, "confidence": 0.2, "reasoning": "weak"},
}
DEFAULT_RELEVANCE = {"is_relevant": False, "confidence": 0.1, "reasoning": "unrelated"}

KEYWORDS = ("cell", "photosynthesis", "mitochondria", "genetics", "dna")


@compiles(JSONB, "sqlite")
def _jsonb_as_json_on_sqlite(type_, compiler, **kw):  # pragma: no cover - DDL hook
    return "JSON"


def _sqlite_metadata() -> MetaData:
    metadata = MetaData()
    for name in ("users", "documents", "content_chunks", "topics", "topic_content_mappings"):
        table = Base.metadata.tables[name].to_metadata(metadata)
        table.c.id.server_default = None
        if "metadata" in table.c:
            table.c.metadata.server_default = None
        for index in list(table.indexes):
            if index.dialect_options["postgresql"].get("using") == "gin":
                table.indexes.discard(index)
    return metadata


# --------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------- #
def keyword_vector(text: str) -> list[float]:
    """One dimension per keyword plus a small constant so no vector is zero."""
    lower = text.lower()
    return [float(lower.count(k)) for k in KEYWORDS] + [0.1]


def topic_vector(topic: Topic) -> list[float]:
    """Vector the workflow embeds for a topic (path plus description)."""
    text = topic.full_path or topic.name
    if topic.description:
        text = f"{text}: {topic.description}"
    return keyword_vector(text)


class KeywordEmbeddingModel(IEmbeddingModel):
    provider = "fake"
    model_name = "keyword"
    dimension = len(KEYWORDS) + 1

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [keyword_vector(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return keyword_vector(text)


class ScriptedChatModel:
    """Answers each prompt type (extraction, hierarchy, relevance) with canned JSON."""

    def __init__(self) -> None:
        self.calls: dict[str, list[str]] = {"extraction": [], "hierarchy": [], "relevance": []}

    async def ainvoke(self, input: Sequence[BaseMessage], **kwargs: Any) -> AIMessage:
        system, user = input[0].content, input[-1].content
        if system == TOPIC_EXTRACTION_SYSTEM_PROMPT:
            self.calls["extraction"].append(user)
            reply = EXTRACTION_REPLY
        elif system == TOPIC_HIERARCHY_SYSTEM_PROMPT:
            self.calls["hierarchy"].append(user)
            reply = HIERARCHY_REPLY
        elif system == TOPIC_RELEVANCE_SYSTEM_PROMPT:
            self.calls["relevance"].append(user)
            topic = user.splitlines()[0].removeprefix("Topic: ")
            reply = RELEVANCE.get(topic, DEFAULT_RELEVANCE)
        else:  # pragma: no cover - would mean a prompt changed
            raise AssertionError("unexpected prompt")
        return AIMessage(content=json.dumps(reply))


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
    yield async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    await engine.dispose()


@pytest_asyncio.fixture
async def session(factory) -> AsyncIterator[AsyncSession]:
    async with factory() as s:
        yield s


@pytest.fixture
def storage(tmp_path) -> LocalFileStorage:
    return LocalFileStorage(tmp_path / "uploads")


@pytest_asyncio.fixture
async def world(session, storage) -> dict:
    """A student with an uploaded syllabus file and a chunked notes document."""
    user = User(
        id=uuid.uuid4(),
        email=f"{uuid.uuid4().hex}@example.com",
        password_hash="x",
        full_name="Student",
        role=UserRole.STUDENT,
    )
    data = SYLLABUS.encode()
    stored = await storage.upload(
        data, user_id=user.id, original_filename="syllabus.txt", content_type="text/plain"
    )
    syllabus = Document(
        id=uuid.uuid4(),
        user_id=user.id,
        file_name="syllabus.txt",
        file_path=stored.key,
        file_size=len(data),
        mime_type="text/plain",
        document_type=DocumentType.SYLLABUS,
        upload_status=UploadStatus.COMPLETED,
        metadata_={},
    )
    notes = Document(
        id=uuid.uuid4(),
        user_id=user.id,
        file_name="notes.txt",
        file_path=f"{user.id}/notes.txt",
        file_size=sum(len(c) for c in NOTES_CHUNKS),
        mime_type="text/plain",
        document_type=DocumentType.NOTES,
        upload_status=UploadStatus.COMPLETED,
        metadata_={},
    )
    chunks = [
        ContentChunk(
            id=uuid.uuid4(),
            document_id=notes.id,
            chunk_index=i,
            content=text,
            content_hash=hashlib.sha256(text.encode()).hexdigest(),
            token_count=len(text.split()),
            metadata_={"paragraph": i},
        )
        for i, text in enumerate(NOTES_CHUNKS)
    ]
    session.add_all([user, syllabus, notes, *chunks])
    await session.commit()
    return {"user": user, "syllabus": syllabus, "notes": notes, "chunks": chunks}


async def _extract_topics(session, storage, llm, world) -> dict:
    graph = build_topic_extraction_workflow(session, storage, llm)
    return await graph.ainvoke({"document_id": str(world["syllabus"].id)})


def _mapping_state(world) -> dict:
    return {
        "user_id": world["user"].id,
        "document_id": world["notes"].id,
        "syllabus_document_id": world["syllabus"].id,
    }


# --------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------- #
async def test_syllabus_to_scored_mappings_end_to_end(factory, session, storage, world):
    """Req 2.1, 2.2, 2.4: syllabus -> topic tree -> chunk mappings with confidence."""
    llm = ScriptedChatModel()
    config = ContentMappingConfig()

    # 1. Topic extraction graph reads the stored syllabus and saves the tree.
    extraction = await _extract_topics(session, storage, llm, world)
    assert extraction.get("error") is None
    assert len(extraction["saved_topic_ids"]) == 5
    assert "1.1 Photosynthesis" in llm.calls["extraction"][0]

    async with factory() as check:
        topics = {
            t.name: t
            for t in await check.scalars(
                select(Topic).where(Topic.syllabus_document_id == world["syllabus"].id)
            )
        }
    assert set(topics) == {
        "Cell Biology", "Photosynthesis", "Mitochondria", "Genetics", "DNA replication",
    }
    # Hierarchy: roots at level 1, children linked to their parent.
    for root in ("Cell Biology", "Genetics"):
        assert topics[root].parent_topic_id is None
        assert topics[root].hierarchy_level == 1
    for child, parent in (
        ("Photosynthesis", "Cell Biology"),
        ("Mitochondria", "Cell Biology"),
        ("DNA replication", "Genetics"),
    ):
        assert topics[child].parent_topic_id == topics[parent].id
        assert topics[child].hierarchy_level == 2
        assert topics[child].full_path == f"{parent} > {child}"
    assert all(t.user_id == world["user"].id for t in topics.values())

    # 2. Content mapping graph maps the notes chunks to those topics.
    graph = build_content_mapping_workflow(
        ContentMappingDeps(session, KeywordEmbeddingModel(), llm, config)
    )
    state = await graph.ainvoke(_mapping_state(world))
    await session.commit()

    assert state.get("error") is None
    assert len(state["topics"]) == 5
    assert len(state["content_chunks"]) == 4
    chunks = world["chunks"]

    async with factory() as check:
        saved = list(await check.scalars(select(TopicContentMapping)))
        stored_chunks = {
            c.id: c
            for c in await check.scalars(
                select(ContentChunk).where(ContentChunk.document_id == world["notes"].id)
            )
        }

    pairs = {(m.chunk_id, m.topic_id): m for m in saved}
    assert set(pairs) == {
        (chunks[0].id, topics["Photosynthesis"].id),
        (chunks[1].id, topics["Mitochondria"].id),
    }
    assert state["saved_mapping_count"] == 2

    # Req 2.4: confidence = llm_weight * llm_conf + (1 - llm_weight) * similarity.
    for chunk, name in ((chunks[0], "Photosynthesis"), (chunks[1], "Mitochondria")):
        topic = topics[name]
        similarity = cosine_similarity(keyword_vector(chunk.content), topic_vector(topic))
        expected = (
            config.llm_weight * RELEVANCE[name]["confidence"]
            + (1 - config.llm_weight) * similarity
        )
        mapping = pairs[(chunk.id, topic.id)]
        assert mapping.confidence_score == pytest.approx(expected)
        assert config.min_confidence <= mapping.confidence_score <= 1.0
        assert mapping.mapping_method is MappingMethod.LLM_VERIFIED

    # Weakly verified DNA chunk and off-topic chunk are flagged for review.
    flags = {f.chunk_id: f for f in state["review_flags"]}
    assert set(flags) == {chunks[2].id, chunks[3].id}
    assert flags[chunks[2].id].reason == REASON_LOW_CONFIDENCE
    assert flags[chunks[2].id].best_topic_id == topics["DNA replication"].id
    assert 0.0 <= flags[chunks[2].id].best_confidence < config.min_confidence
    assert flags[chunks[3].id].reason == REASON_NO_CANDIDATES

    review = stored_chunks[chunks[2].id].metadata_[REVIEW_METADATA_KEY]
    assert review["needs_review"] is True
    assert review["reason"] == REASON_LOW_CONFIDENCE
    assert review["best_topic_id"] == str(topics["DNA replication"].id)
    assert stored_chunks[chunks[3].id].metadata_[REVIEW_METADATA_KEY]["reason"] == (
        REASON_NO_CANDIDATES
    )
    for mapped in (chunks[0], chunks[1]):
        assert REVIEW_METADATA_KEY not in stored_chunks[mapped.id].metadata_
    assert stored_chunks[chunks[0].id].metadata_["paragraph"] == 0

    # Only pairs above min_similarity reach the LLM: each topic chunk matches
    # its own topic, the two cell chunks also match "Cell Biology" (rejected
    # by the LLM), and the off-topic chunk matches nothing.
    assert len(llm.calls["relevance"]) == 5
    assert not any("Reminder: the exam" in call for call in llm.calls["relevance"])


async def test_compiled_graph_matches_plain_runner(session, storage, world):
    """The LangGraph graph and ``run_content_mapping`` give the same mappings."""
    llm = ScriptedChatModel()
    await _extract_topics(session, storage, llm, world)
    deps = ContentMappingDeps(session, KeywordEmbeddingModel(), llm)

    via_graph = await build_content_mapping_workflow(deps).ainvoke(_mapping_state(world))
    await session.commit()
    via_runner = await run_content_mapping(_mapping_state(world), deps)
    await session.commit()

    def summary(state):
        return (
            sorted((m.chunk_id, m.topic_id, round(m.confidence, 9)) for m in state["mappings"]),
            sorted((f.chunk_id, f.reason) for f in state["review_flags"]),
        )

    assert summary(via_graph) == summary(via_runner)
    # Re-running replaced the earlier rows instead of duplicating them.
    saved = list(await session.scalars(select(TopicContentMapping)))
    assert len(saved) == via_runner["saved_mapping_count"] == 2


async def test_scores_without_llm_use_similarity_only(session, storage, world):
    """Req 2.4: with LLM verification off, confidence equals cosine similarity."""
    await _extract_topics(session, storage, ScriptedChatModel(), world)
    deps = ContentMappingDeps(session, KeywordEmbeddingModel(), llm=None)

    state = await build_content_mapping_workflow(deps).ainvoke(_mapping_state(world))
    await session.commit()

    assert state.get("error") is None
    saved = list(await session.scalars(select(TopicContentMapping)))
    assert {m.chunk_id for m in saved} == {c.id for c in world["chunks"][:3]}
    for mapping in saved:
        chunk = next(c for c in world["chunks"] if c.id == mapping.chunk_id)
        topic = await session.get(Topic, mapping.topic_id)
        assert mapping.mapping_method is MappingMethod.SEMANTIC
        assert 0.0 <= mapping.confidence_score <= 1.0
        assert mapping.confidence_score == pytest.approx(
            cosine_similarity(keyword_vector(chunk.content), topic_vector(topic))
        )


async def test_mapping_graph_stops_for_other_users_document(session, storage, world):
    """The graph ends at the failing node and saves nothing."""
    await _extract_topics(session, storage, ScriptedChatModel(), world)
    llm = ScriptedChatModel()
    other_user = User(
        id=uuid.uuid4(),
        email=f"{uuid.uuid4().hex}@example.com",
        password_hash="x",
        full_name="Other",
        role=UserRole.STUDENT,
    )
    other_notes = Document(
        id=uuid.uuid4(),
        user_id=other_user.id,  # owner differs from the requesting user
        file_name="x.txt",
        file_path="x/x.txt",
        file_size=1,
        mime_type="text/plain",
        document_type=DocumentType.NOTES,
        upload_status=UploadStatus.COMPLETED,
        metadata_={},
    )
    session.add_all([other_user, other_notes])
    await session.flush()

    state = await build_content_mapping_workflow(
        ContentMappingDeps(session, KeywordEmbeddingModel(), llm)
    ).ainvoke(_mapping_state(world) | {"document_id": other_notes.id})

    assert state["error"] == "Document not found."
    # LangGraph reports never-written state keys as None.
    assert state.get("mappings") is None
    assert state.get("saved_mapping_count") is None
    assert llm.calls["relevance"] == []
    assert list(await session.scalars(select(TopicContentMapping))) == []

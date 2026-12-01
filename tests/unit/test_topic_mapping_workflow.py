"""Tests for the content-to-topic mapping workflow (task 8.3).

Requirements: 2.2, 2.4, 2.5.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, AsyncIterator, Sequence

import pytest
import pytest_asyncio
from sqlalchemy import MetaData, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.pool import StaticPool

from backend.ai.prompts.topic_prompts import TopicRelevanceResult
from backend.ai.workflows import topic_mapping_workflow as wf
from backend.ai.workflows.topic_mapping_workflow import (
    REASON_LOW_CONFIDENCE,
    REASON_NO_CANDIDATES,
    REASON_REJECTED,
    REVIEW_METADATA_KEY,
    ContentMappingConfig,
    ContentMappingDeps,
    MatchCandidate,
    Verification,
    cosine_similarity,
    decide_mappings,
    run_content_mapping,
    score_candidate,
    select_candidates,
)
from backend.database.base import Base
from backend.infrastructure.embeddings import EmbeddingAPIError, IEmbeddingModel
from backend.models.document import ContentChunk, Document, DocumentType, UploadStatus
from backend.models.topic import MappingMethod, Topic, TopicContentMapping
from backend.models.user import User, UserRole

KEYWORDS = ("photosynthesis", "mitochondria", "genetics")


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
def _keyword_vector(text: str) -> list[float]:
    """One dimension per keyword plus a small constant so no vector is zero."""
    lower = text.lower()
    return [float(lower.count(k)) for k in KEYWORDS] + [0.1]


class KeywordEmbeddingModel(IEmbeddingModel):
    provider = "fake"
    model_name = "keyword"
    dimension = len(KEYWORDS) + 1

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if self.error:
            raise self.error
        return [_keyword_vector(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return _keyword_vector(text)


class Reply:
    def __init__(self, content: str) -> None:
        self.content = content


class FakeLLM:
    """Returns a fixed verdict per (topic name, chunk keyword) or a default."""

    def __init__(self, verdicts: dict[str, Any] | None = None, default: Any = None):
        self.verdicts = verdicts or {}
        self.default = default or {"is_relevant": True, "confidence": 0.9, "reasoning": "ok"}
        self.calls: list[str] = []

    async def ainvoke(self, messages, **kwargs):
        user_text = messages[-1].content
        self.calls.append(user_text)
        topic_line = user_text.splitlines()[0].removeprefix("Topic: ")
        verdict = self.verdicts.get(topic_line, self.default)
        if isinstance(verdict, Exception):
            raise verdict
        return Reply(verdict if isinstance(verdict, str) else json.dumps(verdict))


# --------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------- #
@pytest_asyncio.fixture
async def session() -> AsyncIterator[AsyncSession]:
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as conn:
        await conn.run_sync(_sqlite_metadata().create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as s:
        yield s
    await engine.dispose()


def _user() -> User:
    return User(
        id=uuid.uuid4(),
        email=f"{uuid.uuid4().hex}@example.com",
        password_hash="x",
        full_name="Student",
        role=UserRole.STUDENT,
    )


def _document(user: User, doc_type: DocumentType = DocumentType.NOTES) -> Document:
    return Document(
        id=uuid.uuid4(),
        user_id=user.id,
        file_name="notes.txt",
        file_path=f"{user.id}/notes.txt",
        file_size=10,
        mime_type="text/plain",
        document_type=doc_type,
        upload_status=UploadStatus.COMPLETED,
        metadata_={},
    )


CHUNK_TEXTS = [
    "Photosynthesis converts light into chemical energy. Photosynthesis needs chlorophyll.",
    "Mitochondria produce ATP. Mitochondria are the powerhouse of the cell.",
    "The exam is on Friday at nine in room four.",
]


@pytest_asyncio.fixture
async def world(session):
    user = _user()
    syllabus = _document(user, DocumentType.SYLLABUS)
    notes = _document(user)
    topics = [
        Topic(id=uuid.uuid4(), user_id=user.id, syllabus_document_id=syllabus.id,
              name=name, full_path=f"Biology > {name}", hierarchy_level=2, metadata_={})
        for name in ("Photosynthesis", "Mitochondria", "Genetics")
    ]
    chunks = [
        ContentChunk(id=uuid.uuid4(), document_id=notes.id, chunk_index=i, content=text,
                     content_hash=f"{i:064d}", token_count=10, metadata_={"page": i})
        for i, text in enumerate(CHUNK_TEXTS)
    ]
    session.add_all([user, syllabus, notes, *topics, *chunks])
    await session.commit()
    return {
        "user": user,
        "notes": notes,
        "topics": {t.name: t for t in topics},
        "chunks": chunks,
    }


def _state(world) -> dict:
    return {"user_id": world["user"].id, "document_id": world["notes"].id}


async def _saved(session) -> list[TopicContentMapping]:
    return list((await session.scalars(select(TopicContentMapping))).all())


# --------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------- #
def test_cosine_similarity_basic_cases():
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine_similarity([1, 0], [-1, 0]) == pytest.approx(-1.0)
    assert cosine_similarity([0, 0], [1, 0]) == 0.0
    with pytest.raises(ValueError):
        cosine_similarity([1], [1, 0])


def test_select_candidates_respects_top_k_and_threshold():
    c = uuid.uuid4()
    t1, t2, t3 = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    result = select_candidates(
        {c: [1.0, 0.0]},
        {t1: [1.0, 0.0], t2: [1.0, 1.0], t3: [0.0, 1.0]},
        top_k=2,
        min_similarity=0.5,
    )
    assert [r.topic_id for r in result] == [t1, t2]
    assert result[0].similarity >= result[1].similarity


def test_score_candidate_combines_llm_and_similarity():
    config = ContentMappingConfig(llm_weight=0.7)
    cand = MatchCandidate(uuid.uuid4(), uuid.uuid4(), similarity=0.6)
    relevant = Verification(cand, TopicRelevanceResult(is_relevant=True, confidence=0.9))
    conf, method, rejected = score_candidate(relevant, config)
    assert conf == pytest.approx(0.7 * 0.9 + 0.3 * 0.6)
    assert method is MappingMethod.LLM_VERIFIED and not rejected

    no_verdict = score_candidate(Verification(cand), config)
    assert no_verdict == (pytest.approx(0.6), MappingMethod.SEMANTIC, False)

    not_relevant = Verification(cand, TopicRelevanceResult(is_relevant=False, confidence=0.2))
    assert score_candidate(not_relevant, config)[2] is True


def test_decide_mappings_maps_or_flags_every_chunk_exactly_once():
    config = ContentMappingConfig(min_confidence=0.5)
    mapped, low, rejected, empty = (uuid.uuid4() for _ in range(4))
    topic = uuid.uuid4()
    verifications = [
        Verification(MatchCandidate(mapped, topic, 0.9)),
        Verification(MatchCandidate(low, topic, 0.3)),
        Verification(
            MatchCandidate(rejected, topic, 0.9),
            TopicRelevanceResult(is_relevant=False, confidence=0.1),
        ),
    ]
    mappings, flags = decide_mappings([mapped, low, rejected, empty], verifications, config)

    assert [(m.chunk_id, m.topic_id) for m in mappings] == [(mapped, topic)]
    reasons = {f.chunk_id: f.reason for f in flags}
    assert reasons == {
        low: REASON_LOW_CONFIDENCE,
        rejected: REASON_REJECTED,
        empty: REASON_NO_CANDIDATES,
    }
    assert all(0.0 <= m.confidence <= 1.0 for m in mappings)


def test_config_rejects_invalid_values():
    with pytest.raises(ValueError):
        ContentMappingConfig(top_k_topics=0)
    with pytest.raises(ValueError):
        ContentMappingConfig(llm_weight=1.5)


# --------------------------------------------------------------------- #
# Workflow with the database
# --------------------------------------------------------------------- #
async def test_maps_chunks_to_topics_with_confidence_and_flags_unmatched(session, world):
    llm = FakeLLM()
    deps = ContentMappingDeps(session, KeywordEmbeddingModel(), llm)

    state = await run_content_mapping(_state(world), deps)
    await session.commit()

    assert state.get("error") is None
    topics, chunks = world["topics"], world["chunks"]
    saved = {(m.chunk_id, m.topic_id): m for m in await _saved(session)}
    assert set(saved) == {
        (chunks[0].id, topics["Photosynthesis"].id),
        (chunks[1].id, topics["Mitochondria"].id),
    }
    for mapping in saved.values():
        assert 0.0 <= mapping.confidence_score <= 1.0
        assert mapping.mapping_method is MappingMethod.LLM_VERIFIED
    assert state["saved_mapping_count"] == 2

    # The off-topic chunk has no similar topic and is flagged (Req 2.5)
    await session.refresh(chunks[2])
    review = chunks[2].metadata_[REVIEW_METADATA_KEY]
    assert review["needs_review"] is True
    assert review["reason"] == REASON_NO_CANDIDATES
    await session.refresh(chunks[0])
    assert REVIEW_METADATA_KEY not in chunks[0].metadata_
    assert chunks[0].metadata_["page"] == 0  # other metadata kept
    # Only candidate pairs reach the LLM
    assert len(llm.calls) == 2


async def test_llm_rejection_flags_chunk_instead_of_mapping(session, world):
    llm = FakeLLM({"Mitochondria": {"is_relevant": False, "confidence": 0.1, "reasoning": "no"}})
    deps = ContentMappingDeps(session, KeywordEmbeddingModel(), llm)

    await run_content_mapping(_state(world), deps)
    await session.commit()

    chunk = world["chunks"][1]
    assert all(m.chunk_id != chunk.id for m in await _saved(session))
    await session.refresh(chunk)
    assert chunk.metadata_[REVIEW_METADATA_KEY]["reason"] == REASON_REJECTED


async def test_llm_failure_falls_back_to_similarity(session, world):
    llm = FakeLLM({"Photosynthesis": RuntimeError("boom"), "Mitochondria": "not json"})
    deps = ContentMappingDeps(session, KeywordEmbeddingModel(), llm)

    state = await run_content_mapping(_state(world), deps)

    assert state.get("error") is None
    methods = {m.mapping_method for m in await _saved(session)}
    assert methods == {MappingMethod.SEMANTIC}


async def test_rerun_replaces_mappings_and_clears_review_flag(session, world):
    model = KeywordEmbeddingModel()
    strict = ContentMappingConfig(min_confidence=0.99)
    await run_content_mapping(_state(world), ContentMappingDeps(session, model, FakeLLM(), strict))
    await session.commit()
    chunk = world["chunks"][0]
    await session.refresh(chunk)
    assert chunk.metadata_[REVIEW_METADATA_KEY]["reason"] == REASON_LOW_CONFIDENCE

    await run_content_mapping(_state(world), ContentMappingDeps(session, model, FakeLLM()))
    await session.commit()
    await session.refresh(chunk)
    assert REVIEW_METADATA_KEY not in chunk.metadata_
    pairs = [(m.chunk_id, m.topic_id) for m in await _saved(session)]
    assert len(pairs) == len(set(pairs)) == 2


async def test_document_of_another_user_is_rejected(session, world):
    other = _user()
    session.add(other)
    await session.commit()
    deps = ContentMappingDeps(session, KeywordEmbeddingModel(), FakeLLM())

    state = await run_content_mapping(
        {"user_id": other.id, "document_id": world["notes"].id}, deps
    )
    assert state["error"]
    assert await _saved(session) == []


async def test_embedding_failure_sets_error_and_saves_nothing(session, world):
    model = KeywordEmbeddingModel(EmbeddingAPIError("down sk-secret", provider="fake"))
    state = await run_content_mapping(
        _state(world), ContentMappingDeps(session, model, FakeLLM())
    )
    assert state["error"] == "Could not generate embeddings for content mapping."
    assert await _saved(session) == []


async def test_topic_ids_filter_limits_candidates(session, world):
    state = _state(world) | {"topic_ids": [world["topics"]["Photosynthesis"].id]}
    deps = ContentMappingDeps(session, KeywordEmbeddingModel(), None)

    result = await run_content_mapping(state, deps)

    assert [t.name for t in result["topics"]] == ["Photosynthesis"]
    saved = await _saved(session)
    assert [m.chunk_id for m in saved] == [world["chunks"][0].id]
    assert saved[0].mapping_method is MappingMethod.SEMANTIC


def test_nodes_are_in_design_order():
    assert [name for name, _ in wf.NODES] == [
        "load_topics",
        "get_chunks",
        "embed_chunks",
        "semantic_match",
        "llm_verify",
        "calculate_confidence",
        "save_mappings",
    ]

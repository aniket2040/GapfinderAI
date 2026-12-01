"""RAG engine end to end against a live PostgreSQL (task 9.6).

Real components: ``RAGEngine``, PostgreSQL full-text keyword search, weighted
RRF fusion, ``CrossEncoderReranker``, context budgeting, prompt building and
citation extraction. Only the models are replaced with deterministic fakes
(hashed bag-of-words embeddings, a scripted cross-encoder ``predict`` and a
scripted chat model), so no model downloads or API keys are needed.

Vectors are stored with ``PgVectorStore`` when the server has the pgvector
extension. Otherwise ``DbBackedMemoryVectorStore`` keeps the vectors in memory
and reads chunk, document and topic rows from the same database, so user and
topic scoping still come from real data. Each test runs in one transaction
that is rolled back. Tests are skipped when PostgreSQL is unreachable.

Requirements: 3.1 (retrieval for question generation), 3.2 and 7.3
(citations to source chunks).
"""

from __future__ import annotations

import hashlib
import math
import re
import uuid
from dataclasses import dataclass
from typing import Optional, Sequence

import pytest
from langchain_core.messages import AIMessage
from sqlalchemy import exists, select, text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from backend.ai.prompts.rag_prompts import NOT_AVAILABLE_MESSAGE
from backend.ai.rag_engine import RAGEngine
from backend.ai.retrieval.reranker import CrossEncoderReranker
from backend.core.config import settings
from backend.database.base import Base
from backend.infrastructure.embeddings import IEmbeddingModel
from backend.infrastructure.vector_store import (
    IVectorStore,
    PgVectorStore,
    VectorRecord,
    VectorSearchResult,
)
from backend.models import ContentChunk, Document, Topic, TopicContentMapping, User
from backend.models.document import DocumentType
from backend.models.topic import MappingMethod

pytestmark = pytest.mark.requires_db

DIM = settings.EMBEDDING_DIMENSION


# --------------------------------------------------------------------------- #
# Deterministic fakes for the models
# --------------------------------------------------------------------------- #

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text_: str) -> list[str]:
    # Crude plural stripping so "derivatives" matches "derivative".
    return [t[:-1] if len(t) > 3 and t.endswith("s") else t
            for t in _TOKEN_RE.findall(text_.lower())]


class HashingEmbeddingModel(IEmbeddingModel):
    """Term-frequency vector over hashed tokens, L2-normalized.

    Dimension 0 holds a small constant so no text maps to the zero vector.
    """

    provider = "fake"
    model_name = "hashing-bow"
    dimension = DIM

    def __init__(self) -> None:
        self.query_calls: list[str] = []

    def _embed(self, text_: str) -> list[float]:
        v = [0.0] * DIM
        v[0] = 0.05
        for tok in _tokens(text_):
            idx = 1 + int(hashlib.md5(tok.encode()).hexdigest(), 16) % (DIM - 1)
            v[idx] += 1.0
        norm = math.sqrt(sum(x * x for x in v))
        return [x / norm for x in v]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    async def embed_query(self, text_: str) -> list[float]:
        self.query_calls.append(text_)
        return self._embed(text_)


class KeywordCrossEncoder:
    """Stands in for ``sentence_transformers.CrossEncoder``: logit = 3 * hits - 1."""

    def __init__(self, favoured: str) -> None:
        self.favoured = favoured
        self.calls: list[list[tuple[str, str]]] = []

    def predict(self, pairs, **kwargs):
        self.calls.append(list(pairs))
        return [3.0 * _tokens(p).count(self.favoured) - 1.0 for _, p in pairs]


class ScriptedChatModel:
    """Returns a fixed reply and records the messages it was given."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[list] = []

    async def ainvoke(self, messages, **kwargs):
        self.calls.append(list(messages))
        return AIMessage(content=self.reply)


# --------------------------------------------------------------------------- #
# Vector store used when pgvector is not installed
# --------------------------------------------------------------------------- #


class DbBackedMemoryVectorStore(IVectorStore):
    """Vectors in memory; chunk, document and topic data from the database."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session
        self._vectors: dict[uuid.UUID, list[float]] = {}

    async def upsert(self, records, *, model_name):
        for r in records:
            self._vectors[r.chunk_id] = list(r.embedding)
        return len(records)

    async def delete(self, chunk_ids):
        return sum(self._vectors.pop(c, None) is not None for c in chunk_ids)

    async def delete_by_document(self, document_id):
        ids = (await self._session.execute(
            select(ContentChunk.id).where(ContentChunk.document_id == document_id)
        )).scalars().all()
        return await self.delete(ids)

    async def similarity_search(
        self, query_embedding, *, user_id, top_k=5, topic_filter=None,
        document_ids=None, document_types=None, min_score=None,
    ):
        for values in (topic_filter, document_ids, document_types):
            if values is not None and len(values) == 0:
                return []
        stmt = (
            select(ContentChunk, Document)
            .join(Document, Document.id == ContentChunk.document_id)
            .where(Document.user_id == user_id,
                   ContentChunk.id.in_(list(self._vectors)))
        )
        if topic_filter is not None:
            stmt = stmt.where(exists().where(
                TopicContentMapping.chunk_id == ContentChunk.id,
                TopicContentMapping.topic_id.in_(list(topic_filter)),
            ))
        if document_ids is not None:
            stmt = stmt.where(ContentChunk.document_id.in_(list(document_ids)))
        if document_types is not None:
            stmt = stmt.where(Document.document_type.in_(list(document_types)))
        results = []
        for chunk, doc in (await self._session.execute(stmt)).all():
            score = _cosine(query_embedding, self._vectors[chunk.id])
            if min_score is not None and score < min_score:
                continue
            results.append(VectorSearchResult(
                chunk_id=chunk.id, document_id=doc.id,
                chunk_index=chunk.chunk_index, content=chunk.content,
                score=score, document_type=doc.document_type,
                file_name=doc.file_name, token_count=chunk.token_count,
                metadata=dict(chunk.metadata_ or {}),
            ))
        results.sort(key=lambda r: (-r.score, str(r.chunk_id)))
        return results[:top_k]


def _cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


# --------------------------------------------------------------------------- #
# Fixtures and seed data
# --------------------------------------------------------------------------- #


@dataclass
class Env:
    session: AsyncSession
    store: IVectorStore
    backend: str  # "pgvector" or "memory"


@pytest.fixture
async def env():
    engine = create_async_engine(settings.DATABASE_URL)
    async with engine.connect() as conn:
        trans = await conn.begin()
        has_vector = bool((await conn.execute(text(
            "SELECT 1 FROM pg_available_extensions WHERE name = 'vector'"
        ))).scalar())
        await conn.run_sync(Base.metadata.create_all)
        if has_vector:
            from backend.models.embedding import VectorBase

            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await conn.run_sync(VectorBase.metadata.create_all)
        db = AsyncSession(bind=conn, expire_on_commit=False)
        store = PgVectorStore(db) if has_vector else DbBackedMemoryVectorStore(db)
        try:
            yield Env(db, store, "pgvector" if has_vector else "memory")
        finally:
            await db.close()
            await trans.rollback()
    await engine.dispose()


# (key, owner, file, chunk_index, token_count, topic, text)
SEED = [
    ("chain", "A", "calculus.pdf", 0, 50, "calculus",
     "The chain rule differentiates composite functions. "
     "Chain rule examples use derivatives of inner and outer functions."),
    ("parts", "A", "calculus.pdf", 1, 30, "calculus",
     "Integration by parts reverses the product rule for integrals."),
    ("photo", "A", "biology.pdf", 0, 20, "biology",
     "Photosynthesis converts light energy into chemical energy in chloroplasts."),
    ("mito", "A", "biology.pdf", 1, 20, "biology",
     "Mitochondria release energy from glucose through cellular respiration."),
    ("other", "B", "b-notes.pdf", 0, 20, None,
     "Chain rule derivatives notes that belong to another student."),
]


@dataclass
class Seeded:
    users: dict[str, uuid.UUID]
    chunks: dict[str, uuid.UUID]
    topics: dict[str, uuid.UUID]


async def _seed(env: Env, embedder: IEmbeddingModel) -> Seeded:
    db = env.session
    users = {n: User(id=uuid.uuid4(), email=f"{uuid.uuid4().hex}@t.io",
                     password_hash="x", full_name=n) for n in ("A", "B")}
    db.add_all(users.values())
    await db.flush()

    docs: dict[str, Document] = {}
    for _, owner, file_name, *_ in SEED:
        if file_name not in docs:
            docs[file_name] = Document(
                id=uuid.uuid4(), user_id=users[owner].id, file_name=file_name,
                file_path=f"k/{file_name}", file_size=1,
                mime_type="application/pdf", document_type=DocumentType.NOTES)
    db.add_all(docs.values())
    await db.flush()

    chunks = {key: ContentChunk(
        id=uuid.uuid4(), document_id=docs[f].id, chunk_index=idx, content=body,
        content_hash=hashlib.sha256(body.encode()).hexdigest(), token_count=tok)
        for key, _, f, idx, tok, _, body in SEED}
    topics = {name: Topic(id=uuid.uuid4(), user_id=users["A"].id, name=name)
              for name in ("calculus", "biology", "empty")}
    db.add_all([*chunks.values(), *topics.values()])
    await db.flush()
    db.add_all([TopicContentMapping(
        topic_id=topics[topic].id, chunk_id=chunks[key].id, confidence_score=0.9,
        mapping_method=MappingMethod.SEMANTIC)
        for key, *_, topic, _ in SEED if topic])
    await db.flush()

    vectors = await embedder.embed_documents([body for *_, body in SEED])
    await env.store.upsert(
        [VectorRecord(chunks[key].id, vec) for (key, *_), vec in zip(SEED, vectors)],
        model_name=embedder.model_name)
    return Seeded({k: u.id for k, u in users.items()},
                  {k: c.id for k, c in chunks.items()},
                  {k: t.id for k, t in topics.items()})


def _make_engine(env: Env, embedder, **kwargs) -> RAGEngine:
    return RAGEngine(embedder, env.store, session=env.session, **kwargs)


@pytest.fixture
async def seeded(env):
    embedder = HashingEmbeddingModel()
    data = await _seed(env, embedder)
    return env, embedder, data


# --------------------------------------------------------------------------- #
# Semantic search
# --------------------------------------------------------------------------- #


async def test_semantic_search_ranks_by_similarity(seeded):
    env, embedder, data = seeded
    engine = _make_engine(env, embedder)

    results = await engine.semantic_search(
        "photosynthesis light energy", data.users["A"], top_k=10)

    assert results[0].chunk_id == data.chunks["photo"]
    assert {r.chunk_id for r in results} == {
        data.chunks[k] for k in ("chain", "parts", "photo", "mito")}
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert all(-1.0 <= s <= 1.0 + 1e-6 for s in scores)
    top = results[0]
    assert top.metadata["file_name"] == "biology.pdf"
    assert top.metadata["retrieval_method"] == "semantic"
    assert top.metadata["token_count"] == 20
    assert top.chunk_index == 0


async def test_semantic_search_user_isolation_and_topic_filter(seeded):
    env, embedder, data = seeded
    engine = _make_engine(env, embedder)

    b_results = await engine.semantic_search("chain rule", data.users["B"], top_k=10)
    assert [r.chunk_id for r in b_results] == [data.chunks["other"]]

    biology = await engine.semantic_search(
        "chain rule", data.users["A"], topic_filter=[data.topics["biology"]], top_k=10)
    assert {r.chunk_id for r in biology} == {data.chunks["photo"], data.chunks["mito"]}

    assert await engine.semantic_search(
        "chain rule", data.users["A"], topic_filter=[data.topics["empty"]]) == []


# --------------------------------------------------------------------------- #
# Keyword search through the engine
# --------------------------------------------------------------------------- #


async def test_keyword_only_hybrid_uses_postgres_full_text(seeded):
    env, embedder, data = seeded
    engine = _make_engine(env, embedder)

    results = await engine.hybrid_search(
        "chain rule derivatives", data.users["A"], alpha=0.0, top_k=10)

    # Stemmed FTS: chunk "chain" matches all terms, "parts" only "rule";
    # biology chunks do not match and user B's chunk is out of scope.
    assert [r.chunk_id for r in results] == [data.chunks["chain"], data.chunks["parts"]]
    for r in results:
        assert r.metadata["retrieval_method"] == "keyword"
        assert r.metadata["keyword_scoring"] == "ts_rank_cd"
        assert r.metadata["semantic_rank"] is None
    assert embedder.query_calls == []  # semantic side not run at alpha 0


# --------------------------------------------------------------------------- #
# Hybrid fusion
# --------------------------------------------------------------------------- #


async def test_hybrid_search_ranks_chunks_found_by_both_methods_first(seeded):
    env, embedder, data = seeded
    engine = _make_engine(env, embedder)

    results = await engine.hybrid_search(
        "chain rule derivatives", data.users["A"], top_k=10)

    assert results[0].chunk_id == data.chunks["chain"]
    assert results[0].metadata["retrieval_method"] == "hybrid"
    assert results[0].metadata["semantic_rank"] == 1
    assert results[0].metadata["keyword_rank"] == 1
    assert results[0].score == pytest.approx(1.0)

    methods = [r.metadata["retrieval_method"] for r in results]
    n_hybrid = methods.count("hybrid")
    assert n_hybrid == 2  # "chain" and "parts"
    assert methods[:n_hybrid] == ["hybrid"] * n_hybrid
    assert all(m == "semantic" for m in methods[n_hybrid:])
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert data.chunks["other"] not in {r.chunk_id for r in results}


async def test_hybrid_search_topic_filter_and_isolation(seeded):
    env, embedder, data = seeded
    engine = _make_engine(env, embedder)

    biology = await engine.hybrid_search(
        "energy", data.users["A"], topic_filter=[data.topics["biology"]], top_k=10)
    assert {r.chunk_id for r in biology} == {data.chunks["photo"], data.chunks["mito"]}
    assert all(r.metadata["retrieval_method"] == "hybrid" for r in biology)

    calculus = await engine.hybrid_search(
        "energy", data.users["A"], topic_filter=[data.topics["calculus"]], top_k=10)
    assert {r.chunk_id for r in calculus} == {data.chunks["chain"], data.chunks["parts"]}
    assert all(r.metadata["retrieval_method"] == "semantic" for r in calculus)

    b_results = await engine.hybrid_search("chain rule", data.users["B"], top_k=10)
    assert [r.chunk_id for r in b_results] == [data.chunks["other"]]
    assert b_results[0].metadata["retrieval_method"] == "hybrid"


# --------------------------------------------------------------------------- #
# Re-ranking and context budget
# --------------------------------------------------------------------------- #


async def test_retrieve_reranks_with_cross_encoder(seeded):
    env, embedder, data = seeded
    cross_encoder = KeywordCrossEncoder(favoured="integration")
    reranker = CrossEncoderReranker(model_name="fake-ce", model=cross_encoder)
    engine = _make_engine(env, embedder, reranker=reranker)

    fused = await engine.hybrid_search("chain rule", data.users["A"], top_k=10)
    assert fused[0].chunk_id == data.chunks["chain"]

    results = await engine.retrieve("chain rule", data.users["A"], top_k=2)

    assert [r.chunk_id for r in results][0] == data.chunks["parts"]
    top = results[0]
    assert top.metadata["reranked"] is True
    assert top.metadata["rerank_model"] == "fake-ce"
    assert top.metadata["rerank_score"] == pytest.approx(2.0)
    assert top.score == pytest.approx(1 / (1 + math.exp(-2.0)))
    assert top.metadata["pre_rerank_rank"] > 1
    # All fused candidates (4 user-A chunks, under top_k * multiplier) were scored.
    assert len(cross_encoder.calls) == 1 and len(cross_encoder.calls[0]) == 4
    assert all(q == "chain rule" for q, _ in cross_encoder.calls[0])


async def test_retrieve_respects_context_budget(seeded):
    env, embedder, data = seeded
    reranker = CrossEncoderReranker(model=KeywordCrossEncoder("integration"))

    # Re-ranked order starts parts(30 tokens), chain(50): only parts fits in 60.
    engine = _make_engine(env, embedder, reranker=reranker, max_context_tokens=60)
    results = await engine.retrieve("chain rule", data.users["A"], top_k=3)
    assert [r.chunk_id for r in results] == [data.chunks["parts"]]
    assert "exceeds_context_budget" not in results[0].metadata

    tight = _make_engine(env, embedder, reranker=reranker, max_context_tokens=10)
    results = await tight.retrieve("chain rule", data.users["A"], top_k=3)
    assert [r.chunk_id for r in results] == [data.chunks["parts"]]
    assert results[0].metadata["exceeds_context_budget"] is True


# --------------------------------------------------------------------------- #
# Generation with citations
# --------------------------------------------------------------------------- #


async def test_generate_with_citations_maps_markers_to_seeded_chunks(seeded):
    env, embedder, data = seeded
    llm = ScriptedChatModel(
        "The chain rule differentiates composite functions [1]. "
        "Integration by parts reverses the product rule [2][7]."
    )
    engine = _make_engine(env, embedder, llm=llm)

    chunks = await engine.retrieve("chain rule derivatives", data.users["A"], top_k=2)
    assert [c.chunk_id for c in chunks] == [data.chunks["chain"], data.chunks["parts"]]

    response = await engine.generate_with_citations("Explain the chain rule", chunks)

    assert [c.marker for c in response.citations] == [1, 2]
    assert [c.chunk_id for c in response.citations] == [
        data.chunks["chain"], data.chunks["parts"]]
    assert all(c.file_name == "calculus.pdf" for c in response.citations)
    assert response.citations[0].snippet.startswith("The chain rule")
    assert response.citations[0].metadata["retrieval_method"] == "hybrid"
    assert response.invalid_citations == (7,)
    assert "[7]" not in response.text and "[7]" in response.raw_text
    assert response.answer_available is True
    assert 0.0 < response.confidence <= 1.0

    # Prompt carries the numbered, retrieved chunk text.
    (messages,) = llm.calls
    user_prompt = messages[1].content
    assert "[1] Source: calculus.pdf, section 1" in user_prompt
    assert "[2] Source: calculus.pdf, section 2" in user_prompt
    assert "Integration by parts reverses the product rule" in user_prompt
    assert "Explain the chain rule" in user_prompt


async def test_generate_not_available_paths(seeded):
    env, embedder, data = seeded
    llm = ScriptedChatModel(NOT_AVAILABLE_MESSAGE)
    engine = _make_engine(env, embedder, llm=llm)

    chunks = await engine.retrieve("chain rule", data.users["A"], top_k=2)
    response = await engine.generate_with_citations("What is a black hole?", chunks)
    assert response.answer_available is False
    assert response.citations == ()
    assert response.confidence == 0.0
    assert len(llm.calls) == 1

    # Nothing retrieved (topic without content): the LLM is not called.
    empty = await engine.retrieve(
        "chain rule", data.users["A"], topic_filter=[data.topics["empty"]])
    assert empty == []
    response = await engine.generate_with_citations("chain rule", empty)
    assert response.text == NOT_AVAILABLE_MESSAGE
    assert response.answer_available is False and response.confidence == 0.0
    assert len(llm.calls) == 1


async def test_vector_backend_in_use(env):
    """Reports which vector store ran; skips when pgvector is unavailable."""
    if env.backend != "pgvector":
        pytest.skip("pgvector not installed; RAG tests used DbBackedMemoryVectorStore")
    assert isinstance(env.store, PgVectorStore)

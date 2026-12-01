"""Unit tests for RAG engine semantic search (task 9.1).

The engine is exercised with a deterministic in-memory embedding model and
an in-memory ``IVectorStore`` that applies the same user, topic and score
filters as ``PgVectorStore``. The SQL of the pgvector store itself is covered
by ``test_vector_store.py`` and the vector store integration tests.
"""

import math
import uuid
from typing import Optional, Sequence

import pytest

from backend.ai.rag_engine import RAGEngine, RetrievalError, to_retrieved_chunk
from backend.ai.retrieval.types import RetrievedChunk
from backend.infrastructure.embeddings import EmbeddingAPIError, IEmbeddingModel
from backend.infrastructure.vector_store import (
    IVectorStore,
    VectorSearchResult,
    VectorStoreError,
)
from backend.models.document import DocumentType

DIM = 8


def _embed(text: str) -> list[float]:
    """Bag-of-letters vector: texts sharing letters are more similar."""
    vec = [0.0] * DIM
    for ch in text.lower():
        if ch.isalpha():
            vec[ord(ch) % DIM] += 1.0
    if not any(vec):
        vec[0] = 1.0
    return vec


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


class LetterEmbeddingModel(IEmbeddingModel):
    provider = "test"
    model_name = "letters"
    dimension = DIM

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.queries: list[str] = []

    async def embed_documents(self, texts):
        return [_embed(t) for t in texts]

    async def embed_query(self, text):
        if self.fail:
            raise EmbeddingAPIError("down", provider="test", retryable=True)
        self.queries.append(text)
        return _embed(text)


class InMemoryVectorStore(IVectorStore):
    """Holds chunks as (user_id, topic_ids, VectorSearchResult template)."""

    def __init__(self) -> None:
        self.rows: list[tuple[uuid.UUID, set[uuid.UUID], VectorSearchResult]] = []
        self.calls: list[dict] = []
        self.fail = False

    def add(
        self,
        user_id: uuid.UUID,
        content: str,
        topics: Sequence[uuid.UUID] = (),
        index: int = 0,
    ) -> uuid.UUID:
        chunk_id = uuid.uuid4()
        self.rows.append(
            (
                user_id,
                set(topics),
                VectorSearchResult(
                    chunk_id=chunk_id,
                    document_id=uuid.uuid4(),
                    chunk_index=index,
                    content=content,
                    score=0.0,
                    document_type=DocumentType.NOTES,
                    file_name="notes.pdf",
                    token_count=len(content.split()),
                    metadata={"start_char": 0},
                ),
            )
        )
        return chunk_id

    async def upsert(self, records, *, model_name):
        raise NotImplementedError

    async def delete(self, chunk_ids):
        raise NotImplementedError

    async def delete_by_document(self, document_id):
        raise NotImplementedError

    async def similarity_search(
        self,
        query_embedding,
        *,
        user_id,
        top_k=5,
        topic_filter=None,
        document_ids=None,
        document_types=None,
        min_score: Optional[float] = None,
    ):
        self.calls.append(
            {"user_id": user_id, "top_k": top_k, "topic_filter": topic_filter,
             "min_score": min_score}
        )
        if self.fail:
            raise VectorStoreError("db down")
        hits = []
        for owner, topics, row in self.rows:
            if owner != user_id:
                continue
            if topic_filter is not None and not topics & set(topic_filter):
                continue
            score = _cosine(query_embedding, _embed(row.content))
            if min_score is not None and score < min_score:
                continue
            hits.append(
                VectorSearchResult(**{**row.__dict__, "score": score})
            )
        hits.sort(key=lambda r: (-r.score, str(r.chunk_id)))
        return hits[:top_k]


@pytest.fixture
def store() -> InMemoryVectorStore:
    return InMemoryVectorStore()


@pytest.fixture
def embedder() -> LetterEmbeddingModel:
    return LetterEmbeddingModel()


@pytest.fixture
def engine(embedder, store) -> RAGEngine:
    return RAGEngine(embedder, store)


USER = uuid.uuid4()
OTHER = uuid.uuid4()


# --------------------------------------------------------------------------- #
# Behaviour
# --------------------------------------------------------------------------- #


async def test_returns_ranked_chunks_with_scores(engine, store, embedder):
    best = store.add(USER, "photosynthesis in plants")
    store.add(USER, "xyz quux")
    store.add(USER, "plant photosynthesis light")

    results = await engine.semantic_search("  photosynthesis  ", USER, top_k=2)

    assert embedder.queries == ["photosynthesis"]
    assert len(results) == 2
    assert all(isinstance(r, RetrievedChunk) for r in results)
    assert results[0].chunk_id == best
    assert results[0].score >= results[1].score
    assert -1.0 <= results[1].score <= 1.0 + 1e-9


async def test_only_searches_requesting_users_chunks(engine, store):
    mine = store.add(USER, "cell biology")
    store.add(OTHER, "cell biology")

    results = await engine.semantic_search("cell biology", str(USER), top_k=10)

    assert [r.chunk_id for r in results] == [mine]
    assert store.calls[-1]["user_id"] == USER


async def test_topic_filter_restricts_results(engine, store):
    topic_a, topic_b = uuid.uuid4(), uuid.uuid4()
    in_a = store.add(USER, "mitosis stages", topics=[topic_a])
    store.add(USER, "mitosis stages", topics=[topic_b])
    store.add(USER, "mitosis stages")

    results = await engine.semantic_search(
        "mitosis", USER, topic_filter=[str(topic_a), topic_a]
    )

    assert [r.chunk_id for r in results] == [in_a]
    # Ids are normalised to UUIDs and de-duplicated before reaching the store.
    assert store.calls[-1]["topic_filter"] == [topic_a]


async def test_empty_topic_filter_matches_nothing(engine, store, embedder):
    store.add(USER, "anything")
    assert await engine.semantic_search("anything", USER, topic_filter=[]) == []
    assert embedder.queries == []
    assert store.calls == []


async def test_min_score_is_passed_through(engine, store):
    store.add(USER, "abc")
    await engine.semantic_search("abc", USER, min_score=0.5)
    assert store.calls[-1]["min_score"] == 0.5


async def test_retrieve_uses_semantic_search(engine, store):
    chunk = store.add(USER, "enzymes catalyse reactions")
    results = await engine.retrieve("enzymes", USER, top_k=3)
    assert [r.chunk_id for r in results] == [chunk]
    assert store.calls[-1]["top_k"] == 3


def test_to_retrieved_chunk_keeps_citation_details():
    result = VectorSearchResult(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        chunk_index=4,
        content="text",
        score=0.8,
        document_type=DocumentType.PAST_PAPER,
        file_name="paper.pdf",
        token_count=1,
        metadata={"start_char": 10},
    )
    chunk = to_retrieved_chunk(result)
    assert chunk.chunk_id == result.chunk_id
    assert chunk.document_id == result.document_id
    assert chunk.chunk_index == 4
    assert chunk.score == 0.8
    assert chunk.topic_ids == ()
    assert chunk.metadata == {
        "start_char": 10,
        "file_name": "paper.pdf",
        "document_type": DocumentType.PAST_PAPER.value,
        "token_count": 1,
        "retrieval_method": "semantic",
    }


# --------------------------------------------------------------------------- #
# Validation and errors
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "kwargs",
    [
        {"query": "   "},
        {"user_id": "not-a-uuid"},
        {"top_k": 0},
        {"top_k": True},
        {"top_k": 10_000},
        {"topic_filter": "abc"},
        {"topic_filter": ["bad"]},
        {"min_score": 2.0},
    ],
)
async def test_invalid_input_rejected(engine, store, kwargs):
    args = {"query": "q", "user_id": USER, **kwargs}
    with pytest.raises(ValueError):
        await engine.semantic_search(**args)
    assert store.calls == []


async def test_embedding_failure_raises_retrieval_error(store):
    engine = RAGEngine(LetterEmbeddingModel(fail=True), store)
    with pytest.raises(RetrievalError):
        await engine.semantic_search("q", USER)
    assert store.calls == []


async def test_vector_store_failure_raises_retrieval_error(engine, store):
    store.fail = True
    with pytest.raises(RetrievalError):
        await engine.semantic_search("q", USER)

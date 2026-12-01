"""Vector store for chunk embeddings (RAG retrieval).

``IVectorStore`` is the seam used by the RAG engine and the document
processing pipeline. ``PgVectorStore`` implements it on PostgreSQL with the
pgvector extension, storing one row per chunk in the ``embeddings`` table
(``backend.models.embedding.ChunkEmbedding``).

Operations:

* ``upsert``: insert embeddings, replacing the vector of chunks that already
  have one. ``content_chunks.embedding_id`` is set to the embedding row id.
* ``delete`` / ``delete_by_document``: remove embeddings and clear
  ``content_chunks.embedding_id``. Deleting a chunk or document also removes
  its embedding through ``ON DELETE CASCADE``.
* ``similarity_search``: cosine similarity search restricted to one user's
  documents, with optional topic, document id and document type filters.

Scores are cosine similarities (``1 - cosine distance``) in [-1, 1]; higher
is more similar. ``PgVectorStore`` never commits: the caller owns the
transaction, so storing chunks and their embeddings can be atomic.

Requirements: 10.2.
"""

from __future__ import annotations

import math
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from sqlalchemy import Select, delete, exists, func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from backend.core.config import settings
from backend.core.logging import get_logger
from backend.models.document import ContentChunk, Document, DocumentType
from backend.models.embedding import ChunkEmbedding
from backend.models.topic import TopicContentMapping

logger = get_logger(__name__)

# Default candidate list size for HNSW index scans (``VECTOR_HNSW_EF_SEARCH``).
# pgvector applies the user/topic/document filters after the index scan, so
# the list must be larger than top_k for filtered queries to still return
# top_k rows. pgvector allows at most 1000.
DEFAULT_EF_SEARCH = settings.VECTOR_HNSW_EF_SEARCH
MAX_EF_SEARCH = 1000
MAX_TOP_K = 1000
# Rows per INSERT statement; bounded by the driver's bind parameter limit.
DEFAULT_UPSERT_BATCH_SIZE = settings.VECTOR_UPSERT_BATCH_SIZE


class VectorStoreError(Exception):
    """Invalid input to, or failure of, a vector store operation."""


@dataclass(frozen=True)
class VectorRecord:
    """Embedding of one content chunk, to be written to the store."""

    chunk_id: uuid.UUID
    embedding: Sequence[float]


@dataclass(frozen=True)
class VectorSearchResult:
    """A chunk returned by similarity search, with its similarity score."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    chunk_index: int
    content: str
    score: float
    document_type: DocumentType
    file_name: str
    token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


class IVectorStore(ABC):
    """Storage and similarity search for chunk embeddings."""

    @abstractmethod
    async def upsert(
        self, records: Sequence[VectorRecord], *, model_name: str
    ) -> int:
        """Insert or replace the embeddings of ``records``.

        Returns the number of records written. Raises ``VectorStoreError``
        for invalid vectors or duplicate chunk ids.
        """

    @abstractmethod
    async def delete(self, chunk_ids: Sequence[uuid.UUID]) -> int:
        """Delete the embeddings of ``chunk_ids``; returns rows deleted."""

    @abstractmethod
    async def delete_by_document(self, document_id: uuid.UUID) -> int:
        """Delete the embeddings of every chunk of a document."""

    @abstractmethod
    async def similarity_search(
        self,
        query_embedding: Sequence[float],
        *,
        user_id: uuid.UUID,
        top_k: int = 5,
        topic_filter: Optional[Sequence[uuid.UUID]] = None,
        document_ids: Optional[Sequence[uuid.UUID]] = None,
        document_types: Optional[Sequence[DocumentType]] = None,
        min_score: Optional[float] = None,
    ) -> list[VectorSearchResult]:
        """Return up to ``top_k`` of the user's chunks most similar to the query.

        Results are ordered by descending score. ``topic_filter`` keeps chunks
        mapped to at least one of the topics; ``document_ids`` and
        ``document_types`` restrict the source documents. An empty filter
        list matches nothing.
        """


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #


def validate_vector(vector: Sequence[float], dimension: int) -> list[float]:
    """Return ``vector`` as a list of floats or raise ``VectorStoreError``.

    The vector must have exactly ``dimension`` finite values and must not be
    all zeros (cosine distance is undefined for the zero vector).
    """
    try:
        values = [float(v) for v in vector]
    except (TypeError, ValueError) as exc:
        raise VectorStoreError("Embedding must be a sequence of numbers.") from exc
    if len(values) != dimension:
        raise VectorStoreError(
            f"Embedding has {len(values)} dimensions; expected {dimension}."
        )
    if not all(math.isfinite(v) for v in values):
        raise VectorStoreError("Embedding contains NaN or infinite values.")
    if not any(values):
        raise VectorStoreError("Embedding must not be the zero vector.")
    return values


def _validate_top_k(top_k: int) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise VectorStoreError("top_k must be a positive integer.")
    if top_k > MAX_TOP_K:
        raise VectorStoreError(f"top_k must be at most {MAX_TOP_K}.")
    return top_k


# --------------------------------------------------------------------------- #
# Query builders (pure; no database access)
# --------------------------------------------------------------------------- #


def build_upsert_statement(rows: list[dict[str, Any]]):
    """``INSERT ... ON CONFLICT (chunk_id) DO UPDATE`` returning ids."""
    stmt = pg_insert(ChunkEmbedding).values(rows)
    stmt = stmt.on_conflict_do_update(
        index_elements=[ChunkEmbedding.chunk_id],
        set_={
            "embedding": stmt.excluded.embedding,
            "model_name": stmt.excluded.model_name,
            "updated_at": func.now(),
        },
    )
    return stmt.returning(ChunkEmbedding.id, ChunkEmbedding.chunk_id)


def build_similarity_query(
    query_embedding: list[float],
    *,
    user_id: uuid.UUID,
    top_k: int,
    topic_filter: Optional[Sequence[uuid.UUID]] = None,
    document_ids: Optional[Sequence[uuid.UUID]] = None,
    document_types: Optional[Sequence[DocumentType]] = None,
    min_score: Optional[float] = None,
) -> Select:
    """Build the filtered cosine similarity query.

    Ordering by the raw ``<=>`` expression (not the derived score) lets
    PostgreSQL use the HNSW ``vector_cosine_ops`` index.
    """
    distance = ChunkEmbedding.embedding.cosine_distance(query_embedding)
    stmt = (
        select(
            ContentChunk.id.label("chunk_id"),
            ContentChunk.document_id,
            ContentChunk.chunk_index,
            ContentChunk.content,
            ContentChunk.token_count,
            ContentChunk.metadata_.label("metadata"),
            Document.document_type,
            Document.file_name,
            (1 - distance).label("score"),
        )
        .join(ContentChunk, ContentChunk.id == ChunkEmbedding.chunk_id)
        .join(Document, Document.id == ContentChunk.document_id)
        .where(Document.user_id == user_id)
    )
    if topic_filter is not None:
        # EXISTS rather than a join so a chunk mapped to several of the
        # requested topics is returned once.
        stmt = stmt.where(
            exists().where(
                TopicContentMapping.chunk_id == ContentChunk.id,
                TopicContentMapping.topic_id.in_(list(topic_filter)),
            )
        )
    if document_ids is not None:
        stmt = stmt.where(ContentChunk.document_id.in_(list(document_ids)))
    if document_types is not None:
        stmt = stmt.where(Document.document_type.in_(list(document_types)))
    if min_score is not None:
        # score >= min_score  <=>  distance <= 1 - min_score
        stmt = stmt.where(distance <= 1 - min_score)
    return stmt.order_by(distance, ContentChunk.id).limit(top_k)


# --------------------------------------------------------------------------- #
# pgvector implementation
# --------------------------------------------------------------------------- #


class PgVectorStore(IVectorStore):
    """``IVectorStore`` backed by the pgvector ``embeddings`` table."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        dimension: int = settings.EMBEDDING_DIMENSION,
        ef_search: int = DEFAULT_EF_SEARCH,
        upsert_batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
    ) -> None:
        column_dim = ChunkEmbedding.__table__.c.embedding.type.dim
        if dimension != column_dim:
            raise VectorStoreError(
                f"Store dimension {dimension} does not match the embeddings "
                f"column dimension {column_dim}."
            )
        if not 1 <= ef_search <= MAX_EF_SEARCH:
            raise VectorStoreError(
                f"ef_search must be between 1 and {MAX_EF_SEARCH}."
            )
        if upsert_batch_size < 1:
            raise VectorStoreError("upsert_batch_size must be a positive integer.")
        self._session = session
        self._dimension = dimension
        self._ef_search = ef_search
        self._upsert_batch_size = upsert_batch_size

    @property
    def dimension(self) -> int:
        return self._dimension

    async def upsert(
        self, records: Sequence[VectorRecord], *, model_name: str
    ) -> int:
        if not model_name or not model_name.strip():
            raise VectorStoreError("model_name is required.")
        if not records:
            return 0
        chunk_ids = [r.chunk_id for r in records]
        if len(set(chunk_ids)) != len(chunk_ids):
            # ON CONFLICT cannot touch the same row twice in one statement.
            raise VectorStoreError("Duplicate chunk ids in upsert batch.")
        rows = [
            {
                "id": uuid.uuid4(),
                "chunk_id": r.chunk_id,
                "embedding": validate_vector(r.embedding, self._dimension),
                "model_name": model_name.strip(),
            }
            for r in records
        ]

        # One INSERT per batch keeps large documents under the driver's bind
        # parameter limit; all batches run in the caller's transaction.
        written: list[Any] = []
        for start in range(0, len(rows), self._upsert_batch_size):
            batch = rows[start : start + self._upsert_batch_size]
            result = await self._session.execute(build_upsert_statement(batch))
            written.extend(result.all())
        # On conflict the existing row id is returned, so embedding_id stays
        # stable across re-embedding.
        for embedding_id, chunk_id in written:
            await self._session.execute(
                update(ContentChunk)
                .where(ContentChunk.id == chunk_id)
                .values(embedding_id=str(embedding_id))
            )
        await self._session.flush()
        logger.debug("Upserted %d embeddings (model %s)", len(written), model_name)
        return len(written)

    async def delete(self, chunk_ids: Sequence[uuid.UUID]) -> int:
        ids = list(dict.fromkeys(chunk_ids))
        if not ids:
            return 0
        result = await self._session.execute(
            delete(ChunkEmbedding).where(ChunkEmbedding.chunk_id.in_(ids))
        )
        await self._session.execute(
            update(ContentChunk)
            .where(ContentChunk.id.in_(ids))
            .values(embedding_id=None)
        )
        await self._session.flush()
        return result.rowcount or 0

    async def delete_by_document(self, document_id: uuid.UUID) -> int:
        chunk_ids = select(ContentChunk.id).where(
            ContentChunk.document_id == document_id
        )
        result = await self._session.execute(
            delete(ChunkEmbedding).where(ChunkEmbedding.chunk_id.in_(chunk_ids))
        )
        await self._session.execute(
            update(ContentChunk)
            .where(ContentChunk.document_id == document_id)
            .values(embedding_id=None)
        )
        await self._session.flush()
        return result.rowcount or 0

    async def similarity_search(
        self,
        query_embedding: Sequence[float],
        *,
        user_id: uuid.UUID,
        top_k: int = 5,
        topic_filter: Optional[Sequence[uuid.UUID]] = None,
        document_ids: Optional[Sequence[uuid.UUID]] = None,
        document_types: Optional[Sequence[DocumentType]] = None,
        min_score: Optional[float] = None,
    ) -> list[VectorSearchResult]:
        vector = validate_vector(query_embedding, self._dimension)
        top_k = _validate_top_k(top_k)
        if min_score is not None and not -1.0 <= min_score <= 1.0:
            raise VectorStoreError("min_score must be between -1 and 1.")
        # An explicit empty filter matches nothing; skip the round trip.
        for values in (topic_filter, document_ids, document_types):
            if values is not None and len(values) == 0:
                return []

        stmt = build_similarity_query(
            vector,
            user_id=user_id,
            top_k=top_k,
            topic_filter=topic_filter,
            document_ids=document_ids,
            document_types=document_types,
            min_score=min_score,
        )
        # Transaction-local, so it does not leak to other pooled sessions.
        await self._session.execute(
            select(
                func.set_config(
                    "hnsw.ef_search", str(max(self._ef_search, top_k)), True
                )
            )
        )
        rows = (await self._session.execute(stmt)).mappings().all()
        return [
            VectorSearchResult(
                chunk_id=row["chunk_id"],
                document_id=row["document_id"],
                chunk_index=row["chunk_index"],
                content=row["content"],
                score=float(row["score"]),
                document_type=row["document_type"],
                file_name=row["file_name"],
                token_count=row["token_count"],
                metadata=dict(row["metadata"] or {}),
            )
            for row in rows
        ]


def get_vector_store(session: AsyncSession) -> IVectorStore:
    """Return the vector store selected by ``settings.VECTOR_DB_TYPE``."""
    backend = settings.VECTOR_DB_TYPE.strip().lower()
    if backend == "pgvector":
        return PgVectorStore(session)
    raise VectorStoreError(f"Unsupported VECTOR_DB_TYPE: {settings.VECTOR_DB_TYPE!r}")

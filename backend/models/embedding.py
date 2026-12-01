"""Chunk embeddings stored in PostgreSQL with the pgvector extension.

The ``embeddings`` table lives on its own ``MetaData`` (``VectorBase``) rather
than on ``Base.metadata``. The vector store is pluggable (``VECTOR_DB_TYPE``),
so the relational schema must not depend on pgvector: ``Base.metadata
.create_all`` keeps working on a PostgreSQL server without the extension.
Alembic manages both metadata objects (see ``alembic/env.py``), and the
table is created by migration ``0002_pgvector_embeddings``.

Requirements: 10.2.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import DateTime, ForeignKey, Index, MetaData, String, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import Uuid

from backend.core.config import settings
from backend.database.base import NAMING_CONVENTION, UUIDPrimaryKeyMixin
from backend.models.document import ContentChunk

# HNSW build parameters (``VECTOR_HNSW_M`` / ``VECTOR_HNSW_EF_CONSTRUCTION``,
# pgvector defaults 16 / 64). HNSW is used instead of IVFFlat because IVFFlat
# picks its list centroids from the rows present when the index is built, and
# the migration builds it on an empty table. Changing the settings affects
# an existing database only when the index is rebuilt (migration 0006:
# ``alembic downgrade 0005`` then ``alembic upgrade head``).
HNSW_M = settings.VECTOR_HNSW_M
HNSW_EF_CONSTRUCTION = settings.VECTOR_HNSW_EF_CONSTRUCTION


class VectorBase(DeclarativeBase):
    """Declarative base for tables that need the pgvector extension."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class ChunkEmbedding(UUIDPrimaryKeyMixin, VectorBase):
    """Embedding vector of one ``ContentChunk`` (at most one per chunk)."""

    __tablename__ = "embeddings"
    __table_args__ = (
        Index(
            "ix_embeddings_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": HNSW_M, "ef_construction": HNSW_EF_CONSTRUCTION},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    # Column object (not the "content_chunks.id" string) because the target
    # table belongs to a different MetaData.
    chunk_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(ContentChunk.__table__.c.id, ondelete="CASCADE"),
        unique=True,
        nullable=False,
    )
    embedding: Mapped[list[float]] = mapped_column(
        VECTOR(settings.EMBEDDING_DIMENSION), nullable=False
    )
    # Embedding model that produced the vector (e.g. gemini-embedding-001)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    def __repr__(self) -> str:
        return (
            f"<ChunkEmbedding(id={self.id}, chunk_id={self.chunk_id}, "
            f"model={self.model_name})>"
        )

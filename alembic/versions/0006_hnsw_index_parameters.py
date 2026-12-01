"""configurable HNSW index parameters

Migration 0002 built ``ix_embeddings_embedding_hnsw`` with the pgvector
defaults (m = 16, ef_construction = 64). HNSW build parameters cannot be
changed on an existing index, so this migration rebuilds it with the values of
``VECTOR_HNSW_M`` and ``VECTOR_HNSW_EF_CONSTRUCTION`` (same defaults). The
operator class stays ``vector_cosine_ops``, which matches the ``<=>`` distance
the vector store orders by.

To apply new values later: set them in the environment, then run
``alembic downgrade 0005`` (rebuilds the index with 16/64) and
``alembic upgrade head``. Rebuilding blocks writes to ``embeddings`` while the
index is built, so run it in a maintenance window on a large table. The query
side setting ``VECTOR_HNSW_EF_SEARCH`` needs no migration.

pgvector indexes ``vector`` columns of at most 2000 dimensions. The migration
reads the dimension of the existing column and fails with a clear message
above that limit (the 3072-dimension option of gemini-embedding-001 would
need a ``halfvec`` column or a smaller ``EMBEDDING_DIMENSION``).

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-04 09:00:00.000000+00:00

"""
from typing import Sequence, Union

from alembic import context, op
import sqlalchemy as sa

from backend.core.config import settings

# revision identifiers, used by Alembic.
revision: str = '0006'
down_revision: Union[str, None] = '0005'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

INDEX_NAME = 'ix_embeddings_embedding_hnsw'
# Values written by migration 0002; restored on downgrade.
PREVIOUS_M = 16
PREVIOUS_EF_CONSTRUCTION = 64
# pgvector limit for indexing the ``vector`` type.
MAX_INDEXED_DIMENSION = 2000


def _column_dimension() -> int:
    """Dimension of ``embeddings.embedding`` (``atttypmod`` of a vector column)."""
    bind = op.get_bind()
    return bind.execute(sa.text(
        "SELECT atttypmod FROM pg_attribute "
        "WHERE attrelid = 'embeddings'::regclass AND attname = 'embedding'"
    )).scalar_one()


def _rebuild(m: int, ef_construction: int) -> None:
    if not context.is_offline_mode():
        dimension = _column_dimension()
        if dimension > MAX_INDEXED_DIMENSION:
            raise RuntimeError(
                f"embeddings.embedding has {dimension} dimensions; pgvector can "
                f"index at most {MAX_INDEXED_DIMENSION} for the vector type."
            )
    # Integers only (validated by Settings), so formatting them is safe;
    # DDL cannot use bind parameters.
    m, ef_construction = int(m), int(ef_construction)
    op.execute(f"DROP INDEX IF EXISTS {INDEX_NAME}")
    op.execute(
        f"CREATE INDEX {INDEX_NAME} ON embeddings "
        f"USING hnsw (embedding vector_cosine_ops) "
        f"WITH (m = {m}, ef_construction = {ef_construction})"
    )


def upgrade() -> None:
    _rebuild(settings.VECTOR_HNSW_M, settings.VECTOR_HNSW_EF_CONSTRUCTION)


def downgrade() -> None:
    _rebuild(PREVIOUS_M, PREVIOUS_EF_CONSTRUCTION)

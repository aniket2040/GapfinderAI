"""pgvector embeddings table

Enables the pgvector extension and creates ``embeddings``: one vector per
content chunk (unique ``chunk_id``, ON DELETE CASCADE), the embedding model
name, timestamps, and an HNSW index using ``vector_cosine_ops`` for cosine
similarity search.

The vector dimension is fixed at 768 (``EMBEDDING_DIMENSION`` default for
gemini-embedding-001). Changing the embedding dimension needs a new
migration that alters the column and re-embeds all chunks.

Requires a PostgreSQL server with the pgvector extension installed
(e.g. the ``pgvector/pgvector:pg16`` image).

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-30 09:00:00.000000+00:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from pgvector.sqlalchemy import VECTOR

# revision identifiers, used by Alembic.
revision: str = '0002'
down_revision: Union[str, None] = '0001'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

EMBEDDING_DIMENSION = 768


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.create_table('embeddings',
    sa.Column('chunk_id', sa.Uuid(), nullable=False),
    sa.Column('embedding', VECTOR(EMBEDDING_DIMENSION), nullable=False),
    sa.Column('model_name', sa.String(length=100), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('id', sa.Uuid(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.ForeignKeyConstraint(['chunk_id'], ['content_chunks.id'], name=op.f('fk_embeddings_chunk_id_content_chunks'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_embeddings')),
    sa.UniqueConstraint('chunk_id', name=op.f('uq_embeddings_chunk_id'))
    )
    op.create_index(
        'ix_embeddings_embedding_hnsw',
        'embeddings',
        ['embedding'],
        unique=False,
        postgresql_using='hnsw',
        postgresql_with={'m': 16, 'ef_construction': 64},
        postgresql_ops={'embedding': 'vector_cosine_ops'},
    )


def downgrade() -> None:
    op.drop_index('ix_embeddings_embedding_hnsw', table_name='embeddings', postgresql_using='hnsw')
    op.drop_table('embeddings')
    # The extension is left installed because other database objects may use it.

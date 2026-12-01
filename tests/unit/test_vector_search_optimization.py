"""Vector search optimization (task 27.3, Requirement 10.8).

Covers the configurable HNSW settings, migration 0006 (which rebuilds the
index with those settings) and the batched upsert. Batch embedding is tested
in test_embeddings.py and test_document_processing.py, embedding caching in
test_cache.py. Live index checks need a running PostgreSQL and were done by
running the migration.
"""

import importlib.util
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from backend.core.config import Settings, settings
from backend.infrastructure import vector_store as vs
from backend.infrastructure.vector_store import (
    PgVectorStore,
    VectorRecord,
    VectorStoreError,
    build_similarity_query,
)
from backend.models.embedding import ChunkEmbedding
from tests.unit.test_vector_store import DIM, PG, _RecordingSession, _Result, _vec

MIGRATION = (
    Path(__file__).resolve().parents[2] / "alembic" / "versions" / "0006_hnsw_index_parameters.py"
)


def _migration():
    spec = importlib.util.spec_from_file_location("migration_0006", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #


def test_defaults_match_pgvector_defaults():
    fresh = Settings(_env_file=None)
    assert (fresh.VECTOR_HNSW_M, fresh.VECTOR_HNSW_EF_CONSTRUCTION) == (16, 64)
    assert fresh.VECTOR_HNSW_EF_SEARCH == 100


@pytest.mark.parametrize(
    "overrides",
    [
        {"VECTOR_HNSW_M": 1},
        {"VECTOR_HNSW_EF_SEARCH": 1001},
        {"VECTOR_HNSW_EF_SEARCH": 0},
        {"VECTOR_HNSW_M": 40, "VECTOR_HNSW_EF_CONSTRUCTION": 64},  # < 2 * m
    ],
)
def test_invalid_hnsw_settings_are_rejected(overrides):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **overrides)


def test_store_defaults_come_from_settings():
    store = PgVectorStore(SimpleNamespace())
    assert store._ef_search == settings.VECTOR_HNSW_EF_SEARCH
    assert store._upsert_batch_size == settings.VECTOR_UPSERT_BATCH_SIZE


def test_store_rejects_ef_search_above_pgvector_limit():
    with pytest.raises(VectorStoreError, match="ef_search"):
        PgVectorStore(SimpleNamespace(), ef_search=1001)
    with pytest.raises(VectorStoreError, match="upsert_batch_size"):
        PgVectorStore(SimpleNamespace(), upsert_batch_size=0)


# --------------------------------------------------------------------------- #
# Index and query use the same distance operator
# --------------------------------------------------------------------------- #


def test_query_orders_by_the_operator_of_the_index_operator_class():
    (index,) = ChunkEmbedding.__table__.indexes
    assert index.dialect_options["postgresql"]["ops"] == {"embedding": "vector_cosine_ops"}
    sql = str(build_similarity_query(_vec(), user_id=uuid.uuid4(), top_k=3).compile(dialect=PG))
    assert "embeddings.embedding <=> " in sql.split("ORDER BY")[1]


# --------------------------------------------------------------------------- #
# Migration 0006
# --------------------------------------------------------------------------- #


def test_migration_0006_revision_chain():
    migration = _migration()
    assert (migration.revision, migration.down_revision) == ("0006", "0005")
    (index,) = ChunkEmbedding.__table__.indexes
    assert migration.INDEX_NAME == index.name


class _Op:
    def __init__(self):
        self.sql: list[str] = []

    def execute(self, statement):
        self.sql.append(str(statement))


def _run(monkeypatch, direction, dimension=DIM):
    migration = _migration()
    op = _Op()
    monkeypatch.setattr(migration, "op", op)
    monkeypatch.setattr(migration.context, "is_offline_mode", lambda: False)
    monkeypatch.setattr(migration, "_column_dimension", lambda: dimension)
    getattr(migration, direction)()
    return op.sql


def test_migration_0006_rebuilds_index_with_configured_parameters(monkeypatch):
    monkeypatch.setattr(settings, "VECTOR_HNSW_M", 24)
    monkeypatch.setattr(settings, "VECTOR_HNSW_EF_CONSTRUCTION", 128)
    drop, create = _run(monkeypatch, "upgrade")
    assert drop == "DROP INDEX IF EXISTS ix_embeddings_embedding_hnsw"
    assert create == (
        "CREATE INDEX ix_embeddings_embedding_hnsw ON embeddings "
        "USING hnsw (embedding vector_cosine_ops) WITH (m = 24, ef_construction = 128)"
    )


def test_migration_0006_downgrade_restores_0002_parameters(monkeypatch):
    _, create = _run(monkeypatch, "downgrade")
    assert "WITH (m = 16, ef_construction = 64)" in create


def test_migration_0006_fails_clearly_above_pgvector_index_dimension_limit(monkeypatch):
    with pytest.raises(RuntimeError, match="at most 2000"):
        _run(monkeypatch, "upgrade", dimension=3072)


# --------------------------------------------------------------------------- #
# Batched upsert
# --------------------------------------------------------------------------- #


async def test_upsert_splits_large_batches_into_several_inserts():
    chunk_ids = [uuid.uuid4() for _ in range(5)]
    returned = [(uuid.uuid4(), c) for c in chunk_ids]
    session = _RecordingSession(_Result(returned[:2]), _Result(returned[2:4]), _Result(returned[4:]))
    store = PgVectorStore(session, upsert_batch_size=2)

    written = await store.upsert([VectorRecord(c, _vec()) for c in chunk_ids], model_name="m")

    assert written == 5
    inserts = [s for s in session.statements if "INSERT INTO embeddings" in str(s.compile(dialect=PG))]
    assert len(inserts) == 3
    assert len(session.statements) == 3 + 5  # three inserts, one link update per chunk
    assert session.flushes == 1


"""Unit tests for the pgvector vector store (task 6.3).

These run without PostgreSQL: SQL is checked by compiling the statements
against the PostgreSQL dialect, and input validation is checked on a
``PgVectorStore`` whose session is never reached. Tests against a live
database with the pgvector extension are in
``tests/integration/test_vector_store_integration.py``.
"""

import uuid

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateIndex, CreateTable

from backend.core.config import settings
from backend.database.base import Base
from backend.infrastructure.vector_store import (
    MAX_TOP_K,
    IVectorStore,
    PgVectorStore,
    VectorRecord,
    VectorStoreError,
    build_similarity_query,
    build_upsert_statement,
    get_vector_store,
    validate_vector,
)
from backend.models.document import DocumentType
from backend.models.embedding import ChunkEmbedding, VectorBase

DIM = settings.EMBEDDING_DIMENSION
PG = postgresql.dialect()


def _vec(value: float = 0.5) -> list[float]:
    return [value] * DIM


def _sql(stmt) -> str:
    return str(stmt.compile(dialect=PG))


class _UnusedSession:
    """Session stand-in for code paths that must not touch the database."""

    def __getattr__(self, name):
        raise AssertionError(f"session.{name} should not be called")


@pytest.fixture
def store() -> PgVectorStore:
    return PgVectorStore(_UnusedSession())


# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #


class TestEmbeddingSchema:
    def test_table_is_not_on_relational_metadata(self):
        assert "embeddings" in VectorBase.metadata.tables
        assert "embeddings" not in Base.metadata.tables

    def test_ddl(self):
        ddl = str(CreateTable(ChunkEmbedding.__table__).compile(dialect=PG))
        assert f"embedding VECTOR({DIM}) NOT NULL" in ddl
        assert "CONSTRAINT uq_embeddings_chunk_id UNIQUE (chunk_id)" in ddl
        assert "REFERENCES content_chunks (id) ON DELETE CASCADE" in ddl
        assert "CONSTRAINT pk_embeddings PRIMARY KEY (id)" in ddl

    def test_hnsw_cosine_index(self):
        (index,) = ChunkEmbedding.__table__.indexes
        ddl = str(CreateIndex(index).compile(dialect=PG))
        assert "USING hnsw (embedding vector_cosine_ops)" in ddl
        assert (
            f"WITH (m = {settings.VECTOR_HNSW_M}, "
            f"ef_construction = {settings.VECTOR_HNSW_EF_CONSTRUCTION})"
        ) in ddl


# --------------------------------------------------------------------------- #
# Vector validation
# --------------------------------------------------------------------------- #


class TestValidateVector:
    def test_accepts_valid_vector_and_converts_to_floats(self):
        assert validate_vector([1, 0, 2], 3) == [1.0, 0.0, 2.0]

    @pytest.mark.parametrize(
        "vector, message",
        [
            ([1.0, 2.0], "expected 3"),
            ([1.0, 2.0, 3.0, 4.0], "expected 3"),
            ([1.0, float("nan"), 2.0], "NaN"),
            ([1.0, float("inf"), 2.0], "NaN or infinite"),
            ([0.0, 0.0, 0.0], "zero vector"),
            (["a", "b", "c"], "sequence of numbers"),
            (None, "sequence of numbers"),
        ],
    )
    def test_rejects_invalid_vectors(self, vector, message):
        with pytest.raises(VectorStoreError, match=message):
            validate_vector(vector, 3)


# --------------------------------------------------------------------------- #
# SQL builders
# --------------------------------------------------------------------------- #


class TestUpsertStatement:
    def test_on_conflict_updates_vector_and_model(self):
        sql = _sql(
            build_upsert_statement(
                [{"id": uuid.uuid4(), "chunk_id": uuid.uuid4(),
                  "embedding": _vec(), "model_name": "m"}]
            )
        )
        assert "INSERT INTO embeddings" in sql
        assert "ON CONFLICT (chunk_id) DO UPDATE SET" in sql
        assert "embedding = excluded.embedding" in sql
        assert "model_name = excluded.model_name" in sql
        assert "updated_at = now()" in sql
        assert "RETURNING embeddings.id, embeddings.chunk_id" in sql


class TestSimilarityQuery:
    def test_always_filters_by_user_and_orders_by_cosine_distance(self):
        user_id = uuid.uuid4()
        stmt = build_similarity_query(_vec(), user_id=user_id, top_k=7)
        sql = _sql(stmt)
        assert "WHERE documents.user_id = %(user_id_1)s" in sql
        assert "ORDER BY embeddings.embedding <=> %(embedding_1)s" in sql
        assert "LIMIT %(param_2)s" in sql
        params = stmt.compile(dialect=PG).params
        assert params["user_id_1"] == user_id
        assert params["param_2"] == 7
        # No optional filters unless requested
        assert "topic_content_mappings" not in sql
        assert "document_type IN" not in sql

    def test_topic_filter_uses_exists_on_mappings(self):
        topics = [uuid.uuid4(), uuid.uuid4()]
        stmt = build_similarity_query(
            _vec(), user_id=uuid.uuid4(), top_k=5, topic_filter=topics
        )
        sql = _sql(stmt)
        assert "EXISTS (SELECT * \nFROM topic_content_mappings" in sql
        assert "topic_content_mappings.chunk_id = content_chunks.id" in sql
        assert "topic_content_mappings.topic_id IN" in sql
        params = stmt.compile(dialect=PG).params
        assert params["topic_id_1"] == topics

    def test_document_and_type_filters(self):
        doc_ids = [uuid.uuid4()]
        stmt = build_similarity_query(
            _vec(),
            user_id=uuid.uuid4(),
            top_k=5,
            document_ids=doc_ids,
            document_types=[DocumentType.NOTES, DocumentType.PAST_PAPER],
        )
        sql = _sql(stmt)
        assert "content_chunks.document_id IN" in sql
        assert "documents.document_type IN" in sql
        params = stmt.compile(dialect=PG).params
        assert params["document_id_1"] == doc_ids
        assert params["document_type_1"] == [DocumentType.NOTES, DocumentType.PAST_PAPER]

    def test_min_score_becomes_distance_bound(self):
        stmt = build_similarity_query(
            _vec(), user_id=uuid.uuid4(), top_k=5, min_score=0.75
        )
        sql = _sql(stmt)
        assert "(embeddings.embedding <=> %(embedding_1)s) <= %(param_2)s" in sql
        assert stmt.compile(dialect=PG).params["param_2"] == pytest.approx(0.25)

    def test_score_is_one_minus_distance(self):
        stmt = build_similarity_query(_vec(), user_id=uuid.uuid4(), top_k=1)
        sql = _sql(stmt)
        assert "%(param_1)s - (embeddings.embedding <=> %(embedding_1)s) AS score" in sql
        assert stmt.compile(dialect=PG).params["param_1"] == 1


# --------------------------------------------------------------------------- #
# PgVectorStore input handling (no database access)
# --------------------------------------------------------------------------- #


class TestPgVectorStoreValidation:
    def test_is_an_ivectorstore(self, store):
        assert isinstance(store, IVectorStore)
        assert store.dimension == DIM

    def test_rejects_dimension_mismatch_with_column(self):
        with pytest.raises(VectorStoreError, match="does not match"):
            PgVectorStore(_UnusedSession(), dimension=DIM + 1)

    async def test_upsert_empty_is_noop(self, store):
        assert await store.upsert([], model_name="m") == 0

    async def test_upsert_requires_model_name(self, store):
        with pytest.raises(VectorStoreError, match="model_name"):
            await store.upsert([VectorRecord(uuid.uuid4(), _vec())], model_name=" ")

    async def test_upsert_rejects_duplicate_chunk_ids(self, store):
        chunk_id = uuid.uuid4()
        records = [VectorRecord(chunk_id, _vec()), VectorRecord(chunk_id, _vec(0.1))]
        with pytest.raises(VectorStoreError, match="Duplicate"):
            await store.upsert(records, model_name="m")

    async def test_upsert_rejects_wrong_dimension(self, store):
        with pytest.raises(VectorStoreError, match="dimensions"):
            await store.upsert(
                [VectorRecord(uuid.uuid4(), [1.0, 2.0])], model_name="m"
            )

    async def test_delete_empty_is_noop(self, store):
        assert await store.delete([]) == 0

    @pytest.mark.parametrize("top_k", [0, -1, MAX_TOP_K + 1, True, 2.5])
    async def test_search_rejects_bad_top_k(self, store, top_k):
        with pytest.raises(VectorStoreError, match="top_k"):
            await store.similarity_search(_vec(), user_id=uuid.uuid4(), top_k=top_k)

    @pytest.mark.parametrize("min_score", [-1.5, 1.01])
    async def test_search_rejects_bad_min_score(self, store, min_score):
        with pytest.raises(VectorStoreError, match="min_score"):
            await store.similarity_search(
                _vec(), user_id=uuid.uuid4(), min_score=min_score
            )

    async def test_search_rejects_bad_query_vector(self, store):
        with pytest.raises(VectorStoreError, match="zero vector"):
            await store.similarity_search([0.0] * DIM, user_id=uuid.uuid4())

    @pytest.mark.parametrize("field", ["topic_filter", "document_ids", "document_types"])
    async def test_empty_filter_returns_nothing_without_query(self, store, field):
        results = await store.similarity_search(
            _vec(), user_id=uuid.uuid4(), **{field: []}
        )
        assert results == []


class TestGetVectorStore:
    def test_pgvector(self, monkeypatch):
        monkeypatch.setattr(settings, "VECTOR_DB_TYPE", "pgvector")
        assert isinstance(get_vector_store(_UnusedSession()), PgVectorStore)

    def test_unsupported_backend(self, monkeypatch):
        monkeypatch.setattr(settings, "VECTOR_DB_TYPE", "weaviate")
        with pytest.raises(VectorStoreError, match="Unsupported"):
            get_vector_store(_UnusedSession())


# --------------------------------------------------------------------------- #
# Task 6.5: PgVectorStore operations against a recording fake session
# --------------------------------------------------------------------------- #


class _Result:
    def __init__(self, rows=(), rowcount=None):
        self._rows = list(rows)
        self.rowcount = rowcount

    def all(self):
        return list(self._rows)

    def mappings(self):
        return self


class _RecordingSession:
    """Records executed statements and returns scripted results in order.

    Statements without a scripted result get an empty result. ``commit``
    is not defined, so any attempt to commit fails the test.
    """

    def __init__(self, *results):
        self.results = list(results)
        self.statements = []
        self.flushes = 0

    async def execute(self, stmt):
        self.statements.append(stmt)
        return self.results.pop(0) if self.results else _Result()

    async def flush(self):
        self.flushes += 1


class TestPgVectorStoreOperations:
    async def test_upsert_writes_rows_and_links_chunks(self):
        chunk_ids = [uuid.uuid4(), uuid.uuid4()]
        existing_id = uuid.uuid4()  # returned on conflict for chunk 0
        new_id = uuid.uuid4()
        session = _RecordingSession(
            _Result([(existing_id, chunk_ids[0]), (new_id, chunk_ids[1])])
        )
        store = PgVectorStore(session)

        written = await store.upsert(
            [VectorRecord(chunk_ids[0], _vec(0.1)), VectorRecord(chunk_ids[1], [1] * DIM)],
            model_name="  all-MiniLM-L6-v2 ",
        )

        assert written == 2
        insert, *updates = session.statements
        assert "ON CONFLICT (chunk_id) DO UPDATE" in _sql(insert)
        params = insert.compile(dialect=PG).params
        rows = [
            {k.rsplit("_m", 1)[0]: v for k, v in params.items() if k.endswith(f"_m{i}")}
            for i in range(2)
        ]
        assert [r["chunk_id"] for r in rows] == chunk_ids
        assert all(r["model_name"] == "all-MiniLM-L6-v2" for r in rows)
        assert rows[1]["embedding"] == [1.0] * DIM
        assert all(isinstance(v, float) for v in rows[1]["embedding"])

        # content_chunks.embedding_id is set to the id the database returned.
        assert len(updates) == 2
        for stmt, (emb_id, chunk_id) in zip(
            updates, [(existing_id, chunk_ids[0]), (new_id, chunk_ids[1])]
        ):
            assert _sql(stmt).startswith("UPDATE content_chunks SET embedding_id")
            p = stmt.compile(dialect=PG).params
            assert p["embedding_id"] == str(emb_id)
            assert p["id_1"] == chunk_id
        assert session.flushes == 1

    async def test_upsert_validates_all_vectors_before_writing(self):
        session = _RecordingSession()
        store = PgVectorStore(session)
        records = [
            VectorRecord(uuid.uuid4(), _vec()),
            VectorRecord(uuid.uuid4(), [float("nan")] * DIM),
        ]
        with pytest.raises(VectorStoreError, match="NaN"):
            await store.upsert(records, model_name="m")
        assert session.statements == []

    async def test_delete_removes_embeddings_and_clears_links(self):
        ids = [uuid.uuid4(), uuid.uuid4()]
        session = _RecordingSession(_Result(rowcount=2))
        store = PgVectorStore(session)

        assert await store.delete([ids[0], ids[1], ids[0]]) == 2

        delete_stmt, update_stmt = session.statements
        assert _sql(delete_stmt).startswith("DELETE FROM embeddings WHERE embeddings.chunk_id IN")
        assert delete_stmt.compile(dialect=PG).params["chunk_id_1"] == ids  # de-duplicated
        assert "SET embedding_id=%(embedding_id)s" in _sql(update_stmt)
        assert update_stmt.compile(dialect=PG).params["embedding_id"] is None
        assert session.flushes == 1

    async def test_delete_by_document_scopes_to_document_chunks(self):
        doc_id = uuid.uuid4()
        session = _RecordingSession(_Result(rowcount=None))
        store = PgVectorStore(session)

        assert await store.delete_by_document(doc_id) == 0  # rowcount None -> 0

        delete_stmt, update_stmt = session.statements
        sql = _sql(delete_stmt)
        assert "DELETE FROM embeddings WHERE embeddings.chunk_id IN (SELECT content_chunks.id" in sql
        assert "content_chunks.document_id = %(document_id_1)s" in sql
        assert delete_stmt.compile(dialect=PG).params["document_id_1"] == doc_id
        assert update_stmt.compile(dialect=PG).params["document_id_1"] == doc_id

    async def test_similarity_search_maps_rows_and_sets_ef_search(self):
        user_id = uuid.uuid4()
        row = {
            "chunk_id": uuid.uuid4(),
            "document_id": uuid.uuid4(),
            "chunk_index": 3,
            "content": "Mitochondria produce ATP.",
            "token_count": 5,
            "metadata": None,
            "document_type": DocumentType.NOTES,
            "file_name": "bio.pdf",
            "score": 0.875,
        }
        session = _RecordingSession(_Result(), _Result([row]))
        store = PgVectorStore(session, ef_search=40)

        results = await store.similarity_search(_vec(), user_id=user_id, top_k=64)

        set_config, query = session.statements
        assert "set_config" in _sql(set_config)
        cfg = list(set_config.compile(dialect=PG).params.values())
        # Transaction-local setting of max(ef_search, top_k).
        assert cfg == ["hnsw.ef_search", "64", True]
        q = query.compile(dialect=PG).params
        assert q["user_id_1"] == user_id and q["param_2"] == 64

        (result,) = results
        assert result.chunk_id == row["chunk_id"]
        assert result.chunk_index == 3
        assert result.score == 0.875 and isinstance(result.score, float)
        assert result.metadata == {}
        assert result.file_name == "bio.pdf"
        assert result.document_type == DocumentType.NOTES

    def test_rejects_bad_ef_search(self):
        with pytest.raises(VectorStoreError, match="ef_search"):
            PgVectorStore(_UnusedSession(), ef_search=0)

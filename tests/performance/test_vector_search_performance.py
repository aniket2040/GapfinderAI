"""Vector search and upsert performance on PostgreSQL + pgvector (task 27.4, Req 10.8).

Each test runs in one outer transaction that is rolled back, so the rows (and
the tables or extension, if they had to be created) are discarded and the
development database is left as it was. Whether the HNSW index is present
(migration 0006 may not be applied yet) does not matter: the checks hold for
an exact scan as well as for an index scan. Skipped when the database is
unreachable or the pgvector extension is not installed on the server.
"""

from __future__ import annotations

import math
import random
import uuid

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from backend.core.config import settings
from backend.database.base import Base
from backend.infrastructure.vector_store import PgVectorStore, VectorRecord
from backend.models import ContentChunk, Document, User
from backend.models.document import DocumentType
from backend.models.embedding import ChunkEmbedding, VectorBase
from tests.performance.helpers import record_statements, stopwatch

pytestmark = pytest.mark.requires_db

DIM = settings.EMBEDDING_DIMENSION
CHUNKS = 200


def _random_unit_vector(rng: random.Random) -> list[float]:
    v = [rng.gauss(0.0, 1.0) for _ in range(DIM)]
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v]


@pytest.fixture
async def session():
    engine = create_async_engine(settings.DATABASE_URL)
    async with engine.connect() as conn:
        trans = await conn.begin()
        available = (
            await conn.execute(
                text("SELECT 1 FROM pg_available_extensions WHERE name = 'vector'")
            )
        ).scalar()
        if not available:
            await trans.rollback()
            await engine.dispose()
            pytest.skip("pgvector extension not available on the server")
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(VectorBase.metadata.create_all)
        db = AsyncSession(bind=conn, expire_on_commit=False)
        try:
            yield db
        finally:
            await db.close()
            await trans.rollback()
    await engine.dispose()


async def _seed_chunks(db: AsyncSession, count: int = CHUNKS):
    """One user with one document of ``count`` chunks (no embeddings yet)."""
    user = User(id=uuid.uuid4(), email=f"{uuid.uuid4().hex}@t.io",
                password_hash="x", full_name="Perf")
    db.add(user)
    await db.flush()
    doc = Document(id=uuid.uuid4(), user_id=user.id, file_name="perf.pdf",
                   file_path=f"perf-{uuid.uuid4().hex}", file_size=1,
                   mime_type="application/pdf", document_type=DocumentType.NOTES)
    db.add(doc)
    await db.flush()
    chunks = [
        ContentChunk(id=uuid.uuid4(), document_id=doc.id, chunk_index=i,
                     content=f"chunk {i}", content_hash=f"{i:064d}", token_count=2)
        for i in range(count)
    ]
    db.add_all(chunks)
    await db.flush()
    return user, chunks


async def _seed_embeddings(db: AsyncSession, count: int = CHUNKS):
    user, chunks = await _seed_chunks(db, count)
    rng = random.Random(2024)
    vectors = [_random_unit_vector(rng) for _ in chunks]
    store = PgVectorStore(db)
    await store.upsert(
        [VectorRecord(c.id, v) for c, v in zip(chunks, vectors)], model_name="perf")
    return user, chunks, vectors, store


async def test_search_finds_the_exact_match_within_a_loose_time_bound(session):
    user, chunks, vectors, store = await _seed_embeddings(session)

    with stopwatch() as elapsed:
        for target in range(0, CHUNKS, 20):  # 10 searches
            results = await store.similarity_search(vectors[target], user_id=user.id, top_k=5)
            assert results[0].chunk_id == chunks[target].id
            assert results[0].score == pytest.approx(1.0, abs=1e-4)

    assert elapsed["seconds"] < 30  # normally well under a second for all ten


async def test_search_sends_a_fixed_number_of_statements(session):
    user, chunks, vectors, store = await _seed_embeddings(session)
    other_doc_ids = [chunks[0].document_id]

    counts = []
    for kwargs in ({}, {"top_k": 50}, {"document_ids": other_doc_ids}, {"min_score": 0.0}):
        with record_statements(session.bind.sync_engine) as log:
            results = await store.similarity_search(vectors[3], user_id=user.id, **kwargs)
        counts.append(len(log))
        assert results  # not an empty, trivially cheap query

    # set the ef_search value for the transaction, then one SELECT
    assert counts == [2, 2, 2, 2]


async def test_search_returns_at_most_top_k_ordered_by_score(session):
    user, chunks, vectors, store = await _seed_embeddings(session)

    for top_k in (1, 10, 100):
        results = await store.similarity_search(vectors[0], user_id=user.id, top_k=top_k)
        # An index scan can return fewer than top_k when other users' vectors
        # already stored in the database crowd the candidate list.
        assert 1 <= len(results) <= top_k
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)


async def test_search_is_limited_to_the_users_own_chunks(session):
    user, chunks, vectors, store = await _seed_embeddings(session, 30)
    stranger = uuid.uuid4()

    assert await store.similarity_search(vectors[0], user_id=stranger, top_k=10) == []


async def test_upsert_writes_one_insert_per_batch(session):
    user, chunks = await _seed_chunks(session, 120)
    rng = random.Random(7)
    records = [VectorRecord(c.id, _random_unit_vector(rng)) for c in chunks]
    store = PgVectorStore(session, upsert_batch_size=50)

    with record_statements(session.bind.sync_engine) as log:
        with stopwatch() as elapsed:
            written = await store.upsert(records, model_name="perf")

    assert written == 120
    assert len(log.starting_with("INSERT INTO embeddings")) == 3  # ceil(120 / 50)
    assert elapsed["seconds"] < 60
    stored = (await session.execute(select(func.count()).select_from(ChunkEmbedding))).scalar()
    assert stored >= 120


async def test_re_embedding_keeps_one_row_per_chunk(session):
    user, chunks, vectors, store = await _seed_embeddings(session, 40)
    rng = random.Random(99)

    await store.upsert(
        [VectorRecord(c.id, _random_unit_vector(rng)) for c in chunks], model_name="perf-2")

    ids = [c.id for c in chunks]
    rows = (await session.execute(
        select(func.count()).select_from(ChunkEmbedding).where(ChunkEmbedding.chunk_id.in_(ids))
    )).scalar()
    assert rows == len(chunks)

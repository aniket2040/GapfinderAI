"""PgVectorStore against a live PostgreSQL with the pgvector extension.

Each test runs inside one outer transaction that is rolled back, so the
tables, extension and rows it creates are discarded. Skipped when the
database is unreachable or the pgvector extension is not available on the
server.
"""

import uuid

import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from backend.core.config import settings
from backend.database.base import Base
from backend.infrastructure.vector_store import PgVectorStore, VectorRecord
from backend.models import ContentChunk, Document, Topic, TopicContentMapping, User
from backend.models.document import DocumentType
from backend.models.embedding import ChunkEmbedding, VectorBase
from backend.models.topic import MappingMethod

pytestmark = pytest.mark.requires_db

DIM = settings.EMBEDDING_DIMENSION


def _axis(i: int, weight: float = 1.0) -> list[float]:
    """Vector pointing mostly along axis ``i``."""
    v = [0.0] * DIM
    v[i] = weight
    v[(i + 1) % DIM] = 0.1
    return v


@pytest.fixture
async def session():
    engine = create_async_engine(settings.DATABASE_URL)
    async with engine.connect() as conn:
        # Begin the outer transaction first: any statement on an AsyncConnection
        # autobegins one, after which conn.begin() raises InvalidRequestError.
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


async def _seed(db: AsyncSession):
    users = [
        User(id=uuid.uuid4(), email=f"{uuid.uuid4().hex}@t.io",
             password_hash="x", full_name=name)
        for name in ("A", "B")
    ]
    db.add_all(users)
    await db.flush()
    notes = Document(id=uuid.uuid4(), user_id=users[0].id, file_name="notes.pdf",
                     file_path="k1", file_size=1, mime_type="application/pdf",
                     document_type=DocumentType.NOTES)
    paper = Document(id=uuid.uuid4(), user_id=users[0].id, file_name="paper.pdf",
                     file_path="k2", file_size=1, mime_type="application/pdf",
                     document_type=DocumentType.PAST_PAPER)
    other = Document(id=uuid.uuid4(), user_id=users[1].id, file_name="b.pdf",
                     file_path="k3", file_size=1, mime_type="application/pdf",
                     document_type=DocumentType.NOTES)
    db.add_all([notes, paper, other])
    await db.flush()
    chunks = []
    for doc, idx in ((notes, 0), (notes, 1), (paper, 0), (other, 0)):
        chunk = ContentChunk(id=uuid.uuid4(), document_id=doc.id, chunk_index=idx,
                             content=f"{doc.file_name}-{idx}", content_hash="h" * 64,
                             token_count=3)
        chunks.append(chunk)
    db.add_all(chunks)
    topic = Topic(id=uuid.uuid4(), user_id=users[0].id, name="T")
    db.add(topic)
    await db.flush()
    db.add(TopicContentMapping(topic_id=topic.id, chunk_id=chunks[1].id,
                               confidence_score=0.9,
                               mapping_method=MappingMethod.SEMANTIC))
    await db.flush()
    return users, (notes, paper, other), chunks, topic


async def test_upsert_search_update_delete(session):
    users, (notes, paper, other), chunks, topic = await _seed(session)
    store = PgVectorStore(session)

    written = await store.upsert(
        [VectorRecord(c.id, _axis(i)) for i, c in enumerate(chunks)],
        model_name="test-model",
    )
    assert written == 4
    embedding_ids = dict(
        (await session.execute(select(ContentChunk.id, ContentChunk.embedding_id))).all()
    )
    assert all(embedding_ids[c.id] for c in chunks)

    # Only user A's chunks; exact match first with score ~1
    results = await store.similarity_search(_axis(0), user_id=users[0].id, top_k=10)
    assert [r.chunk_id for r in results][0] == chunks[0].id
    assert results[0].score == pytest.approx(1.0, abs=1e-5)
    assert {r.chunk_id for r in results} == {c.id for c in chunks[:3]}
    assert all(a.score >= b.score for a, b in zip(results, results[1:]))

    # User B never sees user A's chunks even with an identical vector
    results = await store.similarity_search(_axis(0), user_id=users[1].id, top_k=10)
    assert [r.chunk_id for r in results] == [chunks[3].id]

    # Topic, document and type filters
    by_topic = await store.similarity_search(
        _axis(0), user_id=users[0].id, topic_filter=[topic.id])
    assert [r.chunk_id for r in by_topic] == [chunks[1].id]
    by_doc = await store.similarity_search(
        _axis(0), user_id=users[0].id, document_ids=[paper.id])
    assert [r.chunk_id for r in by_doc] == [chunks[2].id]
    by_type = await store.similarity_search(
        _axis(0), user_id=users[0].id, document_types=[DocumentType.NOTES])
    assert {r.chunk_id for r in by_type} == {chunks[0].id, chunks[1].id}
    strict = await store.similarity_search(
        _axis(0), user_id=users[0].id, min_score=0.99)
    assert [r.chunk_id for r in strict] == [chunks[0].id]

    # Update: re-embedding keeps one row per chunk and the same embedding_id
    await store.upsert([VectorRecord(chunks[2].id, _axis(0))], model_name="v2")
    rows = (await session.execute(
        select(ChunkEmbedding).where(ChunkEmbedding.chunk_id == chunks[2].id)
    )).scalars().all()
    assert len(rows) == 1 and rows[0].model_name == "v2"
    assert str(rows[0].id) == embedding_ids[chunks[2].id]

    # Delete
    assert await store.delete([chunks[0].id]) == 1
    assert await store.delete_by_document(paper.id) == 1
    results = await store.similarity_search(_axis(0), user_id=users[0].id, top_k=10)
    assert [r.chunk_id for r in results] == [chunks[1].id]
    cleared = (await session.execute(
        select(ContentChunk.embedding_id).where(ContentChunk.id == chunks[0].id)
    )).scalar()
    assert cleared is None

"""Unit tests for the document processing pipeline (task 6.4, Req 1.2, 1.6).

Uses an in-memory SQLite database for documents and chunks, a real
``LocalFileStorage`` in a temp directory, the real text extractor and
``RecursiveChunkingStrategy``, and in-memory fakes for the embedding model
and vector store (no network, no pgvector).
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone
from typing import AsyncIterator, Sequence

import pytest
import pytest_asyncio
from sqlalchemy import MetaData, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.pool import StaticPool

from backend.database.base import Base
from backend.infrastructure.embeddings import EmbeddingAPIError, IEmbeddingModel
from backend.infrastructure.file_storage import LocalFileStorage
from backend.infrastructure.text_chunking import (
    ApproximateTokenCounter,
    RecursiveChunkingStrategy,
)
from backend.infrastructure.vector_store import (
    IVectorStore,
    VectorRecord,
    VectorStoreError,
)
from backend.models.document import ContentChunk, Document, DocumentType, UploadStatus
from backend.models.topic import MappingMethod, Topic, TopicContentMapping
from backend.models.user import User, UserRole
from backend.services import document_processing as dp
from backend.services.document_processing import (
    MSG_EMBEDDING,
    MSG_INTERNAL,
    DocumentNotFoundError,
    DocumentProcessingService,
)
from backend.services.processing_jobs import BackgroundProcessingJobDispatcher

DIM = 4
SECRET_DETAIL = "sk-secret-key-123 internal host db01"


@compiles(JSONB, "sqlite")
def _jsonb_as_json_on_sqlite(type_, compiler, **kw):  # pragma: no cover - DDL hook
    return "JSON"


def _sqlite_metadata() -> MetaData:
    metadata = MetaData()
    for name in ("users", "documents", "content_chunks", "topics", "topic_content_mappings"):
        table = Base.metadata.tables[name].to_metadata(metadata)
        table.c.id.server_default = None
        if "metadata" in table.c:
            table.c.metadata.server_default = None
        for index in list(table.indexes):
            if index.dialect_options["postgresql"].get("using") == "gin":
                table.indexes.discard(index)
    return metadata


# --------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------- #
class FakeEmbeddingModel(IEmbeddingModel):
    provider = "fake"
    model_name = "fake-embedding"
    dimension = DIM

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[list[str]] = []

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self.error:
            raise self.error
        return [[float(len(t)), 1.0, 0.0, float(i)] for i, t in enumerate(texts)]

    async def embed_query(self, text: str) -> list[float]:
        return [1.0] * DIM


class FakeVectorStore(IVectorStore):
    """Keeps vectors in a dict; mirrors PgVectorStore's embedding_id update."""

    def __init__(self, session: AsyncSession, fail_upsert: bool = False) -> None:
        self.session = session
        self.fail_upsert = fail_upsert
        self.vectors: dict[uuid.UUID, list[float]] = {}
        self.model_names: set[str] = set()

    async def upsert(self, records: Sequence[VectorRecord], *, model_name: str) -> int:
        if self.fail_upsert:
            raise VectorStoreError(f"dimension mismatch {SECRET_DETAIL}")
        for r in records:
            self.vectors[r.chunk_id] = list(r.embedding)
            chunk = await self.session.get(ContentChunk, r.chunk_id)
            chunk.embedding_id = f"emb-{r.chunk_id}"
        self.model_names.add(model_name)
        return len(records)

    async def delete(self, chunk_ids: Sequence[uuid.UUID]) -> int:
        return sum(self.vectors.pop(c, None) is not None for c in chunk_ids)

    async def delete_by_document(self, document_id: uuid.UUID) -> int:
        ids = (
            await self.session.scalars(
                select(ContentChunk.id).where(ContentChunk.document_id == document_id)
            )
        ).all()
        return await self.delete(ids)

    async def similarity_search(self, *args, **kwargs):  # pragma: no cover
        return []


# --------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------- #
@pytest_asyncio.fixture
async def factory() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as conn:
        await conn.run_sync(_sqlite_metadata().create_all)
    yield async_sessionmaker(
        engine, class_=AsyncSession, expire_on_commit=False, autoflush=False
    )
    await engine.dispose()


@pytest_asyncio.fixture
async def session(factory) -> AsyncIterator[AsyncSession]:
    async with factory() as s:
        yield s


@pytest.fixture
def storage(tmp_path) -> LocalFileStorage:
    return LocalFileStorage(tmp_path / "uploads")


@pytest.fixture
def chunker() -> RecursiveChunkingStrategy:
    return RecursiveChunkingStrategy(
        chunk_size=40, chunk_overlap=8, token_counter=ApproximateTokenCounter()
    )


UPLOADED_AT = datetime(2024, 5, 1, 12, 30, tzinfo=timezone.utc)
NOTES = "\n\n".join(
    f"Section {i}. Photosynthesis converts light energy into chemical energy. "
    f"Chlorophyll absorbs light in the chloroplasts of plant cells number {i}."
    for i in range(8)
)


async def _make_document(
    session: AsyncSession,
    storage: LocalFileStorage,
    content: bytes = NOTES.encode(),
    filename: str = "Biology Notes.txt",
    mime: str = "text/plain",
) -> Document:
    user = User(
        id=uuid.uuid4(),
        email=f"{uuid.uuid4().hex}@example.com",
        password_hash="x",
        full_name="Student",
        role=UserRole.STUDENT,
    )
    stored = await storage.upload(
        content, user_id=user.id, original_filename=filename, content_type=mime
    )
    doc = Document(
        id=uuid.uuid4(),
        user_id=user.id,
        file_name=filename,
        file_path=stored.key,
        file_size=len(content),
        mime_type=mime,
        document_type=DocumentType.NOTES,
        upload_status=UploadStatus.PROCESSING,
        uploaded_at=UPLOADED_AT,
        metadata_={"course": "BIO101"},
    )
    session.add_all([user, doc])
    await session.commit()
    return doc


def _service(session, storage, chunker, model=None, store=None):
    model = model or FakeEmbeddingModel()
    store = store or FakeVectorStore(session)
    return DocumentProcessingService(session, storage, chunker, model, store), model, store


async def _chunks(factory, document_id) -> list[ContentChunk]:
    async with factory() as s:
        return list(
            (
                await s.scalars(
                    select(ContentChunk)
                    .where(ContentChunk.document_id == document_id)
                    .order_by(ContentChunk.chunk_index)
                )
            ).all()
        )


async def _document(factory, document_id) -> Document:
    async with factory() as s:
        return await s.get(Document, document_id)


# --------------------------------------------------------------------- #
# Success path
# --------------------------------------------------------------------- #
async def test_processes_document_into_chunks_and_embeddings(
    factory, session, storage, chunker
):
    doc = await _make_document(session, storage)
    service, model, store = _service(session, storage, chunker)

    result = await service.process_document(doc.id)

    assert result.status == UploadStatus.COMPLETED
    assert result.error_message is None
    chunks = await _chunks(factory, doc.id)
    assert len(chunks) == result.chunk_count > 1
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    # Every chunk was embedded once, in order, and has a stored vector.
    assert model.calls == [[c.content for c in chunks]]
    assert set(store.vectors) == {c.id for c in chunks}
    assert store.model_names == {"fake-embedding"}
    for c in chunks:
        assert c.embedding_id == f"emb-{c.id}"
        assert len(c.content_hash) == 64
        assert 0 < c.token_count <= 40
        assert c.metadata_["document_id"] == str(doc.id)
        assert c.metadata_["document_type"] == "notes"
        assert NOTES[c.metadata_["start_char"] : c.metadata_["end_char"]] == c.content

    saved = await _document(factory, doc.id)
    assert saved.upload_status == UploadStatus.COMPLETED
    assert saved.processing_error is None
    assert saved.processed_at is not None

    async with factory() as check:
        topics = list((await check.scalars(select(Topic).where(Topic.user_id == doc.user_id))).all())
        mappings = list((await check.scalars(select(TopicContentMapping))).all())
    assert len(topics) == 1
    assert topics[0].name == "Biology Notes"
    assert {mapping.chunk_id for mapping in mappings} == {chunk.id for chunk in chunks}
    assert {mapping.topic_id for mapping in mappings} == {topics[0].id}
    assert {mapping.mapping_method for mapping in mappings} == {MappingMethod.KEYWORD}


async def test_preserves_document_metadata(factory, session, storage, chunker):
    """Req 1.6: original filename, upload timestamp and metadata are kept."""
    doc = await _make_document(session, storage, filename="My Syllabus (v2).txt")
    service, *_ = _service(session, storage, chunker)

    await service.process_document(doc.id)

    saved = await _document(factory, doc.id)
    assert saved.file_name == "My Syllabus (v2).txt"
    assert saved.uploaded_at.replace(tzinfo=timezone.utc) == UPLOADED_AT
    assert saved.metadata_ == {"course": "BIO101"}
    assert saved.file_path == doc.file_path


async def test_reprocessing_replaces_old_chunks_and_embeddings(
    factory, session, storage, chunker
):
    doc = await _make_document(session, storage)
    service, _, store = _service(session, storage, chunker)
    await service.process_document(doc.id)
    first = await _chunks(factory, doc.id)

    result = await service.process_document(doc.id)

    second = await _chunks(factory, doc.id)
    assert result.status == UploadStatus.COMPLETED
    assert len(second) == len(first)
    assert {c.id for c in first}.isdisjoint({c.id for c in second})
    assert [c.content for c in second] == [c.content for c in first]
    # No embeddings left behind for the old chunks.
    assert set(store.vectors) == {c.id for c in second}


# --------------------------------------------------------------------- #
# Failure handling
# --------------------------------------------------------------------- #
async def test_embedding_failure_marks_failed_with_safe_message(
    factory, session, storage, chunker
):
    doc = await _make_document(session, storage)
    model = FakeEmbeddingModel(
        EmbeddingAPIError(f"401 invalid key {SECRET_DETAIL}", provider="gemini")
    )
    service, _, store = _service(session, storage, chunker, model=model)

    result = await service.process_document(doc.id)

    assert result.status == UploadStatus.FAILED
    assert result.error_message == MSG_EMBEDDING
    saved = await _document(factory, doc.id)
    assert saved.upload_status == UploadStatus.FAILED
    assert saved.processing_error == MSG_EMBEDDING
    assert SECRET_DETAIL not in saved.processing_error
    assert await _chunks(factory, doc.id) == []
    assert store.vectors == {}


async def test_vector_store_failure_keeps_previous_chunks(
    factory, session, storage, chunker
):
    doc = await _make_document(session, storage)
    service, *_ = _service(session, storage, chunker)
    await service.process_document(doc.id)
    before = await _chunks(factory, doc.id)

    failing, *_ = _service(
        session, storage, chunker, store=FakeVectorStore(session, fail_upsert=True)
    )
    result = await failing.process_document(doc.id)

    assert result.status == UploadStatus.FAILED
    saved = await _document(factory, doc.id)
    assert saved.processing_error == MSG_EMBEDDING
    assert SECRET_DETAIL not in saved.processing_error
    # The replace was rolled back, so the earlier chunks are intact.
    assert [c.id for c in await _chunks(factory, doc.id)] == [c.id for c in before]


async def test_missing_stored_file_marks_failed(factory, session, storage, chunker):
    doc = await _make_document(session, storage)
    await storage.delete(doc.file_path)
    service, model, _ = _service(session, storage, chunker)

    result = await service.process_document(doc.id)

    assert result.status == UploadStatus.FAILED
    saved = await _document(factory, doc.id)
    assert saved.processing_error == dp.MSG_STORAGE
    assert doc.file_path not in saved.processing_error
    assert model.calls == []


async def test_extraction_failure_uses_extractor_message(
    factory, session, storage, chunker
):
    doc = await _make_document(session, storage, content=b"\xff\xfe\x00bad")
    service, *_ = _service(session, storage, chunker)

    result = await service.process_document(doc.id)

    assert result.status == UploadStatus.FAILED
    saved = await _document(factory, doc.id)
    assert saved.processing_error == "Text file must be UTF-8 encoded."


async def test_unexpected_error_gives_generic_message(
    factory, session, storage, chunker
):
    class BrokenChunker(RecursiveChunkingStrategy):
        def chunk(self, text, metadata=None):
            raise RuntimeError(SECRET_DETAIL)

    doc = await _make_document(session, storage)
    service, *_ = _service(session, storage, BrokenChunker())

    result = await service.process_document(doc.id)

    assert result.error_message == MSG_INTERNAL
    saved = await _document(factory, doc.id)
    assert saved.upload_status == UploadStatus.FAILED
    assert saved.processing_error == MSG_INTERNAL


async def test_failed_document_can_be_reprocessed(factory, session, storage, chunker):
    doc = await _make_document(session, storage)
    bad_model = FakeEmbeddingModel(EmbeddingAPIError("down", provider="x"))
    failing, *_ = _service(session, storage, chunker, model=bad_model)
    await failing.process_document(doc.id)

    service, *_ = _service(session, storage, chunker)
    result = await service.process_document(doc.id)

    assert result.status == UploadStatus.COMPLETED
    saved = await _document(factory, doc.id)
    assert saved.upload_status == UploadStatus.COMPLETED
    assert saved.processing_error is None


async def test_unknown_document_raises(session, storage, chunker):
    service, *_ = _service(session, storage, chunker)
    with pytest.raises(DocumentNotFoundError):
        await service.process_document(uuid.uuid4())


# --------------------------------------------------------------------- #
# Wiring into the job dispatcher
# --------------------------------------------------------------------- #
async def test_background_dispatcher_runs_job():
    seen: list[uuid.UUID] = []

    async def runner(document_id):
        await asyncio.sleep(0)
        seen.append(document_id)

    dispatcher = BackgroundProcessingJobDispatcher(runner)
    doc_id = uuid.uuid4()
    job = await dispatcher.dispatch(document_id=doc_id, user_id=uuid.uuid4())
    await dispatcher.wait_all()

    assert job.document_id == doc_id
    assert seen == [doc_id]
    assert dispatcher.pending == []


async def test_background_dispatcher_swallows_runner_errors():
    async def runner(document_id):
        raise RuntimeError("boom")

    dispatcher = BackgroundProcessingJobDispatcher(runner)
    await dispatcher.dispatch(document_id=uuid.uuid4(), user_id=uuid.uuid4())
    await dispatcher.wait_all()
    assert dispatcher.pending == []


async def test_run_document_processing_end_to_end(
    monkeypatch, factory, session, storage, chunker
):
    """The job entry point builds the pipeline from the app factories."""
    doc = await _make_document(session, storage)
    stores: list[FakeVectorStore] = []

    async def get_session():
        return factory()

    def make_store(s):
        stores.append(FakeVectorStore(s))
        return stores[-1]

    from backend.database.base import DatabaseManager
    import backend.infrastructure.file_storage as fs
    import backend.infrastructure.text_chunking as tc
    import backend.infrastructure.vector_store as vs

    monkeypatch.setattr(DatabaseManager, "get_session", get_session)
    monkeypatch.setattr(fs, "get_file_storage", lambda: storage)
    monkeypatch.setattr(tc, "get_chunking_strategy", lambda: chunker)
    monkeypatch.setattr(vs, "get_vector_store", make_store)
    monkeypatch.setattr(dp, "_embedding_model", FakeEmbeddingModel())

    dispatcher = BackgroundProcessingJobDispatcher()
    await dispatcher.dispatch(document_id=doc.id, user_id=doc.user_id)
    await dispatcher.wait_all()

    saved = await _document(factory, doc.id)
    assert saved.upload_status == UploadStatus.COMPLETED
    chunks = await _chunks(factory, doc.id)
    assert chunks and set(stores[0].vectors) == {c.id for c in chunks}


async def test_run_document_processing_misconfigured_marks_failed(
    monkeypatch, factory, session, storage
):
    doc = await _make_document(session, storage)

    async def get_session():
        return factory()

    def bad_store(_s):
        raise VectorStoreError("Unsupported VECTOR_DB_TYPE: 'x'")

    from backend.database.base import DatabaseManager
    import backend.infrastructure.file_storage as fs
    import backend.infrastructure.vector_store as vs

    monkeypatch.setattr(DatabaseManager, "get_session", get_session)
    monkeypatch.setattr(fs, "get_file_storage", lambda: storage)
    monkeypatch.setattr(vs, "get_vector_store", bad_store)
    monkeypatch.setattr(dp, "_embedding_model", FakeEmbeddingModel())

    assert await dp.run_document_processing(doc.id) is None
    saved = await _document(factory, doc.id)
    assert saved.upload_status == UploadStatus.FAILED
    assert saved.processing_error == MSG_INTERNAL

"""Document processing pipeline: extract, chunk, embed, store.

``DocumentProcessingService.process_document`` turns an uploaded document
into retrievable content:

1. download the stored file and extract its text;
2. split the text with the chunking strategy (``RecursiveChunkingStrategy``
   by default);
3. embed every chunk with the embedding model;
4. in one transaction, replace the document's old chunks and embeddings with
   the new ones and set the document status to ``completed``.

Embedding happens before any database write, so a failed run never leaves a
document with a partial set of chunks. Reprocessing a document is
idempotent: old chunks and their embeddings are removed and replaced.

The document's upload metadata (original filename, upload timestamp,
user-supplied ``metadata``) is never modified here (Req 1.6).

On failure the document is marked ``failed`` and ``processing_error`` gets a
message that is safe to show to the user. Internal details (exception text,
provider responses, storage keys) are only logged.

Requirements: 1.2, 1.6.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from backend.core.logging import get_logger
from backend.infrastructure.embeddings import EmbeddingError, IEmbeddingModel
from backend.infrastructure.file_storage import IFileStorage, StorageError
from backend.infrastructure.text_chunking import Chunk, IChunkingStrategy
from backend.infrastructure.text_extraction import (
    TextExtractionError,
    extract_text_from_bytes,
)
from backend.infrastructure.vector_store import (
    IVectorStore,
    VectorRecord,
    VectorStoreError,
)
from backend.models.document import ContentChunk, Document, UploadStatus
from backend.services.topic_bootstrap import ensure_document_topic

logger = get_logger(__name__)

# Messages stored in ``Document.processing_error``; shown to users.
MSG_STORAGE = "The uploaded file could not be read. Please upload it again."
MSG_NO_TEXT = "No text could be found in this document."
MSG_EMBEDDING = (
    "The document could not be indexed for search. Please try again later."
)
MSG_INTERNAL = "Processing failed due to an internal error. Please try again later."


class DocumentNotFoundError(Exception):
    """The document to process does not exist."""


class ProcessingFailure(Exception):
    """A pipeline step failed. ``user_message`` is safe to show to clients."""

    def __init__(self, user_message: str) -> None:
        super().__init__(user_message)
        self.user_message = user_message


@dataclass(frozen=True)
class ProcessingResult:
    document_id: uuid.UUID
    status: UploadStatus
    chunk_count: int = 0
    error_message: Optional[str] = None


class DocumentProcessingService:
    def __init__(
        self,
        session: AsyncSession,
        storage: IFileStorage,
        chunker: IChunkingStrategy,
        embedding_model: IEmbeddingModel,
        vector_store: IVectorStore,
    ) -> None:
        self._session = session
        self._storage = storage
        self._chunker = chunker
        self._embedding_model = embedding_model
        self._vector_store = vector_store

    async def process_document(self, document_id: uuid.UUID) -> ProcessingResult:
        """Run the pipeline for one document and return the outcome.

        Pipeline failures do not raise: the document is marked ``failed``
        and the result carries the user-facing message.

        Raises:
            DocumentNotFoundError: no document has ``document_id``.
        """
        document = await self._session.get(Document, document_id)
        if document is None:
            raise DocumentNotFoundError(str(document_id))

        if document.upload_status != UploadStatus.PROCESSING:
            # Reprocessing: show the document as in progress again.
            document.upload_status = UploadStatus.PROCESSING
            document.processing_error = None
            await self._session.commit()

        try:
            chunks, vectors = await self._prepare(document)
            await self._store(document, chunks, vectors)
        except ProcessingFailure as failure:
            return await self._mark_failed(document_id, failure.user_message)
        except Exception:
            logger.exception("Unexpected error processing document %s", document_id)
            return await self._mark_failed(document_id, MSG_INTERNAL)

        logger.info(
            "Processed document %s into %d chunks", document_id, len(chunks)
        )
        return ProcessingResult(
            document_id=document_id,
            status=UploadStatus.COMPLETED,
            chunk_count=len(chunks),
        )

    # Steps -------------------------------------------------------------

    async def _prepare(
        self, document: Document
    ) -> tuple[list[Chunk], list[list[float]]]:
        """Extract, chunk and embed. No database writes."""
        try:
            data = await self._storage.download(document.file_path)
        except (StorageError, OSError):
            logger.exception("Could not read stored file for document %s", document.id)
            raise ProcessingFailure(MSG_STORAGE) from None

        try:
            text = extract_text_from_bytes(
                data, filename=document.file_name, content_type=document.mime_type
            )
        except TextExtractionError as exc:
            logger.info(
                "Text extraction failed for document %s: %s", document.id, exc.code
            )
            # Extraction messages are written for end users.
            raise ProcessingFailure(exc.message) from None

        chunks = self._chunker.chunk(
            text,
            metadata={
                "document_id": str(document.id),
                "document_type": document.document_type.value,
                "file_name": document.file_name,
            },
        )
        if not chunks:
            raise ProcessingFailure(MSG_NO_TEXT)

        try:
            vectors = await self._embedding_model.embed_documents(
                [chunk.content for chunk in chunks]
            )
        except EmbeddingError:
            logger.exception("Embedding failed for document %s", document.id)
            raise ProcessingFailure(MSG_EMBEDDING) from None
        if len(vectors) != len(chunks):
            logger.error(
                "Embedding model returned %d vectors for %d chunks (document %s)",
                len(vectors),
                len(chunks),
                document.id,
            )
            raise ProcessingFailure(MSG_EMBEDDING)
        return chunks, vectors

    async def _store(
        self,
        document: Document,
        chunks: list[Chunk],
        vectors: list[list[float]],
    ) -> None:
        """Replace the document's chunks and embeddings in one transaction."""
        session = self._session
        await self._vector_store.delete_by_document(document.id)
        await session.execute(
            delete(ContentChunk).where(ContentChunk.document_id == document.id)
        )

        rows = [
            ContentChunk(
                id=uuid.uuid4(),
                document_id=document.id,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                content_hash=chunk.content_hash,
                token_count=chunk.token_count,
                metadata_={
                    **chunk.metadata,
                    "start_char": chunk.start_char,
                    "end_char": chunk.end_char,
                },
            )
            for chunk in chunks
        ]
        session.add_all(rows)
        await session.flush()
        await ensure_document_topic(session, document, rows)

        try:
            await self._vector_store.upsert(
                [
                    VectorRecord(chunk_id=row.id, embedding=vector)
                    for row, vector in zip(rows, vectors)
                ],
                model_name=self._embedding_model.model_name,
            )
        except VectorStoreError:
            logger.exception("Vector store rejected embeddings for %s", document.id)
            await session.rollback()
            raise ProcessingFailure(MSG_EMBEDDING) from None

        document.upload_status = UploadStatus.COMPLETED
        document.processing_error = None
        document.processed_at = datetime.now(timezone.utc)
        try:
            await session.commit()
        except Exception:
            await session.rollback()
            raise

    async def _mark_failed(
        self, document_id: uuid.UUID, message: str
    ) -> ProcessingResult:
        try:
            await self._session.rollback()
            document = await self._session.get(Document, document_id)
            if document is not None:
                document.upload_status = UploadStatus.FAILED
                document.processing_error = message
                await self._session.commit()
        except Exception:
            logger.exception("Could not mark document %s as failed", document_id)
        return ProcessingResult(
            document_id=document_id,
            status=UploadStatus.FAILED,
            error_message=message,
        )


# --------------------------------------------------------------------------- #
# Background job entry point
# --------------------------------------------------------------------------- #

_embedding_model: Optional[IEmbeddingModel] = None


def _default_embedding_model() -> IEmbeddingModel:
    # Cached: local models are expensive to load.
    global _embedding_model
    if _embedding_model is None:
        from backend.infrastructure.embeddings import get_embedding_model

        _embedding_model = get_embedding_model()
    return _embedding_model


async def run_document_processing(document_id: uuid.UUID) -> Optional[ProcessingResult]:
    """Process one document with the configured collaborators.

    Opens its own database session; used by the background job dispatcher.
    Never raises: errors are logged and, where possible, recorded on the
    document.
    """
    from backend.database.base import DatabaseManager
    from backend.infrastructure.file_storage import get_file_storage
    from backend.infrastructure.text_chunking import get_chunking_strategy
    from backend.infrastructure.vector_store import get_vector_store

    session = await DatabaseManager.get_session()
    try:
        try:
            service = DocumentProcessingService(
                session,
                get_file_storage(),
                get_chunking_strategy(),
                _default_embedding_model(),
                get_vector_store(session),
            )
        except Exception:
            logger.exception("Processing pipeline is misconfigured")
            await _record_failure(session, document_id, MSG_INTERNAL)
            return None
        return await service.process_document(document_id)
    except DocumentNotFoundError:
        logger.warning("Document %s no longer exists; skipping processing", document_id)
        return None
    except Exception:
        logger.exception("Processing job for document %s crashed", document_id)
        return None
    finally:
        await session.close()


async def _record_failure(
    session: AsyncSession, document_id: uuid.UUID, message: str
) -> None:
    try:
        document = await session.get(Document, document_id)
        if document is not None:
            document.upload_status = UploadStatus.FAILED
            document.processing_error = message
            await session.commit()
    except Exception:
        await session.rollback()
        logger.exception("Could not mark document %s as failed", document_id)

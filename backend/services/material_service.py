"""Material upload service.

``MaterialService.upload_document`` runs the upload flow:

1. validate the file (format, size, content) with ``validate_upload``;
2. store the bytes through ``IFileStorage``;
3. create a ``Document`` row with status ``processing``, keeping the original
   filename and upload timestamp (Req 1.6);
4. queue a processing job through ``IProcessingJobDispatcher``.

If the database write fails, the stored object is deleted so storage does
not collect orphans. Failures are raised as ``MaterialUploadError``
subclasses whose messages are safe to show to clients; internal details are
only logged.

Requirements: 1.1-1.6.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

from fastapi import Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.core.logging import get_logger
from backend.database.base import get_db_session
from backend.infrastructure.file_storage import (
    IFileStorage,
    StorageError,
    get_file_storage,
)
from backend.core.sanitization import sanitize_filename
from backend.infrastructure.file_validation import (
    UploadLike,
    ValidationResult,
    validate_upload,
)
from backend.models.document import Document, DocumentType, UploadStatus
from backend.services.processing_jobs import (
    IProcessingJobDispatcher,
    ProcessingDispatchError,
    get_processing_job_dispatcher,
)

logger = get_logger(__name__)


class MaterialUploadError(Exception):
    """Base class for upload failures. ``str(exc)`` is safe for clients."""


class InvalidUploadError(MaterialUploadError):
    """The file failed validation."""

    def __init__(self, result: ValidationResult) -> None:
        super().__init__(result.error_message or "Invalid file.")
        self.result = result


class StorageUnavailableError(MaterialUploadError):
    """The file could not be written to storage."""


class DocumentPersistenceError(MaterialUploadError):
    """The document record could not be saved."""


class ProcessingQueueError(MaterialUploadError):
    """The document was saved but processing could not be queued."""

    def __init__(self, message: str, document_id: uuid.UUID) -> None:
        super().__init__(message)
        self.document_id = document_id


@dataclass(frozen=True)
class DocumentUploadResult:
    document_id: uuid.UUID
    processing_job_id: str
    status: UploadStatus
    file_name: str
    file_size: int
    mime_type: str
    document_type: DocumentType
    uploaded_at: datetime


class MaterialService:
    def __init__(
        self,
        session: AsyncSession,
        storage: IFileStorage,
        dispatcher: IProcessingJobDispatcher,
    ) -> None:
        self._session = session
        self._storage = storage
        self._dispatcher = dispatcher

    async def upload_document(
        self,
        *,
        user_id: uuid.UUID,
        file: UploadLike,
        document_type: DocumentType,
        metadata: Optional[dict[str, Any]] = None,
    ) -> DocumentUploadResult:
        """Validate, store and record an uploaded file, then queue processing.

        Raises:
            InvalidUploadError: the file is unsupported, too large or malformed.
            StorageUnavailableError: storage rejected the write.
            DocumentPersistenceError: the database write failed (the stored
                file has been removed).
            ProcessingQueueError: the job could not be queued; the document
                is kept and marked ``failed``.
        """
        validation = validate_upload(file)
        if not validation.is_valid:
            logger.info(
                "Rejected upload from user %s: %s", user_id, validation.error_code
            )
            raise InvalidUploadError(validation)

        try:
            stored = await self._storage.upload(
                file.file,
                user_id=user_id,
                original_filename=file.filename,
                content_type=validation.mime_type,
            )
        except (StorageError, OSError):
            logger.exception("Storage write failed for upload by user %s", user_id)
            raise StorageUnavailableError(
                "File storage is temporarily unavailable. Please try again later."
            ) from None

        document = Document(
            id=uuid.uuid4(),
            user_id=user_id,
            # HTML-escaped copy (XSS); storage keeps the raw name as metadata.
            file_name=sanitize_filename(stored.original_filename),
            file_path=stored.key,
            file_size=validation.file_size,
            mime_type=validation.mime_type,
            document_type=document_type,
            upload_status=UploadStatus.PROCESSING,
            uploaded_at=stored.uploaded_at,
            metadata_=dict(metadata or {}),
        )
        self._session.add(document)
        try:
            # Commit now so the processing job can see the row.
            await self._session.commit()
        except Exception:
            logger.exception("Failed to save document record for key %s", stored.key)
            await self._session.rollback()
            await self._delete_quietly(stored.key)
            raise DocumentPersistenceError(
                "The document could not be saved. Please try again."
            ) from None

        try:
            job = await self._dispatcher.dispatch(
                document_id=document.id, user_id=user_id
            )
        except ProcessingDispatchError:
            logger.exception("Could not queue processing for document %s", document.id)
            document.upload_status = UploadStatus.FAILED
            document.processing_error = "Processing could not be queued."
            await self._session.commit()
            raise ProcessingQueueError(
                "The document was saved but processing could not be started. "
                "Please try again later.",
                document_id=document.id,
            ) from None

        logger.info(
            "User %s uploaded document %s (%s, %d bytes), job %s",
            user_id,
            document.id,
            document_type.value,
            document.file_size,
            job.job_id,
        )
        return DocumentUploadResult(
            document_id=document.id,
            processing_job_id=job.job_id,
            status=document.upload_status,
            file_name=document.file_name,
            file_size=document.file_size,
            mime_type=document.mime_type,
            document_type=document.document_type,
            uploaded_at=document.uploaded_at,
        )

    async def list_documents(
        self, *, user_id: uuid.UUID, limit: int = 100, offset: int = 0
    ) -> list[Document]:
        """The user's documents, newest upload first (``limit`` rows after ``offset``)."""
        result = await self._session.execute(
            select(Document)
            .where(Document.user_id == user_id)
            .order_by(Document.uploaded_at.desc(), Document.id.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(result.scalars().all())

    async def _delete_quietly(self, key: str) -> None:
        try:
            await self._storage.delete(key)
        except Exception:
            logger.exception("Could not remove orphaned stored file %s", key)


async def get_material_service(
    session: AsyncSession = Depends(get_db_session),
    storage: IFileStorage = Depends(get_file_storage),
    dispatcher: IProcessingJobDispatcher = Depends(get_processing_job_dispatcher),
) -> MaterialService:
    """FastAPI dependency wiring the service with request-scoped collaborators."""
    return MaterialService(session, storage, dispatcher)

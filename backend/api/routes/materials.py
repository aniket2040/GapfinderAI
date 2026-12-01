"""Material upload endpoints.

Mounted under ``/api/materials`` by ``backend.main``.

``POST /api/materials/upload`` accepts a multipart form with ``file``,
``document_type`` (syllabus, notes or past_paper) and an optional
``metadata`` JSON object. It returns 202 with the new ``document_id`` and
the ``processing_job_id``; processing itself happens in the background.

``GET /api/materials`` lists the current user's uploads, newest first, with
their processing status (``processing``, ``completed`` or ``failed``) and, for
failed documents, the reason.

Validation errors are returned as::

    {"detail": {"code": "...", "message": "...", ...}}

with 415 for unsupported formats or declared MIME types (including the
supported format list, Req 1.4), 413 for files over the size limit (Req 1.5), and 422 for empty,
malformed or mislabelled files.
"""

# No ``from __future__ import annotations``: the endpoint is wrapped by
# ``require_permission``, and FastAPI resolves string annotations against the
# wrapper's module globals, where ``UploadFile`` etc. are not defined.

import json
import uuid
from datetime import datetime
from typing import Any, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from pydantic import BaseModel, ConfigDict, Field

from backend.api.dependencies import get_current_user, require_permission
from backend.core.logging import get_logger
from backend.core.metrics import record_event
from backend.core.permissions import Permission
from backend.core.sanitization import sanitize_json_value
from backend.infrastructure.file_validation import ValidationErrorCode
from backend.models.audit import AuditLogType
from backend.models.document import DocumentType, UploadStatus
from backend.models.user import User
from backend.services.audit_service import audit_log
from backend.services.material_service import (
    DocumentPersistenceError,
    InvalidUploadError,
    MaterialService,
    ProcessingQueueError,
    StorageUnavailableError,
    get_material_service,
)

logger = get_logger(__name__)

router = APIRouter(prefix="/materials", tags=["materials"])

MAX_METADATA_BYTES = 10 * 1024

_VALIDATION_STATUS = {
    ValidationErrorCode.UNSUPPORTED_FORMAT: status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
    ValidationErrorCode.UNSUPPORTED_MIME_TYPE: status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
    ValidationErrorCode.FILE_TOO_LARGE: status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
}
# Only these keys from ValidationResult.details are exposed to clients.
_PUBLIC_DETAIL_KEYS = ("supported_formats", "max_size_bytes")


class DocumentUploadResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "document_id": "5e1d9a2c-8f3b-4c7a-b6d0-1a2b3c4d5e6f",
                    "processing_job_id": "9a8b7c6d-5e4f-4a3b-8c2d-1e0f9a8b7c6d",
                    "status": "processing",
                    "file_name": "cell-biology-notes.pdf",
                    "file_size": 482113,
                    "mime_type": "application/pdf",
                    "document_type": "notes",
                    "uploaded_at": "2025-05-01T09:30:00Z",
                }
            ]
        }
    )

    document_id: uuid.UUID
    processing_job_id: str = Field(description="Task id; follow it at `GET /api/tasks/{task_id}`.")
    status: UploadStatus
    file_name: str
    file_size: int
    mime_type: str
    document_type: DocumentType
    uploaded_at: datetime

class DocumentSummaryResponse(BaseModel):
    document_id: uuid.UUID
    status: UploadStatus
    file_name: str
    file_size: int
    mime_type: str
    document_type: DocumentType
    processing_error: Optional[str] = Field(
        default=None, description="Why processing failed; null unless `status` is `failed`."
    )
    uploaded_at: datetime
    processed_at: Optional[datetime] = None


class DocumentListResponse(BaseModel):
    documents: list[DocumentSummaryResponse]

def _error(status_code: int, code: str, message: str, **extra: Any) -> HTTPException:
    return HTTPException(
        status_code=status_code, detail={"code": code, "message": message, **extra}
    )


def _parse_metadata(raw: Optional[str]) -> dict[str, Any]:
    if raw is None or not raw.strip():
        return {}
    if len(raw.encode("utf-8")) > MAX_METADATA_BYTES:
        raise _error(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "INVALID_METADATA",
            f"Metadata must be at most {MAX_METADATA_BYTES} bytes.",
        )
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = None
    if not isinstance(value, dict):
        raise _error(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "INVALID_METADATA",
            "Metadata must be a JSON object.",
        )
    try:
        # Strips control characters and HTML-escapes every string (XSS).
        return sanitize_json_value(value)
    except ValueError:
        raise _error(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "INVALID_METADATA",
            "Metadata is nested too deeply.",
        ) from None


@router.get(
    "",
    response_model=DocumentListResponse,
    responses={401: {"description": "Not signed in"}},
)
@audit_log(
    AuditLogType.RESOURCE_ACCESS,
    "materials.list",
    component="materials",
    resource_type="document",
    include=("limit", "offset"),
    output=lambda result: {"count": len(result.documents)},
)
@require_permission(Permission.READ_OWN_DATA)
async def list_materials(
    limit: int = Query(100, ge=1, le=200, description="Maximum number of documents to return."),
    offset: int = Query(0, ge=0, description="Number of newest documents to skip."),
    current_user: User = Depends(get_current_user),
    service: MaterialService = Depends(get_material_service),
) -> DocumentListResponse:
    """List the current user's uploaded materials with their processing status.

    Newest first. Page with ``limit`` and ``offset``; a page shorter than
    ``limit`` is the last one.
    """
    documents = await service.list_documents(
        user_id=current_user.id, limit=limit, offset=offset
    )
    return DocumentListResponse(
        documents=[
            DocumentSummaryResponse(
                document_id=d.id,
                status=d.upload_status,
                file_name=d.file_name,
                file_size=d.file_size,
                mime_type=d.mime_type,
                document_type=d.document_type,
                processing_error=d.processing_error,
                uploaded_at=d.uploaded_at,
                processed_at=d.processed_at,
            )
            for d in documents
        ]
    )

@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        413: {"description": "File exceeds the maximum upload size"},
        415: {"description": "Unsupported file format"},
        422: {"description": "File is empty, malformed or does not match its type"},
        503: {"description": "Storage or processing queue unavailable"},
    },
)
@audit_log(
    AuditLogType.DOCUMENT_UPLOADED,
    "document_uploaded",
    component="materials",
    resource_type="document",
    resource_id=lambda arguments, result: result.document_id,
    include=("file", "document_type", "metadata"),
    output=lambda result: {
        "document_id": result.document_id,
        "processing_job_id": result.processing_job_id,
        "status": result.status,
        "file_size": result.file_size,
    },
)
@require_permission(Permission.WRITE_OWN_DATA)
async def upload_material(
    file: UploadFile = File(..., description="PDF, TXT or DOCX file"),
    document_type: DocumentType = Form(
        ..., description="Kind of material: `syllabus`, `notes` or `past_paper`."
    ),
    metadata: Optional[str] = Form(None, description="Optional JSON object"),
    current_user: User = Depends(get_current_user),
    service: MaterialService = Depends(get_material_service),
) -> DocumentUploadResponse:
    """Upload a study material and queue it for processing."""
    extra_metadata = _parse_metadata(metadata)
    try:
        result = await service.upload_document(
            user_id=current_user.id,
            file=file,
            document_type=document_type,
            metadata=extra_metadata,
        )
    except InvalidUploadError as exc:
        record_event("document_uploads", "failure")
        vr = exc.result
        code = vr.error_code or "INVALID_FILE"
        public = {k: vr.details[k] for k in _PUBLIC_DETAIL_KEYS if k in vr.details}
        raise _error(
            _VALIDATION_STATUS.get(code, status.HTTP_422_UNPROCESSABLE_ENTITY),
            code,
            str(exc),
            **public,
        ) from None
    except StorageUnavailableError as exc:
        record_event("document_uploads", "failure")
        raise _error(
            status.HTTP_503_SERVICE_UNAVAILABLE, "STORAGE_UNAVAILABLE", str(exc)
        ) from None
    except DocumentPersistenceError as exc:
        record_event("document_uploads", "failure")
        raise _error(
            status.HTTP_503_SERVICE_UNAVAILABLE, "DOCUMENT_NOT_SAVED", str(exc)
        ) from None
    except ProcessingQueueError as exc:
        record_event("document_uploads", "failure")
        raise _error(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "PROCESSING_UNAVAILABLE",
            str(exc),
            document_id=str(exc.document_id),
        ) from None
    finally:
        await file.close()

    record_event("document_uploads", "success")
    return DocumentUploadResponse(
        document_id=result.document_id,
        processing_job_id=result.processing_job_id,
        status=result.status,
        file_name=result.file_name,
        file_size=result.file_size,
        mime_type=result.mime_type,
        document_type=result.document_type,
        uploaded_at=result.uploaded_at,
    )

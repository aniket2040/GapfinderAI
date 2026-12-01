"""Document and ContentChunk models for material storage and RAG."""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum as PyEnum
from typing import TYPE_CHECKING, Any, Optional

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import Uuid

from backend.database.base import Base, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from backend.models.topic import Topic, TopicContentMapping
    from backend.models.user import User


class DocumentType(str, PyEnum):
    """Kind of uploaded study material."""

    SYLLABUS = "syllabus"
    NOTES = "notes"
    PAST_PAPER = "past_paper"


class UploadStatus(str, PyEnum):
    """Processing status of an uploaded document."""

    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


def _str_enum(enum_cls: type[PyEnum], name: str) -> Enum:
    """VARCHAR(50)-backed enum storing values, with a CHECK constraint."""
    return Enum(
        enum_cls,
        name=name,
        native_enum=False,
        length=50,
        create_constraint=True,
        values_callable=lambda e: [m.value for m in e],
    )


class Document(UUIDPrimaryKeyMixin, Base):
    """Uploaded study material (syllabus, notes or past paper)."""

    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint("file_size >= 0", name="file_size_non_negative"),
        # "My materials, newest first" (paginated list); scanned backwards.
        Index("ix_documents_user_id_uploaded_at", "user_id", "uploaded_at", "id"),
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    # Original filename as uploaded (Req 1.6)
    file_name: Mapped[str] = mapped_column(String(255), nullable=False)
    file_path: Mapped[str] = mapped_column(String(500), nullable=False)
    file_size: Mapped[int] = mapped_column(BigInteger, nullable=False)
    mime_type: Mapped[str] = mapped_column(String(100), nullable=False)
    document_type: Mapped[DocumentType] = mapped_column(
        _str_enum(DocumentType, "document_type"), index=True, nullable=False
    )
    upload_status: Mapped[UploadStatus] = mapped_column(
        _str_enum(UploadStatus, "upload_status"),
        default=UploadStatus.PROCESSING,
        server_default=UploadStatus.PROCESSING.value,
        index=True,
        nullable=False,
    )
    processing_error: Mapped[Optional[str]] = mapped_column(Text)
    # Upload timestamp (Req 1.6)
    uploaded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    processed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        default=dict,
        server_default=text("'{}'::jsonb"),
        nullable=False,
    )

    user: Mapped[User] = relationship(back_populates="documents")
    chunks: Mapped[list[ContentChunk]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="ContentChunk.chunk_index",
    )
    # Topics extracted from this document when it is a syllabus
    topics: Mapped[list[Topic]] = relationship(back_populates="syllabus_document")

    def __repr__(self) -> str:
        return (
            f"<Document(id={self.id}, file_name={self.file_name}, "
            f"status={self.upload_status})>"
        )


class ContentChunk(UUIDPrimaryKeyMixin, Base):
    """A chunk of extracted document content used for retrieval (RAG)."""

    __tablename__ = "content_chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index"),
        CheckConstraint("chunk_index >= 0", name="chunk_index_non_negative"),
        CheckConstraint("token_count >= 0", name="token_count_non_negative"),
        Index(
            "ix_content_chunks_content_fts",
            text("to_tsvector('english', content)"),
            postgresql_using="gin",
        ),
    )

    document_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    # SHA-256 hex digest of ``content``
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    # ID of the embedding in the vector store
    embedding_id: Mapped[Optional[str]] = mapped_column(String(255), index=True)
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        default=dict,
        server_default=text("'{}'::jsonb"),
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    document: Mapped[Document] = relationship(back_populates="chunks")
    topic_mappings: Mapped[list[TopicContentMapping]] = relationship(
        back_populates="chunk",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return (
            f"<ContentChunk(id={self.id}, document_id={self.document_id}, "
            f"chunk_index={self.chunk_index})>"
        )

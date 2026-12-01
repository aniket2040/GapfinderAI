"""AuditLog model for tracking AI decisions and user actions."""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum as PyEnum
from typing import Any, Optional

from sqlalchemy import DateTime, Enum, ForeignKey, Index, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import Uuid

from backend.database.base import Base, UUIDPrimaryKeyMixin


class AuditLogType(str, PyEnum):
    """Audit log event type enumeration."""

    QUESTION_GENERATED = "question_generated"
    ANSWER_EVALUATED = "answer_evaluated"
    GAP_ANALYZED = "gap_analyzed"
    PLAN_GENERATED = "plan_generated"
    USER_LOGIN = "user_login"
    DOCUMENT_UPLOADED = "document_uploaded"
    QUIZ_CREATED = "quiz_created"
    QUIZ_COMPLETED = "quiz_completed"
    ASSISTANT_RESPONSE = "assistant_response"
    TOPIC_MAPPED = "topic_mapped"
    USER_ACTION = "user_action"
    RESOURCE_ACCESS = "resource_access"


class AuditStatus(str, PyEnum):
    """Outcome of the audited operation (stored as plain text)."""

    SUCCESS = "success"
    FAILURE = "failure"


class AuditLog(UUIDPrimaryKeyMixin, Base):
    """AuditLog model for tracking all AI decisions and system actions."""

    __tablename__ = "audit_logs"
    __table_args__ = (
        Index("ix_audit_logs_resource", "resource_type", "resource_id"),
        # Audit queries filter by user or event type and page by time.
        Index("ix_audit_logs_user_id_created_at", "user_id", "created_at"),
        Index("ix_audit_logs_event_type_created_at", "event_type", "created_at"),
    )

    # Audit entries outlive the user (user_id SET NULL on user deletion)
    user_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        index=True,
    )

    # Event information
    event_type: Mapped[AuditLogType] = mapped_column(
        Enum(
            AuditLogType,
            name="audit_log_type",
            native_enum=False,
            length=50,
            create_constraint=True,
            values_callable=lambda e: [m.value for m in e],
        ),
        index=True,
        nullable=False,
    )
    event_name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text)

    # Component that produced the entry (e.g. "quiz_generator", "auth")
    component: Mapped[Optional[str]] = mapped_column(String(100), index=True)

    # Outcome. ``error_type`` is the exception class name of a failure; the
    # exception message is not stored because it can contain user data.
    status: Mapped[str] = mapped_column(
        String(20),
        default=AuditStatus.SUCCESS.value,
        server_default=AuditStatus.SUCCESS.value,
        nullable=False,
    )
    error_type: Mapped[Optional[str]] = mapped_column(String(100))

    # Input, processing steps and output of AI decisions (Req 11.6).
    # Values are redacted and size-bounded (backend/core/redaction.py).
    inputs: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONB)
    processing_steps: Mapped[Optional[list[dict[str, Any]]]] = mapped_column(JSONB)
    outputs: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONB)

    # Decision tracking
    ai_model_used: Mapped[Optional[str]] = mapped_column(String(100))
    confidence_scores: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONB)

    # Affected resource (quiz, question, etc.)
    resource_id: Mapped[Optional[uuid.UUID]] = mapped_column(Uuid(as_uuid=True))
    resource_type: Mapped[Optional[str]] = mapped_column(String(100))

    # Performance metrics
    execution_time_ms: Mapped[Optional[str]] = mapped_column(String(10))
    token_usage: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONB)

    # Client information
    user_ip: Mapped[Optional[str]] = mapped_column(String(45))  # IPv4 or IPv6
    user_agent: Mapped[Optional[str]] = mapped_column(String(500))

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True, nullable=False
    )

    def __repr__(self) -> str:
        return f"<AuditLog(id={self.id}, event_type={self.event_type}, user_id={self.user_id})>"

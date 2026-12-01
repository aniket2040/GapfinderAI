"""AssistantSession and AssistantMessage models for the explain-this-topic assistant (Req 7)."""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum as PyEnum
from typing import TYPE_CHECKING, Any, Optional

from sqlalchemy import DateTime, Enum, ForeignKey, Index, Text, func, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import Uuid

from backend.database.base import Base, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from backend.models.topic import Topic
    from backend.models.user import User


class MessageRole(str, PyEnum):
    """Author of an assistant conversation message."""

    USER = "user"
    ASSISTANT = "assistant"


def _jsonb_object() -> Any:
    """JSONB ``metadata`` column defaulting to an empty object."""
    return mapped_column(
        "metadata",
        JSONB,
        default=dict,
        server_default=text("'{}'::jsonb"),
        nullable=False,
    )


class AssistantSession(UUIDPrimaryKeyMixin, Base):
    """A conversation with the assistant, optionally focused on one topic (Req 7.1)."""

    __tablename__ = "assistant_sessions"
    __table_args__ = (
        # Paginated session list of a user, newest first.
        Index("ix_assistant_sessions_user_id_started_at", "user_id", "started_at", "id"),
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    topic_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("topics.id", ondelete="SET NULL"),
        index=True,
    )
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    ended_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    metadata_: Mapped[dict[str, Any]] = _jsonb_object()

    user: Mapped[User] = relationship(back_populates="assistant_sessions")
    topic: Mapped[Optional[Topic]] = relationship(back_populates="assistant_sessions")
    messages: Mapped[list[AssistantMessage]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="AssistantMessage.timestamp",
    )

    def __repr__(self) -> str:
        return f"<AssistantSession(id={self.id}, user_id={self.user_id})>"


class AssistantMessage(UUIDPrimaryKeyMixin, Base):
    """One message in an assistant session; stored to track query-response pairs (Req 7.3, 7.6)."""

    __tablename__ = "assistant_messages"
    __table_args__ = (
        # Conversation history in time order (newest N messages).
        Index("ix_assistant_messages_session_id_timestamp", "session_id", "timestamp", "id"),
    )

    session_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("assistant_sessions.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    role: Mapped[MessageRole] = mapped_column(
        Enum(
            MessageRole,
            name="message_role",
            native_enum=False,
            length=50,
            create_constraint=True,
            values_callable=lambda e: [m.value for m in e],
        ),
        nullable=False,
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    # Citation objects pointing at source material sections (Req 7.3)
    citations: Mapped[Optional[list[dict[str, Any]]]] = mapped_column(JSONB)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    metadata_: Mapped[dict[str, Any]] = _jsonb_object()

    session: Mapped[AssistantSession] = relationship(back_populates="messages")

    def __repr__(self) -> str:
        return (
            f"<AssistantMessage(id={self.id}, session_id={self.session_id}, "
            f"role={self.role})>"
        )

"""Topic and TopicContentMapping models for syllabus structure and content mapping."""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum as PyEnum
from typing import TYPE_CHECKING, Any, Optional

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Enum,
    Float,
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

from backend.database.base import Base, TimestampMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from backend.models.analytics import StudyActivity
    from backend.models.assistant import AssistantSession
    from backend.models.document import ContentChunk, Document
    from backend.models.quiz import Question
    from backend.models.user import User


class MappingMethod(str, PyEnum):
    """How a content chunk was mapped to a topic."""

    SEMANTIC = "semantic"
    KEYWORD = "keyword"
    LLM_VERIFIED = "llm_verified"


class Topic(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Syllabus topic; topics form a tree via ``parent_topic_id`` (Req 2.1, 2.3)."""

    __tablename__ = "topics"
    __table_args__ = (
        CheckConstraint("importance >= 0 AND importance <= 1", name="importance_range"),
        CheckConstraint("hierarchy_level >= 1", name="hierarchy_level_positive"),
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    syllabus_document_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("documents.id", ondelete="SET NULL"),
        index=True,
    )
    parent_topic_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("topics.id", ondelete="CASCADE"),
        index=True,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text)
    # 0.0 to 1.0, used for prioritization
    importance: Mapped[float] = mapped_column(
        Float, default=1.0, server_default=text("1.0"), nullable=False
    )
    hierarchy_level: Mapped[int] = mapped_column(
        Integer, default=1, server_default=text("1"), nullable=False
    )
    # e.g. "Mathematics > Calculus > Integration"
    full_path: Mapped[Optional[str]] = mapped_column(Text)
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        default=dict,
        server_default=text("'{}'::jsonb"),
        nullable=False,
    )

    user: Mapped[User] = relationship(back_populates="topics")
    syllabus_document: Mapped[Optional[Document]] = relationship(
        back_populates="topics"
    )
    parent: Mapped[Optional[Topic]] = relationship(
        back_populates="children",
        remote_side="Topic.id",
    )
    children: Mapped[list[Topic]] = relationship(
        back_populates="parent",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    content_mappings: Mapped[list[TopicContentMapping]] = relationship(
        back_populates="topic",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    questions: Mapped[list[Question]] = relationship(
        back_populates="topic",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    study_activities: Mapped[list[StudyActivity]] = relationship(
        back_populates="topic",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    # Sessions keep existing (topic_id SET NULL) when a topic is deleted
    assistant_sessions: Mapped[list[AssistantSession]] = relationship(
        back_populates="topic",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return f"<Topic(id={self.id}, name={self.name}, level={self.hierarchy_level})>"


class TopicContentMapping(UUIDPrimaryKeyMixin, Base):
    """Association of a content chunk with a topic, with a confidence score (Req 2.2, 2.4)."""

    __tablename__ = "topic_content_mappings"
    __table_args__ = (
        UniqueConstraint("topic_id", "chunk_id"),
        CheckConstraint(
            "confidence_score >= 0 AND confidence_score <= 1",
            name="confidence_score_range",
        ),
        # Best-matching chunks of a topic (ORDER BY confidence_score DESC).
        Index(
            "ix_topic_content_mappings_topic_id_confidence_score",
            "topic_id",
            "confidence_score",
        ),
    )

    topic_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("topics.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    chunk_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("content_chunks.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    confidence_score: Mapped[float] = mapped_column(Float, index=True, nullable=False)
    mapping_method: Mapped[MappingMethod] = mapped_column(
        Enum(
            MappingMethod,
            name="mapping_method",
            native_enum=False,
            length=50,
            create_constraint=True,
            values_callable=lambda e: [m.value for m in e],
        ),
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    topic: Mapped[Topic] = relationship(back_populates="content_mappings")
    chunk: Mapped[ContentChunk] = relationship(back_populates="topic_mappings")

    def __repr__(self) -> str:
        return (
            f"<TopicContentMapping(topic_id={self.topic_id}, chunk_id={self.chunk_id}, "
            f"confidence={self.confidence_score})>"
        )

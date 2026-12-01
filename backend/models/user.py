"""User model for authentication and profile management."""

from __future__ import annotations

from datetime import datetime
from enum import Enum as PyEnum
from typing import TYPE_CHECKING, Any, Optional

from sqlalchemy import DateTime, Enum, Index, String, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.base import Base, TimestampMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from backend.models.analytics import GapReport, RevisionPlan, StudyActivity
    from backend.models.assistant import AssistantSession
    from backend.models.classroom import ClassEnrollment, Classroom
    from backend.models.document import Document
    from backend.models.quiz import Question, Quiz, QuizAttempt
    from backend.models.topic import Topic


class UserRole(str, PyEnum):
    """User role enumeration."""

    STUDENT = "student"
    TEACHER = "teacher"
    ADMIN = "admin"


class User(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Application user with authentication fields."""

    __tablename__ = "users"
    __table_args__ = (
        # Login and enrollment look users up with ``lower(email) = ...``, which
        # the plain unique index on ``email`` cannot serve.
        Index("ix_users_email_lower", text("lower(email)")),
    )

    email: Mapped[str] = mapped_column(
        String(255), unique=True, index=True, nullable=False
    )
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[UserRole] = mapped_column(
        Enum(
            UserRole,
            name="user_role",
            native_enum=False,
            length=50,
            create_constraint=True,
            values_callable=lambda e: [m.value for m in e],
        ),
        default=UserRole.STUDENT,
        server_default=UserRole.STUDENT.value,
        index=True,
        nullable=False,
    )
    last_login: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    # ``metadata`` is reserved by the Declarative API, so map it as ``metadata_``.
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        default=dict,
        server_default=text("'{}'::jsonb"),
        nullable=False,
    )

    documents: Mapped[list[Document]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    topics: Mapped[list[Topic]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    questions: Mapped[list[Question]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    quizzes: Mapped[list[Quiz]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    quiz_attempts: Mapped[list[QuizAttempt]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    gap_reports: Mapped[list[GapReport]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    revision_plans: Mapped[list[RevisionPlan]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    study_activities: Mapped[list[StudyActivity]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    assistant_sessions: Mapped[list[AssistantSession]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    taught_classes: Mapped[list[Classroom]] = relationship(
        back_populates="teacher",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    class_enrollments: Mapped[list[ClassEnrollment]] = relationship(
        back_populates="student",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return f"<User(id={self.id}, email={self.email}, role={self.role})>"

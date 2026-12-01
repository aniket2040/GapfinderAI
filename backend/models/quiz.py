"""Question, Quiz, QuizAttempt and Answer models for assessment (Req 3, 4)."""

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
    from backend.models.topic import Topic
    from backend.models.user import User


class QuestionType(str, PyEnum):
    """Supported question types (Req 3.3)."""

    MULTIPLE_CHOICE = "multiple_choice"
    SHORT_ANSWER = "short_answer"
    TRUE_FALSE = "true_false"


class DifficultyLevel(str, PyEnum):
    """Question difficulty levels (Req 3.6)."""

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class AttemptStatus(str, PyEnum):
    """Lifecycle status of a quiz attempt."""

    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    ABANDONED = "abandoned"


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


def _jsonb_object() -> Any:
    """JSONB ``metadata`` column defaulting to an empty object."""
    return mapped_column(
        "metadata",
        JSONB,
        default=dict,
        server_default=text("'{}'::jsonb"),
        nullable=False,
    )


class Question(UUIDPrimaryKeyMixin, Base):
    """A generated question grounded in the user's materials (Req 3.1-3.3)."""

    __tablename__ = "questions"
    __table_args__ = (
        # Ownership checks and per-topic question lookups for one user.
        Index("ix_questions_user_id_topic_id", "user_id", "topic_id"),
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    topic_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("topics.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    question_type: Mapped[QuestionType] = mapped_column(
        _str_enum(QuestionType, "question_type"), index=True, nullable=False
    )
    difficulty: Mapped[DifficultyLevel] = mapped_column(
        _str_enum(DifficultyLevel, "difficulty_level"), index=True, nullable=False
    )
    question_text: Mapped[str] = mapped_column(Text, nullable=False)
    # For MCQ: {"A": "...", "B": "...", "C": "...", "D": "..."}
    options: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONB)
    correct_answer: Mapped[str] = mapped_column(Text, nullable=False)
    # Reference answer for short-answer questions
    model_answer: Mapped[Optional[str]] = mapped_column(Text)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    # IDs of the ContentChunks used to generate this question (Req 3.1, 11.1)
    source_chunks: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    # Citation objects pointing at source material sections (Req 3.2)
    citations: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False)
    metadata_: Mapped[dict[str, Any]] = _jsonb_object()
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    user: Mapped[User] = relationship(back_populates="questions")
    topic: Mapped[Topic] = relationship(back_populates="questions")
    answers: Mapped[list[Answer]] = relationship(
        back_populates="question",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return (
            f"<Question(id={self.id}, type={self.question_type}, "
            f"difficulty={self.difficulty})>"
        )


class Quiz(UUIDPrimaryKeyMixin, Base):
    """A quiz assembled from generated questions."""

    __tablename__ = "quizzes"

    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text)
    # Generation parameters: topics, question types, difficulty distribution, ...
    configuration: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    # Ordered list of Question IDs (as strings)
    question_ids: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    metadata_: Mapped[dict[str, Any]] = _jsonb_object()

    user: Mapped[User] = relationship(back_populates="quizzes")
    attempts: Mapped[list[QuizAttempt]] = relationship(
        back_populates="quiz",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return f"<Quiz(id={self.id}, title={self.title})>"


class QuizAttempt(UUIDPrimaryKeyMixin, Base):
    """A user's attempt at a quiz."""

    __tablename__ = "quiz_attempts"
    __table_args__ = (
        # Attempt count and "attempt in progress" lookups for one user and quiz.
        Index("ix_quiz_attempts_user_id_quiz_id_status", "user_id", "quiz_id", "status"),
        # Per-user performance queries over a time range (dashboard, gap analysis).
        Index("ix_quiz_attempts_user_id_completed_at", "user_id", "completed_at"),
    )

    quiz_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("quizzes.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), index=True
    )
    status: Mapped[AttemptStatus] = mapped_column(
        _str_enum(AttemptStatus, "attempt_status"),
        default=AttemptStatus.IN_PROGRESS,
        server_default=AttemptStatus.IN_PROGRESS.value,
        nullable=False,
    )
    # Calculated after completion
    total_score: Mapped[Optional[float]] = mapped_column(Float)
    metadata_: Mapped[dict[str, Any]] = _jsonb_object()

    quiz: Mapped[Quiz] = relationship(back_populates="attempts")
    user: Mapped[User] = relationship(back_populates="quiz_attempts")
    answers: Mapped[list[Answer]] = relationship(
        back_populates="attempt",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return (
            f"<QuizAttempt(id={self.id}, quiz_id={self.quiz_id}, "
            f"status={self.status})>"
        )


class Answer(UUIDPrimaryKeyMixin, Base):
    """A submitted answer and its evaluation (Req 4.1-4.6)."""

    __tablename__ = "answers"
    __table_args__ = (
        UniqueConstraint("attempt_id", "question_id"),
        CheckConstraint(
            "evaluation_score IS NULL OR "
            "(evaluation_score >= 0 AND evaluation_score <= 1)",
            name="evaluation_score_range",
        ),
        CheckConstraint(
            "evaluation_confidence IS NULL OR "
            "(evaluation_confidence >= 0 AND evaluation_confidence <= 1)",
            name="evaluation_confidence_range",
        ),
    )

    attempt_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("quiz_attempts.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    question_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("questions.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    student_answer: Mapped[str] = mapped_column(Text, nullable=False)
    submitted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # Evaluation results; NULL until evaluated
    # 0.0 to 1.0, fractional values represent partial credit (Req 4.2)
    evaluation_score: Mapped[Optional[float]] = mapped_column(Float, index=True)
    evaluation_feedback: Mapped[Optional[str]] = mapped_column(Text)
    # Citations to material explaining the correct answer (Req 4.3, 4.5)
    evaluation_citations: Mapped[Optional[list[dict[str, Any]]]] = mapped_column(
        JSONB
    )
    # 0.0 to 1.0 (Req 4.6)
    evaluation_confidence: Mapped[Optional[float]] = mapped_column(Float)
    # Key points covered/missed, similarity scores, etc. (Req 4.2, 4.4)
    partial_credit_details: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONB)
    evaluated_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    metadata_: Mapped[dict[str, Any]] = _jsonb_object()

    attempt: Mapped[QuizAttempt] = relationship(back_populates="answers")
    question: Mapped[Question] = relationship(back_populates="answers")

    def __repr__(self) -> str:
        return (
            f"<Answer(id={self.id}, question_id={self.question_id}, "
            f"score={self.evaluation_score})>"
        )

"""GapReport, RevisionPlan and StudyActivity models for analytics and planning (Req 5, 6)."""

from __future__ import annotations

import uuid
from datetime import date, datetime
from enum import Enum as PyEnum
from typing import TYPE_CHECKING, Any, Optional

from sqlalchemy import (
    CheckConstraint,
    Date,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Integer,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import Uuid

from backend.database.base import Base, TimestampMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from backend.models.topic import Topic
    from backend.models.user import User


class PerformanceLevel(str, PyEnum):
    """Topic performance classification (Req 5.3).

    weak: score <= 40%, medium: 41-70%, strong: >= 71%.
    """

    WEAK = "weak"
    MEDIUM = "medium"
    STRONG = "strong"


class PlanStatus(str, PyEnum):
    """Lifecycle status of a revision plan."""

    ACTIVE = "active"
    COMPLETED = "completed"
    ABANDONED = "abandoned"


class ActivityType(str, PyEnum):
    """Kind of study activity in a revision plan (Req 6.3)."""

    STUDY = "study"
    REVIEW = "review"
    PRACTICE = "practice"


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


class GapReport(UUIDPrimaryKeyMixin, Base):
    """Result of a gap analysis over a user's quiz performance (Req 5.1, 5.3)."""

    __tablename__ = "gap_reports"
    __table_args__ = (
        # "Latest report of a user": ORDER BY generated_at DESC LIMIT 1.
        Index("ix_gap_reports_user_id_generated_at", "user_id", "generated_at", "id"),
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    # Complete gap report: topic performances, trends, misconceptions,
    # recommendations and supporting evidence (Req 5.1-5.6, 11.3)
    report_data: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    # Topic IDs (as strings) per classification bucket (Req 5.3)
    weak_topic_ids: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    medium_topic_ids: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    strong_topic_ids: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    generated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True, nullable=False
    )
    metadata_: Mapped[dict[str, Any]] = _jsonb_object()

    user: Mapped[User] = relationship(back_populates="gap_reports")
    # Plans keep existing (gap_report_id SET NULL) when a report is deleted
    revision_plans: Mapped[list[RevisionPlan]] = relationship(
        back_populates="gap_report",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return (
            f"<GapReport(id={self.id}, user_id={self.user_id}, "
            f"generated_at={self.generated_at})>"
        )


class RevisionPlan(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Personalized revision plan derived from a gap report (Req 6.1, 6.3)."""

    __tablename__ = "revision_plans"
    __table_args__ = (
        CheckConstraint(
            "total_time_minutes >= 0", name="total_time_minutes_non_negative"
        ),
        # Plan list of a user, newest first.
        Index("ix_revision_plans_user_id_created_at", "user_id", "created_at", "id"),
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    gap_report_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("gap_reports.id", ondelete="SET NULL"),
        index=True,
    )
    # Complete plan: prioritized topics, daily schedules, activities,
    # spaced-repetition reviews and rationale (Req 6.1-6.6)
    plan_data: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    total_time_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    estimated_completion_date: Mapped[Optional[date]] = mapped_column(Date)
    status: Mapped[PlanStatus] = mapped_column(
        _str_enum(PlanStatus, "plan_status"),
        default=PlanStatus.ACTIVE,
        server_default=PlanStatus.ACTIVE.value,
        index=True,
        nullable=False,
    )
    metadata_: Mapped[dict[str, Any]] = _jsonb_object()

    user: Mapped[User] = relationship(back_populates="revision_plans")
    gap_report: Mapped[Optional[GapReport]] = relationship(
        back_populates="revision_plans"
    )
    # Activities keep existing (plan_id SET NULL) when a plan is deleted
    activities: Mapped[list[StudyActivity]] = relationship(
        back_populates="plan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return (
            f"<RevisionPlan(id={self.id}, user_id={self.user_id}, "
            f"status={self.status})>"
        )


class StudyActivity(UUIDPrimaryKeyMixin, Base):
    """A scheduled or completed study activity for a topic (Req 6.3, 8.5)."""

    __tablename__ = "study_activities"
    __table_args__ = (
        CheckConstraint(
            "duration_minutes IS NULL OR duration_minutes >= 0",
            name="duration_minutes_non_negative",
        ),
        # Study time per user over a time range (dashboard).
        Index("ix_study_activities_user_id_completed_at", "user_id", "completed_at"),
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    plan_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("revision_plans.id", ondelete="SET NULL"),
        index=True,
    )
    topic_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("topics.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    activity_type: Mapped[ActivityType] = mapped_column(
        _str_enum(ActivityType, "activity_type"), nullable=False
    )
    scheduled_date: Mapped[Optional[date]] = mapped_column(Date, index=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    duration_minutes: Mapped[Optional[int]] = mapped_column(Integer)
    notes: Mapped[Optional[str]] = mapped_column(Text)
    metadata_: Mapped[dict[str, Any]] = _jsonb_object()

    user: Mapped[User] = relationship(back_populates="study_activities")
    plan: Mapped[Optional[RevisionPlan]] = relationship(back_populates="activities")
    topic: Mapped[Topic] = relationship(back_populates="study_activities")

    def __repr__(self) -> str:
        return (
            f"<StudyActivity(id={self.id}, type={self.activity_type}, "
            f"topic_id={self.topic_id})>"
        )

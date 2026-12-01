"""Classroom and ClassEnrollment models: teacher-owned groups of students (Req 9.1).

Python names are ``Classroom`` / ``ClassEnrollment`` (``Class`` would shadow
the keyword-like concept everywhere); the tables are ``classes`` and
``class_enrollments`` as in the design document.

A teacher's class names are unique per teacher (``uq_classes_teacher_id``
covers ``teacher_id, name``). Case-insensitive duplicates are rejected by
``ClassService``. A student is enrolled at most once per class
(``uq_class_enrollments_class_id`` covers ``class_id, student_id``).
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Any, Optional

from sqlalchemy import (
    DateTime,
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

from backend.database.base import Base, TimestampMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from backend.models.user import User


class Classroom(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """A class owned by one teacher."""

    __tablename__ = "classes"
    __table_args__ = (
        UniqueConstraint("teacher_id", "name"),
        # Class list ordered by lower(name) and the case-insensitive name check.
        Index("ix_classes_teacher_id_lower_name", "teacher_id", text("lower(name)")),
    )

    teacher_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text)
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        default=dict,
        server_default=text("'{}'::jsonb"),
        nullable=False,
    )

    teacher: Mapped[User] = relationship(back_populates="taught_classes")
    enrollments: Mapped[list[ClassEnrollment]] = relationship(
        back_populates="classroom",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return f"<Classroom(id={self.id}, name={self.name!r}, teacher_id={self.teacher_id})>"


class ClassEnrollment(UUIDPrimaryKeyMixin, Base):
    """Membership of one student in one class."""

    __tablename__ = "class_enrollments"
    __table_args__ = (UniqueConstraint("class_id", "student_id"),)

    class_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("classes.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    student_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    enrolled_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    classroom: Mapped[Classroom] = relationship(back_populates="enrollments")
    student: Mapped[User] = relationship(back_populates="class_enrollments")

    def __repr__(self) -> str:
        return (
            f"<ClassEnrollment(id={self.id}, class_id={self.class_id}, "
            f"student_id={self.student_id})>"
        )

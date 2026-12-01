"""Persistence for ``User`` records used by the auth endpoints.

Kept behind a small interface so the auth routes do not build SQL themselves
and so API tests can swap in an in-memory implementation through
``app.dependency_overrides[get_user_repository]``.
"""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from typing import Optional

from fastapi import Depends
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.database.base import get_db_session
from backend.models.user import User


class DuplicateEmailError(Exception):
    """A user with this email already exists."""


def normalize_email(email: str) -> str:
    """Canonical form used for storage and lookup (trimmed, lower-case)."""
    return email.strip().lower()


class UserRepository(ABC):
    @abstractmethod
    async def get_by_id(self, user_id: uuid.UUID) -> Optional[User]:
        """Return the user with ``user_id`` or None."""

    @abstractmethod
    async def get_by_email(self, email: str) -> Optional[User]:
        """Return the user with ``email`` (case-insensitive) or None."""

    @abstractmethod
    async def create(self, user: User) -> User:
        """Persist a new user and commit.

        Raises:
            DuplicateEmailError: if the email is already registered.
        """

    @abstractmethod
    async def save(self, user: User) -> None:
        """Commit changes made to an existing user."""


class SqlAlchemyUserRepository(UserRepository):
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_by_id(self, user_id: uuid.UUID) -> Optional[User]:
        return await self._session.get(User, user_id)

    async def get_by_email(self, email: str) -> Optional[User]:
        stmt = select(User).where(func.lower(User.email) == normalize_email(email))
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def create(self, user: User) -> User:
        self._session.add(user)
        try:
            # Commit here rather than in get_db_session's teardown so a failure
            # is reported to the client instead of after the response is sent.
            await self._session.commit()
        except IntegrityError as exc:
            await self._session.rollback()
            # The unique index on users.email is the only constraint a valid
            # registration payload can violate (concurrent duplicate signup).
            raise DuplicateEmailError("Email already registered") from exc
        # Load server defaults (created_at etc.) now; lazy loads fail under asyncio.
        await self._session.refresh(user)
        return user

    async def save(self, user: User) -> None:
        self._session.add(user)
        await self._session.commit()


async def get_user_repository(
    session: AsyncSession = Depends(get_db_session),
) -> UserRepository:
    """FastAPI dependency returning the SQLAlchemy-backed repository."""
    return SqlAlchemyUserRepository(session)

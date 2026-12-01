"""Database layer - SQLAlchemy configuration, models, and session management."""

from backend.database.base import (
    Base,
    DatabaseManager,
    NAMING_CONVENTION,
    TimestampMixin,
    UUIDPrimaryKeyMixin,
    get_db,
    get_db_session,
)
from backend.database.session import (
    get_session_context,
    execute_with_session,
)

__all__ = [
    "Base",
    "DatabaseManager",
    "NAMING_CONVENTION",
    "TimestampMixin",
    "UUIDPrimaryKeyMixin",
    "get_db",
    "get_db_session",
    "get_session_context",
    "execute_with_session",
]

"""Database session utilities and context managers."""

from contextlib import asynccontextmanager
from sqlalchemy.ext.asyncio import AsyncSession
from backend.database.base import DatabaseManager


@asynccontextmanager
async def get_session_context():
    """Async context manager for database sessions."""
    session = await DatabaseManager.get_session()
    try:
        yield session
        await session.commit()
    except Exception:
        await session.rollback()
        raise
    finally:
        await session.close()


async def execute_with_session(query_func):
    """Execute a database operation with automatic session management."""
    async with get_session_context() as session:
        return await query_func(session)

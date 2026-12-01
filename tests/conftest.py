"""Shared pytest configuration.

Tests marked ``requires_db`` need a live PostgreSQL at ``settings.DATABASE_URL``.
They are skipped automatically when the database is not reachable.
"""

import asyncio
import os

# Rate limiting is off for the shared app so tests that make many requests
# (e.g. repeated logins) are unaffected. Tests of the limiter build their own
# app with ``Settings(RATE_LIMIT_ENABLED=True, ...)``. Must run before
# ``backend.core.config`` is imported.
os.environ.setdefault("RATE_LIMIT_ENABLED", "false")
# The default audit service would write to the real database from tests that
# use fake sessions. Audit tests build their own ``AuditService``.
os.environ.setdefault("AUDIT_LOGGING_ENABLED", "false")
# The result cache would talk to a real Redis (and share entries between tests
# that reuse ids). Cache tests build their own ``Cache`` over an in-memory backend.
os.environ.setdefault("CACHE_ENABLED", "false")

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from backend.core.config import settings


_db_available = None


async def _check_db() -> bool:
    engine = create_async_engine(settings.DATABASE_URL)
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
    finally:
        await engine.dispose()


def _database_available() -> bool:
    global _db_available
    if _db_available is None:
        try:
            _db_available = asyncio.run(asyncio.wait_for(_check_db(), timeout=5))
        except Exception:
            _db_available = False
    return _db_available


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "requires_db: test needs a live PostgreSQL database"
    )


def pytest_collection_modifyitems(config, items):
    db_items = [item for item in items if "requires_db" in item.keywords]
    if not db_items or _database_available():
        return
    skip = pytest.mark.skip(
        reason="PostgreSQL not reachable at configured DATABASE_URL"
    )
    for item in db_items:
        item.add_marker(skip)

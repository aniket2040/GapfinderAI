"""Alembic environment for GapFinder AI (async SQLAlchemy + asyncpg)."""

import asyncio
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine

from backend.core.config import settings
from backend.database.base import Base
import backend.models  # noqa: F401  (registers all models on Base.metadata)
from backend.models.embedding import VectorBase

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

# The pgvector ``embeddings`` table is kept on its own MetaData so that
# Base.metadata.create_all does not need the extension (see
# backend/models/embedding.py). Autogenerate compares both.
target_metadata = [Base.metadata, VectorBase.metadata]

# Read the URL from application settings rather than alembic.ini. It is not
# passed through config.set_main_option because configparser would treat the
# percent-encoded characters in passwords (e.g. %40) as interpolation syntax.
DATABASE_URL = settings.DATABASE_URL


def run_migrations_offline() -> None:
    """Emit SQL to stdout without a DB connection (``alembic upgrade head --sql``)."""
    context.configure(
        url=DATABASE_URL,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
        compare_server_default=True,
    )

    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    connectable = create_async_engine(DATABASE_URL, poolclass=pool.NullPool)

    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)

    await connectable.dispose()


def run_migrations_online() -> None:
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()

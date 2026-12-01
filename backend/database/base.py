"""SQLAlchemy base configuration and async engine setup."""

import uuid
from datetime import datetime
from typing import AsyncGenerator, Optional

from sqlalchemy import DateTime, MetaData, func, text
from sqlalchemy.ext.asyncio import (
    create_async_engine,
    AsyncSession,
    AsyncEngine,
    async_sessionmaker,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.pool import AsyncAdaptedQueuePool
from sqlalchemy.types import Uuid
from backend.core.config import settings
from backend.core.logging import get_logger


logger = get_logger(__name__)

# Recycle pooled connections periodically to avoid server-side timeouts
POOL_RECYCLE_SECONDS = settings.DATABASE_POOL_RECYCLE

# Deterministic constraint/index names so Alembic migrations (task 2.5)
# can reliably create, alter and drop them.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    """Declarative base for all SQLAlchemy models."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class UUIDPrimaryKeyMixin:
    """Adds a UUID ``id`` primary key, generated client-side and server-side."""

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )


class TimestampMixin:
    """Adds timezone-aware ``created_at`` and ``updated_at`` columns."""

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class DatabaseManager:
    """Manages database connections and session creation."""
    
    _engine: Optional[AsyncEngine] = None
    _session_factory: Optional[async_sessionmaker[AsyncSession]] = None
    
    @classmethod
    async def initialize(cls) -> None:
        """Initialize database engine and session factory."""
        # Create async engine with connection pooling.
        # AsyncAdaptedQueuePool is the asyncio-safe variant of QueuePool.
        cls._engine = create_async_engine(
            settings.DATABASE_URL,
            echo=settings.DEBUG,
            pool_size=settings.DATABASE_POOL_SIZE,
            max_overflow=settings.DATABASE_MAX_OVERFLOW,
            pool_timeout=settings.DATABASE_POOL_TIMEOUT,
            poolclass=AsyncAdaptedQueuePool,
            pool_pre_ping=True,  # Verify connections are alive
            pool_recycle=POOL_RECYCLE_SECONDS,
        )
        
        # Create session factory
        cls._session_factory = async_sessionmaker(
            cls._engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )
        
        logger.info("Database engine initialized")
    
    @classmethod
    async def get_session(cls) -> AsyncSession:
        """Get a new database session."""
        if cls._session_factory is None:
            await cls.initialize()
        
        return cls._session_factory()
    
    @classmethod
    async def dispose(cls) -> None:
        """Close all database connections."""
        if cls._engine:
            await cls._engine.dispose()
            logger.info("Database connections disposed")
    
    @classmethod
    async def create_all(cls) -> None:
        """Create all database tables."""
        if cls._engine is None:
            await cls.initialize()
        
        async with cls._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        
        logger.info("Database tables created")
    
    @classmethod
    async def drop_all(cls) -> None:
        """Drop all database tables (use with caution)."""
        if cls._engine is None:
            await cls.initialize()
        
        async with cls._engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        
        logger.warning("All database tables dropped")


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency that yields a database session per request.
    
    Commits when the request handler finishes without error, rolls back if
    it raises, and always closes the session.
    """
    session = await DatabaseManager.get_session()
    try:
        yield session
        await session.commit()
    except Exception:
        await session.rollback()
        raise
    finally:
        await session.close()


# Alias matching the name used in the design document (``Depends(get_db)``)
get_db = get_db_session

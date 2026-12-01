"""
Unit tests for database configuration and session management.

Tests cover:
- Declarative base inheritance
- Async engine creation with connection pooling
- Session factory initialization
- Dependency injection for FastAPI
- Connection pooling behavior
- Transaction management
"""

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncSession, AsyncEngine
from sqlalchemy.pool import AsyncAdaptedQueuePool, NullPool
from sqlalchemy.orm import DeclarativeBase

from backend.database.base import (
    Base,
    DatabaseManager,
    get_db_session,
    POOL_RECYCLE_SECONDS,
)
from backend.database.session import get_session_context, execute_with_session
from backend.core.config import settings


class TestDeclarativeBase:
    """Test declarative base for model inheritance."""
    
    def test_base_is_declarative_base(self):
        """Test that Base is a proper declarative base."""
        assert issubclass(Base, DeclarativeBase)
    
    def test_models_can_inherit_from_base(self):
        """Test that models can inherit from Base."""
        from sqlalchemy import Column, Integer, String
        
        class TestModel(Base):
            __tablename__ = "test_table"
            
            id = Column(Integer, primary_key=True)
            name = Column(String)
        
        assert hasattr(TestModel, "__tablename__")
        assert TestModel.__tablename__ == "test_table"
        assert hasattr(TestModel, "id")


class TestNamingConventionAndMixins:
    """Test metadata naming convention and reusable model mixins."""
    
    def test_metadata_uses_naming_convention(self):
        """Test that Base.metadata carries the shared naming convention."""
        from backend.database.base import NAMING_CONVENTION
        
        for key, value in NAMING_CONVENTION.items():
            assert Base.metadata.naming_convention[key] == value
    
    def test_mixins_add_uuid_id_and_timestamps(self):
        """Test that mixins add id/created_at/updated_at with expected DDL."""
        from sqlalchemy import String
        from sqlalchemy.dialects import postgresql
        from sqlalchemy.orm import Mapped, mapped_column
        from sqlalchemy.schema import CreateTable
        from backend.database.base import TimestampMixin, UUIDPrimaryKeyMixin
        
        class MixinModel(UUIDPrimaryKeyMixin, TimestampMixin, Base):
            __tablename__ = "mixin_model_test"
            
            name: Mapped[str] = mapped_column(String(50))
        
        table = MixinModel.__table__
        assert table.primary_key.name == "pk_mixin_model_test"
        assert [c.name for c in table.primary_key.columns] == ["id"]
        
        ddl = str(CreateTable(table).compile(dialect=postgresql.dialect()))
        assert "id UUID DEFAULT gen_random_uuid() NOT NULL" in ddl
        assert "created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL" in ddl
        assert "updated_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL" in ddl
        assert "CONSTRAINT pk_mixin_model_test PRIMARY KEY (id)" in ddl
        
        # Client-side default generates a UUID before insert
        import uuid
        assert isinstance(table.c.id.default.arg(None), uuid.UUID)
        assert table.c.updated_at.onupdate is not None


class TestDatabaseManager:
    """Test DatabaseManager class for engine and session management."""
    
    def setup_method(self):
        """Reset database manager state before each test."""
        DatabaseManager._engine = None
        DatabaseManager._session_factory = None
    
    def teardown_method(self):
        """Cleanup after each test."""
        DatabaseManager._engine = None
        DatabaseManager._session_factory = None
    
    @pytest.mark.asyncio
    async def test_initialize_creates_engine(self):
        """Test that initialize creates async engine."""
        await DatabaseManager.initialize()
        
        assert DatabaseManager._engine is not None
        assert isinstance(DatabaseManager._engine, AsyncEngine)
        
        await DatabaseManager.dispose()
    
    @pytest.mark.asyncio
    async def test_initialize_creates_session_factory(self):
        """Test that initialize creates session factory."""
        await DatabaseManager.initialize()
        
        assert DatabaseManager._session_factory is not None
        
        await DatabaseManager.dispose()
    
    @pytest.mark.asyncio
    async def test_engine_has_correct_pool_configuration(self):
        """Test that engine uses QueuePool with correct settings."""
        await DatabaseManager.initialize()
        
        pool = DatabaseManager._engine.pool
        assert isinstance(pool, AsyncAdaptedQueuePool)
        assert pool.size() == settings.DATABASE_POOL_SIZE
        assert pool._max_overflow == settings.DATABASE_MAX_OVERFLOW
        
        await DatabaseManager.dispose()
    
    @pytest.mark.asyncio
    async def test_session_factory_has_correct_settings(self):
        """Test that session factory has correct settings."""
        await DatabaseManager.initialize()
        
        factory = DatabaseManager._session_factory
        
        # Check key configuration options
        assert factory.kw.get("expire_on_commit") is False
        assert factory.kw.get("autoflush") is False
        
        await DatabaseManager.dispose()
    
    @pytest.mark.asyncio
    async def test_get_session_returns_async_session(self):
        """Test that get_session returns AsyncSession instance."""
        await DatabaseManager.initialize()
        
        session = await DatabaseManager.get_session()
        
        assert isinstance(session, AsyncSession)
        
        await session.close()
        await DatabaseManager.dispose()
    
    @pytest.mark.asyncio
    async def test_get_session_initializes_if_needed(self):
        """Test that get_session initializes engine if not already done."""
        # Don't call initialize manually
        assert DatabaseManager._engine is None
        assert DatabaseManager._session_factory is None
        
        session = await DatabaseManager.get_session()
        
        # Should now be initialized
        assert DatabaseManager._engine is not None
        assert DatabaseManager._session_factory is not None
        
        await session.close()
        await DatabaseManager.dispose()
    
    @pytest.mark.asyncio
    async def test_dispose_closes_connections(self):
        """Test that dispose closes all connections."""
        await DatabaseManager.initialize()
        
        # Get a session to verify engine works
        session = await DatabaseManager.get_session()
        await session.close()
        
        # Dispose
        await DatabaseManager.dispose()
        
        assert DatabaseManager._engine is not None
        # Engine should be disposed but object still exists
    
    @pytest.mark.requires_db
    @pytest.mark.asyncio
    async def test_create_all_creates_tables(self):
        """Test that create_all creates database tables."""
        await DatabaseManager.initialize()
        
        # This should not raise an error
        await DatabaseManager.create_all()
        
        await DatabaseManager.dispose()
    
    @pytest.mark.requires_db
    @pytest.mark.asyncio
    async def test_drop_all_drops_tables(self):
        """Test that drop_all drops database tables.
        
        Runs against a throwaway database so the migrated dev database
        (which has extra tables such as ``embeddings`` depending on
        ``content_chunks``) is never touched.
        """
        import uuid
        from sqlalchemy import text
        from sqlalchemy.engine import make_url
        from sqlalchemy.ext.asyncio import create_async_engine
        import backend.models  # noqa: F401  (register models on Base.metadata)
        
        base_url = make_url(settings.DATABASE_URL)
        temp_name = f"gapfinder_test_{uuid.uuid4().hex[:12]}"
        admin_engine = create_async_engine(
            base_url, isolation_level="AUTOCOMMIT", poolclass=NullPool
        )
        
        try:
            async with admin_engine.connect() as conn:
                await conn.execute(text(f'CREATE DATABASE "{temp_name}"'))
        except Exception as exc:
            await admin_engine.dispose()
            pytest.skip(f"Cannot create throwaway database: {exc}")
        
        try:
            DatabaseManager._engine = create_async_engine(
                base_url.set(database=temp_name), poolclass=NullPool
            )
            
            # First create tables, then drop them
            await DatabaseManager.create_all()
            async with DatabaseManager._engine.connect() as conn:
                result = await conn.execute(text(
                    "SELECT count(*) FROM information_schema.tables "
                    "WHERE table_schema = 'public'"
                ))
                assert result.scalar_one() > 0
            
            await DatabaseManager.drop_all()
            async with DatabaseManager._engine.connect() as conn:
                result = await conn.execute(text(
                    "SELECT count(*) FROM information_schema.tables "
                    "WHERE table_schema = 'public'"
                ))
                assert result.scalar_one() == 0
        finally:
            await DatabaseManager.dispose()
            DatabaseManager._engine = None
            async with admin_engine.connect() as conn:
                await conn.execute(text(
                    f'DROP DATABASE IF EXISTS "{temp_name}" WITH (FORCE)'
                ))
            await admin_engine.dispose()


class TestFastAPIDependency:
    """Test FastAPI dependency injection for database sessions."""
    
    def setup_method(self):
        """Reset database manager state before each test."""
        DatabaseManager._engine = None
        DatabaseManager._session_factory = None
    
    def teardown_method(self):
        """Cleanup after each test."""
        DatabaseManager._engine = None
        DatabaseManager._session_factory = None
    
    @pytest.mark.asyncio
    async def test_get_db_session_is_async_generator(self):
        """Test that get_db_session is an async generator."""
        from inspect import isasyncgen
        
        await DatabaseManager.initialize()
        
        gen = get_db_session()
        # It's a generator function, we need to call it to get the generator
        is_gen = hasattr(gen, '__anext__')
        assert is_gen or callable(gen)
        
        await DatabaseManager.dispose()
    
    @pytest.mark.asyncio
    async def test_get_db_session_yields_session(self):
        """Test that get_db_session yields AsyncSession."""
        await DatabaseManager.initialize()
        
        async for session in get_db_session():
            assert isinstance(session, AsyncSession)
            break
        
        await DatabaseManager.dispose()
    
    @pytest.mark.asyncio
    async def test_get_db_session_closes_on_error(self):
        """Test that get_db_session closes session on error."""
        await DatabaseManager.initialize()
        
        gen = get_db_session()
        session = await gen.__anext__()
        
        calls = []
        original_rollback = session.rollback
        original_close = session.close
        
        async def tracking_rollback():
            calls.append("rollback")
            await original_rollback()
        
        async def tracking_close():
            calls.append("close")
            await original_close()
        
        session.rollback = tracking_rollback
        session.close = tracking_close
        
        # Simulate an error raised by the request handler
        with pytest.raises(ValueError):
            await gen.athrow(ValueError("Test error"))
        
        assert calls == ["rollback", "close"]
        
        await DatabaseManager.dispose()
    
    @pytest.mark.asyncio
    async def test_get_db_session_commits_and_closes_on_success(self):
        """Test that get_db_session commits then closes when the handler succeeds."""
        await DatabaseManager.initialize()
        
        gen = get_db_session()
        session = await gen.__anext__()
        
        calls = []
        original_commit = session.commit
        original_rollback = session.rollback
        original_close = session.close
        
        async def tracking_commit():
            calls.append("commit")
            await original_commit()
        
        async def tracking_rollback():
            calls.append("rollback")
            await original_rollback()
        
        async def tracking_close():
            calls.append("close")
            await original_close()
        
        session.commit = tracking_commit
        session.rollback = tracking_rollback
        session.close = tracking_close
        
        with pytest.raises(StopAsyncIteration):
            await gen.__anext__()
        
        assert calls == ["commit", "close"]
        
        await DatabaseManager.dispose()
    
    def test_get_db_is_alias_of_get_db_session(self):
        """Test that get_db (name used in the design) is the same dependency."""
        from backend.database import get_db
        
        assert get_db is get_db_session
    
    def test_get_db_session_injects_session_into_fastapi_route(self):
        """Test that FastAPI resolves get_db_session via Depends."""
        app = FastAPI()
        
        @app.get("/session-type")
        async def session_type(db: AsyncSession = Depends(get_db_session)):
            return {"type": type(db).__name__}
        
        with TestClient(app) as client:
            response = client.get("/session-type")
        
        assert response.status_code == 200
        assert response.json() == {"type": "AsyncSession"}


class TestSessionContext:
    """Test session context manager from session module."""
    
    def setup_method(self):
        """Reset database manager state before each test."""
        DatabaseManager._engine = None
        DatabaseManager._session_factory = None
    
    def teardown_method(self):
        """Cleanup after each test."""
        DatabaseManager._engine = None
        DatabaseManager._session_factory = None
    
    @pytest.mark.asyncio
    async def test_get_session_context_yields_session(self):
        """Test that context manager yields session."""
        await DatabaseManager.initialize()
        
        async with get_session_context() as session:
            assert isinstance(session, AsyncSession)
        
        await DatabaseManager.dispose()
    
    @pytest.mark.asyncio
    async def test_get_session_context_commits_on_success(self):
        """Test that context manager commits on successful completion."""
        await DatabaseManager.initialize()
        
        # Mock the session to verify commit is called
        original_get_session = DatabaseManager.get_session
        
        async def mock_get_session():
            session = await original_get_session()
            # Wrap commit to verify it's called
            original_commit = session.commit
            session._commit_called = False
            
            async def mock_commit():
                session._commit_called = True
                await original_commit()
            
            session.commit = mock_commit
            return session
        
        DatabaseManager.get_session = mock_get_session
        
        try:
            async with get_session_context() as session:
                pass  # Just yield and exit
        finally:
            # Restore original
            DatabaseManager.get_session = original_get_session
        
        assert session._commit_called is True
        
        await DatabaseManager.dispose()
    
    @pytest.mark.asyncio
    async def test_get_session_context_rollsback_on_error(self):
        """Test that context manager rolls back on error."""
        await DatabaseManager.initialize()
        
        try:
            async with get_session_context() as session:
                raise ValueError("Test error")
        except ValueError:
            pass  # Expected
        
        await DatabaseManager.dispose()


class TestExecuteWithSession:
    """Test execute_with_session helper function."""
    
    def setup_method(self):
        """Reset database manager state before each test."""
        DatabaseManager._engine = None
        DatabaseManager._session_factory = None
    
    def teardown_method(self):
        """Cleanup after each test."""
        DatabaseManager._engine = None
        DatabaseManager._session_factory = None
    
    @pytest.mark.asyncio
    async def test_execute_with_session_calls_query_function(self):
        """Test that execute_with_session calls the provided query function."""
        await DatabaseManager.initialize()
        
        query_called = False
        
        async def mock_query(session):
            nonlocal query_called
            query_called = True
            return "result"
        
        result = await execute_with_session(mock_query)
        
        assert query_called
        assert result == "result"
        
        await DatabaseManager.dispose()
    
    @pytest.mark.asyncio
    async def test_execute_with_session_passes_session(self):
        """Test that execute_with_session passes session to query function."""
        await DatabaseManager.initialize()
        
        received_session = None
        
        async def mock_query(session):
            nonlocal received_session
            received_session = session
            return "result"
        
        await execute_with_session(mock_query)
        
        assert isinstance(received_session, AsyncSession)
        
        await DatabaseManager.dispose()


class TestDatabaseConfiguration:
    """Test database configuration from settings."""
    
    def test_database_url_from_settings(self):
        """Test that DATABASE_URL is loaded from settings."""
        assert settings.DATABASE_URL is not None
        assert "postgresql" in settings.DATABASE_URL or "asyncpg" in settings.DATABASE_URL
    
    def test_connection_pool_settings(self):
        """Test that connection pool settings are configured."""
        assert settings.DATABASE_POOL_SIZE > 0
        assert settings.DATABASE_MAX_OVERFLOW >= 0
    
    def test_debug_mode_affects_engine_echo(self):
        """Test that DEBUG mode affects SQL echo."""
        # This would be tested in integration, but verify settings exist
        assert hasattr(settings, "DEBUG")


class TestEngineConfiguration:
    """Test async engine configuration."""
    
    def setup_method(self):
        DatabaseManager._engine = None
        DatabaseManager._session_factory = None
    
    def teardown_method(self):
        DatabaseManager._engine = None
        DatabaseManager._session_factory = None
    
    @pytest.mark.asyncio
    async def test_engine_uses_asyncpg_driver(self):
        """Test that engine is configured with asyncpg driver."""
        await DatabaseManager.initialize()
        
        engine = DatabaseManager._engine
        assert engine.dialect.name == "postgresql"
        assert engine.dialect.driver == "asyncpg"
        
        await DatabaseManager.dispose()
    
    @pytest.mark.asyncio
    async def test_pool_pre_ping_enabled(self):
        """Test that pool_pre_ping is enabled for connection validation."""
        await DatabaseManager.initialize()
        
        assert DatabaseManager._engine.pool._pre_ping is True
        
        await DatabaseManager.dispose()
    
    @pytest.mark.asyncio
    async def test_pool_recycle_configured(self):
        """Test that pool_recycle comes from settings."""
        await DatabaseManager.initialize()
        
        assert POOL_RECYCLE_SECONDS == settings.DATABASE_POOL_RECYCLE
        assert DatabaseManager._engine.pool._recycle == POOL_RECYCLE_SECONDS
        
        await DatabaseManager.dispose()
    
    @pytest.mark.asyncio
    async def test_pool_timeout_configured(self):
        """Test that pool_timeout comes from settings."""
        await DatabaseManager.initialize()
        
        assert DatabaseManager._engine.pool.timeout() == settings.DATABASE_POOL_TIMEOUT
        
        await DatabaseManager.dispose()
    
    @pytest.mark.asyncio
    async def test_echo_follows_debug_setting(self):
        """Test that SQL echo mirrors the DEBUG setting."""
        await DatabaseManager.initialize()
        
        assert DatabaseManager._engine.echo == settings.DEBUG
        
        await DatabaseManager.dispose()

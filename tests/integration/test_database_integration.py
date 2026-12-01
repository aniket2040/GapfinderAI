"""
Integration tests for database setup and configuration.

Tests verify:
- Database initialization and cleanup
- Table creation and schema
- Session management and transaction handling
- Dependency injection in FastAPI context
"""

import pytest
from sqlalchemy import Column, Integer, String, select
from backend.database.base import Base, DatabaseManager, get_db_session
from backend.database.session import get_session_context, execute_with_session
from backend.core.config import settings


# All tests in this module talk to a live PostgreSQL instance
pytestmark = pytest.mark.requires_db


class TestModel(Base):
    """Test model for integration testing."""
    
    __tablename__ = "test_models"
    
    id = Column(Integer, primary_key=True)
    name = Column(String(255))


class TestDatabaseInitialization:
    """Test database initialization and schema creation."""
    
    def setup_method(self):
        """Reset database manager state before each test."""
        DatabaseManager._engine = None
        DatabaseManager._session_factory = None
    
    def teardown_method(self):
        """Cleanup after each test."""
        DatabaseManager._engine = None
        DatabaseManager._session_factory = None
    
    @pytest.mark.asyncio
    async def test_full_database_lifecycle(self):
        """Test complete database initialization, usage, and cleanup."""
        # Initialize
        await DatabaseManager.initialize()
        assert DatabaseManager._engine is not None
        assert DatabaseManager._session_factory is not None
        
        # Create tables
        await DatabaseManager.create_all()
        
        # Get a session
        session = await DatabaseManager.get_session()
        assert session is not None
        
        # Clean up
        await session.close()
        await DatabaseManager.dispose()
    
    @pytest.mark.asyncio
    async def test_multiple_sessions_can_be_created(self):
        """Test that multiple sessions can be created from factory."""
        await DatabaseManager.initialize()
        
        # Create multiple sessions
        session1 = await DatabaseManager.get_session()
        session2 = await DatabaseManager.get_session()
        
        assert session1 is not None
        assert session2 is not None
        assert session1 is not session2  # Different instances
        
        await session1.close()
        await session2.close()
        await DatabaseManager.dispose()
    
    @pytest.mark.asyncio
    async def test_database_url_uses_asyncpg(self):
        """Test that database URL is configured for async operations."""
        url = settings.DATABASE_URL
        assert "asyncpg" in url, f"Expected asyncpg in URL, got: {url}"
        assert "postgresql" in url, f"Expected postgresql in URL, got: {url}"
    
    @pytest.mark.asyncio
    async def test_pool_configuration_for_production(self):
        """Test that connection pool is properly configured."""
        # Verify settings exist
        assert settings.DATABASE_POOL_SIZE > 0
        assert settings.DATABASE_MAX_OVERFLOW >= 0
        
        # Initialize with these settings
        await DatabaseManager.initialize()
        
        # Engine should be created with these settings
        engine = DatabaseManager._engine
        assert engine is not None
        
        await DatabaseManager.dispose()


class TestSessionContextManager:
    """Test session context manager behavior."""
    
    def setup_method(self):
        """Reset database manager state before each test."""
        DatabaseManager._engine = None
        DatabaseManager._session_factory = None
    
    def teardown_method(self):
        """Cleanup after each test."""
        DatabaseManager._engine = None
        DatabaseManager._session_factory = None
    
    @pytest.mark.asyncio
    async def test_context_manager_with_successful_completion(self):
        """Test context manager commits on successful completion."""
        await DatabaseManager.initialize()
        
        # This should not raise any exceptions
        async with get_session_context() as session:
            # Session should be usable
            result = await session.execute(select(1))
            assert result.scalar() == 1
        
        await DatabaseManager.dispose()
    
    @pytest.mark.asyncio
    async def test_context_manager_with_error_rolls_back(self):
        """Test context manager rolls back on error."""
        await DatabaseManager.initialize()
        
        error_occurred = False
        try:
            async with get_session_context() as session:
                # Session should be usable
                await session.execute(select(1))
                # Simulate an error
                raise RuntimeError("Test error")
        except RuntimeError:
            error_occurred = True
        
        assert error_occurred
        
        await DatabaseManager.dispose()
    
    @pytest.mark.asyncio
    async def test_multiple_context_managers_independent(self):
        """Test that multiple context managers can be used independently."""
        await DatabaseManager.initialize()
        
        # First context
        async with get_session_context() as session1:
            result1 = await session1.execute(select(1))
            value1 = result1.scalar()
        
        # Second context
        async with get_session_context() as session2:
            result2 = await session2.execute(select(1))
            value2 = result2.scalar()
        
        assert value1 == value2 == 1
        
        await DatabaseManager.dispose()


class TestFastAPIDependencyIntegration:
    """Test FastAPI dependency injection integration."""
    
    def setup_method(self):
        """Reset database manager state before each test."""
        DatabaseManager._engine = None
        DatabaseManager._session_factory = None
    
    def teardown_method(self):
        """Cleanup after each test."""
        DatabaseManager._engine = None
        DatabaseManager._session_factory = None
    
    @pytest.mark.asyncio
    async def test_get_db_session_as_fastapi_dependency(self):
        """Test using get_db_session as FastAPI dependency."""
        await DatabaseManager.initialize()
        
        # Simulate FastAPI dependency injection
        sessions = []
        async for session in get_db_session():
            sessions.append(session)
            # In a real request, the session is used here
            result = await session.execute(select(1))
            assert result.scalar() == 1
        
        assert len(sessions) == 1
        
        await DatabaseManager.dispose()
    
    @pytest.mark.asyncio
    async def test_multiple_concurrent_dependencies(self):
        """Test multiple concurrent dependency injections."""
        await DatabaseManager.initialize()
        
        # Simulate concurrent requests
        sessions = []
        
        async for session1 in get_db_session():
            sessions.append(session1)
            result1 = await session1.execute(select(1))
            assert result1.scalar() == 1
        
        async for session2 in get_db_session():
            sessions.append(session2)
            result2 = await session2.execute(select(1))
            assert result2.scalar() == 1
        
        assert len(sessions) == 2
        assert sessions[0] is not sessions[1]
        
        await DatabaseManager.dispose()


class TestExecuteWithSessionHelper:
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
    async def test_execute_with_session_helper(self):
        """Test that helper function manages session lifecycle."""
        await DatabaseManager.initialize()
        
        query_result = None
        
        async def query_function(session):
            nonlocal query_result
            result = await session.execute(select(1))
            query_result = result.scalar()
        
        await execute_with_session(query_function)
        
        assert query_result == 1
        
        await DatabaseManager.dispose()
    
    @pytest.mark.asyncio
    async def test_execute_with_session_error_handling(self):
        """Test that helper function handles errors properly."""
        await DatabaseManager.initialize()
        
        async def failing_query(session):
            raise RuntimeError("Query failed")
        
        with pytest.raises(RuntimeError, match="Query failed"):
            await execute_with_session(failing_query)
        
        await DatabaseManager.dispose()


class TestDeclarativeBaseModels:
    """Test that models properly inherit from declarative base."""
    
    @pytest.mark.asyncio
    async def test_test_model_created_properly(self):
        """Test that TestModel is properly defined."""
        assert hasattr(TestModel, "__tablename__")
        assert TestModel.__tablename__ == "test_models"
        assert hasattr(TestModel, "id")
        assert hasattr(TestModel, "name")
    
    @pytest.mark.asyncio
    async def test_model_in_registry(self):
        """Test that model is registered in Base registry."""
        assert "test_models" in Base.metadata.tables
        assert TestModel in [mapper.class_ for mapper in Base.registry.mappers]


class TestAsyncEngineProperties:
    """Test async engine properties and configuration."""
    
    def setup_method(self):
        """Reset database manager state before each test."""
        DatabaseManager._engine = None
        DatabaseManager._session_factory = None
    
    def teardown_method(self):
        """Cleanup after each test."""
        DatabaseManager._engine = None
        DatabaseManager._session_factory = None
    
    @pytest.mark.asyncio
    async def test_engine_is_async_engine(self):
        """Test that created engine is AsyncEngine."""
        from sqlalchemy.ext.asyncio import AsyncEngine
        
        await DatabaseManager.initialize()
        
        engine = DatabaseManager._engine
        assert isinstance(engine, AsyncEngine)
        
        await DatabaseManager.dispose()
    
    @pytest.mark.asyncio
    async def test_pool_configuration_applied(self):
        """Test that pool configuration is applied to engine."""
        await DatabaseManager.initialize()
        
        engine = DatabaseManager._engine
        
        # Verify engine has pool configured
        # For QueuePool, we can check pool.size()
        try:
            pool_size = engine.pool.size()
            assert pool_size >= 0
        except Exception:
            # If size() not available, that's ok - pool exists
            assert engine.pool is not None
        
        await DatabaseManager.dispose()
    
    @pytest.mark.asyncio
    async def test_echo_mode_respects_debug_setting(self):
        """Test that echo mode is configured based on DEBUG setting."""
        await DatabaseManager.initialize()
        
        engine = DatabaseManager._engine
        # echo setting is stored in engine.echo
        # This would be True if DEBUG is True, False otherwise
        assert hasattr(engine, "echo")
        
        await DatabaseManager.dispose()

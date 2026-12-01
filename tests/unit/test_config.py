"""Unit tests for configuration module."""
from backend.core.config import Settings


def test_settings_defaults():
    """Defaults apply when no .env file is loaded."""
    s = Settings(_env_file=None)

    assert s.API_TITLE == "GapFinder AI"
    assert s.DATABASE_POOL_SIZE == 20
    assert s.DATABASE_MAX_OVERFLOW == 10
    assert s.ALGORITHM == "HS256"
    assert s.EMBEDDING_DIMENSION == 768
    assert s.DATABASE_URL.startswith("postgresql+asyncpg://")


def test_settings_explicit_values_override_defaults():
    s = Settings(
        _env_file=None,
        DATABASE_URL="postgresql+asyncpg://u:p@db:5432/x",
        DATABASE_POOL_SIZE=5,
        DEBUG=True,
    )

    assert s.DATABASE_URL == "postgresql+asyncpg://u:p@db:5432/x"
    assert s.DATABASE_POOL_SIZE == 5
    assert s.DEBUG is True


def test_settings_reads_environment(monkeypatch):
    monkeypatch.setenv("REDIS_URL", "redis://cache:6380/1")
    s = Settings(_env_file=None)
    assert s.REDIS_URL == "redis://cache:6380/1"

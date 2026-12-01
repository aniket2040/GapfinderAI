# Database Layer - SQLAlchemy Async Configuration

## Overview

The database layer provides a complete async-first database setup using SQLAlchemy 2.0 with asyncpg driver for PostgreSQL. It includes:

- **Async Engine**: Connection pooling with configurable pool size and overflow
- **Declarative Base**: Reusable base class for all SQLAlchemy models
- **Session Management**: Async session factory with proper transaction handling
- **FastAPI Integration**: Built-in dependency injection for database sessions
- **Lifecycle Management**: Automatic initialization and cleanup via FastAPI lifespan

## Files

### `base.py`

Main database configuration file containing:

- **`Base`**: DeclarativeBase for all model inheritance
- **`DatabaseManager`**: Singleton class managing engine and session lifecycle
- **`get_db_session()`**: FastAPI dependency for session injection

#### DatabaseManager

The `DatabaseManager` class provides:

```python
# Initialize engine and session factory
await DatabaseManager.initialize()

# Get a session
session = await DatabaseManager.get_session()

# Create all tables
await DatabaseManager.create_all()

# Drop all tables (careful!)
await DatabaseManager.drop_all()

# Clean up connections
await DatabaseManager.dispose()
```

**Configuration Options**:

- `DATABASE_URL`: PostgreSQL connection string with asyncpg driver (from settings)
- `DATABASE_POOL_SIZE`: Number of connections to maintain (default: 20)
- `DATABASE_MAX_OVERFLOW`: Additional connections under load (default: 10)
- `DEBUG`: Echo SQL statements (from settings)

**Pool Features**:

- **QueuePool**: Thread-safe pool for production
- **pool_pre_ping**: Verifies connections are alive before use
- **pool_recycle**: Recycles connections after 1 hour to prevent staleness

### `session.py`

Session management utilities:

#### `get_session_context()`

Async context manager for session lifecycle:

```python
async with get_session_context() as session:
    # Use session
    result = await session.execute(query)
    # Automatically commits on success, rolls back on error
```

#### `execute_with_session(query_func)`

Helper for automatic session management:

```python
async def my_query(session):
    result = await session.execute(select(User))
    return result.scalars().all()

users = await execute_with_session(my_query)
```

### `__init__.py`

Exports public API:

```python
from backend.database import (
    Base,
    DatabaseManager,
    get_db_session,
    get_session_context,
    execute_with_session,
)
```

## Usage

### 1. Define Models

Create model files in `backend/models/`:

```python
from sqlalchemy import Column, Integer, String, DateTime
from sqlalchemy.sql import func
from backend.database import Base


class User(Base):
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    name = Column(String(255), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
```

### 2. Initialize in FastAPI

The application already does this in `backend/main.py`:

```python
from fastapi import FastAPI
from contextlib import asynccontextmanager
from backend.database.base import DatabaseManager


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    await DatabaseManager.initialize()
    await DatabaseManager.create_all()
    
    yield
    
    # Shutdown
    await DatabaseManager.dispose()


app = FastAPI(lifespan=lifespan)
```

### 3. Use in Endpoints

As a FastAPI dependency:

```python
from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from backend.database import get_db_session
from backend.models import User


router = APIRouter()


@router.get("/users")
async def list_users(db: AsyncSession = Depends(get_db_session)):
    result = await db.execute(select(User))
    users = result.scalars().all()
    return users
```

As a context manager:

```python
from backend.database import get_session_context
from backend.models import User


async def get_user_by_email(email: str):
    async with get_session_context() as session:
        result = await session.execute(
            select(User).where(User.email == email)
        )
        return result.scalar_one_or_none()
```

## Configuration

All database configuration comes from `backend/core/config.py`:

```python
# Database Configuration
DATABASE_URL: str = "postgresql+asyncpg://user:password@localhost:5432/gapfinder"
DATABASE_POOL_SIZE: int = 20
DATABASE_MAX_OVERFLOW: int = 10
DEBUG: bool = False
```

Set these via environment variables:

```bash
# .env
DATABASE_URL=postgresql+asyncpg://user:pass@localhost:5432/gapfinder
DATABASE_POOL_SIZE=20
DATABASE_MAX_OVERFLOW=10
DEBUG=false
```

## Connection Pooling

The async engine uses `QueuePool` with the following characteristics:

| Setting | Value | Purpose |
|---------|-------|---------|
| `pool_size` | 20 | Base connections to maintain |
| `max_overflow` | 10 | Additional connections under load |
| `pool_timeout` | 30s | Wait for a free connection (`DATABASE_POOL_TIMEOUT`) |
| `pool_pre_ping` | True | Validate connections before use |
| `pool_recycle` | 3600s | Recycle stale connections (`DATABASE_POOL_RECYCLE`) |

`get_db_session` (alias `get_db`) commits when the handler returns, rolls back on exceptions, and always closes the session.

Models should inherit `UUIDPrimaryKeyMixin` / `TimestampMixin` together with `Base`. `Base.metadata` uses `NAMING_CONVENTION` so constraint names are deterministic for Alembic.

**For Testing**: Configure a test database with:

```bash
# pytest.ini or conftest.py
DATABASE_URL=postgresql+asyncpg://test:test@localhost:5432/gapfinder_test
```

## Transaction Management

Sessions are configured with:

- **autoflush=False**: Explicit flush for better control
- **expire_on_commit=False**: Objects remain usable after commit
- **autocommit=False**: Explicit transaction boundaries

### Example Transaction Pattern

```python
async with get_session_context() as session:
    # Create
    user = User(email="user@example.com", name="John")
    session.add(user)
    
    # Query
    result = await session.execute(select(User).limit(1))
    existing = result.scalar_one_or_none()
    
    # Update
    existing.name = "Jane"
    
    # Session commits automatically on context exit
    # Or rolls back if exception is raised
```

## Testing

Unit tests are in `tests/unit/test_database.py`:

```bash
pytest tests/unit/test_database.py -v
```

Integration tests are in `tests/integration/test_database_integration.py`:

```bash
pytest tests/integration/test_database_integration.py -v
```

### Test Database

For tests, use a separate database:

```python
# conftest.py
import pytest
from sqlalchemy import create_engine
from backend.core.config import settings


@pytest.fixture(scope="session")
async def test_db():
    # Use test database
    test_url = settings.DATABASE_URL.replace("gapfinder", "gapfinder_test")
    
    # Create tables
    # Run tests
    # Drop tables
    pass
```

## Performance Considerations

1. **Connection Pooling**: The pool of 20 connections handles most production workloads
2. **Query Optimization**: Use indexes on frequently filtered columns
3. **N+1 Queries**: Use `selectinload` or `joinedload` for relationships
4. **Batch Operations**: Use `add_all()` for multiple inserts

```python
# Good - single query for relationships
from sqlalchemy.orm import selectinload

stmt = select(User).options(selectinload(User.posts))
result = await session.execute(stmt)
users = result.scalars().unique().all()

# Bad - causes N+1 queries
users = (await session.execute(select(User))).scalars().all()
for user in users:
    posts = user.posts  # Additional query per user
```

## Common Patterns

### Pagination

```python
from sqlalchemy import func, select

async def paginate_users(db: AsyncSession, page: int = 1, page_size: int = 10):
    skip = (page - 1) * page_size
    
    # Get total count
    count_stmt = select(func.count(User.id))
    total = await db.execute(count_stmt)
    total_count = total.scalar()
    
    # Get page
    stmt = select(User).offset(skip).limit(page_size)
    result = await db.execute(stmt)
    items = result.scalars().all()
    
    return {
        "items": items,
        "total": total_count,
        "page": page,
        "page_size": page_size,
    }
```

### Bulk Operations

```python
# Insert many
users = [
    User(email=f"user{i}@example.com", name=f"User {i}")
    for i in range(100)
]
db.add_all(users)
await db.commit()

# Update many
stmt = update(User).where(User.active == False).values(active=True)
await db.execute(stmt)
await db.commit()

# Delete many
stmt = delete(User).where(User.created_at < some_date)
await db.execute(stmt)
await db.commit()
```

### Relationships

```python
from sqlalchemy import ForeignKey, Relationship

class Post(Base):
    __tablename__ = "posts"
    
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    title = Column(String(255), nullable=False)
    
    user = Relationship("User", back_populates="posts")


class User(Base):
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True)
    
    posts = Relationship("Post", back_populates="user")


# Load with relationships
from sqlalchemy.orm import selectinload

stmt = select(User).options(selectinload(User.posts))
result = await db.execute(stmt)
users = result.scalars().unique().all()
```

## Troubleshooting

### "Database engine not initialized"

The engine must be initialized before use. Ensure this runs in app startup:

```python
await DatabaseManager.initialize()
```

### Connection Pool Exhausted

If you see "QueuePool limit exceeded", increase pool size:

```python
# .env
DATABASE_POOL_SIZE=50
```

### Stale Connections

pool_pre_ping and pool_recycle prevent this. If issues persist, ensure connections are properly closed.

### Transaction Rollback

If expecting changes to be saved, remember sessions need explicit commit:

```python
async with get_session_context() as session:  # Auto-commits
    session.add(user)
    # Commits automatically
```

## References

- [SQLAlchemy Async Docs](https://docs.sqlalchemy.org/en/20/orm/extensions/asyncio.html)
- [asyncpg Documentation](https://magicstack.github.io/asyncpg/)
- [SQLAlchemy 2.0 Docs](https://docs.sqlalchemy.org/en/20/)

## Migrations (Alembic)

Alembic lives in `alembic/` at the repo root (config: `alembic.ini`). `alembic/env.py` runs migrations through the async engine and reads `DATABASE_URL` from `backend.core.config.settings`, so no URL is stored in `alembic.ini`.

```bash
alembic upgrade head                 # apply all migrations
alembic downgrade -1                 # roll back one revision
alembic revision --autogenerate -m "describe change"   # after editing models
alembic check                        # fails if models and migrations have drifted
alembic upgrade head --sql           # print SQL without connecting
```

`0001_initial_schema` creates all tables, indexes on foreign keys and commonly filtered columns, and the GIN full-text index `ix_content_chunks_content_fts` on `to_tsvector('english', content)`. To use that index, queries must use the same expression, e.g. `to_tsvector('english', content) @@ plainto_tsquery('english', :q)`.

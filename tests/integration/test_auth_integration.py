"""Integration tests for authentication (task 4.4, Requirement 10.5).

Unlike ``tests/unit/test_auth_routes.py`` (in-memory repository and fake
session), these tests drive the real application from ``create_app()``
through HTTP with the production wiring: ``get_db_session`` ->
``SqlAlchemyUserRepository`` -> a real SQL database, ``get_current_user``
loading users with ``session.get``, and the real ``AuthService``.

The database is an in-memory SQLite (aiosqlite) holding only the ``users``
table, so no PostgreSQL or Redis is needed. Two PostgreSQL-only pieces of the
schema are adapted for SQLite in this module only: JSONB compiles to JSON, and
the ``gen_random_uuid()`` / ``'{}'::jsonb`` server defaults are dropped (the
app always sets ``id`` and ``metadata_`` client-side). The revocation store is
the in-process ``InMemoryTokenRevocationStore``.
"""

from __future__ import annotations

import uuid
from typing import AsyncIterator

import pytest
import pytest_asyncio
from fastapi import Depends, FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import MetaData, func, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.pool import StaticPool

from backend.api.dependencies import get_current_user, require_permission
from backend.core.permissions import Permission
from backend.database.base import Base, get_db_session
from backend.main import create_app
from backend.models.user import User, UserRole
from backend.services.auth_service import AuthService, get_auth_service, verify_password
from backend.services.token_revocation import (
    InMemoryTokenRevocationStore,
    get_token_revocation_store,
)

SECRET = "integration-test-secret-key-not-for-production"
PASSWORD = "correct horse battery"


@compiles(JSONB, "sqlite")
def _jsonb_as_json_on_sqlite(type_, compiler, **kw):  # pragma: no cover - DDL hook
    return "JSON"


def _sqlite_users_metadata() -> MetaData:
    """Copy of the ``users`` table without PostgreSQL-only server defaults."""
    metadata = MetaData()
    users = Base.metadata.tables["users"].to_metadata(metadata)
    users.c.id.server_default = None
    users.c.metadata.server_default = None
    return metadata


# --------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------- #
@pytest_asyncio.fixture
async def session_factory() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as conn:
        await conn.run_sync(_sqlite_users_metadata().create_all)
    # Same session options as DatabaseManager.initialize.
    factory = async_sessionmaker(
        engine, class_=AsyncSession, expire_on_commit=False, autoflush=False
    )
    yield factory
    await engine.dispose()


@pytest.fixture
def auth_service() -> AuthService:
    return AuthService(SECRET, "HS256", access_token_expire_minutes=15, refresh_token_expire_days=7)


@pytest.fixture
def revocation_store() -> InMemoryTokenRevocationStore:
    return InMemoryTokenRevocationStore()


@pytest.fixture
def app(session_factory, auth_service, revocation_store) -> FastAPI:
    app = create_app()

    async def override_db_session() -> AsyncIterator[AsyncSession]:
        # Mirrors backend.database.base.get_db_session with the test engine.
        session = session_factory()
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()

    app.dependency_overrides[get_db_session] = override_db_session
    app.dependency_overrides[get_auth_service] = lambda: auth_service
    app.dependency_overrides[get_token_revocation_store] = lambda: revocation_store

    # Protected endpoints used to exercise authentication and RBAC end to end.
    @app.get("/api/test/me")
    async def me(current_user: User = Depends(get_current_user)):
        return {"id": str(current_user.id), "role": current_user.role.value}

    @app.get("/api/test/class-analytics")
    @require_permission(Permission.READ_CLASS_ANALYTICS)
    async def class_analytics(current_user: User = Depends(get_current_user)):
        return {"ok": True}

    return app


@pytest_asyncio.fixture
async def client(app) -> AsyncIterator[AsyncClient]:
    # ASGITransport does not run the lifespan, so the real Postgres
    # initialisation in backend.main is skipped.
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


# --------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------- #
async def register(client, email="alice@example.com", password=PASSWORD,
                   full_name="Alice", role=None):
    payload = {"email": email, "password": password, "full_name": full_name}
    if role is not None:
        payload["role"] = role
    return await client.post("/api/auth/register", json=payload)


async def login(client, email="alice@example.com", password=PASSWORD):
    return await client.post("/api/auth/login", json={"email": email, "password": password})


async def register_and_login(client, email="alice@example.com", role=None) -> dict:
    assert (await register(client, email=email, role=role)).status_code == 201
    resp = await login(client, email=email)
    assert resp.status_code == 200
    return resp.json()


def bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


async def load_user(session_factory, email: str) -> User | None:
    async with session_factory() as session:
        result = await session.execute(select(User).where(User.email == email))
        return result.scalar_one_or_none()


# --------------------------------------------------------------------- #
# Registration
# --------------------------------------------------------------------- #
class TestRegistrationFlow:
    async def test_register_persists_user_with_hashed_password(self, client, session_factory):
        resp = await register(client, email="  Alice@Example.COM ")
        assert resp.status_code == 201
        body = resp.json()
        assert body["email"] == "alice@example.com"
        assert body["role"] == "student"
        assert body["created_at"] is not None
        assert "password_hash" not in body and "password" not in body

        stored = await load_user(session_factory, "alice@example.com")
        assert stored is not None
        assert str(stored.id) == body["id"]
        assert stored.password_hash != PASSWORD
        assert verify_password(PASSWORD, stored.password_hash)

    async def test_duplicate_email_is_rejected(self, client, session_factory):
        assert (await register(client)).status_code == 201
        resp = await register(client, email="ALICE@example.com", full_name="Other")
        assert resp.status_code == 409
        assert resp.json() == {"detail": "Email already registered"}

        async with session_factory() as session:
            count = await session.scalar(select(func.count()).select_from(User))
        assert count == 1

    async def test_admin_role_cannot_be_self_registered(self, client, session_factory):
        resp = await register(client, role="admin")
        assert resp.status_code == 422
        assert await load_user(session_factory, "alice@example.com") is None

    async def test_registered_user_can_log_in(self, client):
        tokens = await register_and_login(client, role="teacher")
        me = await client.get("/api/test/me", headers=bearer(tokens["access_token"]))
        assert me.status_code == 200
        assert me.json()["role"] == "teacher"


# --------------------------------------------------------------------- #
# Login
# --------------------------------------------------------------------- #
class TestLogin:
    async def test_valid_credentials_return_tokens_and_record_login(
        self, client, session_factory, auth_service
    ):
        assert (await register(client)).status_code == 201
        resp = await login(client, email="ALICE@example.com")
        assert resp.status_code == 200
        body = resp.json()
        assert body["token_type"] == "bearer"
        assert body["expires_in"] == 15 * 60

        stored = await load_user(session_factory, "alice@example.com")
        access = auth_service.verify_token(body["access_token"], "access")
        refresh = auth_service.verify_token(body["refresh_token"], "refresh")
        assert access.user_id == refresh.user_id == stored.id
        assert access.role == UserRole.STUDENT
        assert stored.last_login is not None

    @pytest.mark.parametrize("email,password", [
        ("alice@example.com", "wrong password!"),
        ("nobody@example.com", PASSWORD),
    ])
    async def test_invalid_credentials_get_generic_401(self, client, email, password):
        assert (await register(client)).status_code == 201
        resp = await login(client, email=email, password=password)
        assert resp.status_code == 401
        assert resp.json() == {"detail": "Incorrect email or password"}
        assert resp.headers["www-authenticate"] == "Bearer"
        assert "access_token" not in resp.json()


# --------------------------------------------------------------------- #
# Token refresh
# --------------------------------------------------------------------- #
class TestTokenRefresh:
    async def test_refresh_issues_working_pair_and_rotates(self, client):
        tokens = await register_and_login(client)
        resp = await client.post("/api/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
        assert resp.status_code == 200
        new = resp.json()
        assert new["access_token"] != tokens["access_token"]
        assert new["refresh_token"] != tokens["refresh_token"]
        assert (await client.get("/api/test/me", headers=bearer(new["access_token"]))).status_code == 200

        # The consumed refresh token is single use.
        replay = await client.post("/api/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
        assert replay.status_code == 401
        again = await client.post("/api/auth/refresh", json={"refresh_token": new["refresh_token"]})
        assert again.status_code == 200

    async def test_refresh_reflects_current_role_from_database(
        self, client, session_factory, auth_service
    ):
        tokens = await register_and_login(client)
        async with session_factory() as session:
            user = (await session.execute(select(User))).scalar_one()
            user.role = UserRole.TEACHER
            await session.commit()

        resp = await client.post("/api/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
        assert resp.status_code == 200
        assert auth_service.verify_token(resp.json()["access_token"]).role == UserRole.TEACHER

    @pytest.mark.parametrize("token_kind", ["access", "garbage", "foreign_secret"])
    async def test_invalid_refresh_tokens_are_rejected(self, client, token_kind):
        tokens = await register_and_login(client)
        token = {
            "access": tokens["access_token"],
            "garbage": "not-a-jwt",
            "foreign_secret": AuthService("some-other-secret-key").create_refresh_token(uuid.uuid4()),
        }[token_kind]
        resp = await client.post("/api/auth/refresh", json={"refresh_token": token})
        assert resp.status_code == 401
        assert resp.json() == {"detail": "Invalid or expired refresh token"}

    async def test_refresh_for_deleted_user_is_rejected(self, client, session_factory):
        tokens = await register_and_login(client)
        async with session_factory() as session:
            await session.delete((await session.execute(select(User))).scalar_one())
            await session.commit()
        resp = await client.post("/api/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
        assert resp.status_code == 401


# --------------------------------------------------------------------- #
# Protected endpoint access
# --------------------------------------------------------------------- #
class TestProtectedEndpoints:
    async def test_valid_access_token_grants_access(self, client, session_factory):
        tokens = await register_and_login(client)
        stored = await load_user(session_factory, "alice@example.com")
        resp = await client.get("/api/test/me", headers=bearer(tokens["access_token"]))
        assert resp.status_code == 200
        assert resp.json() == {"id": str(stored.id), "role": "student"}

    @pytest.mark.parametrize("headers", [
        {},
        {"Authorization": "Bearer not-a-jwt"},
        {"Authorization": "Basic dXNlcjpwYXNz"},
    ])
    async def test_missing_or_malformed_credentials_get_401(self, client, headers):
        resp = await client.get("/api/test/me", headers=headers)
        assert resp.status_code == 401
        assert resp.json() == {"detail": "Could not validate credentials"}

    async def test_refresh_token_cannot_access_protected_endpoint(self, client):
        tokens = await register_and_login(client)
        resp = await client.get("/api/test/me", headers=bearer(tokens["refresh_token"]))
        assert resp.status_code == 401

    async def test_expired_access_token_is_rejected(self, client, session_factory):
        await register_and_login(client)
        stored = await load_user(session_factory, "alice@example.com")
        expired = AuthService(SECRET, access_token_expire_minutes=-1).create_access_token(
            stored.id, stored.role
        )
        assert (await client.get("/api/test/me", headers=bearer(expired))).status_code == 401

    async def test_token_for_deleted_user_is_rejected(self, client, session_factory):
        tokens = await register_and_login(client)
        async with session_factory() as session:
            await session.delete((await session.execute(select(User))).scalar_one())
            await session.commit()
        resp = await client.get("/api/test/me", headers=bearer(tokens["access_token"]))
        assert resp.status_code == 401

    async def test_permission_check_uses_role(self, client):
        student = await register_and_login(client, email="student@example.com")
        teacher = await register_and_login(client, email="teacher@example.com", role="teacher")

        denied = await client.get("/api/test/class-analytics", headers=bearer(student["access_token"]))
        assert denied.status_code == 403
        assert denied.json() == {"detail": "Insufficient permissions"}

        allowed = await client.get("/api/test/class-analytics", headers=bearer(teacher["access_token"]))
        assert allowed.status_code == 200


# --------------------------------------------------------------------- #
# Logout / token invalidation
# --------------------------------------------------------------------- #
class TestLogout:
    async def test_logout_invalidates_access_and_refresh_tokens(self, client):
        tokens = await register_and_login(client)
        headers = bearer(tokens["access_token"])
        resp = await client.post(
            "/api/auth/logout", headers=headers, json={"refresh_token": tokens["refresh_token"]}
        )
        assert resp.status_code == 204

        assert (await client.get("/api/test/me", headers=headers)).status_code == 401
        refresh = await client.post("/api/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
        assert refresh.status_code == 401
        assert (await client.post("/api/auth/logout", headers=headers)).status_code == 401

    async def test_logout_only_affects_the_presented_session(self, client):
        first = await register_and_login(client)
        second = (await login(client)).json()

        resp = await client.post(
            "/api/auth/logout",
            headers=bearer(first["access_token"]),
            json={"refresh_token": first["refresh_token"]},
        )
        assert resp.status_code == 204
        assert (await client.get("/api/test/me", headers=bearer(second["access_token"]))).status_code == 200
        refresh = await client.post("/api/auth/refresh", json={"refresh_token": second["refresh_token"]})
        assert refresh.status_code == 200

    async def test_logout_requires_authentication(self, client):
        assert (await client.post("/api/auth/logout")).status_code == 401

    async def test_user_can_log_in_again_after_logout(self, client):
        tokens = await register_and_login(client)
        assert (await client.post("/api/auth/logout", headers=bearer(tokens["access_token"]))).status_code == 204
        fresh = await login(client)
        assert fresh.status_code == 200
        me = await client.get("/api/test/me", headers=bearer(fresh.json()["access_token"]))
        assert me.status_code == 200

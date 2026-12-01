"""API tests for the auth endpoints (task 4.3, Requirement 10.5).

Uses the real router with in-memory user storage and revocation store via
dependency overrides; no database or Redis is needed.
"""

import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError

from backend.api.dependencies import get_current_user
from backend.api.routes import auth as auth_routes
from backend.database.base import get_db_session
from backend.models.user import User, UserRole
from backend.services.auth_service import AuthService, get_auth_service, hash_password, pwd_context
from backend.services.token_revocation import (
    InMemoryTokenRevocationStore,
    RedisTokenRevocationStore,
    RevocationStoreError,
    TokenRevocationStore,
    get_token_revocation_store,
)
from backend.services.user_repository import (
    DuplicateEmailError,
    UserRepository,
    get_user_repository,
    normalize_email,
)

SECRET = "test-secret-key-for-unit-tests-only"
PASSWORD = "correct horse battery"


class InMemoryUserRepository(UserRepository):
    def __init__(self) -> None:
        self.users: dict[uuid.UUID, User] = {}
        self.saves = 0

    async def get_by_id(self, user_id):
        return self.users.get(user_id)

    async def get_by_email(self, email):
        email = normalize_email(email)
        return next((u for u in self.users.values() if u.email == email), None)

    async def create(self, user):
        if await self.get_by_email(user.email) is not None:
            raise DuplicateEmailError("Email already registered")
        user.created_at = datetime.now(timezone.utc)
        self.users[user.id] = user
        return user

    async def save(self, user):
        self.saves += 1
        self.users[user.id] = user


class FakeSession:
    """Session stand-in for get_current_user / refresh_tokens (session.get only)."""

    def __init__(self, repo: InMemoryUserRepository) -> None:
        self.repo = repo

    async def get(self, model, key):
        return self.repo.users.get(key)


class FailingStore(TokenRevocationStore):
    async def revoke(self, jti, expires_at):
        raise RevocationStoreError("down")

    async def is_revoked(self, jti):
        raise RevocationStoreError("down")


@pytest.fixture
def auth() -> AuthService:
    return AuthService(SECRET, "HS256", access_token_expire_minutes=15)


@pytest.fixture
def repo() -> InMemoryUserRepository:
    return InMemoryUserRepository()


@pytest.fixture
def store() -> InMemoryTokenRevocationStore:
    return InMemoryTokenRevocationStore()


@pytest.fixture
def app(auth, repo, store) -> FastAPI:
    app = FastAPI()
    app.include_router(auth_routes.router, prefix="/api")

    async def override_db():
        yield FakeSession(repo)

    app.dependency_overrides[get_db_session] = override_db
    app.dependency_overrides[get_user_repository] = lambda: repo
    app.dependency_overrides[get_auth_service] = lambda: auth
    app.dependency_overrides[get_token_revocation_store] = lambda: store

    @app.get("/me")
    async def me(current_user: User = Depends(get_current_user)):
        return {"id": str(current_user.id)}

    return app


@pytest.fixture
def client(app) -> TestClient:
    return TestClient(app)


def add_user(repo, email="alice@example.com", password=PASSWORD, role=UserRole.STUDENT,
             password_hash: Optional[str] = None) -> User:
    user = User(
        id=uuid.uuid4(), email=email, full_name="Alice", role=role,
        password_hash=password_hash or hash_password(password), metadata_={},
    )
    repo.users[user.id] = user
    return user


def login(client, email="alice@example.com", password=PASSWORD):
    return client.post("/api/auth/login", json={"email": email, "password": password})


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


# --------------------------------------------------------------------- #
# Register
# --------------------------------------------------------------------- #
class TestRegister:
    def test_creates_student_by_default(self, client, repo):
        resp = client.post("/api/auth/register", json={
            "email": "  Bob@Example.COM ", "password": PASSWORD, "full_name": " Bob ",
        })
        assert resp.status_code == 201
        body = resp.json()
        assert body["email"] == "bob@example.com"
        assert body["full_name"] == "Bob"
        assert body["role"] == "student"
        assert "password" not in body and "password_hash" not in body

        stored = repo.users[uuid.UUID(body["id"])]
        assert stored.password_hash != PASSWORD
        assert pwd_context.verify(PASSWORD, stored.password_hash)

    def test_teacher_can_self_register(self, client):
        resp = client.post("/api/auth/register", json={
            "email": "t@example.com", "password": PASSWORD, "full_name": "T", "role": "teacher",
        })
        assert resp.status_code == 201
        assert resp.json()["role"] == "teacher"

    def test_admin_cannot_self_register(self, client, repo):
        resp = client.post("/api/auth/register", json={
            "email": "a@example.com", "password": PASSWORD, "full_name": "A", "role": "admin",
        })
        assert resp.status_code == 422
        assert repo.users == {}

    def test_duplicate_email_is_409_case_insensitive(self, client, repo):
        add_user(repo, email="alice@example.com")
        resp = client.post("/api/auth/register", json={
            "email": "ALICE@example.com", "password": PASSWORD, "full_name": "A2",
        })
        assert resp.status_code == 409
        assert resp.json() == {"detail": "Email already registered"}

    @pytest.mark.parametrize("payload", [
        {"email": "not-an-email", "password": PASSWORD, "full_name": "X"},
        {"email": "x@example.com", "password": "short", "full_name": "X"},
        {"email": "x@example.com", "password": "a" * 73, "full_name": "X"},
        # 25 x 3-byte chars = 75 bytes: under 73 chars but over bcrypt's 72 bytes.
        {"email": "x@example.com", "password": "\u20ac" * 25, "full_name": "X"},
        {"email": "x@example.com", "password": PASSWORD, "full_name": "   "},
        {"email": "x@example.com", "password": PASSWORD, "full_name": "X", "is_admin": True},
    ])
    def test_invalid_input_is_422(self, client, repo, payload):
        assert client.post("/api/auth/register", json=payload).status_code == 422
        assert repo.users == {}

    def test_password_of_exactly_72_bytes_is_accepted(self, client):
        resp = client.post("/api/auth/register", json={
            "email": "x@example.com", "password": "a" * 72, "full_name": "X",
        })
        assert resp.status_code == 201
        assert login(client, "x@example.com", "a" * 72).status_code == 200


# --------------------------------------------------------------------- #
# Login
# --------------------------------------------------------------------- #
class TestLogin:
    def test_valid_credentials_return_working_tokens(self, client, repo, auth):
        user = add_user(repo)
        resp = login(client, email="ALICE@example.com")
        assert resp.status_code == 200
        body = resp.json()
        assert body["token_type"] == "bearer"
        assert body["expires_in"] == 15 * 60
        assert auth.verify_token(body["refresh_token"], "refresh").user_id == user.id
        assert client.get("/me", headers=bearer(body["access_token"])).json() == {"id": str(user.id)}
        assert user.last_login is not None

    def test_wrong_password_and_unknown_email_get_identical_401(self, client, repo):
        add_user(repo)
        wrong_pw = login(client, password="wrong password!")
        unknown = login(client, email="nobody@example.com")
        assert wrong_pw.status_code == unknown.status_code == 401
        assert wrong_pw.json() == unknown.json() == {"detail": "Incorrect email or password"}

    def test_outdated_hash_is_upgraded_on_login(self, client, repo, monkeypatch):
        # The CryptContext has no deprecated parameters today, so simulate a
        # hash that the policy marks as outdated.
        old_hash = pwd_context.hash(PASSWORD, rounds=4)
        user = add_user(repo, password_hash=old_hash)
        monkeypatch.setattr(auth_routes, "password_needs_rehash", lambda h: h == old_hash)
        assert login(client).status_code == 200
        assert user.password_hash != old_hash
        assert pwd_context.verify(PASSWORD, user.password_hash)

    def test_current_hash_is_not_rewritten(self, client, repo):
        user = add_user(repo)
        original = user.password_hash
        assert login(client).status_code == 200
        assert user.password_hash == original


# --------------------------------------------------------------------- #
# Refresh
# --------------------------------------------------------------------- #
class TestRefresh:
    def test_refresh_returns_new_pair_and_rotates(self, client, repo):
        add_user(repo)
        tokens = login(client).json()
        resp = client.post("/api/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
        assert resp.status_code == 200
        new = resp.json()
        assert new["refresh_token"] != tokens["refresh_token"]
        assert client.get("/me", headers=bearer(new["access_token"])).status_code == 200

        # The used refresh token cannot be replayed; the new one still works.
        replay = client.post("/api/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
        assert replay.status_code == 401
        assert client.post("/api/auth/refresh", json={"refresh_token": new["refresh_token"]}).status_code == 200

    def test_access_token_cannot_be_used_to_refresh(self, client, repo):
        add_user(repo)
        tokens = login(client).json()
        resp = client.post("/api/auth/refresh", json={"refresh_token": tokens["access_token"]})
        assert resp.status_code == 401
        assert resp.json() == {"detail": "Invalid or expired refresh token"}

    def test_deleted_user_cannot_refresh(self, client, repo, auth):
        resp = client.post("/api/auth/refresh", json={"refresh_token": auth.create_refresh_token(uuid.uuid4())})
        assert resp.status_code == 401

    def test_store_outage_gives_503(self, app, client, repo):
        add_user(repo)
        tokens = login(client).json()
        app.dependency_overrides[get_token_revocation_store] = lambda: FailingStore()
        resp = client.post("/api/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
        assert resp.status_code == 503


# --------------------------------------------------------------------- #
# Logout
# --------------------------------------------------------------------- #
class TestLogout:
    def test_logout_revokes_access_and_refresh_tokens(self, client, repo):
        add_user(repo)
        tokens = login(client).json()
        headers = bearer(tokens["access_token"])
        resp = client.post("/api/auth/logout", headers=headers, json={"refresh_token": tokens["refresh_token"]})
        assert resp.status_code == 204
        assert client.get("/me", headers=headers).status_code == 401
        assert client.post("/api/auth/refresh", json={"refresh_token": tokens["refresh_token"]}).status_code == 401
        # Logging out again with the revoked token is rejected.
        assert client.post("/api/auth/logout", headers=headers).status_code == 401

    def test_logout_without_body_revokes_only_access_token(self, client, repo):
        add_user(repo)
        tokens = login(client).json()
        assert client.post("/api/auth/logout", headers=bearer(tokens["access_token"])).status_code == 204
        assert client.get("/me", headers=bearer(tokens["access_token"])).status_code == 401
        assert client.post("/api/auth/refresh", json={"refresh_token": tokens["refresh_token"]}).status_code == 200

    def test_logout_requires_authentication(self, client):
        assert client.post("/api/auth/logout").status_code == 401

    def test_cannot_revoke_another_users_refresh_token(self, client, repo):
        add_user(repo, email="alice@example.com")
        add_user(repo, email="bob@example.com")
        alice = login(client, "alice@example.com").json()
        bob = login(client, "bob@example.com").json()
        resp = client.post("/api/auth/logout", headers=bearer(alice["access_token"]),
                           json={"refresh_token": bob["refresh_token"]})
        assert resp.status_code == 204
        assert client.post("/api/auth/refresh", json={"refresh_token": bob["refresh_token"]}).status_code == 200

    def test_invalid_refresh_token_in_body_is_ignored(self, client, repo):
        add_user(repo)
        tokens = login(client).json()
        resp = client.post("/api/auth/logout", headers=bearer(tokens["access_token"]),
                           json={"refresh_token": "garbage"})
        assert resp.status_code == 204
        assert client.get("/me", headers=bearer(tokens["access_token"])).status_code == 401

    def test_store_outage_fails_closed_on_protected_routes(self, app, client, repo):
        add_user(repo)
        tokens = login(client).json()
        app.dependency_overrides[get_token_revocation_store] = lambda: FailingStore()
        assert client.get("/me", headers=bearer(tokens["access_token"])).status_code == 503


# --------------------------------------------------------------------- #
# Revocation stores
# --------------------------------------------------------------------- #
class TestInMemoryStore:
    async def test_revoke_is_idempotent_and_reports_first_call(self):
        store = InMemoryTokenRevocationStore()
        exp = datetime.now(timezone.utc) + timedelta(minutes=5)
        assert not await store.is_revoked("j1")
        assert await store.revoke("j1", exp) is True
        assert await store.revoke("j1", exp) is False
        assert await store.is_revoked("j1")

    async def test_expired_entries_are_purged(self):
        store = InMemoryTokenRevocationStore()
        await store.revoke("old", datetime.now(timezone.utc) - timedelta(seconds=1))
        assert not await store.is_revoked("old")


class RecordingRedis:
    """Minimal stand-in for redis.asyncio.Redis covering set(nx, ex) and exists."""

    def __init__(self, fail: bool = False) -> None:
        self.data: dict[str, int] = {}
        self.fail = fail

    async def set(self, key, value, ex=None, nx=False):
        if self.fail:
            raise RedisConnectionError("down")
        if nx and key in self.data:
            return None
        self.data[key] = ex
        return True

    async def exists(self, key):
        if self.fail:
            raise RedisConnectionError("down")
        return int(key in self.data)


class TestRedisStore:
    async def test_sets_key_with_ttl_until_expiry(self):
        client = RecordingRedis()
        store = RedisTokenRevocationStore(client)
        exp = datetime.now(timezone.utc) + timedelta(seconds=120)
        assert await store.revoke("abc", exp) is True
        assert await store.revoke("abc", exp) is False
        assert await store.is_revoked("abc")
        ttl = client.data["auth:revoked_jti:abc"]
        assert 119 <= ttl <= 120

    async def test_already_expired_token_is_not_stored(self):
        client = RecordingRedis()
        store = RedisTokenRevocationStore(client)
        assert await store.revoke("abc", datetime.now(timezone.utc) - timedelta(seconds=5)) is True
        assert client.data == {}

    async def test_redis_errors_become_store_errors(self):
        store = RedisTokenRevocationStore(RecordingRedis(fail=True))
        with pytest.raises(RevocationStoreError):
            await store.is_revoked("abc")
        with pytest.raises(RevocationStoreError):
            await store.revoke("abc", datetime.now(timezone.utc) + timedelta(minutes=1))


def test_auth_router_is_mounted_in_app():
    from backend.main import app

    paths = {route.path for route in app.routes}
    assert {"/api/auth/register", "/api/auth/login", "/api/auth/refresh", "/api/auth/logout"} <= paths

"""Unit tests for backend.services.auth_service (task 4.1, Requirement 10.5)."""

import uuid
from datetime import datetime, timedelta, timezone

import pytest
from jose import jwt

from backend.models.user import User, UserRole
from backend.services.auth_service import (
    ACCESS_TOKEN_TYPE,
    REFRESH_TOKEN_TYPE,
    AuthService,
    InvalidTokenError,
    UserNotFoundError,
    hash_password,
    verify_password,
)

SECRET = "test-secret-key-for-unit-tests-only"


@pytest.fixture
def auth() -> AuthService:
    return AuthService(SECRET, "HS256", access_token_expire_minutes=15, refresh_token_expire_days=7)


def make_user(role: UserRole = UserRole.STUDENT) -> User:
    return User(
        id=uuid.uuid4(),
        email="s@example.com",
        password_hash="x",
        full_name="S",
        role=role,
    )


class FakeSession:
    """Minimal stand-in for AsyncSession.get used by the service."""

    def __init__(self, *users: User):
        self.users = {u.id: u for u in users}

    async def get(self, model, key):
        return self.users.get(key)


# --------------------------------------------------------------------- #
# Password hashing
# --------------------------------------------------------------------- #
class TestPasswordHashing:
    def test_hash_and_verify(self):
        h = hash_password("correct horse")
        assert h.startswith("$2")
        assert h != "correct horse"
        assert verify_password("correct horse", h)
        assert not verify_password("wrong horse", h)

    def test_hashes_are_salted(self):
        assert hash_password("same") != hash_password("same")

    def test_rejects_empty_and_oversize(self):
        with pytest.raises(ValueError):
            hash_password("")
        with pytest.raises(ValueError):
            hash_password("a" * 73)

    def test_verify_handles_bad_input(self):
        assert not verify_password("pw", "not-a-hash")
        assert not verify_password("", hash_password("pw"))
        assert not verify_password("a" * 73, hash_password("a" * 72))


# --------------------------------------------------------------------- #
# Token creation and verification
# --------------------------------------------------------------------- #
class TestTokens:
    def test_access_token_roundtrip(self, auth):
        uid = uuid.uuid4()
        payload = auth.verify_token(auth.create_access_token(uid, UserRole.TEACHER))
        assert payload.user_id == uid
        assert payload.role == UserRole.TEACHER
        assert payload.token_type == ACCESS_TOKEN_TYPE
        lifetime = payload.expires_at - payload.issued_at
        assert lifetime == timedelta(minutes=15)

    def test_refresh_token_roundtrip(self, auth):
        uid = uuid.uuid4()
        payload = auth.verify_token(auth.create_refresh_token(uid), REFRESH_TOKEN_TYPE)
        assert payload.user_id == uid
        assert payload.role is None
        assert payload.expires_at - payload.issued_at == timedelta(days=7)

    def test_tokens_have_unique_jti(self, auth):
        uid = uuid.uuid4()
        a = auth.verify_token(auth.create_access_token(uid, "student"))
        b = auth.verify_token(auth.create_access_token(uid, "student"))
        assert a.jti != b.jti

    def test_token_type_is_enforced(self, auth):
        uid = uuid.uuid4()
        with pytest.raises(InvalidTokenError):
            auth.verify_token(auth.create_refresh_token(uid), ACCESS_TOKEN_TYPE)
        with pytest.raises(InvalidTokenError):
            auth.verify_token(auth.create_access_token(uid, "student"), REFRESH_TOKEN_TYPE)

    def test_wrong_secret_rejected(self, auth):
        token = AuthService("other-secret").create_access_token(uuid.uuid4(), "student")
        with pytest.raises(InvalidTokenError):
            auth.verify_token(token)

    def test_expired_token_rejected(self, auth):
        past = datetime.now(timezone.utc) - timedelta(minutes=5)
        token = jwt.encode(
            {"sub": str(uuid.uuid4()), "type": "access", "role": "student",
             "jti": "x", "iat": past - timedelta(minutes=1), "exp": past},
            SECRET, algorithm="HS256",
        )
        with pytest.raises(InvalidTokenError):
            auth.verify_token(token)

    def test_malformed_claims_rejected(self, auth):
        now = datetime.now(timezone.utc)
        token = jwt.encode(
            {"sub": "not-a-uuid", "type": "access", "role": "student",
             "jti": "x", "iat": now, "exp": now + timedelta(minutes=5)},
            SECRET, algorithm="HS256",
        )
        with pytest.raises(InvalidTokenError):
            auth.verify_token(token)

    def test_garbage_and_empty_rejected(self, auth):
        for bad in ("", "abc.def.ghi"):
            with pytest.raises(InvalidTokenError):
                auth.verify_token(bad)

    def test_empty_secret_not_allowed(self):
        with pytest.raises(ValueError):
            AuthService("")


# --------------------------------------------------------------------- #
# User extraction and refresh
# --------------------------------------------------------------------- #
class TestUserExtractionAndRefresh:
    async def test_get_user_from_token(self, auth):
        user = make_user()
        token = auth.create_access_token(user.id, user.role)
        assert await auth.get_user_from_token(FakeSession(user), token) is user

    async def test_get_user_missing(self, auth):
        token = auth.create_access_token(uuid.uuid4(), "student")
        with pytest.raises(UserNotFoundError):
            await auth.get_user_from_token(FakeSession(), token)

    async def test_refresh_issues_new_pair_with_current_role(self, auth):
        user = make_user(UserRole.STUDENT)
        old = auth.create_token_pair(user)
        user.role = UserRole.TEACHER  # role changed since login

        new = await auth.refresh_tokens(FakeSession(user), old.refresh_token)

        assert new.refresh_token != old.refresh_token
        assert new.expires_in == 15 * 60
        access = auth.verify_token(new.access_token)
        assert access.user_id == user.id
        assert access.role == UserRole.TEACHER
        auth.verify_token(new.refresh_token, REFRESH_TOKEN_TYPE)

    async def test_refresh_rejects_access_token(self, auth):
        user = make_user()
        with pytest.raises(InvalidTokenError):
            await auth.refresh_tokens(FakeSession(user), auth.create_access_token(user.id, user.role))

    async def test_refresh_rejects_deleted_user(self, auth):
        token = auth.create_refresh_token(uuid.uuid4())
        with pytest.raises(UserNotFoundError):
            await auth.refresh_tokens(FakeSession(), token)

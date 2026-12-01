"""Unit tests for RBAC and auth dependencies (task 4.2, Requirements 10.5, 9.3)."""

import uuid

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from backend.api.dependencies import get_current_user, require_permission
from backend.core.permissions import (
    ROLE_PERMISSIONS,
    Permission,
    Role,
    get_permissions,
    has_permission,
)
from backend.database.base import get_db_session
from backend.models.user import User, UserRole
from backend.services.auth_service import AuthService, get_auth_service
from backend.services.token_revocation import (
    InMemoryTokenRevocationStore,
    get_token_revocation_store,
)

SECRET = "test-secret-key-for-unit-tests-only"


# --------------------------------------------------------------------- #
# Role / permission mapping
# --------------------------------------------------------------------- #
class TestRolePermissions:
    def test_role_reuses_user_role(self):
        assert Role is UserRole
        assert {r.value for r in Role} == {"student", "teacher", "admin"}

    def test_every_role_is_mapped(self):
        assert set(ROLE_PERMISSIONS) == set(Role)

    def test_student_permissions(self):
        assert get_permissions(Role.STUDENT) == {
            Permission.READ_OWN_DATA,
            Permission.WRITE_OWN_DATA,
        }

    def test_teacher_gets_aggregates_but_not_individual_student_data(self):
        # Requirement 9.3: teachers see class aggregates only.
        assert has_permission(Role.TEACHER, Permission.READ_CLASS_ANALYTICS)
        assert has_permission(Role.TEACHER, Permission.MANAGE_CLASSES)
        assert not has_permission(Role.TEACHER, Permission.READ_STUDENT_DATA)
        assert not has_permission(Role.TEACHER, Permission.ADMIN_ACCESS)

    def test_admin_has_all_permissions(self):
        assert get_permissions(Role.ADMIN) == frozenset(Permission)

    def test_string_roles_and_unknown_roles(self):
        assert has_permission("teacher", Permission.MANAGE_CLASSES)
        assert get_permissions("superuser") == frozenset()
        assert get_permissions(None) == frozenset()

    def test_mapping_is_read_only(self):
        with pytest.raises(TypeError):
            ROLE_PERMISSIONS[Role.STUDENT] = frozenset(Permission)  # type: ignore[index]


# --------------------------------------------------------------------- #
# Dependencies via a small FastAPI app
# --------------------------------------------------------------------- #
class FakeSession:
    def __init__(self, *users: User):
        self.users = {u.id: u for u in users}

    async def get(self, model, key):
        return self.users.get(key)


def make_user(role: UserRole) -> User:
    return User(
        id=uuid.uuid4(), email=f"{role.value}@example.com",
        password_hash="x", full_name="U", role=role,
    )


@pytest.fixture
def auth() -> AuthService:
    return AuthService(SECRET, "HS256", access_token_expire_minutes=15)


@pytest.fixture
def users() -> dict[UserRole, User]:
    return {role: make_user(role) for role in UserRole}


@pytest.fixture
def client(auth, users) -> TestClient:
    app = FastAPI()
    session = FakeSession(*users.values())

    async def override_db():
        yield session

    app.dependency_overrides[get_db_session] = override_db
    app.dependency_overrides[get_auth_service] = lambda: auth
    store = InMemoryTokenRevocationStore()
    app.dependency_overrides[get_token_revocation_store] = lambda: store

    @app.get("/me")
    async def me(current_user: User = Depends(get_current_user)):
        return {"id": str(current_user.id)}

    @app.get("/classes/{class_id}/analytics")
    @require_permission(Permission.READ_CLASS_ANALYTICS)
    async def class_analytics(class_id: str, current_user: User = Depends(get_current_user)):
        return {"class_id": class_id}

    @app.get("/students/{student_id}")
    @require_permission(Permission.READ_STUDENT_DATA)
    async def student_detail(student_id: str, current_user: User = Depends(get_current_user)):
        return {"student_id": student_id}

    return TestClient(app)


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


class TestGetCurrentUser:
    def test_valid_token_returns_user(self, client, auth, users):
        user = users[UserRole.STUDENT]
        resp = client.get("/me", headers=bearer(auth.create_access_token(user.id, user.role)))
        assert resp.status_code == 200
        assert resp.json() == {"id": str(user.id)}

    @pytest.mark.parametrize(
        "headers",
        [{}, {"Authorization": "Bearer not-a-jwt"}, {"Authorization": "Basic abc"}],
    )
    def test_missing_or_bad_credentials_give_401(self, client, headers):
        resp = client.get("/me", headers=headers)
        assert resp.status_code == 401
        assert resp.headers["WWW-Authenticate"] == "Bearer"
        assert resp.json() == {"detail": "Could not validate credentials"}

    def test_refresh_token_is_rejected(self, client, auth, users):
        token = auth.create_refresh_token(users[UserRole.STUDENT].id)
        resp = client.get("/me", headers=bearer(token))
        assert resp.status_code == 401

    def test_token_signed_with_other_key_is_rejected(self, client, users):
        other = AuthService("a-different-secret", "HS256")
        user = users[UserRole.STUDENT]
        resp = client.get("/me", headers=bearer(other.create_access_token(user.id, user.role)))
        assert resp.status_code == 401

    def test_deleted_user_gives_same_401(self, client, auth):
        token = auth.create_access_token(uuid.uuid4(), UserRole.STUDENT)
        resp = client.get("/me", headers=bearer(token))
        assert resp.status_code == 401
        assert resp.json() == {"detail": "Could not validate credentials"}


class TestRequirePermission:
    @pytest.mark.parametrize(
        "role, analytics, student",
        [
            (UserRole.STUDENT, 403, 403),
            (UserRole.TEACHER, 200, 403),
            (UserRole.ADMIN, 200, 200),
        ],
    )
    def test_access_by_role(self, client, auth, users, role, analytics, student):
        user = users[role]
        headers = bearer(auth.create_access_token(user.id, user.role))
        assert client.get("/classes/c1/analytics", headers=headers).status_code == analytics
        assert client.get("/students/s1", headers=headers).status_code == student

    def test_forbidden_response_is_generic(self, client, auth, users):
        user = users[UserRole.STUDENT]
        resp = client.get("/students/s1", headers=bearer(auth.create_access_token(user.id, user.role)))
        assert resp.json() == {"detail": "Insufficient permissions"}

    def test_uses_current_db_role_not_token_claim(self, client, auth, users):
        # Token says admin, but the stored user is a student.
        user = users[UserRole.STUDENT]
        resp = client.get("/students/s1", headers=bearer(auth.create_access_token(user.id, UserRole.ADMIN)))
        assert resp.status_code == 403

    def test_unauthenticated_gets_401_not_403(self, client):
        assert client.get("/classes/c1/analytics").status_code == 401

    def test_decorator_validates_usage(self):
        with pytest.raises(ValueError):
            require_permission()
        with pytest.raises(TypeError):
            @require_permission(Permission.READ_OWN_DATA)
            async def no_user_param():
                return None
        with pytest.raises(TypeError):
            @require_permission(Permission.READ_OWN_DATA)
            def sync_endpoint(current_user=None):
                return None

    async def test_direct_call_without_user_is_401(self):
        from fastapi import HTTPException

        @require_permission(Permission.READ_OWN_DATA)
        async def endpoint(current_user=None):
            return "ok"

        with pytest.raises(HTTPException) as exc:
            await endpoint(current_user=None)
        assert exc.value.status_code == 401

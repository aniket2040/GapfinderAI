"""Security tests against the real application (task 25.4, Req 10.3-10.6).

Requests go through ``create_app()``: real routers, real auth (register and
login issue real JWTs), real permission checks, real middleware (rate limiting,
CORS, security headers). Only infrastructure is replaced: an in-memory SQLite
database, an in-memory token revocation store, local temp file storage and
in-memory task/assistant back ends.

Covers: authentication bypass attempts, role escalation and cross-user access,
input validation through the API (XSS, SQL-injection-looking strings, oversized
and malformed bodies, unknown fields, bad uploads), CORS and security headers
on the real app, and rate limiting of the real auth routes.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, AsyncIterator, Optional

import httpx
import pytest
import pytest_asyncio
from fastapi import Depends
from fastapi.routing import APIRoute
from jose import jwt
from sqlalchemy import MetaData, func, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.pool import StaticPool

from backend.ai.assistant_service import Assistant
from backend.ai.plan_generator import RevisionPlanGenerator
from backend.api.routes.assistant import MAX_QUESTION_CHARS
from backend.core.config import settings
from backend.database.base import Base, get_db_session
from backend.infrastructure.file_storage import LocalFileStorage, get_file_storage
from backend.main import create_app
from backend.models.analytics import PlanStatus, RevisionPlan
from backend.models.classroom import Classroom
from backend.models.document import Document
from backend.models.user import User, UserRole
from backend.services.assistant_service import get_assistant
from backend.services.auth_service import AuthService, get_auth_service
from backend.services.plan_service import get_plan_generator
from backend.services.processing_jobs import (
    InMemoryProcessingJobDispatcher,
    get_processing_job_dispatcher,
)
from backend.services.quiz_service import get_quiz_generator
from backend.services.task_service import (
    InMemoryTaskBackend,
    InMemoryTaskOwnershipStore,
    TaskService,
    get_task_service,
)
from backend.services.token_revocation import (
    InMemoryTokenRevocationStore,
    RevocationStoreError,
    TokenRevocationStore,
    get_token_revocation_store,
)
from backend.workers.tasks import TASK_GENERATE_QUIZ
from tests.unit.test_assistant_workflow import ScriptedEngine
from tests.unit.test_attempt_service import seed_quiz
from tests.unit.test_evaluation_strategies import FakeChatModel

PASSWORD = "correct horse battery"
UPLOAD_URL = "/api/materials/upload"
UNAUTHORIZED = {"detail": "Could not validate credentials"}
SCRIPT = "<script>alert(1)</script>"
ESCAPED_SCRIPT = "&lt;script&gt;alert(1)&lt;/script&gt;"
SQLI = "'; DROP TABLE users; --"

TXT = b"Unit 1: Algebra\nUnit 2: Calculus\n"
PDF = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\ntrailer\n<< >>\n%%EOF\n"

# Endpoints that are reachable without a token
PUBLIC_PATHS = {
    ("POST", "/api/auth/register"),
    ("POST", "/api/auth/login"),
    ("POST", "/api/auth/refresh"),
}


@compiles(JSONB, "sqlite")
def _jsonb_as_json_on_sqlite(type_, compiler, **kw):  # pragma: no cover - DDL hook
    return "JSON"


def _sqlite_metadata() -> MetaData:
    metadata = MetaData()
    for name, source in Base.metadata.tables.items():
        if name == "audit_logs":
            continue
        table = source.to_metadata(metadata)
        table.c.id.server_default = None
        if "metadata" in table.c:
            table.c.metadata.server_default = None
        for index in list(table.indexes):
            if index.dialect_options["postgresql"].get("using") == "gin":
                table.indexes.discard(index)
    return metadata


async def _no_sleep(_delay: float) -> None:
    return None


class FailingRevocationStore(TokenRevocationStore):
    async def revoke(self, jti, expires_at):
        raise RevocationStoreError("down")

    async def is_revoked(self, jti):
        raise RevocationStoreError("down")


# --------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------- #
class Env:
    def __init__(self, app, client, factory, storage, tasks, tmp_path) -> None:
        self.app = app
        self.client = client
        self.factory = factory
        self.storage = storage
        self.tasks = tasks
        self.tmp_path = tmp_path
        self.auth: AuthService = get_auth_service()

    async def account(self, name: str, role: str = "student") -> SimpleNamespace:
        """Register and log in through the API."""
        email = f"{name}-{uuid.uuid4().hex[:8]}@example.com"
        resp = await self.client.post("/api/auth/register", json={
            "email": email, "password": PASSWORD, "full_name": name.title(), "role": role})
        assert resp.status_code == 201, resp.text
        user_id = uuid.UUID(resp.json()["id"])
        resp = await self.client.post("/api/auth/login",
                                      json={"email": email, "password": PASSWORD})
        assert resp.status_code == 200, resp.text
        tokens = resp.json()
        return SimpleNamespace(
            id=user_id, email=email, access=tokens["access_token"],
            refresh=tokens["refresh_token"],
            headers={"Authorization": f"Bearer {tokens['access_token']}"},
        )

    def token(self, user_id: Any, role: UserRole = UserRole.STUDENT) -> dict[str, str]:
        return bearer(self.auth.create_access_token(user_id, role))

    async def delete_user(self, user_id: uuid.UUID) -> None:
        async with self.factory() as session:
            await session.delete(await session.get(User, user_id))
            await session.commit()

    async def count(self, model) -> int:
        async with self.factory() as session:
            return await session.scalar(select(func.count()).select_from(model))

    async def upload(self, headers, filename, content, content_type="application/octet-stream",
                     document_type="notes", metadata: Optional[str] = None) -> httpx.Response:
        data = {"document_type": document_type}
        if metadata is not None:
            data["metadata"] = metadata
        return await self.client.post(UPLOAD_URL, headers=headers, data=data,
                                      files={"file": (filename, content, content_type)})

    def stored_files(self) -> list:
        root = self.storage.root
        return [p for p in root.rglob("*") if p.is_file()] if root.exists() else []

    def limits(self, enabled: bool) -> None:
        self.app.state.limiter.reset()
        self.app.state.limiter.enabled = enabled


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@asynccontextmanager
async def build_env(tmp_path) -> AsyncIterator[Env]:
    engine = create_async_engine("sqlite+aiosqlite://", poolclass=StaticPool,
                                 connect_args={"check_same_thread": False})
    async with engine.begin() as conn:
        await conn.run_sync(_sqlite_metadata().create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession,
                                 expire_on_commit=False, autoflush=False)
    app = create_app()
    storage = LocalFileStorage(tmp_path / "uploads")
    dispatcher = InMemoryProcessingJobDispatcher()
    revocations = InMemoryTokenRevocationStore()
    tasks = TaskService(InMemoryTaskOwnershipStore(), InMemoryTaskBackend(), ttl_seconds=600)

    async def override_db() -> AsyncIterator[AsyncSession]:
        async with factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    async def override_assistant(session: AsyncSession = Depends(get_db_session)) -> Assistant:
        return Assistant(session, ScriptedEngine([], FakeChatModel()),
                         sleep=_no_sleep, max_attempts=1)

    async def override_plans(session: AsyncSession = Depends(get_db_session)):
        return RevisionPlanGenerator(session, sleep=_no_sleep)

    app.dependency_overrides.update({
        get_db_session: override_db,
        get_token_revocation_store: lambda: revocations,
        get_file_storage: lambda: storage,
        get_processing_job_dispatcher: lambda: dispatcher,
        get_task_service: lambda: tasks,
        get_assistant: override_assistant,
        get_plan_generator: override_plans,
        get_quiz_generator: lambda: object(),
    })
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
    try:
        yield Env(app, client, factory, storage, tasks, tmp_path)
    finally:
        await client.aclose()
        await engine.dispose()


@pytest_asyncio.fixture
async def env(tmp_path) -> AsyncIterator[Env]:
    async with build_env(tmp_path) as e:
        yield e


@pytest_asyncio.fixture
async def limited(tmp_path, monkeypatch) -> AsyncIterator[Env]:
    """App with small rate limits. The limiter starts disabled so test setup
    (register/login) does not use up the budget; call ``limits(True)``."""
    for name, value in (("RATE_LIMIT_ENABLED", True), ("RATE_LIMIT_DEFAULT", "3/minute"),
                        ("RATE_LIMIT_LOGIN", "2/minute"), ("RATE_LIMIT_REGISTER", "1/minute"),
                        ("RATE_LIMIT_REFRESH", "2/minute")):
        monkeypatch.setattr(settings, name, value)
    async with build_env(tmp_path) as e:
        e.limits(False)
        yield e


# --------------------------------------------------------------------- #
# Token crafting helpers
# --------------------------------------------------------------------- #
def _b64(data: dict) -> str:
    raw = json.dumps(data, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _unb64(part: str) -> dict:
    return json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))


def claims_for(user_id: Any, **overrides) -> dict:
    now = int(time.time())
    claims = {"sub": str(user_id), "type": "access", "jti": uuid.uuid4().hex,
              "iat": now, "exp": now + 900, "role": "student"}
    claims.update(overrides)
    return {k: v for k, v in claims.items() if v is not None}


def signed(claims: dict, key: Optional[str] = None, algorithm: str = "HS256") -> str:
    secret = get_auth_service().secret_key if key is None else key
    return jwt.encode(claims, secret, algorithm=algorithm)


# =====================================================================
# 1. Authentication bypass
# =====================================================================
def _protected_routes() -> list[tuple[str, str]]:
    app = create_app()
    routes = []
    for route in app.routes:
        if not isinstance(route, APIRoute) or not route.path.startswith("/api/"):
            continue
        for method in sorted(route.methods - {"HEAD", "OPTIONS"}):
            if (method, route.path) not in PUBLIC_PATHS:
                routes.append((method, route.path))
    return routes


PROTECTED = _protected_routes()


def _fill(path: str) -> str:
    out = path
    while "{" in out:
        start, end = out.index("{"), out.index("}")
        out = out[:start] + str(uuid.uuid4()) + out[end + 1:]
    return out


def test_every_api_router_has_protected_routes():
    prefixes = {"materials", "quizzes", "attempts", "gaps", "plans", "assistant",
                "dashboard", "teacher", "tasks"}
    assert prefixes <= {path.split("/")[2] for _, path in PROTECTED}
    assert len(PROTECTED) >= 30


class TestEveryProtectedRouteRequiresAuthentication:
    @pytest.mark.parametrize("method,path", PROTECTED)
    async def test_missing_token_is_401(self, env, method, path):
        resp = await env.client.request(method, _fill(path))
        assert resp.status_code == 401, f"{method} {path}"
        assert resp.json() == UNAUTHORIZED
        assert resp.headers["www-authenticate"] == "Bearer"

    @pytest.mark.parametrize("method,path", PROTECTED)
    async def test_garbage_token_with_bad_body_is_still_401(self, env, method, path):
        # Authentication runs before body validation: no 422 hints without a login.
        resp = await env.client.request(
            method, _fill(path), headers=bearer("not.a.jwt"), json={"unexpected": 1})
        assert resp.status_code == 401, f"{method} {path}"


class TestMalformedCredentials:
    @pytest.mark.parametrize("header", [
        "Bearer", "Bearer ", "Basic dXNlcjpwYXNz", "Token abc", "Digest abc",
        "Bearer a b", "Bearer " + "A" * 20_000, "null", "undefined",
    ])
    async def test_malformed_authorization_header(self, env, header):
        resp = await env.client.get("/api/plans", headers={"Authorization": header})
        assert resp.status_code == 401
        assert resp.json() == UNAUTHORIZED

    async def test_valid_token_without_scheme_is_rejected(self, env):
        user = await env.account("alice")
        resp = await env.client.get("/api/plans", headers={"Authorization": user.access})
        assert resp.status_code == 401

    async def test_token_in_query_string_or_cookie_is_ignored(self, env):
        user = await env.account("alice")
        for kwargs in ({"params": {"access_token": user.access, "token": user.access}},
                       {"cookies": {"access_token": user.access, "session": user.access}},
                       {"headers": {"X-Access-Token": user.access, "X-Auth-Token": user.access}}):
            resp = await env.client.get("/api/plans", **kwargs)
            assert resp.status_code == 401, kwargs

    async def test_valid_token_works(self, env):
        user = await env.account("alice")
        assert (await env.client.get("/api/plans", headers=user.headers)).status_code == 200


class TestForgedAndInvalidTokens:
    async def test_expired_token(self, env):
        user = await env.account("alice")
        token = signed(claims_for(user.id, exp=int(time.time()) - 5, iat=int(time.time()) - 900))
        resp = await env.client.get("/api/plans", headers=bearer(token))
        assert resp.status_code == 401 and resp.json() == UNAUTHORIZED

    async def test_token_not_yet_valid(self, env):
        user = await env.account("alice")
        token = signed(claims_for(user.id, nbf=int(time.time()) + 3600))
        assert (await env.client.get("/api/plans", headers=bearer(token))).status_code == 401

    async def test_token_signed_with_wrong_key(self, env):
        user = await env.account("alice")
        token = signed(claims_for(user.id), key="not-the-server-secret-key-at-all")
        assert (await env.client.get("/api/plans", headers=bearer(token))).status_code == 401

    async def test_token_signed_with_empty_key(self, env):
        user = await env.account("alice")
        token = signed(claims_for(user.id), key="")
        assert (await env.client.get("/api/plans", headers=bearer(token))).status_code == 401

    @pytest.mark.parametrize("alg", ["none", "None", "NONE", "nOnE"])
    async def test_alg_none_token(self, env, alg):
        user = await env.account("alice")
        claims = claims_for(user.id, role="admin")
        for signature in ("", "abc"):
            token = f"{_b64({'alg': alg, 'typ': 'JWT'})}.{_b64(claims)}.{signature}"
            resp = await env.client.get("/api/plans", headers=bearer(token))
            assert resp.status_code == 401, (alg, signature)

    async def test_token_with_stripped_signature(self, env):
        user = await env.account("alice")
        head, payload, _ = user.access.split(".")
        resp = await env.client.get("/api/plans", headers=bearer(f"{head}.{payload}."))
        assert resp.status_code == 401

    @pytest.mark.parametrize("algorithm", ["HS384", "HS512"])
    async def test_other_hmac_algorithm_with_the_right_secret_is_rejected(self, env, algorithm):
        # The server only accepts its configured algorithm (no algorithm confusion).
        user = await env.account("alice")
        token = signed(claims_for(user.id), algorithm=algorithm)
        assert (await env.client.get("/api/plans", headers=bearer(token))).status_code == 401

    @pytest.mark.parametrize("change", [
        {"sub": "other-user"}, {"role": "admin"}, {"role": "teacher"}, {"exp": 4_102_444_800},
    ])
    async def test_tampered_payload_with_original_signature(self, env, change):
        victim = await env.account("alice")
        attacker = await env.account("mallory")
        head, payload, signature = attacker.access.split(".")
        claims = _unb64(payload)
        claims.update({"sub": str(victim.id)} if "sub" in change else change)
        forged = f"{head}.{_b64(claims)}.{signature}"
        resp = await env.client.get("/api/plans", headers=bearer(forged))
        assert resp.status_code == 401

    async def test_tampered_signature(self, env):
        user = await env.account("alice")
        head, payload, signature = user.access.split(".")
        flipped = ("A" if signature[0] != "A" else "B") + signature[1:]
        resp = await env.client.get("/api/plans", headers=bearer(f"{head}.{payload}.{flipped}"))
        assert resp.status_code == 401

    @pytest.mark.parametrize("missing", ["sub", "jti", "iat", "exp", "type", "role"])
    async def test_validly_signed_token_missing_a_claim(self, env, missing):
        user = await env.account("alice")
        token = signed(claims_for(user.id, **{missing: None}))
        resp = await env.client.get("/api/plans", headers=bearer(token))
        assert resp.status_code == 401, missing

    @pytest.mark.parametrize("claims", [
        {"sub": "not-a-uuid"}, {"sub": 12345}, {"role": "superadmin"}, {"role": ["admin"]},
        {"type": "ACCESS"}, {"type": ["access"]}, {"jti": {"a": 1}},
    ])
    async def test_validly_signed_token_with_bad_claim_values(self, env, claims):
        user = await env.account("alice")
        token = signed(claims_for(user.id, **claims))
        resp = await env.client.get("/api/plans", headers=bearer(token))
        assert resp.status_code == 401, claims

    async def test_token_for_unknown_user(self, env):
        token = env.auth.create_access_token(uuid.uuid4(), UserRole.ADMIN)
        resp = await env.client.get("/api/plans", headers=bearer(token))
        assert resp.status_code == 401 and resp.json() == UNAUTHORIZED

    async def test_all_failures_look_the_same(self, env):
        user = await env.account("alice")
        tokens = [
            "", "junk", signed(claims_for(user.id), key="wrong-secret-key-material-here"),
            signed(claims_for(user.id, exp=int(time.time()) - 5)),
            env.auth.create_access_token(uuid.uuid4(), UserRole.STUDENT),  # deleted user
            user.refresh,  # wrong token type
        ]
        seen = set()
        for token in tokens:
            resp = await env.client.get("/api/plans", headers=bearer(token) if token else {})
            seen.add((resp.status_code, json.dumps(resp.json()), resp.headers["www-authenticate"]))
        assert len(seen) == 1


class TestTokenTypeConfusion:
    async def test_refresh_token_as_access_token(self, env):
        user = await env.account("alice")
        resp = await env.client.get("/api/plans", headers=bearer(user.refresh))
        assert resp.status_code == 401

    async def test_access_token_as_refresh_token(self, env):
        user = await env.account("alice")
        resp = await env.client.post("/api/auth/refresh", json={"refresh_token": user.access})
        assert resp.status_code == 401
        assert resp.json() == {"detail": "Invalid or expired refresh token"}

    async def test_forged_refresh_token(self, env):
        victim = await env.account("alice")
        forged = signed(claims_for(victim.id, type="refresh", role=None),
                        key="attacker-controlled-secret-key")
        resp = await env.client.post("/api/auth/refresh", json={"refresh_token": forged})
        assert resp.status_code == 401

    async def test_refresh_token_cannot_logout(self, env):
        user = await env.account("alice")
        resp = await env.client.post("/api/auth/logout", headers=bearer(user.refresh))
        assert resp.status_code == 401


class TestRevokedAndDeletedAccounts:
    async def test_logged_out_access_token_is_rejected_everywhere(self, env):
        user = await env.account("alice")
        assert (await env.client.get("/api/plans", headers=user.headers)).status_code == 200
        out = await env.client.post("/api/auth/logout", headers=user.headers,
                                    json={"refresh_token": user.refresh})
        assert out.status_code == 204
        for method, path in (("GET", "/api/plans"), ("GET", "/api/assistant/sessions"),
                             ("GET", f"/api/tasks/{uuid.uuid4().hex}"),
                             ("POST", "/api/assistant/sessions")):
            resp = await env.client.request(method, path, headers=user.headers)
            assert resp.status_code == 401, (method, path)
        replay = await env.client.post("/api/auth/refresh", json={"refresh_token": user.refresh})
        assert replay.status_code == 401

    async def test_refresh_token_is_single_use(self, env):
        user = await env.account("alice")
        first = await env.client.post("/api/auth/refresh", json={"refresh_token": user.refresh})
        assert first.status_code == 200
        assert (await env.client.post(
            "/api/auth/refresh", json={"refresh_token": user.refresh})).status_code == 401

    async def test_concurrent_refresh_replay_yields_one_token_pair(self, env):
        user = await env.account("alice")
        responses = await asyncio.gather(*(
            env.client.post("/api/auth/refresh", json={"refresh_token": user.refresh})
            for _ in range(8)))
        assert sorted(r.status_code for r in responses) == [200] + [401] * 7

    async def test_deleted_user_token_is_rejected_and_cannot_refresh(self, env):
        user = await env.account("alice")
        await env.delete_user(user.id)
        assert (await env.client.get("/api/plans", headers=user.headers)).status_code == 401
        resp = await env.client.post("/api/auth/refresh", json={"refresh_token": user.refresh})
        assert resp.status_code == 401
        login = await env.client.post("/api/auth/login",
                                      json={"email": user.email, "password": PASSWORD})
        assert login.status_code == 401

    async def test_authentication_fails_closed_when_revocation_store_is_down(self, env):
        user = await env.account("alice")
        env.app.dependency_overrides[get_token_revocation_store] = lambda: FailingRevocationStore()
        resp = await env.client.get("/api/plans", headers=user.headers)
        assert resp.status_code == 503
        assert "redis" not in resp.text.lower()
        refresh = await env.client.post("/api/auth/refresh", json={"refresh_token": user.refresh})
        assert refresh.status_code == 503


class TestCredentialAttacks:
    @pytest.mark.parametrize("email,password", [
        ("' OR '1'='1", "x"), ("admin'--", "x"), ("a@b.com' OR 1=1 --", "' OR '1'='1"),
        (SQLI, SQLI), ("a" * 255, "x"),
    ])
    async def test_sql_injection_in_login_is_just_a_failed_login(self, env, email, password):
        await env.account("alice")
        resp = await env.client.post("/api/auth/login", json={"email": email, "password": password})
        assert resp.status_code == 401
        assert resp.json() == {"detail": "Incorrect email or password"}
        assert await env.count(User) == 1

    @pytest.mark.parametrize("body", [
        {"email": {"$ne": ""}, "password": {"$ne": ""}},
        {"email": ["a@b.com"], "password": "x"},
        {"email": "a@b.com", "password": None},
        {"email": "a@b.com", "password": 12345678},
        {"email": "a@b.com", "password": "x", "role": "admin"},
        {"email": "", "password": ""},
        {},
    ])
    async def test_login_rejects_bad_shapes(self, env, body):
        resp = await env.client.post("/api/auth/login", json=body)
        assert resp.status_code == 422

    async def test_unknown_user_and_wrong_password_are_indistinguishable(self, env):
        user = await env.account("alice")
        wrong = await env.client.post("/api/auth/login",
                                      json={"email": user.email, "password": "wrong password"})
        unknown = await env.client.post("/api/auth/login",
                                        json={"email": "nobody@example.com", "password": PASSWORD})
        assert (wrong.status_code, wrong.json()) == (unknown.status_code, unknown.json())

    @pytest.mark.parametrize("extra", [
        {"role": "admin"}, {"is_admin": True}, {"is_superuser": True}, {"id": str(uuid.uuid4())},
        {"password_hash": "x"}, {"metadata": {"role": "admin"}},
    ])
    async def test_registration_cannot_escalate_privileges(self, env, extra):
        body = {"email": "mallory@example.com", "password": PASSWORD,
                "full_name": "Mallory", **extra}
        resp = await env.client.post("/api/auth/register", json=body)
        assert resp.status_code == 422
        assert await env.count(User) == 0

    async def test_registered_default_role_is_student(self, env):
        user = await env.account("alice")
        async with env.factory() as session:
            assert (await session.get(User, user.id)).role == UserRole.STUDENT


# =====================================================================
# 2. Authorization: roles and ownership
# =====================================================================
TEACHER_ROUTES = [(m, p) for m, p in PROTECTED if p.startswith("/api/teacher/")]


class TestRoleEscalation:
    def test_there_are_teacher_routes(self):
        assert len(TEACHER_ROUTES) >= 7

    @pytest.mark.parametrize("method,path", TEACHER_ROUTES)
    async def test_student_is_forbidden_on_teacher_routes(self, env, method, path):
        student = await env.account("sam")
        # A valid body: request bodies are validated before the permission check.
        body = {"name": "x"} if path == "/api/teacher/classes" else {}
        resp = await env.client.request(method, _fill(path), headers=student.headers, json=body)
        assert resp.status_code == 403, f"{method} {path}"
        assert resp.json() == {"detail": "Insufficient permissions"}

    @pytest.mark.parametrize("claimed", [UserRole.TEACHER, UserRole.ADMIN])
    async def test_role_claim_in_token_does_not_grant_access(self, env, claimed):
        # A valid signature over a "teacher"/"admin" role claim for a student account:
        # permissions come from the database, not the token.
        student = await env.account("sam")
        headers = env.token(student.id, claimed)
        for path in ("/api/teacher/classes", f"/api/teacher/classes/{uuid.uuid4()}/analytics"):
            assert (await env.client.get(path, headers=headers)).status_code == 403
        resp = await env.client.post("/api/teacher/classes", headers=headers, json={"name": "x"})
        assert resp.status_code == 403
        assert await env.count(Classroom) == 0

    async def test_role_change_applies_to_existing_token_at_once(self, env):
        user = await env.account("teddy", "teacher")
        assert (await env.client.get("/api/teacher/classes", headers=user.headers)).status_code == 200
        async with env.factory() as session:
            (await session.get(User, user.id)).role = UserRole.STUDENT
            await session.commit()
        assert (await env.client.get("/api/teacher/classes", headers=user.headers)).status_code == 403


def _same_error(a: httpx.Response, b: httpx.Response) -> bool:
    return (a.status_code, a.json()) == (b.status_code, b.json())


class TestCrossUserAccess:
    async def test_other_users_attempt(self, env):
        alice, bob = await env.account("alice"), await env.account("bob")
        async with env.factory() as session:
            quiz, questions = await seed_quiz(session, SimpleNamespace(id=alice.id))
        started = await env.client.post(f"/api/quizzes/{quiz.id}/attempts", headers=alice.headers)
        assert started.status_code in (200, 201), started.text
        attempt_id = started.json()["attempt_id"]
        assert (await env.client.get(f"/api/attempts/{attempt_id}",
                                     headers=alice.headers)).status_code == 200

        foreign = await env.client.get(f"/api/attempts/{attempt_id}", headers=bob.headers)
        missing = await env.client.get(f"/api/attempts/{uuid.uuid4()}", headers=bob.headers)
        assert foreign.status_code == 404 and _same_error(foreign, missing)

        answer = {"question_id": str(questions[0].id), "answer": "A"}
        resp = await env.client.post(f"/api/attempts/{attempt_id}/answers",
                                     headers=bob.headers, json=answer)
        assert resp.status_code == 404
        resp = await env.client.post(f"/api/quizzes/{quiz.id}/attempts", headers=bob.headers)
        assert resp.status_code == 404

    async def test_other_users_plan(self, env):
        alice, bob = await env.account("alice"), await env.account("bob")
        plan_id = uuid.uuid4()
        async with env.factory() as session:
            session.add(RevisionPlan(id=plan_id, user_id=alice.id, plan_data={},
                                     total_time_minutes=60, status=PlanStatus.ACTIVE,
                                     metadata_={}))
            await session.commit()
        activity = uuid.uuid4()
        random_plan = uuid.uuid4()
        for method, path, body in (
            ("GET", "/api/plans/{}", None),
            ("PUT", "/api/plans/{}", {"reanalyze": False}),
            ("POST", "/api/plans/{}/activities/" + str(activity) + "/complete", {}),
        ):
            foreign = await env.client.request(method, path.format(plan_id),
                                               headers=bob.headers, json=body)
            missing = await env.client.request(method, path.format(random_plan),
                                               headers=bob.headers, json=body)
            assert foreign.status_code == 404, (method, path)
            assert _same_error(foreign, missing)
        listing = await env.client.get("/api/plans", headers=bob.headers)
        assert listing.status_code == 200 and str(plan_id) not in listing.text

    async def test_other_users_assistant_session(self, env):
        alice, bob = await env.account("alice"), await env.account("bob")
        session_id = (await env.client.post("/api/assistant/sessions",
                                            headers=alice.headers)).json()["id"]
        history = f"/api/assistant/sessions/{session_id}/messages"
        assert (await env.client.get(history, headers=alice.headers)).status_code == 200
        foreign = await env.client.get(history, headers=bob.headers)
        missing = await env.client.get(f"/api/assistant/sessions/{uuid.uuid4()}/messages",
                                       headers=bob.headers)
        assert foreign.status_code == 404 and _same_error(foreign, missing)
        asked = await env.client.post(history, headers=bob.headers, json={"question": "hi?"})
        assert asked.status_code == 404
        listing = await env.client.get("/api/assistant/sessions", headers=bob.headers)
        assert listing.json()["sessions"] == []

    async def test_other_users_task(self, env):
        alice, bob = await env.account("alice"), await env.account("bob")
        submitted = await env.tasks.submit(TASK_GENERATE_QUIZ, alice.id)
        url = f"/api/tasks/{submitted.task_id}"
        assert (await env.client.get(url, headers=alice.headers)).status_code == 200
        foreign = await env.client.get(url, headers=bob.headers)
        missing = await env.client.get(f"/api/tasks/{uuid.uuid4().hex}", headers=bob.headers)
        assert foreign.status_code == 404 and _same_error(foreign, missing)
        cancel = await env.client.post(url + "/cancel", headers=bob.headers)
        assert cancel.status_code == 404
        # Bob's attempt did not cancel Alice's task
        assert (await env.client.get(url, headers=alice.headers)).json()["cancelled"] is False

    async def test_other_teachers_class(self, env):
        owner = await env.account("olga", "teacher")
        other = await env.account("otto", "teacher")
        created = await env.client.post("/api/teacher/classes", headers=owner.headers,
                                        json={"name": "Biology"})
        assert created.status_code == 201, created.text
        class_id = created.json()["id"]
        random_id = uuid.uuid4()
        base = "/api/teacher/classes/{}"
        for method, suffix, body in (
            ("GET", "/students", None), ("GET", "/analytics", None),
            ("GET", "/weak-topics", None), ("GET", "/reports", None),
            ("POST", "/enroll", {"emails": ["x@example.com"]}),
        ):
            foreign = await env.client.request(method, base.format(class_id) + suffix,
                                               headers=other.headers, json=body)
            missing = await env.client.request(method, base.format(random_id) + suffix,
                                               headers=other.headers, json=body)
            assert foreign.status_code == 404, suffix
            assert _same_error(foreign, missing), suffix
        listing = await env.client.get("/api/teacher/classes", headers=other.headers)
        assert listing.json()["classes"] == []


# =====================================================================
# 3. Input validation through the API
# =====================================================================
class TestRegistrationInput:
    def body(self, **overrides) -> dict:
        return {"email": f"u{uuid.uuid4().hex[:8]}@example.com", "password": PASSWORD,
                "full_name": "Alice", **overrides}

    async def test_xss_in_name_is_escaped_in_response_and_storage(self, env):
        resp = await env.client.post("/api/auth/register", json=self.body(full_name=SCRIPT))
        assert resp.status_code == 201
        assert resp.json()["full_name"] == ESCAPED_SCRIPT
        assert "<script" not in resp.text
        async with env.factory() as session:
            stored = (await session.execute(select(User))).scalar_one()
        assert stored.full_name == ESCAPED_SCRIPT

    @pytest.mark.parametrize("name", [
        '"><img src=x onerror=alert(1)>', "<svg/onload=alert(1)>", "javascript:alert(1)<b>",
    ])
    async def test_markup_never_survives_in_a_stored_name(self, env, name):
        resp = await env.client.post("/api/auth/register", json=self.body(full_name=name))
        assert resp.status_code == 201
        assert "<" not in resp.json()["full_name"] and ">" not in resp.json()["full_name"]

    async def test_control_characters_are_stripped_from_name(self, env):
        resp = await env.client.post("/api/auth/register",
                                     json=self.body(full_name="Al\x00ice\x07 \u202eSmith"))
        assert resp.status_code == 201
        assert resp.json()["full_name"] == "Alice Smith"

    @pytest.mark.parametrize("name", ["", "   ", "\x00\x00", "\u202e"])
    async def test_blank_name_is_rejected(self, env, name):
        resp = await env.client.post("/api/auth/register", json=self.body(full_name=name))
        assert resp.status_code == 422

    async def test_sql_text_in_name_is_stored_literally_and_tables_survive(self, env):
        resp = await env.client.post("/api/auth/register", json=self.body(full_name=SQLI))
        assert resp.status_code == 201
        assert resp.json()["full_name"] == SQLI
        assert await env.count(User) == 1

    @pytest.mark.parametrize("email", [
        "a'; DROP TABLE users;--@example.com", "not-an-email", "a@b", "a@@b.com",
        "<script>@example.com", "a b@example.com", "x" * 300 + "@example.com",
    ])
    async def test_bad_emails_are_rejected(self, env, email):
        resp = await env.client.post("/api/auth/register", json=self.body(email=email))
        assert resp.status_code == 422
        assert await env.count(User) == 0

    @pytest.mark.parametrize("overrides", [
        {"password": "short"}, {"password": "x" * 73}, {"password": "é" * 40},
        {"full_name": "n" * 256}, {"full_name": "<" * 100 + "x" * 200},
        {"password": None}, {"full_name": 123}, {"role": "root"}, {"role": ["student"]},
    ])
    async def test_out_of_range_fields_are_rejected(self, env, overrides):
        resp = await env.client.post("/api/auth/register", json=self.body(**overrides))
        assert resp.status_code == 422, overrides

    @pytest.mark.parametrize("kwargs", [
        {"content": b"{not json", "headers": {"content-type": "application/json"}},
        {"content": b"[]", "headers": {"content-type": "application/json"}},
        {"content": b'"text"', "headers": {"content-type": "application/json"}},
        {"content": b"null", "headers": {"content-type": "application/json"}},
        {"content": b"\xff\xfe\x00", "headers": {"content-type": "application/json"}},
        {"content": b"", "headers": {"content-type": "application/json"}},
        {"data": {"email": "a@b.com", "password": PASSWORD, "full_name": "A"}},
        {"content": b"email=a", "headers": {"content-type": "text/plain"}},
    ])
    async def test_malformed_bodies_are_4xx_not_500(self, env, kwargs):
        resp = await env.client.post("/api/auth/register", **kwargs)
        # FastAPI answers 400 for undecodable JSON and 422 for the rest.
        assert resp.status_code in (400, 422), kwargs
        assert await env.count(User) == 0

    async def test_deeply_nested_json_does_not_crash(self, env):
        nested = "[" * 5000 + "]" * 5000
        resp = await env.client.post("/api/auth/register", content=nested,
                                     headers={"content-type": "application/json"})
        assert resp.status_code in (400, 422)

    async def test_huge_field_is_rejected(self, env):
        big = "A" * 2_000_000
        resp = await env.client.post("/api/auth/login", json={"email": "a@b.com", "password": big})
        assert resp.status_code == 422
        resp = await env.client.post("/api/auth/refresh", json={"refresh_token": big})
        assert resp.status_code == 422
        resp = await env.client.post("/api/auth/register", json=self.body(full_name=big))
        assert resp.status_code == 422


class TestTeacherInput:
    async def create(self, env, headers, **body):
        return await env.client.post("/api/teacher/classes", headers=headers, json=body)

    async def test_xss_in_class_name_and_description_is_escaped(self, env):
        teacher = await env.account("tina", "teacher")
        resp = await self.create(env, teacher.headers, name=SCRIPT, description=SCRIPT + "\n" + SCRIPT)
        assert resp.status_code == 201, resp.text
        assert "<script" not in resp.text
        assert ESCAPED_SCRIPT in resp.json()["name"]
        listing = await env.client.get("/api/teacher/classes", headers=teacher.headers)
        assert "<script" not in listing.text

    @pytest.mark.parametrize("body", [
        {"name": ""}, {"name": "  "}, {"name": "n" * 201}, {"name": "x", "description": "d" * 2001},
        {"name": "x", "unknown": 1}, {"name": "x", "teacher_id": str(uuid.uuid4())},
        {"name": ["x"]}, {"name": None}, {},
    ])
    async def test_invalid_class_payloads(self, env, body):
        teacher = await env.account("tina", "teacher")
        resp = await self.create(env, teacher.headers, **body)
        assert resp.status_code in (400, 422), body
        listing = await env.client.get("/api/teacher/classes", headers=teacher.headers)
        assert listing.json()["classes"] == []

    @pytest.mark.parametrize("body", [
        {"student_ids": ["not-a-uuid"]}, {"student_ids": [str(uuid.uuid4())] * 101},
        {"emails": ["a@example.com"] * 101}, {"emails": "a@example.com"}, {"extra": 1},
        {"student_ids": [SQLI]},
    ])
    async def test_invalid_enroll_payloads(self, env, body):
        teacher = await env.account("tina", "teacher")
        class_id = (await self.create(env, teacher.headers, name="Bio")).json()["id"]
        resp = await env.client.post(f"/api/teacher/classes/{class_id}/enroll",
                                     headers=teacher.headers, json=body)
        assert resp.status_code == 422, body

    async def test_sql_text_in_enroll_emails_does_not_break_anything(self, env):
        teacher = await env.account("tina", "teacher")
        class_id = (await self.create(env, teacher.headers, name="Bio")).json()["id"]
        resp = await env.client.post(f"/api/teacher/classes/{class_id}/enroll",
                                     headers=teacher.headers,
                                     json={"emails": ["' OR 1=1 --", SQLI + "@example.com"]})
        assert resp.status_code < 500
        assert await env.count(User) == 1


class TestOtherEndpointInput:
    async def test_quiz_generate_rejects_bad_configuration(self, env):
        user = await env.account("alice")
        topic = str(uuid.uuid4())
        good = {"topic_ids": [topic], "question_count": 5}
        bad_bodies = [
            {**good, "question_count": 0}, {**good, "question_count": 10**9},
            {**good, "question_count": "5; DROP TABLE quizzes"}, {**good, "topic_ids": []},
            {**good, "topic_ids": [str(uuid.uuid4()) for _ in range(51)]},
            {**good, "topic_ids": ["1' OR '1'='1"]}, {**good, "topic_ids": topic},
            {**good, "title": "t" * 256}, {**good, "is_admin": True},
            {**good, "difficulty_distribution": {"easy": 0.9, "hard": 0.9}},
            {**good, "difficulty_distribution": {"nightmare": 1.0}},
            {**good, "question_type_distribution": {}},
            {"question_count": 5}, {},
        ]
        for body in bad_bodies:
            resp = await env.client.post("/api/quizzes/generate", headers=user.headers, json=body)
            assert resp.status_code == 422, body

    async def test_plan_generate_rejects_bad_configuration(self, env):
        user = await env.account("alice")
        for body in ({"time_available": 0}, {"time_available": -5}, {"time_available": 10**9},
                     {"time_available": "60 OR 1=1"}, {"time_available": 60, "daily_minutes": 0},
                     {"time_available": 60, "daily_minutes": 24 * 60 + 1},
                     {"time_available": 60, "exam_date": "tomorrow"},
                     {"time_available": 60, "gap_report_id": SQLI},
                     {"time_available": 60, "user_id": str(uuid.uuid4())}, {}):
            resp = await env.client.post("/api/plans/generate", headers=user.headers, json=body)
            assert resp.status_code == 422, body

    async def test_assistant_message_validation(self, env):
        user = await env.account("alice")
        session_id = (await env.client.post("/api/assistant/sessions",
                                            headers=user.headers)).json()["id"]
        url = f"/api/assistant/sessions/{session_id}/messages"
        for body in ({"question": ""}, {"question": "q" * (MAX_QUESTION_CHARS + 1)},
                     {"question": ["a"]}, {"question": "ok?", "role": "system"}, {}):
            resp = await env.client.post(url, headers=user.headers, json=body)
            assert resp.status_code == 422, body
        resp = await env.client.post("/api/assistant/sessions", headers=user.headers,
                                     json={"topic_id": SQLI})
        assert resp.status_code == 422

    async def test_answer_submission_validation(self, env):
        user = await env.account("alice")
        url = f"/api/attempts/{uuid.uuid4()}/answers"
        question = str(uuid.uuid4())
        for body in ({"question_id": question, "answer": ""},
                     {"question_id": question, "answer": "a" * 6001},
                     {"question_id": "x' OR '1'='1", "answer": "A"},
                     {"question_id": question, "answer": "A", "score": 1.0},
                     {"answer": "A"}, {"question_id": question}):
            resp = await env.client.post(url, headers=user.headers, json=body)
            assert resp.status_code == 422, body

    @pytest.mark.parametrize("bad_id", [
        "not-a-uuid", "1' OR '1'='1", "%3Cscript%3Ealert(1)%3C", "%00", "0" * 40])
    @pytest.mark.parametrize("template", [
        "/api/plans/{}", "/api/attempts/{}", "/api/assistant/sessions/{}/messages",
        "/api/gaps/topics/{}",
    ])
    async def test_malformed_path_ids_are_422_not_500(self, env, template, bad_id):
        user = await env.account("alice")
        resp = await env.client.get(template.format(bad_id), headers=user.headers)
        assert resp.status_code == 422, template

    async def test_path_traversal_ids_do_not_reach_other_routes(self, env):
        user = await env.account("alice")
        for path in ("/api/plans/../../auth/login", "/api/attempts/%2e%2e/%2e%2e/etc/passwd",
                     "/api/tasks/..%2f..%2fetc%2fpasswd"):
            resp = await env.client.get(path, headers=user.headers)
            assert resp.status_code in (404, 405, 422), path

    @pytest.mark.parametrize("query", [
        {"limit": -1}, {"limit": 10**9}, {"limit": "1; DROP TABLE x"}, {"offset": -5},
        {"topic_id": SQLI},
    ])
    async def test_bad_query_parameters_are_422(self, env, query):
        user = await env.account("alice")
        resp = await env.client.get("/api/assistant/sessions", headers=user.headers, params=query)
        assert resp.status_code == 422

    async def test_sql_text_in_plan_status_filter_is_rejected(self, env):
        user = await env.account("alice")
        resp = await env.client.get("/api/plans", headers=user.headers,
                                    params={"status": "active' OR '1'='1"})
        assert resp.status_code == 422


class TestUploadInput:
    async def test_executable_and_script_files_are_rejected(self, env):
        user = await env.account("alice")
        for name, content, ctype in (
            ("virus.exe", b"MZ\x90\x00", "application/x-msdownload"),
            ("page.html", b"<html><script>alert(1)</script></html>", "text/html"),
            ("shell.php", b"<?php system($_GET['c']); ?>", "application/x-php"),
            ("notes.txt.exe", TXT, "text/plain"),
            ("archive.zip", b"PK\x03\x04", "application/zip"),
        ):
            resp = await env.upload(user.headers, name, content, ctype)
            assert resp.status_code == 415, name
        assert env.stored_files() == [] and await env.count(Document) == 0

    async def test_dangerous_declared_type_is_rejected_even_with_good_name(self, env):
        user = await env.account("alice")
        for ctype in ("text/html", "image/png", "application/javascript", "image/svg+xml"):
            resp = await env.upload(user.headers, "notes.pdf", PDF, ctype)
            assert resp.status_code == 415, ctype
        assert env.stored_files() == []

    @pytest.mark.parametrize("name,content", [
        ("notes.pdf", b"<html><script>alert(1)</script></html>"),
        ("notes.pdf", b"MZ\x90\x00 this is an executable"),
        ("notes.docx", b"%PDF-1.4 not a zip"),
        ("notes.txt", b"\x89PNG\r\n\x1a\n\x00\x00binary"),
        ("notes.txt", b"\xff\xfe\xfd invalid utf-8"),
        ("notes.pdf", b""),
    ])
    async def test_content_must_match_the_declared_format(self, env, name, content):
        user = await env.account("alice")
        resp = await env.upload(user.headers, name, content)
        assert resp.status_code == 422, name
        assert env.stored_files() == [] and await env.count(Document) == 0

    @pytest.mark.parametrize("name", [
        "../../../etc/passwd.txt", "..\\..\\windows\\system32\\evil.txt",
        "/etc/cron.d/evil.txt", "C:\\evil.txt", "....//....//evil.txt",
    ])
    async def test_path_traversal_file_names_stay_inside_storage(self, env, name):
        user = await env.account("alice")
        resp = await env.upload(user.headers, name, TXT, "text/plain")
        assert resp.status_code == 202, resp.text
        assert "/" not in resp.json()["file_name"] and "\\" not in resp.json()["file_name"]
        outside = [p for p in env.tmp_path.rglob("*")
                   if p.is_file() and env.storage.root not in p.parents]
        assert outside == []
        assert len(env.stored_files()) >= 1

    async def test_markup_and_sql_in_file_name_is_escaped_or_inert(self, env):
        user = await env.account("alice")
        resp = await env.upload(user.headers, "<img src=x onerror=alert(1)>.txt", TXT, "text/plain")
        assert resp.status_code == 202, resp.text
        assert "<" not in resp.json()["file_name"]
        resp = await env.upload(user.headers, "x'; DROP TABLE documents; --.txt", TXT, "text/plain")
        assert resp.status_code == 202, resp.text
        assert await env.count(Document) == 2

    async def test_control_characters_in_file_name_are_rejected(self, env):
        user = await env.account("alice")
        # httpx percent-encodes control characters, so build the multipart body by hand.
        boundary = "XBOUNDARYX"
        body = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="document_type"\r\n\r\nnotes\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
            f'filename="evil.exe\x00.txt"\r\nContent-Type: text/plain\r\n\r\n'
        ).encode() + TXT + f"\r\n--{boundary}--\r\n".encode()
        resp = await env.client.post(
            UPLOAD_URL, content=body,
            headers={**user.headers, "content-type": f"multipart/form-data; boundary={boundary}"})
        assert resp.status_code in (415, 422), resp.text
        assert env.stored_files() == [] and await env.count(Document) == 0

    async def test_metadata_is_sanitized_and_limited(self, env):
        user = await env.account("alice")
        meta = json.dumps({"course": SCRIPT, "tags": [SCRIPT], SCRIPT: "k"})
        resp = await env.upload(user.headers, "n.txt", TXT, "text/plain", metadata=meta)
        assert resp.status_code == 202, resp.text
        async with env.factory() as session:
            doc = await session.get(Document, uuid.UUID(resp.json()["document_id"]))
        assert "<script" not in json.dumps(doc.metadata_)
        assert ESCAPED_SCRIPT in json.dumps(doc.metadata_)

        too_big = json.dumps({"k": "v" * (11 * 1024)})
        nested = json.dumps({"a": {"b": {"c": {"d": {"e": {"f": {"g": {"h": {"i": {"j": 1}}}}}}}}}})
        for bad in (too_big, nested, "not json", "[1]", '"x"', "null"):
            resp = await env.upload(user.headers, "n.txt", TXT, "text/plain", metadata=bad)
            assert resp.status_code == 422, bad[:30]

    @pytest.mark.parametrize("document_type", ["homework", "", "notes; DROP TABLE", SCRIPT])
    async def test_unknown_document_type_is_422(self, env, document_type):
        user = await env.account("alice")
        resp = await env.upload(user.headers, "n.txt", TXT, "text/plain", document_type=document_type)
        assert resp.status_code == 422

    async def test_missing_file_part_is_422(self, env):
        user = await env.account("alice")
        resp = await env.client.post(UPLOAD_URL, headers=user.headers, data={"document_type": "notes"})
        assert resp.status_code == 422

    async def test_json_body_instead_of_multipart_is_422(self, env):
        user = await env.account("alice")
        resp = await env.client.post(UPLOAD_URL, headers=user.headers,
                                     json={"document_type": "notes", "file": "x"})
        assert resp.status_code == 422

    async def test_oversized_upload_is_413_and_not_stored(self, env, monkeypatch):
        monkeypatch.setattr(settings, "MAX_UPLOAD_SIZE_MB", 1)
        user = await env.account("alice")
        resp = await env.upload(user.headers, "big.txt", b"a" * (1024 * 1024 + 1), "text/plain")
        assert resp.status_code == 413
        assert env.stored_files() == [] and await env.count(Document) == 0

    async def test_stored_mime_type_follows_content_not_declared_type(self, env):
        user = await env.account("alice")
        resp = await env.upload(user.headers, "notes.txt", TXT, "application/octet-stream")
        assert resp.status_code == 202
        assert resp.json()["mime_type"] == "text/plain"


# =====================================================================
# 4. CORS and security headers on the real app
# =====================================================================
ALLOWED = settings.cors_origins[0]
EVIL = "https://evil.example.com"


def _preflight(origin: str, method: str = "POST", headers: str = "Authorization, Content-Type"):
    return {"Origin": origin, "Access-Control-Request-Method": method,
            "Access-Control-Request-Headers": headers}


class TestCorsOnRealApp:
    def test_configuration_is_not_a_wildcard_with_credentials(self):
        assert "*" not in settings.cors_origins
        assert settings.CORS_ALLOW_CREDENTIALS is True
        assert ALLOWED.startswith(("http://localhost", "https://"))

    async def test_allowed_origin_gets_cors_headers(self, env):
        resp = await env.client.get("/health", headers={"Origin": ALLOWED})
        assert resp.headers["access-control-allow-origin"] == ALLOWED
        assert resp.headers["access-control-allow-credentials"] == "true"

    async def test_allowed_origin_preflight_on_auth_route(self, env):
        resp = await env.client.options("/api/auth/login", headers=_preflight(ALLOWED))
        assert resp.status_code == 200
        assert resp.headers["access-control-allow-origin"] == ALLOWED
        assert "POST" in resp.headers["access-control-allow-methods"]
        assert "authorization" in resp.headers["access-control-allow-headers"].lower()
        assert resp.headers["access-control-max-age"] == str(settings.CORS_MAX_AGE_SECONDS)
        assert resp.headers["x-frame-options"] == "DENY"

    @pytest.mark.parametrize("origin", [
        EVIL, "null", "http://localhost:3000.evil.com", "http://evil.com/http://localhost:3000",
        "https://" + ALLOWED.split("://", 1)[1].upper() + ".evil.com", "file://",
    ])
    async def test_disallowed_origin_gets_no_cors_headers(self, env, origin):
        resp = await env.client.get("/health", headers={"Origin": origin})
        # Browsers need a matching Allow-Origin; Starlette always adds
        # Allow-Credentials, which is harmless without it.
        assert "access-control-allow-origin" not in resp.headers

    @pytest.mark.parametrize("origin", [EVIL, "null"])
    async def test_preflight_from_disallowed_origin_is_refused(self, env, origin):
        resp = await env.client.options("/api/auth/login", headers=_preflight(origin))
        assert resp.status_code == 400
        assert "access-control-allow-origin" not in resp.headers
        assert resp.headers["x-content-type-options"] == "nosniff"

    @pytest.mark.parametrize("method", ["TRACE", "CONNECT", "PROPFIND"])
    async def test_preflight_with_disallowed_method_is_refused(self, env, method):
        resp = await env.client.options("/api/plans", headers=_preflight(ALLOWED, method))
        assert resp.status_code == 400

    async def test_preflight_with_disallowed_header_is_refused(self, env):
        resp = await env.client.options(
            "/api/plans", headers=_preflight(ALLOWED, "GET", "X-Evil-Header"))
        assert resp.status_code == 400

    async def test_rate_limit_headers_are_exposed_to_the_allowed_origin(self, env):
        resp = await env.client.get("/api/plans", headers={"Origin": ALLOWED})
        exposed = {h.strip().lower()
                   for h in resp.headers["access-control-expose-headers"].split(",")}
        assert {"x-ratelimit-limit", "x-ratelimit-remaining", "x-ratelimit-reset",
                "retry-after"} <= exposed
        bad = await env.client.get("/api/plans", headers={"Origin": EVIL})
        # Expose-Headers is harmless without a matching Allow-Origin.
        assert "access-control-allow-origin" not in bad.headers

    async def test_credentialed_cross_origin_request_with_bearer_token(self, env):
        user = await env.account("alice")
        resp = await env.client.get("/api/plans", headers={**user.headers, "Origin": ALLOWED})
        assert resp.status_code == 200
        assert resp.headers["access-control-allow-origin"] == ALLOWED
        assert resp.headers["access-control-allow-credentials"] == "true"

    async def test_cors_headers_on_error_responses_for_allowed_origin_only(self, env):
        ok = await env.client.get("/api/plans", headers={"Origin": ALLOWED})
        assert ok.status_code == 401
        assert ok.headers["access-control-allow-origin"] == ALLOWED
        bad = await env.client.get("/api/plans", headers={"Origin": EVIL})
        assert bad.status_code == 401
        assert "access-control-allow-origin" not in bad.headers

    async def test_a_foreign_origin_does_not_bypass_authentication(self, env):
        user = await env.account("alice")
        resp = await env.client.get("/api/plans", headers={"Origin": EVIL})
        assert resp.status_code == 401
        # (Origin is not a credential; only the bearer token authorizes.)
        resp = await env.client.get("/api/plans", headers={**user.headers, "Origin": EVIL})
        assert resp.status_code == 200
        assert "access-control-allow-origin" not in resp.headers


class TestSecurityHeadersOnRealApp:
    @pytest.mark.parametrize("method,path,status", [
        ("GET", "/health", 200),
        ("GET", "/api/plans", 401),
        ("GET", "/api/does-not-exist", 404),
        ("DELETE", "/health", 405),
        ("POST", "/api/auth/login", 422),
    ])
    async def test_headers_are_on_every_kind_of_response(self, env, method, path, status):
        resp = await env.client.request(method, path)
        assert resp.status_code == status
        assert resp.headers["x-frame-options"] == "DENY"
        assert resp.headers["x-content-type-options"] == "nosniff"
        assert "default-src 'none'" in resp.headers["content-security-policy"]
        assert resp.headers["referrer-policy"]
        assert "camera=()" in resp.headers["permissions-policy"]

    async def test_hsts_only_on_https_requests(self, env):
        plain = await env.client.get("/health")
        assert "strict-transport-security" not in plain.headers
        forwarded = await env.client.get("/health", headers={"X-Forwarded-Proto": "https"})
        assert "max-age=" in forwarded.headers["strict-transport-security"]

    async def test_docs_get_a_relaxed_csp_but_the_api_does_not(self, env):
        api = await env.client.get("/health")
        docs = await env.client.get("/openapi.json")
        assert "cdn.jsdelivr.net" not in api.headers["content-security-policy"]
        assert "cdn.jsdelivr.net" in docs.headers["content-security-policy"]

    async def test_errors_do_not_leak_internals(self, env):
        user = await env.account("alice")
        resp = await env.client.get("/api/plans/not-a-uuid", headers=user.headers)
        assert resp.status_code == 422
        for needle in ("Traceback", "sqlalchemy", "site-packages", 'File "', "SECRET_KEY",
                       "password"):
            assert needle not in resp.text, needle
        unauth = await env.client.get("/api/plans", headers=bearer("junk"))
        assert "junk" not in unauth.text


# =====================================================================
# 5. Rate limiting on the real routes
# =====================================================================
class TestRateLimitingOnRealApp:
    async def test_main_app_limiter_is_installed(self, env):
        names = {m.cls.__name__ for m in env.app.user_middleware}
        assert "RateLimitMiddleware" in names
        assert hasattr(env.app.state.limiter, "reset")

    async def test_login_is_limited_even_for_correct_credentials(self, limited):
        user = await limited.account("alice")
        limited.limits(True)
        creds = {"email": user.email, "password": "wrong password"}
        codes = [(await limited.client.post("/api/auth/login", json=creds)).status_code
                 for _ in range(2)]
        assert codes == [401, 401]
        blocked = await limited.client.post(
            "/api/auth/login", json={"email": user.email, "password": PASSWORD})
        assert blocked.status_code == 429
        body = blocked.json()
        assert list(body) == ["detail"] and "Rate limit exceeded" in body["detail"]
        assert 1 <= int(blocked.headers["retry-after"]) <= 60
        assert blocked.headers["x-ratelimit-limit"] == "2"
        assert "access_token" not in blocked.text

    async def test_login_budget_is_per_client_address_not_per_email_header_spoof(self, limited):
        limited.limits(True)
        codes = []
        for i in range(4):
            resp = await limited.client.post(
                "/api/auth/login", json={"email": f"user{i}@example.com", "password": "x"},
                headers={"X-Forwarded-For": f"203.0.113.{i}"})
            codes.append(resp.status_code)
        assert codes == [401, 401, 429, 429]

    async def test_register_is_limited(self, limited):
        limited.limits(True)
        codes = []
        for i in range(3):
            resp = await limited.client.post("/api/auth/register", json={
                "email": f"spam{i}@example.com", "password": PASSWORD, "full_name": "Spam"})
            codes.append(resp.status_code)
        assert codes == [201, 429, 429]
        assert await limited.count(User) == 1

    async def test_refresh_is_limited(self, limited):
        user = await limited.account("alice")
        limited.limits(True)
        codes = [(await limited.client.post("/api/auth/refresh",
                                            json={"refresh_token": "junk"})).status_code
                 for _ in range(3)]
        assert codes == [401, 401, 429]
        assert user.refresh  # (the real token was never presented)

    async def test_unauthenticated_flood_is_limited_before_authentication(self, limited):
        limited.limits(True)
        codes = [(await limited.client.get("/api/plans")).status_code for _ in range(5)]
        assert codes == [401, 401, 401, 429, 429]

    async def test_authenticated_users_have_separate_budgets(self, limited):
        alice, bob = await limited.account("alice"), await limited.account("bob")
        limited.limits(True)
        alice_codes = [(await limited.client.get("/api/plans", headers=alice.headers)).status_code
                       for _ in range(4)]
        assert alice_codes == [200, 200, 200, 429]
        assert (await limited.client.get("/api/plans", headers=bob.headers)).status_code == 200

    async def test_health_is_exempt_and_preflight_is_not_counted(self, limited):
        limited.limits(True)
        assert {(await limited.client.get("/health")).status_code for _ in range(20)} == {200}
        for _ in range(10):
            resp = await limited.client.options("/api/auth/login", headers=_preflight(ALLOWED))
            assert resp.status_code == 200
        resp = await limited.client.post("/api/auth/login", json={"email": "a@b.com", "password": "x"})
        assert resp.status_code == 401

    async def test_429_has_cors_and_security_headers(self, limited):
        limited.limits(True)
        for _ in range(2):
            await limited.client.post("/api/auth/login", json={"email": "a@b.com", "password": "x"})
        resp = await limited.client.post("/api/auth/login", headers={"Origin": ALLOWED},
                                         json={"email": "a@b.com", "password": "x"})
        assert resp.status_code == 429
        assert resp.headers["access-control-allow-origin"] == ALLOWED
        assert resp.headers["x-frame-options"] == "DENY"
        bad_origin = await limited.client.post("/api/auth/login", headers={"Origin": EVIL},
                                               json={"email": "a@b.com", "password": "x"})
        assert bad_origin.status_code == 429
        assert "access-control-allow-origin" not in bad_origin.headers

    async def test_forged_token_cannot_choose_its_own_bucket(self, limited):
        limited.limits(True)
        codes = []
        for _ in range(5):
            forged = signed(claims_for(uuid.uuid4()), key="attacker-secret-key-0123456789")
            resp = await limited.client.get("/api/plans", headers=bearer(forged))
            codes.append(resp.status_code)
        assert codes == [401, 401, 401, 429, 429]

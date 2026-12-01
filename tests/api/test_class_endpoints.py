"""API tests for the teacher class management endpoints (task 22.1, Req 9.1, 9.3).

Requests go through the real application with real auth; only infrastructure
is replaced (in-memory SQLite database, in-memory token revocation store).
"""

import uuid
from typing import AsyncIterator, Optional

import httpx
import pytest
import pytest_asyncio
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from backend.database.base import Base, get_db_session
from backend.main import app
from backend.models.user import User, UserRole
from backend.services.token_revocation import (
    InMemoryTokenRevocationStore,
    get_token_revocation_store,
)
from tests.api.test_dashboard_endpoints_smoke import PASSWORD
from tests.unit.test_class_service import class_metadata

BASE = "/api/teacher/classes"


class Api:
    def __init__(self, client: httpx.AsyncClient, factory: async_sessionmaker) -> None:
        self.client = client
        self.factory = factory

    async def account(self, name: str, role: str = "student"):
        email = f"{name}-{uuid.uuid4().hex[:8]}@example.com"
        resp = await self.client.post("/api/auth/register", json={
            "email": email, "password": PASSWORD, "full_name": name.title(), "role": role})
        assert resp.status_code == 201, resp.text
        user_id = uuid.UUID(resp.json()["id"])
        resp = await self.client.post("/api/auth/login",
                                      json={"email": email, "password": PASSWORD})
        assert resp.status_code == 200, resp.text
        return user_id, email, {"Authorization": f"Bearer {resp.json()['access_token']}"}

    async def make_admin(self, user_id: uuid.UUID) -> None:
        async with self.factory() as session:
            await session.execute(
                update(User).where(User.id == user_id).values(role=UserRole.ADMIN))
            await session.commit()

    async def create(self, headers, name="Biology", **extra) -> httpx.Response:
        return await self.client.post(BASE, headers=headers, json={"name": name, **extra})

    async def enroll(self, headers, class_id, **body) -> httpx.Response:
        return await self.client.post(f"{BASE}/{class_id}/enroll", headers=headers, json=body)


@pytest_asyncio.fixture
async def api() -> AsyncIterator[Api]:
    engine = create_async_engine("sqlite+aiosqlite://", poolclass=StaticPool,
                                 connect_args={"check_same_thread": False})
    async with engine.begin() as conn:
        await conn.run_sync(class_metadata().create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession,
                                 expire_on_commit=False, autoflush=False)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                               base_url="http://test")
    store = InMemoryTokenRevocationStore()

    async def override_db() -> AsyncIterator[AsyncSession]:
        async with factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    app.dependency_overrides.update({
        get_db_session: override_db,
        get_token_revocation_store: lambda: store,
    })
    try:
        yield Api(client, factory)
    finally:
        app.dependency_overrides.clear()
        await client.aclose()
        await engine.dispose()


def code(resp: httpx.Response) -> Optional[str]:
    detail = resp.json().get("detail")
    return detail.get("code") if isinstance(detail, dict) else None


# --------------------------------------------------------------------------- #
# Permissions
# --------------------------------------------------------------------------- #


async def test_requires_authentication(api: Api):
    assert (await api.client.get(BASE)).status_code == 401
    assert (await api.client.post(BASE, json={"name": "x"})).status_code == 401


async def test_student_gets_403_everywhere(api: Api):
    _, _, student = await api.account("sam")
    _, _, teacher = await api.account("tina", "teacher")
    class_id = (await api.create(teacher)).json()["id"]

    assert (await api.create(student)).status_code == 403
    assert (await api.client.get(BASE, headers=student)).status_code == 403
    assert (await api.enroll(student, class_id, emails=["a@b.com"])).status_code == 403
    resp = await api.client.get(f"{BASE}/{class_id}/students", headers=student)
    assert resp.status_code == 403


async def test_admin_can_manage_own_classes(api: Api):
    admin_id, _, headers = await api.account("ada", "teacher")
    await api.make_admin(admin_id)
    resp = await api.create(headers, "Admin class")
    assert resp.status_code == 201
    assert resp.json()["teacher_id"] == str(admin_id)


# --------------------------------------------------------------------------- #
# Create and list
# --------------------------------------------------------------------------- #


async def test_create_class_returns_201_and_trims(api: Api):
    teacher_id, _, headers = await api.account("tina", "teacher")
    resp = await api.create(headers, "  Biology 10A ", description="  morning  ")
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["name"] == "Biology 10A" and body["description"] == "morning"
    assert body["teacher_id"] == str(teacher_id) and body["student_count"] == 0
    assert body["created_at"] and uuid.UUID(body["id"])


@pytest.mark.parametrize("payload", [
    {"name": ""}, {"name": "   "}, {"name": "x" * 201}, {},
    {"name": "ok", "extra": 1}, {"name": "ok", "description": "d" * 2001},
])
async def test_create_validation_errors_give_422(api: Api, payload):
    _, _, headers = await api.account("tina", "teacher")
    resp = await api.client.post(BASE, headers=headers, json=payload)
    assert resp.status_code == 422


async def test_duplicate_name_gives_409(api: Api):
    _, _, headers = await api.account("tina", "teacher")
    _, _, other = await api.account("tom", "teacher")
    assert (await api.create(headers, "Maths")).status_code == 201
    resp = await api.create(headers, "maths")
    assert resp.status_code == 409 and code(resp) == "CLASS_NAME_TAKEN"
    assert (await api.create(other, "Maths")).status_code == 201


async def test_list_classes_is_own_only_ordered_and_paged(api: Api):
    _, _, t1 = await api.account("tina", "teacher")
    _, _, t2 = await api.account("tom", "teacher")
    for name in ("C", "A", "B"):
        await api.create(t1, name)
    await api.create(t2, "Foreign")

    resp = await api.client.get(BASE, headers=t1)
    assert resp.status_code == 200
    assert resp.headers["cache-control"] == "private, no-cache"
    body = resp.json()
    assert [c["name"] for c in body["classes"]] == ["A", "B", "C"]
    assert body["total"] == 3 and body["limit"] == 50 and body["offset"] == 0

    page = (await api.client.get(BASE, headers=t1, params={"limit": 2, "offset": 2})).json()
    assert [c["name"] for c in page["classes"]] == ["C"] and page["total"] == 3

    for params in ({"limit": 0}, {"limit": 201}, {"offset": -1}):
        resp = await api.client.get(BASE, headers=t1, params=params)
        assert resp.status_code == 422


# --------------------------------------------------------------------------- #
# Enrolment and students
# --------------------------------------------------------------------------- #


async def test_enroll_by_id_and_email_with_outcomes(api: Api):
    _, _, teacher = await api.account("tina", "teacher")
    kid_id, kid_email, _ = await api.account("kid")
    _, mail_email, _ = await api.account("mail")
    _, other_teacher_email, _ = await api.account("tom", "teacher")
    class_id = (await api.create(teacher)).json()["id"]
    ghost = str(uuid.uuid4())

    resp = await api.enroll(
        teacher, class_id,
        student_ids=[str(kid_id), ghost],
        emails=[mail_email.upper(), "nobody@example.com", other_teacher_email])
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert [(o["reference"], o["status"]) for o in body["outcomes"]] == [
        (str(kid_id), "enrolled"), (ghost, "not_found"),
        (mail_email, "enrolled"), ("nobody@example.com", "not_found"),
        (other_teacher_email, "not_a_student"),
    ]
    assert body["outcomes"][0]["student_id"] == str(kid_id)
    assert body["outcomes"][1]["student_id"] is None
    assert body["outcomes"][4]["student_id"] is None
    assert (body["enrolled"], body["already_enrolled"],
            body["not_found"], body["not_a_student"]) == (2, 0, 2, 1)

    listed = (await api.client.get(BASE, headers=teacher)).json()["classes"][0]
    assert listed["student_count"] == 2


async def test_enroll_is_idempotent(api: Api):
    _, _, teacher = await api.account("tina", "teacher")
    kid_id, _, _ = await api.account("kid")
    class_id = (await api.create(teacher)).json()["id"]

    first = await api.enroll(teacher, class_id, student_ids=[str(kid_id)])
    second = await api.enroll(teacher, class_id, student_ids=[str(kid_id)])
    assert first.json()["enrolled"] == 1
    assert second.status_code == 200
    assert second.json()["already_enrolled"] == 1 and second.json()["enrolled"] == 0
    students = (await api.client.get(f"{BASE}/{class_id}/students", headers=teacher)).json()
    assert students["total"] == 1


async def test_enroll_validation(api: Api):
    _, _, teacher = await api.account("tina", "teacher")
    class_id = (await api.create(teacher)).json()["id"]

    resp = await api.enroll(teacher, class_id)
    assert resp.status_code == 422 and code(resp) == "INVALID_CLASS_REQUEST"
    resp = await api.enroll(teacher, class_id, emails=["   "])
    assert resp.status_code == 422 and code(resp) == "INVALID_CLASS_REQUEST"
    assert (await api.enroll(teacher, class_id, student_ids=["nope"])).status_code == 422
    assert (await api.enroll(teacher, class_id, bogus=1)).status_code == 422
    too_many = [f"a{i}@example.com" for i in range(101)]
    assert (await api.enroll(teacher, class_id, emails=too_many)).status_code == 422
    assert (await api.client.post(f"{BASE}/not-a-uuid/enroll", headers=teacher,
                                  json={"emails": ["a@b.com"]})).status_code == 422


async def test_students_listing_is_ordered_paged_and_identity_only(api: Api):
    _, _, teacher = await api.account("tina", "teacher")
    ids = []
    for name in ("zed", "amy", "bob"):
        sid, _, _ = await api.account(name)
        ids.append(str(sid))
    class_id = (await api.create(teacher)).json()["id"]
    await api.enroll(teacher, class_id, student_ids=ids)

    resp = await api.client.get(f"{BASE}/{class_id}/students", headers=teacher)
    assert resp.status_code == 200
    assert resp.headers["cache-control"] == "private, no-cache"
    body = resp.json()
    assert [s["full_name"] for s in body["students"]] == ["Amy", "Bob", "Zed"]
    assert body["total"] == 3 and body["class_id"] == class_id
    assert set(body["students"][0]) == {"student_id", "full_name", "email", "enrolled_at"}

    page = (await api.client.get(f"{BASE}/{class_id}/students", headers=teacher,
                                 params={"limit": 1, "offset": 1})).json()
    assert [s["full_name"] for s in page["students"]] == ["Bob"] and page["total"] == 3
    resp = await api.client.get(f"{BASE}/{class_id}/students", headers=teacher,
                                params={"limit": 0})
    assert resp.status_code == 422


# --------------------------------------------------------------------------- #
# Ownership isolation
# --------------------------------------------------------------------------- #


async def test_other_teachers_class_is_404(api: Api):
    _, _, owner = await api.account("tina", "teacher")
    _, _, intruder = await api.account("tom", "teacher")
    kid_id, _, _ = await api.account("kid")
    class_id = (await api.create(owner)).json()["id"]
    await api.enroll(owner, class_id, student_ids=[str(kid_id)])

    resp = await api.enroll(intruder, class_id, student_ids=[str(kid_id)])
    assert resp.status_code == 404 and code(resp) == "CLASS_NOT_FOUND"
    resp = await api.client.get(f"{BASE}/{class_id}/students", headers=intruder)
    assert resp.status_code == 404 and code(resp) == "CLASS_NOT_FOUND"
    missing = await api.client.get(f"{BASE}/{uuid.uuid4()}/students", headers=intruder)
    assert missing.status_code == 404
    # Same response whether the class is foreign or does not exist
    assert missing.json() == (
        await api.client.get(f"{BASE}/{class_id}/students", headers=intruder)).json()

    assert (await api.client.get(BASE, headers=intruder)).json()["classes"] == []
    assert (await api.client.get(f"{BASE}/{class_id}/students",
                                 headers=owner)).json()["total"] == 1

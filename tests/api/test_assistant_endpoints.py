"""End-to-end API tests for the assistant endpoints (task 20.3, Req 7.1, 7.6).

The requests go through the real application (``backend.main.app``): real
routers, auth (register + login issue real JWTs), permission checks and the
real ``Assistant`` service with the assistant workflow. Only infrastructure
is replaced:

* ``get_db_session``: one in-memory SQLite engine per test.
* ``get_token_revocation_store``: in-memory store (Redis is not available).
* ``get_assistant``: the real ``Assistant`` on the request's session over a
  scripted retrieval and chat model (``ScriptedEngine``, ``FakeChatModel``).
"""

from __future__ import annotations

import uuid
from typing import Any, AsyncIterator, Optional

import httpx
import pytest_asyncio
from fastapi import Depends
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from backend.ai.assistant_service import MAX_QUESTION_CHARS, Assistant
from backend.ai.prompts.rag_prompts import NOT_AVAILABLE_MESSAGE
from backend.database.base import get_db_session
from backend.main import app
from backend.models.assistant import AssistantMessage
from backend.models.topic import Topic
from backend.services.assistant_service import get_assistant
from backend.services.token_revocation import (
    InMemoryTokenRevocationStore,
    get_token_revocation_store,
)
from tests.unit.test_assistant_service import Clock, sqlite_metadata
from tests.unit.test_assistant_workflow import ScriptedEngine
from tests.unit.test_evaluation_strategies import FakeChatModel, make_chunk

PASSWORD = "correct horse battery"


async def _no_sleep(_delay: float) -> None:
    return None


class Env:
    """Client, database and scripted models of one test."""

    def __init__(self, client: httpx.AsyncClient, factory: async_sessionmaker) -> None:
        self.client = client
        self.factory = factory
        self.chunks = [make_chunk("Ribosomes make proteins.", 0),
                       make_chunk("Ribosomes read mRNA.", 1)]
        self.llm = FakeChatModel(*(["Ribosomes make proteins [1] by reading mRNA [2]."] * 10))
        self.fail_retrieval = False

    async def account(self, name: str) -> tuple[uuid.UUID, dict[str, str]]:
        """Register and log in through the auth API; returns (user id, headers)."""
        email = f"{name}-{uuid.uuid4().hex[:8]}@example.com"
        resp = await self.client.post(
            "/api/auth/register",
            json={"email": email, "password": PASSWORD, "full_name": name.title()},
        )
        assert resp.status_code == 201, resp.text
        user_id = uuid.UUID(resp.json()["id"])
        resp = await self.client.post(
            "/api/auth/login", json={"email": email, "password": PASSWORD}
        )
        assert resp.status_code == 200, resp.text
        return user_id, {"Authorization": f"Bearer {resp.json()['access_token']}"}

    async def topic(self, user_id: uuid.UUID, name: str = "Cells") -> uuid.UUID:
        async with self.factory() as session:
            row = Topic(id=uuid.uuid4(), user_id=user_id, name=name, importance=1.0,
                        hierarchy_level=1, metadata_={})
            session.add(row)
            await session.commit()
            return row.id

    async def start(self, headers: dict[str, str], **body: Any) -> httpx.Response:
        return await self.client.post("/api/assistant/sessions", json=body or None,
                                      headers=headers)

    async def ask(self, headers: dict[str, str], session_id: Any,
                  question: str = "What do ribosomes do?") -> httpx.Response:
        return await self.client.post(f"/api/assistant/sessions/{session_id}/messages",
                                      json={"question": question}, headers=headers)

    async def message_count(self) -> int:
        async with self.factory() as session:
            return await session.scalar(select(func.count()).select_from(AssistantMessage))


@pytest_asyncio.fixture
async def env() -> AsyncIterator[Env]:
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as conn:
        await conn.run_sync(sqlite_metadata().create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession,
                                 expire_on_commit=False, autoflush=False)

    # httpx's ASGITransport does not run the lifespan, so the app never
    # connects to PostgreSQL.
    transport = httpx.ASGITransport(app=app)
    client = httpx.AsyncClient(transport=transport, base_url="http://test")
    state = Env(client, factory)
    store = InMemoryTokenRevocationStore()
    clock = Clock()

    async def override_db() -> AsyncIterator[AsyncSession]:
        async with factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    async def override_assistant(session: AsyncSession = Depends(get_db_session)) -> Assistant:
        engine_ = ScriptedEngine(state.chunks, state.llm, fail_retrieval=state.fail_retrieval)
        return Assistant(session, engine_, now=clock, sleep=_no_sleep, max_attempts=1)

    app.dependency_overrides.update({
        get_db_session: override_db,
        get_token_revocation_store: lambda: store,
        get_assistant: override_assistant,
    })
    try:
        yield state
    finally:
        app.dependency_overrides.clear()
        await client.aclose()
        await engine.dispose()


def _code(resp: httpx.Response) -> Optional[str]:
    detail = resp.json().get("detail")
    return detail.get("code") if isinstance(detail, dict) else None


# --------------------------------------------------------------------------- #
# Sessions (Req 7.1)
# --------------------------------------------------------------------------- #


async def test_start_session_with_and_without_topic(env: Env):
    user_id, headers = await env.account("alice")
    topic_id = await env.topic(user_id)

    resp = await env.start(headers)
    assert resp.status_code == 201, resp.text
    plain = resp.json()
    assert plain["user_id"] == str(user_id) and plain["topic_id"] is None
    assert plain["is_active"] is True and plain["ended_at"] is None
    assert plain["started_at"] is not None

    resp = await env.start(headers, topic_id=str(topic_id))
    assert resp.status_code == 201, resp.text
    assert resp.json()["topic_id"] == str(topic_id)


async def test_start_session_errors(env: Env):
    alice_id, alice = await env.account("alice")
    _, bob = await env.account("bob")
    alice_topic = await env.topic(alice_id)

    # Another user's topic and an unknown topic are not found
    for topic in (alice_topic, uuid.uuid4()):
        resp = await env.start(bob, topic_id=str(topic))
        assert resp.status_code == 404, resp.text
        assert _code(resp) == "ASSISTANT_NOT_FOUND"
    # Schema errors
    for body in ({"topic_id": "not-a-uuid"}, {"unknown": 1}):
        resp = await env.start(alice, **body)
        assert resp.status_code == 422 and isinstance(resp.json()["detail"], list), body


async def test_list_sessions_is_user_scoped_newest_first(env: Env):
    alice_id, alice = await env.account("alice")
    _, bob = await env.account("bob")
    topic_id = await env.topic(alice_id)
    first = (await env.start(alice)).json()
    second = (await env.start(alice, topic_id=str(topic_id))).json()
    bob_session = (await env.start(bob)).json()

    resp = await env.client.get("/api/assistant/sessions", headers=alice)
    assert resp.status_code == 200, resp.text
    assert [s["id"] for s in resp.json()["sessions"]] == [second["id"], first["id"]]
    resp = await env.client.get("/api/assistant/sessions", headers=alice,
                                params={"topic_id": str(topic_id)})
    assert [s["id"] for s in resp.json()["sessions"]] == [second["id"]]
    resp = await env.client.get("/api/assistant/sessions", headers=alice,
                                params={"limit": 1, "offset": 1})
    assert [s["id"] for s in resp.json()["sessions"]] == [first["id"]]
    resp = await env.client.get("/api/assistant/sessions", headers=bob)
    assert [s["id"] for s in resp.json()["sessions"]] == [bob_session["id"]]

    for params in ({"limit": 0}, {"limit": 1000}, {"offset": -1}, {"topic_id": "x"}):
        resp = await env.client.get("/api/assistant/sessions", headers=alice, params=params)
        assert resp.status_code == 422, params


# --------------------------------------------------------------------------- #
# Messages (Req 7.1, 7.6)
# --------------------------------------------------------------------------- #


async def test_send_message_answers_with_citations_and_stores_the_pair(env: Env):
    user_id, headers = await env.account("alice")
    session = (await env.start(headers)).json()

    resp = await env.ask(headers, session["id"], "  What do ribosomes do?  ")
    assert resp.status_code == 201, resp.text
    data = resp.json()
    assert data["session_id"] == session["id"]
    assert data["question"] == "What do ribosomes do?"
    assert data["answer"] == "Ribosomes make proteins [1] by reading mRNA [2]."
    assert [c["chunk_id"] for c in data["citations"]] == [str(c.chunk_id) for c in env.chunks]
    assert data["answer_available"] is True and 0.0 < data["confidence"] <= 1.0
    assert data["invalid_citations"] == []
    assert data["asked_at"] < data["answered_at"]
    assert await env.message_count() == 2

    # The pair is in the history, oldest first (Req 7.6)
    resp = await env.client.get(f"/api/assistant/sessions/{session['id']}/messages",
                                headers=headers)
    assert resp.status_code == 200, resp.text
    history = resp.json()
    assert history["session_id"] == session["id"]
    question, answer = history["messages"]
    assert (question["role"], question["content"]) == ("user", "What do ribosomes do?")
    assert question["id"] == data["question_message_id"] and question["citations"] == []
    assert (answer["role"], answer["content"]) == ("assistant", data["answer"])
    assert answer["id"] == data["answer_message_id"]
    assert answer["citations"] == data["citations"]
    assert answer["metadata"]["answer_available"] is True


async def test_history_keeps_multi_turn_order_and_limit(env: Env):
    _, headers = await env.account("alice")
    session = (await env.start(headers)).json()
    url = f"/api/assistant/sessions/{session['id']}/messages"
    assert (await env.client.get(url, headers=headers)).json()["messages"] == []

    for question in ("First question?", "Second question?"):
        assert (await env.ask(headers, session["id"], question)).status_code == 201

    messages = (await env.client.get(url, headers=headers)).json()["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]
    assert [m["content"] for m in messages if m["role"] == "user"] == [
        "First question?", "Second question?"]
    # The second answer was generated with the first exchange as history
    assert len(env.llm.calls) == 2
    assert "First question?" in str(env.llm.calls[1])

    newest = (await env.client.get(url, headers=headers, params={"limit": 2})).json()
    assert [m["id"] for m in newest["messages"]] == [m["id"] for m in messages[2:]]
    assert (await env.client.get(url, headers=headers,
                                 params={"limit": 0})).status_code == 422


async def test_answer_not_available_is_a_normal_answer(env: Env):
    _, headers = await env.account("alice")
    session = (await env.start(headers)).json()
    env.chunks = []

    resp = await env.ask(headers, session["id"], "What is dark matter?")
    assert resp.status_code == 201, resp.text
    data = resp.json()
    assert data["answer_available"] is False and data["citations"] == []
    assert data["answer"] == NOT_AVAILABLE_MESSAGE
    assert env.llm.calls == [] and await env.message_count() == 2


async def test_message_validation_errors(env: Env):
    _, headers = await env.account("alice")
    session = (await env.start(headers)).json()
    url = f"/api/assistant/sessions/{session['id']}/messages"

    for body in ({}, {"question": ""}, {"question": "x" * (MAX_QUESTION_CHARS + 1)},
                 {"question": "hi", "unknown": 1}, {"question": 5}):
        resp = await env.client.post(url, json=body, headers=headers)
        assert resp.status_code == 422 and isinstance(resp.json()["detail"], list), body
    # Blank after trimming: rejected by the service
    resp = await env.ask(headers, session["id"], "   ")
    assert resp.status_code == 422 and _code(resp) == "INVALID_ASSISTANT_REQUEST", resp.text
    assert (await env.ask(headers, "not-a-uuid")).status_code == 422
    assert await env.message_count() == 0


async def test_foreign_or_unknown_session_is_not_found(env: Env):
    _, alice = await env.account("alice")
    _, bob = await env.account("bob")
    session = (await env.start(alice)).json()
    await env.ask(alice, session["id"])

    for session_id in (session["id"], str(uuid.uuid4())):
        resp = await env.ask(bob, session_id)
        assert resp.status_code == 404 and _code(resp) == "ASSISTANT_NOT_FOUND", resp.text
        resp = await env.client.get(f"/api/assistant/sessions/{session_id}/messages",
                                    headers=bob)
        assert resp.status_code == 404 and _code(resp) == "ASSISTANT_NOT_FOUND", resp.text
    assert await env.message_count() == 2


async def test_question_in_an_ended_session_is_a_conflict(env: Env):
    user_id, headers = await env.account("alice")
    session = (await env.start(headers)).json()
    # No end-session endpoint in this task: end it through the service
    async with env.factory() as db:
        await Assistant(db, ScriptedEngine([], FakeChatModel())).end_session(
            session["id"], user_id)

    resp = await env.ask(headers, session["id"])
    assert resp.status_code == 409 and _code(resp) == "SESSION_ENDED", resp.text
    assert resp.json()["detail"]["message"]
    assert env.llm.calls == [] and await env.message_count() == 0
    listed = (await env.client.get("/api/assistant/sessions", headers=headers)).json()
    assert listed["sessions"][0]["is_active"] is False


async def test_failed_retrieval_is_unavailable_and_stores_nothing(env: Env):
    _, headers = await env.account("alice")
    session = (await env.start(headers)).json()
    env.fail_retrieval = True

    resp = await env.ask(headers, session["id"])
    assert resp.status_code == 503 and _code(resp) == "ASSISTANT_UNAVAILABLE", resp.text
    assert resp.headers.get("retry-after") == "30"
    assert resp.json()["detail"]["message"]
    assert await env.message_count() == 0

    env.fail_retrieval = False
    assert (await env.ask(headers, session["id"])).status_code == 201


# --------------------------------------------------------------------------- #
# Authentication
# --------------------------------------------------------------------------- #


async def test_endpoints_require_a_valid_token(env: Env):
    sid = uuid.uuid4()
    calls = (
        ("POST", "/api/assistant/sessions", None),
        ("GET", "/api/assistant/sessions", None),
        ("POST", f"/api/assistant/sessions/{sid}/messages", {"question": "hi"}),
        ("GET", f"/api/assistant/sessions/{sid}/messages", None),
    )
    for headers in ({}, {"Authorization": "Bearer not-a-jwt"}):
        for method, path, body in calls:
            resp = await env.client.request(method, path, json=body, headers=headers)
            assert resp.status_code == 401, (method, path, resp.text)
            assert resp.headers.get("www-authenticate") == "Bearer"

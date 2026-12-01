"""Assistant workflow end to end through the HTTP API (task 31.4).

A student registers and logs in through the auth API, then starts an
assistant session, asks questions and reads the history back, all through
``backend.main.app``. Requests use real routers, JWT auth, permission checks,
one database session per request, the ``Assistant`` service, the compiled
assistant workflow, ``RAGEngine`` with PostgreSQL full-text keyword search,
weighted RRF fusion, the cross-encoder re-ranker, context assembly, citation
extraction and storage of ``AssistantMessage`` rows.

Replaced by fakes (no downloads or API keys): the embedding model (hashed
bag of words), the cross-encoder, the chat model, the token revocation store
(in-memory instead of Redis), and the vector store when pgvector is not
installed. The chat model answers from the numbered ``<chunk>`` sources of
the prompt that share terms with the question, so what it says depends on
what retrieval returned. Its prompts are recorded to check the retrieval
step and the conversation history that reach the model.

Seed data (students' materials are inserted directly; upload and processing
are covered by other tests): student A has calculus notes (chain rule,
integration by parts, derivatives) mapped to "Calculus" and biology notes
mapped to "Biology"; "Empty" is a topic of A without content. Student B has
one chunk that repeats A's chain rule vocabulary.

Each test runs in one rolled-back transaction (fixture ``env`` from the RAG
integration tests). Request sessions share its connection, so data written by
one request is read back from the database by the next. Tests are skipped
when PostgreSQL is unreachable.

Requirements: 7.1 (answers from the student's materials), 7.3 (citations),
7.4 ("not available" answers).
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Optional

import httpx
import pytest
from fastapi import Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.ai.assistant_service import Assistant
from backend.ai.prompts.rag_prompts import ASSISTANT_SYSTEM_PROMPT, NOT_AVAILABLE_MESSAGE
from backend.ai.rag_engine import RAGEngine
from backend.ai.retrieval.reranker import CrossEncoderReranker
from backend.database.base import get_db_session
from backend.infrastructure.vector_store import VectorRecord
from backend.main import app
from backend.models import ContentChunk, Document, Topic, TopicContentMapping
from backend.models.assistant import AssistantMessage
from backend.models.document import DocumentType
from backend.models.topic import MappingMethod
from backend.services.assistant_service import get_assistant
from backend.services.token_revocation import (
    InMemoryTokenRevocationStore,
    get_token_revocation_store,
)
from tests.integration.test_assistant_integration import (
    CHAIN,
    DERIV,
    MITO,
    OTHER,
    PARTS,
    PHOTO,
    Clock,
    ModelCall,
    StudyChatModel,
)
from tests.integration.test_rag_engine_integration import (  # noqa: F401 - fixture
    Env,
    HashingEmbeddingModel,
    KeywordCrossEncoder,
    env,
)

pytestmark = pytest.mark.requires_db

PASSWORD = "correct horse battery"

Q_DERIV = "How are derivatives related to the chain rule?"
Q_PHOTO = "What does photosynthesis do with light energy?"
Q_CHAIN_AGAIN = "Can you show the chain rule again?"
Q_UNRELATED = "What is a black hole?"

# (key, owner, file, chunk_index, topic, text); owner "B" has its own materials.
MATERIALS = [
    ("chain", "A", "calculus.pdf", 0, "calculus", CHAIN),
    ("parts", "A", "calculus.pdf", 1, "calculus", PARTS),
    ("deriv", "A", "calculus.pdf", 2, "calculus", DERIV),
    ("photo", "A", "biology.pdf", 0, "biology", PHOTO),
    ("mito", "A", "biology.pdf", 1, "biology", MITO),
    ("other", "B", "b-notes.pdf", 0, "b_calculus", OTHER),
]
TOPIC_OWNER = {"calculus": "A", "biology": "A", "empty": "A", "b_calculus": "B"}


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@dataclass
class Student:
    name: str
    id: uuid.UUID
    headers: dict[str, str]
    chunks: dict[str, uuid.UUID] = field(default_factory=dict)
    docs: dict[str, uuid.UUID] = field(default_factory=dict)
    topics: dict[str, uuid.UUID] = field(default_factory=dict)

    def chunk_ids(self, *keys: str) -> set[str]:
        return {str(self.chunks[k]) for k in keys}


@dataclass
class World:
    client: httpx.AsyncClient
    llm: StudyChatModel
    a: Student
    b: Student

    # ---- API calls -------------------------------------------------------- #

    async def start(self, who: Student, topic: Optional[str] = None) -> str:
        body: Optional[dict[str, Any]] = (
            {"topic_id": str(who.topics[topic])} if topic else None)
        resp = await self.client.post("/api/assistant/sessions", json=body,
                                      headers=who.headers)
        assert resp.status_code == 201, resp.text
        return resp.json()["id"]

    async def ask(self, who: Student, session_id: str, question: str) -> httpx.Response:
        return await self.client.post(
            f"/api/assistant/sessions/{session_id}/messages",
            json={"question": question}, headers=who.headers)

    async def answer(self, who: Student, session_id: str, question: str) -> dict:
        resp = await self.ask(who, session_id, question)
        assert resp.status_code == 201, resp.text
        return resp.json()

    async def history(self, who: Student, session_id: str, **params: Any) -> list[dict]:
        resp = await self.client.get(
            f"/api/assistant/sessions/{session_id}/messages",
            headers=who.headers, params=params)
        assert resp.status_code == 200, resp.text
        return resp.json()["messages"]

    @property
    def calls(self) -> list[ModelCall]:
        return self.llm.calls


async def _register(client: httpx.AsyncClient, name: str) -> Student:
    """Register and log in through the auth API."""
    email = f"{name.lower()}-{uuid.uuid4().hex[:8]}@example.com"
    resp = await client.post("/api/auth/register", json={
        "email": email, "password": PASSWORD, "full_name": name})
    assert resp.status_code == 201, resp.text
    user_id = uuid.UUID(resp.json()["id"])
    resp = await client.post("/api/auth/login", json={"email": email, "password": PASSWORD})
    assert resp.status_code == 200, resp.text
    return Student(name, user_id, {"Authorization": f"Bearer {resp.json()['access_token']}"})


async def _seed_materials(env: Env, embedder: HashingEmbeddingModel,
                          students: dict[str, Student]) -> None:
    """Documents, chunks, topics, topic mappings and vectors of both students."""
    db = env.session
    docs: dict[str, Document] = {}
    for _, owner, file_name, *_ in MATERIALS:
        if file_name not in docs:
            docs[file_name] = Document(
                id=uuid.uuid4(), user_id=students[owner].id, file_name=file_name,
                file_path=f"k/{file_name}", file_size=1, mime_type="application/pdf",
                document_type=DocumentType.NOTES)
    db.add_all(docs.values())
    await db.flush()

    chunks = {key: ContentChunk(
        id=uuid.uuid4(), document_id=docs[f].id, chunk_index=idx, content=body,
        content_hash=hashlib.sha256(body.encode()).hexdigest(),
        token_count=len(body.split()))
        for key, _, f, idx, _, body in MATERIALS}
    topics = {name: Topic(id=uuid.uuid4(), user_id=students[o].id, name=name)
              for name, o in TOPIC_OWNER.items()}
    db.add_all([*chunks.values(), *topics.values()])
    await db.flush()
    db.add_all([TopicContentMapping(
        topic_id=topics[topic].id, chunk_id=chunks[key].id, confidence_score=0.9,
        mapping_method=MappingMethod.SEMANTIC)
        for key, *_, topic, _ in MATERIALS])
    await db.flush()

    vectors = await embedder.embed_documents([body for *_, body in MATERIALS])
    await env.store.upsert(
        [VectorRecord(chunks[key].id, vec) for (key, *_), vec in zip(MATERIALS, vectors)],
        model_name=embedder.model_name)

    for key, owner, file_name, *_ in MATERIALS:
        students[owner].chunks[key] = chunks[key].id
        students[owner].docs[file_name] = docs[file_name].id
    for name, owner in TOPIC_OWNER.items():
        students[owner].topics[name] = topics[name].id


@pytest.fixture
async def world(env: Env) -> AsyncIterator[World]:
    embedder = HashingEmbeddingModel()
    llm = StudyChatModel()
    reranker = CrossEncoderReranker(
        model_name="fake-ce", model=KeywordCrossEncoder(favoured="derivative"))
    engine = RAGEngine(embedder, env.store, session=env.session,
                       reranker=reranker, llm=llm)
    clock = Clock()
    revocation = InMemoryTokenRevocationStore()
    opened: list[AsyncSession] = []

    async def request_session() -> AsyncIterator[AsyncSession]:
        # A new session per request on the test's connection, like the app's
        # one-session-per-request dependency. Savepoints keep a rollback after a
        # failed request (a 404, say) from undoing the whole test transaction.
        session = AsyncSession(bind=env.session.bind, expire_on_commit=False,
                               join_transaction_mode="create_savepoint")
        opened.append(session)
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise

    async def assistant(session: AsyncSession = Depends(get_db_session)) -> Assistant:
        return Assistant(session, engine, now=clock)

    overrides = {
        get_db_session: request_session,
        get_token_revocation_store: lambda: revocation,
        get_assistant: assistant,
    }
    previous = {key: app.dependency_overrides.get(key) for key in overrides}
    app.dependency_overrides.update(overrides)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                               base_url="http://test")
    try:
        a = await _register(client, "A")
        b = await _register(client, "B")
        await _seed_materials(env, embedder, {"A": a, "B": b})
        yield World(client, llm, a, b)
    finally:
        await client.aclose()
        for key, old in previous.items():
            if old is None:
                app.dependency_overrides.pop(key, None)
            else:
                app.dependency_overrides[key] = old
        for session in opened:
            await session.close()


async def _stored_rows(env: Env, session_id: str) -> list[AssistantMessage]:
    """The session's raw message rows, oldest first."""
    reader = AsyncSession(bind=env.session.bind, expire_on_commit=False)
    try:
        return list((await reader.scalars(
            select(AssistantMessage)
            .where(AssistantMessage.session_id == uuid.UUID(session_id))
            .order_by(AssistantMessage.timestamp))).all())
    finally:
        await reader.close()


async def _chunk_rows(env: Env, ids: list[str]) -> dict[str, tuple[ContentChunk, Document]]:
    rows = (await env.session.execute(
        select(ContentChunk, Document)
        .join(Document, Document.id == ContentChunk.document_id)
        .where(ContentChunk.id.in_([uuid.UUID(i) for i in ids])))).all()
    return {str(chunk.id): (chunk, doc) for chunk, doc in rows}


# --------------------------------------------------------------------------- #
# Ask questions -> RAG retrieval -> citations (Req 7.1, 7.3)
# --------------------------------------------------------------------------- #


async def test_question_is_answered_from_retrieved_materials_with_citations(world, env):
    w, a = world, world.a
    session_id = await w.start(a)

    body = await w.answer(a, session_id, Q_DERIV)

    # RAG retrieval: the model got the student's own chunks, best match first.
    (call,) = w.calls
    assert call.question == Q_DERIV
    assert call.files == {"calculus.pdf", "biology.pdf"}
    assert len(call.sources) == 5
    assert call.sources[1][1] == DERIV
    assert call.sources[2][1] == CHAIN
    assert call.system.startswith(ASSISTANT_SYSTEM_PROMPT)
    assert call.conversation is None

    # The answer is available, grounded and rated.
    assert body["session_id"] == session_id
    assert body["question"] == Q_DERIV
    assert body["answer_available"] is True
    assert body["invalid_citations"] == []
    assert 0.0 < body["confidence"] <= 1.0
    assert body["confidence_label"] in {"high", "medium", "low"}

    # Citations: sections of the student's materials, matching the answer text.
    citations = body["citations"]
    assert {c["chunk_id"] for c in citations} == a.chunk_ids("deriv", "chain", "parts")
    assert [c["chunk_id"] for c in citations][:2] == [
        str(a.chunks["deriv"]), str(a.chunks["chain"])]
    for c in citations:
        assert f"[{c['marker']}]" in body["answer"]
        assert call.sources[c["marker"]][1] == c["snippet"]  # what the model saw
        assert c["file_name"] == "calculus.pdf"
        assert c["document_id"] == str(a.docs["calculus.pdf"])
        assert 0.0 <= c["relevance_score"] <= 1.0
    assert citations[0]["relevance_score"] > citations[1]["relevance_score"]

    # Every citation points at a real stored chunk of the student's document.
    stored = await _chunk_rows(env, [c["chunk_id"] for c in citations])
    assert set(stored) == {c["chunk_id"] for c in citations}
    for c in citations:
        chunk, doc = stored[c["chunk_id"]]
        assert chunk.content == c["snippet"]
        assert chunk.chunk_index == c["chunk_index"]
        assert doc.user_id == a.id and str(doc.id) == c["document_id"]


async def test_exchange_is_stored_and_returned_by_the_history_endpoint(world, env):
    w, a = world, world.a
    session_id = await w.start(a)
    body = await w.answer(a, session_id, Q_DERIV)

    messages = await w.history(a, session_id)

    assert [m["role"] for m in messages] == ["user", "assistant"]
    question, reply = messages
    assert question["id"] == body["question_message_id"]
    assert reply["id"] == body["answer_message_id"]
    assert question["content"] == Q_DERIV and question["citations"] == []
    assert reply["content"] == body["answer"]
    assert [c["chunk_id"] for c in reply["citations"]] == [
        c["chunk_id"] for c in body["citations"]]
    assert reply["metadata"]["answer_available"] is True
    assert reply["metadata"]["confidence"] == pytest.approx(body["confidence"])

    # The retrieved chunks are recorded in the order they were shown to the model.
    (call,) = w.calls
    retrieved = reply["metadata"]["retrieved_chunk_ids"]
    assert len(retrieved) == len(call.sources) == 5
    for c in reply["citations"]:
        assert retrieved[c["marker"] - 1] == c["chunk_id"]

    # And persisted as two rows in the database.
    rows = await _stored_rows(env, session_id)
    assert [r.content for r in rows] == [Q_DERIV, body["answer"]]
    assert rows[0].citations is None
    assert [c["chunk_id"] for c in rows[1].citations] == [
        c["chunk_id"] for c in body["citations"]]


async def test_invalid_citation_marker_from_the_model_is_dropped(world):
    w, a = world, world.a
    w.llm.extra_marker = 9
    session_id = await w.start(a)

    body = await w.answer(a, session_id, Q_DERIV)

    assert body["answer_available"] is True
    assert body["invalid_citations"] == [9]
    assert "[9]" not in body["answer"]
    assert all(c["marker"] != 9 for c in body["citations"])
    reply = (await w.history(a, session_id))[-1]
    assert "[9]" not in reply["content"]
    assert reply["metadata"]["invalid_citations"] == [9]


async def test_topic_scoped_session_retrieves_only_that_topics_materials(world):
    w, a = world, world.a
    session_id = await w.start(a, "biology")

    body = await w.answer(a, session_id, Q_PHOTO)

    (call,) = w.calls
    assert call.files == {"biology.pdf"} and len(call.sources) == 2
    assert {c["chunk_id"] for c in body["citations"]} == a.chunk_ids("photo", "mito")
    reply = (await w.history(a, session_id))[-1]
    assert reply["metadata"]["topic_id"] == str(a.topics["biology"])
    assert set(reply["metadata"]["retrieved_chunk_ids"]) == a.chunk_ids("photo", "mito")


async def test_answers_use_only_the_askers_own_materials(world):
    w, a, b = world, world.a, world.b
    a_session = await w.start(a)
    b_session = await w.start(b)

    a_body = await w.answer(a, a_session, Q_DERIV)
    b_body = await w.answer(b, b_session, Q_DERIV)

    a_call, b_call = w.calls
    assert "b-notes.pdf" not in a_call.files
    assert b_call.files == {"b-notes.pdf"} and len(b_call.sources) == 1
    assert b_call.sources[1][1] == OTHER
    assert b.chunk_ids("other").isdisjoint({c["chunk_id"] for c in a_body["citations"]})
    assert {c["chunk_id"] for c in b_body["citations"]} == b.chunk_ids("other")
    assert b_body["citations"][0]["document_id"] == str(b.docs["b-notes.pdf"])


async def test_sessions_are_private_and_need_authentication(world):
    w, a, b = world, world.a, world.b
    session_id = await w.start(a)
    await w.answer(a, session_id, Q_DERIV)
    calls_before = len(w.calls)

    resp = await w.ask(b, session_id, Q_DERIV)
    assert resp.status_code == 404
    assert resp.json()["detail"]["code"] == "ASSISTANT_NOT_FOUND"
    resp = await w.client.get(
        f"/api/assistant/sessions/{session_id}/messages", headers=b.headers)
    assert resp.status_code == 404
    resp = await w.client.post(
        f"/api/assistant/sessions/{session_id}/messages", json={"question": Q_DERIV})
    assert resp.status_code in (401, 403)

    assert len(w.calls) == calls_before
    assert len(await w.history(a, session_id)) == 2


# --------------------------------------------------------------------------- #
# Multi-turn conversations (Req 7.1, 7.3)
# --------------------------------------------------------------------------- #


async def test_multi_turn_conversation_carries_history_and_regrounds_each_answer(world):
    w, a = world, world.a
    session_id = await w.start(a)

    first = await w.answer(a, session_id, Q_DERIV)
    second = await w.answer(a, session_id, Q_PHOTO)
    third = await w.answer(a, session_id, Q_CHAIN_AGAIN)

    call1, call2, call3 = w.calls
    assert call1.conversation is None

    # Turn 2 is sent the first exchange, without citation markers.
    lines2 = call2.conversation.split("\n")
    assert lines2[0] == f"Student: {Q_DERIV}"
    assert lines2[1].startswith("Assistant: ") and len(lines2) == 2
    assert first["answer"].split(" [")[0] in lines2[1]
    assert "[" not in call2.conversation

    # Turn 3 is sent both exchanges, oldest first.
    lines3 = call3.conversation.split("\n")
    assert [line.split(":")[0] for line in lines3] == [
        "Student", "Assistant", "Student", "Assistant"]
    assert lines3[0] == f"Student: {Q_DERIV}" and lines3[2] == f"Student: {Q_PHOTO}"
    assert "[" not in call3.conversation

    # Every answer is grounded in sources retrieved for its own question.
    assert {c["chunk_id"] for c in second["citations"]} == a.chunk_ids("photo", "mito")
    assert {c["chunk_id"] for c in third["citations"]} == a.chunk_ids("chain", "parts")
    assert all(c["answer_available"] for c in (first, second, third))

    # The history lists all six messages in order, and honours ``limit``.
    messages = await w.history(a, session_id)
    assert [m["role"] for m in messages] == ["user", "assistant"] * 3
    assert [m["content"] for m in messages[::2]] == [Q_DERIV, Q_PHOTO, Q_CHAIN_AGAIN]
    assert [m["content"] for m in messages[1::2]] == [
        first["answer"], second["answer"], third["answer"]]
    stamps = [m["timestamp"] for m in messages]
    assert stamps == sorted(stamps) and len(set(stamps)) == 6
    last_two = await w.history(a, session_id, limit=2)
    assert [m["content"] for m in last_two] == [Q_CHAIN_AGAIN, third["answer"]]


async def test_conversations_in_different_sessions_do_not_share_history(world):
    w, a = world, world.a
    one = await w.start(a)
    two = await w.start(a)

    await w.answer(a, one, Q_DERIV)
    await w.answer(a, two, Q_PHOTO)

    assert w.calls[1].conversation is None
    assert [m["content"] for m in await w.history(a, one)][0] == Q_DERIV
    assert [m["content"] for m in await w.history(a, two)][0] == Q_PHOTO
    assert len(await w.history(a, one)) == len(await w.history(a, two)) == 2


# --------------------------------------------------------------------------- #
# "Not available" answers (Req 7.4)
# --------------------------------------------------------------------------- #


async def test_question_the_materials_cannot_answer_says_so_and_the_chat_continues(world):
    w, a = world, world.a
    session_id = await w.start(a)

    body = await w.answer(a, session_id, Q_UNRELATED)

    # Retrieval still returned the nearest chunks; none helped the model.
    (call,) = w.calls
    assert len(call.sources) == 5 and call.cited == []
    assert body["answer"] == NOT_AVAILABLE_MESSAGE
    assert body["answer_available"] is False
    assert body["citations"] == [] and body["confidence"] == 0.0
    assert body["confidence_label"] == "low"
    assert body["invalid_citations"] == []

    stored = (await w.history(a, session_id))[-1]
    assert stored["content"] == NOT_AVAILABLE_MESSAGE and stored["citations"] == []
    assert stored["metadata"]["answer_available"] is False

    # It is a normal exchange: the next question is answered and sees it.
    follow_up = await w.answer(a, session_id, Q_PHOTO)
    assert follow_up["answer_available"] is True
    assert {c["chunk_id"] for c in follow_up["citations"]} == a.chunk_ids("photo", "mito")
    assert w.calls[1].conversation.split("\n") == [
        f"Student: {Q_UNRELATED}", f"Assistant: {NOT_AVAILABLE_MESSAGE}"]
    assert len(await w.history(a, session_id)) == 4


async def test_question_outside_the_sessions_topic_is_not_available(world):
    w, a = world, world.a
    scoped_id = await w.start(a, "calculus")
    open_id = await w.start(a)

    scoped = await w.answer(a, scoped_id, Q_PHOTO)
    unscoped = await w.answer(a, open_id, Q_PHOTO)

    scoped_call, open_call = w.calls
    assert scoped_call.files == {"calculus.pdf"}
    assert scoped["answer"] == NOT_AVAILABLE_MESSAGE
    assert scoped["answer_available"] is False and scoped["citations"] == []
    # The same question without a topic finds the biology notes.
    assert "biology.pdf" in open_call.files
    assert unscoped["answer_available"] is True
    assert {c["chunk_id"] for c in unscoped["citations"]} == a.chunk_ids("photo", "mito")


async def test_topic_without_materials_is_not_available_and_skips_the_model(world):
    w, a = world, world.a
    session_id = await w.start(a, "empty")

    body = await w.answer(a, session_id, Q_DERIV)

    assert w.calls == []
    assert body["answer"] == NOT_AVAILABLE_MESSAGE
    assert body["answer_available"] is False
    assert body["citations"] == [] and body["confidence"] == 0.0
    reply = (await w.history(a, session_id))[-1]
    assert reply["content"] == NOT_AVAILABLE_MESSAGE
    assert reply["metadata"]["retrieved_chunk_ids"] == []
    assert reply["metadata"]["topic_id"] == str(a.topics["empty"])


async def test_student_without_any_materials_gets_not_available(world, env):
    w = world
    newcomer = await _register(w.client, "C")
    session_id = await w.start(newcomer)

    body = await w.answer(newcomer, session_id, Q_DERIV)

    assert w.calls == []
    assert body["answer"] == NOT_AVAILABLE_MESSAGE
    assert body["answer_available"] is False and body["citations"] == []
    assert len(await _stored_rows(env, session_id)) == 2

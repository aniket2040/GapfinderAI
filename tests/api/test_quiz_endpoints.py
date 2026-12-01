"""End-to-end API tests for the quiz endpoints (task 12.4, Req 3.1, 4.1).

The requests go through the real application (``backend.main.app``): real
routers, auth (register + login issue real JWTs), permission checks,
``QuizGenerator`` with the full quiz workflow, ``AttemptService`` and
``AnswerService``. Only infrastructure is replaced:

* ``get_db_session``: one in-memory SQLite engine per test, sessions made
  like production (``expire_on_commit=False``, ``autoflush=False``) and
  committed/rolled back like the real dependency.
* ``get_token_revocation_store``: in-memory store (Redis is not available).
* ``get_quiz_generator``: a real ``QuizGenerator`` whose RAG engine reads the
  user's topic-mapped chunks from the database (no embeddings) and whose
  chat model is scripted (no network).
* ``get_attempt_service``: the real service with a controllable clock.
* ``get_evaluation_trigger``: records the answer ids it is called with.

The unit tests under ``tests/unit`` cover each endpoint with fakes; these
tests cover how the endpoints work together.
"""

from __future__ import annotations

import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, AsyncIterator, Callable, Optional

import httpx
import pytest
import pytest_asyncio
from fastapi import Depends
from sqlalchemy import MetaData, func, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.pool import StaticPool

from backend.ai.quiz_generator import QuizGenerator
from backend.ai.retrieval.types import RetrievedChunk
from backend.database.base import Base, get_db_session
from backend.main import app
from backend.models.document import ContentChunk, Document, DocumentType, UploadStatus
from backend.models.quiz import Answer, QuestionType, Quiz
from backend.models.topic import MappingMethod, Topic, TopicContentMapping
from backend.services.attempt_service import AttemptService, get_attempt_service
from backend.services.evaluation_service import get_evaluation_trigger
from backend.services.quiz_service import get_quiz_generator
from backend.services.token_revocation import (
    InMemoryTokenRevocationStore,
    get_token_revocation_store,
)
from tests.unit.test_quiz_workflow import ScriptedChatModel, good_reply

MCQ, TF = QuestionType.MULTIPLE_CHOICE, QuestionType.TRUE_FALSE
PASSWORD = "correct horse battery"
FILE_NAME = "biology-notes.txt"
TABLES = (
    "users", "documents", "content_chunks", "topics", "topic_content_mappings",
    "questions", "quizzes", "quiz_attempts", "answers",
)
# Keys that must never appear in a question preview or in-progress attempt
ANSWER_KEYS = ("correct_answer", "model_answer", "explanation", "key_points")


@compiles(JSONB, "sqlite")
def _jsonb_as_json_on_sqlite(type_, compiler, **kw):  # pragma: no cover - DDL hook
    return "JSON"


def _sqlite_metadata() -> MetaData:
    metadata = MetaData()
    for name in TABLES:
        table = Base.metadata.tables[name].to_metadata(metadata)
        table.c.id.server_default = None
        if "metadata" in table.c:
            table.c.metadata.server_default = None
        for index in list(table.indexes):
            if index.dialect_options["postgresql"].get("using") == "gin":
                table.indexes.discard(index)
    return metadata


# --------------------------------------------------------------------------- #
# Infrastructure fakes
# --------------------------------------------------------------------------- #


class MaterialsRAG:
    """RAG engine stand-in: the user's chunks mapped to the requested topic."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def retrieve(self, query, user_id, topic_filter=None, top_k=5):
        topic_ids = [uuid.UUID(str(t)) for t in topic_filter or []]
        rows = (
            await self._session.execute(
                select(ContentChunk, Document.file_name, TopicContentMapping.topic_id)
                .join(TopicContentMapping, TopicContentMapping.chunk_id == ContentChunk.id)
                .join(Document, Document.id == ContentChunk.document_id)
                .where(
                    Document.user_id == uuid.UUID(str(user_id)),
                    TopicContentMapping.topic_id.in_(topic_ids),
                )
                .order_by(ContentChunk.chunk_index)
                .limit(top_k)
            )
        ).all()
        return [
            RetrievedChunk(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                content=chunk.content,
                score=1.0 - i / 100,
                metadata={"file_name": file_name},
                chunk_index=chunk.chunk_index,
                topic_ids=(topic_id,),
            )
            for i, (chunk, file_name, topic_id) in enumerate(rows)
        ]


class RecordingTrigger:
    def __init__(self) -> None:
        self.calls: list[uuid.UUID] = []

    async def trigger(self, answer_id: uuid.UUID) -> None:
        self.calls.append(answer_id)


class Clock:
    def __init__(self) -> None:
        self.now = datetime.now(timezone.utc)

    def __call__(self) -> datetime:
        return self.now


async def _no_sleep(_delay: float) -> None:
    return None


class Env:
    """Client, database and fakes of one test."""

    def __init__(self, client: httpx.AsyncClient, factory: async_sessionmaker) -> None:
        self.client = client
        self.factory = factory
        self.clock = Clock()
        self.trigger = RecordingTrigger()
        # Scripted replies for the chat model of the next generate requests
        self.llm_scripts: Callable[[], dict[QuestionType, list[Any]]] = dict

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

    async def seed_materials(self, user_id: uuid.UUID) -> dict[str, uuid.UUID]:
        """Topics A (importance 1.0, 2 chunks), B (0.5, 2 chunks), C (no content)."""
        doc = Document(id=uuid.uuid4(), user_id=user_id, file_name=FILE_NAME,
                       file_path=f"{user_id}/{FILE_NAME}", file_size=1024,
                       mime_type="text/plain", document_type=DocumentType.NOTES,
                       upload_status=UploadStatus.COMPLETED, metadata_={})
        topics = {
            name: Topic(id=uuid.uuid4(), user_id=user_id, name=name, importance=imp,
                        full_path=f"Biology > {name}", description=f"About {name}",
                        metadata_={})
            for name, imp in (("A", 1.0), ("B", 0.5), ("C", 1.0))
        }
        chunks = [
            ContentChunk(
                id=uuid.uuid4(), document_id=doc.id, chunk_index=i,
                content=(f"Section {i} about topic {t}. Cells release energy through "
                         "respiration in the mitochondria, which produces ATP for the "
                         "rest of the cell to use."),
                content_hash=f"{i:064d}", token_count=30, metadata_={},
            )
            for i, t in enumerate("AABB")
        ]
        mappings = [
            TopicContentMapping(topic_id=topics[t].id, chunk_id=chunks[i].id,
                                confidence_score=0.9, mapping_method=MappingMethod.SEMANTIC)
            for i, t in enumerate("AABB")
        ]
        async with self.factory() as session:
            session.add_all([doc, *topics.values(), *chunks])
            await session.flush()
            session.add_all(mappings)
            await session.commit()
        return {name: t.id for name, t in topics.items()}

    async def generate(self, headers: dict[str, str], topic_ids: list[uuid.UUID],
                       question_count: int, **extra: Any) -> httpx.Response:
        body = {"topic_ids": [str(t) for t in topic_ids],
                "question_count": question_count, **extra}
        return await self.client.post("/api/quizzes/generate", json=body, headers=headers)

    async def count(self, model) -> int:
        async with self.factory() as session:
            return await session.scalar(select(func.count()).select_from(model))


@pytest_asyncio.fixture
async def env() -> AsyncIterator[Env]:
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as conn:
        await conn.run_sync(_sqlite_metadata().create_all)
    # Same session options as DatabaseManager
    factory = async_sessionmaker(engine, class_=AsyncSession,
                                 expire_on_commit=False, autoflush=False)

    # httpx's ASGITransport does not run the lifespan, so the app never
    # connects to PostgreSQL.
    transport = httpx.ASGITransport(app=app)
    client = httpx.AsyncClient(transport=transport, base_url="http://test")
    state = Env(client, factory)
    store = InMemoryTokenRevocationStore()

    async def override_db() -> AsyncIterator[AsyncSession]:
        async with factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    async def override_generator(
        session: AsyncSession = Depends(get_db_session),
    ) -> QuizGenerator:
        return QuizGenerator(session, MaterialsRAG(session),
                             llm=ScriptedChatModel(state.llm_scripts()), sleep=_no_sleep)

    async def override_attempts(
        session: AsyncSession = Depends(get_db_session),
    ) -> AttemptService:
        return AttemptService(session, now=state.clock)

    app.dependency_overrides.update({
        get_db_session: override_db,
        get_token_revocation_store: lambda: store,
        get_quiz_generator: override_generator,
        get_attempt_service: override_attempts,
        get_evaluation_trigger: lambda: state.trigger,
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


def _assert_no_answers(resp: httpx.Response) -> None:
    for key in ANSWER_KEYS:
        assert f'"{key}"' not in resp.text
    assert "Stated in the notes" not in resp.text  # explanation text of good_reply


# --------------------------------------------------------------------------- #
# 1. Happy path journey
# --------------------------------------------------------------------------- #


async def test_generate_attempt_and_answer_journey(env: Env):
    alice_id, alice = await env.account("alice")
    topics = await env.seed_materials(alice_id)

    resp = await env.generate(
        alice, [topics["A"], topics["B"]], 6,
        difficulty_distribution={"easy": 0.5, "hard": 0.5},
        question_type_distribution={"multiple_choice": 0.5, "true_false": 0.5},
        title="  Cell biology  ",
    )
    assert resp.status_code == 201, resp.text
    quiz = resp.json()
    assert quiz["title"] == "Cell biology"
    assert quiz["requested_question_count"] == quiz["generated_question_count"] == 6
    assert quiz["is_partial"] is False and quiz["failed_slots"] == []
    questions = quiz["questions"]
    # Importance 1.0 vs 0.5 (Req 3.4); exact difficulty and type splits (Req 3.3)
    assert Counter(q["topic_id"] for q in questions) == {
        str(topics["A"]): 4, str(topics["B"]): 2}
    assert Counter(q["difficulty"] for q in questions) == {"easy": 3, "hard": 3}
    assert Counter(q["question_type"] for q in questions) == {
        "multiple_choice": 3, "true_false": 3}
    for q in questions:
        assert q["citations"] and q["citations"][0]["file_name"] == FILE_NAME
        assert (q["options"] is not None) == (q["question_type"] == "multiple_choice")
    _assert_no_answers(resp)

    quiz_id = quiz["quiz_id"]
    mcq = next(q["id"] for q in questions if q["question_type"] == "multiple_choice")
    tf = next(q["id"] for q in questions if q["question_type"] == "true_false")

    # Start, then start again: the same attempt is returned
    resp = await env.client.post(f"/api/quizzes/{quiz_id}/attempts", headers=alice)
    assert resp.status_code == 201, resp.text
    attempt = resp.json()
    attempt_id = attempt["attempt_id"]
    assert attempt["status"] == "in_progress" and attempt["attempt_number"] == 1
    assert [q["id"] for q in attempt["questions"]] == [q["id"] for q in questions]
    resp = await env.client.post(f"/api/quizzes/{quiz_id}/attempts", headers=alice)
    assert resp.status_code == 200
    assert resp.json()["attempt_id"] == attempt_id

    resp = await env.client.get(f"/api/attempts/{attempt_id}", headers=alice)
    assert resp.status_code == 200
    assert resp.json()["progress"] == {"answered": 0, "total": 6}
    assert resp.json()["results"] is None
    _assert_no_answers(resp)

    # Submit, normalize, resubmit
    answers_url = f"/api/attempts/{attempt_id}/answers"
    resp = await env.client.post(answers_url, headers=alice,
                                 json={"question_id": mcq, "answer": "b)"})
    assert resp.status_code == 201, resp.text
    first = resp.json()
    assert first["answer"] == "B" and first["updated"] is False
    assert first["evaluation_status"] == "pending"
    assert first["progress"] == {"answered": 1, "total": 6}

    resp = await env.client.post(answers_url, headers=alice,
                                 json={"question_id": tf, "answer": "Yes"})
    assert resp.status_code == 201, resp.text
    second = resp.json()
    assert second["answer"] == "true"
    assert second["progress"] == {"answered": 2, "total": 6}

    resp = await env.client.post(answers_url, headers=alice,
                                 json={"question_id": mcq, "answer": " Option C "})
    assert resp.status_code == 200, resp.text
    again = resp.json()
    assert again["answer"] == "C" and again["updated"] is True
    assert again["answer_id"] == first["answer_id"]
    assert again["progress"] == {"answered": 2, "total": 6}

    resp = await env.client.get(f"/api/attempts/{attempt_id}", headers=alice)
    data = resp.json()
    assert data["progress"] == {"answered": 2, "total": 6}
    assert set(data["answered_question_ids"]) == {mcq, tf}
    assert data["status"] == "in_progress" and data["results"] is None
    _assert_no_answers(resp)

    assert [str(a) for a in env.trigger.calls] == [
        first["answer_id"], second["answer_id"], first["answer_id"]]
    assert await env.count(Answer) == 2

    # Another user can neither see nor use Alice's quiz or attempt
    _, bob = await env.account("bob")
    resp = await env.client.get(f"/api/attempts/{attempt_id}", headers=bob)
    assert resp.status_code == 404 and _code(resp) == "ATTEMPT_NOT_FOUND"
    resp = await env.client.post(answers_url, headers=bob,
                                 json={"question_id": mcq, "answer": "A"})
    assert resp.status_code == 404 and _code(resp) == "ATTEMPT_NOT_FOUND"
    resp = await env.client.post(f"/api/quizzes/{quiz_id}/attempts", headers=bob)
    assert resp.status_code == 404 and _code(resp) == "QUIZ_NOT_FOUND"
    assert len(env.trigger.calls) == 3
    async with env.factory() as session:
        stored = await session.scalar(
            select(Answer).where(Answer.question_id == uuid.UUID(mcq)))
        assert stored.student_answer == "C"


# --------------------------------------------------------------------------- #
# 2. Generation configurations
# --------------------------------------------------------------------------- #


async def test_even_coverage_ignores_importance(env: Env):
    user_id, headers = await env.account("alice")
    topics = await env.seed_materials(user_id)
    resp = await env.generate(headers, [topics["A"], topics["B"]], 6,
                              proportional_coverage=False)
    assert resp.status_code == 201, resp.text
    assert Counter(q["topic_id"] for q in resp.json()["questions"]) == {
        str(topics["A"]): 3, str(topics["B"]): 3}


async def test_topics_without_content_are_skipped(env: Env):
    user_id, headers = await env.account("alice")
    topics = await env.seed_materials(user_id)
    resp = await env.generate(headers, [topics["A"], topics["C"]], 3)
    assert resp.status_code == 201, resp.text
    data = resp.json()
    assert data["skipped_topics"] == [{"topic_id": str(topics["C"]), "reason": "no_content"}]
    assert data["generated_question_count"] == 3 and data["is_partial"] is False
    assert {q["topic_id"] for q in data["questions"]} == {str(topics["A"])}
    assert any("no study material" in w for w in data["warnings"])

    resp = await env.generate(headers, [topics["C"]], 3)
    assert resp.status_code == 422
    assert _code(resp) == "INSUFFICIENT_CONTENT"
    assert await env.count(Quiz) == 1


async def test_foreign_or_unknown_topics_are_not_found(env: Env):
    alice_id, alice = await env.account("alice")
    topics = await env.seed_materials(alice_id)
    _, bob = await env.account("bob")

    for headers, topic_ids in (
        (bob, [topics["A"]]),
        (alice, [uuid.uuid4()]),
        (alice, [topics["A"], uuid.uuid4()]),
    ):
        resp = await env.generate(headers, topic_ids, 2)
        assert resp.status_code == 404, resp.text
        assert _code(resp) == "TOPICS_NOT_FOUND"
    assert await env.count(Quiz) == 0


async def test_exclude_seen_questions_on_regeneration(env: Env):
    user_id, headers = await env.account("alice")
    topics = await env.seed_materials(user_id)
    mcq_only = {"question_type_distribution": {"multiple_choice": 1.0}}
    # Every request's chat model starts with the same two stems
    env.llm_scripts = lambda: {MCQ: [good_reply(MCQ, 9001), good_reply(MCQ, 9002)]}

    resp = await env.generate(headers, [topics["A"]], 2, **mcq_only)
    assert resp.status_code == 201, resp.text
    first_stems = {q["question_text"] for q in resp.json()["questions"]}
    assert len(first_stems) == 2

    # Two repeats and one new question: a partial quiz with the new one only
    resp = await env.generate(headers, [topics["A"]], 3, **mcq_only)
    assert resp.status_code == 201, resp.text
    data = resp.json()
    assert data["is_partial"] is True and data["generated_question_count"] == 1
    assert not {q["question_text"] for q in data["questions"]} & first_stems
    assert [f["reason"] for f in data["failed_slots"]] == ["seen_before", "seen_before"]

    # Repeats are allowed when exclude_seen_questions is false
    resp = await env.generate(headers, [topics["A"]], 2, exclude_seen_questions=False,
                              **mcq_only)
    assert resp.status_code == 201, resp.text
    assert {q["question_text"] for q in resp.json()["questions"]} == first_stems

    # Only repeats: nothing new to ask
    resp = await env.generate(headers, [topics["A"]], 2, **mcq_only)
    assert resp.status_code == 422
    assert _code(resp) == "INSUFFICIENT_CONTENT"
    assert await env.count(Quiz) == 3


# --------------------------------------------------------------------------- #
# 3. Validation errors
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "changes",
    [
        {"question_count": 0},
        {"question_count": 101},
        {"topic_ids": []},
        {"topic_ids": [str(uuid.uuid4()) for _ in range(51)]},
        {"topic_ids": ["not-a-uuid"]},
        {"difficulty_distribution": {"easy": 0.5, "hard": 0.4}},
        {"difficulty_distribution": {"extreme": 1.0}},
        {"difficulty_distribution": {}},
        {"question_type_distribution": {"multiple_choice": 1.5, "true_false": -0.5}},
        {"question_type_distribution": {"essay": 1.0}},
        {"title": "x" * 256},
        {"time_limit_minutes": 10},
    ],
    ids=lambda c: next(iter(c)) + ":" + str(c[next(iter(c))])[:20],
)
async def test_generate_rejects_invalid_configuration(env: Env, changes):
    user_id, headers = await env.account("alice")
    topics = await env.seed_materials(user_id)
    body = {"topic_ids": [str(topics["A"])], "question_count": 2, **changes}
    resp = await env.client.post("/api/quizzes/generate", json=body, headers=headers)
    assert resp.status_code == 422, resp.text
    assert isinstance(resp.json()["detail"], list)  # request validation error
    assert await env.count(Quiz) == 0


async def test_bad_uuids_in_path_are_422(env: Env):
    _, headers = await env.account("alice")
    for method, url, body in (
        ("POST", "/api/quizzes/not-a-uuid/attempts", None),
        ("GET", "/api/attempts/123", None),
        ("POST", "/api/attempts/xyz/answers",
         {"question_id": str(uuid.uuid4()), "answer": "A"}),
    ):
        resp = await env.client.request(method, url, json=body, headers=headers)
        assert resp.status_code == 422, (url, resp.text)


async def test_answer_validation_errors(env: Env):
    user_id, headers = await env.account("alice")
    topics = await env.seed_materials(user_id)
    resp = await env.generate(
        headers, [topics["A"]], 2,
        question_type_distribution={"multiple_choice": 0.5, "true_false": 0.5},
    )
    questions = resp.json()["questions"]
    mcq = next(q["id"] for q in questions if q["question_type"] == "multiple_choice")
    tf = next(q["id"] for q in questions if q["question_type"] == "true_false")
    other = await env.generate(headers, [topics["B"]], 1)
    other_question = other.json()["questions"][0]["id"]

    attempt = await env.client.post(
        f"/api/quizzes/{resp.json()['quiz_id']}/attempts", headers=headers)
    url = f"/api/attempts/{attempt.json()['attempt_id']}/answers"

    cases = [
        # (body, status, error code or None for request validation)
        ({"question_id": mcq, "answer": ""}, 422, None),
        ({"question_id": mcq, "answer": " \n\t "}, 422, "INVALID_ANSWER_FORMAT"),
        ({"question_id": mcq, "answer": "x" * 5001}, 422, "INVALID_ANSWER_FORMAT"),
        ({"question_id": mcq, "answer": "x" * 6001}, 422, None),
        ({"question_id": mcq, "answer": "B\x00"}, 422, "INVALID_ANSWER_FORMAT"),
        ({"question_id": mcq, "answer": "E"}, 422, "INVALID_ANSWER_FORMAT"),
        ({"question_id": tf, "answer": "maybe"}, 422, "INVALID_ANSWER_FORMAT"),
        ({"question_id": mcq, "answer": "B", "score": 1.0}, 422, None),
        ({"question_id": "nope", "answer": "B"}, 422, None),
        ({"answer": "B"}, 422, None),
        ({"question_id": other_question, "answer": "true"}, 404, "QUESTION_NOT_IN_QUIZ"),
        ({"question_id": str(uuid.uuid4()), "answer": "B"}, 404, "QUESTION_NOT_IN_QUIZ"),
    ]
    for body, expected_status, expected_code in cases:
        resp = await env.client.post(url, json=body, headers=headers)
        assert resp.status_code == expected_status, (body, resp.text)
        if expected_code is None:
            assert isinstance(resp.json()["detail"], list), body
        else:
            assert _code(resp) == expected_code, (body, resp.text)

    assert env.trigger.calls == []
    assert await env.count(Answer) == 0
    # The attempt is still usable after the rejected submissions
    resp = await env.client.post(url, json={"question_id": tf, "answer": "F"},
                                 headers=headers)
    assert resp.status_code == 201, resp.text
    assert resp.json()["answer"] == "false"


async def test_expired_attempt_rejects_answers(env: Env):
    user_id, headers = await env.account("alice")
    topics = await env.seed_materials(user_id)
    resp = await env.generate(headers, [topics["A"]], 1)
    quiz_id = resp.json()["quiz_id"]
    question_id = resp.json()["questions"][0]["id"]
    async with env.factory() as session:
        quiz = await session.get(Quiz, uuid.UUID(quiz_id))
        quiz.configuration = {**quiz.configuration, "time_limit_minutes": 5}
        await session.commit()

    resp = await env.client.post(f"/api/quizzes/{quiz_id}/attempts", headers=headers)
    attempt = resp.json()
    expires_at = datetime.fromisoformat(attempt["expires_at"])
    assert expires_at - env.clock.now == timedelta(minutes=5)

    env.clock.now += timedelta(minutes=6)
    resp = await env.client.post(
        f"/api/attempts/{attempt['attempt_id']}/answers", headers=headers,
        json={"question_id": question_id, "answer": "A"})
    assert resp.status_code == 409, resp.text
    assert _code(resp) == "ATTEMPT_EXPIRED"
    assert await env.count(Answer) == 0
    assert env.trigger.calls == []

    data = (await env.client.get(f"/api/attempts/{attempt['attempt_id']}",
                                 headers=headers)).json()
    assert data["status"] == "abandoned" and data["end_reason"] == "expired"

    # Starting again gives a fresh attempt
    resp = await env.client.post(f"/api/quizzes/{quiz_id}/attempts", headers=headers)
    assert resp.status_code == 201
    assert resp.json()["attempt_id"] != attempt["attempt_id"]
    assert resp.json()["attempt_number"] == 2


async def test_endpoints_require_a_valid_token(env: Env):
    ids = str(uuid.uuid4())
    requests = (
        ("POST", "/api/quizzes/generate", {"topic_ids": [ids], "question_count": 1}),
        ("POST", f"/api/quizzes/{ids}/attempts", None),
        ("GET", f"/api/attempts/{ids}", None),
        ("POST", f"/api/attempts/{ids}/answers", {"question_id": ids, "answer": "A"}),
    )
    for headers in ({}, {"Authorization": "Bearer not-a-jwt"}):
        for method, url, body in requests:
            resp = await env.client.request(method, url, json=body, headers=headers)
            assert resp.status_code == 401, (url, resp.text)
            assert resp.headers.get("www-authenticate") == "Bearer"

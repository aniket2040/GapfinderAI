"""End-to-end test of the gap analysis workflow (task 31.2, Req 5.1, 5.2, 5.3, 5.6).

A student takes several quizzes through the API and reads the gap analysis
after each one:

    register/login -> generate quiz -> start attempt -> submit answers
    (evaluated inline) -> GET /api/gaps/analysis, /trends, /topics/{id}

The requests go through the real application (``backend.main.app``): real
routers, auth, ``QuizGenerator`` with the quiz workflow, ``AttemptService``,
``AnswerService``, the real ``AnswerEvaluator`` (inline), ``GapReportService``
and ``GapAnalyzer`` with the full gap workflow. Only infrastructure is
replaced:

* ``get_db_session``: one in-memory SQLite engine per test.
* ``get_token_revocation_store``: in-memory store (no Redis).
* ``get_quiz_generator``: real generator, scripted chat model, RAG engine that
  reads the user's topic-mapped chunks from the database.
* ``get_attempt_service`` / ``get_evaluation_trigger`` / ``get_gap_report_service``:
  the real services sharing one controllable clock. The evaluator and the gap
  analyzer have no chat model, so only multiple-choice and true/false
  questions are used and the deterministic gap fallbacks run.

The application has no endpoint that completes an attempt, so the test marks
attempts completed in the database after the answers were submitted. Each
attempt is taken one day after the previous one.

Quizzes cover three topics with four questions each. The number of correct
answers per attempt is fixed per topic, which gives:

========  =========  ==========  ============================
Topic     Correct    Per attempt  Expected outcome
========  =========  ==========  ============================
Genetics  0, 1, 2    0, 25, 50 %  25%: weak, improving
Photosyn. 2, 3, 2    50, 75, 50   58.3%: medium, stable
Respir.   4, 3, 2    100, 75, 50  75%: strong, declining
========  =========  ==========  ============================
"""

from __future__ import annotations

import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import AsyncIterator

import httpx
import pytest
import pytest_asyncio
from fastapi import Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from backend.ai.answer_evaluator_service import AnswerEvaluator, InlineEvaluationTrigger
from backend.ai.gap_analyzer import GapAnalyzer
from backend.ai.quiz_generator import QuizGenerator
from backend.database.base import get_db_session
from backend.main import app
from backend.models.document import ContentChunk, Document, DocumentType, UploadStatus
from backend.models.quiz import Answer, AttemptStatus, Question, QuestionType, QuizAttempt
from backend.models.topic import MappingMethod, Topic, TopicContentMapping
from backend.services.attempt_service import AttemptService, get_attempt_service
from backend.services.evaluation_service import (
    AnswerEvaluationTrigger,
    get_evaluation_trigger,
)
from backend.services.gap_service import GapReportService, get_gap_report_service
from backend.services.quiz_service import get_quiz_generator
from backend.services.token_revocation import (
    InMemoryTokenRevocationStore,
    get_token_revocation_store,
)
from tests.api.test_quiz_endpoints import MaterialsRAG
from tests.unit.test_gap_performance import sqlite_metadata
from tests.unit.test_quiz_workflow import ScriptedChatModel

PASSWORD = "correct horse battery"
FILE_NAME = "biology-notes.txt"
TTL = 3600
T0 = datetime(2024, 3, 1, 10, 0, tzinfo=timezone.utc)

WEAK, MID, STRONG = "Genetics", "Photosynthesis", "Cell Respiration"
CHUNK_BODY = ("Section {i} about {topic}. Cells release energy through respiration in the "
              "mitochondria, which produces ATP for the rest of the cell to use.")
# Correct answers per attempt (of PER_TOPIC questions on each topic)
PER_TOPIC = 4
CORRECT = {WEAK: (0, 1, 2), MID: (2, 3, 2), STRONG: (4, 3, 2)}
MCQ_TF_ONLY = {"multiple_choice": 0.5, "true_false": 0.5}


class Clock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        return self.now


async def _no_sleep(_delay: float) -> None:
    return None


class Env:
    """Client, database and clock of one test."""

    def __init__(self, client: httpx.AsyncClient, factory: async_sessionmaker) -> None:
        self.client = client
        self.factory = factory
        self.clock = Clock()
        self.chunks: dict[uuid.UUID, set[str]] = {}  # topic id -> chunk ids

    async def account(self, name: str) -> tuple[uuid.UUID, dict[str, str]]:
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
        """Three topics with two mapped chunks each, all from one notes file."""
        doc = Document(id=uuid.uuid4(), user_id=user_id, file_name=FILE_NAME,
                       file_path=f"{user_id}/{FILE_NAME}", file_size=1024,
                       mime_type="text/plain", document_type=DocumentType.NOTES,
                       upload_status=UploadStatus.COMPLETED, metadata_={})
        topics = {
            name: Topic(id=uuid.uuid4(), user_id=user_id, name=name, importance=1.0,
                        full_path=f"Biology > {name}", description=f"About {name}",
                        metadata_={})
            for name in (WEAK, MID, STRONG)
        }
        chunks, mappings = [], []
        for t_index, topic in enumerate(topics.values()):
            for c_index in range(2):
                chunk = ContentChunk(
                    id=uuid.uuid4(), document_id=doc.id, chunk_index=t_index * 2 + c_index,
                    content=CHUNK_BODY.format(i=c_index, topic=topic.name),
                    content_hash=f"{t_index * 2 + c_index:064d}", token_count=30,
                    metadata_={})
                chunks.append(chunk)
                mappings.append(TopicContentMapping(
                    topic_id=topic.id, chunk_id=chunk.id, confidence_score=0.9,
                    mapping_method=MappingMethod.SEMANTIC))
                self.chunks.setdefault(topic.id, set()).add(str(chunk.id))
        async with self.factory() as session:
            session.add_all([doc, *topics.values(), *chunks])
            await session.flush()
            session.add_all(mappings)
            await session.commit()
        return {name: t.id for name, t in topics.items()}

    async def generate_quiz(self, headers: dict[str, str],
                            topics: dict[str, uuid.UUID], per_topic: int) -> dict:
        resp = await self.client.post("/api/quizzes/generate", headers=headers, json={
            "topic_ids": [str(t) for t in topics.values()],
            "question_count": per_topic * len(topics),
            "question_type_distribution": MCQ_TF_ONLY,
            "proportional_coverage": False,
        })
        assert resp.status_code == 201, resp.text
        quiz = resp.json()
        assert quiz["is_partial"] is False
        assert Counter(q["topic_id"] for q in quiz["questions"]) == {
            str(t): per_topic for t in topics.values()}
        return quiz

    async def take_attempt(self, headers: dict[str, str], quiz: dict,
                           topics: dict[str, uuid.UUID],
                           correct_by_topic: dict[str, int]) -> uuid.UUID:
        """Start an attempt and answer so that ``correct_by_topic[name]`` per topic are right.

        Every answer is evaluated inline; the evaluator's scores are checked
        against the intended outcome. Then the attempt is marked completed.
        """
        resp = await self.client.post(f"/api/quizzes/{quiz['quiz_id']}/attempts",
                                      headers=headers)
        assert resp.status_code == 201, resp.text
        attempt_id = uuid.UUID(resp.json()["attempt_id"])

        name_by_id = {str(t): n for n, t in topics.items()}
        async with self.factory() as session:
            rows = {str(q.id): q for q in await session.scalars(
                select(Question).where(
                    Question.id.in_([uuid.UUID(q["id"]) for q in quiz["questions"]])))}
        seen: Counter = Counter()
        intended: dict[str, bool] = {}
        for q in quiz["questions"]:
            topic = name_by_id[q["topic_id"]]
            right = seen[topic] < correct_by_topic[topic]
            seen[topic] += 1
            intended[q["id"]] = right
            resp = await self.client.post(
                f"/api/attempts/{attempt_id}/answers", headers=headers,
                json={"question_id": q["id"],
                      "answer": _answer(rows[q["id"]], right)})
            assert resp.status_code == 201, resp.text
            assert resp.json()["evaluation_status"] == "completed", resp.text

        async with self.factory() as session:
            answers = (await session.scalars(
                select(Answer).where(Answer.attempt_id == attempt_id))).all()
            assert len(answers) == len(quiz["questions"])
            for a in answers:
                assert a.evaluation_score == (1.0 if intended[str(a.question_id)] else 0.0)
            attempt = await session.get(QuizAttempt, attempt_id)
            attempt.status = AttemptStatus.COMPLETED
            attempt.completed_at = self.clock.now
            await session.commit()
        return attempt_id

    async def gaps(self, headers: dict[str, str], path: str = "analysis", **params):
        resp = await self.client.get(f"/api/gaps/{path}", headers=headers,
                                     params=params or None)
        assert resp.status_code == 200, resp.text
        return resp.json()

    def next_day(self, day: int) -> None:
        self.clock.now = T0 + timedelta(days=day)

    def after_attempt(self) -> None:
        """Analyses run after the answers were evaluated."""
        self.clock.now += timedelta(hours=1)


def _answer(question: Question, right: bool) -> str:
    correct = question.correct_answer
    if right:
        return correct
    if question.question_type == QuestionType.TRUE_FALSE:
        return "false" if correct == "true" else "true"
    return next(key for key in sorted(question.options) if key != correct)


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
                             llm=ScriptedChatModel({}), sleep=_no_sleep)

    async def override_attempts(
        session: AsyncSession = Depends(get_db_session),
    ) -> AttemptService:
        return AttemptService(session, now=state.clock)

    async def override_trigger(
        session: AsyncSession = Depends(get_db_session),
    ) -> AnswerEvaluationTrigger:
        return InlineEvaluationTrigger(
            lambda: AnswerEvaluator(session, now=state.clock, sleep=_no_sleep))

    async def override_gap_service(
        session: AsyncSession = Depends(get_db_session),
    ) -> GapReportService:
        analyzer = GapAnalyzer(session, now=state.clock, sleep=_no_sleep)
        return GapReportService(analyzer, ttl_seconds=TTL, now=state.clock)

    app.dependency_overrides.update({
        get_db_session: override_db,
        get_token_revocation_store: lambda: store,
        get_quiz_generator: override_generator,
        get_attempt_service: override_attempts,
        get_evaluation_trigger: override_trigger,
        get_gap_report_service: override_gap_service,
    })
    try:
        yield state
    finally:
        app.dependency_overrides.clear()
        await client.aclose()
        await engine.dispose()


def _entry(report: dict, topic_id: uuid.UUID) -> dict:
    return next(t for t in report["topics"] if t["topic_id"] == str(topic_id))


async def _take_all(env: Env, headers, topics) -> list[uuid.UUID]:
    """Three quizzes, one attempt each, one day apart."""
    attempts = []
    for day in range(3):
        env.next_day(day)
        quiz = await env.generate_quiz(headers, topics, PER_TOPIC)
        attempts.append(await env.take_attempt(
            headers, quiz, topics, {n: c[day] for n, c in CORRECT.items()}))
    env.after_attempt()
    return attempts


# --------------------------------------------------------------------------- #
# 1. Quizzes -> classifications and trends after each attempt (Req 5.1-5.3)
# --------------------------------------------------------------------------- #


async def test_gap_analysis_follows_quizzes_taken_over_time(env: Env):
    user_id, headers = await env.account("alice")
    topics = await env.seed_materials(user_id)

    # No quiz yet: an empty report that says so
    env.clock.now = T0 - timedelta(days=1)
    empty = (await env.gaps(headers))["report"]
    assert empty["has_data"] is False and empty["topics"] == []
    assert empty["summary"]["answers"] == 0 and empty["warnings"]

    # --- Attempt 1: one data point per topic, so no trend yet --------------
    env.next_day(0)
    quiz = await env.generate_quiz(headers, topics, PER_TOPIC)
    await env.take_attempt(headers, quiz, topics, {n: c[0] for n, c in CORRECT.items()})
    env.after_attempt()
    data = await env.gaps(headers)
    assert data["cache"]["source"] == "computed", (data["cache"], empty["generated_at"])
    report = data["report"]
    assert report["has_data"] is True
    assert report["summary"]["answers"] == 12 and report["summary"]["attempts"] == 1
    for name, pct, level in ((WEAK, 0.0, "weak"), (MID, 50.0, "medium"),
                             (STRONG, 100.0, "strong")):
        entry = _entry(report, topics[name])
        assert entry["score_pct"] == pytest.approx(pct), name
        assert entry["level"] == level, name
        assert entry["trend"]["direction"] == "insufficient_data", name
        assert entry["trend"]["n_points"] == 1, name
    assert report["weak_topic_ids"] == [str(topics[WEAK])]

    # --- Attempt 2: the first trends appear ---------------------------------
    env.next_day(1)
    quiz = await env.generate_quiz(headers, topics, PER_TOPIC)
    await env.take_attempt(headers, quiz, topics, {n: c[1] for n, c in CORRECT.items()})
    env.after_attempt()
    data = await env.gaps(headers)
    # New evidence invalidated the stored report
    assert data["cache"]["cached"] is False and data["cache"]["source"] == "computed"
    report = data["report"]
    assert report["summary"]["answers"] == 24 and report["summary"]["attempts"] == 2
    trends = (await env.gaps(headers, "trends"))["topics"]
    by_id = {t["topic_id"]: t["trend"] for t in trends}
    assert by_id[str(topics[WEAK])]["direction"] == "improving"
    assert by_id[str(topics[WEAK])]["recent_scores"] == pytest.approx([0.0, 25.0])
    assert by_id[str(topics[STRONG])]["direction"] == "declining"
    assert by_id[str(topics[STRONG])]["recent_scores"] == pytest.approx([100.0, 75.0])
    # Two points rising from 50% to 75%: improving for now
    assert by_id[str(topics[MID])]["direction"] == "improving"
    assert _entry(report, topics[MID])["level"] == "medium"
    assert _entry(report, topics[MID])["score_pct"] == pytest.approx(62.5)

    # --- Attempt 3: the final picture ----------------------------------------
    env.next_day(2)
    quiz = await env.generate_quiz(headers, topics, PER_TOPIC)
    await env.take_attempt(headers, quiz, topics, {n: c[2] for n, c in CORRECT.items()})
    env.after_attempt()
    data = await env.gaps(headers)
    assert data["cache"]["cached"] is False
    report = data["report"]
    summary = report["summary"]
    assert summary["answers"] == 36 and summary["attempts"] == 3
    assert (summary["weak"], summary["medium"], summary["strong"]) == (1, 1, 1)
    assert summary["overall_score_pct"] == pytest.approx(19 / 36 * 100, abs=1e-2)
    assert report["weak_topic_ids"] == [str(topics[WEAK])]
    assert report["medium_topic_ids"] == [str(topics[MID])]
    assert report["strong_topic_ids"] == [str(topics[STRONG])]

    expected = {WEAK: (25.0, "weak", "improving", 25.0, [0.0, 25.0, 50.0]),
                MID: (7 / 12 * 100, "medium", "stable", 0.0, [50.0, 75.0, 50.0]),
                STRONG: (75.0, "strong", "declining", -25.0, [100.0, 75.0, 50.0])}
    for name, (pct, level, direction, slope, points) in expected.items():
        entry = _entry(report, topics[name])
        assert entry["score_pct"] == pytest.approx(pct, abs=1e-2), name
        assert entry["level"] == level, name
        # Evidence lists evaluated answers of the topic (capped by the report)
        assert 1 <= len(entry["evidence"]) <= 12, name
        assert entry["explanation"], name
        trend = entry["trend"]
        assert trend["direction"] == direction, name
        assert trend["n_points"] == 3, name
        assert trend["slope"] == pytest.approx(slope), name
        assert trend["recent_scores"] == pytest.approx(points), name

    # The trends endpoint agrees with the report and covers the overall trend
    trends = await env.gaps(headers, "trends")
    by_id = {t["topic_id"]: t for t in trends["topics"]}
    for name, (pct, level, direction, *_rest) in expected.items():
        assert by_id[str(topics[name])]["level"] == level
        assert by_id[str(topics[name])]["trend"]["direction"] == direction
    assert trends["overall_trend"]["n_points"] == 3

    # Trend window: only the last two attempts (days 1 and 2)
    window = await env.gaps(headers, "trends", topic_ids=[str(topics[WEAK])],
                            since=(T0 + timedelta(days=1)).isoformat())
    trend = window["topics"][0]["trend"]
    assert trend["n_points"] == 2
    assert trend["recent_scores"] == pytest.approx([25.0, 50.0])

    # A repeat read within the TTL reuses the report stored by the last analysis
    again = await env.gaps(headers)
    assert again["cache"]["cached"] is True
    assert again["cache"]["gap_report_id"] == data["cache"]["gap_report_id"]
    assert again["report"] == report


# --------------------------------------------------------------------------- #
# 2. Recommendations with study material sections (Req 5.6)
# --------------------------------------------------------------------------- #


async def test_recommendations_point_to_study_material_sections(env: Env):
    user_id, headers = await env.account("alice")
    topics = await env.seed_materials(user_id)
    await _take_all(env, headers, topics)

    report = (await env.gaps(headers))["report"]
    recs = report["recommendations"]
    assert recs, "expected recommendations"
    assert report["summary"]["recommendations"] == len(recs)
    scores = [r["priority_score"] for r in recs]
    assert scores == sorted(scores, reverse=True)
    for r in recs:
        assert r["title"].strip() and r["reason"].strip()
        assert r["priority"] in ("high", "medium", "low")
        assert r["estimated_minutes"] > 0
        assert r["topic_ids"], r
        known = set().union(*env.chunks.values())
        for c in r["citations"]:  # only the user's own material
            assert c["chunk_id"] in known
            assert c["file_name"] == FILE_NAME

    # The weak topic gets a review recommendation naming sections of its notes
    weak_id = topics[WEAK]
    (review,) = [r for r in recs
                 if r["kind"] == "review_material" and r["topic_ids"] == [str(weak_id)]]
    assert WEAK in review["reason"] and "weak" in review["reason"]
    assert review["priority"] == "high"
    # Sections cited by the questions answered wrongly, else the topic's mapped sections
    assert review["source_origin"] in ("cited", "mapped")
    cited = {c["chunk_id"] for c in review["citations"]}
    assert cited and cited <= env.chunks[weak_id]  # only this topic's sections
    for c in review["citations"]:
        assert f"[{c['marker']}] {FILE_NAME}, section {c['chunk_index'] + 1}" \
            in review["description"]

    # Weak topic outranks the strong topic's recommendations (if any)
    strong_recs = [r for r in recs if r["topic_ids"] == [str(topics[STRONG])]]
    assert all(review["priority_score"] > r["priority_score"] for r in strong_recs)

    # The topic detail endpoint gives the same recommendation for the weak topic
    detail = await env.gaps(headers, f"topics/{weak_id}")
    assert detail["topic"]["level"] == "weak"
    assert detail["topic"]["trend"]["direction"] == "improving"
    assert detail["cache"]["cached"] is True  # taken from the fresh report
    assert [r["id"] for r in detail["recommendations"]] == [
        r["id"] for r in recs if str(weak_id) in r["topic_ids"]]
    assert any(r["kind"] == "review_material" for r in detail["recommendations"])


async def test_students_do_not_see_each_others_gap_reports(env: Env):
    alice_id, alice = await env.account("alice")
    topics = await env.seed_materials(alice_id)
    await _take_all(env, alice, topics)
    _, bob = await env.account("bob")

    alice_report = (await env.gaps(alice))["report"]
    bob_data = await env.gaps(bob)
    assert bob_data["report"]["has_data"] is False
    assert bob_data["report"]["topics"] == []
    # Only the "take a quiz first" hint, without topics or sources
    assert all(r["topic_ids"] == [] and r["citations"] == []
               for r in bob_data["report"]["recommendations"])
    assert bob_data["cache"]["gap_report_id"] != (await env.gaps(alice))["cache"]["gap_report_id"]
    assert alice_report["summary"]["answers"] == 36
    for topic_id in topics.values():
        assert str(topic_id) not in str(bob_data)


# --------------------------------------------------------------------------- #
# 3. Classification boundaries (Req 5.3)
# --------------------------------------------------------------------------- #


async def test_classification_thresholds_through_the_api(env: Env):
    """40% is weak, 60% medium, 80% strong (five questions per topic)."""
    user_id, headers = await env.account("alice")
    topics = await env.seed_materials(user_id)

    env.next_day(0)
    quiz = await env.generate_quiz(headers, topics, per_topic=5)
    await env.take_attempt(headers, quiz, topics, {WEAK: 2, MID: 3, STRONG: 4})
    env.after_attempt()

    report = (await env.gaps(headers))["report"]
    assert _entry(report, topics[WEAK])["score_pct"] == pytest.approx(40.0)
    assert _entry(report, topics[WEAK])["level"] == "weak"
    assert _entry(report, topics[MID])["score_pct"] == pytest.approx(60.0)
    assert _entry(report, topics[MID])["level"] == "medium"
    assert _entry(report, topics[STRONG])["score_pct"] == pytest.approx(80.0)
    assert _entry(report, topics[STRONG])["level"] == "strong"

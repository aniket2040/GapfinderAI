"""API tests for quiz attempt endpoints (task 12.2, Req 3.1).

POST /api/quizzes/{quiz_id}/attempts and GET /api/attempts/{attempt_id} run
against the real routers and ``AttemptService`` on in-memory SQLite.
``httpx.AsyncClient`` keeps the app and the database on one event loop.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import AsyncIterator

import httpx
import pytest_asyncio
from fastapi import FastAPI

from backend.api.dependencies import get_current_user
from backend.api.routes import attempts as attempt_routes
from backend.api.routes import quizzes as quiz_routes
from backend.models.quiz import Answer, AttemptStatus, QuizAttempt
from backend.services.attempt_service import AttemptService, get_attempt_service
from tests.unit.test_attempt_service import Clock, make_factory, make_user, seed_quiz


@pytest_asyncio.fixture
async def env() -> AsyncIterator[dict]:
    engine, factory = await make_factory()
    clock = Clock()
    user = make_user()
    async with factory() as session:
        session.add(user)
        await session.commit()

        app = FastAPI()
        app.include_router(quiz_routes.router, prefix="/api")
        app.include_router(attempt_routes.router, prefix="/api")
        state = {"user": user}
        app.dependency_overrides[get_current_user] = lambda: state["user"]
        app.dependency_overrides[get_attempt_service] = lambda: AttemptService(
            session, default_timeout_minutes=60, now=clock
        )
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            yield {"client": client, "session": session, "user": user,
                   "clock": clock, "state": state}
    await engine.dispose()


async def test_start_attempt_201_then_200(env):
    client, session, user = env["client"], env["session"], env["user"]
    quiz, questions = await seed_quiz(session, user)

    resp = await client.post(f"/api/quizzes/{quiz.id}/attempts")
    assert resp.status_code == 201, resp.text
    data = resp.json()
    assert data["quiz_id"] == str(quiz.id)
    assert data["quiz_title"] == "Biology quiz"
    assert data["status"] == "in_progress"
    assert data["attempt_number"] == 1
    assert data["progress"] == {"answered": 0, "total": 3}
    assert data["answered_question_ids"] == []
    assert [q["id"] for q in data["questions"]] == [str(q.id) for q in questions]
    assert data["expires_at"] is not None
    assert data["results"] is None and data["total_score"] is None
    assert "SECRET" not in resp.text

    again = await client.post(f"/api/quizzes/{quiz.id}/attempts")
    assert again.status_code == 200
    assert again.json()["attempt_id"] == data["attempt_id"]


async def test_start_attempt_errors(env):
    client, session = env["client"], env["session"]
    other = make_user()
    session.add(other)
    others_quiz, _ = await seed_quiz(session, other)
    empty_quiz, _ = await seed_quiz(session, env["user"], 0)

    resp = await client.post(f"/api/quizzes/{others_quiz.id}/attempts")
    assert resp.status_code == 404
    assert resp.json()["detail"]["code"] == "QUIZ_NOT_FOUND"

    resp = await client.post(f"/api/quizzes/{empty_quiz.id}/attempts")
    assert resp.status_code == 409
    assert resp.json()["detail"]["code"] == "QUIZ_EMPTY"

    resp = await client.post("/api/quizzes/not-a-uuid/attempts")
    assert resp.status_code == 422


async def test_get_in_progress_attempt_hides_feedback(env):
    client, session, user = env["client"], env["session"], env["user"]
    quiz, questions = await seed_quiz(session, user)
    attempt_id = (await client.post(f"/api/quizzes/{quiz.id}/attempts")).json()["attempt_id"]
    session.add(Answer(id=uuid.uuid4(), attempt_id=uuid.UUID(attempt_id),
                       question_id=questions[1].id, student_answer="B",
                       evaluation_score=1.0, evaluation_feedback="SECRET-feedback",
                       metadata_={}))
    await session.commit()

    resp = await client.get(f"/api/attempts/{attempt_id}")
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["progress"] == {"answered": 1, "total": 3}
    assert data["answered_question_ids"] == [str(questions[1].id)]
    assert data["results"] is None
    assert "SECRET" not in resp.text


async def test_get_completed_attempt_includes_results(env):
    client, session, user = env["client"], env["session"], env["user"]
    quiz, questions = await seed_quiz(session, user, 2)
    attempt_id = (await client.post(f"/api/quizzes/{quiz.id}/attempts")).json()["attempt_id"]
    attempt = await session.get(QuizAttempt, uuid.UUID(attempt_id))
    now = datetime.now(timezone.utc)
    session.add_all([
        Answer(id=uuid.uuid4(), attempt_id=attempt.id, question_id=questions[0].id,
               student_answer="A", evaluation_score=1.0, evaluation_feedback="Correct!",
               evaluation_citations=[{"document_id": str(uuid.uuid4()), "file_name": "n.pdf",
                                      "chunk_index": 2, "snippet": "see here"}],
               evaluation_confidence=0.9, evaluated_at=now, metadata_={}),
        Answer(id=uuid.uuid4(), attempt_id=attempt.id, question_id=questions[1].id,
               student_answer="C", evaluation_score=0.5, evaluation_feedback="Partly.",
               metadata_={}),
    ])
    attempt.status = AttemptStatus.COMPLETED
    attempt.completed_at = now
    attempt.total_score = 0.75
    await session.commit()

    data = (await client.get(f"/api/attempts/{attempt_id}")).json()
    assert data["status"] == "completed"
    assert data["total_score"] == 0.75
    assert data["expires_at"] is None
    first, second = data["results"]
    assert first["question_id"] == str(questions[0].id)
    assert first["is_correct"] is True and first["feedback"] == "Correct!"
    assert first["citations"][0]["file_name"] == "n.pdf"
    assert second["is_correct"] is False and second["score"] == 0.5
    assert "SECRET-correct" not in str(data)


async def test_get_expired_attempt_reports_abandoned(env):
    client, session, user, clock = env["client"], env["session"], env["user"], env["clock"]
    quiz, _ = await seed_quiz(session, user)
    attempt_id = (await client.post(f"/api/quizzes/{quiz.id}/attempts")).json()["attempt_id"]
    clock.now += timedelta(minutes=61)
    data = (await client.get(f"/api/attempts/{attempt_id}")).json()
    assert data["status"] == "abandoned"
    assert data["end_reason"] == "expired"
    assert data["expires_at"] is None


async def test_get_other_users_or_missing_attempt_is_404(env):
    client, session, user, state = env["client"], env["session"], env["user"], env["state"]
    quiz, _ = await seed_quiz(session, user)
    attempt_id = (await client.post(f"/api/quizzes/{quiz.id}/attempts")).json()["attempt_id"]

    state["user"] = make_user()
    resp = await client.get(f"/api/attempts/{attempt_id}")
    assert resp.status_code == 404
    assert resp.json()["detail"]["code"] == "ATTEMPT_NOT_FOUND"
    assert (await client.get(f"/api/attempts/{uuid.uuid4()}")).status_code == 404


async def test_requires_authentication():
    app = FastAPI()
    app.include_router(attempt_routes.router, prefix="/api")
    app.include_router(quiz_routes.router, prefix="/api")
    app.dependency_overrides[get_attempt_service] = lambda: None
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        assert (await client.get(f"/api/attempts/{uuid.uuid4()}")).status_code == 401
        assert (await client.post(f"/api/quizzes/{uuid.uuid4()}/attempts")).status_code == 401


def test_routes_are_registered_in_main_app():
    from backend.main import app

    paths = {getattr(r, "path", None) for r in app.routes}
    assert "/api/quizzes/{quiz_id}/attempts" in paths
    assert "/api/attempts/{attempt_id}" in paths

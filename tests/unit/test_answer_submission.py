"""Tests for answer submission (task 12.3, Req 4.1).

Service tests and API tests for POST /api/attempts/{attempt_id}/answers on
in-memory SQLite, reusing the helpers of ``test_attempt_service``.
"""

from __future__ import annotations

import uuid
from datetime import timedelta
from typing import AsyncIterator

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy import select

from backend.api.dependencies import get_current_user
from backend.api.routes import attempts as attempt_routes
from backend.api.routes import quizzes as quiz_routes
from backend.models.quiz import Answer, AttemptStatus, Question, QuestionType, QuizAttempt
from backend.models.user import User
from backend.services.answer_service import (
    MAX_ANSWER_LENGTH,
    AnswerAlreadyEvaluatedError,
    AnswerFormatError,
    AnswerService,
    QuestionNotInQuizError,
    normalize_answer,
)
from backend.services.attempt_service import (
    AttemptExpiredError,
    AttemptNotFoundError,
    AttemptService,
    get_attempt_service,
)
from backend.services.evaluation_service import get_evaluation_trigger
from tests.unit.test_attempt_service import (  # noqa: F401 - fixtures
    Clock,
    clock,
    make_factory,
    make_question,
    make_user,
    seed_quiz,
    session,
    user,
)


class RecordingTrigger:
    def __init__(self, fail: bool = False) -> None:
        self.calls: list[uuid.UUID] = []
        self.fail = fail

    async def trigger(self, answer_id: uuid.UUID) -> None:
        self.calls.append(answer_id)
        if self.fail:
            raise RuntimeError("queue down")


def _question(qtype: QuestionType) -> Question:
    q = make_question(uuid.uuid4(), 0)
    q.question_type = qtype
    if qtype != QuestionType.MULTIPLE_CHOICE:
        q.options = None
    return q


async def _seed_mixed(session, user):
    """Quiz with one MCQ, one true/false and one short-answer question."""
    quiz, questions = await seed_quiz(session, user, 3)
    questions[1].question_type = QuestionType.TRUE_FALSE
    questions[1].options = None
    questions[2].question_type = QuestionType.SHORT_ANSWER
    questions[2].options = None
    await session.commit()
    return quiz, questions


# --------------------------------------------------------------------------- #
# Format validation
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("raw", ["B", "b", " B) ", "B.", "Option b", "option B:", "  b  "])
def test_mcq_accepts_key_forms(raw):
    assert normalize_answer(_question(QuestionType.MULTIPLE_CHOICE), raw) == "B"


def test_mcq_accepts_exact_option_text():
    q = _question(QuestionType.MULTIPLE_CHOICE)
    q.options = {"A": "Mitochondria", "B": "Nucleus", "C": "Ribosome", "D": "Golgi body"}
    assert normalize_answer(q, "  golgi   BODY ") == "D"


@pytest.mark.parametrize("raw", ["E", "AB", "option", "maybe A", "1"])
def test_mcq_rejects_non_options(raw):
    with pytest.raises(AnswerFormatError):
        normalize_answer(_question(QuestionType.MULTIPLE_CHOICE), raw)


@pytest.mark.parametrize(
    "raw,expected",
    [("true", "true"), ("T", "true"), ("Yes", "true"), ("FALSE", "false"),
     ("f", "false"), ("no", "false"), ("True.", "true")],
)
def test_true_false_normalization(raw, expected):
    assert normalize_answer(_question(QuestionType.TRUE_FALSE), raw) == expected


def test_true_false_rejects_other_text():
    with pytest.raises(AnswerFormatError):
        normalize_answer(_question(QuestionType.TRUE_FALSE), "sometimes")


def test_short_answer_cleaning_and_limits():
    q = _question(QuestionType.SHORT_ANSWER)
    assert normalize_answer(q, "  line one\r\n\tline two  ") == "line one\n\tline two"
    assert normalize_answer(q, "x" * MAX_ANSWER_LENGTH) == "x" * MAX_ANSWER_LENGTH
    for bad in ["   ", "x" * (MAX_ANSWER_LENGTH + 1), "bad\x00byte", "bell\x07"]:
        with pytest.raises(AnswerFormatError):
            normalize_answer(q, bad)


# --------------------------------------------------------------------------- #
# Service
# --------------------------------------------------------------------------- #


def _services(session, clock, trigger=None):
    attempts = AttemptService(session, default_timeout_minutes=60, now=clock)
    trigger = trigger or RecordingTrigger()
    return attempts, AnswerService(attempts, trigger), trigger


async def test_submit_stores_answer_and_triggers_evaluation(session, user, clock):
    attempts, answers, trigger = _services(session, clock)
    quiz, questions = await _seed_mixed(session, user)
    view = await attempts.start_attempt(user.id, quiz.id)

    result = await answers.submit_answer(user.id, view.attempt.id, questions[1].id, " Yes ")

    assert result.updated is False
    assert result.evaluation_status == "pending"
    assert (result.answered, result.total) == (1, 3)
    stored = await session.scalar(select(Answer).where(Answer.id == result.answer.id))
    assert stored.student_answer == "true"
    assert stored.metadata_["evaluation_status"] == "pending"
    assert trigger.calls == [stored.id]


async def test_resubmission_overwrites_unevaluated_answer(session, user, clock):
    attempts, answers, _ = _services(session, clock)
    quiz, questions = await _seed_mixed(session, user)
    view = await attempts.start_attempt(user.id, quiz.id)

    first = await answers.submit_answer(user.id, view.attempt.id, questions[0].id, "A")
    clock.now += timedelta(minutes=1)
    second = await answers.submit_answer(user.id, view.attempt.id, questions[0].id, "c)")

    assert second.updated is True
    assert second.answer.id == first.answer.id
    assert second.answer.student_answer == "C"
    assert second.answer.metadata_["submission_count"] == 2
    assert (second.answered, second.total) == (1, 3)
    rows = (await session.scalars(select(Answer))).all()
    assert len(rows) == 1


async def test_evaluated_answer_cannot_be_replaced(session, user, clock):
    attempts, answers, _ = _services(session, clock)
    quiz, questions = await _seed_mixed(session, user)
    view = await attempts.start_attempt(user.id, quiz.id)
    user_id, attempt_id, question_id = user.id, view.attempt.id, questions[2].id
    result = await answers.submit_answer(user_id, attempt_id, question_id, "osmosis")
    answer_id = result.answer.id
    result.answer.evaluation_score = 0.5
    await session.commit()

    # Errors roll back the session (releasing the attempt lock), which
    # expires loaded objects; use plain ids afterwards.
    with pytest.raises(AnswerAlreadyEvaluatedError):
        await answers.submit_answer(user_id, attempt_id, question_id, "diffusion")
    stored = await session.scalar(select(Answer).where(Answer.id == answer_id))
    assert stored.student_answer == "osmosis"


async def test_last_answer_does_not_complete_attempt(session, user, clock):
    attempts, answers, _ = _services(session, clock)
    quiz, questions = await _seed_mixed(session, user)
    view = await attempts.start_attempt(user.id, quiz.id)
    for q, raw in zip(questions, ["A", "no", "text"]):
        result = await answers.submit_answer(user.id, view.attempt.id, q.id, raw)
    assert (result.answered, result.total) == (3, 3)
    attempt = await session.get(QuizAttempt, view.attempt.id)
    assert attempt.status == AttemptStatus.IN_PROGRESS


async def test_submit_errors(session, user, clock):
    attempts, answers, trigger = _services(session, clock)
    quiz, questions = await _seed_mixed(session, user)
    other_quiz, other_questions = await seed_quiz(session, user, 1)
    view = await attempts.start_attempt(user.id, quiz.id)
    user_id, attempt_id = user.id, view.attempt.id
    q0, other_q = questions[0].id, other_questions[0].id

    with pytest.raises(QuestionNotInQuizError):
        await answers.submit_answer(user_id, attempt_id, other_q, "A")
    with pytest.raises(AnswerFormatError):
        await answers.submit_answer(user_id, attempt_id, q0, "Z")
    with pytest.raises(AttemptNotFoundError):
        await answers.submit_answer(uuid.uuid4(), attempt_id, q0, "A")

    clock.now += timedelta(minutes=61)
    with pytest.raises(AttemptExpiredError):
        await answers.submit_answer(user_id, attempt_id, q0, "A")
    attempt = await session.scalar(select(QuizAttempt).where(QuizAttempt.id == attempt_id))
    assert attempt.status == AttemptStatus.ABANDONED
    assert (await session.scalars(select(Answer))).all() == []
    assert trigger.calls == []


async def test_trigger_failure_does_not_fail_submission(session, user, clock):
    attempts, answers, trigger = _services(session, clock, RecordingTrigger(fail=True))
    quiz, questions = await _seed_mixed(session, user)
    view = await attempts.start_attempt(user.id, quiz.id)

    result = await answers.submit_answer(user.id, view.attempt.id, questions[0].id, "D")

    assert trigger.calls == [result.answer.id]
    assert result.evaluation_status == "pending"
    assert await session.get(Answer, result.answer.id) is not None


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #


@pytest_asyncio.fixture
async def env() -> AsyncIterator[dict]:
    engine, factory = await make_factory()
    clock_ = Clock()
    owner = make_user()
    trigger = RecordingTrigger()
    async with factory() as s:
        s.add(owner)
        await s.commit()
        # A detached copy: error paths roll back the shared test session,
        # which would expire the session-bound user.
        owner = User(id=owner.id, email=owner.email, password_hash="x",
                     full_name=owner.full_name, role=owner.role)

        app = FastAPI()
        app.include_router(quiz_routes.router, prefix="/api")
        app.include_router(attempt_routes.router, prefix="/api")
        state = {"user": owner}
        app.dependency_overrides[get_current_user] = lambda: state["user"]
        app.dependency_overrides[get_attempt_service] = lambda: AttemptService(
            s, default_timeout_minutes=60, now=clock_
        )
        app.dependency_overrides[get_evaluation_trigger] = lambda: trigger
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            yield {"client": client, "session": s, "user": owner, "clock": clock_,
                   "state": state, "trigger": trigger}
    await engine.dispose()


async def _start(env):
    """Start an attempt; returns its id and the question ids (plain values)."""
    quiz, questions = await _seed_mixed(env["session"], env["user"])
    resp = await env["client"].post(f"/api/quizzes/{quiz.id}/attempts")
    return resp.json()["attempt_id"], [q.id for q in questions]


async def test_api_submit_201_then_200(env):
    client = env["client"]
    attempt_id, questions = await _start(env)
    url = f"/api/attempts/{attempt_id}/answers"

    resp = await client.post(url, json={"question_id": str(questions[0]), "answer": "b)"})
    assert resp.status_code == 201, resp.text
    data = resp.json()
    assert data["attempt_id"] == attempt_id
    assert data["question_id"] == str(questions[0])
    assert data["answer"] == "B"
    assert data["evaluation_status"] == "pending"
    assert data["progress"] == {"answered": 1, "total": 3}
    assert data["updated"] is False
    assert "SECRET" not in resp.text
    assert env["trigger"].calls == [uuid.UUID(data["answer_id"])]

    again = await client.post(url, json={"question_id": str(questions[0]), "answer": "A"})
    assert again.status_code == 200
    assert again.json()["updated"] is True
    assert again.json()["answer_id"] == data["answer_id"]

    progress = (await client.get(f"/api/attempts/{attempt_id}")).json()["progress"]
    assert progress == {"answered": 1, "total": 3}


async def test_api_validation_errors(env):
    client, session, user = env["client"], env["session"], env["user"]
    attempt_id, questions = await _start(env)
    url = f"/api/attempts/{attempt_id}/answers"

    resp = await client.post(url, json={"question_id": str(questions[1]), "answer": "maybe"})
    assert resp.status_code == 422
    assert resp.json()["detail"]["code"] == "INVALID_ANSWER_FORMAT"

    resp = await client.post(url, json={"question_id": str(questions[2]), "answer": "   "})
    assert resp.json()["detail"]["code"] == "INVALID_ANSWER_FORMAT"

    for body in [{"question_id": "nope", "answer": "A"},
                 {"question_id": str(questions[0])},
                 {"question_id": str(questions[0]), "answer": "A", "extra": 1}]:
        assert (await client.post(url, json=body)).status_code == 422

    _, other_questions = await seed_quiz(session, user, 1)
    other_id = other_questions[0].id
    resp = await client.post(url, json={"question_id": str(other_id), "answer": "A"})
    assert resp.status_code == 404
    assert resp.json()["detail"]["code"] == "QUESTION_NOT_IN_QUIZ"
    assert env["trigger"].calls == []


async def test_api_attempt_state_errors(env):
    client, clock, state = env["client"], env["clock"], env["state"]
    attempt_id, questions = await _start(env)
    url = f"/api/attempts/{attempt_id}/answers"
    body = {"question_id": str(questions[0]), "answer": "A"}

    state["user"] = make_user()
    resp = await client.post(url, json=body)
    assert resp.status_code == 404
    assert resp.json()["detail"]["code"] == "ATTEMPT_NOT_FOUND"
    state["user"] = env["user"]

    clock.now += timedelta(minutes=61)
    resp = await client.post(url, json=body)
    assert resp.status_code == 409
    assert resp.json()["detail"]["code"] == "ATTEMPT_EXPIRED"


async def test_api_requires_authentication():
    app = FastAPI()
    app.include_router(attempt_routes.router, prefix="/api")
    app.dependency_overrides[get_attempt_service] = lambda: None
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.post(f"/api/attempts/{uuid.uuid4()}/answers",
                                 json={"question_id": str(uuid.uuid4()), "answer": "A"})
        assert resp.status_code == 401


def test_answer_route_registered_in_main_app():
    from backend.main import app

    paths = {getattr(r, "path", None) for r in app.routes}
    assert "/api/attempts/{attempt_id}/answers" in paths

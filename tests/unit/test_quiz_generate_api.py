"""API tests for POST /api/quizzes/generate (task 12.1, Req 3.1, 3.3, 3.4).

The real router runs with ``get_current_user`` and ``get_quiz_generator``
overridden: a fake generator records the configuration it receives and
returns ORM objects built in memory, so no database or LLM is needed.
"""

import uuid
from typing import Any, Optional

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.ai.question_generator import QuizConfiguration
from backend.ai.quiz_generator import (
    InsufficientContentQuizError,
    QuizGenerationResult,
    QuizGenerationUnavailableError,
    QuizTopicsNotFoundError,
    QuizValidationError,
)
from backend.ai.workflows import quiz_workflow as wf
from backend.api.dependencies import get_current_user
from backend.api.routes import quizzes as quiz_routes
from backend.models.quiz import DifficultyLevel, Question, QuestionType, Quiz
from backend.models.user import User, UserRole
from backend.services.quiz_service import get_quiz_generator

URL = "/api/quizzes/generate"
TOPIC_A = uuid.uuid4()
TOPIC_B = uuid.uuid4()
DOC = uuid.uuid4()
SECRET_ANSWER = "SECRET-correct-answer"
SECRET_MODEL = "SECRET-model-answer"
SECRET_EXPLANATION = "SECRET-explanation"


def _user(role: UserRole = UserRole.STUDENT) -> User:
    return User(
        id=uuid.uuid4(), email="s@example.com", password_hash="x", full_name="S", role=role
    )


def _citation(chunk_index: int = 0) -> dict[str, Any]:
    return {
        "marker": 1,
        "chunk_id": str(uuid.uuid4()),
        "document_id": str(DOC),
        "file_name": "notes.pdf",
        "chunk_index": chunk_index,
        "snippet": "Photosynthesis converts light...",
        "relevance_score": 0.9,
        "metadata": {},
    }


def _question(user_id, qtype: QuestionType, topic_id=TOPIC_A) -> Question:
    return Question(
        id=uuid.uuid4(),
        user_id=user_id,
        topic_id=topic_id,
        question_type=qtype,
        difficulty=DifficultyLevel.MEDIUM,
        question_text=f"A {qtype.value} question?",
        options={"A": "a", "B": "b", "C": "c", "D": "d"}
        if qtype == QuestionType.MULTIPLE_CHOICE
        else None,
        correct_answer=SECRET_ANSWER,
        model_answer=SECRET_MODEL if qtype == QuestionType.SHORT_ANSWER else None,
        explanation=SECRET_EXPLANATION,
        source_chunks=[],
        citations=[_citation()],
        metadata_={"key_points": [{"text": "SECRET-key-point"}]},
    )


class FakeGenerator:
    """Records calls; returns ``result`` or raises ``error``."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, QuizConfiguration, Optional[str]]] = []
        self.error: Optional[Exception] = None
        self.drop = 0  # questions left out to simulate a partial quiz

    async def generate_quiz(self, user_id, quiz_config, *, title=None):
        self.calls.append((user_id, quiz_config, title))
        if self.error is not None:
            raise self.error
        types = [QuestionType.MULTIPLE_CHOICE, QuestionType.SHORT_ANSWER, QuestionType.TRUE_FALSE]
        n = quiz_config.question_count
        questions = [_question(user_id, types[i % 3]) for i in range(n - self.drop)]
        quiz = Quiz(
            id=uuid.uuid4(),
            user_id=user_id,
            title=title or "Quiz: Biology",
            configuration={},
            question_ids=[str(q.id) for q in questions],
        )
        failed = [
            wf.FailedSlot(n - 1, TOPIC_A, wf.REASON_TEXT_TOO_SHORT,
                          wf.MSG_QUALITY_REJECTED, wf.STAGE_VALIDATION)
        ] if self.drop else []
        return QuizGenerationResult(
            quiz=quiz,
            questions=questions,
            requested_count=n,
            warnings=["Some questions were left out."] if self.drop else [],
            failed_slots=failed,
            skipped_topics=[wf.SkippedTopic(TOPIC_B, wf.REASON_NO_CONTENT)] if self.drop else [],
            source_document_ids=[DOC],
        )


@pytest.fixture
def user() -> User:
    return _user()


@pytest.fixture
def generator() -> FakeGenerator:
    return FakeGenerator()


@pytest.fixture
def client(user, generator) -> TestClient:
    app = FastAPI()
    app.include_router(quiz_routes.router, prefix="/api")
    app.dependency_overrides[get_current_user] = lambda: user
    app.dependency_overrides[get_quiz_generator] = lambda: generator
    return TestClient(app)


def _body(**kw) -> dict[str, Any]:
    body: dict[str, Any] = {"topic_ids": [str(TOPIC_A)], "question_count": 3}
    body.update(kw)
    return body


# --------------------------------------------------------------------------- #
# Success
# --------------------------------------------------------------------------- #


def test_generate_returns_201_with_quiz_id_and_preview(client, generator, user):
    resp = client.post(URL, json=_body(title="  My quiz  "))
    assert resp.status_code == 201, resp.text
    data = resp.json()
    uuid.UUID(data["quiz_id"])
    assert data["title"] == "My quiz"
    assert data["requested_question_count"] == 3
    assert data["generated_question_count"] == 3
    assert data["is_partial"] is False
    assert data["source_document_ids"] == [str(DOC)]
    assert {q["question_type"] for q in data["questions"]} == {
        "multiple_choice", "short_answer", "true_false"
    }
    mcq = next(q for q in data["questions"] if q["question_type"] == "multiple_choice")
    assert mcq["options"] == {"A": "a", "B": "b", "C": "c", "D": "d"}
    tf = next(q for q in data["questions"] if q["question_type"] == "true_false")
    assert tf["options"] is None
    assert mcq["citations"] == [{
        "document_id": str(DOC), "file_name": "notes.pdf",
        "chunk_index": 0, "snippet": "Photosynthesis converts light...",
    }]

    (uid, config, title), = generator.calls
    assert uid == user.id
    assert config.topic_ids == [str(TOPIC_A)]
    assert title == "My quiz"


def test_preview_never_contains_answers(client):
    resp = client.post(URL, json=_body())
    assert resp.status_code == 201
    assert "SECRET" not in resp.text
    for q in resp.json()["questions"]:
        assert not {"correct_answer", "model_answer", "explanation", "key_points"} & q.keys()


def test_defaults_match_quiz_configuration(client, generator):
    client.post(URL, json=_body())
    _, config, _ = generator.calls[0]
    default = QuizConfiguration(topic_ids=["x"], question_count=1)
    assert config.difficulty_distribution == default.difficulty_distribution
    assert config.question_type_distribution == default.question_type_distribution
    assert config.proportional_coverage is True
    assert config.exclude_seen_questions is True


def test_custom_distributions_and_flags_are_passed_through(client, generator):
    resp = client.post(URL, json=_body(
        topic_ids=[str(TOPIC_A), str(TOPIC_B), str(TOPIC_A)],
        difficulty_distribution={"easy": 0.6, "medium": 0.4},
        question_type_distribution={"true_false": 1.0},
        proportional_coverage=False,
        exclude_seen_questions=False,
    ))
    assert resp.status_code == 201, resp.text
    _, config, _ = generator.calls[0]
    assert config.topic_ids == [str(TOPIC_A), str(TOPIC_B)]  # deduplicated
    assert config.difficulty_distribution == {
        DifficultyLevel.EASY: 0.6, DifficultyLevel.MEDIUM: 0.4
    }
    assert config.question_type_distribution == {QuestionType.TRUE_FALSE: 1.0}
    assert config.proportional_coverage is False
    assert config.exclude_seen_questions is False


def test_partial_quiz_reports_failed_slots_and_skipped_topics(client, generator):
    generator.drop = 1
    resp = client.post(URL, json=_body())
    assert resp.status_code == 201
    data = resp.json()
    assert data["is_partial"] is True
    assert data["generated_question_count"] == 2
    assert data["warnings"] == ["Some questions were left out."]
    assert data["failed_slots"] == [{
        "index": 2, "topic_id": str(TOPIC_A),
        "reason": wf.REASON_TEXT_TOO_SHORT, "message": wf.MSG_QUALITY_REJECTED,
    }]
    assert data["skipped_topics"] == [{"topic_id": str(TOPIC_B), "reason": wf.REASON_NO_CONTENT}]


# --------------------------------------------------------------------------- #
# Request validation
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "body",
    [
        {"question_count": 3},  # topic_ids missing
        _body(topic_ids=[]),
        _body(topic_ids=["not-a-uuid"]),
        _body(topic_ids=[str(uuid.uuid4()) for _ in range(51)]),
        _body(question_count=0),
        _body(question_count=101),
        _body(difficulty_distribution={"easy": 0.5}),
        _body(difficulty_distribution={"easy": 0.5, "medium": 0.6}),
        _body(difficulty_distribution={}),
        _body(difficulty_distribution={"extreme": 1.0}),
        _body(difficulty_distribution={"easy": -0.5, "hard": 1.5}),
        _body(question_type_distribution={"essay": 1.0}),
        _body(question_type_distribution={"true_false": 0.3}),
        _body(title="x" * 256),
        _body(unknown_field=1),
    ],
)
def test_invalid_configuration_is_422(client, generator, body):
    resp = client.post(URL, json=body)
    assert resp.status_code == 422, resp.text
    assert generator.calls == []


def test_distribution_sum_within_tolerance_is_accepted(client):
    resp = client.post(URL, json=_body(
        question_type_distribution={"multiple_choice": 0.1, "short_answer": 0.2,
                                    "true_false": 0.7}
    ))
    assert resp.status_code == 201, resp.text


# --------------------------------------------------------------------------- #
# Service error mapping
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "error, status_code, code",
    [
        (InsufficientContentQuizError(wf.MSG_NO_CONTENT), 422, "INSUFFICIENT_CONTENT"),
        (QuizTopicsNotFoundError(wf.MSG_TOPICS_NOT_FOUND), 404, "TOPICS_NOT_FOUND"),
        (QuizValidationError(wf.MSG_INVALID_CONFIG), 422, "INVALID_QUIZ_CONFIGURATION"),
        (QuizGenerationUnavailableError(wf.MSG_GENERATION_UNAVAILABLE), 503,
         "QUIZ_GENERATION_UNAVAILABLE"),
    ],
)
def test_service_errors_are_mapped(client, generator, error, status_code, code):
    generator.error = error
    resp = client.post(URL, json=_body())
    assert resp.status_code == status_code
    assert resp.json()["detail"] == {"code": code, "message": error.user_message}
    assert "retry-after" not in resp.headers


def test_retryable_unavailable_sets_retry_after(client, generator):
    generator.error = QuizGenerationUnavailableError(wf.MSG_GENERATION_FAILED, retryable=True)
    resp = client.post(URL, json=_body())
    assert resp.status_code == 503
    assert resp.headers["retry-after"] == str(quiz_routes.RETRY_AFTER_SECONDS)
    assert resp.json()["detail"]["message"] == wf.MSG_GENERATION_FAILED


# --------------------------------------------------------------------------- #
# Auth
# --------------------------------------------------------------------------- #


def test_requires_authentication(generator):
    app = FastAPI()
    app.include_router(quiz_routes.router, prefix="/api")
    app.dependency_overrides[get_quiz_generator] = lambda: generator
    resp = TestClient(app).post(URL, json=_body())
    assert resp.status_code == 401
    assert generator.calls == []


def test_user_without_role_permission_is_forbidden(generator):
    user = _user()
    user.role = "unknown"  # unknown roles get no permissions
    app = FastAPI()
    app.include_router(quiz_routes.router, prefix="/api")
    app.dependency_overrides[get_current_user] = lambda: user
    app.dependency_overrides[get_quiz_generator] = lambda: generator
    resp = TestClient(app).post(URL, json=_body())
    assert resp.status_code == 403
    assert generator.calls == []


def test_router_is_registered_in_main_app():
    from backend.main import app

    assert any(getattr(r, "path", None) == URL for r in app.routes)


# --------------------------------------------------------------------------- #
# Chat model factory
# --------------------------------------------------------------------------- #


class _Settings:
    LLM_MODEL = "m"
    LLM_TEMPERATURE = 0.1
    OPENAI_API_KEY: Optional[str] = None
    GEMINI_API_KEY: Optional[str] = None

    def __init__(self, provider: str, **kw) -> None:
        self.LLM_PROVIDER = provider
        for k, v in kw.items():
            setattr(self, k, v)


def test_get_chat_model_returns_none_without_key_or_provider():
    from backend.infrastructure.llm import get_chat_model

    assert get_chat_model(_Settings("openai")) is None
    assert get_chat_model(_Settings("gemini")) is None
    assert get_chat_model(_Settings("nope", OPENAI_API_KEY="k")) is None


def test_get_chat_model_builds_openai_model_with_key():
    pytest.importorskip("langchain_openai")
    from backend.infrastructure.llm import get_chat_model

    model = get_chat_model(_Settings("openai", OPENAI_API_KEY="sk-test"))
    assert model is not None and hasattr(model, "ainvoke")

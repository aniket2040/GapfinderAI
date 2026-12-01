"""Explainability fields in the quiz, plan and assistant responses (task 26.2).

Requirements 11.1, 11.2, 11.4, 11.5.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import AsyncIterator

import httpx
import pytest_asyncio
from fastapi import FastAPI

from backend.ai.assistant_service import AssistantAnswer
from backend.ai.plan_generator import RevisionPlanResult, StudyActivityView
from backend.api.dependencies import get_current_user
from backend.api.routes import assistant as assistant_routes
from backend.api.routes import attempts as attempt_routes
from backend.api.routes import plans as plan_routes
from backend.api.routes import quizzes as quiz_routes
from backend.models.analytics import ActivityType, PlanStatus
from backend.models.quiz import Answer, AttemptStatus, QuizAttempt
from backend.services.attempt_service import AttemptService, get_attempt_service
from tests.unit.test_attempt_service import Clock, make_factory, make_user, seed_quiz


@pytest_asyncio.fixture
async def env() -> AsyncIterator[dict]:
    engine, factory = await make_factory()
    user = make_user()
    async with factory() as session:
        session.add(user)
        await session.commit()
        app = FastAPI()
        app.include_router(quiz_routes.router, prefix="/api")
        app.include_router(attempt_routes.router, prefix="/api")
        app.dependency_overrides[get_current_user] = lambda: user
        app.dependency_overrides[get_attempt_service] = lambda: AttemptService(
            session, default_timeout_minutes=60, now=Clock()
        )
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            yield {"client": client, "session": session, "user": user}
    await engine.dispose()


async def test_questions_explain_why_they_were_asked(env):
    client, session, user = env["client"], env["session"], env["user"]
    quiz, questions = await seed_quiz(
        session, user, 2,
        configuration={"topic_ids": ["a", "b"], "proportional_coverage": False},
    )
    data = (await client.post(f"/api/quizzes/{quiz.id}/attempts")).json()
    first = data["questions"][0]
    why = first["why_this_question"]
    assert "medium multiple-choice question" in why["summary"]
    assert "n.pdf (section 0)" in why["summary"]
    assert why["topic_id"] == str(questions[0].topic_id)
    assert why["sources"][0]["file_name"] == "n.pdf"
    assert any("evenly" in f for f in why["factors"])
    # Citations in the test data have no relevance score: no confidence
    assert first["confidence"] is None and why["confidence"] is None
    # The explanation never reveals the answer
    assert "SECRET" not in str(data)


async def test_question_confidence_comes_from_source_relevance(env):
    client, session, user = env["client"], env["session"], env["user"]
    quiz, questions = await seed_quiz(session, user, 1)
    questions[0].citations = [{"document_id": str(uuid.uuid4()), "file_name": "n.pdf",
                               "chunk_index": 4, "snippet": "t", "relevance_score": 0.9}]
    await session.commit()
    data = (await client.post(f"/api/quizzes/{quiz.id}/attempts")).json()
    question = data["questions"][0]
    assert question["confidence"] == 0.9 and question["confidence_label"] == "high"
    assert question["why_this_question"]["confidence"] == 0.9


async def test_results_explain_the_evaluation(env):
    client, session, user = env["client"], env["session"], env["user"]
    quiz, questions = await seed_quiz(session, user, 2)
    attempt_id = (await client.post(f"/api/quizzes/{quiz.id}/attempts")).json()["attempt_id"]
    attempt = await session.get(QuizAttempt, uuid.UUID(attempt_id))
    now = datetime.now(timezone.utc)
    session.add_all([
        Answer(id=uuid.uuid4(), attempt_id=attempt.id, question_id=questions[0].id,
               student_answer="Osmosis", evaluation_score=0.5, evaluation_feedback="Partly.",
               evaluation_confidence=0.62, evaluated_at=now,
               partial_credit_details={
                   "evaluation_method": "llm_only", "reasoning": "One of two key points.",
                   "key_points_present": ["osmosis"], "key_points_missing": ["tonicity"]},
               metadata_={}),
        Answer(id=uuid.uuid4(), attempt_id=attempt.id, question_id=questions[1].id,
               student_answer="A", evaluation_score=1.0, evaluation_feedback="Correct!",
               metadata_={}),
    ])
    attempt.status = AttemptStatus.COMPLETED
    attempt.completed_at = now
    attempt.total_score = 0.75
    await session.commit()

    first, second = (await client.get(f"/api/attempts/{attempt_id}")).json()["results"]
    explanation = first["evaluation_explanation"]
    assert first["confidence_label"] == "medium"
    assert explanation["reasoning"] == "One of two key points."
    assert explanation["method"] == "llm_only"
    assert explanation["key_points_missing"] == ["tonicity"]
    assert explanation["confidence"] == 0.62
    # Answers evaluated without stored details still serialize
    assert second["confidence"] is None and second["evaluation_explanation"]["reasoning"] is None


def test_plan_topics_and_activities_get_a_rationale():
    topic_id = uuid.uuid4()
    plan = {"topics": [{"topic_id": str(topic_id), "topic_name": "Cells", "level": "weak",
                        "score_pct": 30.0, "rank": 1, "priority": 0.8, "minutes": 40,
                        "share": 1.0}]}
    now = datetime.now(timezone.utc)
    result = RevisionPlanResult(
        plan_id=uuid.uuid4(), user_id=uuid.uuid4(), gap_report_id=None,
        status=PlanStatus.ACTIVE, revision=1, total_minutes=40,
        estimated_completion_date=None, created_at=now, updated_at=now, plan=plan,
        activities=[StudyActivityView(
            id=uuid.uuid4(), plan_id=None, topic_id=topic_id, topic_name="Cells",
            activity_type=ActivityType.REVIEW, kind="spaced_review", title="Review",
            description="", scheduled_date=None, estimated_minutes=10, duration_minutes=10,
            completed_at=None, notes=None, revision=1, repetition=1)],
        warnings=[], changes=None,
    )
    response = plan_routes._plan_response(result)
    assert response.plan["topics"][0]["rationale"].startswith("Cells is weak")
    assert "rationale" not in plan["topics"][0]  # stored plan data is not changed
    assert response.activities[0].rationale.startswith("Review 1 is scheduled")
    assert "Cells is weak" in response.activities[0].rationale
    # No plan data (activity completion response): no rationale
    assert plan_routes._activity(result.activities[0]).rationale is None


def test_assistant_answer_has_confidence_label():
    answer = AssistantAnswer(
        session_id=uuid.uuid4(), question_message_id=uuid.uuid4(),
        answer_message_id=uuid.uuid4(), question="q", answer="a", citations=[],
        confidence=0.42, answer_available=True,
    )
    response = assistant_routes._answer_response(answer)
    assert response.confidence == 0.42 and response.confidence_label == "low"

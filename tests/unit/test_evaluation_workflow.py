"""Tests for the answer evaluation workflow (task 13.2, Req 4.1, 10.1).

Runs on in-memory SQLite with copies of the real tables. Every scenario is
run through both the compiled LangGraph graph and the plain runner.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, AsyncIterator

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession

from backend.ai.answer_evaluator import (
    METHOD_EXACT_MATCH,
    METHOD_SEMANTIC_LLM,
    EvaluationStrategyRegistry,
    MCQEvaluationStrategy,
)
from backend.ai.workflows.evaluation_workflow import (
    MSG_ANSWER_NOT_FOUND,
    MSG_INVALID_REQUEST,
    MSG_QUESTION_NOT_FOUND,
    MSG_UNSUPPORTED_TYPE,
    EvaluationWorkflowDeps,
    build_evaluation_workflow,
    run_evaluation,
)
from backend.models.quiz import (
    Answer,
    DifficultyLevel,
    Question,
    QuestionType,
    Quiz,
    QuizAttempt,
)
from backend.models.user import User
from backend.services.evaluation_service import (
    EVALUATION_COMPLETED,
    EVALUATION_FAILED,
    EVALUATION_PENDING,
    META_EVALUATION_STATUS,
)
from tests.unit.test_attempt_service import make_factory, make_user
from tests.unit.test_evaluation_strategies import (
    KEY_POINTS,
    MODEL_ANSWER,
    QUESTION_CITATION,
    FakeChatModel,
    FakeEmbeddingModel,
    FakeRAG,
    llm_reply,
    make_chunk,
)

NOW = datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc)
OPTIONS = {"A": "Ribosome", "B": "Mitochondrion", "C": "Nucleus", "D": "Golgi body"}


@pytest_asyncio.fixture
async def session() -> AsyncIterator[AsyncSession]:
    engine, factory = await make_factory()
    async with factory() as s:
        yield s
    await engine.dispose()


@pytest_asyncio.fixture
async def user(session) -> User:
    u = make_user()
    session.add(u)
    await session.commit()
    return u


def make_question(user_id: uuid.UUID, qtype: QuestionType, **kwargs: Any) -> Question:
    values: dict[str, Any] = dict(
        id=uuid.uuid4(), user_id=user_id, topic_id=uuid.uuid4(), question_type=qtype,
        difficulty=DifficultyLevel.MEDIUM, question_text="Which organelle produces ATP?",
        options=None, correct_answer="B", model_answer=None,
        explanation="Mitochondria produce ATP.", source_chunks=[],
        citations=[QUESTION_CITATION], metadata_={},
    )
    if qtype == QuestionType.MULTIPLE_CHOICE:
        values["options"] = OPTIONS
    elif qtype == QuestionType.TRUE_FALSE:
        values.update(question_text="Mitochondria produce ATP.", correct_answer="true")
    else:
        values.update(question_text="Explain the role of ribosomes.",
                      correct_answer=MODEL_ANSWER, model_answer=MODEL_ANSWER,
                      metadata_={"key_points": KEY_POINTS})
    values.update(kwargs)
    return Question(**values)


async def seed_answer(session: AsyncSession, user: User, qtype: QuestionType,
                      student_answer: str, *, attempt_user: User | None = None,
                      **answer_kwargs: Any) -> tuple[Question, Answer]:
    question = make_question(user.id, qtype)
    quiz = Quiz(id=uuid.uuid4(), user_id=user.id, title="Quiz", configuration={},
                question_ids=[str(question.id)], metadata_={})
    attempt = QuizAttempt(id=uuid.uuid4(), quiz_id=quiz.id,
                          user_id=(attempt_user or user).id, metadata_={})
    answer = Answer(id=uuid.uuid4(), attempt_id=attempt.id, question_id=question.id,
                    student_answer=student_answer,
                    metadata_={META_EVALUATION_STATUS: EVALUATION_PENDING}, **answer_kwargs)
    session.add_all([question, quiz, attempt, answer])
    await session.commit()
    return question, answer


async def graph_runner(state: dict, deps: EvaluationWorkflowDeps) -> dict:
    return await build_evaluation_workflow(deps).ainvoke(state)


RUNNERS = pytest.mark.parametrize("run", [run_evaluation, graph_runner], ids=["plain", "graph"])


def deps_for(session: AsyncSession, **kwargs: Any) -> EvaluationWorkflowDeps:
    return EvaluationWorkflowDeps(session=session, now=lambda: NOW, **kwargs)


# --------------------------------------------------------------------------- #
# Objective questions
# --------------------------------------------------------------------------- #


@RUNNERS
@pytest.mark.parametrize(
    "qtype, given, correct",
    [
        (QuestionType.MULTIPLE_CHOICE, "B", True),
        (QuestionType.MULTIPLE_CHOICE, "A", False),
        (QuestionType.TRUE_FALSE, "true", True),
        (QuestionType.TRUE_FALSE, "false", False),
    ],
)
async def test_objective_answer_is_evaluated_and_saved(run, session, user, qtype, given,
                                                       correct):
    _, answer = await seed_answer(session, user, qtype, given)

    final = await run({"answer_id": str(answer.id), "user_id": user.id}, deps_for(session))

    assert not final.get("error")
    assert final["route"] == ("eval_mcq" if qtype == QuestionType.MULTIPLE_CHOICE else "eval_tf")
    assert final["saved"] is True
    await session.refresh(answer)
    assert answer.evaluation_score == (1.0 if correct else 0.0)
    assert answer.evaluation_confidence == 1.0
    assert answer.evaluation_citations == [QUESTION_CITATION]
    assert answer.evaluation_feedback
    assert answer.partial_credit_details["evaluation_method"] == METHOD_EXACT_MATCH
    assert answer.partial_credit_details["is_correct"] is correct
    assert answer.partial_credit_details["reasoning"]
    assert answer.evaluated_at.replace(tzinfo=timezone.utc) == NOW
    assert answer.metadata_[META_EVALUATION_STATUS] == EVALUATION_COMPLETED


@RUNNERS
async def test_short_answer_runs_through_short_answer_chain(run, session, user):
    _, answer = await seed_answer(session, user, QuestionType.SHORT_ANSWER,
                                  "Ribosomes make proteins.")
    rag = FakeRAG([make_chunk("Ribosomes make proteins."), make_chunk("mRNA is read.", 1)])
    deps = deps_for(
        session, rag_engine=rag, llm=FakeChatModel(llm_reply()),
        embedding_model=FakeEmbeddingModel(
            {MODEL_ANSWER: [1.0, 0.0], "Ribosomes make proteins.": [0.8, 0.6]}
        ),
    )

    final = await run({"answer_id": answer.id}, deps)

    assert not final.get("error")
    assert final["route"] == "retrieve_context"
    assert rag.calls and rag.calls[0]["user_id"] == user.id
    await session.refresh(answer)
    # 0.3 * 0.8 + 0.7 * 0.6
    assert answer.evaluation_score == pytest.approx(0.66)
    assert answer.partial_credit_details["evaluation_method"] == METHOD_SEMANTIC_LLM
    assert answer.metadata_[META_EVALUATION_STATUS] == EVALUATION_COMPLETED


@RUNNERS
async def test_short_answer_failure_marks_answer_failed(run, session, user):
    _, answer = await seed_answer(session, user, QuestionType.SHORT_ANSWER, "Something.")
    deps = deps_for(session, llm=FakeChatModel(RuntimeError("x"), RuntimeError("y")),
                    embedding_model=FakeEmbeddingModel({}, fail=True))

    final = await run({"answer_id": answer.id}, deps)

    assert final["error"] and "RuntimeError" not in final["error"]
    await session.refresh(answer)
    assert answer.metadata_[META_EVALUATION_STATUS] == EVALUATION_FAILED
    assert answer.metadata_["evaluation_error"] == final["error"]
    assert answer.evaluation_score is None and answer.evaluated_at is None


# --------------------------------------------------------------------------- #
# get_question
# --------------------------------------------------------------------------- #


@RUNNERS
async def test_already_evaluated_answer_is_skipped_unless_forced(run, session, user):
    _, answer = await seed_answer(session, user, QuestionType.MULTIPLE_CHOICE, "B",
                                  evaluation_score=0.0, evaluated_at=NOW)
    answer.metadata_ = {META_EVALUATION_STATUS: EVALUATION_COMPLETED}
    await session.commit()

    skipped = await run({"answer_id": answer.id}, deps_for(session))
    assert skipped["skipped"] is True and not skipped.get("error")
    assert skipped.get("result") is None and not skipped.get("route")
    await session.refresh(answer)
    assert answer.evaluation_score == 0.0

    forced = await run({"answer_id": answer.id, "force": True}, deps_for(session))
    assert forced["saved"] is True
    await session.refresh(answer)
    assert answer.evaluation_score == 1.0


@RUNNERS
async def test_missing_or_foreign_answer_is_not_found(run, session, user):
    other = make_user()
    session.add(other)
    await session.commit()
    _, answer = await seed_answer(session, user, QuestionType.MULTIPLE_CHOICE, "B")
    # Attempt owned by someone other than the question's owner
    _, mismatched = await seed_answer(session, user, QuestionType.MULTIPLE_CHOICE, "B",
                                      attempt_user=other)

    for state in (
        {"answer_id": uuid.uuid4()},
        {"answer_id": answer.id, "user_id": other.id},
        {"answer_id": mismatched.id},
    ):
        final = await run(state, deps_for(session))
        assert final["error"] == MSG_ANSWER_NOT_FOUND
    await session.refresh(answer)
    assert answer.evaluation_score is None
    assert answer.metadata_[META_EVALUATION_STATUS] == EVALUATION_PENDING


@RUNNERS
async def test_invalid_request(run, session, user):
    for state in ({"answer_id": "not-a-uuid"}, {"question_id": uuid.uuid4()}, {}):
        final = await run(state, deps_for(session))
        assert final["error"] == MSG_INVALID_REQUEST


@RUNNERS
async def test_ad_hoc_evaluation_is_not_saved(run, session, user):
    question = make_question(user.id, QuestionType.MULTIPLE_CHOICE)
    session.add(question)
    await session.commit()

    final = await run(
        {"question_id": question.id, "student_answer": "b", "user_id": user.id},
        deps_for(session),
    )
    assert not final.get("error")
    assert final["result"].is_correct is True
    assert final["saved"] is False

    other = await run(
        {"question_id": question.id, "student_answer": "b", "user_id": uuid.uuid4()},
        deps_for(session),
    )
    assert other["error"] == MSG_QUESTION_NOT_FOUND


# --------------------------------------------------------------------------- #
# route_by_question_type
# --------------------------------------------------------------------------- #


@RUNNERS
async def test_unregistered_type_is_user_safe_error(run, session, user):
    _, answer = await seed_answer(session, user, QuestionType.TRUE_FALSE, "true")
    registry = EvaluationStrategyRegistry()
    registry.register(QuestionType.MULTIPLE_CHOICE, lambda d: MCQEvaluationStrategy())

    final = await run({"answer_id": answer.id}, deps_for(session, strategies=registry))

    assert final["error"] == MSG_UNSUPPORTED_TYPE
    await session.refresh(answer)
    assert answer.metadata_[META_EVALUATION_STATUS] == EVALUATION_PENDING

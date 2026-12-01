"""Tests for the Answer Evaluator service (task 13.5, Req 4.1, 4.2, 4.3).

In-memory SQLite with copies of the real tables; models are the scripted
fakes of ``test_evaluation_strategies``. A second session from the same
factory checks what was committed.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, AsyncIterator

import pytest
import pytest_asyncio
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from backend.ai.answer_evaluator import (
    METHOD_EXACT_MATCH,
    METHOD_SEMANTIC_LLM,
    EvaluationStrategyRegistry,
    MCQEvaluationStrategy,
)
from backend.ai.answer_evaluator_service import (
    MSG_INTERNAL,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_SKIPPED,
    AnswerEvaluator,
    EvaluationNotFoundError,
    EvaluationUnavailableError,
    InlineEvaluationTrigger,
    InvalidEvaluationRequestError,
    UnsupportedQuestionTypeError,
)
from backend.ai.workflows.evaluation_workflow import MSG_EVALUATION_FAILED
from backend.core.config import settings
from backend.models.quiz import Answer, Question, QuestionType, Quiz, QuizAttempt
from backend.models.user import User
from backend.services import evaluation_service
from backend.services.answer_service import AnswerService
from backend.services.attempt_service import AttemptService
from backend.services.evaluation_service import (
    EVALUATION_COMPLETED,
    EVALUATION_FAILED,
    EVALUATION_PENDING,
    META_EVALUATION_STATUS,
    PendingEvaluationTrigger,
    get_evaluation_trigger,
)
from tests.unit.test_attempt_service import Clock, make_factory, make_user
from tests.unit.test_evaluation_strategies import (
    MODEL_ANSWER,
    QUESTION_CITATION,
    FakeChatModel,
    FakeEmbeddingModel,
    FakeRAG,
    llm_reply,
    make_chunk,
)
from tests.unit.test_evaluation_workflow import make_question

NOW = datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc)
SHORT_TEXT = "Ribosomes make proteins."


@pytest_asyncio.fixture
async def factory() -> AsyncIterator[async_sessionmaker]:
    engine, f = await make_factory()
    yield f
    await engine.dispose()


@pytest_asyncio.fixture
async def session(factory) -> AsyncIterator[AsyncSession]:
    async with factory() as s:
        yield s


@pytest_asyncio.fixture
async def user(session) -> User:
    u = make_user()
    session.add(u)
    await session.commit()
    return u


class Sleeps:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


async def seed_attempt(session: AsyncSession, user: User,
                       answers: list[tuple[QuestionType, str | None]]):
    """Quiz with one question per entry; an answer is stored unless it is None."""
    questions = [make_question(user.id, qtype) for qtype, _ in answers]
    quiz = Quiz(id=uuid.uuid4(), user_id=user.id, title="Quiz", configuration={},
                question_ids=[str(q.id) for q in questions], metadata_={})
    attempt = QuizAttempt(id=uuid.uuid4(), quiz_id=quiz.id, user_id=user.id, metadata_={})
    rows = [
        Answer(id=uuid.uuid4(), attempt_id=attempt.id, question_id=q.id, student_answer=text,
               metadata_={META_EVALUATION_STATUS: EVALUATION_PENDING})
        for q, (_, text) in zip(questions, answers) if text is not None
    ]
    # Insert answers in reverse to check that results follow quiz order
    session.add_all([*questions, quiz, attempt, *reversed(rows)])
    await session.commit()
    return attempt, questions, rows


def short_answer_models(**kwargs: Any) -> dict[str, Any]:
    return dict(
        rag_engine=FakeRAG([make_chunk(SHORT_TEXT)]),
        llm=FakeChatModel(llm_reply()),
        embedding_model=FakeEmbeddingModel({MODEL_ANSWER: [1.0, 0.0], SHORT_TEXT: [0.8, 0.6]}),
        **kwargs,
    )


def failing_models(calls: int) -> dict[str, Any]:
    return dict(llm=FakeChatModel(*[RuntimeError("secret") for _ in range(calls)]),
                embedding_model=FakeEmbeddingModel({}, fail=True))


def evaluator(session: AsyncSession, sleeps: Sleeps | None = None, **kwargs: Any):
    return AnswerEvaluator(session, now=lambda: NOW, sleep=sleeps or Sleeps(), **kwargs)


async def committed(factory, answer_id: uuid.UUID) -> Answer:
    async with factory() as other:
        return await other.get(Answer, answer_id)


# --------------------------------------------------------------------------- #
# evaluate_answer (ad hoc)
# --------------------------------------------------------------------------- #


async def test_evaluate_answer_returns_final_result_without_saving(session, user):
    question = make_question(user.id, QuestionType.MULTIPLE_CHOICE)
    session.add(question)
    await session.commit()
    service = evaluator(session)

    right = await service.evaluate_answer(str(question.id), "b", str(user.id))
    wrong = await service.evaluate_answer(question.id, "A", user.id)

    assert right.is_correct and right.score == 1.0
    assert right.evaluation_method == METHOD_EXACT_MATCH
    assert wrong.score == 0.0 and not wrong.is_correct
    # Req 4.3: the incorrect answer points to the source material
    assert wrong.citations and wrong.citations[0]["document_id"] == QUESTION_CITATION["document_id"]
    # Final feedback of the workflow tail (sources list), not the strategy's raw text
    assert wrong.feedback and wrong.partial_credit_details["feedback_scenario"]
    assert "confidence_label" in wrong.partial_credit_details
    assert await session.scalar(select(func.count()).select_from(Answer)) == 0


async def test_evaluate_answer_short_answer_partial_credit(session, user):
    question = make_question(user.id, QuestionType.SHORT_ANSWER)
    session.add(question)
    await session.commit()

    result = await evaluator(session, **short_answer_models()).evaluate_answer(
        question.id, SHORT_TEXT, user.id)

    # Req 4.2: 0.3 * 0.8 + 0.7 * 0.6
    assert result.score == pytest.approx(0.66)
    assert result.evaluation_method == METHOD_SEMANTIC_LLM
    assert result.partial_credit_details["key_points_missing"]
    assert result.citations and 0.0 <= result.confidence <= 1.0


async def test_evaluate_answer_errors_are_typed_and_not_retried(session, user):
    question = make_question(user.id, QuestionType.TRUE_FALSE)
    session.add(question)
    await session.commit()
    sleeps = Sleeps()
    registry = EvaluationStrategyRegistry()
    registry.register(QuestionType.MULTIPLE_CHOICE, lambda d: MCQEvaluationStrategy())

    with pytest.raises(InvalidEvaluationRequestError):
        await evaluator(session, sleeps).evaluate_answer("nope", "true", user.id)
    with pytest.raises(EvaluationNotFoundError):
        await evaluator(session, sleeps).evaluate_answer(question.id, "true", uuid.uuid4())
    with pytest.raises(UnsupportedQuestionTypeError):
        await evaluator(session, sleeps, strategies=registry).evaluate_answer(
            question.id, "true", user.id)
    assert sleeps.delays == []


async def test_evaluate_answer_retries_model_failure_then_raises(session, user):
    question = make_question(user.id, QuestionType.SHORT_ANSWER)
    session.add(question)
    await session.commit()
    sleeps = Sleeps()
    # Two LLM calls per attempt (one retry inside the grading step)
    service = evaluator(session, sleeps, max_attempts=3, retry_base_delay=0.5,
                        **failing_models(6))

    with pytest.raises(EvaluationUnavailableError) as exc_info:
        await service.evaluate_answer(question.id, "Something.", user.id)

    assert exc_info.value.retryable and "secret" not in exc_info.value.user_message
    assert sleeps.delays == [0.5, 1.0]


# --------------------------------------------------------------------------- #
# evaluate_stored_answer
# --------------------------------------------------------------------------- #


async def test_stored_answer_is_saved_committed_and_then_skipped(factory, session, user):
    _, _, (answer,) = await seed_attempt(session, user, [(QuestionType.MULTIPLE_CHOICE, "B")])
    service = evaluator(session)

    outcome = await service.evaluate_stored_answer(answer.id, user_id=user.id)

    assert outcome.status == STATUS_COMPLETED and outcome.result.is_correct
    row = await committed(factory, answer.id)
    assert row.evaluation_score == 1.0
    assert row.metadata_[META_EVALUATION_STATUS] == EVALUATION_COMPLETED
    assert row.evaluation_feedback == outcome.result.feedback
    assert row.evaluation_citations == outcome.result.citations

    again = await service.evaluate_stored_answer(answer.id)
    assert again.status == STATUS_SKIPPED
    assert again.result.score == 1.0 and again.result.feedback == outcome.result.feedback


async def test_stored_answer_not_found_or_foreign(session, user):
    _, _, (answer,) = await seed_attempt(session, user, [(QuestionType.TRUE_FALSE, "true")])
    sleeps = Sleeps()
    service = evaluator(session, sleeps)

    for answer_id, owner in ((uuid.uuid4(), None), (answer.id, uuid.uuid4())):
        with pytest.raises(EvaluationNotFoundError):
            await service.evaluate_stored_answer(answer_id, user_id=owner)
    assert sleeps.delays == []
    row = await session.get(Answer, answer.id, populate_existing=True)
    assert row.metadata_[META_EVALUATION_STATUS] == EVALUATION_PENDING


async def test_stored_answer_failure_is_retried_and_failed_status_committed(
        factory, session, user):
    _, _, (answer,) = await seed_attempt(session, user, [(QuestionType.SHORT_ANSWER, "Text.")])
    sleeps = Sleeps()
    service = evaluator(session, sleeps, max_attempts=2, **failing_models(4))

    with pytest.raises(EvaluationUnavailableError) as exc_info:
        await service.evaluate_stored_answer(answer.id)

    assert exc_info.value.user_message == MSG_EVALUATION_FAILED
    assert sleeps.delays == [0.5]
    row = await committed(factory, answer.id)
    assert row.metadata_[META_EVALUATION_STATUS] == EVALUATION_FAILED
    assert row.metadata_["evaluation_error"] == MSG_EVALUATION_FAILED
    assert row.evaluation_score is None


async def test_stored_answer_without_models_fails_without_retry(factory, session, user):
    _, _, (answer,) = await seed_attempt(session, user, [(QuestionType.SHORT_ANSWER, "Text.")])
    sleeps = Sleeps()

    with pytest.raises(EvaluationUnavailableError) as exc_info:
        await evaluator(session, sleeps).evaluate_stored_answer(answer.id)

    assert exc_info.value.retryable is False and sleeps.delays == []
    row = await committed(factory, answer.id)
    assert row.metadata_[META_EVALUATION_STATUS] == EVALUATION_FAILED


class ExplodingStrategy(MCQEvaluationStrategy):
    calls = 0

    async def evaluate(self, question, student_answer, rag_engine=None):
        type(self).calls += 1
        raise RuntimeError("internal detail")


async def test_unexpected_exception_is_retried_hidden_and_marked_failed(
        factory, session, user):
    _, _, (answer,) = await seed_attempt(session, user, [(QuestionType.MULTIPLE_CHOICE, "B")])
    registry = EvaluationStrategyRegistry()
    registry.register(QuestionType.MULTIPLE_CHOICE, lambda d: ExplodingStrategy())
    ExplodingStrategy.calls = 0
    sleeps = Sleeps()

    with pytest.raises(EvaluationUnavailableError) as exc_info:
        await evaluator(session, sleeps, strategies=registry,
                        max_attempts=2).evaluate_stored_answer(answer.id)

    assert exc_info.value.user_message == MSG_INTERNAL
    assert ExplodingStrategy.calls == 2 and sleeps.delays == [0.5]
    row = await committed(factory, answer.id)
    assert row.metadata_[META_EVALUATION_STATUS] == EVALUATION_FAILED


# --------------------------------------------------------------------------- #
# batch_evaluate / evaluate_attempt
# --------------------------------------------------------------------------- #


async def test_batch_evaluate_stored_answers_in_quiz_order(factory, session, user):
    attempt, questions, rows = await seed_attempt(session, user, [
        (QuestionType.MULTIPLE_CHOICE, "A"),
        (QuestionType.TRUE_FALSE, "true"),
        (QuestionType.SHORT_ANSWER, SHORT_TEXT),
        (QuestionType.MULTIPLE_CHOICE, None),  # unanswered
    ])
    service = evaluator(session, **short_answer_models())

    results = await service.batch_evaluate(str(attempt.id), user_id=user.id)

    assert [r.score for r in results] == [0.0, 1.0, pytest.approx(0.66)]
    for row in rows:
        stored = await committed(factory, row.id)
        assert stored.metadata_[META_EVALUATION_STATUS] == EVALUATION_COMPLETED
    # Second run: everything already evaluated, same results, no model calls
    again = await service.batch_evaluate(attempt.id)
    assert [r.score for r in again] == [r.score for r in results]


async def test_evaluate_attempt_reports_failures_and_continues(factory, session, user):
    attempt, _, rows = await seed_attempt(session, user, [
        (QuestionType.SHORT_ANSWER, "Text."),
        (QuestionType.TRUE_FALSE, "false"),
    ])
    service = evaluator(session, max_attempts=1, **failing_models(2))

    outcomes = await service.evaluate_attempt(attempt.id)

    assert [o.status for o in outcomes] == [STATUS_FAILED, STATUS_COMPLETED]
    assert outcomes[0].error == MSG_EVALUATION_FAILED and outcomes[0].result is None
    assert outcomes[1].result.score == 0.0
    short_row, tf_row = rows
    assert (await committed(factory, short_row.id)).metadata_[
        META_EVALUATION_STATUS] == EVALUATION_FAILED
    assert (await committed(factory, tf_row.id)).evaluation_score == 0.0
    # Failed answers are retried by a later batch and left out while failing
    (again,) = await service.batch_evaluate(attempt.id)
    assert (again.score, again.feedback, again.citations) == (
        outcomes[1].result.score, outcomes[1].result.feedback, outcomes[1].result.citations)


async def test_batch_evaluate_pairs_ad_hoc_in_input_order(factory, session, user):
    attempt, questions, rows = await seed_attempt(session, user, [
        (QuestionType.MULTIPLE_CHOICE, "A"),
        (QuestionType.TRUE_FALSE, None),
    ])
    mcq, tf = questions

    results = await evaluator(session).batch_evaluate(
        attempt.id, [(str(tf.id), "true"), (str(mcq.id), "B"), (str(mcq.id), "C")])

    assert [r.score for r in results] == [1.0, 1.0, 0.0]
    # Nothing stored: the saved MCQ answer is still pending
    stored = await committed(factory, rows[0].id)
    assert stored.evaluation_score is None
    assert stored.metadata_[META_EVALUATION_STATUS] == EVALUATION_PENDING


async def test_batch_evaluate_rejects_foreign_attempt_and_other_questions(session, user):
    attempt, _, _ = await seed_attempt(session, user, [(QuestionType.TRUE_FALSE, None)])
    outsider = make_question(user.id, QuestionType.TRUE_FALSE)
    session.add(outsider)
    await session.commit()
    service = evaluator(session)

    with pytest.raises(EvaluationNotFoundError):
        await service.batch_evaluate(attempt.id, [], user_id=uuid.uuid4())
    with pytest.raises(EvaluationNotFoundError):
        await service.batch_evaluate(uuid.uuid4())
    with pytest.raises(EvaluationNotFoundError):
        await service.batch_evaluate(attempt.id, [(outsider.id, "true")])
    with pytest.raises(InvalidEvaluationRequestError):
        await service.batch_evaluate("not-an-id")


# --------------------------------------------------------------------------- #
# Trigger and wiring
# --------------------------------------------------------------------------- #


async def test_inline_trigger_evaluates_submitted_answer(factory, session, user):
    attempt_questions = [make_question(user.id, QuestionType.MULTIPLE_CHOICE)]
    quiz = Quiz(id=uuid.uuid4(), user_id=user.id, title="Quiz", configuration={},
                question_ids=[str(q.id) for q in attempt_questions], metadata_={})
    session.add_all([*attempt_questions, quiz])
    await session.commit()
    attempts = AttemptService(session, default_timeout_minutes=60, now=Clock())
    built: list[AnswerEvaluator] = []

    def build() -> AnswerEvaluator:
        built.append(evaluator(session))
        return built[-1]

    answers = AnswerService(attempts, InlineEvaluationTrigger(build))
    view = await attempts.start_attempt(user.id, quiz.id)

    result = await answers.submit_answer(user.id, view.attempt.id, attempt_questions[0].id, "b)")

    assert len(built) == 1
    assert result.evaluation_status == EVALUATION_COMPLETED
    stored = await committed(factory, result.answer.id)
    assert stored.evaluation_score == 1.0


async def test_inline_trigger_swallows_service_errors(factory, session, user):
    _, _, (answer,) = await seed_attempt(session, user, [(QuestionType.SHORT_ANSWER, "Text.")])
    trigger = InlineEvaluationTrigger(lambda: evaluator(session))

    await trigger.trigger(answer.id)  # no models: recorded as failed, not raised
    await trigger.trigger(uuid.uuid4())  # missing answer: logged only

    assert (await committed(factory, answer.id)).metadata_[
        META_EVALUATION_STATUS] == EVALUATION_FAILED
    assert answer.metadata_[META_EVALUATION_STATUS] == EVALUATION_FAILED  # reloaded


async def test_get_evaluation_trigger_follows_evaluation_mode(session, monkeypatch):
    monkeypatch.setattr(settings, "EVALUATION_MODE", "pending")
    assert isinstance(await get_evaluation_trigger(session), PendingEvaluationTrigger)

    monkeypatch.setattr(settings, "EVALUATION_MODE", "inline")
    trigger = await get_evaluation_trigger(session)
    assert isinstance(trigger, InlineEvaluationTrigger)
    assert evaluation_service.settings is settings

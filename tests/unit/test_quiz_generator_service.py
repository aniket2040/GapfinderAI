"""Tests for the QuizGenerator service and the assemble_quiz node (task 11.4).

Requirements: 3.1, 3.3, 3.4.
"""

from __future__ import annotations

import json
import uuid
from collections import Counter

import pytest
from sqlalchemy import func, select

from backend.ai.quiz_generator import (
    InsufficientContentQuizError,
    QuizGenerationUnavailableError,
    QuizGenerator,
    QuizTopicsNotFoundError,
    QuizValidationError,
)
from backend.ai.question_generator import QuizConfiguration
from backend.ai.workflows.quiz_workflow import (
    MSG_GENERATION_FAILED,
    MSG_NO_CONTENT,
    MSG_NO_TOPIC_CONTENT,
    MSG_TOPICS_NOT_FOUND,
    REASON_INSUFFICIENT_CONTENT,
    QuizWorkflowDeps,
    configuration_to_dict,
    quiz_title,
    run_quiz_generation,
)
from backend.models.quiz import Question, Quiz
from tests.unit.test_quiz_workflow import (  # noqa: F401 - fixtures
    MCQ,
    SA,
    TF,
    FakeRAG,
    ScriptedChatModel,
    _config,
    _rag,
    _user,
    session,
    world,
)


class RecordingSleep:
    def __init__(self):
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


def _service(session, rag, llm, **kw) -> tuple[QuizGenerator, RecordingSleep]:
    sleep = RecordingSleep()
    return QuizGenerator(session, rag, llm=llm, sleep=sleep, retry_base_delay=0.1, **kw), sleep


async def _count(session, model) -> int:
    return await session.scalar(select(func.count()).select_from(model))


# --------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------- #
def test_configuration_to_dict_is_json_safe():
    config = QuizConfiguration(topic_ids=[str(uuid.uuid4())], question_count=4,
                               difficulty_distribution={"easy": 0.5, "hard": 0.5})
    data = configuration_to_dict(config)
    json.dumps(data)  # does not raise
    assert data["difficulty_distribution"] == {"easy": 0.5, "hard": 0.5}
    assert data["question_type_distribution"] == {
        "multiple_choice": 0.6, "short_answer": 0.3, "true_false": 0.1}


def test_quiz_title_defaults_and_truncates():
    assert quiz_title(["A", "B"]) == "Quiz: A, B"
    assert quiz_title(["A"], "  My quiz ") == "My quiz"
    assert quiz_title([]) == "Quiz"
    long = quiz_title(["x" * 300])
    assert len(long) == 255 and long.endswith("...")


# --------------------------------------------------------------------- #
# assemble_quiz node
# --------------------------------------------------------------------- #
async def test_assemble_quiz_creates_quiz_in_slot_order(session, world):
    deps = QuizWorkflowDeps(session, _rag(world), llm=ScriptedChatModel())
    state = await run_quiz_generation(
        {"user_id": world["user"].id, "request": _config(world, ("A", "B", "C"))}, deps
    )
    assert state.get("error") is None
    quiz = await session.get(Quiz, state["quiz_id"])
    assert quiz.user_id == world["user"].id
    assert quiz.question_ids == [str(q) for q in state["saved_question_ids"]]
    assert quiz.title == "Quiz: A, B"
    json.dumps(quiz.configuration)
    assert quiz.configuration["question_count"] == 6
    report = quiz.metadata_["generation"]
    assert report["requested_question_count"] == report["generated_question_count"] == 6
    assert report["skipped_topics"] == [
        {"topic_id": str(world["topics"]["C"].id), "reason": "no_content"}]
    assert report["source_document_ids"] == [str(d) for d in state["source_document_ids"]]
    json.dumps(report)


async def test_skip_quiz_assembly_creates_no_quiz(session, world):
    deps = QuizWorkflowDeps(session, _rag(world), llm=ScriptedChatModel())
    state = await run_quiz_generation(
        {"user_id": world["user"].id, "request": _config(world, question_count=2),
         "skip_quiz_assembly": True}, deps
    )
    assert state.get("error") is None and "quiz_id" not in state
    assert await _count(session, Quiz) == 0


# --------------------------------------------------------------------- #
# generate_quiz
# --------------------------------------------------------------------- #
async def test_generate_quiz_commits_and_returns_questions(session, world):
    service, sleep = _service(session, _rag(world), ScriptedChatModel())
    config = QuizConfiguration(topic_ids=[str(world["topics"][n].id) for n in "AB"],
                               question_count=10)
    result = await service.generate_quiz(str(world["user"].id), config, title="Bio test")

    assert result.quiz.title == "Bio test"
    assert not result.is_partial and result.failed_slots == []
    assert [str(q.id) for q in result.questions] == result.quiz.question_ids
    assert all(q.user_id == world["user"].id for q in result.questions)
    # Type distribution 0.6/0.3/0.1 (Req 3.3); importance 1.0 vs 0.5 (Req 3.4)
    assert Counter(q.question_type for q in result.questions) == {MCQ: 6, SA: 3, TF: 1}
    a, b = world["topics"]["A"].id, world["topics"]["B"].id
    assert Counter(q.topic_id for q in result.questions) == {a: 7, b: 3}
    assert sleep.delays == []
    # Committed: a rollback does not remove the rows
    await session.rollback()
    assert await _count(session, Quiz) == 1
    assert await _count(session, Question) == 10


async def test_partial_quiz_is_success_with_warnings(session, world):
    llm = ScriptedChatModel({MCQ: [{"insufficient_content": True}]})
    service, _ = _service(session, _rag(world), llm)
    result = await service.generate_quiz(
        world["user"].id, _config(world, question_type_distribution={"multiple_choice": 1.0},
                                  question_count=4)
    )
    assert result.is_partial and len(result.questions) == 3
    assert [f.reason for f in result.failed_slots] == [REASON_INSUFFICIENT_CONTENT]
    assert result.warnings
    report = result.quiz.metadata_["generation"]
    assert report["requested_question_count"] == 4
    assert report["generated_question_count"] == 3
    assert report["failed_slots"][0]["reason"] == REASON_INSUFFICIENT_CONTENT
    assert "3 of 4" in result.quiz.description


@pytest.mark.parametrize(
    "names,rag_empty,message",
    [(("C",), False, MSG_NO_TOPIC_CONTENT), (("A", "B"), True, MSG_NO_CONTENT)],
)
async def test_insufficient_content_raises_without_retry(session, world, names, rag_empty,
                                                         message):
    rag = FakeRAG() if rag_empty else _rag(world)
    service, sleep = _service(session, rag, ScriptedChatModel())
    with pytest.raises(InsufficientContentQuizError) as info:
        await service.generate_quiz(world["user"].id, _config(world, names))
    assert info.value.user_message == message
    assert sleep.delays == []
    assert await _count(session, Quiz) == 0


async def test_every_question_insufficient_is_insufficient_content(session, world):
    llm = ScriptedChatModel({t: [{"insufficient_content": True}] * 10 for t in (MCQ, SA, TF)})
    service, sleep = _service(session, _rag(world), llm)
    with pytest.raises(InsufficientContentQuizError):
        await service.generate_quiz(world["user"].id, _config(world))
    assert sleep.delays == []
    assert await _count(session, Question) == 0


async def test_foreign_topics_and_invalid_config_are_not_retried(session, world):
    other = _user()
    session.add(other)
    await session.commit()
    # Read ids up front: the service rolls back on errors, which expires ORM objects
    other_id, user_id, config = other.id, world["user"].id, _config(world)
    service, sleep = _service(session, _rag(world), ScriptedChatModel())
    with pytest.raises(QuizTopicsNotFoundError) as info:
        await service.generate_quiz(other_id, config)
    assert info.value.user_message == MSG_TOPICS_NOT_FOUND
    with pytest.raises(QuizValidationError):
        await service.generate_quiz(user_id, {"topic_ids": [], "question_count": 1})
    with pytest.raises(QuizValidationError):
        await service.generate_quiz("not-a-uuid", config)
    assert sleep.delays == []


async def test_llm_outage_is_retried_then_succeeds(session, world):
    # First attempt: both LLM calls fail -> every slot generation_failed
    # Provider errors are not retried inside a strategy: one call per slot
    llm = ScriptedChatModel({MCQ: [RuntimeError("down")] * 2})
    service, sleep = _service(session, _rag(world), llm)
    result = await service.generate_quiz(
        world["user"].id,
        _config(world, ("A",), question_count=2,
                question_type_distribution={"multiple_choice": 1.0}),
    )
    assert len(result.questions) == 2
    assert sleep.delays == [0.1]  # one retry with the base delay
    assert await _count(session, Quiz) == 1


async def test_persistent_outage_raises_retryable_error(session, world):
    llm = ScriptedChatModel({MCQ: [RuntimeError("down")] * 100})
    service, sleep = _service(session, _rag(world), llm, max_attempts=3)
    with pytest.raises(QuizGenerationUnavailableError) as info:
        await service.generate_quiz(
            world["user"].id,
            _config(world, ("A",), question_count=1,
                    question_type_distribution={"multiple_choice": 1.0}),
        )
    assert info.value.retryable and info.value.user_message == MSG_GENERATION_FAILED
    assert sleep.delays == [0.1, 0.2]  # exponential backoff
    assert await _count(session, Question) == 0


async def test_unexpected_exception_is_retried_and_hidden(session, world):
    # retrieve_content treats RAG errors as non-fatal, so make the graph itself raise
    class BrokenGraph:
        async def ainvoke(self, state):
            raise RuntimeError("secret internals")

    service, sleep = _service(session, _rag(world), ScriptedChatModel(), max_attempts=2)
    service._graph = BrokenGraph()
    with pytest.raises(QuizGenerationUnavailableError) as info:
        await service.generate_quiz(world["user"].id, _config(world))
    assert "secret" not in info.value.user_message
    assert sleep.delays == [0.1]


async def test_missing_chat_model_is_not_retried(session, world):
    service, sleep = _service(session, _rag(world), None)
    with pytest.raises(QuizGenerationUnavailableError) as info:
        await service.generate_quiz(world["user"].id, _config(world))
    assert not info.value.retryable
    assert sleep.delays == []


# --------------------------------------------------------------------- #
# generate_question
# --------------------------------------------------------------------- #
async def test_generate_question_saves_one_question_without_quiz(session, world):
    service, _ = _service(session, _rag(world), ScriptedChatModel())
    topic = world["topics"]["B"]
    question = await service.generate_question(str(topic.id), "hard", SA, world["user"].id)
    assert question.topic_id == topic.id
    assert question.question_type == SA and question.difficulty.value == "hard"
    assert question.citations
    await session.rollback()
    assert await _count(session, Question) == 1
    assert await _count(session, Quiz) == 0


async def test_generate_question_without_content_raises(session, world):
    a, c, user_id = world["topics"]["A"].id, world["topics"]["C"].id, world["user"].id
    service, _ = _service(session, _rag(world), ScriptedChatModel())
    with pytest.raises(InsufficientContentQuizError):
        await service.generate_question(c, "easy", TF, user_id)
    with pytest.raises(QuizValidationError):
        await service.generate_question(a, "impossible", TF, user_id)

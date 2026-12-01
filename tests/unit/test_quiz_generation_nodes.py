"""Tests for the quiz workflow generation nodes (task 11.3).

generate_mcq / generate_short / generate_tf, validate_question,
extract_citations and save_question, with a scripted chat model and
in-memory SQLite.

Requirements: 3.2, 3.3, 3.5, 3.6, 11.1.
"""

from __future__ import annotations

import asyncio
import uuid
from collections import Counter
from typing import Any, Sequence

from langchain_core.messages import AIMessage, BaseMessage
from sqlalchemy import func, select

from backend.ai.question_generator import GeneratedQuestion
from backend.ai.retrieval.citations import build_citations
from backend.ai.workflows.quiz_workflow import (
    MSG_ALL_SEEN,
    MSG_GENERATION_UNAVAILABLE,
    MSG_NO_QUESTIONS,
    REASON_ANSWER_LEAK,
    REASON_DIFFICULTY_MISMATCH,
    REASON_DUPLICATE,
    REASON_GENERATION_FAILED,
    REASON_INSUFFICIENT_CONTENT,
    REASON_NO_CITATION,
    REASON_SEEN_BEFORE,
    REASON_TEXT_TOO_LONG,
    REASON_TEXT_TOO_SHORT,
    REASON_TRIVIAL_OPTION,
    REASON_TYPE_MISMATCH,
    REASON_UNGROUNDED_CITATION,
    QuestionSlot,
    QuizWorkflowConfig,
    QuizWorkflowDeps,
    check_question_quality,
    find_duplicate_questions,
    normalize_question_text,
    run_quiz_generation,
)
from backend.models.quiz import Question
from tests.unit.test_quiz_workflow import (  # noqa: F401 - fixtures
    MCQ,
    SA,
    TF,
    E,
    H,
    M,
    ScriptedChatModel,
    _chunk,
    _config,
    _rag,
    good_reply,
    session,
    world,
)

TYPES_10 = {"multiple_choice": 0.6, "short_answer": 0.3, "true_false": 0.1}


# --------------------------------------------------------------------- #
# Pure quality checks
# --------------------------------------------------------------------- #
def _question(qtype=MCQ, difficulty=M, text="Which process releases energy in cells?",
              content=None, **kw) -> GeneratedQuestion:
    content = content if content is not None else [_chunk(0.9)]
    citations = kw.pop("citations", None)
    if citations is None:
        citations = build_citations([1], content)
    defaults: dict[str, Any] = {
        "options": {"A": "Photosynthesis", "B": "Respiration",
                    "C": "Fermentation", "D": "Transpiration"} if qtype == MCQ else None,
        "correct_answer": "B" if qtype == MCQ else ("true" if qtype == TF else "Respiration."),
        "model_answer": "Cellular respiration." if qtype == SA else None,
    }
    defaults.update(kw)
    return GeneratedQuestion(
        question_type=qtype, question_text=text, explanation="Because [1].",
        difficulty=difficulty, citations=citations, **defaults,
    )


def _slot(qtype=MCQ, difficulty=M) -> QuestionSlot:
    return QuestionSlot(0, uuid.uuid4(), difficulty, qtype)


def test_quality_accepts_good_questions():
    content = [_chunk(0.9)]
    for qtype in (MCQ, SA, TF):
        q = _question(qtype, content=content)
        assert check_question_quality(q, _slot(qtype), content) is None


def test_quality_rejects_slot_mismatch_and_length():
    content = [_chunk(0.9)]
    q = _question(MCQ, content=content)
    assert check_question_quality(q, _slot(SA), content) == REASON_TYPE_MISMATCH
    assert check_question_quality(q, _slot(MCQ, H), content) == REASON_DIFFICULTY_MISMATCH
    short = _question(MCQ, text="Why?", content=content)
    assert check_question_quality(short, _slot(), content) == REASON_TEXT_TOO_SHORT
    long = _question(MCQ, text="word " * 300, content=content)
    assert check_question_quality(long, _slot(), content, max_chars=1000) == REASON_TEXT_TOO_LONG


def test_quality_requires_grounded_citations():
    content = [_chunk(0.9)]
    other = [_chunk(0.8)]
    ungrounded = _question(MCQ, content=content, citations=build_citations([1], other))
    assert check_question_quality(ungrounded, _slot(), content) == REASON_UNGROUNDED_CITATION
    uncited = _question(MCQ, content=content, citations=())
    assert check_question_quality(uncited, _slot(), content) == REASON_NO_CITATION


def test_quality_rejects_trivial_options_and_answer_leaks():
    content = [_chunk(0.9)]
    trivial = _question(MCQ, content=content,
                        options={"A": "Photosynthesis", "B": "Respiration",
                                 "C": "Fermentation", "D": "All of the above"})
    assert check_question_quality(trivial, _slot(), content) == REASON_TRIVIAL_OPTION

    leak = _question(MCQ, text="Respiration releases energy. Which process releases energy?",
                     content=content)
    assert check_question_quality(leak, _slot(), content) == REASON_ANSWER_LEAK
    # A stem that names every option gives nothing away
    listing = _question(
        MCQ, content=content,
        text="Of photosynthesis, respiration, fermentation and transpiration, which releases energy?",
    )
    assert check_question_quality(listing, _slot(), content) is None

    sa_leak = _question(SA, text="Cellular respiration: what releases energy in cells?",
                        content=content)
    assert check_question_quality(sa_leak, _slot(SA), content) == REASON_ANSWER_LEAK
    # True/false statements are the claim itself
    tf = _question(TF, text="Respiration releases energy in cells.", content=content)
    assert check_question_quality(tf, _slot(TF), content) is None


def test_find_duplicates_uses_normalised_stems():
    a = _question(text="What is ATP?")
    b = _question(text="  what is   ATP ")
    c = _question(text="What is ADP?")
    assert normalize_question_text("What is ATP?") == normalize_question_text("what is  atp")
    assert find_duplicate_questions({0: a, 3: b, 5: c}) == {3}


# --------------------------------------------------------------------- #
# Workflow with the scripted model
# --------------------------------------------------------------------- #
def _initial(world, **kw) -> dict:
    return {"user_id": world["user"].id,
            "request": _config(world, question_type_distribution=TYPES_10, **kw)}


async def _question_count(session) -> int:
    return await session.scalar(select(func.count(Question.id)))


async def test_generates_validates_and_saves_all_types(session, world):
    llm = ScriptedChatModel()
    state = await run_quiz_generation(
        _initial(world, question_count=10, difficulty_distribution={"easy": 0.5, "hard": 0.5}),
        QuizWorkflowDeps(session, _rag(world), llm=llm),
    )
    assert state.get("error") is None
    assert Counter(llm.calls) == {MCQ: 6, SA: 3, TF: 1}
    assert state["failed_slots"] == []
    ids = state["saved_question_ids"]
    assert len(ids) == 10

    saved = {q.id: q for q in (await session.scalars(select(Question))).all()}
    assert set(saved) == set(ids)
    for slot, qid in zip(state["slots"], ids):  # slot order
        q = saved[qid]
        assert (q.question_type, q.difficulty, q.topic_id) == (
            slot.question_type, slot.difficulty, slot.topic_id)
        assert q.user_id == world["user"].id
        # Req 3.2 / 3.5 / 11.1: cited, grounded in the slot's content, sources recorded
        assert q.citations and q.source_chunks
        content_ids = {str(c.chunk_id) for c in state["slot_content"][slot.index]}
        assert set(q.source_chunks) <= content_ids
        assert {c["chunk_id"] for c in q.citations} <= content_ids
        assert q.metadata_["source_document_ids"]
    assert state["source_document_ids"]
    # Flushed, not committed: the caller can still roll back
    await session.rollback()
    assert await _question_count(session) == 0


async def test_failed_slots_are_recorded_and_not_fatal(session, world):
    llm = ScriptedChatModel({MCQ: [{"insufficient_content": True}, RuntimeError("down")]})
    state = await run_quiz_generation(
        _initial(world, question_count=10), QuizWorkflowDeps(session, _rag(world), llm=llm)
    )
    assert state.get("error") is None
    reasons = sorted(f.reason for f in state["failed_slots"])
    assert reasons == sorted([REASON_INSUFFICIENT_CONTENT, REASON_GENERATION_FAILED])
    assert all(f.message and "down" not in f.message for f in state["failed_slots"])
    assert len(state["saved_question_ids"]) == 8
    assert any("could not be generated" in w for w in state["warnings"])


async def test_duplicate_and_leaky_questions_are_dropped(session, world):
    dup = good_reply(MCQ, 999)
    leak = {**good_reply(MCQ, 1000), "question_text": "Respiration is which process?"}
    llm = ScriptedChatModel({MCQ: [dup, dict(dup), leak]})
    state = await run_quiz_generation(
        _initial(world, question_count=10), QuizWorkflowDeps(session, _rag(world), llm=llm)
    )
    assert state.get("error") is None
    reasons = Counter(f.reason for f in state["failed_slots"])
    assert reasons == {REASON_DUPLICATE: 1, REASON_ANSWER_LEAK: 1}
    assert len(state["saved_question_ids"]) == 8


async def test_every_slot_failing_is_an_error(session, world):
    llm = ScriptedChatModel({t: [{"insufficient_content": True}] * 10 for t in (MCQ, SA, TF)})
    state = await run_quiz_generation(
        _initial(world), QuizWorkflowDeps(session, _rag(world), llm=llm)
    )
    assert state["error"] == MSG_NO_QUESTIONS
    assert len(state["failed_slots"]) == 6
    assert state.get("saved_question_ids") is None
    assert await _question_count(session) == 0


async def test_missing_chat_model_is_a_safe_error(session, world):
    state = await run_quiz_generation(_initial(world), QuizWorkflowDeps(session, _rag(world)))
    assert state["error"] == MSG_GENERATION_UNAVAILABLE


async def test_exclude_seen_questions_skips_known_stems(session, world):
    request = {"question_count": 1, "question_type_distribution": {"multiple_choice": 1.0}}
    reply = good_reply(MCQ, 4242)
    deps = QuizWorkflowDeps(session, _rag(world), llm=ScriptedChatModel({MCQ: [reply, reply, reply]}))
    first = await run_quiz_generation(
        {"user_id": world["user"].id, "request": _config(world, ("A",), **request)}, deps)
    assert len(first["saved_question_ids"]) == 1

    second = await run_quiz_generation(
        {"user_id": world["user"].id, "request": _config(world, ("A",), **request)}, deps)
    assert second["error"] == MSG_ALL_SEEN
    assert [f.reason for f in second["failed_slots"]] == [REASON_SEEN_BEFORE]

    third = await run_quiz_generation(
        {"user_id": world["user"].id,
         "request": _config(world, ("A",), exclude_seen_questions=False, **request)}, deps)
    assert len(third["saved_question_ids"]) == 1
    assert await _question_count(session) == 2


class SlowChatModel(ScriptedChatModel):
    """Records the peak number of concurrent calls."""

    def __init__(self):
        super().__init__()
        self.active = 0
        self.peak = 0

    async def ainvoke(self, input: Sequence[BaseMessage], **kwargs: Any) -> AIMessage:
        self.active += 1
        self.peak = max(self.peak, self.active)
        await asyncio.sleep(0.01)
        try:
            return await super().ainvoke(input, **kwargs)
        finally:
            self.active -= 1


async def test_generation_concurrency_is_bounded(session, world):
    llm = SlowChatModel()
    deps = QuizWorkflowDeps(session, _rag(world), QuizWorkflowConfig(generation_concurrency=2),
                            llm=llm)
    state = await run_quiz_generation(
        {"user_id": world["user"].id,
         "request": _config(world, question_count=6,
                            question_type_distribution={"multiple_choice": 1.0})},
        deps,
    )
    assert state.get("error") is None
    assert llm.peak == 2

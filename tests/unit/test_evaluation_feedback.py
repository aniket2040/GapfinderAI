"""Tests for feedback generation in the evaluation workflow (task 13.4).

Covers the feedback templates, the generate_feedback -> rag_citation ->
calculate_confidence tail nodes and full runs through both runners.
Req 4.2, 4.3, 4.5, 4.6, 11.2, 11.5.
"""

from __future__ import annotations

from typing import Any

import pytest

from backend.ai.answer_evaluator import (
    METHOD_LLM_ONLY,
    METHOD_SEMANTIC_LLM,
    EvaluationResult,
    MCQEvaluationStrategy,
    ShortAnswerEvaluationStrategy,
    TrueFalseEvaluationStrategy,
)
from backend.ai.prompts import feedback_templates as ft
from backend.ai.workflows.evaluation_workflow import (
    CONF_NO_GROUNDING_FACTOR,
    MAX_CITATIONS,
    TAIL_NODES,
    EvaluationWorkflowDeps,
    calculate_confidence,
    generate_feedback,
    rag_citation,
)
from backend.models.quiz import QuestionType
from backend.services.evaluation_service import EVALUATION_FAILED, META_EVALUATION_STATUS
from tests.unit.test_evaluation_strategies import (
    MODEL_ANSWER,
    QUESTION_CITATION,
    FakeChatModel,
    FakeEmbeddingModel,
    FakeRAG,
    llm_reply,
    make_chunk,
    make_question,
    short_question,
)
from tests.unit.test_evaluation_workflow import (  # noqa: F401 - fixtures
    OPTIONS,
    RUNNERS,
    deps_for,
    seed_answer,
    session,
    user,
)

STUDENT = "They make proteins."
VECTORS = {MODEL_ANSWER: [1.0, 0.0], STUDENT: [0.6, 0.8]}


def node_deps(**kwargs: Any) -> EvaluationWorkflowDeps:
    return EvaluationWorkflowDeps(session=None, **kwargs)  # type: ignore[arg-type]


def mcq(**kwargs: Any):
    return make_question(QuestionType.MULTIPLE_CHOICE, options=OPTIONS, **kwargs)


def tf(**kwargs: Any):
    return make_question(QuestionType.TRUE_FALSE, question_text="Mitochondria store DNA only.",
                         correct_answer="false", **kwargs)


async def run_tail(state: dict[str, Any], deps: EvaluationWorkflowDeps) -> dict[str, Any]:
    for _, fn in TAIL_NODES[:-1]:
        state.update(await fn(state, deps))
    return state


def short_result(score: float, method: str = METHOD_SEMANTIC_LLM, *, citations=None,
                 confidence: float = 0.9, feedback: str = "Good start [1].",
                 context_retrieved: bool = True, **details: Any) -> EvaluationResult:
    return EvaluationResult(
        score=score, is_correct=score >= 1.0, passed=score >= 0.7, feedback=feedback,
        citations=[QUESTION_CITATION] if citations is None else citations,
        confidence=confidence, evaluation_method=method,
        partial_credit_details={"key_points_present": ["synthesise proteins"],
                                "key_points_missing": ["translate mRNA"],
                                "misconceptions": [], "context_retrieved": context_retrieved,
                                **details},
    )


def state_for(question, result, answer: str = STUDENT, **extra: Any) -> dict[str, Any]:
    return {"question": question, "result": result, "student_answer": answer,
            "question_type": question.question_type.value, **extra}


# --------------------------------------------------------------------------- #
# Templates
# --------------------------------------------------------------------------- #


async def test_objective_scenarios():
    q = mcq()
    right = await MCQEvaluationStrategy().evaluate(q, "B")
    wrong = await MCQEvaluationStrategy().evaluate(q, "A")
    junk = await MCQEvaluationStrategy().evaluate(q, "zzz")
    blank = await MCQEvaluationStrategy().evaluate(q, " ")

    assert ft.classify_scenario(q.question_type, right, "B") == ft.SCENARIO_CORRECT
    assert ft.classify_scenario(q.question_type, wrong, "A") == ft.SCENARIO_INCORRECT
    assert ft.classify_scenario(q.question_type, blank, " ") == ft.SCENARIO_BLANK

    body = ft.build_feedback_body(ft.SCENARIO_INCORRECT, q, wrong)
    assert body.startswith("Not quite.")
    assert "The correct answer is B: Mitochondrion." in body
    assert "Mitochondria produce ATP [1]." in body
    assert ft.build_feedback_body(ft.SCENARIO_INCORRECT, q, junk).startswith(
        ft.TEMPLATES["unrecognized_option"])
    assert ft.build_feedback_body(ft.SCENARIO_CORRECT, q, right).startswith("Correct!")
    blank_body = ft.build_feedback_body(ft.SCENARIO_BLANK, q, blank)
    assert blank_body.startswith("No answer was given.") and "B: Mitochondrion" in blank_body


async def test_true_false_incorrect_includes_correction():
    q = tf(metadata_={"correction": "Mitochondria produce ATP."})
    wrong = await TrueFalseEvaluationStrategy().evaluate(q, "true")
    body = ft.build_feedback_body(ft.SCENARIO_INCORRECT, q, wrong)
    assert "The statement is false." in body
    assert "Correct statement: Mitochondria produce ATP." in body


def test_short_answer_scenarios():
    q = short_question()
    qt = q.question_type
    assert ft.classify_scenario(qt, short_result(1.0), STUDENT) == ft.SCENARIO_FULL_CREDIT
    assert ft.classify_scenario(qt, short_result(0.6), STUDENT) == ft.SCENARIO_PARTIAL_CREDIT
    assert ft.classify_scenario(qt, short_result(0.2), STUDENT) == ft.SCENARIO_LOW_SCORE
    assert ft.classify_scenario(qt, short_result(0.9, "similarity_only"), STUDENT) == \
        ft.SCENARIO_LIMITED
    assert ft.classify_scenario(qt, short_result(0.6, METHOD_LLM_ONLY), STUDENT) == \
        ft.SCENARIO_PARTIAL_CREDIT

    partial = ft.build_feedback_body(
        ft.SCENARIO_PARTIAL_CREDIT, q,
        short_result(0.6, misconceptions=["Ribosomes store DNA"]))
    assert partial.startswith("Partly correct: you earned 60% of the credit.")
    assert "Good start [1]." in partial
    assert "Covered: synthesise proteins." in partial
    assert "Missing: translate mRNA." in partial
    assert "Check these points: Ribosomes store DNA." in partial

    low = ft.build_feedback_body(ft.SCENARIO_LOW_SCORE, q, short_result(0.2))
    assert "20%" in low and f"Model answer: {MODEL_ANSWER}" in low
    assert "Covered:" not in low

    full = ft.build_feedback_body(ft.SCENARIO_FULL_CREDIT, q, short_result(1.0))
    assert full.startswith(ft.TEMPLATES["full_credit"]) and "Missing" not in full

    limited = ft.build_feedback_body(ft.SCENARIO_LIMITED, q,
                                     short_result(0.55, "similarity_only"))
    assert "about 55%" in limited and f"Model answer: {MODEL_ANSWER}" in limited
    assert "similarity" not in limited.lower()


def test_unknown_scenario_is_rejected():
    with pytest.raises(ValueError):
        ft.build_feedback_body("nope", short_question(), short_result(0.5))


def test_merge_citations_dedupes_renumbers_and_caps_additions():
    a, b, c = ({**QUESTION_CITATION, "chunk_id": str(i), "marker": 9} for i in range(3))
    merged = ft.merge_citations([a, a], [b, a, c], max_total=2)
    assert [x["chunk_id"] for x in merged] == ["0", "1"]
    assert [x["marker"] for x in merged] == [1, 2]
    # Existing citations are never dropped by the cap
    assert len(ft.merge_citations([a, b, c], [], max_total=1)) == 3


def test_compose_feedback_remaps_markers_lists_sources_and_notice():
    source = [{**QUESTION_CITATION, "marker": 2, "chunk_id": "x"}]
    final = [{**QUESTION_CITATION, "chunk_id": "g", "marker": 1, "chunk_index": None},
             {**QUESTION_CITATION, "marker": 2, "chunk_id": "x", "chunk_index": 2}]
    final = ft.merge_citations([final[1]], [final[0]])  # x -> 1, g -> 2
    text = ft.compose_feedback("See [2] and [5].", ft.SCENARIO_INCORRECT, source, final,
                               ft.CONFIDENCE_LOW)
    assert text.startswith("See [1] and.\n\n")
    assert "[5]" not in text
    assert "What to review:\n[1] bio.pdf, section 3\n[2] bio.pdf" in text
    assert text.endswith(ft.TEMPLATES["low_confidence"])
    correct = ft.compose_feedback("Correct!", ft.SCENARIO_CORRECT, [], final, ft.CONFIDENCE_HIGH)
    assert "Source material:" in correct and ft.TEMPLATES["low_confidence"] not in correct


def test_confidence_labels():
    assert ft.confidence_label(1.0) == ft.CONFIDENCE_HIGH
    assert ft.confidence_label(0.8) == ft.CONFIDENCE_HIGH
    assert ft.confidence_label(0.79) == ft.CONFIDENCE_MEDIUM
    assert ft.confidence_label(0.5) == ft.CONFIDENCE_MEDIUM
    assert ft.confidence_label(0.49) == ft.CONFIDENCE_LOW
    assert ft.confidence_label(float("nan")) == ft.CONFIDENCE_LOW


# --------------------------------------------------------------------------- #
# rag_citation
# --------------------------------------------------------------------------- #


async def test_rag_citation_keeps_grounded_citations_without_retrieval():
    q = mcq()
    rag = FakeRAG([make_chunk("x")])
    for answer in ("B", "A"):
        result = await MCQEvaluationStrategy().evaluate(q, answer)
        state = state_for(q, result, answer)
        state.update(await generate_feedback(state, node_deps()))
        update = await rag_citation(state, node_deps(rag_engine=rag))
        assert update["citations"] == [QUESTION_CITATION]
        assert update["grounding_added"] == 0
    assert rag.calls == []


async def test_rag_citation_adds_grounding_for_incorrect_answer():
    q = mcq(citations=[])
    chunks = [make_chunk("Mitochondria are the powerhouse.", 4), make_chunk("ATP.", 5),
              make_chunk("extra", 6)]
    rag = FakeRAG(chunks)
    result = await MCQEvaluationStrategy().evaluate(q, "A")

    update = await rag_citation(state_for(q, result, "A"), node_deps(rag_engine=rag))

    call = rag.calls[0]
    assert call["user_id"] == q.user_id and call["topic_filter"] == [q.topic_id]
    assert call["top_k"] == 2
    assert q.question_text in call["query"] and "Mitochondrion" in call["query"]
    assert [c["chunk_id"] for c in update["citations"]] == [str(chunks[0].chunk_id),
                                                            str(chunks[1].chunk_id)]
    assert [c["marker"] for c in update["citations"]] == [1, 2]
    assert update["grounding_added"] == 2


async def test_rag_citation_skips_correct_answer_even_without_citations():
    q = mcq(citations=[])
    rag = FakeRAG([make_chunk("x")])
    result = await MCQEvaluationStrategy().evaluate(q, "B")
    update = await rag_citation(state_for(q, result, "B"), node_deps(rag_engine=rag))
    assert update["citations"] == [] and rag.calls == []


async def test_rag_citation_reuses_context_chunks():
    q = short_question()
    chunks = [make_chunk("Ribosomes.", 0), make_chunk("mRNA.", 1), make_chunk("x", 2)]
    rag = FakeRAG([make_chunk("other")])
    state = state_for(q, short_result(0.3, citations=[]), context_chunks=chunks)

    update = await rag_citation(state, node_deps(rag_engine=rag))

    assert rag.calls == []
    assert [c["chunk_id"] for c in update["citations"]] == [str(c.chunk_id)
                                                            for c in chunks[:2]]


async def test_rag_citation_dedupes_and_caps_with_ungrounded_existing():
    q = mcq(citations=[])
    ungrounded = [{"file_name": "a.pdf", "snippet": "s1"}, {"file_name": "b.pdf",
                                                            "snippet": "s2"}]
    same = make_chunk("dup")
    rag = FakeRAG([same, same])
    result = EvaluationResult(score=0.0, is_correct=False, passed=False, feedback="",
                              citations=ungrounded, confidence=0.7,
                              evaluation_method="custom")
    update = await rag_citation(state_for(q, result, "A"), node_deps(rag_engine=rag))
    assert len(update["citations"]) == MAX_CITATIONS
    assert update["citations"][2]["chunk_id"] == str(same.chunk_id)
    assert update["grounding_added"] == 1


async def test_rag_citation_retrieval_failure_keeps_existing():
    q = mcq(citations=[])
    result = await MCQEvaluationStrategy().evaluate(q, "A")
    update = await rag_citation(state_for(q, result, "A"),
                                node_deps(rag_engine=FakeRAG(fail=True)))
    assert update["citations"] == [] and update["grounding_added"] == 0
    # No engine configured: same result
    update = await rag_citation(state_for(q, result, "A"), node_deps())
    assert update["citations"] == []


# --------------------------------------------------------------------------- #
# calculate_confidence
# --------------------------------------------------------------------------- #


async def test_exact_match_keeps_full_confidence_even_without_citations():
    q = mcq(citations=[])
    state = await run_tail(state_for(q, await MCQEvaluationStrategy().evaluate(q, "A"), "A"),
                           node_deps())
    assert state["confidence"] == 1.0 and state["confidence_label"] == ft.CONFIDENCE_HIGH
    assert ft.TEMPLATES["low_confidence"] not in state["feedback"]
    assert "What to review" not in state["feedback"]


async def test_missing_grounding_penalty():
    q = short_question(citations=[])
    custom = EvaluationResult(score=0.5, is_correct=False, passed=False, feedback="ok",
                              citations=[], confidence=0.9, evaluation_method="custom")
    state = await run_tail(state_for(q, custom), node_deps())
    assert state["confidence"] == pytest.approx(0.9 * CONF_NO_GROUNDING_FACTOR)
    assert state["confidence_label"] == ft.CONFIDENCE_MEDIUM

    # Built-in result without context: already counted by the strategy
    sa = short_result(0.5, METHOD_LLM_ONLY, citations=[], confidence=0.4,
                      context_retrieved=False)
    state = await run_tail(state_for(q, sa), node_deps())
    assert state["confidence"] == pytest.approx(0.4)

    # Grounded or full credit: no penalty
    state = await run_tail(state_for(q, short_result(0.5, confidence=0.9)), node_deps())
    assert state["confidence"] == pytest.approx(0.9)
    full = short_result(1.0, citations=[], confidence=0.9)
    state = await run_tail(state_for(q, full), node_deps())
    assert state["confidence"] == pytest.approx(0.9)


async def test_low_confidence_adds_notice():
    q = short_question()
    state = await run_tail(
        state_for(q, short_result(0.5, "similarity_only", confidence=0.3)), node_deps())
    assert state["confidence_label"] == ft.CONFIDENCE_LOW
    assert state["feedback"].endswith(ft.TEMPLATES["low_confidence"])
    assert state["feedback_scenario"] == ft.SCENARIO_LIMITED


async def test_tail_nodes_do_nothing_after_failure():
    q = short_question()
    for state in ({"question": q, "result": None, "evaluation_error": "x"},
                  {"question": q, "result": short_result(0.5), "error": "x"}):
        for _, fn in TAIL_NODES[:-1]:
            assert await fn(state, node_deps(rag_engine=FakeRAG(fail=True))) == {}


def test_tail_order():
    assert [name for name, _ in TAIL_NODES] == [
        "generate_feedback", "rag_citation", "calculate_confidence", "save_result"]


async def test_feedback_markers_match_citation_order():
    q = short_question()
    chunks = [make_chunk("Ribosomes synthesise proteins.", 0), make_chunk("mRNA is read.", 1)]
    # The LLM cites only chunk 2, so the saved list has it first as [1]
    llm = FakeChatModel(llm_reply(citations=[2], feedback="You missed translation [2]."))
    result = await ShortAnswerEvaluationStrategy(llm, FakeEmbeddingModel(VECTORS)).evaluate(
        q, STUDENT, FakeRAG(chunks))
    state = await run_tail(state_for(q, result, context_chunks=chunks), node_deps())
    assert state["citations"][0]["chunk_id"] == str(chunks[1].chunk_id)
    assert state["citations"][0]["marker"] == 1
    assert "You missed translation [1]." in state["feedback"]
    assert "[2]" not in state["feedback"]


# --------------------------------------------------------------------------- #
# Through the workflow runners
# --------------------------------------------------------------------------- #


@RUNNERS
async def test_incorrect_mcq_saved_with_template_feedback(run, session, user):
    question, answer = await seed_answer(session, user, QuestionType.MULTIPLE_CHOICE, "A")

    final = await run({"answer_id": answer.id}, deps_for(session))

    assert final["feedback_scenario"] == ft.SCENARIO_INCORRECT
    await session.refresh(answer)
    assert answer.evaluation_feedback == final["feedback"]
    assert "The correct answer is B: Mitochondrion." in answer.evaluation_feedback
    assert "What to review:\n[1] bio.pdf, section 1" in answer.evaluation_feedback
    assert answer.evaluation_citations == [QUESTION_CITATION]
    assert answer.evaluation_confidence == 1.0
    assert answer.partial_credit_details["feedback_scenario"] == ft.SCENARIO_INCORRECT
    assert answer.partial_credit_details["confidence_label"] == ft.CONFIDENCE_HIGH


@RUNNERS
async def test_partial_short_answer_saved_with_feedback_and_confidence(run, session, user):
    _, answer = await seed_answer(session, user, QuestionType.SHORT_ANSWER, STUDENT)
    chunks = [make_chunk("Ribosomes synthesise proteins.")]
    deps = deps_for(session, rag_engine=FakeRAG(chunks), llm=FakeChatModel(llm_reply()),
                    embedding_model=FakeEmbeddingModel(VECTORS))

    final = await run({"answer_id": answer.id}, deps)

    assert final["feedback_scenario"] == ft.SCENARIO_PARTIAL_CREDIT
    await session.refresh(answer)
    fb = answer.evaluation_feedback
    assert fb.startswith("Partly correct: you earned 60% of the credit.")
    assert "Missing: translate mRNA." in fb and "What to review:" in fb
    # 0.4 + 0.4 * (1 - 0) + 0.2: both signals 0.6, context retrieved
    assert answer.evaluation_confidence == pytest.approx(1.0)
    assert answer.evaluation_citations[0]["chunk_id"] == str(chunks[0].chunk_id)
    assert answer.partial_credit_details["confidence_label"] == ft.CONFIDENCE_HIGH


@RUNNERS
async def test_incorrect_answer_without_citations_gets_grounding(run, session, user):
    question, answer = await seed_answer(session, user, QuestionType.TRUE_FALSE, "false")
    question.citations = []
    await session.commit()
    chunks = [make_chunk("Mitochondria produce ATP.", 2)]
    rag = FakeRAG(chunks)

    final = await run({"answer_id": answer.id}, deps_for(session, rag_engine=rag))

    assert not final.get("error") and rag.calls
    await session.refresh(answer)
    assert [c["chunk_id"] for c in answer.evaluation_citations] == [str(chunks[0].chunk_id)]
    assert "[1] bio.pdf, section 3" in answer.evaluation_feedback


@RUNNERS
async def test_failure_still_reaches_save_result(run, session, user):
    _, answer = await seed_answer(session, user, QuestionType.SHORT_ANSWER, STUDENT)
    deps = deps_for(session, llm=FakeChatModel("bad", "bad"),
                    embedding_model=FakeEmbeddingModel({}, fail=True))
    final = await run({"answer_id": answer.id}, deps)
    # The graph returns unset keys as None
    assert final["error"] and not final.get("feedback") and not final.get("citations")
    await session.refresh(answer)
    assert answer.metadata_[META_EVALUATION_STATUS] == EVALUATION_FAILED

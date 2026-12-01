"""Tests for the short-answer chain of the evaluation workflow (task 13.3).

Covers retrieve_context -> calculate_semantic_similarity -> llm_evaluation
-> calculate_partial_credit node by node, and the chain through both
runners. Req 4.2, 4.4, 4.5, 4.6.
"""

from __future__ import annotations

from typing import Any, Optional

import pytest

from backend.ai.answer_evaluator import (
    METHOD_EMPTY_ANSWER,
    METHOD_LLM_ONLY,
    METHOD_SEMANTIC_LLM,
    METHOD_SIMILARITY_ONLY,
    DEFAULT_EVALUATION_REGISTRY,
    EvaluationResult,
    EvaluationStrategyRegistry,
    IEvaluationStrategy,
    LLMGrade,
    MCQEvaluationStrategy,
    ShortAnswerEvaluationConfig,
    ShortAnswerEvaluationStrategy,
    TrueFalseEvaluationStrategy,
)
from backend.ai.workflows.evaluation_workflow import (
    BRANCHES,
    NODE_EVAL_SHORT,
    NODE_RETRIEVE_CONTEXT,
    SHORT_ANSWER_CHAIN,
    EvaluationWorkflowDeps,
    calculate_partial_credit,
    calculate_semantic_similarity,
    llm_evaluation,
    retrieve_context,
)
from backend.models.quiz import QuestionType
from backend.services.evaluation_service import (
    EVALUATION_COMPLETED,
    EVALUATION_FAILED,
    META_EVALUATION_STATUS,
)
from tests.unit.test_evaluation_strategies import (
    MODEL_ANSWER,
    QUESTION_CITATION,
    FakeChatModel,
    FakeEmbeddingModel,
    FakeRAG,
    llm_reply,
    make_chunk,
    short_question,
)
from tests.unit.test_evaluation_workflow import (  # noqa: F401 - fixtures
    RUNNERS,
    deps_for,
    seed_answer,
    session,
    user,
)

STUDENT = "They make proteins."
VECTORS = {MODEL_ANSWER: [1.0, 0.0], STUDENT: [0.6, 0.8]}


def node_deps(**kwargs: Any) -> EvaluationWorkflowDeps:
    # The chain nodes do not touch the session.
    return EvaluationWorkflowDeps(session=None, **kwargs)  # type: ignore[arg-type]


def base_state(question, answer: str = STUDENT) -> dict[str, Any]:
    return {"question": question, "student_answer": answer, "question_type": "short_answer"}


async def run_chain(state: dict[str, Any], deps: EvaluationWorkflowDeps) -> dict[str, Any]:
    for _, fn in SHORT_ANSWER_CHAIN:
        state.update(await fn(state, deps))
    return state


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #


def test_chain_layout():
    assert [name for name, _ in SHORT_ANSWER_CHAIN] == [
        "retrieve_context",
        "calculate_semantic_similarity",
        "llm_evaluation",
        "calculate_partial_credit",
    ]
    assert BRANCHES[NODE_RETRIEVE_CONTEXT] == [name for name, _ in SHORT_ANSWER_CHAIN]


# --------------------------------------------------------------------------- #
# retrieve_context
# --------------------------------------------------------------------------- #


async def test_retrieve_context_scopes_to_owner_and_topic_with_config_top_k():
    question = short_question()
    chunks = [make_chunk("Ribosomes synthesise proteins.")]
    rag = FakeRAG(chunks)
    deps = node_deps(rag_engine=rag, short_answer_config=ShortAnswerEvaluationConfig(top_k=5))

    update = await retrieve_context(base_state(question), deps)

    assert update == {"context_chunks": chunks}
    call = rag.calls[0]
    assert call["user_id"] == question.user_id
    assert call["topic_filter"] == [question.topic_id]
    assert call["top_k"] == 5
    assert question.question_text in call["query"] and STUDENT in call["query"]


async def test_retrieve_context_failure_or_no_engine_continues_without_context():
    question = short_question()
    assert await retrieve_context(
        base_state(question), node_deps(rag_engine=FakeRAG(fail=True))
    ) == {"context_chunks": []}
    assert await retrieve_context(base_state(question), node_deps()) == {"context_chunks": []}


async def test_blank_answer_short_circuits_without_model_calls():
    question = short_question()
    rag, llm, emb = FakeRAG([make_chunk("x")]), FakeChatModel(), FakeEmbeddingModel({})
    deps = node_deps(rag_engine=rag, llm=llm, embedding_model=emb)

    state = await run_chain(base_state(question, "   "), deps)

    assert rag.calls == [] and llm.calls == [] and emb.calls == 0
    result: EvaluationResult = state["result"]
    assert result.score == 0.0 and result.evaluation_method == METHOD_EMPTY_ANSWER
    assert "similarity" not in state and "llm_grade" not in state
    assert state["partial_credit"]["key_points_missing"] == ["synthesise proteins",
                                                             "translate mRNA"]
    assert result == await ShortAnswerEvaluationStrategy().evaluate(question, "   ")


# --------------------------------------------------------------------------- #
# calculate_semantic_similarity
# --------------------------------------------------------------------------- #


async def test_similarity_node_computes_cosine_similarity():
    emb = FakeEmbeddingModel(VECTORS)
    update = await calculate_semantic_similarity(
        base_state(short_question()), node_deps(embedding_model=emb)
    )
    assert update["similarity"] == pytest.approx(0.6)
    assert emb.calls == 1


async def test_similarity_node_returns_none_on_embedding_failure_or_no_model():
    state = base_state(short_question())
    failing = node_deps(embedding_model=FakeEmbeddingModel({}, fail=True))
    assert await calculate_semantic_similarity(state, failing) == {"similarity": None}
    assert await calculate_semantic_similarity(state, node_deps()) == {"similarity": None}


# --------------------------------------------------------------------------- #
# llm_evaluation
# --------------------------------------------------------------------------- #


async def test_llm_node_identifies_key_points_and_maps_citations():
    chunks = [make_chunk("Ribosomes synthesise proteins.", 0), make_chunk("mRNA is read.", 1)]
    llm = FakeChatModel(llm_reply(misconceptions=["Ribosomes store DNA"]))
    state = {**base_state(short_question()), "context_chunks": chunks}

    update = await llm_evaluation(state, node_deps(llm=llm))

    grade: LLMGrade = update["llm_grade"]
    assert grade.reply.key_points_present == ["synthesise proteins"]
    assert grade.reply.key_points_missing == ["translate mRNA"]
    assert grade.reply.misconceptions == ["Ribosomes store DNA"]
    assert grade.reply.score == pytest.approx(0.6)
    assert [c["chunk_id"] for c in grade.citations] == [str(chunks[0].chunk_id),
                                                        str(chunks[1].chunk_id)]
    assert grade.attempts == 1
    # The rubric and the retrieved context are in the prompt.
    prompt = "\n".join(str(m.content) for m in llm.calls[0])
    assert "translate mRNA" in prompt and "mRNA is read." in prompt


async def test_llm_node_retries_per_config_then_gives_up():
    state = base_state(short_question())
    retried = FakeChatModel("not json", llm_reply())
    update = await llm_evaluation(state, node_deps(llm=retried))
    assert update["llm_grade"].attempts == 2

    failing = FakeChatModel("bad", RuntimeError("down"), "bad")
    deps = node_deps(llm=failing, short_answer_config=ShortAnswerEvaluationConfig(max_retries=2))
    assert await llm_evaluation(state, deps) == {"llm_grade": None}
    assert len(failing.calls) == 3
    assert await llm_evaluation(state, node_deps()) == {"llm_grade": None}


# --------------------------------------------------------------------------- #
# calculate_partial_credit
# --------------------------------------------------------------------------- #


async def _grade(chunks, **reply: Any) -> Optional[LLMGrade]:
    state = {**base_state(short_question()), "context_chunks": chunks}
    return (await llm_evaluation(state, node_deps(llm=FakeChatModel(llm_reply(**reply)))))[
        "llm_grade"
    ]


async def test_partial_credit_weighted_score_and_confidence():
    question = short_question()
    chunks = [make_chunk("Ribosomes synthesise proteins.")]
    grade = await _grade(chunks)
    state = {**base_state(question), "context_chunks": chunks, "similarity": 0.8,
             "llm_grade": grade}

    update = await calculate_partial_credit(state, node_deps())

    result: EvaluationResult = update["result"]
    assert update["evaluation_error"] is None
    assert result.evaluation_method == METHOD_SEMANTIC_LLM
    assert result.score == pytest.approx(0.3 * 0.8 + 0.7 * 0.6)
    # 0.4 + 0.4 * (1 - |0.8 - 0.6|) + 0.2 (context)
    assert result.confidence == pytest.approx(0.92)
    assert update["partial_credit"] == result.partial_credit_details
    assert update["partial_credit"]["rubric_score"] == pytest.approx(0.6)


async def test_partial_credit_respects_config_weights():
    grade = await _grade([])
    state = {**base_state(short_question()), "context_chunks": [], "similarity": 0.0,
             "llm_grade": grade}
    config = ShortAnswerEvaluationConfig(similarity_weight=1, llm_weight=1, pass_threshold=0.3)
    result = (await calculate_partial_credit(state, node_deps(short_answer_config=config)))[
        "result"
    ]
    assert result.score == pytest.approx(0.3) and result.passed is True


async def test_partial_credit_fallbacks():
    question = short_question()
    grade = await _grade([])
    llm_only = (await calculate_partial_credit(
        {**base_state(question), "context_chunks": [], "similarity": None, "llm_grade": grade},
        node_deps(),
    ))["result"]
    assert llm_only.evaluation_method == METHOD_LLM_ONLY
    assert llm_only.score == pytest.approx(0.6)

    sim_only = (await calculate_partial_credit(
        {**base_state(question), "context_chunks": [], "similarity": 0.5, "llm_grade": None},
        node_deps(),
    ))["result"]
    assert sim_only.evaluation_method == METHOD_SIMILARITY_ONLY
    assert sim_only.score == pytest.approx(0.5) and sim_only.confidence == pytest.approx(0.3)
    assert sim_only.citations == [QUESTION_CITATION]


async def test_partial_credit_both_failed_sets_evaluation_error():
    update = await calculate_partial_credit(
        {**base_state(short_question()), "context_chunks": [], "similarity": None,
         "llm_grade": None},
        node_deps(),
    )
    assert update["result"] is None
    assert update["evaluation_error"] and "error" not in update


@pytest.mark.parametrize(
    "replies, vectors, rag_fail, config",
    [
        ((llm_reply(),), VECTORS, False, None),
        (("not json", llm_reply(score=0.9, key_points_present=[])), VECTORS, False, None),
        ((RuntimeError("x"), RuntimeError("y")), VECTORS, False, None),
        ((llm_reply(citations=[7], feedback="See [9]."),), None, True, None),
        ((llm_reply(),), VECTORS, False,
         ShortAnswerEvaluationConfig(similarity_weight=0.5, llm_weight=0.5, top_k=2)),
    ],
    ids=["both", "retry-rubric-disagrees", "similarity-only", "llm-only-no-context",
         "custom-config"],
)
async def test_chain_matches_strategy_exactly(replies, vectors, rag_fail, config):
    question = short_question()
    chunks = [make_chunk("Ribosomes synthesise proteins.", 0), make_chunk("mRNA is read.", 1)]

    def fakes():
        emb = (FakeEmbeddingModel(vectors) if vectors is not None
               else FakeEmbeddingModel({}, fail=True))
        return FakeChatModel(*replies), emb, FakeRAG(chunks, fail=rag_fail)

    llm, emb, rag = fakes()
    expected = await ShortAnswerEvaluationStrategy(llm, emb, config).evaluate(
        question, STUDENT, rag
    )
    llm, emb, rag = fakes()
    state = await run_chain(
        base_state(question),
        node_deps(rag_engine=rag, llm=llm, embedding_model=emb, short_answer_config=config),
    )
    assert state["result"] == expected
    assert rag.calls[0]["top_k"] == (config.top_k if config else 3)


# --------------------------------------------------------------------------- #
# Through the workflow runners
# --------------------------------------------------------------------------- #


@RUNNERS
async def test_blank_short_answer_is_saved_without_model_calls(run, session, user):
    _, answer = await seed_answer(session, user, QuestionType.SHORT_ANSWER, "  ")
    rag, llm, emb = FakeRAG([make_chunk("x")]), FakeChatModel(), FakeEmbeddingModel({})
    deps = deps_for(session, rag_engine=rag, llm=llm, embedding_model=emb)

    final = await run({"answer_id": answer.id}, deps)

    assert not final.get("error") and final["saved"] is True
    assert rag.calls == [] and llm.calls == [] and emb.calls == 0
    await session.refresh(answer)
    assert answer.evaluation_score == 0.0
    assert answer.partial_credit_details["evaluation_method"] == METHOD_EMPTY_ANSWER
    assert answer.metadata_[META_EVALUATION_STATUS] == EVALUATION_COMPLETED


@RUNNERS
async def test_chain_state_is_exposed_and_saved(run, session, user):
    _, answer = await seed_answer(session, user, QuestionType.SHORT_ANSWER, STUDENT)
    chunks = [make_chunk("Ribosomes synthesise proteins.")]
    deps = deps_for(session, rag_engine=FakeRAG(chunks), llm=FakeChatModel(llm_reply()),
                    embedding_model=FakeEmbeddingModel(VECTORS))

    final = await run({"answer_id": answer.id}, deps)

    assert final["route"] == NODE_RETRIEVE_CONTEXT
    assert [c.chunk_id for c in final["context_chunks"]] == [chunks[0].chunk_id]
    assert final["similarity"] == pytest.approx(0.6)
    assert final["llm_grade"].reply.key_points_missing == ["translate mRNA"]
    assert final["partial_credit"]["llm_score"] == pytest.approx(0.6)
    await session.refresh(answer)
    assert answer.evaluation_score == pytest.approx(0.3 * 0.6 + 0.7 * 0.6)
    assert answer.partial_credit_details["key_points_present"] == ["synthesise proteins"]
    assert answer.evaluation_citations[0]["chunk_id"] == str(chunks[0].chunk_id)


@RUNNERS
async def test_both_signals_failing_marks_answer_failed(run, session, user):
    _, answer = await seed_answer(session, user, QuestionType.SHORT_ANSWER, STUDENT)
    deps = deps_for(session, rag_engine=FakeRAG(fail=True),
                    llm=FakeChatModel("bad", "bad"),
                    embedding_model=FakeEmbeddingModel({}, fail=True))

    final = await run({"answer_id": answer.id}, deps)

    assert final["error"] and final["saved"] is True
    await session.refresh(answer)
    assert answer.metadata_[META_EVALUATION_STATUS] == EVALUATION_FAILED
    assert answer.evaluation_score is None


class FixedShortAnswerStrategy(IEvaluationStrategy):
    question_type = QuestionType.SHORT_ANSWER

    async def evaluate(self, question, student_answer, rag_engine=None):
        return EvaluationResult(score=0.5, is_correct=False, passed=False, feedback="fixed",
                                citations=[], confidence=0.7, evaluation_method="custom")


@RUNNERS
async def test_custom_short_answer_strategy_uses_eval_short(run, session, user):
    _, answer = await seed_answer(session, user, QuestionType.SHORT_ANSWER, STUDENT)
    registry = EvaluationStrategyRegistry()
    registry.register(QuestionType.MULTIPLE_CHOICE, lambda d: MCQEvaluationStrategy())
    registry.register(QuestionType.TRUE_FALSE, lambda d: TrueFalseEvaluationStrategy())
    registry.register(QuestionType.SHORT_ANSWER, lambda d: FixedShortAnswerStrategy())
    rag = FakeRAG([make_chunk("x")])

    final = await run({"answer_id": answer.id},
                      deps_for(session, rag_engine=rag, strategies=registry))

    assert final["route"] == NODE_EVAL_SHORT
    # The chain's context retrieval (question + student answer) did not run.
    # rag_citation (task 13.4) retrieves grounding once because the custom
    # result has no citations and lacks full credit.
    assert not final.get("context_chunks")
    assert len(rag.calls) == 1 and STUDENT not in rag.calls[0]["query"]
    assert final["grounding_added"] == 1
    await session.refresh(answer)
    assert answer.evaluation_score == 0.5
    assert answer.partial_credit_details["evaluation_method"] == "custom"


async def test_default_registry_short_answer_strategy_uses_chain():
    from backend.ai.workflows.evaluation_workflow import route_by_question_type

    update = await route_by_question_type({"question_type": "short_answer"}, node_deps())
    assert update == {"route": NODE_RETRIEVE_CONTEXT}
    assert DEFAULT_EVALUATION_REGISTRY.supports(QuestionType.SHORT_ANSWER)

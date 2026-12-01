"""Answer evaluation workflow (design: "5. Answer Evaluator Component",
"LangGraph Workflow: Answer Evaluation").

Graph layout::

    get_question --(error | skipped)--> END
        |
    route_by_question_type --(error)--> END
        |-- multiple_choice --> eval_mcq ---------------------------.
        |-- true_false ------> eval_tf ----------------------------+--> TAIL_NODES --> END
        |-- short_answer ----> retrieve_context                     |
        |                      -> calculate_semantic_similarity     |
        |                      -> llm_evaluation                    |
        |                      -> calculate_partial_credit ---------+
        '-- short_answer (custom registry strategy) --> eval_short -'

``TAIL_NODES`` is the linear tail ``generate_feedback -> rag_citation ->
calculate_confidence -> save_result``. ``BRANCHES`` maps each route to the
nodes it runs before the tail; both runners use it. The three feedback
nodes do nothing after an evaluation failure, so ``save_result`` still
records it.

Short-answer chain (``SHORT_ANSWER_CHAIN``, Req 4.2, 4.4, 4.5, 4.6): the
nodes run the public step functions of ``ShortAnswerEvaluationStrategy``
(``retrieve_context``, ``compute_similarity``, ``grade_with_llm``,
``combine_short_answer_result``) with the strategy built from the registry,
so the result equals ``ShortAnswerEvaluationStrategy.evaluate`` on the same
inputs and ``deps.short_answer_config`` applies. The chain is used only when
the registry's short-answer strategy is exactly the built-in
``ShortAnswerEvaluationStrategy``; any other strategy (including a subclass)
is routed to ``eval_short``, which calls its ``evaluate``. A blank answer
makes ``retrieve_context`` write the empty result without model calls and
the later chain nodes do nothing. When both similarity and LLM grading fail,
``calculate_partial_credit`` sets ``evaluation_error``.

Nodes:

1. ``get_question``: loads the ``Answer`` with its ``QuizAttempt`` and
   ``Question`` when ``answer_id`` is given. The attempt's user must own the
   question and, when ``user_id`` is given, be that user; otherwise the
   answer is reported as not found. An already evaluated answer is skipped
   (``skipped=True``, not an error) unless ``force`` is set. Without
   ``answer_id`` the node evaluates ad hoc: ``question_id``,
   ``student_answer`` and ``user_id`` are required and nothing is saved.
2. ``route_by_question_type``: writes ``route`` (the eval node name) for the
   question type; unknown or unregistered types set a user-safe ``error``.
3. ``eval_mcq``, ``eval_tf``, ``eval_short``, short-answer chain: run the
   13.1 strategy (or its steps) for the type and write ``result``. An
   ``EvaluationError`` is not fatal to the graph: its user-safe message goes
   to ``evaluation_error`` so ``save_result`` can record the failure.
4. ``generate_feedback`` (task 13.4): classifies the feedback scenario
   (``feedback_templates.classify_scenario``) and builds the body from its
   template; no model call.
5. ``rag_citation``: keeps the result's citations and, for answers without
   full credit that cite no source chunk, adds up to ``GROUNDING_TOP_K``
   grounding citations (short-answer context or a RAG retrieval for the
   correct answer), capped at ``MAX_CITATIONS``, renumbered 1..n.
6. ``calculate_confidence``: final confidence and label (see the node), then
   the final feedback: body with markers renumbered to the citations, a
   "What to review" source list and a notice when confidence is low.
7. ``save_result``: writes the result to the ``Answer`` row and flushes
   (``metadata["evaluation_status"] = "completed"``). After an evaluation
   failure it sets the status to ``"failed"`` with the message, flushes and
   copies the message to ``error``. Ad hoc evaluations are not saved.

Conventions follow ``quiz_workflow``: nodes take the state and return a
partial update, dependencies are bound with ``functools.partial``, a node
that sets ``error`` routes to END, and ``run_evaluation`` runs the same
nodes and routing without LangGraph. The workflow never commits.

Requirements: 4.1 (evaluate answers by type), 4.2, 4.4 (semantic short-answer
evaluation), 4.3, 4.5 (grounded citations), 4.6, 11.5 (confidence), 11.2
(reasoning), 10.1 (LangGraph orchestration).
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from typing import Any, Awaitable, Callable, Optional, TypedDict, Union

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.ai.answer_evaluator import (
    DEFAULT_EVALUATION_REGISTRY,
    EvaluationDependencies,
    EvaluationError,
    EvaluationResult,
    EvaluationStrategyRegistry,
    IEvaluationStrategy,
    ShortAnswerEvaluationConfig,
    ShortAnswerEvaluationStrategy,
    combine_short_answer_result,
    compute_similarity,
    empty_short_answer_result,
    grade_with_llm,
    key_points_for,
    model_answer_for,
)
from backend.ai.answer_evaluator import METHOD_EMPTY_ANSWER, METHOD_EXACT_MATCH
from backend.ai.answer_evaluator import retrieve_context as sa_retrieve_context
from backend.ai.prompts.feedback_templates import (
    SCENARIO_CORRECT,
    SCENARIO_FULL_CREDIT,
    build_feedback_body,
    classify_scenario,
    compose_feedback,
    confidence_label,
    merge_citations,
)
from backend.ai.question_generator import citation_to_dict
from backend.ai.rag_engine import ChatModel, IRAGEngine
from backend.ai.retrieval.citations import build_citations
from backend.ai.retrieval.types import RetrievedChunk
from backend.core.logging import get_logger
from backend.infrastructure.embeddings import IEmbeddingModel
from backend.models.quiz import Answer, Question, QuestionType, QuizAttempt
from backend.services.evaluation_service import (
    EVALUATION_COMPLETED,
    EVALUATION_FAILED,
    META_EVALUATION_STATUS,
)

logger = get_logger(__name__)

IdLike = Union[str, uuid.UUID]

# Key in Answer.metadata_ holding the user-safe failure message
META_EVALUATION_ERROR = "evaluation_error"

MSG_INVALID_REQUEST = "Invalid evaluation request."
MSG_ANSWER_NOT_FOUND = "The answer was not found."
MSG_QUESTION_NOT_FOUND = "The question was not found."
MSG_UNSUPPORTED_TYPE = "Answers to this question type cannot be evaluated."
MSG_EVALUATION_FAILED = "Could not evaluate this answer right now. Please try again."

NODE_EVAL_MCQ = "eval_mcq"
NODE_EVAL_TF = "eval_tf"
NODE_EVAL_SHORT = "eval_short"
NODE_RETRIEVE_CONTEXT = "retrieve_context"
NODE_SEMANTIC_SIMILARITY = "calculate_semantic_similarity"
NODE_LLM_EVALUATION = "llm_evaluation"
NODE_PARTIAL_CREDIT = "calculate_partial_credit"
NODE_GENERATE_FEEDBACK = "generate_feedback"
NODE_RAG_CITATION = "rag_citation"
NODE_CALCULATE_CONFIDENCE = "calculate_confidence"
NODE_SAVE_RESULT = "save_result"

# rag_citation: chunks added for grounding and the cap on the total
GROUNDING_TOP_K = 2
MAX_CITATIONS = 3
# Scenarios with full credit: no grounding retrieval or confidence penalty
GROUNDED_SCENARIOS = frozenset({SCENARIO_CORRECT, SCENARIO_FULL_CREDIT})
# Methods whose confidence is not adjusted (deterministic grading)
DETERMINISTIC_METHODS = frozenset({METHOD_EXACT_MATCH, METHOD_EMPTY_ANSWER})
# calculate_confidence: factor when a non-full-credit result has no citations
CONF_NO_GROUNDING_FACTOR = 0.8

# Question type value -> first evaluation node. A short answer whose
# registry strategy is not the built-in ShortAnswerEvaluationStrategy is
# rerouted to NODE_EVAL_SHORT by route_by_question_type.
ROUTES: dict[str, str] = {
    QuestionType.MULTIPLE_CHOICE.value: NODE_EVAL_MCQ,
    QuestionType.TRUE_FALSE.value: NODE_EVAL_TF,
    QuestionType.SHORT_ANSWER.value: NODE_RETRIEVE_CONTEXT,
}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class EvaluationWorkflowDeps:
    """Injected dependencies of the workflow nodes.

    ``llm`` and ``embedding_model`` are only used for short answers; see
    ``ShortAnswerEvaluationStrategy`` for the fallbacks when one is missing.
    ``strategies`` defaults to the built-in registry.
    """

    session: AsyncSession
    rag_engine: Optional[IRAGEngine] = None
    llm: Optional[ChatModel] = None
    embedding_model: Optional[IEmbeddingModel] = None
    short_answer_config: Optional[ShortAnswerEvaluationConfig] = None
    strategies: Optional[EvaluationStrategyRegistry] = None
    now: Callable[[], datetime] = _utcnow


class EvaluationState(TypedDict, total=False):
    # Inputs: an Answer to evaluate and save ...
    answer_id: IdLike
    # ... or an ad hoc answer (question_id + student_answer + user_id)
    question_id: IdLike
    student_answer: str
    # Optional owner check (required for ad hoc evaluation)
    user_id: IdLike
    # Re-evaluate an answer that was already evaluated
    force: bool
    # get_question. ORM objects are annotated Any so LangGraph's schema
    # building leaves them alone.
    question: Any  # Question
    answer: Any  # Optional[Answer]
    question_type: str
    # True when the answer was already evaluated and force is not set
    skipped: bool
    # route_by_question_type: name of the evaluation node
    route: str
    # eval_*: the strategy's EvaluationResult
    result: Any  # EvaluationResult
    # User-safe message when the strategy failed; save_result records it
    evaluation_error: Optional[str]
    # Short-answer chain: retrieved RetrievedChunk list, similarity (None
    # when unavailable), LLMGrade (None when unavailable), partial credit
    # details of the result
    context_chunks: list[Any]
    similarity: Optional[float]
    llm_grade: Any  # Optional[LLMGrade]
    partial_credit: dict[str, Any]
    # Feedback tail (task 13.4). save_result prefers feedback, citations
    # and confidence over the result's own values.
    # generate_feedback: scenario name and the body text (markers in the
    # numbering of result.citations)
    feedback_scenario: str
    feedback_body: str
    # rag_citation: final citations, renumbered 1..n; number of grounding
    # citations added from context or retrieval
    citations: list[dict[str, Any]]
    grounding_added: int
    # calculate_confidence: final confidence, its label and the final feedback
    confidence: float
    confidence_label: str
    feedback: str
    # save_result: whether an Answer row was written
    saved: bool
    error: Optional[str]


NodeFn = Callable[[EvaluationState], Awaitable[dict[str, Any]]]


def _to_uuid(value: IdLike) -> uuid.UUID:
    if isinstance(value, uuid.UUID):
        return value
    return uuid.UUID(str(value))


def _type_value(question_type: Any) -> str:
    return str(getattr(question_type, "value", question_type))


def _is_evaluated(answer: Answer) -> bool:
    status = (answer.metadata_ or {}).get(META_EVALUATION_STATUS)
    return answer.evaluated_at is not None or status == EVALUATION_COMPLETED


# --------------------------------------------------------------------------- #
# Nodes
# --------------------------------------------------------------------------- #


async def get_question(state: EvaluationState, deps: EvaluationWorkflowDeps) -> dict:
    """Load the answer and its question, checking ownership."""
    if state.get("error"):
        return {}
    try:
        user_id = _to_uuid(state["user_id"]) if state.get("user_id") is not None else None
        answer_id = (
            _to_uuid(state["answer_id"]) if state.get("answer_id") is not None else None
        )
        question_id = (
            _to_uuid(state["question_id"]) if state.get("question_id") is not None else None
        )
    except (ValueError, TypeError, AttributeError):
        return {"error": MSG_INVALID_REQUEST}

    session = deps.session
    if answer_id is not None:
        row = (
            await session.execute(
                select(Answer, QuizAttempt.user_id, Question)
                .join(QuizAttempt, QuizAttempt.id == Answer.attempt_id)
                .join(Question, Question.id == Answer.question_id)
                .where(Answer.id == answer_id)
            )
        ).first()
        if row is None:
            return {"error": MSG_ANSWER_NOT_FOUND}
        answer, attempt_user_id, question = row
        if attempt_user_id != question.user_id or (
            user_id is not None and attempt_user_id != user_id
        ):
            return {"error": MSG_ANSWER_NOT_FOUND}
        update: dict[str, Any] = {
            "answer_id": answer.id,
            "answer": answer,
            "question": question,
            "question_id": question.id,
            "student_answer": answer.student_answer or "",
            "user_id": attempt_user_id,
            "question_type": _type_value(question.question_type),
        }
        if _is_evaluated(answer) and not state.get("force"):
            update["skipped"] = True
        return update

    # Ad hoc evaluation: nothing is saved
    if question_id is None or user_id is None or not isinstance(
        state.get("student_answer"), str
    ):
        return {"error": MSG_INVALID_REQUEST}
    question = await session.get(Question, question_id)
    if question is None or question.user_id != user_id:
        return {"error": MSG_QUESTION_NOT_FOUND}
    return {
        "answer": None,
        "question": question,
        "question_id": question.id,
        "user_id": user_id,
        "question_type": _type_value(question.question_type),
    }


async def route_by_question_type(
    state: EvaluationState, deps: EvaluationWorkflowDeps
) -> dict:
    """Choose the evaluation node for the question type."""
    if state.get("error"):
        return {}
    qtype = state.get("question_type")
    route = ROUTES.get(qtype or "")
    registry = deps.strategies or DEFAULT_EVALUATION_REGISTRY
    if route is None or not registry.supports(qtype):
        return {"error": MSG_UNSUPPORTED_TYPE}
    if route == NODE_RETRIEVE_CONTEXT and not _uses_chain(_short_answer_strategy(deps)):
        route = NODE_EVAL_SHORT
    return {"route": route}


async def _evaluate(
    state: EvaluationState, deps: EvaluationWorkflowDeps, question_type: QuestionType
) -> dict:
    if state.get("error"):
        return {}
    question: Question = state["question"]
    registry = deps.strategies or DEFAULT_EVALUATION_REGISTRY
    strategy = registry.create(
        question_type,
        EvaluationDependencies(
            llm=deps.llm,
            embedding_model=deps.embedding_model,
            short_answer_config=deps.short_answer_config,
        ),
    )
    try:
        result = await strategy.evaluate(
            question, state.get("student_answer") or "", deps.rag_engine
        )
    except EvaluationError as exc:
        logger.warning(
            "Answer evaluation failed",
            extra={"question_id": str(question.id), "question_type": question_type.value},
        )
        return {"result": None, "evaluation_error": str(exc) or MSG_EVALUATION_FAILED}
    return {"result": result, "evaluation_error": None}


async def eval_mcq(state: EvaluationState, deps: EvaluationWorkflowDeps) -> dict:
    """Exact match on the option key (``MCQEvaluationStrategy``)."""
    return await _evaluate(state, deps, QuestionType.MULTIPLE_CHOICE)


async def eval_tf(state: EvaluationState, deps: EvaluationWorkflowDeps) -> dict:
    """Exact match on true/false (``TrueFalseEvaluationStrategy``)."""
    return await _evaluate(state, deps, QuestionType.TRUE_FALSE)


async def eval_short(state: EvaluationState, deps: EvaluationWorkflowDeps) -> dict:
    """Whole short-answer evaluation by the registry's strategy.

    Only used when the registry's short-answer strategy is not the built-in
    ``ShortAnswerEvaluationStrategy``; the built-in one runs as the
    ``SHORT_ANSWER_CHAIN`` nodes instead.
    """
    return await _evaluate(state, deps, QuestionType.SHORT_ANSWER)


# -- short-answer chain (task 13.3) ------------------------------------------ #


def _short_answer_strategy(deps: EvaluationWorkflowDeps) -> IEvaluationStrategy:
    registry = deps.strategies or DEFAULT_EVALUATION_REGISTRY
    return registry.create(
        QuestionType.SHORT_ANSWER,
        EvaluationDependencies(
            llm=deps.llm,
            embedding_model=deps.embedding_model,
            short_answer_config=deps.short_answer_config,
        ),
    )


def _uses_chain(strategy: IEvaluationStrategy) -> bool:
    """The chain reproduces exactly the built-in strategy, not subclasses."""
    return type(strategy) is ShortAnswerEvaluationStrategy


def _chain_strategy(deps: EvaluationWorkflowDeps) -> ShortAnswerEvaluationStrategy:
    strategy = _short_answer_strategy(deps)
    assert isinstance(strategy, ShortAnswerEvaluationStrategy)
    return strategy


def _chain_done(state: EvaluationState) -> bool:
    """True when a chain node has nothing to do (error or result already set)."""
    return bool(state.get("error")) or state.get("result") is not None or bool(
        state.get("evaluation_error")
    )


def _answer_text(state: EvaluationState) -> str:
    return (state.get("student_answer") or "").strip()


async def retrieve_context(state: EvaluationState, deps: EvaluationWorkflowDeps) -> dict:
    """RAG retrieval of source chunks for grading (owner and topic scoped).

    A blank answer short-circuits to the empty result without model calls;
    the later chain nodes then do nothing. A retrieval failure continues
    with no context.
    """
    if _chain_done(state):
        return {}
    question: Question = state["question"]
    answer = _answer_text(state)
    if not answer:
        result = empty_short_answer_result(question)
        return {
            "context_chunks": [],
            "partial_credit": dict(result.partial_credit_details),
            "result": result,
            "evaluation_error": None,
        }
    strategy = _chain_strategy(deps)
    chunks = await sa_retrieve_context(
        question, answer, deps.rag_engine, strategy.config.top_k
    )
    return {"context_chunks": chunks}


async def calculate_semantic_similarity(
    state: EvaluationState, deps: EvaluationWorkflowDeps
) -> dict:
    """Embedding similarity of the answer to the model answer (None on failure)."""
    if _chain_done(state):
        return {}
    strategy = _chain_strategy(deps)
    similarity = await compute_similarity(
        strategy.embedding_model, model_answer_for(state["question"]), _answer_text(state)
    )
    return {"similarity": similarity}


async def llm_evaluation(state: EvaluationState, deps: EvaluationWorkflowDeps) -> dict:
    """LLM rubric grading with key point identification (None on failure).

    The grade holds ``key_points_present``, ``key_points_missing`` and
    ``misconceptions``; citation numbers are mapped to the retrieved chunks.
    """
    if _chain_done(state):
        return {}
    strategy = _chain_strategy(deps)
    question: Question = state["question"]
    grade = await grade_with_llm(
        strategy.llm,
        question,
        model_answer_for(question),
        key_points_for(question),
        _answer_text(state),
        list(state.get("context_chunks") or []),
        strategy.config.max_retries,
    )
    return {"llm_grade": grade}


async def calculate_partial_credit(
    state: EvaluationState, deps: EvaluationWorkflowDeps
) -> dict:
    """Rubric score, weighted final score, confidence and fallbacks.

    Writes ``partial_credit`` and ``result``. When both similarity and the
    LLM grade are missing, ``evaluation_error`` is set so ``save_result``
    marks the answer failed.
    """
    if _chain_done(state):
        return {}
    strategy = _chain_strategy(deps)
    question: Question = state["question"]
    try:
        result = combine_short_answer_result(
            question,
            list(state.get("context_chunks") or []),
            state.get("similarity"),
            state.get("llm_grade"),
            strategy.config,
            type(strategy).__name__,
        )
    except EvaluationError as exc:
        logger.warning(
            "Answer evaluation failed",
            extra={
                "question_id": str(question.id),
                "question_type": QuestionType.SHORT_ANSWER.value,
            },
        )
        return {"result": None, "evaluation_error": str(exc) or MSG_EVALUATION_FAILED}
    return {
        "partial_credit": dict(result.partial_credit_details),
        "result": result,
        "evaluation_error": None,
    }


# -- feedback tail (task 13.4) ----------------------------------------------- #


def _tail_skip(state: EvaluationState) -> bool:
    """Tail nodes before save_result do nothing after an error or failure."""
    return (
        bool(state.get("error"))
        or bool(state.get("evaluation_error"))
        or state.get("result") is None
    )


def _scenario(state: EvaluationState) -> str:
    return state.get("feedback_scenario") or classify_scenario(
        state.get("question_type") or state["question"].question_type,
        state["result"],
        state.get("student_answer") or "",
    )


async def generate_feedback(state: EvaluationState, deps: EvaluationWorkflowDeps) -> dict:
    """Pick the feedback scenario and build the body from its template.

    The body uses the markers of ``result.citations``; ``calculate_confidence``
    renumbers them to the final citation list and adds the sources and the
    low-confidence notice. No model is called.
    """
    if _tail_skip(state):
        return {}
    scenario = _scenario(state)
    body = build_feedback_body(scenario, state["question"], state["result"])
    return {"feedback_scenario": scenario, "feedback_body": body}


def _chunk_citations(chunks: list[RetrievedChunk]) -> list[dict[str, Any]]:
    return [
        citation_to_dict(c)
        for c in build_citations(range(1, len(chunks) + 1), chunks)
    ]


def _reference_answer(question: Question) -> str:
    """Text of the correct answer, used to retrieve explaining sources."""
    if _type_value(question.question_type) == QuestionType.MULTIPLE_CHOICE.value:
        key = (question.correct_answer or "").strip().upper()
        options = {str(k).upper(): str(v) for k, v in (question.options or {}).items()}
        return options.get(key, key)
    if _type_value(question.question_type) == QuestionType.TRUE_FALSE.value:
        correction = (question.metadata_ or {}).get("correction")
        return correction.strip() if isinstance(correction, str) else ""
    return model_answer_for(question)


async def rag_citation(state: EvaluationState, deps: EvaluationWorkflowDeps) -> dict:
    """Citations to the sources explaining the correct answer (Req 4.3, 4.5).

    The result's citations are kept first. For answers without full credit
    whose citations contain no source chunk (no ``chunk_id``), grounding
    citations are added: the short-answer chain's ``context_chunks`` when
    present, otherwise ``rag_engine.retrieve(question text + correct
    answer, owner, topic, top_k=GROUNDING_TOP_K)``. Additions are
    deduplicated by chunk and capped at ``MAX_CITATIONS`` in total. Correct
    answers keep their citations without retrieval. A retrieval failure
    keeps the existing citations. The list is renumbered 1..n.
    """
    if _tail_skip(state):
        return {}
    result: EvaluationResult = state["result"]
    question: Question = state["question"]
    existing = list(result.citations or [])
    scenario = _scenario(state)
    grounded = any(isinstance(c, dict) and c.get("chunk_id") for c in existing)
    extra: list[dict[str, Any]] = []
    if scenario not in GROUNDED_SCENARIOS and not grounded:
        chunks = list(state.get("context_chunks") or [])[:GROUNDING_TOP_K]
        if not chunks and deps.rag_engine is not None:
            query = f"{question.question_text} {_reference_answer(question)}".strip()
            try:
                chunks = list(
                    await deps.rag_engine.retrieve(
                        query,
                        user_id=question.user_id,
                        topic_filter=[question.topic_id] if question.topic_id else None,
                        top_k=GROUNDING_TOP_K,
                    )
                    or []
                )[:GROUNDING_TOP_K]
            except Exception:  # noqa: BLE001 - keep the existing citations
                logger.warning(
                    "Citation retrieval for feedback failed; keeping existing citations",
                    exc_info=True,
                )
                chunks = []
        extra = _chunk_citations(chunks)
    kept = merge_citations(existing)
    citations = merge_citations(kept, extra, MAX_CITATIONS)
    return {"citations": citations, "grounding_added": len(citations) - len(kept)}


async def calculate_confidence(
    state: EvaluationState, deps: EvaluationWorkflowDeps
) -> dict:
    """Final confidence, its label and the final feedback text (Req 4.6, 11.5).

    ``confidence = result.confidence``, then:

    * ``exact_match`` and ``empty_answer`` results are deterministic and
      keep their confidence (1.0).
    * Model-graded results whose answer lacks full credit and that end up
      with no citations are multiplied by ``CONF_NO_GROUNDING_FACTOR`` (0.8)
      because the explanation is not grounded in the materials. Built-in
      short-answer results with ``context_retrieved == False`` are skipped:
      the strategy already lowered their confidence for the missing context,
      and the fallback methods (``llm_only``, ``similarity_only``) are
      already lower by design, so nothing is counted twice.

    The value is clamped to [0, 1] and rounded to 4 places. The label is
    ``high`` (>= 0.8), ``medium`` (>= 0.5) or ``low``. The final feedback is
    composed here so the low-confidence notice reflects the final value.
    """
    if _tail_skip(state):
        return {}
    result: EvaluationResult = state["result"]
    scenario = _scenario(state)
    citations = state.get("citations")
    if citations is None:
        citations = merge_citations(result.citations or [])
    confidence = float(result.confidence)
    if not math.isfinite(confidence):
        confidence = 0.0
    deterministic = result.evaluation_method in DETERMINISTIC_METHODS
    context_already_counted = (result.partial_credit_details or {}).get(
        "context_retrieved"
    ) is False
    if (
        not deterministic
        and scenario not in GROUNDED_SCENARIOS
        and not citations
        and not context_already_counted
    ):
        confidence *= CONF_NO_GROUNDING_FACTOR
    confidence = round(min(1.0, max(0.0, confidence)), 4)
    label = confidence_label(confidence)
    body = state.get("feedback_body")
    if body is None:
        body = build_feedback_body(scenario, state["question"], result)
    feedback = compose_feedback(body, scenario, result.citations or [], citations, label)
    return {
        "confidence": confidence,
        "confidence_label": label,
        "feedback": feedback,
        "citations": citations,
    }


async def save_result(state: EvaluationState, deps: EvaluationWorkflowDeps) -> dict:
    """Write the evaluation (or its failure) to the Answer row and flush."""
    if state.get("error"):
        return {}
    failure = state.get("evaluation_error")
    result: Optional[EvaluationResult] = state.get("result")
    if failure is None and result is None:
        failure = MSG_EVALUATION_FAILED
    answer_id = state.get("answer_id")
    answer = (
        await deps.session.get(Answer, _to_uuid(answer_id)) if answer_id is not None else None
    )

    if failure is not None:
        if answer is not None:
            metadata = dict(answer.metadata_ or {})
            metadata[META_EVALUATION_STATUS] = EVALUATION_FAILED
            metadata[META_EVALUATION_ERROR] = failure
            answer.metadata_ = metadata
            await deps.session.flush()
        return {"saved": answer is not None, "error": failure}

    if answer is None:  # ad hoc evaluation
        return {"saved": False}

    assert result is not None
    feedback = state.get("feedback")
    citations = state.get("citations")
    confidence = state.get("confidence")
    details = dict(result.partial_credit_details or {})
    details.update(
        {
            "evaluation_method": result.evaluation_method,
            "reasoning": result.reasoning,
            "is_correct": result.is_correct,
            "passed": result.passed,
        }
    )
    if state.get("feedback_scenario"):
        details["feedback_scenario"] = state["feedback_scenario"]
    if state.get("confidence_label"):
        details["confidence_label"] = state["confidence_label"]
    answer.evaluation_score = float(result.score)
    answer.evaluation_feedback = feedback if feedback is not None else result.feedback
    answer.evaluation_citations = [
        dict(c) for c in (citations if citations is not None else result.citations)
    ]
    answer.evaluation_confidence = float(
        confidence if confidence is not None else result.confidence
    )
    answer.partial_credit_details = details
    answer.evaluated_at = deps.now()
    metadata = dict(answer.metadata_ or {})
    metadata[META_EVALUATION_STATUS] = EVALUATION_COMPLETED
    metadata.pop(META_EVALUATION_ERROR, None)
    if result.metadata:
        metadata["evaluation"] = dict(result.metadata)
    answer.metadata_ = metadata
    await deps.session.flush()
    logger.info(
        "Saved answer evaluation",
        extra={
            "answer_id": str(answer.id),
            "score": answer.evaluation_score,
            "method": result.evaluation_method,
        },
    )
    return {"saved": True}


# --------------------------------------------------------------------------- #
# Workflow assembly
# --------------------------------------------------------------------------- #

HEAD_NODES: list[tuple[str, Callable[..., Awaitable[dict]]]] = [
    ("get_question", get_question),
    ("route_by_question_type", route_by_question_type),
]

EVAL_NODES: dict[str, Callable[..., Awaitable[dict]]] = {
    NODE_EVAL_MCQ: eval_mcq,
    NODE_EVAL_TF: eval_tf,
    NODE_EVAL_SHORT: eval_short,
}

# Linear short-answer chain for the built-in strategy; joins TAIL_NODES.
SHORT_ANSWER_CHAIN: list[tuple[str, Callable[..., Awaitable[dict]]]] = [
    (NODE_RETRIEVE_CONTEXT, retrieve_context),
    (NODE_SEMANTIC_SIMILARITY, calculate_semantic_similarity),
    (NODE_LLM_EVALUATION, llm_evaluation),
    (NODE_PARTIAL_CREDIT, calculate_partial_credit),
]

# Branch entry node -> the nodes it runs before TAIL_NODES
BRANCHES: dict[str, list[str]] = {
    **{name: [name] for name in EVAL_NODES},
    SHORT_ANSWER_CHAIN[0][0]: [name for name, _ in SHORT_ANSWER_CHAIN],
}

# Linear tail after the evaluation branch.
TAIL_NODES: list[tuple[str, Callable[..., Awaitable[dict]]]] = [
    (NODE_GENERATE_FEEDBACK, generate_feedback),
    (NODE_RAG_CITATION, rag_citation),
    (NODE_CALCULATE_CONFIDENCE, calculate_confidence),
    (NODE_SAVE_RESULT, save_result),
]


def _bind(fn: Callable[..., Awaitable[dict]], deps: EvaluationWorkflowDeps) -> NodeFn:
    return partial(fn, deps=deps)


def bind_nodes(deps: EvaluationWorkflowDeps) -> dict[str, NodeFn]:
    """All nodes by name with ``deps`` bound."""
    nodes = [*HEAD_NODES, *EVAL_NODES.items(), *SHORT_ANSWER_CHAIN, *TAIL_NODES]
    return {name: _bind(fn, deps) for name, fn in nodes}


def _after_get_question(state: EvaluationState) -> Optional[str]:
    """Next node after get_question, or None for END."""
    if state.get("error") or state.get("skipped"):
        return None
    return HEAD_NODES[1][0]


def _after_route(state: EvaluationState) -> Optional[str]:
    if state.get("error"):
        return None
    return state.get("route")


def build_evaluation_workflow(deps: EvaluationWorkflowDeps) -> Any:
    """Compile the LangGraph graph with the question type branch."""
    from langgraph.graph import END, StateGraph

    graph = StateGraph(EvaluationState)
    nodes = bind_nodes(deps)
    for name, fn in nodes.items():
        graph.add_node(name, fn)

    head = HEAD_NODES[0][0]
    router = HEAD_NODES[1][0]
    tail = [name for name, _ in TAIL_NODES]
    graph.set_entry_point(head)
    graph.add_conditional_edges(head, lambda s: _after_get_question(s) or END)
    graph.add_conditional_edges(router, lambda s: _after_route(s) or END)
    edges = [
        (name, next_name)
        for branch in BRANCHES.values()
        for name, next_name in zip(branch, [*branch[1:], tail[0]])
    ]
    edges += list(zip(tail, tail[1:]))
    for name, next_name in edges:
        graph.add_conditional_edges(
            name, lambda s, _next=next_name: END if s.get("error") else _next
        )
    graph.add_edge(tail[-1], END)
    return graph.compile().with_config(recursion_limit=4 * len(nodes) + 10)


async def run_evaluation(
    state: EvaluationState, deps: EvaluationWorkflowDeps
) -> EvaluationState:
    """Run the nodes with the graph's routing, without LangGraph."""
    nodes = bind_nodes(deps)
    current: EvaluationState = dict(state)  # type: ignore[assignment]

    async def step(name: str) -> None:
        current.update(await nodes[name](current))  # type: ignore[typeddict-item]

    await step(HEAD_NODES[0][0])
    nxt = _after_get_question(current)
    if nxt is None:
        return current
    await step(nxt)
    route = _after_route(current)
    if route is None:
        return current
    for name in [*BRANCHES[route], *(n for n, _ in TAIL_NODES)]:
        await step(name)
        if current.get("error"):
            break
    return current

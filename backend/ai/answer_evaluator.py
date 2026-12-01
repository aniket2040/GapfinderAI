"""Answer evaluation strategies.

Design: "5. Answer Evaluator Component", Evaluation Strategies.

Each question type has a strategy implementing ``IEvaluationStrategy``:

* ``MCQEvaluationStrategy``: exact match on the option key.
* ``TrueFalseEvaluationStrategy``: exact match on ``"true"``/``"false"``.
* ``ShortAnswerEvaluationStrategy``: semantic similarity to the model answer
  combined with an LLM grading against the key-point rubric.

Strategies return an ``EvaluationResult``. They do not write to the
database; the evaluation workflow and service (tasks 13.2-13.5) persist
results to ``Answer`` rows.

Score and correctness
---------------------
``score`` is in [0, 1]. ``is_correct`` means full credit (``score == 1.0``),
the same rule the attempt results use (``FULL_CREDIT_SCORE`` in
``backend.api.routes.quizzes``). ``passed`` is a softer flag: for objective
questions it equals ``is_correct``; for short answers it is
``score >= pass_threshold`` (default 0.7).

Objective questions (MCQ, true/false)
-------------------------------------
The stored answer is normally already normalized by
``answer_service.normalize_answer``. Strategies normalize again so raw
input (``"b)"``, ``"Yes"``) also works; input that cannot be read as an
option is graded incorrect. Score is 1.0 or 0.0, confidence is 1.0 and
the citations are the question's own citations (Req 4.3). Feedback names
the correct answer and repeats the question's explanation.

Short answers
-------------
1. A blank answer scores 0.0 without calling any model.
2. Context: ``rag_engine.retrieve(question text + student answer,
   user_id=question.user_id, topic_filter=[question.topic_id], top_k=3)``.
   A failure or a missing engine continues with no context.
3. Similarity: cosine similarity of the embeddings of the model answer and
   the student answer, negatives clamped to 0 (Req 4.4).
4. LLM grading with the rubric (``evaluation_prompts``). An unparseable
   reply or a provider error is retried ``max_retries`` times (default 1).
5. Final score::

       final = w_sim * similarity + w_llm * llm_score

   with ``w_sim = 0.3`` and ``w_llm = 0.7`` by default (rescaled to sum to 1).

The rubric score is the summed weight of the rubric key points the LLM
reported as present. It is not part of the final score; it checks the LLM's
own score for consistency and lowers confidence when they differ by more
than ``rubric_tolerance`` (default 0.25).

Confidence (Req 4.6) when both signals are available::

    agreement  = 1 - |similarity - llm_score|
    confidence = 0.4 + 0.4 * agreement + 0.2 * (context retrieved)
    confidence *= 0.8 if the rubric score disagrees with the LLM score

Fallbacks:

* Embedding failed, LLM worked: score = LLM score, method ``"llm_only"``,
  confidence 0.5 (0.4 without context), times 0.8 on rubric disagreement.
* LLM failed or not configured, embedding worked: score = similarity,
  method ``"similarity_only"``, confidence 0.3, generic feedback with the
  model answer.
* Both failed: ``EvaluationError`` with a user-safe message.

Citations of a short answer are the retrieved chunks the LLM cited (in its
``citations`` list or as ``[n]`` markers in the feedback). When it cited
none, the question's own citations are used, so incorrect and partial
answers always point at source material (Req 4.3, 4.5).

Strategies are looked up by question type in an
``EvaluationStrategyRegistry`` (Req 12.2).

Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 11.2.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence, Union

from backend.ai.prompts.evaluation_prompts import (
    PromptResponseError,
    ShortAnswerEvaluationReply,
    build_short_answer_evaluation_messages,
    parse_llm_json,
)
from backend.ai.prompts.question_prompts import normalize_option_text
from backend.ai.question_generator import citation_to_dict
from backend.ai.rag_engine import ChatModel, IRAGEngine, _message_text
from backend.ai.retrieval.citations import build_citations, extract_citations
from backend.ai.retrieval.types import RetrievedChunk
from backend.core.logging import get_logger
from backend.infrastructure.embeddings import IEmbeddingModel
from backend.models.quiz import Question, QuestionType

logger = get_logger(__name__)

__all__ = [
    "DEFAULT_EVALUATION_REGISTRY",
    "EvaluationDependencies",
    "EvaluationError",
    "EvaluationResult",
    "EvaluationStrategyRegistry",
    "IEvaluationStrategy",
    "LLMGrade",
    "MCQEvaluationStrategy",
    "METHOD_EMPTY_ANSWER",
    "METHOD_EXACT_MATCH",
    "METHOD_LLM_ONLY",
    "METHOD_SEMANTIC_LLM",
    "METHOD_SIMILARITY_ONLY",
    "ShortAnswerEvaluationConfig",
    "ShortAnswerEvaluationStrategy",
    "TrueFalseEvaluationStrategy",
    "combine_short_answer_result",
    "compute_similarity",
    "empty_short_answer_result",
    "get_evaluation_strategy",
    "grade_from_reply",
    "grade_with_llm",
    "key_points_for",
    "model_answer_for",
    "retrieve_context",
    "semantic_similarity",
]

METHOD_EXACT_MATCH = "exact_match"
METHOD_EMPTY_ANSWER = "empty_answer"
METHOD_SEMANTIC_LLM = "semantic_llm"
METHOD_LLM_ONLY = "llm_only"
METHOD_SIMILARITY_ONLY = "similarity_only"

FULL_CREDIT = 1.0
_EPS = 1e-9

MSG_EVALUATION_FAILED = "Could not evaluate this answer right now. Please try again."
MSG_NO_ANSWER = "No answer was given."
MSG_UNRECOGNIZED_OPTION = "Your answer did not match any of the options."
MSG_UNRECOGNIZED_TF = "Your answer was not recognised as true or false."
MSG_LIMITED_FEEDBACK = (
    "Your answer was compared with the model answer automatically, so detailed "
    "feedback is not available."
)

# Confidence heuristic constants (see module docstring).
CONF_BASE = 0.4
CONF_AGREEMENT_WEIGHT = 0.4
CONF_CONTEXT_WEIGHT = 0.2
CONF_LLM_ONLY = 0.5
CONF_LLM_ONLY_NO_CONTEXT = 0.4
CONF_SIMILARITY_ONLY = 0.3
CONF_RUBRIC_DISAGREEMENT_FACTOR = 0.8


class EvaluationError(Exception):
    """Evaluating an answer failed. The message is safe to show to users."""


# --------------------------------------------------------------------------- #
# Result
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class EvaluationResult:
    """Outcome of evaluating one answer.

    ``citations`` are JSON-safe dicts (``citation_to_dict`` form), ready for
    ``Answer.evaluation_citations``. ``partial_credit_details`` is ready for
    ``Answer.partial_credit_details``. ``reasoning`` explains how the score
    was reached (Req 11.2).
    """

    score: float
    is_correct: bool
    passed: bool
    feedback: str
    citations: list[dict[str, Any]]
    confidence: float
    evaluation_method: str
    reasoning: str = ""
    partial_credit_details: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Interface
# --------------------------------------------------------------------------- #


class IEvaluationStrategy(ABC):
    """Evaluates answers to questions of a single type."""

    question_type: QuestionType

    @abstractmethod
    async def evaluate(
        self,
        question: Question,
        student_answer: str,
        rag_engine: Optional[IRAGEngine] = None,
    ) -> EvaluationResult:
        """Evaluate ``student_answer`` against ``question``.

        Raises:
            EvaluationError: the answer could not be evaluated.
        """


# --------------------------------------------------------------------------- #
# Objective strategies
# --------------------------------------------------------------------------- #


def _question_citations(question: Question) -> list[dict[str, Any]]:
    return [dict(c) for c in (question.citations or []) if isinstance(c, dict)]


def _normalize_stored(question: Question, raw: str) -> Optional[str]:
    """Normalized answer, or None when it is not valid for the question."""
    # Imported here: answer_service depends on the services package, which
    # will depend on this module once the evaluation service exists.
    from backend.services.answer_service import AnswerFormatError, normalize_answer

    try:
        return normalize_answer(question, raw)
    except AnswerFormatError:
        return None


def _objective_result(
    *,
    correct: bool,
    feedback: str,
    reasoning: str,
    question: Question,
    details: dict[str, Any],
) -> EvaluationResult:
    score = FULL_CREDIT if correct else 0.0
    return EvaluationResult(
        score=score,
        is_correct=correct,
        passed=correct,
        feedback=feedback,
        citations=_question_citations(question),
        confidence=1.0,
        evaluation_method=METHOD_EXACT_MATCH,
        reasoning=reasoning,
        partial_credit_details=details,
        metadata={"evaluation_strategy": details.get("strategy", "")},
    )


def _join(*parts: Optional[str]) -> str:
    return " ".join(p.strip() for p in parts if p and p.strip())


class MCQEvaluationStrategy(IEvaluationStrategy):
    """Exact match on the option key: 1.0 if correct, 0.0 otherwise."""

    question_type = QuestionType.MULTIPLE_CHOICE

    async def evaluate(
        self,
        question: Question,
        student_answer: str,
        rag_engine: Optional[IRAGEngine] = None,
    ) -> EvaluationResult:
        options = {str(k): str(v) for k, v in (question.options or {}).items()}
        correct_key = (question.correct_answer or "").strip().upper()
        correct_text = options.get(correct_key, "")
        correct_label = f"{correct_key}: {correct_text}" if correct_text else correct_key

        selected = None
        if student_answer and student_answer.strip():
            selected = _normalize_stored(question, student_answer)
        is_correct = selected is not None and selected.strip().upper() == correct_key

        if is_correct:
            feedback = _join("Correct!", question.explanation)
            reasoning = f"Selected option {selected} matches the correct option {correct_key}."
        else:
            if not student_answer or not student_answer.strip():
                prefix = MSG_NO_ANSWER
            elif selected is None:
                prefix = MSG_UNRECOGNIZED_OPTION
            else:
                prefix = "Incorrect."
            feedback = _join(
                prefix, f"The correct answer is {correct_label}.", question.explanation
            )
            reasoning = (
                f"Selected option {selected} does not match the correct option {correct_key}."
                if selected is not None
                else f"No valid option was selected; the correct option is {correct_key}."
            )
        return _objective_result(
            correct=is_correct,
            feedback=feedback,
            reasoning=reasoning,
            question=question,
            details={
                "strategy": type(self).__name__,
                "selected_option": selected,
                "correct_option": correct_key,
            },
        )


class TrueFalseEvaluationStrategy(IEvaluationStrategy):
    """Exact match on ``"true"``/``"false"``: 1.0 if correct, 0.0 otherwise.

    For a false statement, the correction stored in
    ``question.metadata_["correction"]`` is added to the feedback.
    """

    question_type = QuestionType.TRUE_FALSE

    async def evaluate(
        self,
        question: Question,
        student_answer: str,
        rag_engine: Optional[IRAGEngine] = None,
    ) -> EvaluationResult:
        correct_value = (question.correct_answer or "").strip().lower()
        given = None
        if student_answer and student_answer.strip():
            given = _normalize_stored(question, student_answer)
        is_correct = given is not None and given == correct_value

        correction = (question.metadata_ or {}).get("correction")
        correction_text = (
            f"Correct statement: {correction.strip()}"
            if correct_value == "false" and isinstance(correction, str) and correction.strip()
            else None
        )
        if is_correct:
            feedback = _join(
                f"Correct! The statement is {correct_value}.",
                correction_text,
                question.explanation,
            )
            reasoning = f"Answered {given}, which matches the correct value {correct_value}."
        else:
            if not student_answer or not student_answer.strip():
                prefix = MSG_NO_ANSWER
            elif given is None:
                prefix = MSG_UNRECOGNIZED_TF
            else:
                prefix = "Incorrect."
            feedback = _join(
                prefix,
                f"The statement is {correct_value}.",
                correction_text,
                question.explanation,
            )
            reasoning = (
                f"Answered {given}, but the statement is {correct_value}."
                if given is not None
                else f"No valid true/false answer was given; the statement is {correct_value}."
            )
        return _objective_result(
            correct=is_correct,
            feedback=feedback,
            reasoning=reasoning,
            question=question,
            details={
                "strategy": type(self).__name__,
                "given_answer": given,
                "correct_answer": correct_value,
            },
        )


# --------------------------------------------------------------------------- #
# Short answer
# --------------------------------------------------------------------------- #


def semantic_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity of two vectors mapped to [0, 1] (negatives become 0)."""
    if len(a) != len(b):
        raise ValueError(f"vector sizes differ: {len(a)} and {len(b)}")
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    if norm == 0 or not math.isfinite(dot / norm):
        return 0.0
    return max(0.0, min(1.0, dot / norm))


@dataclass(frozen=True)
class ShortAnswerEvaluationConfig:
    """Tuning for ``ShortAnswerEvaluationStrategy``.

    The weights are rescaled to sum to 1.0.
    """

    similarity_weight: float = 0.3
    llm_weight: float = 0.7
    pass_threshold: float = 0.7
    top_k: int = 3
    max_retries: int = 1
    rubric_tolerance: float = 0.25

    def __post_init__(self) -> None:
        for name in ("similarity_weight", "llm_weight"):
            value = getattr(self, name)
            if not _is_number(value) or value < 0:
                raise ValueError(f"{name} must be a non-negative number")
        if self.similarity_weight + self.llm_weight <= 0:
            raise ValueError("similarity_weight and llm_weight must not both be 0")
        for name in ("pass_threshold", "rubric_tolerance"):
            value = getattr(self, name)
            if not _is_number(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if (
            isinstance(self.max_retries, bool)
            or not isinstance(self.max_retries, int)
            or self.max_retries < 0
        ):
            raise ValueError("max_retries must be a non-negative integer")

    @property
    def weights(self) -> tuple[float, float]:
        """``(similarity_weight, llm_weight)`` rescaled to sum to 1.0."""
        total = self.similarity_weight + self.llm_weight
        return self.similarity_weight / total, self.llm_weight / total


@dataclass(frozen=True)
class LLMGrade:
    """A parsed LLM grading reply with citations mapped to retrieved chunks.

    ``reply`` holds the key point identification (``key_points_present``,
    ``key_points_missing``, ``misconceptions``), the LLM score and feedback.
    """

    reply: ShortAnswerEvaluationReply
    feedback: str
    citations: list[dict[str, Any]]
    attempts: int
    invalid_citations: tuple[int, ...]


# Backwards-compatible private name
_LLMGrade = LLMGrade

SHORT_ANSWER_STRATEGY_NAME = "ShortAnswerEvaluationStrategy"


def model_answer_for(question: Question) -> str:
    """The reference answer of a short-answer question (model or correct answer)."""
    return (question.model_answer or question.correct_answer or "").strip()


def key_points_for(question: Question) -> list[dict[str, Any]]:
    """Rubric key points of ``question``, weights rescaled to sum to 1."""
    return _key_points(question)


def empty_short_answer_result(
    question: Question, strategy_name: str = SHORT_ANSWER_STRATEGY_NAME
) -> EvaluationResult:
    """Result for a blank short answer: 0.0 with no model calls."""
    model_answer = model_answer_for(question)
    key_points = _key_points(question)
    return EvaluationResult(
        score=0.0,
        is_correct=False,
        passed=False,
        feedback=_join(MSG_NO_ANSWER, f"Model answer: {model_answer}", question.explanation),
        citations=_question_citations(question),
        confidence=1.0,
        evaluation_method=METHOD_EMPTY_ANSWER,
        reasoning="The answer was blank, so it received no credit.",
        partial_credit_details={
            "strategy": strategy_name,
            "key_points_present": [],
            "key_points_missing": [kp["point"] for kp in key_points],
            "misconceptions": [],
            "similarity": None,
            "llm_score": None,
            "rubric_score": 0.0 if key_points else None,
        },
        metadata={"evaluation_strategy": strategy_name},
    )


async def retrieve_context(
    question: Question,
    answer: str,
    rag_engine: Optional[IRAGEngine],
    top_k: int,
) -> list[RetrievedChunk]:
    """Source chunks for grading, scoped to the question's owner and topic.

    A missing engine or a retrieval failure returns ``[]`` (grading
    continues without context).
    """
    if rag_engine is None:
        return []
    try:
        chunks = await rag_engine.retrieve(
            f"{question.question_text} {answer}",
            user_id=question.user_id,
            topic_filter=[question.topic_id] if question.topic_id else None,
            top_k=top_k,
        )
    except Exception:  # noqa: BLE001 - grading continues without context
        logger.warning(
            "Context retrieval for answer evaluation failed; continuing without it",
            exc_info=True,
        )
        return []
    return list(chunks or [])


async def compute_similarity(
    embedding_model: Optional[IEmbeddingModel], model_answer: str, answer: str
) -> Optional[float]:
    """Semantic similarity of the answer to the model answer, or None if unavailable."""
    if embedding_model is None or not model_answer:
        return None
    try:
        vectors = await embedding_model.embed_documents([model_answer, answer])
        return semantic_similarity(vectors[0], vectors[1])
    except Exception:  # noqa: BLE001 - provider errors vary
        logger.warning("Embedding for semantic similarity failed", exc_info=True)
        return None


async def grade_with_llm(
    llm: Optional[ChatModel],
    question: Question,
    model_answer: str,
    key_points: list[dict[str, Any]],
    answer: str,
    chunks: list[RetrievedChunk],
    max_retries: int,
) -> Optional[LLMGrade]:
    """Rubric grading with key point identification.

    An unparseable reply or provider error is retried ``max_retries`` times.
    Returns None when no LLM is configured or every attempt failed.
    """
    if llm is None:
        return None
    messages = build_short_answer_evaluation_messages(
        question_text=question.question_text,
        model_answer=model_answer,
        key_points=key_points,
        student_answer=answer,
        chunks=chunks,
    )
    attempts = max_retries + 1
    for attempt in range(1, attempts + 1):
        try:
            raw = _message_text(await llm.ainvoke(messages)).strip()
            reply = parse_llm_json(raw, ShortAnswerEvaluationReply)
        except PromptResponseError as exc:
            logger.warning(
                "Invalid evaluation reply (attempt %d/%d): %s", attempt, attempts, exc
            )
            continue
        except Exception:  # noqa: BLE001 - provider errors vary
            logger.warning(
                "Chat model call for evaluation failed (attempt %d/%d)",
                attempt,
                attempts,
                exc_info=True,
            )
            continue
        return grade_from_reply(reply, chunks, attempt)
    return None


def grade_from_reply(
    reply: ShortAnswerEvaluationReply, chunks: list[RetrievedChunk], attempt: int
) -> LLMGrade:
    """Map the reply's citation numbers and ``[n]`` markers to chunk citations."""
    n = len(chunks)
    extraction = extract_citations(reply.feedback, n)
    listed = list(reply.citations)
    markers = tuple(
        dict.fromkeys([m for m in listed if 1 <= m <= n] + list(extraction.valid_markers))
    )
    invalid = tuple(
        dict.fromkeys([m for m in listed if not 1 <= m <= n] + list(extraction.invalid_markers))
    )
    citations = [citation_to_dict(c) for c in build_citations(markers, chunks)]
    return LLMGrade(
        reply=reply,
        feedback=extraction.text or reply.feedback,
        citations=citations,
        attempts=attempt,
        invalid_citations=invalid,
    )


def combine_short_answer_result(
    question: Question,
    chunks: list[RetrievedChunk],
    similarity: Optional[float],
    grade: Optional[LLMGrade],
    config: Optional[ShortAnswerEvaluationConfig] = None,
    strategy_name: str = SHORT_ANSWER_STRATEGY_NAME,
) -> EvaluationResult:
    """Partial credit: rubric score, weighted final score, confidence, fallbacks.

    Raises:
        EvaluationError: neither similarity nor LLM grade is available.
    """
    config = config or ShortAnswerEvaluationConfig()
    if grade is None and similarity is None:
        raise EvaluationError(MSG_EVALUATION_FAILED)
    model_answer = model_answer_for(question)
    key_points = _key_points(question)

    rubric_score = (
        _rubric_score(key_points, grade.reply.key_points_present)
        if grade is not None and key_points
        else None
    )
    rubric_disagrees = (
        rubric_score is not None
        and grade is not None
        and abs(rubric_score - grade.reply.score) > config.rubric_tolerance
    )
    w_sim, w_llm = config.weights

    if grade is not None and similarity is not None:
        method = METHOD_SEMANTIC_LLM
        score = w_sim * similarity + w_llm * grade.reply.score
        agreement = 1.0 - abs(similarity - grade.reply.score)
        confidence = (
            CONF_BASE
            + CONF_AGREEMENT_WEIGHT * agreement
            + CONF_CONTEXT_WEIGHT * (1.0 if chunks else 0.0)
        )
    elif grade is not None:
        method = METHOD_LLM_ONLY
        score = grade.reply.score
        confidence = CONF_LLM_ONLY if chunks else CONF_LLM_ONLY_NO_CONTEXT
    else:
        assert similarity is not None
        method = METHOD_SIMILARITY_ONLY
        score = similarity
        confidence = CONF_SIMILARITY_ONLY
    if rubric_disagrees:
        confidence *= CONF_RUBRIC_DISAGREEMENT_FACTOR

    score = round(_clamp(score), 4)
    confidence = round(_clamp(confidence), 4)

    if grade is not None:
        feedback = grade.feedback
        citations = grade.citations or _question_citations(question)
        reasoning = grade.reply.reasoning or (
            f"LLM rubric score {grade.reply.score:.2f}"
            + (f", semantic similarity {similarity:.2f}" if similarity is not None else "")
            + "."
        )
    else:
        feedback = _join(MSG_LIMITED_FEEDBACK, f"Model answer: {model_answer}")
        citations = _question_citations(question)
        reasoning = (
            f"Detailed grading was unavailable; the score is the semantic "
            f"similarity ({similarity:.2f}) between your answer and the model answer."
        )

    details: dict[str, Any] = {
        "strategy": strategy_name,
        "key_points_present": list(grade.reply.key_points_present) if grade else [],
        "key_points_missing": (
            list(grade.reply.key_points_missing) if grade else [kp["point"] for kp in key_points]
        ),
        "misconceptions": list(grade.reply.misconceptions) if grade else [],
        "similarity": None if similarity is None else round(similarity, 4),
        "llm_score": None if grade is None else round(grade.reply.score, 4),
        "rubric_score": None if rubric_score is None else round(rubric_score, 4),
        "weights": {"similarity": round(w_sim, 4), "llm": round(w_llm, 4)},
        "context_retrieved": bool(chunks),
    }
    metadata: dict[str, Any] = {
        "evaluation_strategy": strategy_name,
        "retrieved_chunk_ids": [str(c.chunk_id) for c in chunks],
        "rubric_disagreement": rubric_disagrees,
    }
    if grade is not None:
        metadata["llm_attempts"] = grade.attempts
        if grade.invalid_citations:
            metadata["invalid_citations"] = list(grade.invalid_citations)

    return EvaluationResult(
        score=score,
        is_correct=score >= FULL_CREDIT - _EPS,
        passed=score >= config.pass_threshold - _EPS,
        feedback=feedback,
        citations=citations,
        confidence=confidence,
        evaluation_method=method,
        reasoning=reasoning,
        partial_credit_details=details,
        metadata=metadata,
    )


class ShortAnswerEvaluationStrategy(IEvaluationStrategy):
    """Semantic similarity plus rubric-based LLM grading (Req 4.2, 4.4).

    ``llm`` and ``embedding_model`` are optional so the strategy can still
    produce a result when one of them is not configured; see the module
    docstring for the fallbacks. ``evaluate`` composes the public step
    functions (``retrieve_context``, ``compute_similarity``,
    ``grade_with_llm``, ``combine_short_answer_result``), which the
    evaluation workflow also runs as separate nodes.
    """

    question_type = QuestionType.SHORT_ANSWER

    def __init__(
        self,
        llm: Optional[ChatModel] = None,
        embedding_model: Optional[IEmbeddingModel] = None,
        config: Optional[ShortAnswerEvaluationConfig] = None,
    ) -> None:
        self.llm = llm
        self.embedding_model = embedding_model
        self.config = config or ShortAnswerEvaluationConfig()

    async def evaluate(
        self,
        question: Question,
        student_answer: str,
        rag_engine: Optional[IRAGEngine] = None,
    ) -> EvaluationResult:
        name = type(self).__name__
        answer = (student_answer or "").strip()
        if not answer:
            return empty_short_answer_result(question, name)
        model_answer = model_answer_for(question)
        key_points = _key_points(question)

        chunks = await retrieve_context(question, answer, rag_engine, self.config.top_k)
        similarity = await compute_similarity(self.embedding_model, model_answer, answer)
        grade = await grade_with_llm(
            self.llm, question, model_answer, key_points, answer, chunks,
            self.config.max_retries,
        )
        return combine_short_answer_result(
            question, chunks, similarity, grade, self.config, name
        )


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class EvaluationDependencies:
    """What strategy factories may need. Objective strategies need nothing."""

    llm: Optional[ChatModel] = None
    embedding_model: Optional[IEmbeddingModel] = None
    short_answer_config: Optional[ShortAnswerEvaluationConfig] = None


EvaluationStrategyFactory = Callable[[EvaluationDependencies], IEvaluationStrategy]


def _type_key(question_type: Union[QuestionType, str]) -> str:
    key = getattr(question_type, "value", question_type)
    if not isinstance(key, str) or not key.strip():
        raise ValueError("question_type must be a non-empty string")
    return key.strip()


class EvaluationStrategyRegistry:
    """Maps question types to evaluation strategy factories (Req 12.2)."""

    def __init__(self) -> None:
        self._factories: dict[str, EvaluationStrategyFactory] = {}

    def register(
        self,
        question_type: Union[QuestionType, str],
        factory: EvaluationStrategyFactory,
        *,
        replace: bool = False,
    ) -> None:
        key = _type_key(question_type)
        if key in self._factories and not replace:
            raise ValueError(f"An evaluation strategy is already registered for {key!r}")
        self._factories[key] = factory

    def create(
        self,
        question_type: Union[QuestionType, str],
        deps: Optional[EvaluationDependencies] = None,
    ) -> IEvaluationStrategy:
        key = _type_key(question_type)
        factory = self._factories.get(key)
        if factory is None:
            raise ValueError(f"No evaluation strategy registered for {key!r}")
        return factory(deps or EvaluationDependencies())

    def supports(self, question_type: Union[QuestionType, str]) -> bool:
        return _type_key(question_type) in self._factories

    @property
    def question_types(self) -> tuple[str, ...]:
        return tuple(self._factories)


def _default_registry() -> EvaluationStrategyRegistry:
    registry = EvaluationStrategyRegistry()
    registry.register(QuestionType.MULTIPLE_CHOICE, lambda deps: MCQEvaluationStrategy())
    registry.register(QuestionType.TRUE_FALSE, lambda deps: TrueFalseEvaluationStrategy())
    registry.register(
        QuestionType.SHORT_ANSWER,
        lambda deps: ShortAnswerEvaluationStrategy(
            deps.llm, deps.embedding_model, deps.short_answer_config
        ),
    )
    return registry


DEFAULT_EVALUATION_REGISTRY = _default_registry()


def get_evaluation_strategy(
    question_type: Union[QuestionType, str],
    deps: Optional[EvaluationDependencies] = None,
    registry: Optional[EvaluationStrategyRegistry] = None,
) -> IEvaluationStrategy:
    """Strategy for ``question_type`` from ``registry`` (default: built-ins)."""
    return (registry or DEFAULT_EVALUATION_REGISTRY).create(question_type, deps)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _key_points(question: Question) -> list[dict[str, Any]]:
    """Rubric from ``question.metadata_["key_points"]``, weights rescaled to 1."""
    raw = (question.metadata_ or {}).get("key_points") or []
    points: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        point = item.get("point")
        weight = item.get("weight")
        if not isinstance(point, str) or not point.strip():
            continue
        if not _is_number(weight) or weight <= 0:
            weight = 1.0
        points.append({"point": point.strip(), "weight": float(weight)})
    total = sum(p["weight"] for p in points)
    for p in points:
        p["weight"] = p["weight"] / total
    return points


def _rubric_score(key_points: list[dict[str, Any]], present: Sequence[str]) -> float:
    """Summed weight of the rubric points reported present (text match)."""
    wanted = {normalize_option_text(p) for p in present}
    return _clamp(
        sum(kp["weight"] for kp in key_points if normalize_option_text(kp["point"]) in wanted)
    )


def _is_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )


def _clamp(value: float) -> float:
    if not _is_number(value):
        return 0.0
    return min(1.0, max(0.0, float(value)))

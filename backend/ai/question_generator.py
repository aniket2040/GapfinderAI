"""Question generation strategies for the quiz generator.

Design: "4. Quiz Generator Component", Question Generation Strategies.

Each question type has a strategy implementing ``IQuestionGenerationStrategy``:

* ``MCQGenerationStrategy``: four options A-D, one correct, three distinct
  distractors.
* ``ShortAnswerGenerationStrategy``: model answer plus a key-point rubric
  whose weights sum to 1.0, used later for partial credit.
* ``TrueFalseGenerationStrategy``: a statement from the material kept true
  or changed to be false, with a boolean answer.

A strategy sends the retrieved chunks, numbered ``[1]..[n]``, to the chat
model with the prompt for its type (``backend.ai.prompts.question_prompts``),
parses and validates the JSON reply, and maps the cited source numbers back
to chunk ids. Numbers outside ``1..n`` are dropped. A question without at
least one valid citation is rejected (Req 3.2).

An unparseable or invalid reply is retried ``max_retries`` times (default
1). A reply of ``{"insufficient_content": true}`` raises
``InsufficientContentError`` without retrying. Provider errors raise
``QuestionGenerationError`` with a message that is safe to show to users;
the cause is logged.

Strategies are looked up by question type in a ``QuestionStrategyRegistry``,
so new types can be added by registering a factory (Req 12.2).
``to_question_model`` converts a ``GeneratedQuestion`` into the ORM
``Question``.

The LangGraph quiz workflow and the quiz generator service build on this
module (tasks 11.2-11.4).

Requirements: 3.2, 3.3, 3.5, 3.6, 12.2.
"""

from __future__ import annotations

import math
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Generic, Mapping, Optional, Sequence, TypeVar, Union

from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from backend.ai.prompts.question_prompts import (
    InsufficientContentReply,
    MCQReply,
    PromptResponseError,
    ShortAnswerReply,
    TrueFalseReply,
    build_mcq_messages,
    build_short_answer_messages,
    build_true_false_messages,
    parse_llm_json,
)
from backend.ai.rag_engine import ChatModel, _message_text
from backend.ai.retrieval.citations import Citation, build_citations, extract_citations
from backend.ai.retrieval.types import RetrievedChunk
from backend.core.logging import get_logger
from backend.models.quiz import DifficultyLevel, Question, QuestionType

logger = get_logger(__name__)

IdLike = Union[str, uuid.UUID]

__all__ = [
    "DEFAULT_REGISTRY",
    "GeneratedQuestion",
    "IQuestionGenerationStrategy",
    "InsufficientContentError",
    "KeyPoint",
    "LLMQuestionStrategy",
    "MCQGenerationStrategy",
    "QuestionGenerationError",
    "QuestionStrategyRegistry",
    "QuizConfiguration",
    "ShortAnswerGenerationStrategy",
    "TrueFalseGenerationStrategy",
    "citation_to_dict",
    "get_question_strategy",
    "to_question_model",
]

MSG_GENERATION_FAILED = "Could not generate a question right now. Please try again."
MSG_INVALID_REPLY = (
    "Could not generate a valid question from your materials. Please try again."
)
MSG_INSUFFICIENT_CONTENT = (
    "Your materials do not contain enough information to generate this question."
)


class QuestionGenerationError(Exception):
    """Generating a question failed. The message is safe to show to users."""


class InsufficientContentError(QuestionGenerationError):
    """The content is empty or too thin to write a grounded question."""


# --------------------------------------------------------------------------- #
# Result types
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class KeyPoint:
    """One rubric item of a short-answer question; weights sum to 1.0."""

    point: str
    weight: float


@dataclass(frozen=True)
class GeneratedQuestion:
    """A validated question, not yet persisted.

    ``correct_answer`` is the option key (``"A"``-``"D"``) for multiple
    choice, the model answer for short answer and ``"true"``/``"false"``
    for true/false. ``citations`` are distinct, in the order the model
    listed them, and all point at the chunks the question was generated
    from.
    """

    question_type: QuestionType
    question_text: str
    correct_answer: str
    explanation: str
    difficulty: DifficultyLevel
    citations: tuple[Citation, ...]
    options: Optional[dict[str, str]] = None
    model_answer: Optional[str] = None
    key_points: tuple[KeyPoint, ...] = ()
    topic_id: Optional[uuid.UUID] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def source_chunk_ids(self) -> list[uuid.UUID]:
        """Distinct ids of the cited chunks, in citation order."""
        return list(dict.fromkeys(c.chunk_id for c in self.citations))


def citation_to_dict(citation: Citation) -> dict[str, Any]:
    """JSON-safe form of a citation, for ``Question.citations``."""
    return {
        "marker": citation.marker,
        "chunk_id": str(citation.chunk_id),
        "document_id": str(citation.document_id),
        "file_name": citation.file_name,
        "chunk_index": citation.chunk_index,
        "snippet": citation.snippet,
        "relevance_score": citation.relevance_score,
        "metadata": dict(citation.metadata),
    }


def to_question_model(
    generated: GeneratedQuestion,
    user_id: IdLike,
    topic_id: Optional[IdLike] = None,
) -> Question:
    """Build an unsaved ORM ``Question`` from ``generated``.

    ``topic_id`` defaults to ``generated.topic_id``; one of them is required
    because ``Question.topic_id`` is not nullable. The rubric of a
    short-answer question is stored in ``metadata_["key_points"]``.
    """
    topic = topic_id if topic_id is not None else generated.topic_id
    if topic is None:
        raise ValueError("topic_id is required to build a Question")
    metadata = dict(generated.metadata)
    if generated.key_points:
        metadata["key_points"] = [
            {"point": kp.point, "weight": kp.weight} for kp in generated.key_points
        ]
    return Question(
        user_id=_to_uuid(user_id, "user_id"),
        topic_id=_to_uuid(topic, "topic_id"),
        question_type=generated.question_type,
        difficulty=generated.difficulty,
        question_text=generated.question_text,
        options=dict(generated.options) if generated.options else None,
        correct_answer=generated.correct_answer,
        model_answer=generated.model_answer,
        explanation=generated.explanation,
        source_chunks=[str(cid) for cid in generated.source_chunk_ids],
        citations=[citation_to_dict(c) for c in generated.citations],
        metadata_=metadata,
    )


# --------------------------------------------------------------------------- #
# Strategy interface and shared LLM logic
# --------------------------------------------------------------------------- #


class IQuestionGenerationStrategy(ABC):
    """Generates one question of a single type from retrieved content."""

    question_type: QuestionType

    @abstractmethod
    async def generate(
        self,
        content: Sequence[RetrievedChunk],
        difficulty: DifficultyLevel,
        *,
        topic_id: Optional[IdLike] = None,
    ) -> GeneratedQuestion:
        """Generate a question grounded in ``content`` at ``difficulty``.

        Raises:
            InsufficientContentError: ``content`` is empty or the model says
                it cannot write a grounded question from it.
            QuestionGenerationError: the model call failed or no valid
                question was produced.
        """


_ReplyT = TypeVar("_ReplyT", bound=BaseModel)


class LLMQuestionStrategy(IQuestionGenerationStrategy, Generic[_ReplyT]):
    """Base class for strategies that prompt a chat model for JSON.

    Subclasses set ``question_type`` and ``reply_schema`` and implement
    ``build_messages`` and ``build_question``.
    """

    reply_schema: type[_ReplyT]

    def __init__(self, llm: ChatModel, *, max_retries: int = 1) -> None:
        if isinstance(max_retries, bool) or not isinstance(max_retries, int):
            raise ValueError("max_retries must be an integer")
        if max_retries < 0:
            raise ValueError("max_retries must not be negative")
        self.llm = llm
        self.max_retries = max_retries

    @abstractmethod
    def build_messages(
        self, chunks: Sequence[RetrievedChunk], difficulty: DifficultyLevel
    ) -> list[BaseMessage]:
        """Prompt messages for this question type."""

    @abstractmethod
    def build_question(
        self,
        reply: _ReplyT,
        *,
        explanation: str,
        citations: tuple[Citation, ...],
        difficulty: DifficultyLevel,
        topic_id: Optional[uuid.UUID],
        metadata: dict[str, Any],
    ) -> GeneratedQuestion:
        """Turn a validated reply into a ``GeneratedQuestion``."""

    async def generate(
        self,
        content: Sequence[RetrievedChunk],
        difficulty: DifficultyLevel,
        *,
        topic_id: Optional[IdLike] = None,
    ) -> GeneratedQuestion:
        chunks = list(content or [])
        difficulty = _to_difficulty(difficulty)
        topic = _to_uuid(topic_id, "topic_id") if topic_id is not None else None
        if not chunks:
            raise InsufficientContentError(MSG_INSUFFICIENT_CONTENT)

        messages = self.build_messages(chunks, difficulty)
        attempts = self.max_retries + 1
        for attempt in range(1, attempts + 1):
            raw = await self._invoke(messages)
            try:
                return self._parse(raw, chunks, difficulty, topic, attempt)
            except PromptResponseError as exc:
                logger.warning(
                    "Invalid %s question reply (attempt %d/%d): %s",
                    self.question_type.value,
                    attempt,
                    attempts,
                    exc,
                )
        raise QuestionGenerationError(MSG_INVALID_REPLY)

    async def _invoke(self, messages: list[BaseMessage]) -> str:
        try:
            reply = await self.llm.ainvoke(messages)
        except Exception as exc:  # noqa: BLE001 - provider errors vary
            logger.error(
                "Chat model call failed for %s question: %s",
                self.question_type.value,
                exc,
                exc_info=True,
            )
            raise QuestionGenerationError(MSG_GENERATION_FAILED) from exc
        return _message_text(reply).strip()

    def _parse(
        self,
        raw: str,
        chunks: list[RetrievedChunk],
        difficulty: DifficultyLevel,
        topic_id: Optional[uuid.UUID],
        attempt: int,
    ) -> GeneratedQuestion:
        """Validate one reply. Raises ``PromptResponseError`` to trigger a retry."""
        if not raw:
            raise PromptResponseError("empty reply")
        try:
            signal = parse_llm_json(raw, InsufficientContentReply)
        except PromptResponseError:
            signal = None
        if signal is not None and signal.insufficient_content:
            logger.info(
                "Model reported insufficient content for a %s question",
                self.question_type.value,
            )
            raise InsufficientContentError(MSG_INSUFFICIENT_CONTENT)

        reply = parse_llm_json(raw, self.reply_schema)
        n = len(chunks)
        listed: list[int] = list(getattr(reply, "citations"))
        explanation_markers = extract_citations(getattr(reply, "explanation"), n)
        valid = [m for m in listed if 1 <= m <= n]
        valid.extend(explanation_markers.valid_markers)
        markers = tuple(dict.fromkeys(valid))
        invalid = tuple(
            dict.fromkeys(
                [m for m in listed if not 1 <= m <= n]
                + list(explanation_markers.invalid_markers)
            )
        )
        if invalid:
            logger.warning(
                "Dropped invalid citation numbers %s (valid range 1..%d)",
                list(invalid),
                n,
            )
        if not markers:
            raise PromptResponseError("question has no valid citation")

        metadata: dict[str, Any] = {
            "generation_strategy": type(self).__name__,
            "attempts": attempt,
        }
        if invalid:
            metadata["invalid_citations"] = list(invalid)
        return self.build_question(
            reply,
            explanation=explanation_markers.text,
            citations=build_citations(markers, chunks),
            difficulty=difficulty,
            topic_id=topic_id,
            metadata=metadata,
        )


# --------------------------------------------------------------------------- #
# Concrete strategies
# --------------------------------------------------------------------------- #


class MCQGenerationStrategy(LLMQuestionStrategy[MCQReply]):
    """Multiple choice: concept, stem, correct option and three distractors.

    ``MCQReply`` checks that there are exactly four options A-D, that they
    are distinct ignoring case and whitespace (so every distractor differs
    from the correct answer and from each other) and that the answer is one
    of the keys.
    """

    question_type = QuestionType.MULTIPLE_CHOICE
    reply_schema = MCQReply

    def build_messages(
        self, chunks: Sequence[RetrievedChunk], difficulty: DifficultyLevel
    ) -> list[BaseMessage]:
        return build_mcq_messages(chunks, difficulty)

    def build_question(
        self,
        reply: MCQReply,
        *,
        explanation: str,
        citations: tuple[Citation, ...],
        difficulty: DifficultyLevel,
        topic_id: Optional[uuid.UUID],
        metadata: dict[str, Any],
    ) -> GeneratedQuestion:
        return GeneratedQuestion(
            question_type=self.question_type,
            question_text=reply.question_text,
            options=dict(reply.options),
            correct_answer=reply.correct_answer,
            explanation=explanation,
            difficulty=difficulty,
            citations=citations,
            topic_id=topic_id,
            metadata=metadata,
        )


class ShortAnswerGenerationStrategy(LLMQuestionStrategy[ShortAnswerReply]):
    """Short answer: question, model answer and a weighted key-point rubric.

    ``correct_answer`` and ``model_answer`` both hold the model answer.
    Rubric weights are normalised to sum to 1.0.
    """

    question_type = QuestionType.SHORT_ANSWER
    reply_schema = ShortAnswerReply

    def build_messages(
        self, chunks: Sequence[RetrievedChunk], difficulty: DifficultyLevel
    ) -> list[BaseMessage]:
        return build_short_answer_messages(chunks, difficulty)

    def build_question(
        self,
        reply: ShortAnswerReply,
        *,
        explanation: str,
        citations: tuple[Citation, ...],
        difficulty: DifficultyLevel,
        topic_id: Optional[uuid.UUID],
        metadata: dict[str, Any],
    ) -> GeneratedQuestion:
        return GeneratedQuestion(
            question_type=self.question_type,
            question_text=reply.question_text,
            correct_answer=reply.model_answer,
            model_answer=reply.model_answer,
            key_points=tuple(
                KeyPoint(point=kp.point, weight=kp.weight) for kp in reply.key_points
            ),
            explanation=explanation,
            difficulty=difficulty,
            citations=citations,
            topic_id=topic_id,
            metadata=metadata,
        )


class TrueFalseGenerationStrategy(LLMQuestionStrategy[TrueFalseReply]):
    """True/false: a statement from the sources, kept true or made false.

    ``correct_answer`` is ``"true"`` or ``"false"``. For a false statement
    the corrected version, when given, is in ``metadata["correction"]``.
    """

    question_type = QuestionType.TRUE_FALSE
    reply_schema = TrueFalseReply

    def build_messages(
        self, chunks: Sequence[RetrievedChunk], difficulty: DifficultyLevel
    ) -> list[BaseMessage]:
        return build_true_false_messages(chunks, difficulty)

    def build_question(
        self,
        reply: TrueFalseReply,
        *,
        explanation: str,
        citations: tuple[Citation, ...],
        difficulty: DifficultyLevel,
        topic_id: Optional[uuid.UUID],
        metadata: dict[str, Any],
    ) -> GeneratedQuestion:
        if not reply.correct_answer and reply.correction:
            metadata = {**metadata, "correction": reply.correction}
        return GeneratedQuestion(
            question_type=self.question_type,
            question_text=reply.statement,
            correct_answer="true" if reply.correct_answer else "false",
            explanation=explanation,
            difficulty=difficulty,
            citations=citations,
            topic_id=topic_id,
            metadata=metadata,
        )


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #

StrategyFactory = Callable[[ChatModel], IQuestionGenerationStrategy]


def _type_key(question_type: Union[QuestionType, str]) -> str:
    key = getattr(question_type, "value", question_type)
    if not isinstance(key, str) or not key.strip():
        raise ValueError("question_type must be a non-empty string")
    return key.strip()


class QuestionStrategyRegistry:
    """Maps question types to strategy factories (Req 12.2).

    Keys are question type values (``"multiple_choice"``, ...). A
    ``QuestionType`` or its string value can be used to look up a strategy.
    """

    def __init__(self) -> None:
        self._factories: dict[str, StrategyFactory] = {}

    def register(
        self,
        question_type: Union[QuestionType, str],
        factory: StrategyFactory,
        *,
        replace: bool = False,
    ) -> None:
        key = _type_key(question_type)
        if key in self._factories and not replace:
            raise ValueError(f"A strategy is already registered for {key!r}")
        self._factories[key] = factory

    def create(
        self, question_type: Union[QuestionType, str], llm: ChatModel
    ) -> IQuestionGenerationStrategy:
        key = _type_key(question_type)
        factory = self._factories.get(key)
        if factory is None:
            raise ValueError(f"No question strategy registered for {key!r}")
        return factory(llm)

    def supports(self, question_type: Union[QuestionType, str]) -> bool:
        return _type_key(question_type) in self._factories

    @property
    def question_types(self) -> tuple[str, ...]:
        return tuple(self._factories)


def _default_registry() -> QuestionStrategyRegistry:
    registry = QuestionStrategyRegistry()
    registry.register(QuestionType.MULTIPLE_CHOICE, MCQGenerationStrategy)
    registry.register(QuestionType.SHORT_ANSWER, ShortAnswerGenerationStrategy)
    registry.register(QuestionType.TRUE_FALSE, TrueFalseGenerationStrategy)
    return registry


DEFAULT_REGISTRY = _default_registry()


def get_question_strategy(
    question_type: Union[QuestionType, str],
    llm: ChatModel,
    registry: Optional[QuestionStrategyRegistry] = None,
) -> IQuestionGenerationStrategy:
    """Strategy for ``question_type`` from ``registry`` (default: built-ins)."""
    return (registry or DEFAULT_REGISTRY).create(question_type, llm)


# --------------------------------------------------------------------------- #
# Quiz configuration
# --------------------------------------------------------------------------- #

_DISTRIBUTION_TOLERANCE = 1e-6


@dataclass
class QuizConfiguration:
    """Parameters for generating a quiz (design: "Quiz Configuration").

    Distribution values are fractions that must add up to 1.0.
    """

    topic_ids: list[str]
    question_count: int
    difficulty_distribution: dict[DifficultyLevel, float] = field(
        default_factory=lambda: {DifficultyLevel.MEDIUM: 1.0}
    )
    question_type_distribution: dict[QuestionType, float] = field(
        default_factory=lambda: {
            QuestionType.MULTIPLE_CHOICE: 0.6,
            QuestionType.SHORT_ANSWER: 0.3,
            QuestionType.TRUE_FALSE: 0.1,
        }
    )
    proportional_coverage: bool = True
    exclude_seen_questions: bool = True

    def __post_init__(self) -> None:
        if not self.topic_ids:
            raise ValueError("topic_ids must not be empty")
        if (
            isinstance(self.question_count, bool)
            or not isinstance(self.question_count, int)
            or self.question_count < 1
        ):
            raise ValueError("question_count must be a positive integer")
        self.difficulty_distribution = _validate_distribution(
            self.difficulty_distribution, DifficultyLevel, "difficulty_distribution"
        )
        self.question_type_distribution = _validate_distribution(
            self.question_type_distribution, QuestionType, "question_type_distribution"
        )


_EnumT = TypeVar("_EnumT", DifficultyLevel, QuestionType)


def _validate_distribution(
    distribution: Mapping[Any, float], enum_cls: type[_EnumT], name: str
) -> dict[_EnumT, float]:
    if not distribution:
        raise ValueError(f"{name} must not be empty")
    result: dict[_EnumT, float] = {}
    for key, value in distribution.items():
        try:
            member = enum_cls(key)
        except ValueError as exc:
            raise ValueError(f"{name} has an unknown key {key!r}") from exc
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"{name} values must be non-negative numbers")
        result[member] = float(value)
    if abs(sum(result.values()) - 1.0) > _DISTRIBUTION_TOLERANCE:
        raise ValueError(f"{name} values must add up to 1.0")
    return result


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _to_difficulty(value: Union[DifficultyLevel, str]) -> DifficultyLevel:
    try:
        return DifficultyLevel(value)
    except ValueError as exc:
        raise ValueError(f"difficulty must be easy, medium or hard, got {value!r}") from exc


def _to_uuid(value: IdLike, name: str) -> uuid.UUID:
    if isinstance(value, uuid.UUID):
        return value
    if isinstance(value, str):
        try:
            return uuid.UUID(value)
        except ValueError:
            pass
    raise ValueError(f"{name} must be a UUID, got {value!r}")

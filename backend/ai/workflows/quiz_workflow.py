"""Quiz generation workflow (design: "4. Quiz Generator Component",
"LangGraph Workflow: Quiz Generation").

This module holds the planning half of the graph. It turns a quiz request
into a list of question slots, each with the content to generate it from:

1. ``parse_config``: validate the request into a ``QuizConfiguration``,
   normalise and de-duplicate the topic ids, and check that every topic
   belongs to the user.
2. ``select_topics``: load the topics with their importance and the number
   of content chunks mapped to them. Topics without mapped content are
   skipped with a warning; it is an error only when none remain.
3. ``distribute_questions``: split ``question_count`` across the topics
   (proportional to importance when ``proportional_coverage`` is set,
   otherwise evenly; every topic gets at least one question when the count
   allows), then give each slot a difficulty and a question type so the
   totals match the configured distributions exactly. Largest-remainder
   rounding is used throughout and the result is deterministic.
4. ``retrieve_content``: for each topic, query the RAG engine with the topic
   path and description, restricted to that topic (Req 3.1). Slots of
   topics with no retrieved content are marked unfillable.
5. ``analyze_content_for_questions``: choose the chunks each slot will be
   generated from. This step is deterministic rather than an LLM call:
   chunks shorter than ``min_chunk_chars`` are dropped (unless nothing else
   is left), the rest are ranked by retrieval score, and slots of the same
   topic take rotating windows of that ranking so they use different chunks
   when there are enough. It avoids one LLM call per slot; the generation
   strategies already refuse content that is too thin
   (``InsufficientContentError``).

The generation half follows the design's CheckType -> GenMCQ / GenShort /
GenTF -> ValidateQ -> ExtractCitations -> SaveQuestion diagram:

6. ``generate_mcq``, ``generate_short``, ``generate_tf``: each node handles
   all fillable slots of its question type and does nothing when there are
   none. The design's per-slot "CheckType" branch is realised as this fixed
   sequence of per-type nodes, which keeps the graph linear and makes
   ``run_quiz_generation`` trivially equivalent to the compiled graph.
   Within a node, slots are generated concurrently, bounded by
   ``generation_concurrency`` (an ``asyncio.Semaphore``). Generation never
   touches the database session. A slot whose strategy raises
   ``InsufficientContentError`` or ``QuestionGenerationError`` goes to
   ``failed_slots``; that is not fatal by itself.
7. ``validate_question``: quality checks beyond the reply schema
   (``check_question_quality``): type and difficulty match the slot, text
   length bounds, every citation points at a chunk of the slot's content
   (grounding, Req 3.5), no answer leakage in the stem, no "all/none of the
   above" options, and no duplicate stems within the quiz. Rejected
   questions move to ``failed_slots``. It is an error when no question
   is left.
8. ``extract_citations``: per-question citation dicts and the cited chunk
   and document ids (Req 3.2, 11.1). A question without a citation is
   rejected.
9. ``save_question``: adds the ``Question`` rows in slot order and flushes.
   With ``exclude_seen_questions`` a question whose normalised stem equals
   an existing question of the same user and topic is skipped and recorded.

10. ``assemble_quiz``: adds the ``Quiz`` row with the JSON-safe
    configuration, the saved question ids in slot order and a generation
    report in ``metadata`` (requested and generated counts, failed and
    unfillable slots, skipped topics, cited documents), then flushes and
    writes ``quiz_id``. With ``skip_quiz_assembly`` it does nothing; single
    question generation uses that.

After ``validate_question`` and ``extract_citations``,
``generated_questions`` only holds the questions that passed. A quiz with
fewer questions than requested is not an error: the gaps are listed in the
report and in ``warnings``.

Conventions follow ``topic_mapping_workflow``: nodes take the state and
return a partial update, dependencies are bound with ``functools.partial``,
a node that sets the user-safe ``error`` routes the graph to END, and
``run_quiz_generation`` runs the same nodes without LangGraph. The workflow
never commits: ``save_question`` only flushes and the caller owns the
transaction.

Requirements: 3.1 (RAG retrieval), 3.2 (citations), 3.3 (question types),
3.4 (proportional topic coverage), 3.5 (grounding), 3.6 (difficulty),
10.1 (LangGraph orchestration), 11.1 (source transparency).
"""

from __future__ import annotations

import asyncio
import re
import uuid
from dataclasses import dataclass, field
from fractions import Fraction
from functools import partial
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence, TypedDict, Union

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.ai.question_generator import (
    DEFAULT_REGISTRY,
    GeneratedQuestion,
    InsufficientContentError,
    QuestionGenerationError,
    QuestionStrategyRegistry,
    QuizConfiguration,
    citation_to_dict,
    to_question_model,
)
from backend.ai.rag_engine import ChatModel, IRAGEngine
from backend.ai.retrieval.types import RetrievedChunk
from backend.core.logging import get_logger
from backend.models.document import ContentChunk
from backend.models.quiz import DifficultyLevel, Question, QuestionType, Quiz
from backend.models.topic import Topic, TopicContentMapping

logger = get_logger(__name__)

IdLike = Union[str, uuid.UUID]

# Reasons a slot cannot be filled
REASON_NO_CONTENT = "no_content"
REASON_RETRIEVAL_FAILED = "retrieval_failed"

MSG_INVALID_CONFIG = "Invalid quiz configuration."
MSG_TOPICS_NOT_FOUND = "One or more selected topics were not found."
MSG_NO_TOPIC_CONTENT = (
    "None of the selected topics have study material mapped to them yet."
)
MSG_NO_CONTENT = (
    "Not enough content was found in your materials to generate questions "
    "for the selected topics."
)

# Reasons a slot fails after planning (FailedSlot.reason)
REASON_INSUFFICIENT_CONTENT = "insufficient_content"
REASON_GENERATION_FAILED = "generation_failed"
REASON_UNSUPPORTED_TYPE = "unsupported_type"
REASON_TYPE_MISMATCH = "type_mismatch"
REASON_DIFFICULTY_MISMATCH = "difficulty_mismatch"
REASON_TEXT_TOO_SHORT = "text_too_short"
REASON_TEXT_TOO_LONG = "text_too_long"
REASON_NO_CITATION = "no_citation"
REASON_UNGROUNDED_CITATION = "ungrounded_citation"
REASON_ANSWER_LEAK = "answer_leak"
REASON_TRIVIAL_OPTION = "trivial_option"
REASON_INVALID_OPTIONS = "invalid_options"
REASON_DUPLICATE = "duplicate"
REASON_SEEN_BEFORE = "seen_before"

STAGE_GENERATION = "generation"
STAGE_VALIDATION = "validation"
STAGE_CITATIONS = "citations"
STAGE_SAVE = "save"

MSG_GENERATION_UNAVAILABLE = "Question generation is not available right now."
MSG_GENERATION_FAILED = "Could not generate a question right now. Please try again."
MSG_UNSUPPORTED_TYPE = "This question type is not supported."
MSG_QUALITY_REJECTED = (
    "A generated question did not pass quality checks and was left out."
)
MSG_DUPLICATE = "A generated question repeated another question and was left out."
MSG_SEEN_BEFORE = "A generated question was one you have already seen and was left out."
MSG_NO_QUESTIONS = (
    "No questions could be generated from your materials for the selected "
    "topics. Please try again."
)
MSG_ALL_SEEN = (
    "All generated questions were ones you have already seen. Try other "
    "topics or allow repeated questions."
)


# --------------------------------------------------------------------------- #
# Configuration, dependencies and state
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class QuizWorkflowConfig:
    """Limits and retrieval settings of the workflow."""

    # Upper bound on question_count accepted from a request
    max_question_count: int = 100
    # Chunks given to the generator for one question
    chunks_per_question: int = 3
    # Bounds on top_k for one topic's retrieval call
    min_top_k: int = 5
    max_top_k: int = 30
    # Chunks shorter than this (stripped) are only used if nothing else is left
    min_chunk_chars: int = 80
    # Concurrent LLM calls within one generation node
    generation_concurrency: int = 3
    # Bounds on the stripped question text (stem or statement)
    min_question_chars: int = 10
    max_question_chars: int = 1000

    def __post_init__(self) -> None:
        if self.generation_concurrency < 1:
            raise ValueError("generation_concurrency must be at least 1")
        if self.min_question_chars < 1 or self.max_question_chars < self.min_question_chars:
            raise ValueError("need 1 <= min_question_chars <= max_question_chars")
        if self.max_question_count < 1:
            raise ValueError("max_question_count must be at least 1")
        if self.chunks_per_question < 1:
            raise ValueError("chunks_per_question must be at least 1")
        if self.min_top_k < 1 or self.max_top_k < self.min_top_k:
            raise ValueError("need 1 <= min_top_k <= max_top_k")
        if self.min_chunk_chars < 0:
            raise ValueError("min_chunk_chars must not be negative")


@dataclass
class QuizWorkflowDeps:
    """Injected dependencies of the workflow nodes.

    ``llm`` is required once there are slots to generate; without it the
    generation nodes set a user-safe error. ``strategies`` defaults to the
    built-in registry.
    """

    session: AsyncSession
    rag_engine: IRAGEngine
    config: QuizWorkflowConfig = field(default_factory=QuizWorkflowConfig)
    llm: Optional[ChatModel] = None
    strategies: Optional[QuestionStrategyRegistry] = None


@dataclass(frozen=True)
class QuizTopic:
    """A selected topic with what the planning nodes need."""

    id: uuid.UUID
    name: str
    importance: float
    chunk_count: int
    full_path: Optional[str] = None
    description: Optional[str] = None

    def query_text(self) -> str:
        """Retrieval query for the topic: its path (or name) and description."""
        text = self.full_path or self.name
        if self.description:
            text = f"{text}: {self.description}"
        return text


@dataclass(frozen=True)
class SkippedTopic:
    """A requested topic that gets no questions, with the reason."""

    topic_id: uuid.UUID
    reason: str


@dataclass(frozen=True)
class QuestionSlot:
    """One question to generate. ``index`` is its position in the quiz."""

    index: int
    topic_id: uuid.UUID
    difficulty: DifficultyLevel
    question_type: QuestionType


@dataclass(frozen=True)
class UnfillableSlot:
    """A slot that has no content to generate from."""

    index: int
    topic_id: uuid.UUID
    reason: str


@dataclass(frozen=True)
class FailedSlot:
    """A slot that had content but produced no usable question.

    ``reason`` is one of the ``REASON_*`` constants, ``stage`` the step that
    rejected it and ``message`` a text that is safe to show to users.
    """

    index: int
    topic_id: uuid.UUID
    reason: str
    message: str
    stage: str


@dataclass(frozen=True)
class QuestionSources:
    """Distinct cited chunk and document ids of one question, in citation order."""

    chunk_ids: tuple[uuid.UUID, ...]
    document_ids: tuple[uuid.UUID, ...]


class QuizGenerationState(TypedDict, total=False):
    # Inputs
    user_id: IdLike
    # A QuizConfiguration or a mapping of its fields. Not named ``config``:
    # LangGraph reserves that key for the run configuration.
    # ``request`` and ``quiz_config`` are annotated ``Any`` on purpose: when
    # LangGraph builds its pydantic (v1) input schema from these annotations
    # it turns a referenced stdlib dataclass into a pydantic dataclass in
    # place, which makes ``QuizConfiguration(...)`` ignore unknown keys.
    request: Any  # Union[QuizConfiguration, Mapping[str, Any]]
    # parse_config
    quiz_config: Any  # QuizConfiguration
    topic_ids: list[uuid.UUID]
    # select_topics
    topics: list[QuizTopic]
    skipped_topics: list[SkippedTopic]
    # distribute_questions
    slots: list[QuestionSlot]
    # retrieve_content: retrieved chunks per topic, best first
    topic_chunks: dict[uuid.UUID, list[RetrievedChunk]]
    # analyze_content_for_questions: chunks to generate each slot from,
    # keyed by slot index
    slot_content: dict[int, list[RetrievedChunk]]
    unfillable_slots: list[UnfillableSlot]
    # Non-fatal notes for the caller (skipped topics, unfillable slots)
    warnings: list[str]
    # generate_*: questions by slot index. validate_question and
    # extract_citations drop the rejected ones.
    generated_questions: dict[int, GeneratedQuestion]
    # Slots with content that produced no usable question, sorted by index
    failed_slots: list[FailedSlot]
    # extract_citations: citation dicts and cited sources by slot index, and
    # the distinct cited documents of the whole quiz
    question_citations: dict[int, list[dict[str, Any]]]
    question_sources: dict[int, QuestionSources]
    source_document_ids: list[uuid.UUID]
    # save_question: ids of the flushed Question rows, in slot order
    saved_question_ids: list[uuid.UUID]
    # Optional inputs of assemble_quiz: skip it (single-question generation)
    # and a title to use instead of the generated one
    skip_quiz_assembly: bool
    quiz_title: Optional[str]
    # assemble_quiz: id of the flushed Quiz row
    quiz_id: uuid.UUID
    error: Optional[str]


NodeFn = Callable[[QuizGenerationState], Awaitable[dict[str, Any]]]


# --------------------------------------------------------------------------- #
# Pure allocation helpers
# --------------------------------------------------------------------------- #


def largest_remainder(weights: Sequence[float], total: int) -> list[int]:
    """Split ``total`` into integers proportional to ``weights``.

    Each share gets the floor of its quota and the leftover units go to the
    largest fractional parts; ties go to the earlier index. The result sums
    to ``total``. When all weights are zero the split is even.
    """
    if total < 0:
        raise ValueError("total must not be negative")
    if any(w < 0 for w in weights):
        raise ValueError("weights must not be negative")
    if not weights:
        if total:
            raise ValueError("cannot split a positive total over no weights")
        return []
    exact = [Fraction(w) for w in weights]
    weight_sum = sum(exact)
    if weight_sum == 0:
        exact = [Fraction(1)] * len(weights)
        weight_sum = Fraction(len(weights))
    quotas = [w * total / weight_sum for w in exact]
    counts = [int(q) for q in quotas]  # floor, quotas are non-negative
    leftover = total - sum(counts)
    order = sorted(range(len(quotas)), key=lambda i: (-(quotas[i] - counts[i]), i))
    for i in order[:leftover]:
        counts[i] += 1
    return counts


def allocate_topic_counts(weights: Sequence[float], total: int) -> list[int]:
    """Questions per topic: proportional to ``weights``, at least one each.

    * ``total >= len(weights)``: largest-remainder split, then every topic
      left at zero takes one question from the topic holding the most
      (ties: lower weight, then later index).
    * ``total < len(weights)``: the ``total`` heaviest topics get one
      question each (ties: earlier index).
    """
    n = len(weights)
    if total < n:
        chosen = sorted(range(n), key=lambda i: (-weights[i], i))[:total]
        return [1 if i in chosen else 0 for i in range(n)]
    counts = largest_remainder(weights, total)
    zeros = sorted((i for i in range(n) if counts[i] == 0), key=lambda i: (-weights[i], i))
    for i in zeros:
        donor = max(range(n), key=lambda j: (counts[j], -weights[j], j))
        counts[donor] -= 1
        counts[i] = 1
    return counts


def interleave(counts: Sequence[int]) -> list[int]:
    """Sequence of label indices with label ``i`` appearing ``counts[i]`` times,
    spread as evenly as possible (``[2, 1]`` gives ``[0, 1, 0]``)."""
    positions = [
        (Fraction(2 * j + 1, 2 * c), i)
        for i, c in enumerate(counts)
        for j in range(c)
    ]
    return [i for _pos, i in sorted(positions)]


def _ordered(distribution: Mapping[Any, float], enum_cls: type) -> list[tuple[Any, float]]:
    """Distribution items in enum definition order, so input order does not matter."""
    return [(m, float(distribution[m])) for m in enum_cls if m in distribution]


def plan_question_slots(
    topic_ids: Sequence[uuid.UUID],
    topic_weights: Sequence[float],
    question_count: int,
    difficulty_distribution: Mapping[DifficultyLevel, float],
    question_type_distribution: Mapping[QuestionType, float],
) -> list[QuestionSlot]:
    """Allocate ``question_count`` slots to topics, difficulties and types.

    Slots are grouped by topic in the order of ``topic_ids``. Difficulty and
    type counts are largest-remainder splits of ``question_count``, so they
    match the distributions exactly as integers; each is spread evenly over
    the slot sequence so every topic gets a mix.
    """
    if len(topic_ids) != len(topic_weights):
        raise ValueError("topic_ids and topic_weights differ in length")
    per_topic = allocate_topic_counts(topic_weights, question_count)

    difficulties = _ordered(difficulty_distribution, DifficultyLevel)
    types = _ordered(question_type_distribution, QuestionType)
    difficulty_seq = interleave(
        largest_remainder([w for _, w in difficulties], question_count)
    )
    type_seq = interleave(largest_remainder([w for _, w in types], question_count))

    slots: list[QuestionSlot] = []
    for topic_id, count in zip(topic_ids, per_topic):
        for _ in range(count):
            index = len(slots)
            slots.append(
                QuestionSlot(
                    index=index,
                    topic_id=topic_id,
                    difficulty=difficulties[difficulty_seq[index]][0],
                    question_type=types[type_seq[index]][0],
                )
            )
    return slots


def topic_weights(topics: Sequence[QuizTopic], proportional: bool) -> list[float]:
    """Importance of each topic when ``proportional``, otherwise equal weights."""
    if not proportional:
        return [1.0] * len(topics)
    return [max(0.0, float(t.importance)) for t in topics]


def select_slot_chunks(
    chunks: Sequence[RetrievedChunk],
    slot_count: int,
    *,
    per_slot: int,
    min_chars: int,
) -> list[list[RetrievedChunk]]:
    """Chunks for each of ``slot_count`` slots of one topic.

    Empty chunks are dropped; chunks shorter than ``min_chars`` are dropped
    too unless no longer chunk is left. The rest are ranked by score (ties:
    chunk id). Slot ``j`` takes ``k = min(per_slot, len(ranked))`` chunks
    starting at ``j * k`` and wrapping around, so slots use different chunks
    while there are enough. Returns empty lists when there is no usable
    content.
    """
    non_empty = [c for c in chunks if c.content and c.content.strip()]
    long_enough = [c for c in non_empty if len(c.content.strip()) >= min_chars]
    usable = long_enough or non_empty
    if not usable:
        return [[] for _ in range(slot_count)]
    # One entry per chunk id, keeping the best-scored copy
    best: dict[uuid.UUID, RetrievedChunk] = {}
    for chunk in usable:
        if chunk.chunk_id not in best or chunk.score > best[chunk.chunk_id].score:
            best[chunk.chunk_id] = chunk
    ranked = sorted(best.values(), key=lambda c: (-c.score, str(c.chunk_id)))
    k = min(per_slot, len(ranked))
    n = len(ranked)
    return [[ranked[(j * k + i) % n] for i in range(k)] for j in range(slot_count)]


def _to_uuid(value: IdLike) -> uuid.UUID:
    if isinstance(value, uuid.UUID):
        return value
    return uuid.UUID(str(value))


# Keys accepted in a mapping request; checked explicitly so unknown keys are
# rejected even if QuizConfiguration's constructor has been made lenient.
_CONFIG_FIELDS = frozenset(
    {
        "topic_ids",
        "question_count",
        "difficulty_distribution",
        "question_type_distribution",
        "proportional_coverage",
        "exclude_seen_questions",
    }
)


# --------------------------------------------------------------------------- #
# Nodes
# --------------------------------------------------------------------------- #


async def parse_config(state: QuizGenerationState, deps: QuizWorkflowDeps) -> dict:
    """Validate the request and check that the topics belong to the user."""
    if state.get("error"):
        return {}
    raw = state.get("request")
    try:
        user_id = _to_uuid(state["user_id"])
        if isinstance(raw, QuizConfiguration):
            config = raw
        elif isinstance(raw, Mapping):
            if set(raw) - _CONFIG_FIELDS:
                return {"error": MSG_INVALID_CONFIG}
            config = QuizConfiguration(**dict(raw))
        else:
            return {"error": MSG_INVALID_CONFIG}
        topic_ids = list(dict.fromkeys(_to_uuid(t) for t in config.topic_ids))
    except ValueError as exc:
        # QuizConfiguration messages name the invalid field, not user data
        return {"error": f"{MSG_INVALID_CONFIG} {exc}"}
    except (TypeError, KeyError, AttributeError):
        return {"error": MSG_INVALID_CONFIG}

    if config.question_count > deps.config.max_question_count:
        return {
            "error": (
                f"{MSG_INVALID_CONFIG} question_count must be at most "
                f"{deps.config.max_question_count}"
            )
        }

    owned = set(
        (
            await deps.session.scalars(
                select(Topic.id).where(Topic.user_id == user_id, Topic.id.in_(topic_ids))
            )
        ).all()
    )
    if len(owned) != len(topic_ids):
        return {"error": MSG_TOPICS_NOT_FOUND}

    normalized = QuizConfiguration(
        topic_ids=[str(t) for t in topic_ids],
        question_count=config.question_count,
        difficulty_distribution=dict(config.difficulty_distribution),
        question_type_distribution=dict(config.question_type_distribution),
        proportional_coverage=config.proportional_coverage,
        exclude_seen_questions=config.exclude_seen_questions,
    )
    return {"user_id": user_id, "quiz_config": normalized, "topic_ids": topic_ids}


async def select_topics(state: QuizGenerationState, deps: QuizWorkflowDeps) -> dict:
    """Load the topics with importance and mapped chunk counts.

    Only chunks mapped directly to a topic count; content of child topics is
    not rolled up. Topics without content are skipped with a warning.
    """
    if state.get("error"):
        return {}
    topic_ids = state["topic_ids"]
    session = deps.session
    rows = (
        await session.scalars(
            select(Topic).where(Topic.user_id == state["user_id"], Topic.id.in_(topic_ids))
        )
    ).all()
    counts = dict(
        (
            await session.execute(
                select(TopicContentMapping.topic_id, func.count(ContentChunk.id))
                .join(ContentChunk, ContentChunk.id == TopicContentMapping.chunk_id)
                .where(TopicContentMapping.topic_id.in_(topic_ids))
                .group_by(TopicContentMapping.topic_id)
            )
        ).all()
    )
    by_id = {t.id: t for t in rows}
    topics: list[QuizTopic] = []
    skipped: list[SkippedTopic] = []
    warnings = list(state.get("warnings") or [])
    for topic_id in topic_ids:  # keep the requested order
        topic = by_id.get(topic_id)
        if topic is None:  # deleted since parse_config
            return {"error": MSG_TOPICS_NOT_FOUND}
        chunk_count = int(counts.get(topic_id, 0))
        if chunk_count == 0:
            skipped.append(SkippedTopic(topic_id, REASON_NO_CONTENT))
            warnings.append(f"Topic '{topic.name}' has no study material and was skipped.")
            continue
        topics.append(
            QuizTopic(
                id=topic.id,
                name=topic.name,
                importance=float(topic.importance),
                chunk_count=chunk_count,
                full_path=topic.full_path,
                description=topic.description,
            )
        )
    update: dict[str, Any] = {"topics": topics, "skipped_topics": skipped, "warnings": warnings}
    if not topics:
        update["error"] = MSG_NO_TOPIC_CONTENT
    return update


async def distribute_questions(state: QuizGenerationState, deps: QuizWorkflowDeps) -> dict:
    """Plan the question slots (topic, difficulty, type) for the quiz."""
    if state.get("error"):
        return {}
    config = state["quiz_config"]
    topics = state["topics"]
    slots = plan_question_slots(
        [t.id for t in topics],
        topic_weights(topics, config.proportional_coverage),
        config.question_count,
        config.difficulty_distribution,
        config.question_type_distribution,
    )
    warnings = list(state.get("warnings") or [])
    planned = {s.topic_id for s in slots}
    left_out = [t.name for t in topics if t.id not in planned]
    if left_out:
        warnings.append(
            "Too few questions to cover every topic; no questions for: "
            + ", ".join(left_out)
        )
    return {"slots": slots, "warnings": warnings}


async def retrieve_content(state: QuizGenerationState, deps: QuizWorkflowDeps) -> dict:
    """Retrieve each planned topic's content with the RAG engine (Req 3.1).

    Topics are queried one after another because the engine may share the
    workflow's database session.
    """
    if state.get("error"):
        return {}
    cfg = deps.config
    slots = state.get("slots") or []
    per_topic: dict[uuid.UUID, int] = {}
    for slot in slots:
        per_topic[slot.topic_id] = per_topic.get(slot.topic_id, 0) + 1
    topics = {t.id: t for t in state.get("topics") or []}

    topic_chunks: dict[uuid.UUID, list[RetrievedChunk]] = {}
    failed: set[uuid.UUID] = set()
    for topic_id, slot_count in per_topic.items():
        top_k = min(cfg.max_top_k, max(cfg.min_top_k, slot_count * cfg.chunks_per_question))
        try:
            chunks = await deps.rag_engine.retrieve(
                topics[topic_id].query_text(),
                state["user_id"],
                topic_filter=[topic_id],
                top_k=top_k,
            )
        except Exception as exc:  # noqa: BLE001 - one topic failing is not fatal
            logger.warning(
                "Content retrieval failed for quiz topic",
                extra={"topic_id": str(topic_id), "error_type": type(exc).__name__},
            )
            failed.add(topic_id)
            chunks = []
        topic_chunks[topic_id] = list(chunks)

    unfillable = [
        UnfillableSlot(
            s.index,
            s.topic_id,
            REASON_RETRIEVAL_FAILED if s.topic_id in failed else REASON_NO_CONTENT,
        )
        for s in slots
        if not topic_chunks.get(s.topic_id)
    ]
    update: dict[str, Any] = {"topic_chunks": topic_chunks, "unfillable_slots": unfillable}
    if slots and len(unfillable) == len(slots):
        update["error"] = MSG_NO_CONTENT
    return update


async def analyze_content_for_questions(
    state: QuizGenerationState, deps: QuizWorkflowDeps
) -> dict:
    """Choose the chunks each fillable slot will be generated from."""
    if state.get("error"):
        return {}
    cfg = deps.config
    slots = state.get("slots") or []
    topic_chunks = state.get("topic_chunks") or {}
    unfillable = list(state.get("unfillable_slots") or [])
    blocked = {u.index for u in unfillable}

    by_topic: dict[uuid.UUID, list[QuestionSlot]] = {}
    for slot in slots:
        if slot.index not in blocked:
            by_topic.setdefault(slot.topic_id, []).append(slot)

    slot_content: dict[int, list[RetrievedChunk]] = {}
    for topic_id, topic_slots in by_topic.items():
        selections = select_slot_chunks(
            topic_chunks.get(topic_id) or [],
            len(topic_slots),
            per_slot=cfg.chunks_per_question,
            min_chars=cfg.min_chunk_chars,
        )
        for slot, chosen in zip(topic_slots, selections):
            if chosen:
                slot_content[slot.index] = chosen
            else:
                unfillable.append(UnfillableSlot(slot.index, topic_id, REASON_NO_CONTENT))

    unfillable.sort(key=lambda u: u.index)
    warnings = list(state.get("warnings") or [])
    if unfillable:
        warnings.append(
            f"{len(unfillable)} of {len(slots)} questions have no content to be "
            "generated from."
        )
    update: dict[str, Any] = {
        "slot_content": slot_content,
        "unfillable_slots": unfillable,
        "warnings": warnings,
    }
    if not slot_content:
        update["error"] = MSG_NO_CONTENT
    return update


# --------------------------------------------------------------------------- #
# Pure question quality checks
# --------------------------------------------------------------------------- #

_NON_WORD_RE = re.compile(r"[^\w]+")
# Options that can be answered without knowing the material
_TRIVIAL_OPTION_RES = (
    re.compile(r"\b(all|none|any) of (the )?(above|these|those|the options|the answers)\b"),
    re.compile(r"\b(both|neither) [a-d] (and|nor) [a-d]\b"),
)
# Normalised answers shorter than this are too generic to call a leak
MIN_LEAK_CHARS = 4


def normalize_question_text(text: str) -> str:
    """Case-, punctuation- and whitespace-insensitive form of a text."""
    return " ".join(_NON_WORD_RE.sub(" ", text or "").split()).casefold()


def _contains_phrase(haystack: str, needle: str) -> bool:
    """Whether normalised ``needle`` appears in normalised ``haystack`` as whole words."""
    if len(needle) < MIN_LEAK_CHARS:
        return False
    return f" {needle} " in f" {haystack} "


def is_trivial_option(text: str) -> bool:
    """Whether an option is an "all/none of the above"-style choice."""
    normalized = normalize_question_text(text)
    return any(pattern.search(normalized) for pattern in _TRIVIAL_OPTION_RES)


def answer_leaks_into_stem(question: GeneratedQuestion) -> bool:
    """Whether the stem gives the answer away.

    Multiple choice: the correct option text appears in the stem and no
    distractor does (a stem listing every option gives nothing away).
    Short answer: the model answer appears in the stem. True/false
    statements are the claim itself, so they never leak.
    """
    stem = normalize_question_text(question.question_text)
    if question.question_type == QuestionType.MULTIPLE_CHOICE:
        options = question.options or {}
        correct = options.get(question.correct_answer)
        if correct is None:
            return False
        if not _contains_phrase(stem, normalize_question_text(correct)):
            return False
        return not any(
            _contains_phrase(stem, normalize_question_text(text))
            for key, text in options.items()
            if key != question.correct_answer
        )
    if question.question_type == QuestionType.SHORT_ANSWER:
        answer = question.model_answer or question.correct_answer
        return _contains_phrase(stem, normalize_question_text(answer))
    return False


def check_question_quality(
    question: GeneratedQuestion,
    slot: QuestionSlot,
    content: Sequence[RetrievedChunk],
    *,
    min_chars: int = 10,
    max_chars: int = 1000,
) -> Optional[str]:
    """First quality problem of ``question`` as a ``REASON_*`` value, or None.

    Checks, in order: question type and difficulty match the slot, the
    stripped text length is within ``[min_chars, max_chars]``, there is at
    least one citation and every cited chunk is in ``content`` (the chunks
    the slot was generated from), MCQ options are well formed and not
    "all/none of the above", and the stem does not give the answer away.
    """
    if question.question_type != slot.question_type:
        return REASON_TYPE_MISMATCH
    if question.difficulty != slot.difficulty:
        return REASON_DIFFICULTY_MISMATCH
    length = len((question.question_text or "").strip())
    if length < min_chars:
        return REASON_TEXT_TOO_SHORT
    if length > max_chars:
        return REASON_TEXT_TOO_LONG
    if not question.citations:
        return REASON_NO_CITATION
    allowed = {c.chunk_id for c in content}
    if any(c.chunk_id not in allowed for c in question.citations):
        return REASON_UNGROUNDED_CITATION
    if question.question_type == QuestionType.MULTIPLE_CHOICE:
        options = question.options or {}
        if len(options) < 2 or question.correct_answer not in options:
            return REASON_INVALID_OPTIONS
        if any(is_trivial_option(text) for text in options.values()):
            return REASON_TRIVIAL_OPTION
    if answer_leaks_into_stem(question):
        return REASON_ANSWER_LEAK
    return None


def find_duplicate_questions(questions: Mapping[int, GeneratedQuestion]) -> set[int]:
    """Slot indices whose normalised stem repeats an earlier slot's stem."""
    seen: set[str] = set()
    duplicates: set[int] = set()
    for index in sorted(questions):
        key = normalize_question_text(questions[index].question_text)
        if key in seen:
            duplicates.add(index)
        else:
            seen.add(key)
    return duplicates


def question_sources(question: GeneratedQuestion) -> QuestionSources:
    """Distinct cited chunk and document ids of ``question``."""
    return QuestionSources(
        chunk_ids=tuple(question.source_chunk_ids),
        document_ids=tuple(dict.fromkeys(c.document_id for c in question.citations)),
    )


def _merge_failed(existing: Optional[Sequence[FailedSlot]], new: Sequence[FailedSlot]) -> list[FailedSlot]:
    return sorted([*(existing or []), *new], key=lambda f: f.index)


# --------------------------------------------------------------------------- #
# Generation nodes
# --------------------------------------------------------------------------- #


async def _generate_one(
    strategy: Any,
    slot: QuestionSlot,
    content: Sequence[RetrievedChunk],
    semaphore: asyncio.Semaphore,
) -> Union[GeneratedQuestion, FailedSlot]:
    async with semaphore:
        try:
            return await strategy.generate(content, slot.difficulty, topic_id=slot.topic_id)
        except InsufficientContentError as exc:
            return FailedSlot(
                slot.index, slot.topic_id, REASON_INSUFFICIENT_CONTENT,
                str(exc) or MSG_NO_CONTENT, STAGE_GENERATION,
            )
        except QuestionGenerationError as exc:
            return FailedSlot(
                slot.index, slot.topic_id, REASON_GENERATION_FAILED,
                str(exc) or MSG_GENERATION_FAILED, STAGE_GENERATION,
            )
        except Exception as exc:  # noqa: BLE001 - one slot failing is not fatal
            logger.error(
                "Unexpected error generating a quiz question",
                extra={"slot_index": slot.index, "error_type": type(exc).__name__},
                exc_info=True,
            )
            return FailedSlot(
                slot.index, slot.topic_id, REASON_GENERATION_FAILED,
                MSG_GENERATION_FAILED, STAGE_GENERATION,
            )


async def _generate_for_type(
    state: QuizGenerationState, deps: QuizWorkflowDeps, question_type: QuestionType
) -> dict:
    """Generate every fillable slot of ``question_type`` (bounded concurrency)."""
    if state.get("error"):
        return {}
    slot_content = state.get("slot_content") or {}
    slots = [
        s for s in state.get("slots") or []
        if s.question_type == question_type and slot_content.get(s.index)
    ]
    if not slots:
        return {}
    if deps.llm is None:
        logger.error("Quiz generation has slots to fill but no chat model is configured")
        return {"error": MSG_GENERATION_UNAVAILABLE}

    registry = deps.strategies or DEFAULT_REGISTRY
    generated = dict(state.get("generated_questions") or {})
    failed: list[FailedSlot] = []
    if not registry.supports(question_type):
        failed = [
            FailedSlot(s.index, s.topic_id, REASON_UNSUPPORTED_TYPE,
                       MSG_UNSUPPORTED_TYPE, STAGE_GENERATION)
            for s in slots
        ]
    else:
        strategy = registry.create(question_type, deps.llm)
        semaphore = asyncio.Semaphore(deps.config.generation_concurrency)
        results = await asyncio.gather(
            *(_generate_one(strategy, s, slot_content[s.index], semaphore) for s in slots)
        )
        for slot, result in zip(slots, results):
            if isinstance(result, FailedSlot):
                failed.append(result)
            else:
                generated[slot.index] = result
    if failed:
        logger.warning(
            "Some quiz questions could not be generated",
            extra={"question_type": question_type.value, "failed": len(failed),
                   "requested": len(slots)},
        )
    return {
        "generated_questions": generated,
        "failed_slots": _merge_failed(state.get("failed_slots"), failed),
    }


async def generate_mcq(state: QuizGenerationState, deps: QuizWorkflowDeps) -> dict:
    """Generate the multiple-choice slots (Req 3.3)."""
    return await _generate_for_type(state, deps, QuestionType.MULTIPLE_CHOICE)


async def generate_short(state: QuizGenerationState, deps: QuizWorkflowDeps) -> dict:
    """Generate the short-answer slots (Req 3.3)."""
    return await _generate_for_type(state, deps, QuestionType.SHORT_ANSWER)


async def generate_tf(state: QuizGenerationState, deps: QuizWorkflowDeps) -> dict:
    """Generate the true/false slots (Req 3.3)."""
    return await _generate_for_type(state, deps, QuestionType.TRUE_FALSE)


async def validate_question(state: QuizGenerationState, deps: QuizWorkflowDeps) -> dict:
    """Drop questions that fail quality checks or repeat an earlier stem."""
    if state.get("error"):
        return {}
    cfg = deps.config
    slots = {s.index: s for s in state.get("slots") or []}
    slot_content = state.get("slot_content") or {}
    generated = state.get("generated_questions") or {}

    kept: dict[int, GeneratedQuestion] = {}
    failed: list[FailedSlot] = []
    for index in sorted(generated):
        question, slot = generated[index], slots[index]
        reason = check_question_quality(
            question, slot, slot_content.get(index) or [],
            min_chars=cfg.min_question_chars, max_chars=cfg.max_question_chars,
        )
        if reason is None:
            kept[index] = question
        else:
            failed.append(FailedSlot(index, slot.topic_id, reason,
                                     MSG_QUALITY_REJECTED, STAGE_VALIDATION))
    for index in find_duplicate_questions(kept):
        failed.append(FailedSlot(index, slots[index].topic_id, REASON_DUPLICATE,
                                 MSG_DUPLICATE, STAGE_VALIDATION))
        del kept[index]
    if failed:
        logger.info(
            "Rejected generated quiz questions",
            extra={"reasons": sorted({f.reason for f in failed}), "rejected": len(failed)},
        )
    update: dict[str, Any] = {
        "generated_questions": kept,
        "failed_slots": _merge_failed(state.get("failed_slots"), failed),
    }
    if not kept:
        update["error"] = MSG_NO_QUESTIONS
    return update


async def extract_citations(state: QuizGenerationState, deps: QuizWorkflowDeps) -> dict:
    """Finalise citation dicts and cited sources per question (Req 3.2, 11.1)."""
    if state.get("error"):
        return {}
    generated = state.get("generated_questions") or {}
    slots = {s.index: s for s in state.get("slots") or []}
    kept: dict[int, GeneratedQuestion] = {}
    citations: dict[int, list[dict[str, Any]]] = {}
    sources: dict[int, QuestionSources] = {}
    failed: list[FailedSlot] = []
    documents: dict[uuid.UUID, None] = {}
    for index in sorted(generated):
        question = generated[index]
        if not question.citations:
            failed.append(FailedSlot(index, slots[index].topic_id, REASON_NO_CITATION,
                                     MSG_QUALITY_REJECTED, STAGE_CITATIONS))
            continue
        kept[index] = question
        citations[index] = [citation_to_dict(c) for c in question.citations]
        sources[index] = question_sources(question)
        documents.update(dict.fromkeys(sources[index].document_ids))
    update: dict[str, Any] = {
        "generated_questions": kept,
        "question_citations": citations,
        "question_sources": sources,
        "source_document_ids": list(documents),
        "failed_slots": _merge_failed(state.get("failed_slots"), failed),
    }
    if not kept:
        update["error"] = MSG_NO_QUESTIONS
    return update


async def _seen_question_keys(
    session: AsyncSession, user_id: uuid.UUID, topic_ids: set[uuid.UUID]
) -> set[tuple[uuid.UUID, str]]:
    rows = (
        await session.execute(
            select(Question.topic_id, Question.question_text).where(
                Question.user_id == user_id, Question.topic_id.in_(topic_ids)
            )
        )
    ).all()
    return {(topic_id, normalize_question_text(text)) for topic_id, text in rows}


async def save_question(state: QuizGenerationState, deps: QuizWorkflowDeps) -> dict:
    """Add the questions in slot order and flush (no commit)."""
    if state.get("error"):
        return {}
    session = deps.session
    user_id = state["user_id"]
    config = state["quiz_config"]
    generated = state.get("generated_questions") or {}
    citations = state.get("question_citations") or {}
    sources = state.get("question_sources") or {}
    slots = {s.index: s for s in state.get("slots") or []}

    seen: set[tuple[uuid.UUID, str]] = set()
    if config.exclude_seen_questions and generated:
        seen = await _seen_question_keys(
            session, user_id, {slots[i].topic_id for i in generated}
        )

    failed: list[FailedSlot] = []
    models: list[Question] = []
    for index in sorted(generated):
        question, slot = generated[index], slots[index]
        if (slot.topic_id, normalize_question_text(question.question_text)) in seen:
            failed.append(FailedSlot(index, slot.topic_id, REASON_SEEN_BEFORE,
                                     MSG_SEEN_BEFORE, STAGE_SAVE))
            continue
        model = to_question_model(question, user_id, slot.topic_id)
        model.id = uuid.uuid4()
        if index in citations:
            model.citations = citations[index]
        if index in sources:
            model.metadata_ = {
                **model.metadata_,
                "source_document_ids": [str(d) for d in sources[index].document_ids],
            }
        models.append(model)

    all_failed = _merge_failed(state.get("failed_slots"), failed)
    warnings = list(state.get("warnings") or [])
    if all_failed:
        warnings.append(
            f"{len(all_failed)} of {len(slots)} questions could not be generated "
            "and were left out."
        )
    update: dict[str, Any] = {"failed_slots": all_failed, "warnings": warnings}
    if not models:
        update["saved_question_ids"] = []
        update["error"] = MSG_ALL_SEEN if failed else MSG_NO_QUESTIONS
        return update

    session.add_all(models)
    await session.flush()
    logger.info("Saved generated quiz questions", extra={"saved": len(models)})
    update["saved_question_ids"] = [m.id for m in models]
    return update


QUIZ_TITLE_MAX_CHARS = 255


def configuration_to_dict(config: QuizConfiguration) -> dict[str, Any]:
    """JSON-safe form of a configuration, for ``Quiz.configuration``."""
    return {
        "topic_ids": [str(t) for t in config.topic_ids],
        "question_count": config.question_count,
        "difficulty_distribution": {
            getattr(k, "value", k): float(v) for k, v in config.difficulty_distribution.items()
        },
        "question_type_distribution": {
            getattr(k, "value", k): float(v)
            for k, v in config.question_type_distribution.items()
        },
        "proportional_coverage": config.proportional_coverage,
        "exclude_seen_questions": config.exclude_seen_questions,
    }


def quiz_title(topic_names: Sequence[str], custom: Optional[str] = None) -> str:
    """``custom`` when given, else "Quiz: <topic names>"; at most 255 chars."""
    title = (custom or "").strip() or (
        "Quiz: " + ", ".join(topic_names) if topic_names else "Quiz"
    )
    if len(title) > QUIZ_TITLE_MAX_CHARS:
        title = title[: QUIZ_TITLE_MAX_CHARS - 3].rstrip() + "..."
    return title


def generation_report(state: QuizGenerationState) -> dict[str, Any]:
    """JSON-safe summary of how the quiz was generated, for ``Quiz.metadata``."""
    config = state["quiz_config"]
    saved = state.get("saved_question_ids") or []
    return {
        "requested_question_count": config.question_count,
        "generated_question_count": len(saved),
        "failed_slots": [
            {"index": f.index, "topic_id": str(f.topic_id), "reason": f.reason,
             "stage": f.stage}
            for f in state.get("failed_slots") or []
        ],
        "unfillable_slots": [
            {"index": u.index, "topic_id": str(u.topic_id), "reason": u.reason}
            for u in state.get("unfillable_slots") or []
        ],
        "skipped_topics": [
            {"topic_id": str(s.topic_id), "reason": s.reason}
            for s in state.get("skipped_topics") or []
        ],
        "source_document_ids": [str(d) for d in state.get("source_document_ids") or []],
        "warnings": list(state.get("warnings") or []),
    }


async def assemble_quiz(state: QuizGenerationState, deps: QuizWorkflowDeps) -> dict:
    """Add the ``Quiz`` row for the saved questions and flush (no commit)."""
    if state.get("error") or state.get("skip_quiz_assembly"):
        return {}
    saved = list(state.get("saved_question_ids") or [])
    if not saved:  # save_question sets an error in this case; be defensive
        return {"error": MSG_NO_QUESTIONS}
    config = state["quiz_config"]
    slots = {s.index: s for s in state.get("slots") or []}
    # Slots that ended up saved: generated and not rejected (save_question
    # records seen-before questions in failed_slots without dropping them)
    rejected = {f.index for f in state.get("failed_slots") or []}
    covered = {
        slots[i].topic_id
        for i in state.get("generated_questions") or {}
        if i in slots and i not in rejected
    }
    names = [t.name for t in state.get("topics") or [] if t.id in covered]
    report = generation_report(state)
    requested = config.question_count
    description = f"{len(saved)} questions on {len(names)} topic(s)."
    if len(saved) < requested:
        description = (
            f"{len(saved)} of {requested} requested questions on {len(names)} topic(s)."
        )
    quiz = Quiz(
        id=uuid.uuid4(),
        user_id=state["user_id"],
        title=quiz_title(names, state.get("quiz_title")),
        description=description,
        configuration=configuration_to_dict(config),
        question_ids=[str(q) for q in saved],
        metadata_={"generation": report},
    )
    deps.session.add(quiz)
    await deps.session.flush()
    logger.info(
        "Assembled quiz",
        extra={"quiz_id": str(quiz.id), "questions": len(saved), "requested": requested},
    )
    return {"quiz_id": quiz.id}


# --------------------------------------------------------------------------- #
# Workflow assembly
# --------------------------------------------------------------------------- #

# Node names and functions in execution order. The three generation nodes
# stand in for the design's per-slot type branch: each handles all slots of
# its type and is a no-op when there are none.
NODES: list[tuple[str, Callable[..., Awaitable[dict]]]] = [
    ("parse_config", parse_config),
    ("select_topics", select_topics),
    ("distribute_questions", distribute_questions),
    ("retrieve_content", retrieve_content),
    ("analyze_content", analyze_content_for_questions),
    ("generate_mcq", generate_mcq),
    ("generate_short", generate_short),
    ("generate_tf", generate_tf),
    ("validate_question", validate_question),
    ("extract_citations", extract_citations),
    ("save_question", save_question),
    ("assemble_quiz", assemble_quiz),
]


def bind_nodes(deps: QuizWorkflowDeps) -> list[tuple[str, NodeFn]]:
    """Return the nodes with ``deps`` bound, ready for a graph or runner."""
    return [(name, partial(fn, deps=deps)) for name, fn in NODES]


def build_quiz_generation_workflow(deps: QuizWorkflowDeps) -> Any:
    """Compile the LangGraph graph; a node that sets ``error`` routes to END."""
    from langgraph.graph import END, StateGraph

    graph = StateGraph(QuizGenerationState)
    nodes = bind_nodes(deps)
    for name, fn in nodes:
        graph.add_node(name, fn)
    graph.set_entry_point(nodes[0][0])
    for (name, _), (next_name, _) in zip(nodes, nodes[1:]):
        graph.add_conditional_edges(
            name,
            lambda state, _next=next_name: END if state.get("error") else _next,
        )
    graph.add_edge(nodes[-1][0], END)
    # Each node with its conditional edge takes more than one superstep, so
    # the default limit of 25 is too low for this linear graph.
    return graph.compile().with_config(recursion_limit=4 * len(nodes) + 10)


async def run_quiz_generation(
    state: QuizGenerationState, deps: QuizWorkflowDeps
) -> QuizGenerationState:
    """Run the nodes in order without LangGraph; stops at the first error."""
    current: QuizGenerationState = dict(state)  # type: ignore[assignment]
    for _name, fn in bind_nodes(deps):
        current.update(await fn(current))  # type: ignore[typeddict-item]
        if current.get("error"):
            break
    return current

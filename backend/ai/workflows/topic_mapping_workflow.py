"""Content-to-topic mapping workflow (design: "LangGraph Workflow: Topic
Extraction and Mapping", second half).

Maps the content chunks of one uploaded document to the user's syllabus
topics and stores a confidence score for every mapping:

1. ``load_topics``: load the candidate topics (one syllabus, an explicit
   list, or all of the user's topics).
2. ``get_chunks``: load the document's content chunks. The document must
   belong to the user.
3. ``embed_chunks``: embed chunks (``embed_documents``) and topics
   (``embed_query``) with the injected embedding model.
4. ``semantic_match``: for each chunk keep the ``top_k_topics`` most similar
   topics whose cosine similarity is at least ``min_similarity``.
5. ``llm_verify``: ask the LLM whether each chunk really covers each
   candidate topic (prompt from ``backend.ai.prompts.topic_prompts``).
6. ``calculate_confidence``: combine similarity and LLM confidence, drop
   rejected or low-confidence candidates, and flag chunks left without any
   mapping for manual review.
7. ``save_mappings``: replace the document's mappings for these topics and
   write the review flag into ``content_chunks.metadata``.

Nodes take the state and return a partial update, as LangGraph expects.
Dependencies (session, embedding model, chat model, thresholds) are bound
with ``functools.partial`` so tests can inject fakes. When a node sets
``error``, later nodes do nothing.

The workflow never commits: ``save_mappings`` only flushes, and the caller
owns the transaction.

Requirements: 2.2 (map chunks to topics), 2.4 (store confidence scores),
2.5 (flag content with no clear mapping for manual review).
"""

from __future__ import annotations

import asyncio
import math
import uuid
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Awaitable, Callable, Optional, Protocol, Sequence, TypedDict

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.ai.prompts.topic_prompts import (
    TopicRelevanceResult,
    build_topic_relevance_messages,
    parse_llm_json,
)
from backend.core.logging import get_logger
from backend.infrastructure.embeddings import IEmbeddingModel
from backend.models.document import ContentChunk, Document
from backend.models.topic import MappingMethod, Topic, TopicContentMapping

logger = get_logger(__name__)

# Key in ``content_chunks.metadata`` holding the manual review flag (Req 2.5).
REVIEW_METADATA_KEY = "topic_review"

REASON_NO_CANDIDATES = "no_similar_topic"
REASON_LOW_CONFIDENCE = "low_confidence"
REASON_REJECTED = "rejected_by_llm"


# --------------------------------------------------------------------------- #
# Configuration, dependencies and state
# --------------------------------------------------------------------------- #


class ChatModel(Protocol):
    """The part of a LangChain chat model the workflow uses."""

    async def ainvoke(self, input: Any, **kwargs: Any) -> Any: ...


@dataclass(frozen=True)
class ContentMappingConfig:
    """Thresholds for matching and scoring."""

    # Candidate topics kept per chunk after semantic matching
    top_k_topics: int = 3
    # Minimum cosine similarity for a topic to become a candidate
    min_similarity: float = 0.35
    # Minimum final confidence for a mapping to be saved
    min_confidence: float = 0.5
    # Weight of the LLM confidence in the final score; the rest is similarity
    llm_weight: float = 0.7
    # Concurrent LLM verification calls
    max_concurrency: int = 5
    # Skip LLM verification and score by similarity only
    verify_with_llm: bool = True

    def __post_init__(self) -> None:
        if self.top_k_topics < 1:
            raise ValueError("top_k_topics must be at least 1")
        if not -1.0 <= self.min_similarity <= 1.0:
            raise ValueError("min_similarity must be between -1 and 1")
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("min_confidence must be between 0 and 1")
        if not 0.0 <= self.llm_weight <= 1.0:
            raise ValueError("llm_weight must be between 0 and 1")
        if self.max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")


@dataclass
class ContentMappingDeps:
    """Injected dependencies of the workflow nodes."""

    session: AsyncSession
    embedding_model: IEmbeddingModel
    llm: Optional[ChatModel] = None
    config: ContentMappingConfig = field(default_factory=ContentMappingConfig)


@dataclass(frozen=True)
class TopicInfo:
    id: uuid.UUID
    name: str
    full_path: Optional[str] = None
    description: Optional[str] = None

    def embedding_text(self) -> str:
        text = self.full_path or self.name
        if self.description:
            text = f"{text}: {self.description}"
        return text


@dataclass(frozen=True)
class ChunkInfo:
    id: uuid.UUID
    chunk_index: int
    content: str


@dataclass(frozen=True)
class MatchCandidate:
    """A chunk-topic pair found by semantic similarity."""

    chunk_id: uuid.UUID
    topic_id: uuid.UUID
    similarity: float


@dataclass(frozen=True)
class Verification:
    """LLM verdict on a candidate; ``result`` is None when the call failed."""

    candidate: MatchCandidate
    result: Optional[TopicRelevanceResult] = None


@dataclass(frozen=True)
class MappingDecision:
    """A mapping that passed scoring and will be saved."""

    chunk_id: uuid.UUID
    topic_id: uuid.UUID
    confidence: float
    method: MappingMethod
    similarity: float
    llm_confidence: Optional[float] = None
    reasoning: str = ""


@dataclass(frozen=True)
class ReviewFlag:
    """A chunk with no clear topic mapping (Req 2.5)."""

    chunk_id: uuid.UUID
    reason: str
    best_topic_id: Optional[uuid.UUID] = None
    best_confidence: Optional[float] = None


class ContentMappingState(TypedDict, total=False):
    # Inputs
    user_id: uuid.UUID
    document_id: uuid.UUID
    # Restrict candidate topics to one syllabus or to explicit ids (optional)
    syllabus_document_id: Optional[uuid.UUID]
    topic_ids: Optional[list[uuid.UUID]]
    # Produced by the nodes
    topics: list[TopicInfo]
    content_chunks: list[ChunkInfo]
    chunk_embeddings: dict[uuid.UUID, list[float]]
    topic_embeddings: dict[uuid.UUID, list[float]]
    candidates: list[MatchCandidate]
    verifications: list[Verification]
    mappings: list[MappingDecision]
    review_flags: list[ReviewFlag]
    saved_mapping_count: int
    error: Optional[str]


NodeFn = Callable[[ContentMappingState], Awaitable[dict[str, Any]]]


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity in [-1, 1]; 0.0 when either vector is zero."""
    if len(a) != len(b):
        raise ValueError(f"vector sizes differ: {len(a)} and {len(b)}")
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    if norm == 0:
        return 0.0
    return max(-1.0, min(1.0, dot / norm))


def select_candidates(
    chunk_embeddings: dict[uuid.UUID, list[float]],
    topic_embeddings: dict[uuid.UUID, list[float]],
    *,
    top_k: int,
    min_similarity: float,
) -> list[MatchCandidate]:
    """Up to ``top_k`` topics per chunk with similarity >= ``min_similarity``.

    Candidates of a chunk are ordered by descending similarity; ties are
    broken by topic id so the result is deterministic.
    """
    candidates: list[MatchCandidate] = []
    for chunk_id, chunk_vec in chunk_embeddings.items():
        scored = [
            (cosine_similarity(chunk_vec, topic_vec), topic_id)
            for topic_id, topic_vec in topic_embeddings.items()
        ]
        scored = [s for s in scored if s[0] >= min_similarity]
        scored.sort(key=lambda s: (-s[0], str(s[1])))
        candidates.extend(
            MatchCandidate(chunk_id=chunk_id, topic_id=topic_id, similarity=sim)
            for sim, topic_id in scored[:top_k]
        )
    return candidates


def score_candidate(
    verification: Verification, config: ContentMappingConfig
) -> tuple[Optional[float], MappingMethod, bool]:
    """Return ``(confidence, method, rejected_by_llm)`` for a candidate.

    * LLM verdict relevant: ``llm_weight * llm_conf + (1 - llm_weight) * sim``,
      method ``llm_verified``.
    * LLM verdict not relevant: rejected, confidence None.
    * No verdict (LLM disabled or failed): similarity alone, method
      ``semantic``.

    Negative similarity counts as 0. The confidence is in [0, 1].
    """
    sim = max(0.0, min(1.0, verification.candidate.similarity))
    result = verification.result
    if result is None:
        return sim, MappingMethod.SEMANTIC, False
    if not result.is_relevant:
        return None, MappingMethod.LLM_VERIFIED, True
    confidence = config.llm_weight * result.confidence + (1 - config.llm_weight) * sim
    return max(0.0, min(1.0, confidence)), MappingMethod.LLM_VERIFIED, False


def decide_mappings(
    chunk_ids: Sequence[uuid.UUID],
    verifications: Sequence[Verification],
    config: ContentMappingConfig,
) -> tuple[list[MappingDecision], list[ReviewFlag]]:
    """Keep candidates scoring at least ``min_confidence``; flag the rest.

    Every chunk in ``chunk_ids`` ends up with at least one mapping or exactly
    one review flag, never both.
    """
    mappings: list[MappingDecision] = []
    best: dict[uuid.UUID, tuple[float, uuid.UUID]] = {}
    rejected: set[uuid.UUID] = set()
    has_candidate: set[uuid.UUID] = set()

    for verification in verifications:
        candidate = verification.candidate
        has_candidate.add(candidate.chunk_id)
        confidence, method, was_rejected = score_candidate(verification, config)
        if was_rejected or confidence is None:
            rejected.add(candidate.chunk_id)
            continue
        current = best.get(candidate.chunk_id)
        if current is None or confidence > current[0]:
            best[candidate.chunk_id] = (confidence, candidate.topic_id)
        if confidence >= config.min_confidence:
            result = verification.result
            mappings.append(
                MappingDecision(
                    chunk_id=candidate.chunk_id,
                    topic_id=candidate.topic_id,
                    confidence=confidence,
                    method=method,
                    similarity=candidate.similarity,
                    llm_confidence=result.confidence if result else None,
                    reasoning=result.reasoning if result else "",
                )
            )

    mapped = {m.chunk_id for m in mappings}
    flags: list[ReviewFlag] = []
    for chunk_id in dict.fromkeys(chunk_ids):
        if chunk_id in mapped:
            continue
        if chunk_id not in has_candidate:
            reason = REASON_NO_CANDIDATES
        elif chunk_id in best:
            reason = REASON_LOW_CONFIDENCE
        else:
            reason = REASON_REJECTED
        top = best.get(chunk_id)
        flags.append(
            ReviewFlag(
                chunk_id=chunk_id,
                reason=reason,
                best_topic_id=top[1] if top else None,
                best_confidence=top[0] if top else None,
            )
        )
    return mappings, flags


def _message_text(reply: Any) -> str:
    content = getattr(reply, "content", reply)
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # content blocks
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content)


# --------------------------------------------------------------------------- #
# Nodes
# --------------------------------------------------------------------------- #


async def load_topics(state: ContentMappingState, deps: ContentMappingDeps) -> dict:
    """Load the user's candidate topics."""
    if state.get("error"):
        return {}
    stmt = select(Topic).where(Topic.user_id == state["user_id"])
    if state.get("topic_ids") is not None:
        stmt = stmt.where(Topic.id.in_(list(state["topic_ids"] or [])))
    if state.get("syllabus_document_id") is not None:
        stmt = stmt.where(Topic.syllabus_document_id == state["syllabus_document_id"])
    rows = (await deps.session.scalars(stmt.order_by(Topic.id))).all()
    if not rows:
        return {"topics": [], "error": "No topics found to map content to."}
    return {
        "topics": [
            TopicInfo(
                id=t.id, name=t.name, full_path=t.full_path, description=t.description
            )
            for t in rows
        ]
    }


async def get_chunks(state: ContentMappingState, deps: ContentMappingDeps) -> dict:
    """Load the content chunks of the document, which must belong to the user."""
    if state.get("error"):
        return {}
    owner = await deps.session.scalar(
        select(Document.user_id).where(Document.id == state["document_id"])
    )
    if owner is None or owner != state["user_id"]:
        return {"content_chunks": [], "error": "Document not found."}
    rows = (
        await deps.session.scalars(
            select(ContentChunk)
            .where(ContentChunk.document_id == state["document_id"])
            .order_by(ContentChunk.chunk_index)
        )
    ).all()
    return {
        "content_chunks": [
            ChunkInfo(id=c.id, chunk_index=c.chunk_index, content=c.content)
            for c in rows
            if c.content and c.content.strip()
        ]
    }


async def embed_chunks(state: ContentMappingState, deps: ContentMappingDeps) -> dict:
    """Embed chunks as documents and topics as queries."""
    if state.get("error"):
        return {}
    chunks = state.get("content_chunks") or []
    if not chunks:
        return {"chunk_embeddings": {}, "topic_embeddings": {}}
    model = deps.embedding_model
    try:
        chunk_vectors = await model.embed_documents([c.content for c in chunks])
        topic_vectors = [
            await model.embed_query(t.embedding_text()) for t in state["topics"]
        ]
    except Exception:
        logger.exception("Embedding failed during content mapping")
        return {"error": "Could not generate embeddings for content mapping."}
    return {
        "chunk_embeddings": {c.id: v for c, v in zip(chunks, chunk_vectors)},
        "topic_embeddings": {t.id: v for t, v in zip(state["topics"], topic_vectors)},
    }


async def semantic_similarity_matching(
    state: ContentMappingState, deps: ContentMappingDeps
) -> dict:
    """Pick candidate topics for each chunk by cosine similarity."""
    if state.get("error"):
        return {}
    try:
        candidates = select_candidates(
            state.get("chunk_embeddings") or {},
            state.get("topic_embeddings") or {},
            top_k=deps.config.top_k_topics,
            min_similarity=deps.config.min_similarity,
        )
    except ValueError:
        logger.exception("Embedding sizes differ during content mapping")
        return {"error": "Chunk and topic embeddings have different sizes."}
    return {"candidates": candidates}


async def llm_verification_node(
    state: ContentMappingState, deps: ContentMappingDeps
) -> dict:
    """Ask the LLM whether each chunk covers each candidate topic.

    A failed call or unparseable reply leaves that candidate without a
    verdict; it is then scored by similarity alone.
    """
    if state.get("error"):
        return {}
    candidates = state.get("candidates") or []
    if deps.llm is None or not deps.config.verify_with_llm:
        return {"verifications": [Verification(c) for c in candidates]}

    topics = {t.id: t for t in state.get("topics") or []}
    chunks = {c.id: c for c in state.get("content_chunks") or []}
    semaphore = asyncio.Semaphore(deps.config.max_concurrency)
    llm = deps.llm

    async def verify(candidate: MatchCandidate) -> Verification:
        topic = topics[candidate.topic_id]
        messages = build_topic_relevance_messages(
            topic_name=topic.name,
            chunk_text=chunks[candidate.chunk_id].content,
            topic_path=topic.full_path,
            topic_description=topic.description,
        )
        async with semaphore:
            try:
                reply = await llm.ainvoke(messages)
                result = parse_llm_json(_message_text(reply), TopicRelevanceResult)
            except Exception as exc:
                logger.warning(
                    "Topic relevance check failed; using similarity only",
                    extra={
                        "chunk_id": str(candidate.chunk_id),
                        "topic_id": str(candidate.topic_id),
                        "error_type": type(exc).__name__,
                    },
                )
                return Verification(candidate)
        return Verification(candidate, result)

    verifications = await asyncio.gather(*(verify(c) for c in candidates))
    return {"verifications": list(verifications)}


async def confidence_calculation(
    state: ContentMappingState, deps: ContentMappingDeps
) -> dict:
    """Score candidates, keep confident mappings, flag unmapped chunks."""
    if state.get("error"):
        return {}
    mappings, flags = decide_mappings(
        [c.id for c in state.get("content_chunks") or []],
        state.get("verifications") or [],
        deps.config,
    )
    return {"mappings": mappings, "review_flags": flags}


async def save_mappings_to_db(
    state: ContentMappingState, deps: ContentMappingDeps
) -> dict:
    """Replace the document's mappings and update review flags (flush only)."""
    if state.get("error"):
        return {}
    session = deps.session
    chunk_ids = [c.id for c in state.get("content_chunks") or []]
    topic_ids = [t.id for t in state.get("topics") or []]
    mappings = state.get("mappings") or []
    flags = {f.chunk_id: f for f in state.get("review_flags") or []}
    if not chunk_ids:
        return {"saved_mapping_count": 0}

    # Re-running the workflow replaces earlier mappings for these topics.
    await session.execute(
        delete(TopicContentMapping).where(
            TopicContentMapping.chunk_id.in_(chunk_ids),
            TopicContentMapping.topic_id.in_(topic_ids),
        )
    )
    session.add_all(
        TopicContentMapping(
            topic_id=m.topic_id,
            chunk_id=m.chunk_id,
            confidence_score=m.confidence,
            mapping_method=m.method,
        )
        for m in mappings
    )

    chunks = (
        await session.scalars(select(ContentChunk).where(ContentChunk.id.in_(chunk_ids)))
    ).all()
    for chunk in chunks:
        metadata = dict(chunk.metadata_ or {})
        flag = flags.get(chunk.id)
        if flag is not None:
            metadata[REVIEW_METADATA_KEY] = {
                "needs_review": True,
                "reason": flag.reason,
                "best_topic_id": str(flag.best_topic_id) if flag.best_topic_id else None,
                "best_confidence": flag.best_confidence,
            }
        else:
            metadata.pop(REVIEW_METADATA_KEY, None)
        # Assign a new dict so SQLAlchemy detects the JSON change.
        chunk.metadata_ = metadata

    await session.flush()
    logger.info(
        "Saved topic mappings",
        extra={
            "document_id": str(state["document_id"]),
            "mappings": len(mappings),
            "flagged_chunks": len(flags),
        },
    )
    return {"saved_mapping_count": len(mappings)}


# --------------------------------------------------------------------------- #
# Workflow assembly
# --------------------------------------------------------------------------- #

# Node names and functions in execution order.
NODES: list[tuple[str, Callable[..., Awaitable[dict]]]] = [
    ("load_topics", load_topics),
    ("get_chunks", get_chunks),
    ("embed_chunks", embed_chunks),
    ("semantic_match", semantic_similarity_matching),
    ("llm_verify", llm_verification_node),
    ("calculate_confidence", confidence_calculation),
    ("save_mappings", save_mappings_to_db),
]


def bind_nodes(deps: ContentMappingDeps) -> list[tuple[str, NodeFn]]:
    """Return the nodes with ``deps`` bound, ready for a graph or runner."""
    return [(name, partial(fn, deps=deps)) for name, fn in NODES]


def build_content_mapping_workflow(deps: ContentMappingDeps) -> Any:
    """Compile the LangGraph graph for content mapping.

    A node that sets ``error`` routes straight to END.
    """
    from langgraph.graph import END, StateGraph

    graph = StateGraph(ContentMappingState)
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
    return graph.compile()


async def run_content_mapping(
    state: ContentMappingState, deps: ContentMappingDeps
) -> ContentMappingState:
    """Run the nodes in order without LangGraph; stops at the first error.

    Gives the same result as the compiled graph and is used where LangGraph
    is not needed (tests, scripts).
    """
    current: ContentMappingState = dict(state)  # type: ignore[assignment]
    for _name, fn in bind_nodes(deps):
        current.update(await fn(current))  # type: ignore[typeddict-item]
        if current.get("error"):
            break
    return current

"""RAG engine: retrieval of content chunks grounded in a user's materials.

This module implements the search stages of the retrieval pipeline (design
section "3. RAG Engine Component"):

1. Semantic search: embed the query with ``IEmbeddingModel.embed_query``
   and run a cosine similarity search in ``IVectorStore``, scoped to the
   requesting user's documents and optionally to a set of topics.
2. Keyword search: PostgreSQL full-text search
   (``backend.ai.retrieval.keyword_search``), when a database session or a
   keyword search callable is given to the engine.
3. Hybrid search: fuse both result lists with weighted reciprocal rank
   fusion (``backend.ai.retrieval.fusion``). If keyword search is not
   configured or fails, hybrid search falls back to semantic results only.

4. Re-ranking: when a reranker (``backend.ai.retrieval.reranker``) is
   given, ``retrieve`` fetches extra fused candidates and re-orders them
   with a cross-encoder. Without one, or if it fails, the fused order is
   kept.
5. Context window: ``retrieve`` keeps the top ``top_k`` chunks that fit in
   ``max_context_tokens``.

Generation (``generate_with_citations``) needs a chat model (``llm``):

1. Context assembly and 2. prompt construction:
   ``backend.ai.prompts.rag_prompts`` numbers chunks ``[1]..[n]`` and adds
   grounding rules to the caller's system prompt.
3. LLM generation: ``llm.ainvoke(messages)``.
4. Citation extraction and 5. confidence scoring:
   ``backend.ai.retrieval.citations``.

Requirements: 3.1 (quiz questions use retrieved content),
7.1 (assistant answers use retrieved content), 3.2 and 7.3 (citations),
11.1 (transparency through citations and confidence).
"""

from __future__ import annotations

import functools
import uuid
from abc import ABC, abstractmethod
from typing import Any, Awaitable, Callable, Optional, Protocol, Sequence, Union

from sqlalchemy.ext.asyncio import AsyncSession

from backend.ai.prompts.rag_prompts import NOT_AVAILABLE_MESSAGE, build_rag_messages
from backend.ai.retrieval.citations import (
    Citation,
    GeneratedResponse,
    build_citations,
    compute_confidence,
    extract_citations,
    says_not_available,
)
from backend.ai.retrieval.fusion import (
    DEFAULT_RRF_K,
    reciprocal_rank_fusion,
    validate_alpha,
    validate_rrf_k,
)
from backend.ai.retrieval.keyword_search import (
    SCORING_METHOD as KEYWORD_SCORING_METHOD,
)
from backend.ai.retrieval.keyword_search import KeywordSearchHit, keyword_search
from backend.ai.retrieval.reranker import IReranker, select_within_context
from backend.ai.retrieval.types import RetrievedChunk
from backend.core.logging import get_logger
from backend.infrastructure.embeddings import EmbeddingError, IEmbeddingModel
from backend.infrastructure.vector_store import (
    MAX_TOP_K,
    IVectorStore,
    VectorSearchResult,
    VectorStoreError,
)

logger = get_logger(__name__)

IdLike = Union[str, uuid.UUID]

# ``(query, *, user_id, top_k, topic_filter) -> hits``, best first. Matches
# ``keyword_search`` with its session bound.
KeywordSearchFn = Callable[..., Awaitable[Sequence[KeywordSearchHit]]]

__all__ = [
    "ChatModel",
    "Citation",
    "GeneratedResponse",
    "GenerationError",
    "IRAGEngine",
    "KeywordSearchFn",
    "RAGEngine",
    "RetrievalError",
    "RetrievedChunk",
]


class RetrievalError(Exception):
    """Retrieval failed because the embedding model or vector store failed."""


class GenerationError(Exception):
    """Generating an answer failed. The message is safe to show to users."""


MSG_GENERATION_FAILED = "Could not generate an answer right now. Please try again."
MSG_NO_CHAT_MODEL = "Answer generation is not configured."


class ChatModel(Protocol):
    """The part of a LangChain chat model the engine uses."""

    async def ainvoke(self, input: Any, **kwargs: Any) -> Any: ...


def _message_text(reply: Any) -> str:
    """Text of a chat model reply (``AIMessage``, plain string or content parts)."""
    content = getattr(reply, "content", reply)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    return str(content)


def not_available_response() -> GeneratedResponse:
    """Response used when the materials contain nothing to answer from."""
    return GeneratedResponse(
        text=NOT_AVAILABLE_MESSAGE,
        citations=(),
        confidence=0.0,
        answer_available=False,
        raw_text="",
    )


class IRAGEngine(ABC):
    """Retrieval (and, later, generation) over a user's uploaded materials."""

    @abstractmethod
    async def semantic_search(
        self,
        query: str,
        user_id: IdLike,
        topic_filter: Optional[Sequence[IdLike]] = None,
        top_k: int = 5,
        min_score: Optional[float] = None,
    ) -> list[RetrievedChunk]:
        """Return the user's chunks most similar to ``query`` by embedding."""

    @abstractmethod
    async def hybrid_search(
        self,
        query: str,
        user_id: IdLike,
        alpha: float = 0.5,
        topic_filter: Optional[Sequence[IdLike]] = None,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Return chunks ranked by fused semantic and keyword relevance.

        ``alpha`` weights semantic (1.0) against keyword (0.0) search.
        """

    @abstractmethod
    async def retrieve(
        self,
        query: str,
        user_id: IdLike,
        topic_filter: Optional[Sequence[IdLike]] = None,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Return relevant chunks for ``query`` with relevance scores."""

    @abstractmethod
    async def generate_with_citations(
        self,
        query: str,
        retrieved_chunks: Sequence[RetrievedChunk],
        system_prompt: Optional[str] = None,
    ) -> GeneratedResponse:
        """Answer ``query`` from ``retrieved_chunks`` with citations and confidence."""


# --------------------------------------------------------------------------- #
# Input validation
# --------------------------------------------------------------------------- #


def _to_uuid(value: IdLike, name: str) -> uuid.UUID:
    if isinstance(value, uuid.UUID):
        return value
    if isinstance(value, str):
        try:
            return uuid.UUID(value)
        except ValueError:
            pass
    raise ValueError(f"{name} must be a UUID, got {value!r}")


def _validate_query(query: str) -> str:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    return query.strip()


def _validate_top_k(top_k: int) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if top_k > MAX_TOP_K:
        raise ValueError(f"top_k must be at most {MAX_TOP_K}")
    return top_k


def _validate_topic_filter(
    topic_filter: Optional[Sequence[IdLike]],
) -> Optional[list[uuid.UUID]]:
    if topic_filter is None:
        return None
    if isinstance(topic_filter, (str, uuid.UUID)):
        raise ValueError("topic_filter must be a sequence of topic ids")
    return list(
        dict.fromkeys(_to_uuid(t, "topic_filter item") for t in topic_filter)
    )


def _validate_min_score(min_score: Optional[float]) -> Optional[float]:
    if min_score is None:
        return None
    if isinstance(min_score, bool) or not isinstance(min_score, (int, float)):
        raise ValueError("min_score must be a number")
    if not -1.0 <= float(min_score) <= 1.0:
        raise ValueError("min_score must be between -1 and 1")
    return float(min_score)


def to_retrieved_chunk(result: VectorSearchResult) -> RetrievedChunk:
    """Convert a vector store hit into the shared retrieval result type.

    Source details needed for citations (file name, document type, token
    count) are added to the chunk metadata.
    """
    metadata = dict(result.metadata)
    metadata.update(
        {
            "file_name": result.file_name,
            "document_type": getattr(
                result.document_type, "value", result.document_type
            ),
            "token_count": result.token_count,
            "retrieval_method": "semantic",
        }
    )
    return RetrievedChunk(
        chunk_id=result.chunk_id,
        document_id=result.document_id,
        content=result.content,
        score=result.score,
        metadata=metadata,
        chunk_index=result.chunk_index,
    )


def keyword_hit_to_chunk(hit: KeywordSearchHit) -> RetrievedChunk:
    """Convert a keyword search hit into the shared retrieval result type."""
    metadata = dict(hit.metadata)
    metadata.update(
        {
            "file_name": hit.file_name,
            "document_type": getattr(hit.document_type, "value", hit.document_type),
            "token_count": hit.token_count,
            "retrieval_method": "keyword",
            "keyword_scoring": KEYWORD_SCORING_METHOD,
        }
    )
    return RetrievedChunk(
        chunk_id=hit.chunk_id,
        document_id=hit.document_id,
        content=hit.content,
        score=hit.score,
        metadata=metadata,
        chunk_index=hit.chunk_index,
    )


# --------------------------------------------------------------------------- #
# Implementation
# --------------------------------------------------------------------------- #


class RAGEngine(IRAGEngine):
    """RAG engine backed by an embedding model, a vector store and,
    optionally, PostgreSQL keyword search.

    Keyword search is enabled by passing ``session`` (keyword search runs
    on that session) or ``keyword_searcher`` (any callable with the
    ``keyword_search`` signature minus the session). Without either,
    hybrid search uses semantic results only.

    ``reranker`` enables cross-encoder re-ranking in ``retrieve``;
    ``top_k * rerank_candidate_multiplier`` fused candidates are re-ranked.
    ``max_context_tokens`` caps the total tokens ``retrieve`` returns
    (``None`` means no cap); generation also uses it to truncate a chunk
    flagged ``exceeds_context_budget``.

    ``llm`` is the chat model used by ``generate_with_citations``; retrieval
    works without it.
    """

    def __init__(
        self,
        embedding_model: IEmbeddingModel,
        vector_store: IVectorStore,
        *,
        session: Optional[AsyncSession] = None,
        keyword_searcher: Optional[KeywordSearchFn] = None,
        rrf_k: int = DEFAULT_RRF_K,
        reranker: Optional[IReranker] = None,
        rerank_candidate_multiplier: int = 4,
        max_context_tokens: Optional[int] = None,
        llm: Optional[ChatModel] = None,
    ) -> None:
        if session is not None and keyword_searcher is not None:
            raise ValueError("Pass either session or keyword_searcher, not both")
        if (
            isinstance(rerank_candidate_multiplier, bool)
            or not isinstance(rerank_candidate_multiplier, int)
            or rerank_candidate_multiplier < 1
        ):
            raise ValueError("rerank_candidate_multiplier must be a positive integer")
        if max_context_tokens is not None and (
            isinstance(max_context_tokens, bool)
            or not isinstance(max_context_tokens, int)
            or max_context_tokens < 1
        ):
            raise ValueError("max_context_tokens must be a positive integer")
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        if keyword_searcher is None and session is not None:
            keyword_searcher = functools.partial(keyword_search, session)
        self.keyword_searcher = keyword_searcher
        self.rrf_k = validate_rrf_k(rrf_k)
        self.reranker = reranker
        self.rerank_candidate_multiplier = rerank_candidate_multiplier
        self.max_context_tokens = max_context_tokens
        self.llm = llm
        if reranker is None:
            logger.warning(
                "No reranker configured; retrieval keeps the fused order"
            )

    async def semantic_search(
        self,
        query: str,
        user_id: IdLike,
        topic_filter: Optional[Sequence[IdLike]] = None,
        top_k: int = 5,
        min_score: Optional[float] = None,
    ) -> list[RetrievedChunk]:
        """Return up to ``top_k`` of the user's chunks most similar to ``query``.

        Only chunks from documents owned by ``user_id`` are searched. When
        ``topic_filter`` is given, only chunks mapped to at least one of the
        topics are returned; an empty ``topic_filter`` matches nothing.
        Scores are cosine similarities in [-1, 1], highest first.

        Raises:
            ValueError: for an empty query or invalid ids, ``top_k`` or
                ``min_score``.
            RetrievalError: if embedding the query or the search fails.
        """
        text = _validate_query(query)
        owner = _to_uuid(user_id, "user_id")
        top_k = _validate_top_k(top_k)
        topics = _validate_topic_filter(topic_filter)
        threshold = _validate_min_score(min_score)

        if topics is not None and not topics:
            return []

        try:
            query_embedding = await self.embedding_model.embed_query(text)
        except EmbeddingError as exc:
            logger.error("Query embedding failed: %s", exc)
            raise RetrievalError("Could not embed the search query.") from exc

        try:
            results = await self.vector_store.similarity_search(
                query_embedding,
                user_id=owner,
                top_k=top_k,
                topic_filter=topics,
                min_score=threshold,
            )
        except VectorStoreError as exc:
            logger.error("Vector similarity search failed: %s", exc)
            raise RetrievalError("Semantic search failed.") from exc

        chunks = [to_retrieved_chunk(r) for r in results]
        # The store already orders by similarity; enforce the contract here
        # in case another IVectorStore implementation does not.
        chunks.sort(key=lambda c: (-c.score, str(c.chunk_id)))
        chunks = chunks[:top_k]
        logger.debug(
            "Semantic search returned %d chunks (top_k=%d, topics=%s)",
            len(chunks),
            top_k,
            None if topics is None else len(topics),
        )
        return chunks

    async def _keyword_candidates(
        self,
        query: str,
        owner: uuid.UUID,
        topics: Optional[list[uuid.UUID]],
        top_k: int,
    ) -> Optional[list[RetrievedChunk]]:
        """Run keyword search; return ``None`` if it is unavailable or fails."""
        if self.keyword_searcher is None:
            return None
        try:
            hits = await self.keyword_searcher(
                query, user_id=owner, top_k=top_k, topic_filter=topics
            )
        except Exception as exc:  # noqa: BLE001 - degrade to semantic only
            logger.warning(
                "Keyword search failed; using semantic results only: %s",
                exc,
                exc_info=True,
            )
            return None
        return [keyword_hit_to_chunk(h) for h in hits]

    async def hybrid_search(
        self,
        query: str,
        user_id: IdLike,
        alpha: float = 0.5,
        topic_filter: Optional[Sequence[IdLike]] = None,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Return up to ``top_k`` chunks ranked by weighted RRF.

        ``top_k * 2`` candidates (capped at the stores' limit) are fetched
        from each method and fused with ``alpha / (k + rank_semantic) +
        (1 - alpha) / (k + rank_keyword)``. Returned scores are normalized
        to [0, 1]; per-method ranks and scores are in the chunk metadata
        (see ``backend.ai.retrieval.fusion``).

        A method with weight 0 is not run. If keyword search is not
        configured or fails, semantic results alone are used (logged as a
        warning on failure). The two searches run one after the other
        because they may share one ``AsyncSession``, which does not allow
        concurrent statements.

        Raises:
            ValueError: for invalid input, including ``alpha`` outside [0, 1].
            RetrievalError: if semantic search fails, or keyword-only search
                (``alpha == 0``) is requested but unavailable.
        """
        text = _validate_query(query)
        owner = _to_uuid(user_id, "user_id")
        top_k = _validate_top_k(top_k)
        topics = _validate_topic_filter(topic_filter)
        alpha = validate_alpha(alpha)

        if topics is not None and not topics:
            return []

        candidate_k = min(top_k * 2, MAX_TOP_K)

        keyword_results: Optional[list[RetrievedChunk]] = None
        if alpha < 1.0:
            keyword_results = await self._keyword_candidates(
                text, owner, topics, candidate_k
            )
            if keyword_results is None and alpha == 0.0:
                raise RetrievalError("Keyword search is unavailable.")

        if keyword_results is None:
            # Semantic only: fusion with weight 1 keeps the semantic order
            # and only re-scores by rank, so extra candidates are not needed.
            alpha = 1.0
            keyword_results = []
            candidate_k = top_k

        semantic_results: list[RetrievedChunk] = []
        if alpha > 0.0:
            semantic_results = await self.semantic_search(
                text,
                owner,
                topic_filter=topics,
                top_k=candidate_k,
            )

        fused = reciprocal_rank_fusion(
            semantic_results,
            keyword_results,
            alpha=alpha,
            k=self.rrf_k,
            top_k=top_k,
        )
        logger.debug(
            "Hybrid search fused %d semantic + %d keyword candidates into %d "
            "chunks (alpha=%.2f, top_k=%d)",
            len(semantic_results),
            len(keyword_results),
            len(fused),
            alpha,
            top_k,
        )
        return fused

    async def retrieve(
        self,
        query: str,
        user_id: IdLike,
        topic_filter: Optional[Sequence[IdLike]] = None,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Return up to ``top_k`` relevant chunks for ``query``.

        Runs hybrid search, re-ranks the fused candidates when a reranker
        is configured, then keeps the leading chunks that fit in
        ``max_context_tokens`` (see ``select_within_context``).

        Re-ranked chunks have a [0, 1] ``score`` (sigmoid of the
        cross-encoder logit) and ``rerank_score``, ``pre_rerank_rank`` and
        ``pre_rerank_score`` in metadata. If re-ranking fails, the fused
        order and scores are kept and a warning is logged.

        Raises:
            ValueError: for invalid input.
            RetrievalError: if hybrid search fails.
        """
        text = _validate_query(query)
        top_k = _validate_top_k(top_k)

        candidate_k = top_k
        if self.reranker is not None:
            candidate_k = min(top_k * self.rerank_candidate_multiplier, MAX_TOP_K)

        candidates = await self.hybrid_search(
            text, user_id, topic_filter=topic_filter, top_k=candidate_k
        )
        ranked = await self._rerank(text, candidates)
        selected = select_within_context(
            ranked, self.max_context_tokens, top_k=top_k
        )
        logger.debug(
            "Retrieve selected %d of %d candidates (top_k=%d, budget=%s)",
            len(selected),
            len(candidates),
            top_k,
            self.max_context_tokens,
        )
        return selected

    async def generate_with_citations(
        self,
        query: str,
        retrieved_chunks: Sequence[RetrievedChunk],
        system_prompt: Optional[str] = None,
    ) -> GeneratedResponse:
        """Answer ``query`` using only ``retrieved_chunks``, with citations.

        Chunks are numbered ``[1]..[n]`` in the given order. ``system_prompt``
        sets the task (assistant, quiz explanation, ...); grounding and
        citation rules are always appended (see ``rag_prompts``).

        With no chunks the LLM is not called and the not-available response
        (confidence 0) is returned. Markers that match no chunk are removed
        from the text and listed in ``invalid_citations``. ``confidence`` is
        computed by ``citations.compute_confidence``.

        Raises:
            ValueError: for an empty query.
            GenerationError: if no chat model is configured, the model call
                fails or the reply is empty. The message has no provider
                details; the cause is logged.
        """
        text = _validate_query(query)
        chunks = list(retrieved_chunks or [])
        if not chunks:
            logger.info("No retrieved chunks; returning not-available response")
            return not_available_response()
        if self.llm is None:
            raise GenerationError(MSG_NO_CHAT_MODEL)

        messages = build_rag_messages(
            text, chunks, system_prompt, max_tokens=self.max_context_tokens
        )
        try:
            reply = await self.llm.ainvoke(messages)
        except Exception as exc:  # noqa: BLE001 - provider errors vary
            logger.error("Chat model call failed: %s", exc, exc_info=True)
            raise GenerationError(MSG_GENERATION_FAILED) from exc

        raw_text = _message_text(reply).strip()
        if not raw_text:
            logger.error("Chat model returned an empty reply")
            raise GenerationError(MSG_GENERATION_FAILED)

        extraction = extract_citations(raw_text, len(chunks))
        if extraction.invalid_markers:
            logger.warning(
                "Dropped invalid citation markers %s (valid range 1..%d)",
                list(extraction.invalid_markers),
                len(chunks),
            )
        citations = build_citations(extraction.valid_markers, chunks)
        answer_available = bool(citations) or not says_not_available(
            extraction.text
        )
        confidence = compute_confidence(extraction, chunks)
        logger.debug(
            "Generated answer with %d citations (%d invalid), confidence %.3f",
            len(citations),
            len(extraction.invalid_markers),
            confidence,
        )
        return GeneratedResponse(
            text=extraction.text,
            citations=citations,
            confidence=confidence,
            invalid_citations=extraction.invalid_markers,
            answer_available=answer_available,
            raw_text=raw_text,
        )

    async def _rerank(
        self, query: str, candidates: list[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        """Re-rank ``candidates``; return them unchanged if that is not possible."""
        if self.reranker is None or not candidates:
            return candidates
        try:
            return await self.reranker.rerank(query, candidates)
        except Exception as exc:  # noqa: BLE001 - degrade to fused order
            logger.warning(
                "Re-ranking failed; using fused order: %s", exc, exc_info=True
            )
            return candidates

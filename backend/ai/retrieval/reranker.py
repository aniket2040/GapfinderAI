"""Re-ranking and context window selection for retrieval (pipeline steps 5-6).

Step 5, re-ranking: a cross-encoder reads each (query, chunk) pair together
and scores how well the chunk answers the query. This is slower than the
bi-encoder similarity used for search but more accurate, so it runs only on
the fused candidates from hybrid search.

``IReranker`` is the seam. ``CrossEncoderReranker`` uses a local
sentence-transformers ``CrossEncoder`` (``cross-encoder/ms-marco-MiniLM-L-6-v2``
by default). The model is loaded on first use and prediction runs in a
worker thread so it does not block the event loop.

Scores on re-ranked chunks:

* ``metadata["rerank_score"]``: the raw cross-encoder output. For the
  ms-marco models this is an unbounded logit.
* ``score``: the raw output mapped to [0, 1]. Logits go through the sigmoid
  ``1 / (1 + exp(-x))``, which keeps the order. A model configured to output
  probabilities already (``scores_are_logits=False``) is clamped to [0, 1].
* ``metadata["pre_rerank_rank"]`` (1-based) and
  ``metadata["pre_rerank_score"]``: the chunk's position and score before
  re-ranking.

Step 6, context window: ``select_within_context`` keeps chunks in ranked
order while their total token count fits a budget.

Requirements: 3.1 (quiz questions use the most relevant retrieved content).
"""

from __future__ import annotations

import asyncio
import dataclasses
import math
from abc import ABC, abstractmethod
from typing import Any, Optional, Sequence

from backend.ai.retrieval.types import RetrievedChunk
from backend.core.logging import get_logger

logger = get_logger(__name__)

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_MAX_CONTEXT_TOKENS = 4000
# English text averages about 0.75 words per token.
TOKENS_PER_WORD = 4 / 3

__all__ = [
    "DEFAULT_MAX_CONTEXT_TOKENS",
    "DEFAULT_RERANKER_MODEL",
    "CrossEncoderReranker",
    "IReranker",
    "RerankError",
    "apply_rerank_scores",
    "estimate_tokens",
    "get_reranker",
    "select_within_context",
    "sigmoid",
]


class RerankError(Exception):
    """The re-ranking model could not be loaded or failed to score."""


def sigmoid(x: float) -> float:
    """Numerically stable logistic function, mapping a logit to (0, 1)."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #


def apply_rerank_scores(
    chunks: Sequence[RetrievedChunk],
    raw_scores: Sequence[float],
    *,
    scores_are_logits: bool = True,
    model_name: Optional[str] = None,
) -> list[RetrievedChunk]:
    """Re-order ``chunks`` by ``raw_scores`` (one per chunk, higher is better).

    Ties keep the input order. See the module docstring for the score and
    metadata fields set on each chunk.

    Raises:
        RerankError: if the score count does not match or a score is not a
            finite number.
    """
    if len(raw_scores) != len(chunks):
        raise RerankError(
            f"expected {len(chunks)} re-rank scores, got {len(raw_scores)}"
        )
    scored: list[tuple[float, int, RetrievedChunk]] = []
    for position, (chunk, raw) in enumerate(zip(chunks, raw_scores)):
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise RerankError(f"re-rank score {raw!r} is not a number") from exc
        if not math.isfinite(value):
            raise RerankError(f"re-rank score {value!r} is not finite")
        scored.append((value, position, chunk))

    scored.sort(key=lambda item: (-item[0], item[1]))

    results = []
    for value, position, chunk in scored:
        normalized = sigmoid(value) if scores_are_logits else min(max(value, 0.0), 1.0)
        metadata = dict(chunk.metadata)
        metadata.update(
            {
                "reranked": True,
                "rerank_score": value,
                "pre_rerank_rank": position + 1,
                "pre_rerank_score": chunk.score,
            }
        )
        if model_name:
            metadata["rerank_model"] = model_name
        results.append(dataclasses.replace(chunk, score=normalized, metadata=metadata))
    return results


def estimate_tokens(chunk: RetrievedChunk) -> int:
    """Token count of a chunk for context budgeting.

    Uses ``metadata["token_count"]`` when it is a non-negative integer,
    otherwise estimates ``ceil(words * 4 / 3)`` from the content.
    """
    count = chunk.metadata.get("token_count")
    if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
        return count
    return math.ceil(len(chunk.content.split()) * TOKENS_PER_WORD)


def select_within_context(
    chunks: Sequence[RetrievedChunk],
    max_context_tokens: Optional[int],
    *,
    top_k: Optional[int] = None,
) -> list[RetrievedChunk]:
    """Return the leading chunks, in order, that fit ``max_context_tokens``.

    At most ``top_k`` chunks are considered. Selection stops at the first
    chunk that would push the total over the budget, so a lower-ranked
    chunk never displaces a higher-ranked one. ``None`` means no budget.

    If the first chunk alone exceeds the budget, it is still returned on
    its own, with ``metadata["exceeds_context_budget"] = True``: retrieval
    then never comes back empty while relevant content exists, and the
    caller (generation) can truncate that chunk's text. A warning is logged.

    Raises:
        ValueError: if ``max_context_tokens`` or ``top_k`` is not positive.
    """
    if max_context_tokens is not None and (
        isinstance(max_context_tokens, bool)
        or not isinstance(max_context_tokens, int)
        or max_context_tokens < 1
    ):
        raise ValueError("max_context_tokens must be a positive integer")
    if top_k is not None and (
        isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1
    ):
        raise ValueError("top_k must be a positive integer")

    candidates = list(chunks if top_k is None else chunks[:top_k])
    if max_context_tokens is None or not candidates:
        return candidates

    selected: list[RetrievedChunk] = []
    used = 0
    for chunk in candidates:
        tokens = estimate_tokens(chunk)
        if used + tokens > max_context_tokens:
            break
        selected.append(chunk)
        used += tokens

    if not selected:
        first = candidates[0]
        logger.warning(
            "Top chunk %s has %d tokens, over the %d-token context budget; "
            "returning it alone",
            first.chunk_id,
            estimate_tokens(first),
            max_context_tokens,
        )
        metadata = dict(first.metadata)
        metadata["exceeds_context_budget"] = True
        return [dataclasses.replace(first, metadata=metadata)]
    return selected


# --------------------------------------------------------------------------- #
# Interface
# --------------------------------------------------------------------------- #


class IReranker(ABC):
    """Scores (query, passage) pairs and re-orders retrieved chunks."""

    model_name: str = ""
    # True if ``score`` returns logits (normalized with a sigmoid).
    scores_are_logits: bool = True

    @abstractmethod
    async def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Return one relevance score per passage, higher is more relevant.

        Raises:
            RerankError: if the model fails.
        """

    async def rerank(
        self, query: str, chunks: Sequence[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        """Return ``chunks`` re-ordered by cross-encoder relevance to ``query``.

        Raises:
            RerankError: if scoring fails or returns unusable scores.
        """
        if not chunks:
            return []
        raw = await self.score(query, [c.content for c in chunks])
        return apply_rerank_scores(
            chunks,
            raw,
            scores_are_logits=self.scores_are_logits,
            model_name=self.model_name or None,
        )


# --------------------------------------------------------------------------- #
# sentence-transformers cross-encoder
# --------------------------------------------------------------------------- #


class CrossEncoderReranker(IReranker):
    """Re-ranker backed by a sentence-transformers ``CrossEncoder``.

    ``model`` can be passed in (tests use a fake with a ``predict`` method);
    otherwise the named model is loaded, and downloaded if not cached, on
    the first call.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        *,
        batch_size: int = 32,
        max_length: Optional[int] = 512,
        device: Optional[str] = None,
        scores_are_logits: bool = True,
        model: Any = None,
    ) -> None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if max_length is not None and max_length < 1:
            raise ValueError("max_length must be positive")
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.scores_are_logits = scores_are_logits
        self._device = device
        self._model = model
        self._load_lock = asyncio.Lock()

    async def score(self, query: str, passages: Sequence[str]) -> list[float]:
        items = list(passages)
        if not items:
            return []
        model = await self._get_model()
        pairs = [(query, passage) for passage in items]
        scores = await asyncio.to_thread(self._predict, model, pairs)
        if len(scores) != len(items):
            raise RerankError(
                f"cross-encoder returned {len(scores)} scores for {len(items)} pairs"
            )
        return scores

    async def _get_model(self) -> Any:
        if self._model is None:
            async with self._load_lock:
                if self._model is None:
                    self._model = await asyncio.to_thread(self._load_model)
        return self._model

    def _load_model(self) -> Any:
        try:
            from sentence_transformers import CrossEncoder

            return CrossEncoder(
                self.model_name, max_length=self.max_length, device=self._device
            )
        except Exception as exc:  # ImportError, download or load failures
            raise RerankError(
                f"could not load cross-encoder {self.model_name!r}: {exc!r}"
            ) from exc

    def _predict(self, model: Any, pairs: list[tuple[str, str]]) -> list[float]:
        try:
            output = model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        except Exception as exc:
            raise RerankError(f"cross-encoder prediction failed: {exc!r}") from exc
        try:
            return [float(v) for v in output]
        except (TypeError, ValueError) as exc:
            raise RerankError("cross-encoder returned non-scalar scores") from exc


def get_reranker(settings: Any = None) -> Optional[IReranker]:
    """Build the re-ranker from settings, or ``None`` if it is disabled.

    Uses ``RERANKER_ENABLED``, ``RERANKER_MODEL``, ``RERANKER_BATCH_SIZE``
    and ``RERANKER_MAX_LENGTH``. The model itself loads on first use.
    """
    if settings is None:
        from backend.core.config import settings as app_settings

        settings = app_settings
    if not getattr(settings, "RERANKER_ENABLED", True):
        return None
    return CrossEncoderReranker(
        model_name=getattr(settings, "RERANKER_MODEL", DEFAULT_RERANKER_MODEL),
        batch_size=getattr(settings, "RERANKER_BATCH_SIZE", 32),
        max_length=getattr(settings, "RERANKER_MAX_LENGTH", 512),
    )

"""Weighted reciprocal rank fusion (RRF) of semantic and keyword results.

This is step 4 of the RAG retrieval pipeline (design "3. RAG Engine
Component"). Semantic scores are cosine similarities and keyword scores are
normalized ``ts_rank_cd`` values; the two scales are not comparable, so the
results are fused by rank, not by raw score.

For a chunk at 1-based rank ``r_s`` in the semantic list and ``r_k`` in the
keyword list, the fused RRF score is::

    rrf = alpha / (k + r_s) + (1 - alpha) / (k + r_k)

A term is 0 when the chunk is missing from that list. ``alpha`` weights
semantic against keyword search (1.0 = semantic only, 0.0 = keyword only)
and ``k`` (default 60, from Cormack et al. 2009) damps the advantage of the
very top ranks.

Normalization: the largest possible ``rrf`` is ``1 / (k + 1)`` (rank 1 in
both lists), so the returned ``score`` is ``rrf * (k + 1)``, in [0, 1].
This is an absolute scale: 1.0 means "ranked first by every weighted
method", and scores are comparable across queries with the same ``k``. A
chunk found by only one method scores at most that method's weight.

The fusion functions are pure: no I/O and no dependence on input order
beyond the ranks themselves.

Requirements: 3.1.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from backend.ai.retrieval.types import RetrievedChunk

DEFAULT_RRF_K = 60

__all__ = [
    "DEFAULT_RRF_K",
    "reciprocal_rank_fusion",
    "validate_alpha",
    "validate_rrf_k",
]


def validate_alpha(alpha: float) -> float:
    """Return ``alpha`` as a float, or raise ``ValueError`` if not in [0, 1]."""
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise ValueError("alpha must be a number")
    alpha = float(alpha)
    if not 0.0 <= alpha <= 1.0:  # also rejects NaN
        raise ValueError("alpha must be between 0 and 1")
    return alpha


def validate_rrf_k(k: int) -> int:
    """Return ``k``, or raise ``ValueError`` if it is not a non-negative int."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError("rrf_k must be a non-negative integer")
    return k


@dataclass
class _Candidate:
    semantic: Optional[RetrievedChunk] = None
    keyword: Optional[RetrievedChunk] = None
    semantic_rank: Optional[int] = None
    keyword_rank: Optional[int] = None
    rrf: float = 0.0
    topic_ids: dict[uuid.UUID, None] = field(default_factory=dict)

    @property
    def best_rank(self) -> int:
        ranks = [r for r in (self.semantic_rank, self.keyword_rank) if r]
        return min(ranks)

    @property
    def primary(self) -> RetrievedChunk:
        # Prefer the semantic copy for content/document details; both copies
        # describe the same stored chunk.
        return self.semantic or self.keyword  # type: ignore[return-value]


def _rank_unique(chunks: Sequence[RetrievedChunk]) -> list[tuple[int, RetrievedChunk]]:
    """Assign 1-based ranks, keeping only the first (best) copy of each chunk."""
    seen: set[uuid.UUID] = set()
    ranked: list[tuple[int, RetrievedChunk]] = []
    for chunk in chunks:
        if chunk.chunk_id in seen:
            continue
        seen.add(chunk.chunk_id)
        ranked.append((len(ranked) + 1, chunk))
    return ranked


def _merge_metadata(c: _Candidate, k: int) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    # Keyword metadata fills only keys the semantic copy lacks.
    for source in (c.semantic, c.keyword):
        if source is not None:
            for key, value in source.metadata.items():
                metadata.setdefault(key, value)

    if c.semantic is not None and c.keyword is not None:
        method = "hybrid"
    elif c.semantic is not None:
        method = "semantic"
    else:
        method = "keyword"
    metadata.update(
        {
            "retrieval_method": method,
            "semantic_rank": c.semantic_rank,
            "semantic_score": None if c.semantic is None else c.semantic.score,
            "keyword_rank": c.keyword_rank,
            "keyword_score": None if c.keyword is None else c.keyword.score,
            "rrf_score": c.rrf,
            "rrf_k": k,
        }
    )
    return metadata


def reciprocal_rank_fusion(
    semantic_results: Sequence[RetrievedChunk],
    keyword_results: Sequence[RetrievedChunk],
    *,
    alpha: float = 0.5,
    k: int = DEFAULT_RRF_K,
    top_k: Optional[int] = None,
) -> list[RetrievedChunk]:
    """Fuse two ranked result lists with weighted RRF.

    Each input list must be ordered best first; its position is its rank.
    Chunks are de-duplicated by ``chunk_id`` (within and across lists).
    Every returned chunk has ``score`` = normalized fused score in [0, 1]
    and metadata recording ``retrieval_method`` (``semantic``, ``keyword``
    or ``hybrid``), each method's rank and original score, the raw
    ``rrf_score`` and ``rrf_k``. Chunks whose fused score is 0 (found only
    by a method with weight 0) are dropped.

    Results are ordered by fused score, then best single-method rank, then
    chunk id, and cut to ``top_k`` when given.
    """
    alpha = validate_alpha(alpha)
    k = validate_rrf_k(k)
    if top_k is not None and (
        isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1
    ):
        raise ValueError("top_k must be a positive integer")

    candidates: dict[uuid.UUID, _Candidate] = {}
    for weight, results, kind in (
        (alpha, semantic_results, "semantic"),
        (1.0 - alpha, keyword_results, "keyword"),
    ):
        for rank, chunk in _rank_unique(results):
            cand = candidates.setdefault(chunk.chunk_id, _Candidate())
            setattr(cand, kind, chunk)
            setattr(cand, f"{kind}_rank", rank)
            cand.rrf += weight / (k + rank)
            for topic_id in chunk.topic_ids:
                cand.topic_ids[topic_id] = None

    max_rrf = 1.0 / (k + 1)
    fused: list[tuple[float, int, str, RetrievedChunk]] = []
    for chunk_id, cand in candidates.items():
        if cand.rrf <= 0.0:
            continue
        score = min(1.0, cand.rrf / max_rrf)
        primary = cand.primary
        fused.append(
            (
                score,
                cand.best_rank,
                str(chunk_id),
                RetrievedChunk(
                    chunk_id=chunk_id,
                    document_id=primary.document_id,
                    content=primary.content,
                    score=score,
                    metadata=_merge_metadata(cand, k),
                    chunk_index=primary.chunk_index
                    if primary.chunk_index is not None
                    else (cand.keyword.chunk_index if cand.keyword else None),
                    topic_ids=tuple(cand.topic_ids),
                ),
            )
        )

    fused.sort(key=lambda item: (-item[0], item[1], item[2]))
    chunks = [item[3] for item in fused]
    return chunks if top_k is None else chunks[:top_k]

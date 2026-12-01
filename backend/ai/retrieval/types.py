"""Result type shared by the RAG retrieval strategies.

Semantic search (``backend.ai.rag_engine``), keyword search
(``backend.ai.retrieval.keyword_search``) and the later fusion and
re-ranking steps all return ``RetrievedChunk`` objects, so their results can
be merged and compared.

``score`` is strategy-specific: cosine similarity for semantic search, a
full-text rank for keyword search, a fused or re-ranked score later on.
Higher always means more relevant.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass(frozen=True)
class RetrievedChunk:
    """A content chunk returned by retrieval, with its relevance score."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    content: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)
    chunk_index: Optional[int] = None
    topic_ids: tuple[uuid.UUID, ...] = ()

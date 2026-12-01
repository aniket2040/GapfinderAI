"""Keyword search over content chunks with PostgreSQL full-text search.

This is step 3 of the RAG retrieval pipeline (design "3. RAG Engine
Component"). Semantic search (step 2) and hybrid fusion (step 4) live
elsewhere; this module only finds and scores keyword matches.

How a search works:

1. ``extract_keywords`` turns the free-text query into a list of search
   terms: lowercased runs of letters/digits, with English stopwords,
   duplicates and over-long tokens removed.
2. The terms are joined with ``|`` (OR) into a ``to_tsquery`` string. OR
   keeps recall high, which suits hybrid search; chunks that match more
   terms still rank higher. Terms contain only letters and digits, so they
   cannot inject tsquery operators, and the string is sent as a bound
   parameter.
3. ``build_keyword_query`` matches ``to_tsvector('english', content)``
   against that tsquery. The expression is written exactly like the GIN
   index ``ix_content_chunks_content_fts`` (migration 0001) so PostgreSQL
   can use the index. Results are limited to the user's documents and,
   optionally, to chunks mapped to the given topics.

Scoring (read before comparing scores):
    Scores come from ``ts_rank_cd`` (cover density ranking) with
    normalization flags ``1 | 32``: the rank is divided by
    ``1 + log(document length)`` and then mapped to ``rank / (rank + 1)``,
    giving values in [0, 1). This is NOT BM25. ``ts_rank_cd`` has no
    inverse document frequency term and no BM25 term-frequency saturation
    (k1) or length normalization (b) parameters. It plays the same role as
    BM25 here (lexical relevance) and the scores are only meaningful for
    ordering results within one query. Hybrid fusion should use ranks
    (reciprocal rank fusion), not raw scores. ``SCORING_METHOD`` names the
    method for callers that record it.

Requirements: 3.1.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from sqlalchemy import Select, exists, func, literal_column, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.core.logging import get_logger
from backend.models.document import ContentChunk, Document, DocumentType
from backend.models.topic import TopicContentMapping

logger = get_logger(__name__)

# Text search configuration. Must match the GIN index expression
# ``to_tsvector('english', content)`` or the index is not used. It is a
# constant, so it is rendered as a SQL literal rather than a bind parameter
# (a parameter would stop the planner from matching the index expression).
TS_CONFIG = "english"

SCORING_METHOD = "ts_rank_cd"
# 1: divide by 1 + log(document length); 32: rank / (rank + 1).
RANK_NORMALIZATION = 1 | 32

MAX_TOP_K = 1000
MAX_QUERY_TERMS = 32
MAX_TERM_LENGTH = 64

# Letters and digits only (Unicode aware); everything else separates terms.
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

# Common English function words. PostgreSQL's english configuration also
# drops its own stopwords; filtering here lets an all-stopword query return
# early instead of sending an empty tsquery.
STOPWORDS: frozenset[str] = frozenset(
    """
    a about above after again against all am an and any are as at be because
    been before being below between both but by can could did do does doing
    down during each few for from further had has have having he her here hers
    herself him himself his how i if in into is it its itself just me more
    most my myself no nor not now of off on once only or other our ours
    ourselves out over own s same she should so some such t than that the
    their theirs them themselves then there these they this those through to
    too under until up very was we were what when where which while who whom
    why will with would you your yours yourself yourselves
    """.split()
)


class KeywordSearchError(ValueError):
    """Invalid input to keyword search."""


@dataclass(frozen=True)
class KeywordSearchHit:
    """A chunk matched by keyword search.

    ``score`` is a normalized ``ts_rank_cd`` value in [0, 1), not a BM25
    score; see the module docstring.
    """

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    chunk_index: int
    content: str
    score: float
    document_type: DocumentType
    file_name: str
    token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Keyword extraction and query building (pure; no database access)
# --------------------------------------------------------------------------- #


def extract_keywords(query: str, *, max_terms: int = MAX_QUERY_TERMS) -> list[str]:
    """Return the search terms of ``query`` in first-seen order.

    Terms are lowercased runs of letters and digits. Stopwords, duplicates
    and terms longer than ``MAX_TERM_LENGTH`` are dropped, and at most
    ``max_terms`` terms are kept.
    """
    if not isinstance(query, str):
        raise KeywordSearchError("query must be a string.")
    terms: list[str] = []
    seen: set[str] = set()
    for match in _TOKEN_RE.finditer(query.lower()):
        term = match.group()
        if term in STOPWORDS or len(term) > MAX_TERM_LENGTH or term in seen:
            continue
        seen.add(term)
        terms.append(term)
        if len(terms) >= max_terms:
            break
    return terms


def build_tsquery_text(keywords: Sequence[str]) -> str:
    """Join keywords into an OR ``to_tsquery`` string, e.g. ``'a | b'``.

    Raises ``KeywordSearchError`` if a keyword contains anything other than
    letters and digits, since such input could carry tsquery operators.
    """
    if not keywords:
        raise KeywordSearchError("At least one keyword is required.")
    for term in keywords:
        if not isinstance(term, str) or not _TOKEN_RE.fullmatch(term):
            raise KeywordSearchError(f"Invalid keyword: {term!r}")
    return " | ".join(keywords)


def _ts_config():
    return literal_column(f"'{TS_CONFIG}'")


def build_keyword_query(
    tsquery_text: str,
    *,
    user_id: uuid.UUID,
    top_k: int,
    topic_filter: Optional[Sequence[uuid.UUID]] = None,
) -> Select:
    """Build the full-text search query for one user's chunks.

    ``tsquery_text`` and every filter value are bound parameters.
    """
    document_vector = func.to_tsvector(_ts_config(), ContentChunk.content)
    ts_query = func.to_tsquery(_ts_config(), tsquery_text)
    score = func.ts_rank_cd(document_vector, ts_query, RANK_NORMALIZATION)
    stmt = (
        select(
            ContentChunk.id.label("chunk_id"),
            ContentChunk.document_id,
            ContentChunk.chunk_index,
            ContentChunk.content,
            ContentChunk.token_count,
            ContentChunk.metadata_.label("metadata"),
            Document.document_type,
            Document.file_name,
            score.label("score"),
        )
        .join(Document, Document.id == ContentChunk.document_id)
        .where(Document.user_id == user_id)
        .where(document_vector.bool_op("@@")(ts_query))
    )
    if topic_filter is not None:
        # EXISTS so a chunk mapped to several requested topics appears once.
        stmt = stmt.where(
            exists().where(
                TopicContentMapping.chunk_id == ContentChunk.id,
                TopicContentMapping.topic_id.in_(list(topic_filter)),
            )
        )
    return stmt.order_by(score.desc(), ContentChunk.id).limit(top_k)


def _validate_top_k(top_k: int) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise KeywordSearchError("top_k must be a positive integer.")
    if top_k > MAX_TOP_K:
        raise KeywordSearchError(f"top_k must be at most {MAX_TOP_K}.")
    return top_k


# --------------------------------------------------------------------------- #
# Search
# --------------------------------------------------------------------------- #


async def keyword_search(
    session: AsyncSession,
    query: str,
    *,
    user_id: uuid.UUID,
    top_k: int = 5,
    topic_filter: Optional[Sequence[uuid.UUID]] = None,
) -> list[KeywordSearchHit]:
    """Return up to ``top_k`` of the user's chunks matching ``query``.

    Results are ordered by descending score, ties broken by chunk id.
    A query with no usable keywords, or an empty ``topic_filter``, returns
    an empty list without querying the database.
    """
    _validate_top_k(top_k)
    if topic_filter is not None and len(topic_filter) == 0:
        return []
    keywords = extract_keywords(query)
    if not keywords:
        return []
    stmt = build_keyword_query(
        build_tsquery_text(keywords),
        user_id=user_id,
        top_k=top_k,
        topic_filter=topic_filter,
    )
    rows = (await session.execute(stmt)).mappings().all()
    hits = [
        KeywordSearchHit(
            chunk_id=row["chunk_id"],
            document_id=row["document_id"],
            chunk_index=row["chunk_index"],
            content=row["content"],
            score=float(row["score"]),
            document_type=row["document_type"],
            file_name=row["file_name"],
            token_count=row["token_count"],
            metadata=dict(row["metadata"] or {}),
        )
        for row in rows
    ]
    logger.debug(
        "keyword_search returned %d hits for %d terms", len(hits), len(keywords)
    )
    return hits

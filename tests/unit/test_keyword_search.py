"""Tests for PostgreSQL full-text keyword search (task 9.2, Req 3.1).

Keyword extraction and SQL construction are tested without a database by
compiling against the postgresql dialect. ``TestLiveKeywordSearch`` runs the
query on a real PostgreSQL and is skipped when none is reachable.
"""

import uuid

import pytest
from sqlalchemy.dialects import postgresql

from backend.ai.retrieval.keyword_search import (
    MAX_QUERY_TERMS,
    MAX_TOP_K,
    RANK_NORMALIZATION,
    KeywordSearchError,
    build_keyword_query,
    build_tsquery_text,
    extract_keywords,
    keyword_search,
)


def _compile(stmt):
    return stmt.compile(dialect=postgresql.dialect())


# --------------------------------------------------------------------------- #
# Keyword extraction
# --------------------------------------------------------------------------- #


class TestExtractKeywords:
    def test_lowercases_and_drops_stopwords(self):
        assert extract_keywords("What is the Chain Rule in calculus?") == [
            "chain",
            "rule",
            "calculus",
        ]

    def test_strips_tsquery_operators_and_punctuation(self):
        assert extract_keywords("integration & (parts) | !limits:* <-> 'x'") == [
            "integration",
            "parts",
            "limits",
            "x",
        ]

    def test_deduplicates_preserving_order(self):
        assert extract_keywords("Newton newton laws NEWTON laws") == ["newton", "laws"]

    def test_keeps_digits_and_unicode_letters(self):
        assert extract_keywords("Schrödinger equation 2024") == [
            "schrödinger",
            "equation",
            "2024",
        ]

    def test_underscore_splits_terms(self):
        assert extract_keywords("snake_case") == ["snake", "case"]

    @pytest.mark.parametrize("query", ["", "   ", "the of and", "?!*&|"])
    def test_no_usable_terms(self, query):
        assert extract_keywords(query) == []

    def test_caps_number_of_terms(self):
        query = " ".join(f"term{i}" for i in range(MAX_QUERY_TERMS + 10))
        assert len(extract_keywords(query)) == MAX_QUERY_TERMS

    def test_drops_overlong_terms(self):
        assert extract_keywords("x" * 65 + " short") == ["short"]

    def test_rejects_non_string(self):
        with pytest.raises(KeywordSearchError):
            extract_keywords(None)  # type: ignore[arg-type]


class TestBuildTsqueryText:
    def test_joins_with_or(self):
        assert build_tsquery_text(["chain", "rule"]) == "chain | rule"

    def test_single_term(self):
        assert build_tsquery_text(["calculus"]) == "calculus"

    def test_empty_rejected(self):
        with pytest.raises(KeywordSearchError):
            build_tsquery_text([])

    @pytest.mark.parametrize("bad", ["a&b", "x:*", "a b", "!x", "'x'", ""])
    def test_rejects_operator_characters(self, bad):
        with pytest.raises(KeywordSearchError):
            build_tsquery_text(["ok", bad])


# --------------------------------------------------------------------------- #
# SQL construction
# --------------------------------------------------------------------------- #


class TestBuildKeywordQuery:
    def test_uses_index_expression_and_rank(self):
        user_id = uuid.uuid4()
        compiled = _compile(
            build_keyword_query("chain | rule", user_id=user_id, top_k=7)
        )
        sql = str(compiled)
        # Same expression as ix_content_chunks_content_fts, config as literal.
        assert "to_tsvector('english', content_chunks.content)" in sql
        assert "to_tsquery('english', %(to_tsquery_1)s)" in sql
        assert " @@ " in sql
        assert "ts_rank_cd(" in sql
        assert "documents.user_id = %(user_id_1)s" in sql
        assert "ORDER BY" in sql and "DESC" in sql
        assert "LIMIT %(param_1)s" in sql
        assert "EXISTS" not in sql
        params = compiled.params
        assert params["to_tsquery_1"] == "chain | rule"
        assert params["user_id_1"] == user_id
        assert params["param_1"] == 7
        assert RANK_NORMALIZATION in params.values()

    def test_query_text_is_bound_not_inlined(self):
        malicious = "x'); DROP TABLE users; --"
        sql = str(_compile(build_keyword_query(malicious, user_id=uuid.uuid4(), top_k=1)))
        assert "DROP TABLE" not in sql

    def test_topic_filter_adds_exists_subquery(self):
        topics = [uuid.uuid4(), uuid.uuid4()]
        compiled = _compile(
            build_keyword_query(
                "chain", user_id=uuid.uuid4(), top_k=3, topic_filter=topics
            )
        )
        sql = str(compiled)
        assert "EXISTS (SELECT" in sql
        assert "topic_content_mappings.chunk_id = content_chunks.id" in sql
        assert "topic_content_mappings.topic_id IN" in sql
        assert set(topics) <= set(_flatten(compiled.params.values()))


def _flatten(values):
    for v in values:
        if isinstance(v, (list, tuple)):
            yield from v
        else:
            yield v


# --------------------------------------------------------------------------- #
# keyword_search short-circuits and validation (no database round trip)
# --------------------------------------------------------------------------- #


class _NoDbSession:
    async def execute(self, *args, **kwargs):  # pragma: no cover - must not run
        raise AssertionError("database should not be queried")


class TestKeywordSearchGuards:
    async def test_stopword_only_query_returns_empty(self):
        assert await keyword_search(_NoDbSession(), "the of", user_id=uuid.uuid4()) == []

    async def test_empty_topic_filter_returns_empty(self):
        result = await keyword_search(
            _NoDbSession(), "calculus", user_id=uuid.uuid4(), topic_filter=[]
        )
        assert result == []

    @pytest.mark.parametrize("top_k", [0, -1, MAX_TOP_K + 1, True, 2.5])
    async def test_invalid_top_k(self, top_k):
        with pytest.raises(KeywordSearchError):
            await keyword_search(
                _NoDbSession(), "calculus", user_id=uuid.uuid4(), top_k=top_k
            )


# --------------------------------------------------------------------------- #
# Live PostgreSQL
# --------------------------------------------------------------------------- #


@pytest.fixture
async def pg_session():
    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

    from backend.core.config import settings
    from backend.database.base import Base

    engine = create_async_engine(settings.DATABASE_URL)
    async with engine.connect() as conn:
        trans = await conn.begin()
        await conn.run_sync(Base.metadata.create_all)
        db = AsyncSession(bind=conn, expire_on_commit=False)
        try:
            yield db
        finally:
            await db.close()
            await trans.rollback()
    await engine.dispose()


@pytest.mark.requires_db
class TestLiveKeywordSearch:
    async def _seed(self, db):
        from backend.models import ContentChunk, Document, Topic, TopicContentMapping, User
        from backend.models.document import DocumentType
        from backend.models.topic import MappingMethod

        users = [
            User(id=uuid.uuid4(), email=f"{uuid.uuid4().hex}@t.io",
                 password_hash="x", full_name=n)
            for n in ("A", "B")
        ]
        db.add_all(users)
        await db.flush()
        docs = [
            Document(id=uuid.uuid4(), user_id=u.id, file_name=f"{i}.pdf",
                     file_path=f"k{i}", file_size=1, mime_type="application/pdf",
                     document_type=DocumentType.NOTES)
            for i, u in enumerate(users)
        ]
        db.add_all(docs)
        await db.flush()
        texts = [
            (docs[0], "The chain rule differentiates composite functions. "
                      "Chain rule examples use derivatives."),
            (docs[0], "Integration by parts reverses the product rule."),
            (docs[0], "Photosynthesis converts light into chemical energy."),
            (docs[1], "Chain rule notes belonging to another user."),
        ]
        chunks = [
            ContentChunk(id=uuid.uuid4(), document_id=d.id, chunk_index=i,
                         content=t, content_hash="h" * 64, token_count=10)
            for i, (d, t) in enumerate(texts)
        ]
        db.add_all(chunks)
        topic = Topic(id=uuid.uuid4(), user_id=users[0].id, name="Integration")
        db.add(topic)
        await db.flush()
        db.add(TopicContentMapping(topic_id=topic.id, chunk_id=chunks[1].id,
                                   confidence_score=0.9,
                                   mapping_method=MappingMethod.KEYWORD))
        await db.flush()
        return users, chunks, topic

    async def test_ranks_user_scoped_matches(self, pg_session):
        users, chunks, _ = await self._seed(pg_session)
        hits = await keyword_search(
            pg_session, "chain rule differentiation", user_id=users[0].id, top_k=10
        )
        ids = [h.chunk_id for h in hits]
        # Stemming matches "differentiates"; other user's chunk excluded;
        # photosynthesis chunk does not match.
        assert ids[0] == chunks[0].id
        assert chunks[1].id in ids  # matches "rule"
        assert chunks[2].id not in ids and chunks[3].id not in ids
        assert all(0 <= h.score < 1 for h in hits)
        assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)

    async def test_topic_filter(self, pg_session):
        users, chunks, topic = await self._seed(pg_session)
        hits = await keyword_search(
            pg_session, "rule", user_id=users[0].id, topic_filter=[topic.id]
        )
        assert [h.chunk_id for h in hits] == [chunks[1].id]

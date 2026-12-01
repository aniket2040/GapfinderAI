"""Unit tests for hybrid search with reciprocal rank fusion (task 9.3).

``reciprocal_rank_fusion`` is tested directly as a pure function. The
engine's ``hybrid_search`` is tested with the in-memory embedding model and
vector store from ``test_rag_semantic_search`` and an in-memory keyword
searcher with the ``keyword_search`` signature.
"""

import random
import uuid

import pytest

from backend.ai.rag_engine import RAGEngine, RetrievalError
from backend.ai.retrieval.fusion import DEFAULT_RRF_K, reciprocal_rank_fusion
from backend.ai.retrieval.keyword_search import KeywordSearchHit
from backend.ai.retrieval.types import RetrievedChunk
from backend.models.document import DocumentType
from tests.unit.test_rag_semantic_search import (
    InMemoryVectorStore,
    LetterEmbeddingModel,
)

USER = uuid.uuid4()


def _chunk(chunk_id: uuid.UUID, score: float = 0.5, **metadata) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=uuid.uuid4(),
        content=f"content {chunk_id}",
        score=score,
        metadata=metadata,
        chunk_index=0,
    )


# --------------------------------------------------------------------------- #
# Pure fusion
# --------------------------------------------------------------------------- #


def test_chunk_in_both_lists_ranks_first_and_is_merged():
    # a and c tie (same fused score and best rank), so the chunk id string
    # breaks the tie; fixed ids make a sort before c.
    a, c = sorted((uuid.uuid4(), uuid.uuid4()), key=str)
    b = uuid.uuid4()
    semantic = [_chunk(a, 0.9, file_name="s.pdf"), _chunk(b, 0.8)]
    keyword = [_chunk(c, 0.7), _chunk(b, 0.3, file_name="k.pdf", extra=1)]

    fused = reciprocal_rank_fusion(semantic, keyword, alpha=0.5)

    assert [r.chunk_id for r in fused] == [b, a, c]
    top = fused[0]
    assert top.metadata["retrieval_method"] == "hybrid"
    assert top.metadata["semantic_rank"] == 2
    assert top.metadata["keyword_rank"] == 2
    assert top.metadata["semantic_score"] == 0.8
    assert top.metadata["keyword_score"] == 0.3
    # Keyword metadata only fills keys the semantic copy lacks.
    assert top.metadata["extra"] == 1
    assert fused[1].metadata["retrieval_method"] == "semantic"
    assert fused[1].metadata["keyword_rank"] is None
    assert fused[2].metadata["retrieval_method"] == "keyword"
    k = DEFAULT_RRF_K
    assert top.metadata["rrf_score"] == pytest.approx(0.5 / (k + 2) * 2)
    assert top.score == pytest.approx((k + 1) / (k + 2))


def test_top_in_both_lists_scores_one():
    a = uuid.uuid4()
    fused = reciprocal_rank_fusion([_chunk(a)], [_chunk(a)], alpha=0.3)
    assert fused[0].score == pytest.approx(1.0)


def test_alpha_weights_methods():
    s, kw = uuid.uuid4(), uuid.uuid4()
    semantic, keyword = [_chunk(s)], [_chunk(kw)]
    assert reciprocal_rank_fusion(semantic, keyword, alpha=0.8)[0].chunk_id == s
    assert reciprocal_rank_fusion(semantic, keyword, alpha=0.2)[0].chunk_id == kw
    # A method with weight 0 contributes no chunks.
    only = reciprocal_rank_fusion(semantic, keyword, alpha=1.0)
    assert [r.chunk_id for r in only] == [s]


def test_duplicates_within_a_list_keep_best_rank():
    a, b = uuid.uuid4(), uuid.uuid4()
    fused = reciprocal_rank_fusion(
        [_chunk(a), _chunk(a), _chunk(b)], [], alpha=1.0
    )
    assert [r.chunk_id for r in fused] == [a, b]
    assert fused[1].metadata["semantic_rank"] == 2


def test_top_k_and_empty_inputs():
    ids = [uuid.uuid4() for _ in range(5)]
    assert reciprocal_rank_fusion([], []) == []
    fused = reciprocal_rank_fusion([_chunk(i) for i in ids], [], top_k=2)
    assert [r.chunk_id for r in fused] == ids[:2]


@pytest.mark.parametrize(
    "kwargs",
    [{"alpha": -0.1}, {"alpha": 1.5}, {"alpha": float("nan")}, {"alpha": True},
     {"k": -1}, {"top_k": 0}],
)
def test_invalid_fusion_arguments(kwargs):
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], [], **kwargs)


def _random_ids(rng: random.Random) -> list[uuid.UUID]:
    return [uuid.UUID(int=rng.randint(1, 16)) for _ in range(rng.randint(0, 12))]


# Number of seeded random cases for the fusion invariant test.
N_RANDOM_CASES = 10


def _assert_fusion_invariants(semantic, keyword, alpha, k):
    fused = reciprocal_rank_fusion(
        [_chunk(i) for i in semantic],
        [_chunk(i) for i in keyword],
        alpha=alpha,
        k=k,
    )
    ids = [r.chunk_id for r in fused]
    assert len(ids) == len(set(ids))
    scores = [r.score for r in fused]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 < s <= 1.0 for s in scores)
    expected = set()
    if alpha > 0:
        expected |= set(semantic)
    if alpha < 1:
        expected |= set(keyword)
    assert set(ids) == expected


@pytest.mark.parametrize("seed", range(N_RANDOM_CASES))
def test_fusion_invariants(seed):
    """Fused results are unique, sorted, scored in (0, 1], and complete."""
    rng = random.Random(seed)
    semantic, keyword = _random_ids(rng), _random_ids(rng)
    alpha = rng.choice([0.0, 1.0, rng.random()])
    k = rng.randint(0, 100)
    _assert_fusion_invariants(semantic, keyword, alpha, k)


_IDS = [uuid.UUID(int=i) for i in (1, 2, 3, 2, 1)]


@pytest.mark.parametrize(
    "semantic,keyword,alpha,k",
    [
        ([], [], 0.5, 60),  # both lists empty
        (_IDS, [], 0.5, 0),  # keyword list empty, k = 0
        ([], _IDS, 0.5, 100),  # semantic list empty
        (_IDS, _IDS[::-1], 0.0, 60),  # semantic weight 0
        (_IDS, _IDS[::-1], 1.0, 60),  # keyword weight 0
    ],
)
def test_fusion_invariants_edge_cases(semantic, keyword, alpha, k):
    _assert_fusion_invariants(semantic, keyword, alpha, k)


# --------------------------------------------------------------------------- #
# Engine integration
# --------------------------------------------------------------------------- #


class FakeKeywordSearcher:
    """Returns fixed hits in order and records its calls."""

    def __init__(self, hits=(), fail: bool = False) -> None:
        self.hits = list(hits)
        self.fail = fail
        self.calls: list[dict] = []

    async def __call__(self, query, *, user_id, top_k, topic_filter):
        self.calls.append(
            {"query": query, "user_id": user_id, "top_k": top_k,
             "topic_filter": topic_filter}
        )
        if self.fail:
            raise RuntimeError("database unavailable")
        return self.hits[:top_k]


def _hit(chunk_id: uuid.UUID, content: str, score: float) -> KeywordSearchHit:
    return KeywordSearchHit(
        chunk_id=chunk_id,
        document_id=uuid.uuid4(),
        chunk_index=1,
        content=content,
        score=score,
        document_type=DocumentType.PAST_PAPER,
        file_name="book.pdf",
        token_count=3,
        metadata={},
    )


@pytest.fixture
def store():
    return InMemoryVectorStore()


async def test_hybrid_search_fuses_both_methods(store):
    both = store.add(USER, "photosynthesis light plants")
    semantic_only = store.add(USER, "photosynthesis")
    keyword_only = uuid.uuid4()
    searcher = FakeKeywordSearcher(
        [_hit(keyword_only, "chlorophyll", 0.6),
         _hit(both, "photosynthesis light plants", 0.4)]
    )
    engine = RAGEngine(LetterEmbeddingModel(), store, keyword_searcher=searcher)

    results = await engine.hybrid_search("photosynthesis", USER, top_k=3)

    assert {r.chunk_id for r in results} == {both, semantic_only, keyword_only}
    assert results[0].chunk_id == both
    assert results[0].metadata["retrieval_method"] == "hybrid"
    assert all(0.0 <= r.score <= 1.0 for r in results)
    kw = next(r for r in results if r.chunk_id == keyword_only)
    assert kw.metadata["file_name"] == "book.pdf"
    assert kw.metadata["document_type"] == DocumentType.PAST_PAPER.value
    # top_k * 2 candidates from each method, scoped to the user.
    assert store.calls[-1]["top_k"] == 6
    assert searcher.calls[-1]["top_k"] == 6
    assert searcher.calls[-1]["user_id"] == USER


async def test_topic_filter_passed_to_both_methods(store):
    topic = uuid.uuid4()
    searcher = FakeKeywordSearcher()
    engine = RAGEngine(LetterEmbeddingModel(), store, keyword_searcher=searcher)

    await engine.hybrid_search("q", USER, topic_filter=[str(topic)])

    assert store.calls[-1]["topic_filter"] == [topic]
    assert searcher.calls[-1]["topic_filter"] == [topic]
    assert await engine.hybrid_search("q", USER, topic_filter=[]) == []
    assert len(searcher.calls) == 1


async def test_keyword_failure_degrades_to_semantic(store, caplog):
    chunk = store.add(USER, "enzymes")
    searcher = FakeKeywordSearcher(fail=True)
    engine = RAGEngine(LetterEmbeddingModel(), store, keyword_searcher=searcher)

    results = await engine.retrieve("enzymes", USER, top_k=2)

    assert [r.chunk_id for r in results] == [chunk]
    assert results[0].metadata["retrieval_method"] == "semantic"
    assert results[0].score == pytest.approx(1.0)
    assert "Keyword search failed" in caplog.text


async def test_no_keyword_search_configured_uses_semantic(store):
    chunk = store.add(USER, "enzymes")
    engine = RAGEngine(LetterEmbeddingModel(), store)
    results = await engine.hybrid_search("enzymes", USER, top_k=4)
    assert [r.chunk_id for r in results] == [chunk]
    assert store.calls[-1]["top_k"] == 4


async def test_alpha_zero_is_keyword_only(store):
    store.add(USER, "enzymes")
    hit = uuid.uuid4()
    searcher = FakeKeywordSearcher([_hit(hit, "enzymes", 0.5)])
    engine = RAGEngine(LetterEmbeddingModel(), store, keyword_searcher=searcher)

    results = await engine.hybrid_search("enzymes", USER, alpha=0.0)

    assert [r.chunk_id for r in results] == [hit]
    assert store.calls == []
    with pytest.raises(RetrievalError):
        await RAGEngine(LetterEmbeddingModel(), store).hybrid_search(
            "enzymes", USER, alpha=0.0
        )


async def test_invalid_alpha_rejected(store):
    engine = RAGEngine(LetterEmbeddingModel(), store)
    with pytest.raises(ValueError):
        await engine.hybrid_search("q", USER, alpha=2.0)
    assert store.calls == []


def test_session_and_searcher_are_exclusive(store):
    with pytest.raises(ValueError):
        RAGEngine(
            LetterEmbeddingModel(),
            store,
            session=object(),  # type: ignore[arg-type]
            keyword_searcher=FakeKeywordSearcher(),
        )

"""Unit tests for cross-encoder re-ranking and context selection (task 9.4).

No model is downloaded: ``CrossEncoderReranker`` gets a fake model with a
``predict`` method, and the engine tests use a fake ``IReranker``.
"""

import math
import random
import uuid

import pytest

from backend.ai.rag_engine import RAGEngine
from backend.ai.retrieval.reranker import (
    CrossEncoderReranker,
    IReranker,
    RerankError,
    apply_rerank_scores,
    estimate_tokens,
    get_reranker,
    select_within_context,
    sigmoid,
)
from backend.ai.retrieval.types import RetrievedChunk
from tests.unit.test_rag_semantic_search import (
    InMemoryVectorStore,
    LetterEmbeddingModel,
)

USER = uuid.uuid4()


def _chunk(content: str = "text", score: float = 0.5, **metadata) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        content=content,
        score=score,
        metadata=metadata,
    )


# --------------------------------------------------------------------------- #
# Scores and ordering
# --------------------------------------------------------------------------- #


def test_sigmoid_is_stable_and_bounded():
    assert sigmoid(0.0) == pytest.approx(0.5)
    assert 0.0 <= sigmoid(-1000.0) < 1e-10
    assert 1.0 - 1e-10 < sigmoid(1000.0) <= 1.0


def test_apply_rerank_scores_orders_and_records_metadata():
    a, b, c = _chunk("a", 0.9, token_count=3), _chunk("b", 0.8), _chunk("c", 0.7)

    ranked = apply_rerank_scores([a, b, c], [-1.0, 3.0, 0.5], model_name="m")

    assert [r.content for r in ranked] == ["b", "c", "a"]
    top = ranked[0]
    assert top.score == pytest.approx(sigmoid(3.0))
    assert top.metadata["rerank_score"] == 3.0
    assert top.metadata["pre_rerank_rank"] == 2
    assert top.metadata["pre_rerank_score"] == 0.8
    assert top.metadata["rerank_model"] == "m"
    # Existing metadata is kept.
    assert ranked[2].metadata["token_count"] == 3


def test_ties_keep_input_order_and_probabilities_are_clamped():
    a, b = _chunk("a"), _chunk("b")
    ranked = apply_rerank_scores([a, b], [1.5, 1.5], scores_are_logits=False)
    assert [r.content for r in ranked] == ["a", "b"]
    assert ranked[0].score == 1.0


@pytest.mark.parametrize("scores", [[1.0], [1.0, float("nan")], [1.0, "x"]])
def test_bad_scores_raise(scores):
    with pytest.raises(RerankError):
        apply_rerank_scores([_chunk(), _chunk()], scores)


# Number of seeded random cases per invariant test. Seeds 0-9 include an
# empty input and an oversized first chunk; explicit tests above and below
# cover the other boundaries.
N_RANDOM_CASES = 10


@pytest.mark.parametrize("seed", range(N_RANDOM_CASES))
def test_rerank_invariants(seed):
    """Re-ranking is a permutation sorted by raw score with scores in [0, 1]."""
    rng = random.Random(seed)
    chunks = [_chunk(str(i)) for i in range(rng.randint(0, 10))]
    raw = [rng.uniform(-50, 50) for _ in chunks]

    ranked = apply_rerank_scores(chunks, raw)

    assert sorted(c.chunk_id for c in ranked) == sorted(c.chunk_id for c in chunks)
    rerank_scores = [r.metadata["rerank_score"] for r in ranked]
    assert rerank_scores == sorted(rerank_scores, reverse=True)
    assert all(0.0 <= r.score <= 1.0 for r in ranked)
    assert sorted(r.metadata["pre_rerank_rank"] for r in ranked) == list(
        range(1, len(chunks) + 1)
    )


# --------------------------------------------------------------------------- #
# Context window selection
# --------------------------------------------------------------------------- #


def test_estimate_tokens_uses_token_count_or_words():
    assert estimate_tokens(_chunk("a b c", token_count=10)) == 10
    assert estimate_tokens(_chunk("a b c")) == 4  # ceil(3 * 4 / 3)
    assert estimate_tokens(_chunk("a b c", token_count=None)) == 4


def test_selection_stops_at_first_chunk_over_budget():
    chunks = [
        _chunk("1", token_count=40),
        _chunk("2", token_count=50),
        _chunk("3", token_count=5),  # would fit, but ranks below a misfit
    ]
    selected = select_within_context(chunks, 60)
    assert [c.content for c in selected] == ["1"]
    assert [c.content for c in select_within_context(chunks, 95)] == ["1", "2", "3"]


def test_selection_applies_top_k_and_no_budget():
    chunks = [_chunk(str(i), token_count=1) for i in range(5)]
    assert len(select_within_context(chunks, None, top_k=3)) == 3
    assert len(select_within_context(chunks, 100, top_k=2)) == 2
    assert select_within_context([], 10) == []


def test_oversized_first_chunk_returned_alone_and_flagged(caplog):
    chunks = [_chunk("big", token_count=500), _chunk("small", token_count=1)]
    selected = select_within_context(chunks, 100)
    assert [c.content for c in selected] == ["big"]
    assert selected[0].metadata["exceeds_context_budget"] is True
    assert "context budget" in caplog.text


@pytest.mark.parametrize("budget", [0, -5, True, 1.5])
def test_invalid_budget_rejected(budget):
    with pytest.raises(ValueError):
        select_within_context([_chunk()], budget)


@pytest.mark.parametrize("seed", range(N_RANDOM_CASES))
def test_selection_invariants(seed):
    """Selection is an in-order prefix within budget (or one oversized chunk)."""
    rng = random.Random(seed)
    chunks = [_chunk(str(i), token_count=rng.randint(0, 50)) for i in range(rng.randint(0, 10))]
    budget = rng.randint(1, 150)
    top_k = rng.randint(1, 12)

    selected = select_within_context(chunks, budget, top_k=top_k)

    ids = [c.chunk_id for c in selected]
    assert ids == [c.chunk_id for c in chunks[: len(ids)]]
    assert len(selected) <= top_k
    total = sum(estimate_tokens(c) for c in selected)
    if chunks:
        assert selected
        assert total <= budget or len(selected) == 1
        if len(selected) < min(top_k, len(chunks)):
            nxt = chunks[len(selected)]
            assert total + estimate_tokens(nxt) > budget or total > budget


# --------------------------------------------------------------------------- #
# CrossEncoderReranker with a fake model
# --------------------------------------------------------------------------- #


class FakeCrossEncoder:
    """Scores a pair by how many query words appear in the passage."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[dict] = []

    def predict(self, pairs, batch_size, show_progress_bar, convert_to_numpy):
        self.calls.append({"pairs": list(pairs), "batch_size": batch_size})
        if self.fail:
            raise RuntimeError("CUDA out of memory")
        return [
            float(sum(w in passage.split() for w in query.split())) - 1.0
            for query, passage in pairs
        ]


async def test_cross_encoder_reranker_scores_pairs():
    model = FakeCrossEncoder()
    reranker = CrossEncoderReranker("fake-model", batch_size=8, model=model)
    chunks = [_chunk("cells divide"), _chunk("mitosis cells divide"), _chunk("plants")]

    ranked = await reranker.rerank("mitosis cells", chunks)

    assert [r.content for r in ranked] == ["mitosis cells divide", "cells divide", "plants"]
    assert model.calls[0]["batch_size"] == 8
    assert model.calls[0]["pairs"][0] == ("mitosis cells", "cells divide")
    assert ranked[0].score == pytest.approx(sigmoid(1.0))
    assert ranked[0].metadata["rerank_model"] == "fake-model"
    assert await reranker.rerank("q", []) == []
    assert len(model.calls) == 1


async def test_cross_encoder_failure_raises_rerank_error():
    reranker = CrossEncoderReranker(model=FakeCrossEncoder(fail=True))
    with pytest.raises(RerankError):
        await reranker.rerank("q", [_chunk("a")])


async def test_model_is_loaded_lazily_once(monkeypatch):
    loads = []

    def fake_load(self):
        loads.append(self.model_name)
        return FakeCrossEncoder()

    monkeypatch.setattr(CrossEncoderReranker, "_load_model", fake_load)
    reranker = CrossEncoderReranker("lazy-model")
    assert loads == []
    await reranker.rerank("a", [_chunk("a")])
    await reranker.rerank("a", [_chunk("b")])
    assert loads == ["lazy-model"]


def test_invalid_batch_size_rejected():
    with pytest.raises(ValueError):
        CrossEncoderReranker(batch_size=0, model=FakeCrossEncoder())


def test_get_reranker_reads_settings():
    class S:
        RERANKER_ENABLED = True
        RERANKER_MODEL = "custom/model"
        RERANKER_BATCH_SIZE = 4
        RERANKER_MAX_LENGTH = 256

    reranker = get_reranker(S())
    assert isinstance(reranker, CrossEncoderReranker)
    assert (reranker.model_name, reranker.batch_size, reranker.max_length) == (
        "custom/model", 4, 256
    )
    S.RERANKER_ENABLED = False
    assert get_reranker(S()) is None


# --------------------------------------------------------------------------- #
# Engine integration
# --------------------------------------------------------------------------- #


class FakeReranker(IReranker):
    """Scores passages by length (longest first) and records calls."""

    model_name = "fake-reranker"

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[tuple[str, list[str]]] = []

    async def score(self, query, passages):
        self.calls.append((query, list(passages)))
        if self.fail:
            raise RerankError("model unavailable")
        return [float(len(p)) for p in passages]


@pytest.fixture
def store():
    s = InMemoryVectorStore()
    # Letter embeddings: "a" is most similar to the query "a".
    for content in ["a", "a b", "a b c d e f", "a b c"]:
        s.add(USER, content)
    return s


async def test_retrieve_reranks_extra_candidates(store):
    reranker = FakeReranker()
    engine = RAGEngine(
        LetterEmbeddingModel(), store, reranker=reranker, rerank_candidate_multiplier=3
    )

    results = await engine.retrieve("a", USER, top_k=2)

    # top_k * 3 fused candidates were fetched and re-ranked.
    assert store.calls[-1]["top_k"] == 6
    assert len(reranker.calls[0][1]) == 4
    assert [r.content for r in results] == ["a b c d e f", "a b c"]
    assert all(r.metadata["reranked"] for r in results)
    assert results[0].metadata["pre_rerank_rank"] > 1
    assert results[0].score == pytest.approx(sigmoid(len("a b c d e f")))
    assert 0.0 <= results[1].score <= 1.0


async def test_retrieve_applies_context_budget(store):
    engine = RAGEngine(
        LetterEmbeddingModel(), store, reranker=FakeReranker(), max_context_tokens=9
    )
    # Token counts are word counts: 6, 3, 2, 1.
    results = await engine.retrieve("a", USER, top_k=4)
    assert [r.content for r in results] == ["a b c d e f", "a b c"]


async def test_reranker_failure_falls_back_to_fused_order(store, caplog):
    engine = RAGEngine(LetterEmbeddingModel(), store, reranker=FakeReranker(fail=True))
    baseline = await RAGEngine(LetterEmbeddingModel(), store).hybrid_search(
        "a", USER, top_k=2
    )

    results = await engine.retrieve("a", USER, top_k=2)

    assert [r.chunk_id for r in results] == [r.chunk_id for r in baseline]
    assert "reranked" not in results[0].metadata
    assert "Re-ranking failed" in caplog.text


async def test_retrieve_without_reranker_uses_fused_order(store, caplog):
    engine = RAGEngine(LetterEmbeddingModel(), store)
    assert "No reranker configured" in caplog.text
    results = await engine.retrieve("a", USER, top_k=2)
    assert store.calls[-1]["top_k"] == 2
    assert results[0].content == "a"
    assert results[0].score == pytest.approx(1.0)


@pytest.mark.parametrize(
    "kwargs", [{"rerank_candidate_multiplier": 0}, {"max_context_tokens": 0}]
)
def test_invalid_engine_options_rejected(kwargs):
    with pytest.raises(ValueError):
        RAGEngine(LetterEmbeddingModel(), InMemoryVectorStore(), **kwargs)


def test_sigmoid_matches_logistic_formula():
    assert sigmoid(2.0) == pytest.approx(1 / (1 + math.exp(-2.0)))

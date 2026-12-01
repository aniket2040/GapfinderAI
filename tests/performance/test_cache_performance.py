"""Cache hit rates and cache overhead (task 27.4, Req 10.8).

An in-memory backend stands in for Redis, so no server is needed. Hit rates
are exact: with a fixed sequence of requests the number of misses equals the
number of distinct keys, whatever the machine speed.
"""

from __future__ import annotations

import random
import uuid

import pytest

from backend.core.cache import Cache, InMemoryCacheBackend, MISS, cache_result
from backend.infrastructure.embedding_cache import CachedEmbeddingModel
from backend.infrastructure.embeddings import IEmbeddingModel
from tests.performance.helpers import stopwatch

ALICE = uuid.uuid4()
BOB = uuid.uuid4()


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def make_cache(backend=None, clock=None, **kwargs) -> Cache:
    clock = clock or Clock()
    return Cache(backend or InMemoryCacheBackend(clock), clock=clock, **kwargs)


def hit_rate(cache: Cache) -> float:
    stats = cache.stats
    return stats["hits"] / (stats["hits"] + stats["misses"])


class CountingEmbedder(IEmbeddingModel):
    provider = "fake"
    model_name = "fake-1"
    dimension = 3

    def __init__(self) -> None:
        self.query_calls = 0
        self.document_calls = 0
        self.documents_embedded = 0

    async def embed_documents(self, texts):
        self.document_calls += 1
        self.documents_embedded += len(texts)
        return [[float(len(t)), 1.0, 2.0] for t in texts]

    async def embed_query(self, text):
        self.query_calls += 1
        return [float(len(text)), 0.5, 0.5]


# --------------------------------------------------------------------------- #
# cache_result
# --------------------------------------------------------------------------- #


def counted_function(cache: Cache):
    calls = []

    @cache_result("perf", cache=cache)
    async def load(session, user_id, topic):
        calls.append((user_id, topic))
        return {"topic": topic, "rows": list(range(10))}

    return load, calls


async def test_repeated_calls_reach_the_function_once_per_distinct_argument():
    cache = make_cache()
    load, calls = counted_function(cache)
    topics = [f"topic-{i}" for i in range(20)]

    for _ in range(5):
        for topic in topics:
            assert (await load(None, ALICE, topic))["topic"] == topic

    assert len(calls) == 20
    assert cache.stats == {"hits": 80, "misses": 20, "errors": 0}
    assert hit_rate(cache) == pytest.approx(0.8)


async def test_hit_rate_of_a_skewed_workload_matches_its_distinct_keys():
    """Misses equal the number of distinct keys requested, for any request order."""
    rng = random.Random(1234)
    cache = make_cache()
    load, calls = counted_function(cache)
    # A few hot topics and a long tail, like real study sessions.
    requests = [f"hot-{rng.randrange(5)}" if rng.random() < 0.7 else f"tail-{rng.randrange(200)}"
                for _ in range(1000)]

    for topic in requests:
        await load(None, ALICE, topic)

    distinct = len(set(requests))
    assert len(calls) == distinct
    assert cache.stats["misses"] == distinct
    assert cache.stats["hits"] == len(requests) - distinct
    assert hit_rate(cache) >= 0.7  # the hot topics alone account for ~70% of requests


async def test_users_do_not_share_entries_so_each_pays_its_own_first_miss():
    cache = make_cache()
    load, calls = counted_function(cache)

    for user in (ALICE, BOB):
        for _ in range(3):
            await load(None, user, "same-topic")

    assert sorted(calls) == sorted([(ALICE, "same-topic"), (BOB, "same-topic")])
    assert cache.stats == {"hits": 4, "misses": 2, "errors": 0}


async def test_invalidation_forces_exactly_one_new_miss():
    cache = make_cache()
    load, calls = counted_function(cache)
    for _ in range(3):
        await load(None, ALICE, "t")
    assert len(calls) == 1

    assert await load.invalidate(ALICE) == 1
    for _ in range(3):
        await load(None, ALICE, "t")

    assert len(calls) == 2
    assert cache.stats["hits"] == 4 and cache.stats["misses"] == 2


async def test_expired_entries_are_misses_again():
    clock = Clock()
    cache = make_cache(clock=clock)
    calls = []

    @cache_result("perf", ttl=60, cache=cache)
    async def load(session, user_id):
        calls.append(1)
        return {"ok": True}

    await load(None, ALICE)
    await load(None, ALICE)
    clock.now += 61
    await load(None, ALICE)

    assert len(calls) == 2
    assert cache.stats["hits"] == 1 and cache.stats["misses"] == 2


async def test_cached_lookups_are_cheap():
    """2000 hits on a small payload; the bound is loose (it normally takes well under a second)."""
    cache = make_cache()
    load, calls = counted_function(cache)
    await load(None, ALICE, "t")

    with stopwatch() as elapsed:
        for _ in range(2000):
            await load(None, ALICE, "t")

    assert len(calls) == 1
    assert cache.stats["hits"] == 2000
    assert elapsed["seconds"] < 10


# --------------------------------------------------------------------------- #
# Embedding cache
# --------------------------------------------------------------------------- #


async def test_repeated_queries_call_the_embedding_model_once_each():
    inner = CountingEmbedder()
    cache = make_cache()
    model = CachedEmbeddingModel(inner, cache=cache)
    queries = [f"question number {i}" for i in range(50)]

    for _ in range(4):
        for q in queries:
            await model.embed_query(q)

    assert inner.query_calls == 50
    assert cache.stats == {"hits": 150, "misses": 50, "errors": 0}
    assert hit_rate(cache) == pytest.approx(0.75)


async def test_re_embedding_a_document_costs_no_model_calls():
    inner = CountingEmbedder()
    cache = make_cache()
    model = CachedEmbeddingModel(inner, cache=cache)
    chunks = [f"chunk text {i}" for i in range(100)]

    first = await model.embed_documents(chunks)
    again = await model.embed_documents(chunks)

    assert again == first
    assert inner.document_calls == 1 and inner.documents_embedded == 100
    assert cache.stats["hits"] == 100 and cache.stats["misses"] == 100


async def test_a_partly_cached_batch_embeds_only_the_new_texts_in_one_call():
    inner = CountingEmbedder()
    model = CachedEmbeddingModel(inner, cache=make_cache())
    await model.embed_documents([f"old {i}" for i in range(40)])

    mixed = [f"old {i}" for i in range(40)] + [f"new {i}" for i in range(10)]
    await model.embed_documents(mixed)

    assert inner.document_calls == 2
    assert inner.documents_embedded == 40 + 10


# --------------------------------------------------------------------------- #
# Degradation costs
# --------------------------------------------------------------------------- #


class CountingBrokenBackend(InMemoryCacheBackend):
    def __init__(self, clock):
        super().__init__(clock)
        self.calls = 0

    async def get(self, key):
        self.calls += 1
        raise ConnectionError("redis is down")

    async def set(self, key, value, ttl_seconds):
        self.calls += 1
        raise ConnectionError("redis is down")


async def test_an_outage_costs_one_failed_call_not_one_per_request():
    clock = Clock()
    backend = CountingBrokenBackend(clock)
    cache = make_cache(backend, clock=clock, retry_after_seconds=30)
    load, calls = counted_function(cache)

    for i in range(100):
        await load(None, ALICE, f"t{i}")

    assert len(calls) == 100  # every request still gets its answer
    assert backend.calls == 1  # Redis was tried once, then skipped
    assert cache.stats["errors"] == 1
    assert cache.stats["hits"] == 0

    clock.now += 31  # after the retry period Redis is tried again
    assert await cache.get("perf", ALICE, "x") is MISS
    assert backend.calls == 2

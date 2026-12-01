"""Unit tests for the Redis result cache and its uses (Requirement 10.8).

An in-memory backend stands in for Redis; ``BrokenBackend`` simulates an
outage. No Redis server is needed.
"""

import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from backend.ai.gap.recommendations import TopicNode, fetch_topic_hierarchy
from backend.ai.gap_analyzer import (
    LATEST_REPORT_CACHE_NAMESPACE,
    GapAnalyzer,
    StoredGapReport,
    _decode_stored_report,
    _encode_stored_report,
)
from backend.core import cache as cache_module
from backend.core.cache import (
    MISS,
    Cache,
    CacheBackend,
    InMemoryCacheBackend,
    cache_result,
    set_cache,
)
from backend.infrastructure.embedding_cache import CachedEmbeddingModel, maybe_cache_embeddings
from backend.infrastructure.embeddings import IEmbeddingModel

ALICE = uuid.uuid4()
BOB = uuid.uuid4()


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class BrokenBackend(CacheBackend):
    """Every call fails, like an unreachable Redis."""

    def __init__(self) -> None:
        self.calls = 0

    async def get(self, key):
        self.calls += 1
        raise ConnectionError("redis is down")

    async def set(self, key, value, ttl_seconds):
        self.calls += 1
        raise ConnectionError("redis is down")

    async def delete_prefix(self, prefix):
        self.calls += 1
        raise ConnectionError("redis is down")


class FlakyBackend(InMemoryCacheBackend):
    def __init__(self, clock):
        super().__init__(clock)
        self.down = True

    async def get(self, key):
        if self.down:
            raise ConnectionError("down")
        return await super().get(key)

    async def set(self, key, value, ttl_seconds):
        if self.down:
            raise ConnectionError("down")
        await super().set(key, value, ttl_seconds)


def make_cache(backend=None, clock=None, **kwargs) -> Cache:
    clock = clock or Clock()
    return Cache(backend or InMemoryCacheBackend(clock), clock=clock, **kwargs)


@pytest.fixture(autouse=True)
def reset_global_cache():
    yield
    set_cache(None)


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #


async def test_set_get_roundtrip_and_expiry():
    clock = Clock()
    cache = make_cache(clock=clock)
    assert await cache.get("ns", ALICE, "a") is MISS
    assert await cache.set("ns", ALICE, {"x": [1, 2]}, "a", ttl=10)
    assert await cache.get("ns", ALICE, "a") == {"x": [1, 2]}
    clock.now += 10
    assert await cache.get("ns", ALICE, "a") is MISS
    assert cache.stats["hits"] == 1


async def test_none_can_be_stored_and_is_not_a_miss():
    cache = make_cache()
    await cache.set("ns", ALICE, None, "k")
    assert await cache.get("ns", ALICE, "k") is None


async def test_keys_are_scoped_per_user_and_hide_raw_arguments():
    backend = InMemoryCacheBackend()
    cache = make_cache(backend)
    await cache.set("ns", ALICE, "alice-data", "secret question text")
    assert await cache.get("ns", BOB, "secret question text") is MISS
    (key,) = backend.keys()
    assert f":u:{ALICE}:ns:" in key
    assert "secret" not in key


async def test_invalidate_user_by_namespace_and_all():
    cache = make_cache()
    await cache.set("a", ALICE, 1, "x")
    await cache.set("b", ALICE, 2, "x")
    await cache.set("a", BOB, 3, "x")

    assert await cache.invalidate_user(ALICE, "a") == 1
    assert await cache.get("a", ALICE, "x") is MISS
    assert await cache.get("b", ALICE, "x") == 2
    assert await cache.get("a", BOB, "x") == 3

    assert await cache.invalidate_user(ALICE) == 1
    assert await cache.get("b", ALICE, "x") is MISS
    assert await cache.get("a", BOB, "x") == 3


async def test_unsafe_user_id_is_never_cached_or_matched():
    cache = make_cache()
    assert await cache.set("ns", "*", 1, "x") is False
    assert await cache.get("ns", "a:*", "x") is MISS
    assert await cache.invalidate_user("*") == 0


async def test_disabled_cache_always_misses():
    cache = Cache.disabled()
    assert cache.enabled is False
    assert await cache.set("ns", ALICE, 1, "x") is False
    assert await cache.get("ns", ALICE, "x") is MISS
    assert await cache.invalidate_user(ALICE) == 0


async def test_backend_outage_degrades_to_misses_and_stops_calling_redis():
    clock = Clock()
    backend = BrokenBackend()
    cache = make_cache(backend, clock, retry_after_seconds=30)

    assert await cache.get("ns", ALICE, "x") is MISS  # no exception
    assert await cache.set("ns", ALICE, 1, "x") is False
    assert await cache.invalidate_user(ALICE) == 0
    assert backend.calls == 1  # later calls skipped while the cache is marked down
    assert cache.stats["errors"] == 1

    clock.now += 31  # retry period over: one more attempt
    assert await cache.get("ns", ALICE, "x") is MISS
    assert backend.calls == 2


async def test_cache_recovers_when_backend_returns():
    clock = Clock()
    backend = FlakyBackend(clock)
    cache = make_cache(backend, clock, retry_after_seconds=5)
    assert await cache.set("ns", ALICE, 1, "x") is False
    backend.down = False
    clock.now += 6
    assert await cache.set("ns", ALICE, 1, "x") is True
    assert await cache.get("ns", ALICE, "x") == 1


async def test_unreadable_entry_is_a_miss():
    backend = InMemoryCacheBackend()
    cache = make_cache(backend)
    key = cache.key("ns", ALICE, "x")
    await backend.set(key, "not json", 60)
    assert await cache.get_key(key) is MISS


async def test_unencodable_value_is_not_stored():
    cache = make_cache()
    assert await cache.set("ns", ALICE, object(), "x") is False


# --------------------------------------------------------------------------- #
# cache_result
# --------------------------------------------------------------------------- #


class Counter:
    def __init__(self) -> None:
        self.calls = 0


async def test_cache_result_hits_per_user_and_arguments():
    set_cache(make_cache())
    counter = Counter()

    @cache_result("things", ttl=60)
    async def load(session, user_id, kind="a"):
        counter.calls += 1
        return {"user": str(user_id), "kind": kind}

    assert await load(object(), ALICE) == {"user": str(ALICE), "kind": "a"}
    assert await load(object(), str(ALICE)) == {"user": str(ALICE), "kind": "a"}  # same user, hit
    assert counter.calls == 1
    assert await load(object(), ALICE, kind="b") == {"user": str(ALICE), "kind": "b"}
    assert await load(object(), BOB) == {"user": str(BOB), "kind": "a"}  # other user, miss
    assert counter.calls == 3


async def test_cache_result_invalidate_forces_recompute_for_that_user_only():
    set_cache(make_cache())
    counter = Counter()

    @cache_result("things")
    async def load(user_id):
        counter.calls += 1
        return counter.calls

    assert await load(ALICE) == 1
    assert await load(BOB) == 2
    assert await load(ALICE) == 1
    await load.invalidate(ALICE)
    assert await load(ALICE) == 3
    assert await load(BOB) == 2


async def test_cache_result_skips_cache_without_user_or_with_unencodable_args():
    set_cache(make_cache())
    counter = Counter()

    @cache_result("things")
    async def load(user_id, payload=None):
        counter.calls += 1
        return counter.calls

    await load(None)
    await load(None)
    await load(ALICE, payload=object())
    await load(ALICE, payload=object())
    assert counter.calls == 4


async def test_cache_result_does_not_cache_none_by_default():
    set_cache(make_cache())
    counter = Counter()

    @cache_result("things")
    async def load(user_id):
        counter.calls += 1

    await load(ALICE)
    await load(ALICE)
    assert counter.calls == 2


async def test_cache_result_still_works_when_redis_is_down():
    set_cache(make_cache(BrokenBackend()))
    counter = Counter()

    @cache_result("things")
    async def load(user_id):
        counter.calls += 1
        return {"n": counter.calls}

    assert await load(ALICE) == {"n": 1}
    assert await load(ALICE) == {"n": 2}
    await load.invalidate(ALICE)  # does not raise


async def test_cache_result_does_not_cache_errors():
    set_cache(make_cache())
    counter = Counter()

    @cache_result("things")
    async def load(user_id):
        counter.calls += 1
        if counter.calls == 1:
            raise RuntimeError("boom")
        return "ok"

    with pytest.raises(RuntimeError):
        await load(ALICE)
    assert await load(ALICE) == "ok"
    assert await load(ALICE) == "ok"
    assert counter.calls == 2


def test_cache_result_rejects_unsafe_namespace():
    with pytest.raises(ValueError):
        cache_result("a*b")


def test_cache_prefix_is_validated():
    with pytest.raises(ValueError):
        Cache(None, key_prefix="a*")


def test_global_cache_is_disabled_when_settings_disable_it():
    # tests/conftest.py sets CACHE_ENABLED=false
    set_cache(None)
    assert cache_module.get_cache().enabled is False


# --------------------------------------------------------------------------- #
# Topic hierarchy
# --------------------------------------------------------------------------- #


class FakeSession:
    def __init__(self, rows):
        self.rows = rows
        self.queries = 0

    async def execute(self, _stmt):
        self.queries += 1
        return list(self.rows)


async def test_topic_hierarchy_is_cached_per_user_and_invalidated():
    set_cache(make_cache())
    root, child = uuid.uuid4(), uuid.uuid4()
    rows = [SimpleNamespace(id=root, name="Algebra", parent_topic_id=None),
            SimpleNamespace(id=child, name=None, parent_topic_id=root)]
    session = FakeSession(rows)

    first = await fetch_topic_hierarchy(session, ALICE)
    assert first == {root: TopicNode(root, "Algebra", None), child: TopicNode(child, None, root)}
    assert await fetch_topic_hierarchy(session, ALICE) == first
    assert session.queries == 1

    await fetch_topic_hierarchy(session, BOB)  # another user is not served Alice's tree
    assert session.queries == 2

    await fetch_topic_hierarchy.invalidate(ALICE)
    session.rows = rows[:1]
    assert list(await fetch_topic_hierarchy(session, ALICE)) == [root]
    assert session.queries == 3


# --------------------------------------------------------------------------- #
# Gap reports
# --------------------------------------------------------------------------- #


def stored_report(user_id=ALICE) -> StoredGapReport:
    return StoredGapReport(
        id=uuid.uuid4(), user_id=user_id,
        generated_at=datetime(2024, 5, 1, 12, 0, tzinfo=timezone.utc),
        report={"version": 1, "topics": [{"topic_id": "t"}]},
        weak_topic_ids=["t"], medium_topic_ids=[], strong_topic_ids=["u"],
    )


def test_stored_report_roundtrips_through_cache_encoding():
    report = stored_report()
    assert _decode_stored_report(_encode_stored_report(report)) == report
    assert _decode_stored_report({"id": "bad"}) is None


class ReportSession:
    """Session returning one GapReport-like row for ``scalars``."""

    def __init__(self, report: StoredGapReport):
        self.report = report
        self.queries = 0

    async def scalars(self, _stmt):
        self.queries += 1
        r = self.report
        row = SimpleNamespace(
            id=r.id, user_id=r.user_id, generated_at=r.generated_at, report_data=r.report,
            weak_topic_ids=r.weak_topic_ids, medium_topic_ids=r.medium_topic_ids,
            strong_topic_ids=r.strong_topic_ids,
        )
        return SimpleNamespace(first=lambda: row)


async def test_latest_report_lookup_is_cached_and_scoped_per_user():
    cache = make_cache()
    set_cache(cache)
    report = stored_report()
    session = ReportSession(report)
    analyzer = GapAnalyzer(session)

    assert await analyzer.get_latest_report(ALICE) == report
    assert await analyzer.get_latest_report(ALICE) == report
    assert session.queries == 1
    assert await cache.get(LATEST_REPORT_CACHE_NAMESPACE, BOB) is MISS

    await cache.invalidate_user(ALICE, LATEST_REPORT_CACHE_NAMESPACE)
    await analyzer.get_latest_report(ALICE)
    assert session.queries == 2


async def test_latest_report_lookup_works_when_redis_is_down():
    set_cache(make_cache(BrokenBackend()))
    report = stored_report()
    session = ReportSession(report)
    analyzer = GapAnalyzer(session)
    assert await analyzer.get_latest_report(ALICE) == report
    assert await analyzer.get_latest_report(ALICE) == report
    assert session.queries == 2


# --------------------------------------------------------------------------- #
# Embeddings
# --------------------------------------------------------------------------- #


class FakeEmbedder(IEmbeddingModel):
    provider = "fake"
    model_name = "fake-1"
    dimension = 3

    def __init__(self):
        self.query_calls: list[str] = []
        self.document_calls: list[list[str]] = []

    async def embed_documents(self, texts):
        self.document_calls.append(list(texts))
        return [[float(len(t)), 1.0, 2.0] for t in texts]

    async def embed_query(self, text):
        self.query_calls.append(text)
        return [float(len(text)), 0.5, 0.5]


async def test_embed_query_is_cached():
    inner = FakeEmbedder()
    model = CachedEmbeddingModel(inner, cache=make_cache())
    first = await model.embed_query("what is x")
    assert await model.embed_query("what is x") == first
    assert inner.query_calls == ["what is x"]
    assert model.dimension == 3 and model.provider == "fake"


async def test_embed_documents_only_embeds_missing_texts_in_order():
    inner = FakeEmbedder()
    model = CachedEmbeddingModel(inner, cache=make_cache())
    await model.embed_documents(["aa", "b"])
    result = await model.embed_documents(["b", "ccc", "aa", "ccc"])
    assert [v[0] for v in result] == [1.0, 3.0, 2.0, 3.0]
    assert inner.document_calls == [["aa", "b"], ["ccc"]]


async def test_query_and_document_vectors_are_cached_separately():
    inner = FakeEmbedder()
    model = CachedEmbeddingModel(inner, cache=make_cache())
    (doc,) = await model.embed_documents(["same"])
    query = await model.embed_query("same")
    assert doc != query


async def test_embedding_cache_outage_falls_through_to_the_model():
    inner = FakeEmbedder()
    model = CachedEmbeddingModel(inner, cache=make_cache(BrokenBackend()))
    assert await model.embed_query("q") == [1.0, 0.5, 0.5]
    assert await model.embed_documents(["q"]) == [[1.0, 1.0, 2.0]]


async def test_embedding_cache_keeps_input_validation_and_ignores_bad_entries():
    inner = FakeEmbedder()
    cache = make_cache()
    model = CachedEmbeddingModel(inner, cache=cache)
    with pytest.raises(ValueError):
        await model.embed_query("  ")
    with pytest.raises(ValueError):
        await model.embed_documents(["ok", ""])
    assert await model.embed_documents([]) == []

    key = cache.key("embedding", None, "fake", "fake-1", 3, "query", "q")
    await cache.set_key(key, [1.0, 2.0], 60)  # wrong dimension
    assert await model.embed_query("q") == [1.0, 0.5, 0.5]


def test_maybe_cache_embeddings_follows_settings():
    inner = FakeEmbedder()
    assert maybe_cache_embeddings(inner, SimpleNamespace()) is inner
    off = SimpleNamespace(CACHE_ENABLED=True, CACHE_EMBEDDINGS_ENABLED=False)
    assert maybe_cache_embeddings(inner, off) is inner
    on = SimpleNamespace(CACHE_ENABLED=True, CACHE_EMBEDDINGS_ENABLED=True,
                         CACHE_EMBEDDING_TTL_SECONDS=60)
    wrapped = maybe_cache_embeddings(inner, on)
    assert isinstance(wrapped, CachedEmbeddingModel) and wrapped.inner is inner

"""Redis cache for embedding lookups (Requirement 10.8).

``CachedEmbeddingModel`` wraps any ``IEmbeddingModel`` and remembers the
vectors it returns, so repeated queries (and re-embedded chunks) do not call
the embedding API or model again.

* The key is a hash of provider, model, dimension, kind (query or document)
  and the text, so a change of model never returns old vectors and the text
  itself is not stored in Redis. Embeddings are a pure function of the text,
  so entries are shared between users instead of being scoped per user.
* Misses are embedded in one call to the wrapped model and then stored.
* A cache outage means every text is a miss; the wrapped model's errors
  still propagate unchanged.

``get_embedding_model`` applies the wrapper when ``CACHE_ENABLED`` and
``CACHE_EMBEDDINGS_ENABLED`` are true.
"""

from __future__ import annotations

import asyncio
import math
from typing import Any, Optional, Sequence

from backend.core.cache import MISS, Cache, get_cache
from backend.infrastructure.embeddings import IEmbeddingModel, Vector, _validate_texts

EMBEDDING_CACHE_NAMESPACE = "embedding"
KIND_QUERY = "query"
KIND_DOCUMENT = "document"


class CachedEmbeddingModel(IEmbeddingModel):
    """An embedding model whose results are cached in Redis."""

    def __init__(
        self,
        inner: IEmbeddingModel,
        *,
        ttl_seconds: int = 86400,
        cache: Optional[Cache] = None,
    ) -> None:
        self._inner = inner
        self._ttl = ttl_seconds
        self._cache = cache
        self.provider = inner.provider
        self.model_name = inner.model_name
        self.dimension = inner.dimension

    def __getattr__(self, name: str) -> Any:
        # Settings of the wrapped model (batch_size, ...) stay readable.
        if name == "_inner":
            raise AttributeError(name)
        return getattr(self._inner, name)

    @property
    def inner(self) -> IEmbeddingModel:
        return self._inner

    def _active(self) -> Cache:
        return self._cache or get_cache()

    def _key(self, cache: Cache, kind: str, text: str) -> Optional[str]:
        return cache.key(EMBEDDING_CACHE_NAMESPACE, None, self.provider, self.model_name,
                         self.dimension, kind, text)

    def _usable(self, value: Any) -> bool:
        return (
            isinstance(value, list)
            and len(value) == self.dimension
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in value)
        )

    async def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        items = _validate_texts(texts)
        if not items:
            return []
        cache = self._active()
        if not cache.enabled:
            return await self._inner.embed_documents(items)

        keys = [self._key(cache, KIND_DOCUMENT, t) for t in items]
        found = await asyncio.gather(
            *(cache.get_key(k) if k is not None else _miss() for k in keys))
        vectors: list[Optional[Vector]] = [
            [float(v) for v in f] if f is not MISS and self._usable(f) else None
            for f in found
        ]
        # One call for the distinct missing texts.
        missing = list(dict.fromkeys(t for t, v in zip(items, vectors) if v is None))
        if missing:
            fresh = dict(zip(missing, await self._inner.embed_documents(missing)))
            for text, vector in fresh.items():
                key = self._key(cache, KIND_DOCUMENT, text)
                if key is not None:
                    await cache.set_key(key, vector, self._ttl)
            vectors = [v if v is not None else list(fresh[t]) for t, v in zip(items, vectors)]
        return vectors  # type: ignore[return-value]

    async def embed_query(self, text: str) -> Vector:
        (item,) = _validate_texts([text])
        cache = self._active()
        key = self._key(cache, KIND_QUERY, item) if cache.enabled else None
        if key is not None:
            found = await cache.get_key(key)
            if found is not MISS and self._usable(found):
                return [float(v) for v in found]
        vector = await self._inner.embed_query(item)
        if key is not None:
            await cache.set_key(key, vector, self._ttl)
        return vector


async def _miss() -> Any:
    return MISS


def maybe_cache_embeddings(model: IEmbeddingModel, settings: Any) -> IEmbeddingModel:
    """Wrap ``model`` in a ``CachedEmbeddingModel`` when settings enable it."""
    if not getattr(settings, "CACHE_ENABLED", False):
        return model
    if not getattr(settings, "CACHE_EMBEDDINGS_ENABLED", False):
        return model
    ttl = getattr(settings, "CACHE_EMBEDDING_TTL_SECONDS", 86400)
    if ttl <= 0:
        return model
    return CachedEmbeddingModel(model, ttl_seconds=ttl)


__all__ = ["CachedEmbeddingModel", "EMBEDDING_CACHE_NAMESPACE", "maybe_cache_embeddings"]

"""Redis result cache with graceful degradation (Requirement 10.8).

``Cache`` is a small JSON cache in front of Redis. It is an optimisation
only: every Redis problem (server down, timeout, bad payload) is logged and
treated as a miss, and a failed write is dropped, so callers never see a cache
error and never depend on the cache for correctness.

Keys
----
* User data lives under ``<prefix>:u:<user_id>:<namespace>:<digest>``. The user
  id is part of the key, so one user can never read another user's entry, and
  ``invalidate_user`` removes a user's entries (one namespace or all of them)
  with a prefix scan.
* Data that is a pure function of its input and holds nothing user specific
  (embedding vectors, keyed by a hash of the text) lives under
  ``<prefix>:g:<namespace>:<digest>``.
* ``<digest>`` is a SHA-256 of the remaining key parts, so raw arguments
  (which may be text the user typed) never appear in Redis keys.

Degradation
-----------
Redis calls have a short timeout (``CACHE_SOCKET_TIMEOUT_SECONDS``). After a
failure the cache stops calling Redis for ``CACHE_RETRY_AFTER_SECONDS`` and
answers every lookup with a miss, so an outage costs one timeout, not one per
request. ``CACHE_ENABLED=false`` turns the cache into a permanent miss.

Use
---
``cache_result`` decorates an async function whose result depends on a user
and is JSON-serialisable (or can be encoded to JSON), e.g.::

    @cache_result("topic_hierarchy", ttl=3600)
    async def load_hierarchy(session, user_id): ...

    await load_hierarchy.invalidate(user_id)   # after the topics change

Invalidate after the change is committed. Entries also expire after their
TTL, which bounds how long a missed invalidation can matter.
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import inspect
import json
import re
import time
import uuid
from abc import ABC, abstractmethod
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence, Union

from backend.core.config import settings
from backend.core.logging import get_logger

logger = get_logger(__name__)

IdLike = Union[str, uuid.UUID]

_SAFE_PART = re.compile(r"^[A-Za-z0-9_.-]+$")
_SCAN_BATCH = 500


class _Miss:
    """Type of ``MISS``, the "nothing cached" result of ``Cache.get``."""

    _instance: Optional["_Miss"] = None

    def __new__(cls) -> "_Miss":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "MISS"

    def __bool__(self) -> bool:
        return False


MISS = _Miss()


# --------------------------------------------------------------------------- #
# Backends
# --------------------------------------------------------------------------- #


class CacheBackend(ABC):
    """String key/value store with expiry. Errors propagate to ``Cache``."""

    @abstractmethod
    async def get(self, key: str) -> Optional[str]: ...

    @abstractmethod
    async def set(self, key: str, value: str, ttl_seconds: int) -> None: ...

    @abstractmethod
    async def delete_prefix(self, prefix: str) -> int:
        """Delete every key starting with ``prefix``; returns how many."""

    async def close(self) -> None:  # pragma: no cover - default no-op
        """Release resources."""


class RedisCacheBackend(CacheBackend):
    """Redis backend (``redis.asyncio`` client with ``decode_responses=True``)."""

    def __init__(self, client: Any) -> None:
        self._client = client

    @classmethod
    def from_url(cls, url: str, *, timeout: float) -> "RedisCacheBackend":
        from redis import asyncio as redis_asyncio

        # from_url does not connect; the first command opens the connection.
        return cls(redis_asyncio.from_url(
            url, decode_responses=True,
            socket_connect_timeout=timeout, socket_timeout=timeout,
        ))

    async def get(self, key: str) -> Optional[str]:
        return await self._client.get(key)

    async def set(self, key: str, value: str, ttl_seconds: int) -> None:
        await self._client.set(key, value, ex=ttl_seconds)

    async def delete_prefix(self, prefix: str) -> int:
        deleted = 0
        batch: list[str] = []
        async for key in self._client.scan_iter(match=f"{prefix}*", count=_SCAN_BATCH):
            batch.append(key)
            if len(batch) >= _SCAN_BATCH:
                deleted += await self._client.delete(*batch)
                batch = []
        if batch:
            deleted += await self._client.delete(*batch)
        return deleted

    async def close(self) -> None:
        try:
            await self._client.aclose()
        except AttributeError:  # older redis-py
            await self._client.close()


class InMemoryCacheBackend(CacheBackend):
    """Process-local backend for tests and Redis-less local runs."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._data: dict[str, tuple[str, float]] = {}

    def _purge(self) -> None:
        now = self._clock()
        for key in [k for k, (_, exp) in self._data.items() if exp <= now]:
            del self._data[key]

    async def get(self, key: str) -> Optional[str]:
        self._purge()
        item = self._data.get(key)
        return item[0] if item else None

    async def set(self, key: str, value: str, ttl_seconds: int) -> None:
        self._data[key] = (value, self._clock() + ttl_seconds)

    async def delete_prefix(self, prefix: str) -> int:
        keys = [k for k in self._data if k.startswith(prefix)]
        for key in keys:
            del self._data[key]
        return len(keys)

    def keys(self) -> list[str]:
        self._purge()
        return sorted(self._data)


# --------------------------------------------------------------------------- #
# Keys and JSON
# --------------------------------------------------------------------------- #


def json_default(value: Any) -> Any:
    """JSON encoding of the value types that appear in cached results."""
    if isinstance(value, (uuid.UUID, Decimal)):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=str)
    raise TypeError(f"{type(value).__name__} is not cacheable")


def digest_of(*parts: Any) -> str:
    """Stable digest of JSON-able key parts.

    Raises:
        TypeError: a part cannot be encoded (the caller should skip the cache).
    """
    payload = json.dumps(parts, default=json_default, sort_keys=True,
                         separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _user_part(user_id: Any) -> Optional[str]:
    """A key-safe user id: UUIDs are normalised, other ids must be plain tokens."""
    text = str(user_id).strip()
    try:
        return str(uuid.UUID(text))
    except ValueError:
        return text if _SAFE_PART.match(text) else None


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #


class Cache:
    """JSON cache that never raises because of its backend.

    ``backend=None`` is a disabled cache: every ``get`` misses and every
    write or invalidation does nothing.
    """

    def __init__(
        self,
        backend: Optional[CacheBackend],
        *,
        key_prefix: str = "gapfinder",
        default_ttl_seconds: int = 3600,
        operation_timeout_seconds: float = 1.0,
        retry_after_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not _SAFE_PART.match(key_prefix):
            raise ValueError("key_prefix may only contain letters, digits, '_', '.' and '-'")
        self._backend = backend
        self._prefix = key_prefix
        self._default_ttl = default_ttl_seconds
        self._timeout = operation_timeout_seconds
        self._retry_after = retry_after_seconds
        self._clock = clock
        self._down_until = 0.0
        self.hits = 0
        self.misses = 0
        self.errors = 0

    @classmethod
    def disabled(cls) -> "Cache":
        return cls(None)

    @classmethod
    def from_settings(cls, config: Any = None) -> "Cache":
        """Redis cache from settings; disabled when ``CACHE_ENABLED`` is false."""
        config = config or settings
        if not config.CACHE_ENABLED:
            return cls(None, key_prefix=config.CACHE_KEY_PREFIX)
        backend = RedisCacheBackend.from_url(
            config.CACHE_REDIS_URL or config.REDIS_URL,
            timeout=config.CACHE_SOCKET_TIMEOUT_SECONDS,
        )
        return cls(
            backend,
            key_prefix=config.CACHE_KEY_PREFIX,
            default_ttl_seconds=config.CACHE_DEFAULT_TTL_SECONDS,
            operation_timeout_seconds=config.CACHE_SOCKET_TIMEOUT_SECONDS,
            retry_after_seconds=config.CACHE_RETRY_AFTER_SECONDS,
        )

    @property
    def enabled(self) -> bool:
        return self._backend is not None

    @property
    def default_ttl_seconds(self) -> int:
        return self._default_ttl

    @property
    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses, "errors": self.errors}

    # Keys ----------------------------------------------------------------

    def key(self, namespace: str, user_id: Optional[IdLike], *parts: Any) -> Optional[str]:
        """Cache key, or None when the parts cannot be keyed (skip the cache).

        ``user_id=None`` makes a global key; user data must always pass the id.
        """
        if not _SAFE_PART.match(namespace):
            raise ValueError(f"invalid cache namespace {namespace!r}")
        try:
            digest = digest_of(*parts)
        except (TypeError, ValueError):
            return None
        if user_id is None:
            return f"{self._prefix}:g:{namespace}:{digest}"
        user = _user_part(user_id)
        if user is None:
            return None
        return f"{self._prefix}:u:{user}:{namespace}:{digest}"

    def _user_prefix(self, user_id: IdLike, namespace: Optional[str]) -> Optional[str]:
        user = _user_part(user_id)
        if user is None:
            return None
        base = f"{self._prefix}:u:{user}:"
        if namespace is None:
            return base
        if not _SAFE_PART.match(namespace):
            raise ValueError(f"invalid cache namespace {namespace!r}")
        return f"{base}{namespace}:"

    # Operations ----------------------------------------------------------

    async def get(self, namespace: str, user_id: Optional[IdLike], *parts: Any) -> Any:
        """The cached value, or ``MISS``."""
        key = self.key(namespace, user_id, *parts)
        return await self.get_key(key) if key is not None else MISS

    async def set(
        self, namespace: str, user_id: Optional[IdLike], value: Any, *parts: Any,
        ttl: Optional[int] = None,
    ) -> bool:
        """Store ``value`` (JSON-encodable); False when it was not stored."""
        key = self.key(namespace, user_id, *parts)
        return await self.set_key(key, value, ttl) if key is not None else False

    async def get_key(self, key: str) -> Any:
        if not self._available():
            self.misses += 1
            return MISS
        try:
            raw = await asyncio.wait_for(self._backend.get(key), self._timeout)  # type: ignore[union-attr]
        except Exception as exc:
            self._failed("get", exc)
            self.misses += 1
            return MISS
        self._recovered()
        if raw is None:
            self.misses += 1
            return MISS
        try:
            value = json.loads(raw)["v"]
        except (ValueError, KeyError, TypeError):
            logger.warning("Dropping unreadable cache entry")
            self.misses += 1
            return MISS
        self.hits += 1
        return value

    async def set_key(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        ttl = self._default_ttl if ttl is None else ttl
        if ttl <= 0 or not self._available():
            return False
        try:
            raw = json.dumps({"v": value}, default=json_default, separators=(",", ":"))
        except (TypeError, ValueError):
            logger.warning("Cache value is not JSON-encodable; not cached")
            return False
        try:
            await asyncio.wait_for(self._backend.set(key, raw, ttl), self._timeout)  # type: ignore[union-attr]
        except Exception as exc:
            self._failed("set", exc)
            return False
        self._recovered()
        return True

    async def invalidate_user(self, user_id: IdLike, namespace: Optional[str] = None) -> int:
        """Delete the user's entries of ``namespace`` (all namespaces if None).

        Returns how many were deleted; 0 when the cache is unavailable. Entries
        that could not be deleted expire with their TTL.
        """
        prefix = self._user_prefix(user_id, namespace)
        if prefix is None or not self._available():
            return 0
        try:
            # A prefix scan can take longer than one command; allow for it.
            deleted = await asyncio.wait_for(
                self._backend.delete_prefix(prefix), max(self._timeout * 5, 1.0))  # type: ignore[union-attr]
        except Exception as exc:
            self._failed("invalidate", exc)
            return 0
        self._recovered()
        return int(deleted)

    async def close(self) -> None:
        if self._backend is not None:
            try:
                await self._backend.close()
            except Exception:  # pragma: no cover - best effort
                logger.warning("Closing the cache backend failed", exc_info=True)

    # Availability --------------------------------------------------------

    def _available(self) -> bool:
        return self._backend is not None and self._clock() >= self._down_until

    def _failed(self, operation: str, exc: BaseException) -> None:
        self.errors += 1
        first = self._down_until == 0.0 or self._clock() >= self._down_until
        self._down_until = self._clock() + self._retry_after
        if first:
            logger.warning(
                "Cache unavailable; continuing without it for %.0fs (%s failed: %s)",
                self._retry_after, operation, type(exc).__name__,
            )

    def _recovered(self) -> None:
        if self._down_until:
            logger.info("Cache is available again")
            self._down_until = 0.0


# --------------------------------------------------------------------------- #
# Process-wide cache
# --------------------------------------------------------------------------- #

_cache: Optional[Cache] = None


def get_cache() -> Cache:
    """The process-wide cache (created from settings on first use)."""
    global _cache
    if _cache is None:
        try:
            _cache = Cache.from_settings()
        except Exception:
            logger.warning("Could not create the cache; running without it", exc_info=True)
            _cache = Cache.disabled()
    return _cache


def set_cache(cache: Optional[Cache]) -> None:
    """Replace the process-wide cache (tests); None resets it."""
    global _cache
    _cache = cache


async def close_cache() -> None:
    """Close the process-wide cache, if one was created."""
    global _cache
    if _cache is not None:
        await _cache.close()
        _cache = None


# --------------------------------------------------------------------------- #
# Decorator
# --------------------------------------------------------------------------- #

Ttl = Union[int, Callable[[], int], None]


def cache_result(
    namespace: str,
    *,
    ttl: Ttl = None,
    user_arg: Optional[str] = "user_id",
    exclude: Sequence[str] = ("self", "cls", "session"),
    encode: Optional[Callable[[Any], Any]] = None,
    decode: Optional[Callable[[Any], Any]] = None,
    cache_none: bool = False,
    version: int = 1,
    cache: Optional[Cache] = None,
) -> Callable[[Callable[..., Awaitable[Any]]], Callable[..., Awaitable[Any]]]:
    """Cache the result of an async function in Redis.

    Args:
        namespace: groups entries for invalidation (letters, digits, ``_.-``).
        ttl: seconds, or a callable returning seconds (read on each call so
            settings changes apply); None uses the cache default.
        user_arg: name of the argument holding the user id. Entries are keyed
            per user. If it is missing or None the call is not cached. Pass
            None only for results that hold no user data.
        exclude: arguments left out of the key (not JSON-encodable, or not
            part of the question, such as the database session).
        encode / decode: convert the result to and from JSON-encodable data.
        cache_none: also cache ``None`` results.
        version: bump when the stored format changes, to ignore old entries.
        cache: cache to use; default is the process-wide one at call time.

    Arguments that cannot be encoded as JSON make the call bypass the cache
    rather than fail. The wrapper gets ``invalidate(user_id)`` (drops the
    user's entries of this namespace) and ``cache_namespace``.
    """
    if not _SAFE_PART.match(namespace):
        raise ValueError(f"invalid cache namespace {namespace!r}")
    skipped = set(exclude)

    def decorator(func: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
        signature = inspect.signature(func)
        function_id = f"{func.__module__}.{func.__qualname__}"

        def resolve(cache_arg: Optional[Cache]) -> Cache:
            return cache_arg or cache or get_cache()

        def resolve_ttl() -> Optional[int]:
            return ttl() if callable(ttl) else ttl

        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            active = resolve(None)
            key: Optional[str] = None
            if active.enabled:
                key = _call_key(active, signature, function_id, version,
                                namespace, user_arg, skipped, args, kwargs)
            if key is not None:
                found = await active.get_key(key)
                if found is not MISS:
                    try:
                        return decode(found) if decode and found is not None else found
                    except Exception:
                        logger.warning("Cached %s entry could not be decoded", namespace)
            result = await func(*args, **kwargs)
            if key is not None and (result is not None or cache_none):
                try:
                    stored = encode(result) if encode else result
                except Exception:
                    logger.warning("Result of %s could not be encoded for the cache", namespace)
                else:
                    await active.set_key(key, stored, resolve_ttl())
            return result

        async def invalidate(user_id: IdLike) -> int:
            return await resolve(None).invalidate_user(user_id, namespace)

        wrapper.invalidate = invalidate  # type: ignore[attr-defined]
        wrapper.cache_namespace = namespace  # type: ignore[attr-defined]
        return wrapper

    return decorator


def _call_key(
    active: Cache, signature: inspect.Signature, function_id: str, version: int,
    namespace: str, user_arg: Optional[str], skipped: set[str],
    args: tuple, kwargs: Mapping[str, Any],
) -> Optional[str]:
    try:
        bound = signature.bind(*args, **kwargs)
    except TypeError:
        return None  # let the call itself raise the proper error
    bound.apply_defaults()
    values = bound.arguments
    user_id: Optional[Any] = None
    if user_arg is not None:
        user_id = values.get(user_arg)
        if user_id is None:
            return None  # never cache user data without a user scope
    parts = {
        name: value for name, value in values.items()
        if name not in skipped and name != user_arg
    }
    return active.key(namespace, user_id, function_id, version, parts)


__all__ = [
    "Cache", "CacheBackend", "InMemoryCacheBackend", "MISS", "RedisCacheBackend",
    "cache_result", "close_cache", "digest_of", "get_cache", "json_default", "set_cache",
]

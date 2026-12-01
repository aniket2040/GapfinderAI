"""Token revocation store used for logout and refresh-token rotation.

Revoked tokens are tracked by their ``jti`` claim until the token would have
expired anyway; after that the signature/expiry check rejects it and the
entry is no longer needed.

* ``RedisTokenRevocationStore``: production store. Each revoked ``jti`` is a
  Redis key that expires at the token's ``exp``.
* ``InMemoryTokenRevocationStore``: single-process store for tests and local
  runs without Redis. Not shared between workers.

``get_token_revocation_store`` is a FastAPI dependency, so tests can swap the
store with ``app.dependency_overrides``.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any, Optional

from redis import asyncio as redis_asyncio
from redis.exceptions import RedisError

from backend.core.config import settings
from backend.core.logging import get_logger

logger = get_logger(__name__)

REVOKED_KEY_PREFIX = "auth:revoked_jti:"


class RevocationStoreError(Exception):
    """The revocation store could not be reached or returned an error."""


def _seconds_until(expires_at: datetime) -> int:
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    return math.ceil((expires_at - datetime.now(timezone.utc)).total_seconds())


class TokenRevocationStore(ABC):
    """Tracks revoked token ids (``jti``) until the tokens expire."""

    @abstractmethod
    async def revoke(self, jti: str, expires_at: datetime) -> bool:
        """Mark ``jti`` as revoked until ``expires_at``.

        Returns True if this call revoked the token, False if it was already
        revoked. The check-and-set is atomic, so of two concurrent calls for
        the same ``jti`` only one returns True (used to stop refresh-token
        reuse).

        Raises:
            RevocationStoreError: if the store is unavailable.
        """

    @abstractmethod
    async def is_revoked(self, jti: str) -> bool:
        """Return True if ``jti`` has been revoked.

        Raises:
            RevocationStoreError: if the store is unavailable.
        """

    async def close(self) -> None:  # pragma: no cover - default no-op
        """Release any resources held by the store."""


class InMemoryTokenRevocationStore(TokenRevocationStore):
    """Process-local store. Suitable for tests and single-worker dev runs."""

    def __init__(self) -> None:
        self._revoked: dict[str, datetime] = {}

    def _purge_expired(self) -> None:
        now = datetime.now(timezone.utc)
        for jti in [j for j, exp in self._revoked.items() if exp <= now]:
            del self._revoked[jti]

    async def revoke(self, jti: str, expires_at: datetime) -> bool:
        self._purge_expired()
        if jti in self._revoked:
            return False
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        self._revoked[jti] = expires_at
        return True

    async def is_revoked(self, jti: str) -> bool:
        self._purge_expired()
        return jti in self._revoked


class RedisTokenRevocationStore(TokenRevocationStore):
    """Redis-backed store; keys expire when the token expires."""

    def __init__(self, client: Any, key_prefix: str = REVOKED_KEY_PREFIX) -> None:
        self._client = client
        self._prefix = key_prefix

    @classmethod
    def from_url(cls, url: str) -> "RedisTokenRevocationStore":
        # from_url does not connect; the first command opens the connection.
        return cls(redis_asyncio.from_url(url, decode_responses=True))

    def _key(self, jti: str) -> str:
        return f"{self._prefix}{jti}"

    async def revoke(self, jti: str, expires_at: datetime) -> bool:
        ttl = _seconds_until(expires_at)
        if ttl <= 0:
            # Already expired: the token is unusable, nothing to store.
            return True
        try:
            created = await self._client.set(self._key(jti), "1", ex=ttl, nx=True)
        except RedisError as exc:
            raise RevocationStoreError("Token revocation store unavailable") from exc
        return bool(created)

    async def is_revoked(self, jti: str) -> bool:
        try:
            return bool(await self._client.exists(self._key(jti)))
        except RedisError as exc:
            raise RevocationStoreError("Token revocation store unavailable") from exc

    async def close(self) -> None:
        try:
            await self._client.aclose()
        except AttributeError:  # older redis-py
            await self._client.close()


_store: Optional[TokenRevocationStore] = None


def get_token_revocation_store() -> TokenRevocationStore:
    """Return the process-wide revocation store (FastAPI dependency)."""
    global _store
    if _store is None:
        _store = RedisTokenRevocationStore.from_url(settings.REDIS_URL)
    return _store


async def close_token_revocation_store() -> None:
    """Close the process-wide store, if one was created."""
    global _store
    if _store is not None:
        await _store.close()
        _store = None

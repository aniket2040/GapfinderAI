"""Retry with backoff and circuit breakers for calls to external services.

``retry_async`` repeats a call that failed with a *transient* error
(``is_transient_error``: timeouts, connection errors, HTTP 408/429/5xx, or an
exception with ``retryable = True``) using exponential backoff with jitter.
Other errors are raised at once.

``CircuitBreaker`` stops calling a service that keeps failing:

* ``closed``: calls pass. ``failure_threshold`` consecutive transient
  failures open the breaker.
* ``open``: calls raise ``CircuitOpenError`` (a 503 with ``Retry-After``)
  without reaching the service, for ``recovery_timeout`` seconds.
* ``half_open``: up to ``half_open_max_calls`` trial calls run at a time.
  ``success_threshold`` successes close the breaker, one failure opens it again.

Only transient failures count. An error that is not transient (bad request,
parse error in the caller) shows that the service answered, so it counts as a
success for the breaker.

``resilient_call`` combines both (retry outside, breaker inside, so an open
breaker ends the retries at once). Breakers are shared per name through
``get_circuit_breaker`` and configured by the ``RETRY_*`` and
``CIRCUIT_BREAKER_*`` settings. The breaker state is per process.

Requirements: 10.7.
"""

from __future__ import annotations

import asyncio
import functools
import math
import random
import time
from enum import Enum
from typing import Any, Awaitable, Callable, Dict, Optional, TypeVar

from backend.core.config import Settings, settings as default_settings
from backend.core.errors import ServiceUnavailableError
from backend.core.logging import get_logger

logger = get_logger(__name__)

T = TypeVar("T")

_RETRYABLE_STATUS_CODES = frozenset({408, 429})


# --------------------------------------------------------------------------- #
# Transient error classification
# --------------------------------------------------------------------------- #


def _status_code(exc: BaseException) -> Optional[int]:
    """HTTP status carried by a provider exception, if any."""
    candidates = [
        getattr(exc, "status_code", None),
        getattr(getattr(exc, "response", None), "status_code", None),
        getattr(exc, "code", None),
    ]
    for value in candidates:
        if isinstance(value, int) and not isinstance(value, bool) and 100 <= value <= 599:
            return int(value)
    return None


def is_transient_error(exc: BaseException) -> bool:
    """Whether ``exc`` may go away if the call is repeated later."""
    if isinstance(exc, CircuitOpenError):
        return False
    retryable = getattr(exc, "retryable", None)
    if isinstance(retryable, bool):
        return retryable
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, ConnectionError)):
        return True
    try:
        import httpx

        if isinstance(exc, httpx.TransportError):  # includes timeouts
            return True
    except ImportError:  # pragma: no cover - httpx is a dependency
        pass
    status = _status_code(exc)
    return status is not None and (status in _RETRYABLE_STATUS_CODES or status >= 500)


# --------------------------------------------------------------------------- #
# Retry
# --------------------------------------------------------------------------- #


def backoff_delay(
    attempt: int,
    *,
    base_delay: float,
    max_delay: float,
    jitter: float,
    rand: Callable[[], float] = random.random,
) -> float:
    """Seconds to wait after failed attempt number ``attempt`` (1 = first).

    ``min(max_delay, base_delay * 2^(attempt - 1))``, reduced by a random
    fraction of up to ``jitter`` so that clients do not retry in lockstep.
    """
    delay = min(max_delay, base_delay * 2 ** (attempt - 1))
    return max(0.0, delay * (1.0 - jitter * rand()))


async def retry_async(
    fn: Callable[[], Awaitable[T]],
    *,
    max_attempts: Optional[int] = None,
    base_delay: Optional[float] = None,
    max_delay: Optional[float] = None,
    jitter: Optional[float] = None,
    is_retryable: Callable[[BaseException], bool] = is_transient_error,
    sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    rand: Callable[[], float] = random.random,
    name: str = "call",
    cfg: Optional[Settings] = None,
) -> T:
    """Await ``fn()``; retry transient failures with exponential backoff.

    Unset limits come from the ``RETRY_*`` settings. The last error is raised
    unchanged when the attempts are used up. ``CancelledError`` is never retried.
    """
    cfg = cfg or default_settings
    attempts = max(1, max_attempts if max_attempts is not None else cfg.RETRY_MAX_ATTEMPTS)
    base = base_delay if base_delay is not None else cfg.RETRY_BASE_DELAY_SECONDS
    cap = max_delay if max_delay is not None else cfg.RETRY_MAX_DELAY_SECONDS
    jit = jitter if jitter is not None else cfg.RETRY_JITTER

    for attempt in range(1, attempts + 1):
        try:
            return await fn()
        except Exception as exc:
            if attempt >= attempts or not is_retryable(exc):
                raise
            delay = backoff_delay(attempt, base_delay=base, max_delay=cap, jitter=jit, rand=rand)
            logger.warning(
                "%s failed (attempt %d/%d, %s); retrying in %.2fs",
                name, attempt, attempts, type(exc).__name__, delay,
            )
            await sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover


def with_retry(**options: Any) -> Callable[[Callable[..., Awaitable[T]]], Callable[..., Awaitable[T]]]:
    """Decorator form of ``retry_async`` for ``async def`` functions."""

    def decorator(fn: Callable[..., Awaitable[T]]) -> Callable[..., Awaitable[T]]:
        opts = {"name": fn.__name__, **options}

        @functools.wraps(fn)
        async def wrapper(*args: Any, **kwargs: Any) -> T:
            return await retry_async(lambda: fn(*args, **kwargs), **opts)

        return wrapper

    return decorator


# --------------------------------------------------------------------------- #
# Circuit breaker
# --------------------------------------------------------------------------- #


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOpenError(ServiceUnavailableError):
    """The circuit is open: the call was rejected without reaching the service."""

    code = "SERVICE_UNAVAILABLE"
    default_message = "A required service is temporarily unavailable. Please try again later."

    def __init__(self, name: str, *, retry_after: int = 1) -> None:
        super().__init__(retry_after=retry_after)
        self.service = name
        # Not retried by is_transient_error: repeating cannot help right now.
        self.retryable = False


class CircuitBreaker:
    """Circuit breaker for one external service (single event loop, no locks)."""

    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        half_open_max_calls: int = 1,
        success_threshold: int = 1,
        is_failure: Callable[[BaseException], bool] = is_transient_error,
        clock: Callable[[], float] = time.monotonic,
        enabled: bool = True,
    ) -> None:
        if failure_threshold < 1 or half_open_max_calls < 1 or success_threshold < 1:
            raise ValueError("thresholds and half_open_max_calls must be at least 1")
        if recovery_timeout <= 0:
            raise ValueError("recovery_timeout must be positive")
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.half_open_max_calls = half_open_max_calls
        self.success_threshold = success_threshold
        self.enabled = enabled
        self._is_failure = is_failure
        self._clock = clock
        self._state = CircuitState.CLOSED
        self._failures = 0
        self._successes = 0
        self._in_flight = 0
        self._opened_at = 0.0
        # Bumped on every state change; results of calls started in an earlier
        # state are ignored.
        self._generation = 0

    # -- state -------------------------------------------------------------

    @property
    def state(self) -> CircuitState:
        if (
            self._state is CircuitState.OPEN
            and self._clock() - self._opened_at >= self.recovery_timeout
        ):
            self._transition(CircuitState.HALF_OPEN)
        return self._state

    def _transition(self, new: CircuitState) -> None:
        if new is self._state:
            return
        logger.warning(
            "Circuit breaker %r: %s -> %s", self.name, self._state.value, new.value
        )
        self._state = new
        self._generation += 1
        self._failures = 0
        self._successes = 0
        self._in_flight = 0
        if new is CircuitState.OPEN:
            self._opened_at = self._clock()

    def _retry_after(self) -> int:
        remaining = self.recovery_timeout - (self._clock() - self._opened_at)
        return max(1, math.ceil(remaining))

    def snapshot(self) -> Dict[str, Any]:
        """State for health checks and monitoring."""
        state = self.state
        return {
            "name": self.name,
            "state": state.value,
            "consecutive_failures": self._failures,
            "failure_threshold": self.failure_threshold,
            "recovery_timeout_seconds": self.recovery_timeout,
        }

    def reset(self) -> None:
        """Close the breaker and forget all counts."""
        self._transition(CircuitState.CLOSED)
        self._failures = 0

    # -- calls -------------------------------------------------------------

    def _before_call(self) -> int:
        """Admit the call (returns its generation) or raise ``CircuitOpenError``."""
        state = self.state
        if state is CircuitState.OPEN:
            raise CircuitOpenError(self.name, retry_after=self._retry_after())
        if state is CircuitState.HALF_OPEN:
            if self._in_flight >= self.half_open_max_calls:
                raise CircuitOpenError(self.name, retry_after=1)
            self._in_flight += 1
        return self._generation

    def _release(self, generation: int) -> bool:
        """Free a half-open slot. False if the call's state is no longer current."""
        if generation != self._generation:
            return False
        if self._state is CircuitState.HALF_OPEN:
            self._in_flight = max(0, self._in_flight - 1)
        return True

    def _on_success(self, generation: int) -> None:
        if not self._release(generation):
            return
        if self._state is CircuitState.HALF_OPEN:
            self._successes += 1
            if self._successes >= self.success_threshold:
                self._transition(CircuitState.CLOSED)
        else:
            self._failures = 0

    def _on_failure(self, generation: int) -> None:
        if not self._release(generation):
            return
        if self._state is CircuitState.HALF_OPEN:
            self._transition(CircuitState.OPEN)
            return
        self._failures += 1
        if self._failures >= self.failure_threshold:
            self._transition(CircuitState.OPEN)

    async def call(self, fn: Callable[..., Awaitable[T]], *args: Any, **kwargs: Any) -> T:
        """Await ``fn(*args, **kwargs)`` through the breaker."""
        if not self.enabled:
            return await fn(*args, **kwargs)
        generation = self._before_call()
        try:
            result = await fn(*args, **kwargs)
        except Exception as exc:
            if self._is_failure(exc):
                self._on_failure(generation)
            else:
                self._on_success(generation)
            raise
        except BaseException:
            # Cancelled: says nothing about the service, only free the slot.
            self._release(generation)
            raise
        self._on_success(generation)
        return result

    def __call__(
        self, fn: Callable[..., Awaitable[T]]
    ) -> Callable[..., Awaitable[T]]:
        """Decorator: ``@breaker`` runs the async function through ``call``."""

        @functools.wraps(fn)
        async def wrapper(*args: Any, **kwargs: Any) -> T:
            return await self.call(fn, *args, **kwargs)

        return wrapper


# --------------------------------------------------------------------------- #
# Shared breakers and the combined helper
# --------------------------------------------------------------------------- #

_breakers: Dict[str, CircuitBreaker] = {}


def get_circuit_breaker(name: str, cfg: Optional[Settings] = None) -> CircuitBreaker:
    """The shared breaker called ``name`` (created from the settings on first use)."""
    breaker = _breakers.get(name)
    if breaker is None:
        cfg = cfg or default_settings
        breaker = CircuitBreaker(
            name,
            failure_threshold=cfg.CIRCUIT_BREAKER_FAILURE_THRESHOLD,
            recovery_timeout=cfg.CIRCUIT_BREAKER_RECOVERY_SECONDS,
            half_open_max_calls=cfg.CIRCUIT_BREAKER_HALF_OPEN_MAX_CALLS,
            success_threshold=cfg.CIRCUIT_BREAKER_SUCCESS_THRESHOLD,
            enabled=cfg.CIRCUIT_BREAKER_ENABLED,
        )
        _breakers[name] = breaker
    return breaker


def circuit_breaker_states() -> Dict[str, Dict[str, Any]]:
    """Snapshot of every shared breaker, by name."""
    return {name: breaker.snapshot() for name, breaker in _breakers.items()}


def reset_circuit_breakers() -> None:
    """Forget all shared breakers (tests)."""
    _breakers.clear()


async def resilient_call(
    name: str,
    fn: Callable[[], Awaitable[T]],
    *,
    max_attempts: Optional[int] = None,
    breaker: Optional[CircuitBreaker] = None,
    cfg: Optional[Settings] = None,
    **retry_options: Any,
) -> T:
    """Await ``fn()`` through the breaker ``name`` with retries for transient errors.

    Each attempt goes through the breaker, so an open breaker ends the retries.
    """
    breaker = breaker or get_circuit_breaker(name, cfg)
    return await retry_async(
        lambda: breaker.call(fn),
        max_attempts=max_attempts,
        name=name,
        cfg=cfg,
        **retry_options,
    )

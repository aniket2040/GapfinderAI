"""Unit tests for backend/core/resilience.py: retry, backoff and circuit breaker.

No test sleeps for real: retries take an injected ``sleep`` and breakers an
injected fake clock.

Requirements: 10.7.
"""

import asyncio
import logging
import random
from types import SimpleNamespace
from typing import Any, List

import httpx
import pytest

from backend.core.errors import (
    AppError,
    ExternalServiceError,
    NotFoundError,
    ServiceUnavailableError,
)
from backend.core.resilience import (
    CircuitBreaker,
    CircuitOpenError,
    CircuitState,
    backoff_delay,
    circuit_breaker_states,
    get_circuit_breaker,
    is_transient_error,
    reset_circuit_breakers,
    resilient_call,
    retry_async,
    with_retry,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


class Sleeper:
    """Records the delays instead of sleeping."""

    def __init__(self) -> None:
        self.delays: List[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


class Clock:
    """Fake monotonic clock."""

    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class Script:
    """Async callable that raises/returns the scripted outcomes in order."""

    def __init__(self, *outcomes: Any) -> None:
        self.outcomes = list(outcomes)
        self.calls = 0

    async def __call__(self) -> Any:
        outcome = self.outcomes[min(self.calls, len(self.outcomes) - 1)]
        self.calls += 1
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class StatusError(Exception):
    def __init__(self, status_code: Any) -> None:
        super().__init__(f"status {status_code}")
        self.status_code = status_code


def make_cfg(**overrides: Any) -> SimpleNamespace:
    values = dict(
        RETRY_MAX_ATTEMPTS=3,
        RETRY_BASE_DELAY_SECONDS=0.5,
        RETRY_MAX_DELAY_SECONDS=10.0,
        RETRY_JITTER=0.0,
        LLM_RETRY_MAX_ATTEMPTS=2,
        CIRCUIT_BREAKER_ENABLED=True,
        CIRCUIT_BREAKER_FAILURE_THRESHOLD=5,
        CIRCUIT_BREAKER_RECOVERY_SECONDS=30.0,
        CIRCUIT_BREAKER_HALF_OPEN_MAX_CALLS=1,
        CIRCUIT_BREAKER_SUCCESS_THRESHOLD=1,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.fixture(autouse=True)
def _clean_breakers():
    reset_circuit_breakers()
    yield
    reset_circuit_breakers()


async def _fail():
    raise TimeoutError("transient")


async def _bad_request():
    raise ValueError("not transient")


async def _ok():
    return "ok"


async def _trip(breaker: CircuitBreaker) -> None:
    """Fail calls until the breaker is open."""
    for _ in range(breaker.failure_threshold):
        with pytest.raises(TimeoutError):
            await breaker.call(_fail)
    assert breaker.state is CircuitState.OPEN


# --------------------------------------------------------------------------- #
# is_transient_error
# --------------------------------------------------------------------------- #


def _http_status_error(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("GET", "http://provider.test/v1")
    return httpx.HTTPStatusError("x", request=request, response=httpx.Response(status, request=request))


@pytest.mark.parametrize(
    "exc",
    [
        TimeoutError(),
        asyncio.TimeoutError(),
        ConnectionError(),
        ConnectionResetError(),
        ConnectionRefusedError(),
        BrokenPipeError(),
        httpx.ConnectTimeout("t"),
        httpx.ReadTimeout("t"),
        httpx.ConnectError("c"),
        httpx.RemoteProtocolError("p"),
        _http_status_error(503),
        _http_status_error(429),
        StatusError(408),
        StatusError(429),
        StatusError(500),
        StatusError(502),
        StatusError(503),
        StatusError(504),
        StatusError(599),
        ExternalServiceError(),
        ServiceUnavailableError(),
    ],
)
def test_transient_errors(exc):
    assert is_transient_error(exc) is True


@pytest.mark.parametrize(
    "exc",
    [
        ValueError("x"),
        KeyError("k"),
        RuntimeError("r"),
        OSError("disk"),
        FileNotFoundError(),
        StatusError(400),
        StatusError(401),
        StatusError(403),
        StatusError(404),
        StatusError(422),
        StatusError(499),
        StatusError(600),
        StatusError(200),
        StatusError("503"),
        StatusError(True),
        StatusError(None),
        _http_status_error(404),
        httpx.HTTPStatusError("x", request=httpx.Request("GET", "http://x"),
                              response=httpx.Response(400)),
        NotFoundError(),
        AppError(),
        CircuitOpenError("svc"),
        asyncio.CancelledError(),
    ],
)
def test_non_transient_errors(exc):
    assert is_transient_error(exc) is False


def test_status_code_is_also_read_from_response_and_code_attributes():
    class WithResponse(Exception):
        response = SimpleNamespace(status_code=502)

    class WithCode(Exception):
        code = 503

    class WithStringCode(Exception):
        code = "rate_limit_exceeded"

    assert is_transient_error(WithResponse())
    assert is_transient_error(WithCode())
    assert not is_transient_error(WithStringCode())


def test_explicit_retryable_flag_overrides_the_type_and_status():
    class Retryable(ValueError):
        retryable = True

    class NotRetryable(TimeoutError):
        retryable = False

    class NotRetryable503(Exception):
        status_code = 503
        retryable = False

    class FuzzyFlag(TimeoutError):
        retryable = "no"  # not a bool: ignored

    assert is_transient_error(Retryable())
    assert not is_transient_error(NotRetryable())
    assert not is_transient_error(NotRetryable503())
    assert is_transient_error(FuzzyFlag())


# --------------------------------------------------------------------------- #
# backoff_delay
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "attempt, expected",
    [(1, 0.5), (2, 1.0), (3, 2.0), (4, 4.0), (5, 8.0), (6, 10.0), (7, 10.0), (20, 10.0)],
)
def test_backoff_doubles_each_attempt_and_is_capped(attempt, expected):
    delay = backoff_delay(attempt, base_delay=0.5, max_delay=10.0, jitter=0.0)
    assert delay == expected


@pytest.mark.parametrize("jitter", [0.0, 0.25, 0.5, 1.0])
@pytest.mark.parametrize("attempt", [1, 2, 3, 5, 9])
def test_jittered_delay_stays_within_bounds(attempt, jitter):
    full = min(8.0, 1.0 * 2 ** (attempt - 1))
    rng = random.Random(attempt * 31 + int(jitter * 100))
    for _ in range(200):
        delay = backoff_delay(attempt, base_delay=1.0, max_delay=8.0, jitter=jitter, rand=rng.random)
        assert full * (1 - jitter) - 1e-9 <= delay <= full + 1e-9
        assert delay >= 0


def test_jitter_scales_the_delay_down_by_the_random_fraction():
    kw = dict(base_delay=4.0, max_delay=100.0, jitter=0.5)
    assert backoff_delay(1, rand=lambda: 0.0, **kw) == 4.0
    assert backoff_delay(1, rand=lambda: 0.5, **kw) == 3.0
    assert backoff_delay(1, rand=lambda: 1.0, **kw) == 2.0


def test_full_jitter_can_reach_zero_but_never_goes_negative():
    assert backoff_delay(3, base_delay=1.0, max_delay=9.0, jitter=1.0, rand=lambda: 1.0) == 0.0
    assert backoff_delay(1, base_delay=0.0, max_delay=9.0, jitter=0.5) == 0.0


def test_jitter_actually_varies_with_the_default_random_source():
    delays = {backoff_delay(3, base_delay=1.0, max_delay=9.0, jitter=0.5) for _ in range(30)}
    assert len(delays) > 1


# --------------------------------------------------------------------------- #
# retry_async
# --------------------------------------------------------------------------- #


async def test_success_on_first_attempt_does_not_sleep():
    sleeper = Sleeper()
    fn = Script("result")
    assert await retry_async(fn, max_attempts=3, sleep=sleeper) == "result"
    assert fn.calls == 1 and sleeper.delays == []


async def test_transient_failures_are_retried_until_success():
    sleeper = Sleeper()
    fn = Script(TimeoutError(), StatusError(503), "done")
    result = await retry_async(fn, max_attempts=5, base_delay=0.5, jitter=0.0, sleep=sleeper)
    assert result == "done"
    assert fn.calls == 3
    assert sleeper.delays == [0.5, 1.0]


async def test_gives_up_after_max_attempts_and_raises_the_last_exception():
    sleeper = Sleeper()
    errors = [TimeoutError("first"), TimeoutError("second"), TimeoutError("third")]
    fn = Script(*errors)
    with pytest.raises(TimeoutError) as info:
        await retry_async(fn, max_attempts=3, base_delay=1, jitter=0, sleep=sleeper)
    assert info.value is errors[2]
    assert fn.calls == 3
    assert len(sleeper.delays) == 2  # no sleep after the last attempt


@pytest.mark.parametrize("max_attempts", [1, 2, 4])
async def test_never_calls_more_than_max_attempts(max_attempts):
    fn = Script(TimeoutError())
    with pytest.raises(TimeoutError):
        await retry_async(fn, max_attempts=max_attempts, sleep=Sleeper())
    assert fn.calls == max_attempts


@pytest.mark.parametrize("max_attempts", [0, -3])
async def test_max_attempts_below_one_still_makes_one_attempt(max_attempts):
    fn = Script(TimeoutError())
    with pytest.raises(TimeoutError):
        await retry_async(fn, max_attempts=max_attempts, sleep=Sleeper())
    assert fn.calls == 1


@pytest.mark.parametrize(
    "exc", [ValueError("bad"), StatusError(400), StatusError(404), NotFoundError(), CircuitOpenError("s")]
)
async def test_non_transient_error_is_raised_immediately(exc):
    sleeper = Sleeper()
    fn = Script(exc)
    with pytest.raises(type(exc)) as info:
        await retry_async(fn, max_attempts=5, sleep=sleeper)
    assert info.value is exc
    assert fn.calls == 1 and sleeper.delays == []


async def test_stops_retrying_when_a_non_transient_error_follows_a_transient_one():
    sleeper = Sleeper()
    fn = Script(TimeoutError(), ValueError("now it is a bad request"), "never")
    with pytest.raises(ValueError):
        await retry_async(fn, max_attempts=5, base_delay=0.1, jitter=0, sleep=sleeper)
    assert fn.calls == 2 and len(sleeper.delays) == 1


async def test_backoff_is_exponential_and_capped_by_max_delay():
    sleeper = Sleeper()
    with pytest.raises(TimeoutError):
        await retry_async(Script(TimeoutError()), max_attempts=6, base_delay=0.5,
                          max_delay=3.0, jitter=0.0, sleep=sleeper)
    assert sleeper.delays == [0.5, 1.0, 2.0, 3.0, 3.0]


async def test_jitter_shortens_each_delay_within_bounds():
    sleeper = Sleeper()
    rng = random.Random(7)
    with pytest.raises(TimeoutError):
        await retry_async(Script(TimeoutError()), max_attempts=6, base_delay=1.0,
                          max_delay=100.0, jitter=0.4, sleep=sleeper, rand=rng.random)
    assert len(sleeper.delays) == 5
    for attempt, delay in enumerate(sleeper.delays, start=1):
        full = 2 ** (attempt - 1)
        assert full * 0.6 - 1e-9 <= delay <= full + 1e-9
    assert sleeper.delays != [1, 2, 4, 8, 16]


async def test_rand_one_and_zero_hit_the_jitter_bounds():
    low, high = Sleeper(), Sleeper()
    for sleeper, rand in ((low, lambda: 1.0), (high, lambda: 0.0)):
        with pytest.raises(TimeoutError):
            await retry_async(Script(TimeoutError()), max_attempts=3, base_delay=2.0,
                              jitter=0.5, sleep=sleeper, rand=rand)
    assert low.delays == [1.0, 2.0]
    assert high.delays == [2.0, 4.0]


async def test_limits_default_to_the_settings():
    sleeper = Sleeper()
    cfg = make_cfg(RETRY_MAX_ATTEMPTS=2, RETRY_BASE_DELAY_SECONDS=2.0,
                   RETRY_MAX_DELAY_SECONDS=5.0, RETRY_JITTER=0.0)
    fn = Script(TimeoutError())
    with pytest.raises(TimeoutError):
        await retry_async(fn, cfg=cfg, sleep=sleeper)
    assert fn.calls == 2 and sleeper.delays == [2.0]


async def test_explicit_arguments_override_the_settings_including_zero():
    sleeper = Sleeper()
    cfg = make_cfg(RETRY_MAX_ATTEMPTS=2, RETRY_BASE_DELAY_SECONDS=2.0, RETRY_JITTER=0.5)
    fn = Script(TimeoutError())
    with pytest.raises(TimeoutError):
        await retry_async(fn, cfg=cfg, max_attempts=3, base_delay=0, jitter=0, sleep=sleeper)
    assert fn.calls == 3 and sleeper.delays == [0, 0]


async def test_custom_is_retryable_replaces_the_default_classification():
    sleeper = Sleeper()
    only_value_errors = lambda exc: isinstance(exc, ValueError)  # noqa: E731
    fn = Script(ValueError(), "ok")
    assert await retry_async(fn, max_attempts=3, base_delay=0, sleep=sleeper,
                             is_retryable=only_value_errors) == "ok"
    assert fn.calls == 2

    fn = Script(TimeoutError())
    with pytest.raises(TimeoutError):
        await retry_async(fn, max_attempts=3, sleep=sleeper, is_retryable=only_value_errors)
    assert fn.calls == 1


async def test_cancellation_is_never_retried():
    sleeper = Sleeper()
    fn = Script(asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        await retry_async(fn, max_attempts=5, sleep=sleeper,
                          is_retryable=lambda exc: True)
    assert fn.calls == 1 and sleeper.delays == []


async def test_each_retry_is_logged_as_a_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="backend.core.resilience"):
        with pytest.raises(TimeoutError):
            await retry_async(Script(TimeoutError()), max_attempts=3, base_delay=0,
                              sleep=Sleeper(), name="embeddings")
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(messages) == 2
    assert all("embeddings" in m and "retrying" in m for m in messages)


async def test_result_of_a_late_success_is_returned_unchanged():
    payload = {"nested": [1, 2, 3]}
    assert await retry_async(Script(TimeoutError(), payload), max_attempts=2,
                             base_delay=0, sleep=Sleeper()) is payload


# --------------------------------------------------------------------------- #
# with_retry
# --------------------------------------------------------------------------- #


async def test_with_retry_decorator_passes_arguments_and_retries():
    sleeper = Sleeper()
    calls: List[Any] = []

    @with_retry(max_attempts=3, base_delay=1.0, jitter=0.0, sleep=sleeper)
    async def fetch(a, b=2, *, c=3):
        """Fetch things."""
        calls.append((a, b, c))
        if len(calls) < 3:
            raise ConnectionError()
        return a + b + c

    assert await fetch(1, b=10, c=100) == 111
    assert calls == [(1, 10, 100)] * 3
    assert sleeper.delays == [1.0, 2.0]
    assert fetch.__name__ == "fetch" and fetch.__doc__ == "Fetch things."


async def test_with_retry_does_not_retry_non_transient_errors():
    calls = 0

    @with_retry(max_attempts=4, sleep=Sleeper())
    async def broken():
        nonlocal calls
        calls += 1
        raise KeyError("x")

    with pytest.raises(KeyError):
        await broken()
    assert calls == 1


async def test_with_retry_calls_are_independent():
    sleeper = Sleeper()
    state = {"fail": 1}

    @with_retry(max_attempts=2, base_delay=0, sleep=sleeper)
    async def flaky():
        if state["fail"]:
            state["fail"] -= 1
            raise TimeoutError()
        return "ok"

    assert await flaky() == "ok"
    state["fail"] = 1
    assert await flaky() == "ok"
    assert len(sleeper.delays) == 2


# --------------------------------------------------------------------------- #
# CircuitBreaker: construction and closed state
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "kwargs",
    [
        {"failure_threshold": 0},
        {"half_open_max_calls": 0},
        {"success_threshold": 0},
        {"recovery_timeout": 0},
        {"recovery_timeout": -1},
    ],
)
def test_invalid_breaker_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        CircuitBreaker("x", **kwargs)


def test_new_breaker_is_closed():
    breaker = CircuitBreaker("x")
    assert breaker.state is CircuitState.CLOSED
    assert CircuitState.OPEN.value == "open" and CircuitState.HALF_OPEN.value == "half_open"


async def test_calls_pass_through_while_closed_and_return_the_result():
    breaker = CircuitBreaker("x")

    async def add(a, b=0):
        return a + b

    assert await breaker.call(add, 1, b=2) == 3
    assert breaker.state is CircuitState.CLOSED


async def test_stays_closed_below_the_failure_threshold():
    breaker = CircuitBreaker("x", failure_threshold=3)
    for _ in range(2):
        with pytest.raises(TimeoutError):
            await breaker.call(_fail)
    assert breaker.state is CircuitState.CLOSED
    assert breaker.snapshot()["consecutive_failures"] == 2


async def test_opens_exactly_at_the_failure_threshold():
    breaker = CircuitBreaker("x", failure_threshold=3)
    for _ in range(3):
        assert breaker.state is CircuitState.CLOSED
        with pytest.raises(TimeoutError):
            await breaker.call(_fail)
    assert breaker.state is CircuitState.OPEN


async def test_a_success_resets_the_consecutive_failure_count():
    breaker = CircuitBreaker("x", failure_threshold=3)
    for _ in range(2):
        with pytest.raises(TimeoutError):
            await breaker.call(_fail)
    await breaker.call(_ok)
    for _ in range(2):
        with pytest.raises(TimeoutError):
            await breaker.call(_fail)
    assert breaker.state is CircuitState.CLOSED


async def test_the_original_exception_object_is_propagated():
    breaker = CircuitBreaker("x")
    error = StatusError(503)

    async def fn():
        raise error

    with pytest.raises(StatusError) as info:
        await breaker.call(fn)
    assert info.value is error


# --------------------------------------------------------------------------- #
# CircuitBreaker: only transient failures count
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "exc", [ValueError("bad"), StatusError(400), StatusError(404), NotFoundError(), KeyError("k")]
)
async def test_non_transient_errors_do_not_open_the_breaker(exc):
    breaker = CircuitBreaker("x", failure_threshold=1)
    for _ in range(4):
        with pytest.raises(type(exc)):
            await breaker.call(Script(exc))
    assert breaker.state is CircuitState.CLOSED


async def test_a_non_transient_error_counts_as_an_answer_and_resets_failures():
    breaker = CircuitBreaker("x", failure_threshold=2)
    with pytest.raises(TimeoutError):
        await breaker.call(_fail)
    with pytest.raises(ValueError):
        await breaker.call(_bad_request)
    with pytest.raises(TimeoutError):
        await breaker.call(_fail)
    assert breaker.state is CircuitState.CLOSED


@pytest.mark.parametrize("exc", [StatusError(429), StatusError(500), ConnectionError(),
                                 httpx.ReadTimeout("t"), ExternalServiceError()])
async def test_each_kind_of_transient_error_counts(exc):
    breaker = CircuitBreaker("x", failure_threshold=1)
    with pytest.raises(type(exc)):
        await breaker.call(Script(exc))
    assert breaker.state is CircuitState.OPEN


async def test_custom_is_failure_decides_what_counts():
    breaker = CircuitBreaker("x", failure_threshold=1,
                             is_failure=lambda exc: isinstance(exc, ValueError))
    with pytest.raises(TimeoutError):
        await breaker.call(_fail)
    assert breaker.state is CircuitState.CLOSED
    with pytest.raises(ValueError):
        await breaker.call(_bad_request)
    assert breaker.state is CircuitState.OPEN


# --------------------------------------------------------------------------- #
# CircuitBreaker: open state
# --------------------------------------------------------------------------- #


async def test_open_breaker_rejects_calls_without_invoking_the_function():
    clock = Clock()
    breaker = CircuitBreaker("svc", failure_threshold=2, recovery_timeout=10, clock=clock)
    await _trip(breaker)

    calls = 0

    async def fn():
        nonlocal calls
        calls += 1

    for _ in range(3):
        with pytest.raises(CircuitOpenError):
            await breaker.call(fn)
    assert calls == 0
    assert breaker.state is CircuitState.OPEN


async def test_circuit_open_error_is_a_503_with_retry_after():
    clock = Clock()
    breaker = CircuitBreaker("svc", failure_threshold=1, recovery_timeout=10, clock=clock)
    await _trip(breaker)

    with pytest.raises(CircuitOpenError) as info:
        await breaker.call(_ok)
    error = info.value
    assert isinstance(error, ServiceUnavailableError) and isinstance(error, AppError)
    assert error.status_code == 503 and error.code == "SERVICE_UNAVAILABLE"
    assert error.headers["Retry-After"] == "10"
    assert error.service == "svc"
    assert "svc" not in error.message  # the client message does not name internal services
    assert error.retryable is False
    assert is_transient_error(error) is False


@pytest.mark.parametrize(
    "elapsed, retry_after",
    [(0, "10"), (4.2, "6"), (9.0, "1"), (9.9, "1")],
)
async def test_retry_after_is_the_remaining_recovery_time_rounded_up(elapsed, retry_after):
    clock = Clock()
    breaker = CircuitBreaker("svc", failure_threshold=1, recovery_timeout=10, clock=clock)
    await _trip(breaker)
    clock.advance(elapsed)
    with pytest.raises(CircuitOpenError) as info:
        await breaker.call(_ok)
    assert info.value.headers["Retry-After"] == retry_after


async def test_open_breaker_stays_open_until_the_recovery_timeout():
    clock = Clock()
    breaker = CircuitBreaker("svc", failure_threshold=1, recovery_timeout=10, clock=clock)
    await _trip(breaker)
    clock.advance(9.999)
    assert breaker.state is CircuitState.OPEN
    with pytest.raises(CircuitOpenError):
        await breaker.call(_ok)


# --------------------------------------------------------------------------- #
# CircuitBreaker: half-open state
# --------------------------------------------------------------------------- #


async def test_becomes_half_open_exactly_when_the_recovery_timeout_has_passed():
    clock = Clock()
    breaker = CircuitBreaker("svc", failure_threshold=1, recovery_timeout=10, clock=clock)
    await _trip(breaker)
    clock.advance(10)
    assert breaker.state is CircuitState.HALF_OPEN


async def test_successful_probe_closes_the_breaker_and_clears_the_failure_count():
    clock = Clock()
    breaker = CircuitBreaker("svc", failure_threshold=2, recovery_timeout=10, clock=clock)
    await _trip(breaker)
    clock.advance(10)

    assert await breaker.call(_ok) == "ok"
    assert breaker.state is CircuitState.CLOSED
    assert breaker.snapshot()["consecutive_failures"] == 0

    # It takes a full threshold of new failures to open again.
    with pytest.raises(TimeoutError):
        await breaker.call(_fail)
    assert breaker.state is CircuitState.CLOSED


async def test_failed_probe_reopens_the_breaker_and_restarts_the_timer():
    clock = Clock()
    breaker = CircuitBreaker("svc", failure_threshold=3, recovery_timeout=10, clock=clock)
    await _trip(breaker)
    clock.advance(10)
    assert breaker.state is CircuitState.HALF_OPEN

    with pytest.raises(TimeoutError):
        await breaker.call(_fail)  # one failure is enough in half-open
    assert breaker.state is CircuitState.OPEN

    clock.advance(9)
    assert breaker.state is CircuitState.OPEN
    with pytest.raises(CircuitOpenError) as info:
        await breaker.call(_ok)
    assert info.value.headers["Retry-After"] == "1"
    clock.advance(1)
    assert breaker.state is CircuitState.HALF_OPEN


async def test_full_cycle_closed_open_half_open_closed_open():
    clock = Clock()
    breaker = CircuitBreaker("svc", failure_threshold=2, recovery_timeout=5, clock=clock)
    seen = [breaker.state]
    await _trip(breaker)
    seen.append(breaker.state)
    clock.advance(5)
    seen.append(breaker.state)
    await breaker.call(_ok)
    seen.append(breaker.state)
    await _trip(breaker)
    seen.append(breaker.state)
    assert seen == [CircuitState.CLOSED, CircuitState.OPEN, CircuitState.HALF_OPEN,
                    CircuitState.CLOSED, CircuitState.OPEN]


async def test_success_threshold_requires_several_successful_probes():
    clock = Clock()
    breaker = CircuitBreaker("svc", failure_threshold=1, recovery_timeout=5,
                             success_threshold=3, clock=clock)
    await _trip(breaker)
    clock.advance(5)
    for _ in range(2):
        await breaker.call(_ok)
        assert breaker.state is CircuitState.HALF_OPEN
    await breaker.call(_ok)
    assert breaker.state is CircuitState.CLOSED


async def test_a_failure_between_probes_reopens_despite_earlier_successes():
    clock = Clock()
    breaker = CircuitBreaker("svc", failure_threshold=1, recovery_timeout=5,
                             success_threshold=2, clock=clock)
    await _trip(breaker)
    clock.advance(5)
    await breaker.call(_ok)
    with pytest.raises(TimeoutError):
        await breaker.call(_fail)
    assert breaker.state is CircuitState.OPEN


async def test_non_transient_error_in_half_open_counts_as_a_successful_probe():
    clock = Clock()
    breaker = CircuitBreaker("svc", failure_threshold=1, recovery_timeout=5, clock=clock)
    await _trip(breaker)
    clock.advance(5)
    with pytest.raises(ValueError):
        await breaker.call(_bad_request)
    assert breaker.state is CircuitState.CLOSED


# --------------------------------------------------------------------------- #
# CircuitBreaker: concurrency
# --------------------------------------------------------------------------- #


async def _half_open_breaker(**kwargs) -> CircuitBreaker:
    clock = Clock()
    breaker = CircuitBreaker("svc", failure_threshold=1, recovery_timeout=5, clock=clock, **kwargs)
    await _trip(breaker)
    clock.advance(5)
    assert breaker.state is CircuitState.HALF_OPEN
    return breaker


async def test_half_open_admits_at_most_max_calls_concurrently():
    breaker = await _half_open_breaker(half_open_max_calls=2, success_threshold=2)
    gate = asyncio.Event()
    started = 0

    async def slow():
        nonlocal started
        started += 1
        await gate.wait()
        return "ok"

    tasks = [asyncio.create_task(breaker.call(slow)) for _ in range(5)]
    await asyncio.sleep(0)
    gate.set()
    results = await asyncio.gather(*tasks, return_exceptions=True)

    assert started == 2
    assert results.count("ok") == 2
    rejected = [r for r in results if isinstance(r, CircuitOpenError)]
    assert len(rejected) == 3
    assert all(r.headers["Retry-After"] == "1" for r in rejected)
    assert breaker.state is CircuitState.CLOSED  # both probes succeeded


async def test_a_single_probe_slot_is_freed_after_the_probe_finishes():
    breaker = await _half_open_breaker(success_threshold=2)
    gate = asyncio.Event()

    async def slow():
        await gate.wait()
        return "ok"

    probe = asyncio.create_task(breaker.call(slow))
    await asyncio.sleep(0)
    with pytest.raises(CircuitOpenError):
        await breaker.call(_ok)  # slot taken
    gate.set()
    assert await probe == "ok"
    assert breaker.state is CircuitState.HALF_OPEN  # needs a second success
    assert await breaker.call(_ok) == "ok"  # slot is free again
    assert breaker.state is CircuitState.CLOSED


async def test_a_failing_probe_reopens_and_ignores_the_other_in_flight_probe():
    breaker = await _half_open_breaker(half_open_max_calls=2)
    gate = asyncio.Event()

    async def slow_ok():
        await gate.wait()
        return "ok"

    slow = asyncio.create_task(breaker.call(slow_ok))
    await asyncio.sleep(0)
    with pytest.raises(TimeoutError):
        await breaker.call(_fail)
    assert breaker.state is CircuitState.OPEN
    gate.set()
    assert await slow == "ok"
    # The late success belongs to the half-open period and must not close it.
    assert breaker.state is CircuitState.OPEN


async def test_late_result_of_a_call_started_while_closed_is_ignored_after_opening():
    clock = Clock()
    breaker = CircuitBreaker("svc", failure_threshold=1, recovery_timeout=5, clock=clock)
    gate = asyncio.Event()

    async def slow_ok():
        await gate.wait()
        return "ok"

    slow = asyncio.create_task(breaker.call(slow_ok))
    await asyncio.sleep(0)
    with pytest.raises(TimeoutError):
        await breaker.call(_fail)
    assert breaker.state is CircuitState.OPEN

    gate.set()
    assert await slow == "ok"
    assert breaker.state is CircuitState.OPEN

    clock.advance(5)
    assert breaker.state is CircuitState.HALF_OPEN


async def test_late_result_from_before_opening_does_not_use_up_the_probe_slot_or_close():
    clock = Clock()
    breaker = CircuitBreaker("svc", failure_threshold=1, recovery_timeout=5, clock=clock)
    gate = asyncio.Event()

    async def slow_ok():
        await gate.wait()
        return "ok"

    stale = asyncio.create_task(breaker.call(slow_ok))
    await asyncio.sleep(0)
    with pytest.raises(TimeoutError):
        await breaker.call(_fail)
    clock.advance(5)
    assert breaker.state is CircuitState.HALF_OPEN

    gate.set()
    await stale
    assert breaker.state is CircuitState.HALF_OPEN  # the stale success did not close it
    assert await breaker.call(_ok) == "ok"  # the probe slot is still available
    assert breaker.state is CircuitState.CLOSED


async def test_cancelled_probe_frees_the_slot_without_changing_state():
    breaker = await _half_open_breaker()
    gate = asyncio.Event()

    async def slow():
        await gate.wait()

    probe = asyncio.create_task(breaker.call(slow))
    await asyncio.sleep(0)
    probe.cancel()
    with pytest.raises(asyncio.CancelledError):
        await probe

    assert breaker.state is CircuitState.HALF_OPEN
    assert await breaker.call(_ok) == "ok"
    assert breaker.state is CircuitState.CLOSED


async def test_cancelled_call_is_not_counted_as_a_failure_while_closed():
    breaker = CircuitBreaker("svc", failure_threshold=1)
    gate = asyncio.Event()

    async def slow():
        await gate.wait()

    task = asyncio.create_task(breaker.call(slow))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert breaker.state is CircuitState.CLOSED
    assert breaker.snapshot()["consecutive_failures"] == 0


# --------------------------------------------------------------------------- #
# CircuitBreaker: other behavior
# --------------------------------------------------------------------------- #


async def test_disabled_breaker_calls_through_and_never_opens():
    breaker = CircuitBreaker("svc", failure_threshold=1, enabled=False)
    fn = Script(TimeoutError())
    for _ in range(5):
        with pytest.raises(TimeoutError):
            await breaker.call(fn)
    assert fn.calls == 5
    assert breaker.state is CircuitState.CLOSED


async def test_reset_closes_an_open_breaker():
    breaker = CircuitBreaker("svc", failure_threshold=1, recovery_timeout=60, clock=Clock())
    await _trip(breaker)
    breaker.reset()
    assert breaker.state is CircuitState.CLOSED
    assert breaker.snapshot()["consecutive_failures"] == 0
    assert await breaker.call(_ok) == "ok"


async def test_reset_clears_the_failure_count_of_a_closed_breaker():
    breaker = CircuitBreaker("svc", failure_threshold=2)
    with pytest.raises(TimeoutError):
        await breaker.call(_fail)
    breaker.reset()
    with pytest.raises(TimeoutError):
        await breaker.call(_fail)
    assert breaker.state is CircuitState.CLOSED


async def test_snapshot_reports_state_and_configuration():
    clock = Clock()
    breaker = CircuitBreaker("svc", failure_threshold=2, recovery_timeout=7, clock=clock)
    assert breaker.snapshot() == {
        "name": "svc",
        "state": "closed",
        "consecutive_failures": 0,
        "failure_threshold": 2,
        "recovery_timeout_seconds": 7,
    }
    await _trip(breaker)
    assert breaker.snapshot()["state"] == "open"
    clock.advance(7)
    assert breaker.snapshot()["state"] == "half_open"


async def test_breaker_as_decorator():
    breaker = CircuitBreaker("svc", failure_threshold=1, clock=Clock())

    @breaker
    async def fetch(x, y=1):
        """Docstring."""
        if x < 0:
            raise TimeoutError()
        return x + y

    assert await fetch(1, y=2) == 3
    assert fetch.__name__ == "fetch" and fetch.__doc__ == "Docstring."
    with pytest.raises(TimeoutError):
        await fetch(-1)
    with pytest.raises(CircuitOpenError):
        await fetch(1)


async def test_state_changes_are_logged(caplog):
    clock = Clock()
    breaker = CircuitBreaker("payments", failure_threshold=1, recovery_timeout=5, clock=clock)
    with caplog.at_level(logging.WARNING, logger="backend.core.resilience"):
        await _trip(breaker)
        clock.advance(5)
        await breaker.call(_ok)
    messages = [r.getMessage() for r in caplog.records]
    assert any("payments" in m and "closed -> open" in m for m in messages)
    assert any("open -> half_open" in m for m in messages)
    assert any("half_open -> closed" in m for m in messages)


# --------------------------------------------------------------------------- #
# Shared breakers
# --------------------------------------------------------------------------- #


def test_get_circuit_breaker_returns_one_shared_instance_per_name():
    cfg = make_cfg()
    first = get_circuit_breaker("llm", cfg)
    assert get_circuit_breaker("llm", cfg) is first
    assert get_circuit_breaker("llm") is first  # no cfg needed once created
    assert get_circuit_breaker("embeddings", cfg) is not first


def test_get_circuit_breaker_uses_the_settings():
    cfg = make_cfg(
        CIRCUIT_BREAKER_FAILURE_THRESHOLD=7,
        CIRCUIT_BREAKER_RECOVERY_SECONDS=12.5,
        CIRCUIT_BREAKER_HALF_OPEN_MAX_CALLS=3,
        CIRCUIT_BREAKER_SUCCESS_THRESHOLD=2,
        CIRCUIT_BREAKER_ENABLED=False,
    )
    breaker = get_circuit_breaker("svc", cfg)
    assert breaker.name == "svc"
    assert breaker.failure_threshold == 7
    assert breaker.recovery_timeout == 12.5
    assert breaker.half_open_max_calls == 3
    assert breaker.success_threshold == 2
    assert breaker.enabled is False


def test_get_circuit_breaker_ignores_later_settings_for_an_existing_breaker():
    first = get_circuit_breaker("svc", make_cfg(CIRCUIT_BREAKER_FAILURE_THRESHOLD=2))
    again = get_circuit_breaker("svc", make_cfg(CIRCUIT_BREAKER_FAILURE_THRESHOLD=9))
    assert again is first and again.failure_threshold == 2


async def test_circuit_breaker_states_and_reset():
    cfg = make_cfg(CIRCUIT_BREAKER_FAILURE_THRESHOLD=1)
    assert circuit_breaker_states() == {}
    a = get_circuit_breaker("a", cfg)
    get_circuit_breaker("b", cfg)
    with pytest.raises(TimeoutError):
        await a.call(_fail)

    states = circuit_breaker_states()
    assert set(states) == {"a", "b"}
    assert states["a"]["state"] == "open" and states["b"]["state"] == "closed"

    reset_circuit_breakers()
    assert circuit_breaker_states() == {}
    assert get_circuit_breaker("a", cfg) is not a


# --------------------------------------------------------------------------- #
# resilient_call
# --------------------------------------------------------------------------- #


async def test_resilient_call_returns_the_result_on_success():
    sleeper = Sleeper()
    fn = Script("value")
    assert await resilient_call("svc", fn, cfg=make_cfg(), sleep=sleeper) == "value"
    assert fn.calls == 1 and sleeper.delays == []


async def test_resilient_call_retries_transient_errors_with_the_settings():
    sleeper = Sleeper()
    cfg = make_cfg(RETRY_MAX_ATTEMPTS=4, RETRY_BASE_DELAY_SECONDS=1.0, RETRY_JITTER=0.0)
    fn = Script(TimeoutError(), StatusError(502), "ok")
    assert await resilient_call("svc", fn, cfg=cfg, sleep=sleeper) == "ok"
    assert fn.calls == 3 and sleeper.delays == [1.0, 2.0]
    breaker = get_circuit_breaker("svc")
    assert breaker.state is CircuitState.CLOSED
    assert breaker.snapshot()["consecutive_failures"] == 0


async def test_resilient_call_max_attempts_argument_overrides_the_settings():
    cfg = make_cfg(RETRY_MAX_ATTEMPTS=5)
    fn = Script(TimeoutError())
    with pytest.raises(TimeoutError):
        await resilient_call("svc", fn, max_attempts=2, cfg=cfg, sleep=Sleeper())
    assert fn.calls == 2


async def test_resilient_call_raises_the_last_error_when_attempts_run_out():
    errors = [TimeoutError("1"), TimeoutError("2")]
    fn = Script(*errors)
    cfg = make_cfg(RETRY_MAX_ATTEMPTS=2, CIRCUIT_BREAKER_FAILURE_THRESHOLD=10)
    with pytest.raises(TimeoutError) as info:
        await resilient_call("svc", fn, cfg=cfg, sleep=Sleeper())
    assert info.value is errors[1]
    breaker = get_circuit_breaker("svc")
    assert breaker.state is CircuitState.CLOSED
    assert breaker.snapshot()["consecutive_failures"] == 2  # every attempt counts


async def test_resilient_call_non_transient_error_is_not_retried_or_counted():
    sleeper = Sleeper()
    fn = Script(ValueError("bad input"))
    cfg = make_cfg(CIRCUIT_BREAKER_FAILURE_THRESHOLD=1)
    with pytest.raises(ValueError):
        await resilient_call("svc", fn, cfg=cfg, sleep=sleeper)
    assert fn.calls == 1 and sleeper.delays == []
    assert get_circuit_breaker("svc").state is CircuitState.CLOSED


async def test_resilient_call_breaker_trips_mid_retry_and_ends_the_retries():
    sleeper = Sleeper()
    cfg = make_cfg(RETRY_MAX_ATTEMPTS=10, CIRCUIT_BREAKER_FAILURE_THRESHOLD=3)
    fn = Script(TimeoutError())
    with pytest.raises(CircuitOpenError):
        await resilient_call("svc", fn, cfg=cfg, sleep=sleeper)
    assert fn.calls == 3  # the fourth attempt was rejected by the breaker
    assert len(sleeper.delays) == 3
    assert get_circuit_breaker("svc").state is CircuitState.OPEN


async def test_resilient_call_fails_fast_while_the_breaker_is_open():
    sleeper = Sleeper()
    cfg = make_cfg(RETRY_MAX_ATTEMPTS=3, CIRCUIT_BREAKER_FAILURE_THRESHOLD=1)
    with pytest.raises(CircuitOpenError):
        await resilient_call("svc", Script(TimeoutError()), cfg=cfg, sleep=sleeper)

    fn = Script("never called")
    sleeper.delays.clear()
    with pytest.raises(CircuitOpenError) as info:
        await resilient_call("svc", fn, cfg=cfg, sleep=sleeper)
    assert fn.calls == 0 and sleeper.delays == []
    assert info.value.status_code == 503 and "Retry-After" in info.value.headers


async def test_resilient_call_recovers_after_the_timeout_with_a_given_breaker():
    clock = Clock()
    breaker = CircuitBreaker("svc", failure_threshold=2, recovery_timeout=20, clock=clock)
    sleeper = Sleeper()
    cfg = make_cfg(RETRY_MAX_ATTEMPTS=2)
    with pytest.raises(TimeoutError):
        await resilient_call("svc", Script(TimeoutError()), breaker=breaker, cfg=cfg, sleep=sleeper)
    assert breaker.state is CircuitState.OPEN

    clock.advance(20)
    assert await resilient_call("svc", Script("back"), breaker=breaker, cfg=cfg, sleep=sleeper) == "back"
    assert breaker.state is CircuitState.CLOSED
    assert "svc" not in circuit_breaker_states()  # the given breaker is not registered


async def test_resilient_call_services_have_independent_breakers():
    cfg = make_cfg(RETRY_MAX_ATTEMPTS=1, CIRCUIT_BREAKER_FAILURE_THRESHOLD=1)
    with pytest.raises(TimeoutError):
        await resilient_call("down", Script(TimeoutError()), cfg=cfg, sleep=Sleeper())
    assert await resilient_call("up", Script("fine"), cfg=cfg, sleep=Sleeper()) == "fine"
    with pytest.raises(CircuitOpenError):
        await resilient_call("down", Script("x"), cfg=cfg, sleep=Sleeper())

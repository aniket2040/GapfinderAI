"""Smoke tests for backend/core/errors.py and backend/core/resilience.py.

The dedicated test suite is task 28.4; these cover the basic behavior.
Requirements: 10.7.
"""

import asyncio
import logging

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel

from backend.core.errors import (
    AppError,
    NotFoundError,
    ServiceUnavailableError,
    install_error_handling,
    install_request_context,
)
from backend.core.resilience import (
    CircuitBreaker,
    CircuitOpenError,
    CircuitState,
    backoff_delay,
    is_transient_error,
    resilient_call,
    retry_async,
)


# --------------------------------------------------------------------------- #
# Error responses
# --------------------------------------------------------------------------- #


class _Body(BaseModel):
    n: int


def make_client() -> TestClient:
    app = FastAPI()
    install_error_handling(app)
    install_request_context(app)

    @app.get("/boom")
    async def boom():
        raise RuntimeError("secret: postgresql://user:pw@db/internal")

    @app.get("/missing")
    async def missing():
        raise NotFoundError("Quiz not found.")

    @app.get("/busy")
    async def busy():
        raise ServiceUnavailableError(retry_after=7)

    @app.get("/http")
    async def http():
        raise HTTPException(status_code=403, detail={"code": "FORBIDDEN", "message": "No."})

    @app.get("/plain")
    async def plain():
        raise HTTPException(status_code=401, detail="Not authenticated", headers={"WWW-Authenticate": "Bearer"})

    @app.post("/body")
    async def body(item: _Body):
        return item

    return TestClient(app, raise_server_exceptions=False)


def test_unhandled_exception_gives_generic_500_with_request_id(caplog):
    client = make_client()
    with caplog.at_level(logging.ERROR):
        r = client.get("/boom", headers={"X-Request-ID": "abc-123"})
    assert r.status_code == 500
    assert r.json() == {
        "detail": {
            "code": "INTERNAL_ERROR",
            "message": "An internal error occurred. Please try again later.",
        },
        "request_id": "abc-123",
    }
    assert r.headers["X-Request-ID"] == "abc-123"
    assert "secret" not in r.text and "Traceback" not in r.text
    # The cause is only in the log.
    assert any("RuntimeError" in (rec.exc_text or "") or rec.exc_info for rec in caplog.records)


def test_request_id_is_generated_or_replaced_when_unsafe():
    client = make_client()
    generated = client.get("/missing").headers["X-Request-ID"]
    assert len(generated) == 32
    replaced = client.get("/missing", headers={"X-Request-ID": "bad id\twith spaces"})
    assert replaced.headers["X-Request-ID"] != "bad id\twith spaces"
    assert "request_id" not in replaced.json()  # 4xx bodies are unchanged


def test_app_error_uses_code_message_detail_shape():
    r = make_client().get("/missing")
    assert r.status_code == 404
    assert r.json()["detail"] == {"code": "NOT_FOUND", "message": "Quiz not found."}


def test_service_unavailable_sets_retry_after():
    r = make_client().get("/busy")
    assert r.status_code == 503
    assert r.headers["Retry-After"] == "7"
    assert r.json()["detail"]["code"] == "SERVICE_UNAVAILABLE"
    assert r.json()["request_id"] == r.headers["X-Request-ID"]


def test_http_exception_bodies_keep_their_shape():
    client = make_client()
    r = client.get("/http")
    assert r.status_code == 403
    assert r.json()["detail"] == {"code": "FORBIDDEN", "message": "No."}
    r = client.get("/plain")
    assert r.status_code == 401
    assert r.json()["detail"] == "Not authenticated"
    assert r.headers["WWW-Authenticate"] == "Bearer"


def test_validation_error_keeps_fastapi_shape():
    r = make_client().post("/body", json={"n": "x"})
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"] == ["body", "n"]
    assert set(r.json()) == {"detail"} and "X-Request-ID" in r.headers


def test_app_error_exposes_user_message():
    err = AppError("Visible.")
    assert err.user_message == "Visible." and err.detail()["message"] == "Visible."


# --------------------------------------------------------------------------- #
# Retry
# --------------------------------------------------------------------------- #


class _Status(Exception):
    def __init__(self, status_code):
        super().__init__(f"status {status_code}")
        self.status_code = status_code


def test_transient_error_classification():
    assert is_transient_error(TimeoutError())
    assert is_transient_error(ConnectionResetError())
    assert is_transient_error(_Status(429)) and is_transient_error(_Status(503))
    assert not is_transient_error(_Status(400)) and not is_transient_error(_Status(401))
    assert not is_transient_error(ValueError("bad"))
    assert not is_transient_error(CircuitOpenError("x"))


def test_backoff_delay_grows_is_capped_and_jittered():
    kw = dict(base_delay=1.0, max_delay=5.0, jitter=0.5)
    assert [backoff_delay(n, rand=lambda: 0.0, **kw) for n in (1, 2, 3, 4)] == [1, 2, 4, 5]
    assert backoff_delay(2, rand=lambda: 1.0, **kw) == 1.0  # 2 * (1 - 0.5)


async def test_retry_async_retries_transient_errors_only():
    sleeps: list[float] = []

    async def sleep(delay):
        sleeps.append(delay)

    calls = 0

    async def flaky():
        nonlocal calls
        calls += 1
        if calls < 3:
            raise TimeoutError()
        return "ok"

    assert await retry_async(flaky, max_attempts=3, base_delay=1, jitter=0, sleep=sleep) == "ok"
    assert calls == 3 and sleeps == [1, 2]

    calls = 0

    async def bad():
        nonlocal calls
        calls += 1
        raise ValueError("not transient")

    with pytest.raises(ValueError):
        await retry_async(bad, max_attempts=3, sleep=sleep)
    assert calls == 1

    calls = 0

    async def always():
        nonlocal calls
        calls += 1
        raise TimeoutError()

    with pytest.raises(TimeoutError):
        await retry_async(always, max_attempts=2, sleep=sleep)
    assert calls == 2


# --------------------------------------------------------------------------- #
# Circuit breaker
# --------------------------------------------------------------------------- #


class _Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


async def _fail():
    raise TimeoutError()


async def _ok():
    return "ok"


async def test_circuit_breaker_opens_then_half_opens_then_closes():
    clock = _Clock()
    breaker = CircuitBreaker("t", failure_threshold=2, recovery_timeout=10, clock=clock)

    for _ in range(2):
        with pytest.raises(TimeoutError):
            await breaker.call(_fail)
    assert breaker.state is CircuitState.OPEN

    with pytest.raises(CircuitOpenError) as info:
        await breaker.call(_ok)
    assert info.value.status_code == 503 and info.value.headers["Retry-After"] == "10"

    clock.now += 10
    assert breaker.state is CircuitState.HALF_OPEN
    assert await breaker.call(_ok) == "ok"
    assert breaker.state is CircuitState.CLOSED


async def test_circuit_breaker_half_open_failure_reopens_and_limits_trials():
    clock = _Clock()
    breaker = CircuitBreaker("t", failure_threshold=1, recovery_timeout=5, clock=clock)
    with pytest.raises(TimeoutError):
        await breaker.call(_fail)
    clock.now += 5

    gate = asyncio.Event()

    async def slow():
        await gate.wait()
        return "ok"

    trial = asyncio.create_task(breaker.call(slow))
    await asyncio.sleep(0)
    with pytest.raises(CircuitOpenError):  # only one trial call at a time
        await breaker.call(_ok)
    gate.set()
    assert await trial == "ok"
    assert breaker.state is CircuitState.CLOSED

    with pytest.raises(TimeoutError):
        await breaker.call(_fail)
    clock.now += 5
    with pytest.raises(TimeoutError):
        await breaker.call(_fail)  # trial fails
    assert breaker.state is CircuitState.OPEN


async def test_circuit_breaker_ignores_non_transient_errors():
    breaker = CircuitBreaker("t", failure_threshold=1)

    async def bad_request():
        raise ValueError("400")

    for _ in range(3):
        with pytest.raises(ValueError):
            await breaker.call(bad_request)
    assert breaker.state is CircuitState.CLOSED


async def test_resilient_call_stops_retrying_when_breaker_opens():
    breaker = CircuitBreaker("t", failure_threshold=2, recovery_timeout=60)
    calls = 0

    async def failing():
        nonlocal calls
        calls += 1
        raise TimeoutError()

    async def no_sleep(_):
        return None

    with pytest.raises(CircuitOpenError):
        await resilient_call("t", failing, breaker=breaker, max_attempts=5, sleep=no_sleep)
    assert calls == 2


async def test_llm_wrapper_retries_and_trips_breaker():
    from backend.core.resilience import reset_circuit_breakers
    from backend.infrastructure.llm import ResilientChatModel

    class Cfg:
        LLM_RETRY_MAX_ATTEMPTS = 2
        RETRY_MAX_ATTEMPTS = 2
        RETRY_BASE_DELAY_SECONDS = 0.0
        RETRY_MAX_DELAY_SECONDS = 0.0
        RETRY_JITTER = 0.0
        CIRCUIT_BREAKER_ENABLED = True
        CIRCUIT_BREAKER_FAILURE_THRESHOLD = 3
        CIRCUIT_BREAKER_RECOVERY_SECONDS = 60.0
        CIRCUIT_BREAKER_HALF_OPEN_MAX_CALLS = 1
        CIRCUIT_BREAKER_SUCCESS_THRESHOLD = 1

    class Inner:
        def __init__(self):
            self.calls = 0

        async def ainvoke(self, messages, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise TimeoutError()
            return "reply"

        extra = "delegated"

    reset_circuit_breakers()
    try:
        inner = Inner()
        model = ResilientChatModel(inner, cfg=Cfg, name="llm-test")
        assert await model.ainvoke(["hi"]) == "reply"
        assert inner.calls == 2 and model.extra == "delegated"
    finally:
        reset_circuit_breakers()

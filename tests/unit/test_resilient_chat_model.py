"""Tests for ``ResilientChatModel`` and its use by ``get_chat_model``.

Requirements: 10.7.
"""

from types import SimpleNamespace
from typing import Any, List

import pytest

from backend.core.errors import ServiceUnavailableError
from backend.core.resilience import (
    CircuitOpenError,
    CircuitState,
    circuit_breaker_states,
    get_circuit_breaker,
    reset_circuit_breakers,
)
from backend.infrastructure import llm
from backend.infrastructure.llm import LLM_BREAKER_NAME, ResilientChatModel, get_chat_model


def make_cfg(**overrides: Any) -> SimpleNamespace:
    values = dict(
        LLM_RETRY_MAX_ATTEMPTS=2,
        RETRY_MAX_ATTEMPTS=2,
        RETRY_BASE_DELAY_SECONDS=0.0,
        RETRY_MAX_DELAY_SECONDS=0.0,
        RETRY_JITTER=0.0,
        CIRCUIT_BREAKER_ENABLED=True,
        CIRCUIT_BREAKER_FAILURE_THRESHOLD=5,
        CIRCUIT_BREAKER_RECOVERY_SECONDS=60.0,
        CIRCUIT_BREAKER_HALF_OPEN_MAX_CALLS=1,
        CIRCUIT_BREAKER_SUCCESS_THRESHOLD=1,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class FakeChat:
    """Chat model stand-in that raises/returns scripted outcomes."""

    temperature = 0.2

    def __init__(self, *outcomes: Any) -> None:
        self.outcomes = list(outcomes)
        self.calls: List[tuple] = []

    async def ainvoke(self, input, **kwargs):
        self.calls.append((input, kwargs))
        outcome = self.outcomes[min(len(self.calls) - 1, len(self.outcomes) - 1)]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def other_method(self):
        return "delegated"


class ProviderStatusError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


@pytest.fixture(autouse=True)
def _clean_breakers():
    reset_circuit_breakers()
    yield
    reset_circuit_breakers()


async def test_ainvoke_forwards_input_and_keyword_arguments():
    inner = FakeChat("reply")
    model = ResilientChatModel(inner, cfg=make_cfg(), name="t")
    messages = ["system", "user"]
    assert await model.ainvoke(messages, stop=["x"], temperature=0) == "reply"
    assert inner.calls == [(messages, {"stop": ["x"], "temperature": 0})]


async def test_transient_failure_is_retried_and_the_reply_returned():
    inner = FakeChat(TimeoutError(), ProviderStatusError(503), "reply")
    model = ResilientChatModel(inner, cfg=make_cfg(LLM_RETRY_MAX_ATTEMPTS=3), name="t")
    assert await model.ainvoke("hi") == "reply"
    assert len(inner.calls) == 3


async def test_attempts_are_limited_by_llm_retry_max_attempts_not_the_general_setting():
    inner = FakeChat(TimeoutError())
    cfg = make_cfg(LLM_RETRY_MAX_ATTEMPTS=3, RETRY_MAX_ATTEMPTS=9)
    with pytest.raises(TimeoutError):
        await ResilientChatModel(inner, cfg=cfg, name="t").ainvoke("hi")
    assert len(inner.calls) == 3


async def test_the_provider_error_is_propagated_unchanged_after_the_last_attempt():
    errors = [ProviderStatusError(502), ProviderStatusError(503)]
    inner = FakeChat(*errors)
    with pytest.raises(ProviderStatusError) as info:
        await ResilientChatModel(inner, cfg=make_cfg(), name="t").ainvoke("hi")
    assert info.value is errors[1]


@pytest.mark.parametrize("exc", [ValueError("bad prompt"), ProviderStatusError(400),
                                 ProviderStatusError(401)])
async def test_non_transient_error_is_raised_without_retry(exc):
    inner = FakeChat(exc)
    with pytest.raises(type(exc)) as info:
        await ResilientChatModel(inner, cfg=make_cfg(LLM_RETRY_MAX_ATTEMPTS=5), name="t").ainvoke("hi")
    assert info.value is exc
    assert len(inner.calls) == 1


async def test_breaker_opens_after_repeated_failures_and_stops_calling_the_provider():
    inner = FakeChat(TimeoutError())
    cfg = make_cfg(LLM_RETRY_MAX_ATTEMPTS=1, CIRCUIT_BREAKER_FAILURE_THRESHOLD=2)
    model = ResilientChatModel(inner, cfg=cfg, name="t")
    for _ in range(2):
        with pytest.raises(TimeoutError):
            await model.ainvoke("hi")

    with pytest.raises(CircuitOpenError) as info:
        await model.ainvoke("hi")
    assert len(inner.calls) == 2  # not called while open
    assert isinstance(info.value, ServiceUnavailableError)
    assert info.value.status_code == 503 and "Retry-After" in info.value.headers
    assert get_circuit_breaker("t").state is CircuitState.OPEN


async def test_retries_inside_one_call_can_open_the_breaker_and_end_the_call():
    inner = FakeChat(TimeoutError())
    cfg = make_cfg(LLM_RETRY_MAX_ATTEMPTS=5, CIRCUIT_BREAKER_FAILURE_THRESHOLD=2)
    with pytest.raises(CircuitOpenError):
        await ResilientChatModel(inner, cfg=cfg, name="t").ainvoke("hi")
    assert len(inner.calls) == 2


async def test_non_transient_errors_do_not_open_the_breaker():
    inner = FakeChat(ValueError("bad"))
    cfg = make_cfg(CIRCUIT_BREAKER_FAILURE_THRESHOLD=1)
    model = ResilientChatModel(inner, cfg=cfg, name="t")
    for _ in range(3):
        with pytest.raises(ValueError):
            await model.ainvoke("hi")
    assert get_circuit_breaker("t").state is CircuitState.CLOSED


async def test_models_with_the_same_breaker_name_share_the_breaker():
    cfg = make_cfg(LLM_RETRY_MAX_ATTEMPTS=1, CIRCUIT_BREAKER_FAILURE_THRESHOLD=1)
    failing = ResilientChatModel(FakeChat(TimeoutError()), cfg=cfg, name="shared")
    healthy_inner = FakeChat("reply")
    healthy = ResilientChatModel(healthy_inner, cfg=cfg, name="shared")
    with pytest.raises(TimeoutError):
        await failing.ainvoke("hi")
    with pytest.raises(CircuitOpenError):
        await healthy.ainvoke("hi")
    assert healthy_inner.calls == []


async def test_models_with_different_breaker_names_are_independent():
    cfg = make_cfg(LLM_RETRY_MAX_ATTEMPTS=1, CIRCUIT_BREAKER_FAILURE_THRESHOLD=1)
    with pytest.raises(TimeoutError):
        await ResilientChatModel(FakeChat(TimeoutError()), cfg=cfg, name="one").ainvoke("hi")
    assert await ResilientChatModel(FakeChat("reply"), cfg=cfg, name="two").ainvoke("hi") == "reply"
    assert set(circuit_breaker_states()) == {"one", "two"}


async def test_default_breaker_name_is_llm():
    model = ResilientChatModel(FakeChat("reply"), cfg=make_cfg())
    await model.ainvoke("hi")
    assert LLM_BREAKER_NAME == "llm"
    assert "llm" in circuit_breaker_states()


async def test_application_settings_are_used_when_no_cfg_is_given(monkeypatch):
    cfg = make_cfg(LLM_RETRY_MAX_ATTEMPTS=4)
    monkeypatch.setattr("backend.core.config.settings", cfg)
    inner = FakeChat(TimeoutError())
    with pytest.raises(TimeoutError):
        await ResilientChatModel(inner, name="from-settings").ainvoke("hi")
    assert len(inner.calls) == 4


async def test_disabled_breaker_setting_lets_every_call_through():
    inner = FakeChat(TimeoutError())
    cfg = make_cfg(LLM_RETRY_MAX_ATTEMPTS=1, CIRCUIT_BREAKER_ENABLED=False,
                   CIRCUIT_BREAKER_FAILURE_THRESHOLD=1)
    model = ResilientChatModel(inner, cfg=cfg, name="t")
    for _ in range(3):
        with pytest.raises(TimeoutError):
            await model.ainvoke("hi")
    assert len(inner.calls) == 3


def test_wrapped_returns_the_inner_model():
    inner = FakeChat("x")
    assert ResilientChatModel(inner, cfg=make_cfg()).wrapped is inner


def test_other_attributes_and_methods_are_delegated_to_the_inner_model():
    inner = FakeChat("x")
    model = ResilientChatModel(inner, cfg=make_cfg())
    assert model.temperature == 0.2
    assert model.other_method() == "delegated"


def test_missing_attributes_raise_attribute_error():
    model = ResilientChatModel(FakeChat("x"), cfg=make_cfg())
    with pytest.raises(AttributeError):
        model.no_such_attribute
    assert not hasattr(model, "no_such_attribute")


def test_dunder_attributes_are_not_delegated():
    class Inner(FakeChat):
        def __custom__(self):  # pragma: no cover - must not be reached
            return "reached"

    model = ResilientChatModel(Inner("x"), cfg=make_cfg())
    with pytest.raises(AttributeError):
        model.__custom__


def test_private_attributes_do_not_recurse_when_uninitialised():
    model = ResilientChatModel.__new__(ResilientChatModel)
    with pytest.raises(AttributeError):
        model._inner
    with pytest.raises(AttributeError):
        model.anything


# --------------------------------------------------------------------------- #
# get_chat_model wraps the provider model
# --------------------------------------------------------------------------- #


def test_get_chat_model_wraps_the_built_model(monkeypatch):
    inner = FakeChat("x")
    monkeypatch.setitem(llm._BUILDERS, "openai", lambda settings: inner)
    model = get_chat_model(SimpleNamespace(LLM_PROVIDER=" OpenAI "))
    assert isinstance(model, ResilientChatModel)
    assert model.wrapped is inner


def test_get_chat_model_returns_none_when_the_builder_has_no_model(monkeypatch):
    monkeypatch.setitem(llm._BUILDERS, "openai", lambda settings: None)
    assert get_chat_model(SimpleNamespace(LLM_PROVIDER="openai")) is None


def test_get_chat_model_returns_none_for_unknown_provider():
    assert get_chat_model(SimpleNamespace(LLM_PROVIDER="nope")) is None
    assert get_chat_model(SimpleNamespace(LLM_PROVIDER="")) is None


def test_get_chat_model_swallows_builder_errors(monkeypatch):
    def broken(settings):
        raise RuntimeError("api key sk-secret rejected")

    monkeypatch.setitem(llm._BUILDERS, "openai", broken)
    assert get_chat_model(SimpleNamespace(LLM_PROVIDER="openai")) is None

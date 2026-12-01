"""Tests for Prometheus metrics (task 28.3, Requirement 10.8).

Metrics live in one process-wide registry, so tests compare values before and
after (``delta``) instead of asserting absolute numbers.
"""

from types import SimpleNamespace
from typing import Optional

import httpx
import pytest
from fastapi import FastAPI, HTTPException

from backend.core import metrics, resilience
from backend.core.config import Settings
from backend.core.metrics import REGISTRY, install_metrics
from backend.core.rate_limit import RateLimitPolicy, install_rate_limiting
from backend.infrastructure.llm import ResilientChatModel
from backend.main import create_app
from backend.services.user_repository import DuplicateEmailError, UserRepository, get_user_repository


def make_cfg(**overrides) -> Settings:
    values = {"RATE_LIMIT_ENABLED": False}
    values.update(overrides)
    return Settings(_env_file=None, **values)


def sample(metric: str, /, **labels: str) -> float:
    return REGISTRY.get_sample_value(metric, labels) or 0.0


class Delta:
    """Change of a sample since the object was created."""

    def __init__(self, metric: str, /, **labels: str) -> None:
        self.metric, self.labels = metric, labels
        self.start = sample(metric, **labels)

    @property
    def value(self) -> float:
        return sample(self.metric, **self.labels) - self.start


def build_app(cfg: Optional[Settings] = None, *, rate_limited: bool = False) -> FastAPI:
    cfg = cfg or make_cfg()
    app = FastAPI()

    @app.get("/items/{item_id}")
    async def get_item(item_id: int):
        return {"id": item_id}

    @app.get("/unavailable")
    async def unavailable():
        raise HTTPException(status_code=503, detail="down")

    if rate_limited:
        install_rate_limiting(app, cfg)
    install_metrics(app, cfg)
    return app


def client_for(app: FastAPI) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@pytest.fixture(autouse=True)
def clean_breakers():
    resilience.reset_circuit_breakers()
    yield
    resilience.reset_circuit_breakers()


# --------------------------------------------------------------------------- #
# HTTP metrics
# --------------------------------------------------------------------------- #

ITEM_ROUTE = "/items/{item_id}"


async def test_requests_are_counted_by_route_template_not_raw_path():
    count = Delta(
        "gapfinder_http_requests_total", method="GET", route=ITEM_ROUTE, status_class="2xx"
    )
    timed = Delta(
        "gapfinder_http_request_duration_seconds_count", method="GET", route=ITEM_ROUTE
    )
    async with client_for(build_app()) as client:
        assert (await client.get("/items/12345")).status_code == 200
        assert (await client.get("/items/67890")).status_code == 200
        body = (await client.get("/metrics")).text

    assert count.value == 2
    assert timed.value == 2
    assert "12345" not in body and "67890" not in body


async def test_status_classes_and_unmatched_routes():
    errors = Delta(
        "gapfinder_http_requests_total", method="GET", route="/unavailable", status_class="5xx"
    )
    invalid = Delta(
        "gapfinder_http_requests_total", method="GET", route=ITEM_ROUTE, status_class="4xx"
    )
    missing = Delta(
        "gapfinder_http_requests_total", method="GET", route="unmatched", status_class="4xx"
    )
    async with client_for(build_app()) as client:
        assert (await client.get("/unavailable")).status_code == 503
        assert (await client.get("/items/not-a-number")).status_code == 422
        assert (await client.get("/no/such/path/9f3a")).status_code == 404

    assert (errors.value, invalid.value, missing.value) == (1, 1, 1)


async def test_metrics_endpoint_serves_text_and_does_not_count_itself():
    app = build_app()
    async with client_for(app) as client:
        await client.get("/items/1")
        response = await client.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "gapfinder_http_requests_total" in response.text
    assert "gapfinder_quiz_generations_total" in response.text
    assert sample(
        "gapfinder_http_requests_total", method="GET", route="/metrics", status_class="2xx"
    ) == 0
    assert "/metrics" not in app.openapi()["paths"]


async def test_disabled_metrics_add_no_endpoint_and_no_middleware():
    count = Delta(
        "gapfinder_http_requests_total", method="GET", route=ITEM_ROUTE, status_class="2xx"
    )
    async with client_for(build_app(make_cfg(METRICS_ENABLED=False))) as client:
        assert (await client.get("/metrics")).status_code == 404
        assert (await client.get("/items/1")).status_code == 200
    assert count.value == 0


async def test_custom_path_is_served_and_skipped():
    async with client_for(build_app(make_cfg(METRICS_PATH="/internal/prom"))) as client:
        assert (await client.get("/internal/prom")).status_code == 200
        assert (await client.get("/metrics")).status_code == 404
    assert sample(
        "gapfinder_http_requests_total", method="GET", route="/internal/prom", status_class="2xx"
    ) == 0


# --------------------------------------------------------------------------- #
# Access control and exemptions
# --------------------------------------------------------------------------- #


async def test_metrics_is_limited_to_allowed_networks():
    # The test client connects from 127.0.0.1.
    outside = make_cfg(METRICS_ALLOWED_NETWORKS="10.0.0.0/8")
    async with client_for(build_app(outside)) as client:
        assert (await client.get("/metrics")).status_code == 403
    inside = make_cfg(METRICS_ALLOWED_NETWORKS="10.0.0.0/8, 127.0.0.0/8")
    async with client_for(build_app(inside)) as client:
        assert (await client.get("/metrics")).status_code == 200
    anywhere = make_cfg(METRICS_ALLOWED_NETWORKS="")
    async with client_for(build_app(anywhere)) as client:
        assert (await client.get("/metrics")).status_code == 200


def test_invalid_network_is_rejected_at_startup():
    with pytest.raises(ValueError, match="METRICS_ALLOWED_NETWORKS"):
        build_app(make_cfg(METRICS_ALLOWED_NETWORKS="not-a-network"))


async def test_metrics_token_is_required_when_configured():
    app = build_app(make_cfg(METRICS_AUTH_TOKEN="s3cret-scrape-token"))
    async with client_for(app) as client:
        missing = await client.get("/metrics")
        wrong = await client.get("/metrics", headers={"Authorization": "Bearer nope"})
        basic = await client.get("/metrics", headers={"Authorization": "Basic s3cret-scrape-token"})
        right = await client.get(
            "/metrics", headers={"Authorization": "Bearer s3cret-scrape-token"}
        )

    assert (missing.status_code, wrong.status_code, basic.status_code) == (401, 401, 401)
    assert missing.headers["www-authenticate"] == "Bearer"
    assert right.status_code == 200
    assert "s3cret-scrape-token" not in right.text


async def test_metrics_is_exempt_from_rate_limiting_and_429_is_counted_by_template():
    cfg = make_cfg(RATE_LIMIT_ENABLED=True, RATE_LIMIT_DEFAULT="1/minute")
    assert RateLimitPolicy(cfg).match("GET", "/metrics") is None
    limited = Delta(
        "gapfinder_http_requests_total", method="GET", route=ITEM_ROUTE, status_class="4xx"
    )
    async with client_for(build_app(cfg, rate_limited=True)) as client:
        assert (await client.get("/items/1")).status_code == 200
        assert (await client.get("/items/2")).status_code == 429
        assert [(await client.get("/metrics")).status_code for _ in range(3)] == [200] * 3
    assert limited.value == 1


def test_metrics_path_is_exempt_from_https_redirect_unless_disabled():
    assert "/metrics" in make_cfg().https_redirect_exempt_paths
    assert "/metrics" not in make_cfg(METRICS_ENABLED=False).https_redirect_exempt_paths


# --------------------------------------------------------------------------- #
# Business events
# --------------------------------------------------------------------------- #


def test_record_event_counts_known_outcomes_and_bounds_labels():
    ok = Delta("gapfinder_quiz_generations_total", outcome="success")
    other = Delta("gapfinder_quiz_generations_total", outcome="other")
    metrics.record_event("quiz_generations", "success")
    metrics.record_event("quiz_generations", "user-supplied-garbage")
    metrics.record_event("no_such_event", "success")  # ignored, does not raise
    assert (ok.value, other.value) == (1, 1)


@pytest.fixture
def auth_app():
    users: dict[str, object] = {}

    class FakeUsers(UserRepository):
        async def get_by_id(self, user_id):
            return next((u for u in users.values() if u.id == user_id), None)

        async def get_by_email(self, email):
            return users.get(email.strip().lower())

        async def create(self, user):
            if user.email in users:
                raise DuplicateEmailError("Email already registered")
            users[user.email] = user
            return user

        async def save(self, user):
            users[user.email] = user

    app = create_app()
    app.dependency_overrides[get_user_repository] = lambda: FakeUsers()
    return app


async def test_registration_and_login_events(auth_app):
    registered = Delta("gapfinder_user_registrations_total", outcome="success")
    conflict = Delta("gapfinder_user_registrations_total", outcome="conflict")
    login_ok = Delta("gapfinder_user_logins_total", outcome="success")
    login_bad = Delta("gapfinder_user_logins_total", outcome="failure")
    account = {
        "email": "metrics.user@example.com",
        "password": "correct horse battery",
        "full_name": "Metrics User",
        "role": "student",
    }
    async with client_for(auth_app) as client:
        assert (await client.post("/api/auth/register", json=account)).status_code == 201
        assert (await client.post("/api/auth/register", json=account)).status_code == 409
        bad = {"email": account["email"], "password": "wrong password!"}
        assert (await client.post("/api/auth/login", json=bad)).status_code == 401
        good = {"email": account["email"], "password": account["password"]}
        assert (await client.post("/api/auth/login", json=good)).status_code == 200
        body = (await client.get("/metrics")).text

    assert (registered.value, conflict.value) == (1, 1)
    assert (login_ok.value, login_bad.value) == (1, 1)
    assert "metrics.user" not in body
    assert 'route="/api/auth/login"' in body


async def test_real_app_serves_metrics_and_exempts_them_from_rate_limits():
    app = create_app()
    async with client_for(app) as client:
        response = await client.get("/metrics")
    assert response.status_code == 200
    assert "# TYPE gapfinder_http_requests_total counter" in response.text
    assert "/metrics" not in app.openapi()["paths"]


# --------------------------------------------------------------------------- #
# LLM token usage
# --------------------------------------------------------------------------- #


def test_extract_token_usage_from_provider_shapes():
    openai = SimpleNamespace(
        usage_metadata=None,
        response_metadata={
            "token_usage": {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16}
        },
    )
    assert metrics.extract_token_usage(openai) == {
        "prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16,
    }
    langchain = SimpleNamespace(
        usage_metadata={"input_tokens": 7, "output_tokens": 3}, response_metadata={}
    )
    assert metrics.extract_token_usage(langchain) == {
        "prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10,
    }
    gemini = SimpleNamespace(
        response_metadata={"usage_metadata": {"prompt_token_count": 4, "candidates_token_count": 2}}
    )
    assert metrics.extract_token_usage(gemini) == {
        "prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6,
    }
    total_only = SimpleNamespace(response_metadata={"usage": {"total_tokens": 9}})
    assert metrics.extract_token_usage(total_only) == {"total_tokens": 9}


@pytest.mark.parametrize(
    "response",
    [
        "plain text",
        None,
        SimpleNamespace(response_metadata={}),
        SimpleNamespace(usage_metadata={"input_tokens": True, "output_tokens": -3}),
        SimpleNamespace(response_metadata={"token_usage": {"prompt_tokens": "12"}}),
    ],
)
def test_extract_token_usage_ignores_missing_or_invalid_counts(response):
    assert metrics.extract_token_usage(response) is None


class FakeLLM:
    model_name = "unit-test-model"

    def __init__(self, *outcomes) -> None:
        self.outcomes = list(outcomes)
        self.calls = 0

    async def ainvoke(self, input, **kwargs):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def llm_cfg(**overrides) -> Settings:
    values = {
        "LLM_RETRY_MAX_ATTEMPTS": 1,
        "RETRY_BASE_DELAY_SECONDS": 0,
        "CIRCUIT_BREAKER_FAILURE_THRESHOLD": 1,
    }
    values.update(overrides)
    return make_cfg(**values)


def llm_labels(operation: str = "background", **extra: str) -> dict[str, str]:
    return {"model": "unit-test-model", "operation": operation, **extra}


async def test_llm_wrapper_records_calls_duration_and_tokens():
    reply = SimpleNamespace(
        content="hi",
        response_metadata={
            "token_usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28}
        },
    )
    calls = Delta("gapfinder_llm_requests_total", **llm_labels(outcome="success"))
    timed = Delta("gapfinder_llm_request_duration_seconds_count", **llm_labels())
    prompt = Delta("gapfinder_llm_tokens_total", **llm_labels(type="prompt"))
    completion = Delta("gapfinder_llm_tokens_total", **llm_labels(type="completion"))

    model = ResilientChatModel(FakeLLM(reply), cfg=llm_cfg(), name="llm-metrics-ok")
    assert await model.ainvoke(["hello"]) is reply

    assert (calls.value, timed.value) == (1, 1)
    assert (prompt.value, completion.value) == (20, 8)


async def test_llm_operation_is_the_route_template_of_the_request():
    reply = SimpleNamespace(usage_metadata={"input_tokens": 3, "output_tokens": 4})
    app = FastAPI()
    model = ResilientChatModel(
        FakeLLM(reply), cfg=llm_cfg(), name="llm-metrics-route"
    )

    @app.post("/ask/{session_id}")
    async def ask(session_id: str):
        await model.ainvoke(["q"])
        return {}

    install_metrics(app, make_cfg())
    labels = llm_labels("/ask/{session_id}")
    tokens = Delta("gapfinder_llm_tokens_total", **labels, type="prompt")
    async with client_for(app) as client:
        assert (await client.post("/ask/abc-123")).status_code == 200
    assert tokens.value == 3


async def test_llm_operation_scope_overrides_the_route():
    reply = SimpleNamespace(usage_metadata={"input_tokens": 1, "output_tokens": 1})
    tokens = Delta("gapfinder_llm_tokens_total", **llm_labels("quiz_generation", type="completion"))
    model = ResilientChatModel(FakeLLM(reply), cfg=llm_cfg(), name="llm-metrics-scope")
    with metrics.llm_operation_scope("quiz_generation"):
        await model.ainvoke(["q"])
    assert tokens.value == 1


async def test_llm_failures_and_open_circuit_are_recorded_without_tokens():
    errors = Delta("gapfinder_llm_requests_total", **llm_labels(outcome="error"))
    rejected = Delta("gapfinder_llm_requests_total", **llm_labels(outcome="circuit_open"))
    inner = FakeLLM(ConnectionError("provider down"))
    model = ResilientChatModel(inner, cfg=llm_cfg(), name="llm-metrics-open")

    with pytest.raises(ConnectionError):
        await model.ainvoke(["q"])
    with pytest.raises(resilience.CircuitOpenError):
        await model.ainvoke(["q"])

    assert (errors.value, rejected.value) == (1, 1)
    assert inner.calls == 1


async def test_llm_metrics_failure_never_breaks_the_call(monkeypatch):
    class Boom:
        def labels(self, **_):
            raise RuntimeError("registry broken")

    monkeypatch.setattr(metrics, "LLM_REQUESTS", Boom())
    reply = SimpleNamespace(content="fine")
    model = ResilientChatModel(FakeLLM(reply), cfg=llm_cfg(), name="llm-metrics-safe")
    assert await model.ainvoke(["q"]) is reply


# --------------------------------------------------------------------------- #
# Circuit breaker gauge
# --------------------------------------------------------------------------- #


def test_circuit_breaker_state_is_exported_at_scrape_time():
    cfg = make_cfg(CIRCUIT_BREAKER_FAILURE_THRESHOLD=1)
    breaker = resilience.get_circuit_breaker("gauge-test", cfg)

    def states() -> dict[str, float]:
        return {
            s: sample("gapfinder_circuit_breaker_state", name="gauge-test", state=s)
            for s in ("closed", "open", "half_open")
        }

    assert states() == {"closed": 1.0, "open": 0.0, "half_open": 0.0}
    breaker._on_failure(breaker._before_call())
    assert states() == {"closed": 0.0, "open": 1.0, "half_open": 0.0}

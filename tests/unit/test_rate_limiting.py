"""Tests for API rate limiting (task 25.4, Req 10.6).

Each test builds a small FastAPI app with ``install_rate_limiting`` and
``install_security`` and real settings objects, so the real middleware, SlowAPI
limiter and ``limits`` storage are exercised. The real auth routes are covered
in ``tests/integration/test_security.py``.
"""

import uuid

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.core.config import Settings
from backend.core.rate_limit import RateLimitPolicy, install_rate_limiting, parse_limits
from backend.core.security_headers import install_security
from backend.models.user import UserRole
from backend.services.auth_service import AuthService, get_auth_service

ORIGIN = "https://app.example.com"
LOGIN = "/api/auth/login"
REGISTER = "/api/auth/register"


def make_app(**overrides) -> tuple[TestClient, FastAPI]:
    values = {
        "RATE_LIMIT_ENABLED": True,
        "RATE_LIMIT_DEFAULT": "3/minute",
        "RATE_LIMIT_LOGIN": "2/minute",
        "RATE_LIMIT_REGISTER": "1/minute",
        "CORS_ALLOWED_ORIGINS": ORIGIN,
    }
    values.update(overrides)
    cfg = Settings(_env_file=None, **values)
    app = FastAPI()

    @app.get("/health")
    async def health():
        return {"status": "healthy"}

    @app.post(LOGIN)
    async def login():
        return {"ok": "login"}

    @app.post(REGISTER)
    async def register():
        return {"ok": "register"}

    @app.get("/api/other")
    async def other():
        return {"ok": "other"}

    @app.get("/api/another")
    async def another():
        return {"ok": "another"}

    install_rate_limiting(app, cfg)  # before install_security, as in backend.main
    install_security(app, cfg)
    return TestClient(app), app


def bearer(user_id: uuid.UUID) -> dict[str, str]:
    token = get_auth_service().create_access_token(user_id, UserRole.STUDENT)
    return {"Authorization": f"Bearer {token}"}


def hit(client: TestClient, times: int, method: str = "POST", path: str = LOGIN, **kw):
    return [client.request(method, path, **kw).status_code for _ in range(times)]


# --------------------------------------------------------------------- #
# Limit enforcement and response shape
# --------------------------------------------------------------------- #
def test_returns_429_after_the_limit_is_used_up():
    client, _ = make_app()
    assert hit(client, 4) == [200, 200, 429, 429]


def test_429_body_is_a_json_detail_and_has_retry_after():
    client, _ = make_app()
    hit(client, 2)
    resp = client.post(LOGIN)
    assert resp.status_code == 429
    assert resp.headers["content-type"].startswith("application/json")
    body = resp.json()
    assert list(body) == ["detail"]
    assert body["detail"].startswith("Rate limit exceeded")
    retry_after = int(resp.headers["retry-after"])
    assert 1 <= retry_after <= 60
    assert str(retry_after) in body["detail"]


def test_successful_responses_report_the_remaining_budget():
    client, _ = make_app()
    first, second = client.post(LOGIN), client.post(LOGIN)
    assert first.headers["x-ratelimit-limit"] == "2"
    assert first.headers["x-ratelimit-remaining"] == "1"
    assert second.headers["x-ratelimit-remaining"] == "0"
    assert 1 <= int(second.headers["x-ratelimit-reset"]) <= 60
    rejected = client.post(LOGIN)
    assert rejected.headers["x-ratelimit-limit"] == "2"
    assert rejected.headers["x-ratelimit-remaining"] == "0"


def test_rate_limit_headers_can_be_switched_off_but_429_keeps_retry_after():
    client, _ = make_app(RATE_LIMIT_HEADERS_ENABLED=False)
    ok = client.post(LOGIN)
    assert "x-ratelimit-limit" not in ok.headers
    hit(client, 1)
    rejected = client.post(LOGIN)
    assert rejected.status_code == 429
    assert "x-ratelimit-limit" not in rejected.headers
    assert "retry-after" in rejected.headers


def test_429_carries_security_and_cors_headers():
    client, _ = make_app()
    hit(client, 2)
    resp = client.post(LOGIN, headers={"Origin": ORIGIN})
    assert resp.status_code == 429
    assert resp.headers["x-frame-options"] == "DENY"
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert "content-security-policy" in resp.headers
    assert resp.headers["access-control-allow-origin"] == ORIGIN


# --------------------------------------------------------------------- #
# Per-endpoint rules
# --------------------------------------------------------------------- #
def test_each_endpoint_has_its_own_budget():
    client, _ = make_app()
    assert hit(client, 3) == [200, 200, 429]  # login exhausted
    assert hit(client, 2, path=REGISTER) == [200, 429]  # register: 1/minute
    assert hit(client, 1, "GET", "/api/other") == [200]  # default is untouched


def test_endpoint_rule_replaces_the_default_limit():
    client, _ = make_app()  # default 3/minute, login 2/minute
    assert hit(client, 3, "GET", "/api/other") == [200, 200, 200]
    assert hit(client, 1, "GET", "/api/other") == [429]
    assert hit(client, 3) == [200, 200, 429]


def test_unlisted_endpoints_share_one_default_counter_per_client():
    # The default rule counts per client; paths without a rule share it.
    client, _ = make_app()
    assert client.get("/api/other").status_code == 200
    assert client.get("/api/another").status_code == 200
    assert client.get("/api/other").status_code == 200
    assert client.get("/api/another").status_code == 429


def test_empty_endpoint_limit_falls_back_to_default_and_empty_default_is_unlimited():
    client, _ = make_app(RATE_LIMIT_LOGIN="")
    assert hit(client, 4) == [200, 200, 200, 429]  # default 3/minute

    client, _ = make_app(RATE_LIMIT_DEFAULT="")
    assert set(hit(client, 10, "GET", "/api/other")) == {200}
    assert hit(client, 3) == [200, 200, 429]  # login rule still applies


def test_multiple_limits_must_all_hold():
    client, _ = make_app(RATE_LIMIT_LOGIN="1/minute;5/hour")
    assert hit(client, 2) == [200, 429]


def test_policy_matches_method_and_ignores_trailing_slash():
    policy = RateLimitPolicy(Settings(_env_file=None, RATE_LIMIT_LOGIN="2/minute"))
    assert policy.match("POST", LOGIN).name == "auth_login"
    assert policy.match("POST", LOGIN + "/").name == "auth_login"
    assert policy.match("GET", LOGIN).name == "default"
    assert policy.match("GET", "/health") is None


def test_invalid_limit_strings_fail_at_startup():
    with pytest.raises(ValueError):
        parse_limits("5/fortnight", "RATE_LIMIT_LOGIN")
    with pytest.raises(ValueError):
        make_app(RATE_LIMIT_LOGIN="lots")


# --------------------------------------------------------------------- #
# Who is counted
# --------------------------------------------------------------------- #
def test_users_have_separate_buckets():
    client, _ = make_app()
    alice, bob = bearer(uuid.uuid4()), bearer(uuid.uuid4())
    assert hit(client, 3, headers=alice) == [200, 200, 429]
    assert hit(client, 1, headers=bob) == [200]
    assert hit(client, 1) == [200]  # anonymous client (by IP) is separate too


def test_user_bucket_follows_the_user_not_the_address():
    client, _ = make_app(RATE_LIMIT_TRUST_FORWARDED_FOR=True)
    alice = bearer(uuid.uuid4())
    hit(client, 2, headers={**alice, "X-Forwarded-For": "10.0.0.1"})
    resp = client.post(LOGIN, headers={**alice, "X-Forwarded-For": "10.0.0.2"})
    assert resp.status_code == 429


def test_forwarded_for_creates_separate_buckets_only_when_trusted():
    client, _ = make_app(RATE_LIMIT_TRUST_FORWARDED_FOR=True)
    assert hit(client, 3, headers={"X-Forwarded-For": "10.0.0.1"}) == [200, 200, 429]
    assert hit(client, 1, headers={"X-Forwarded-For": "10.0.0.2"}) == [200]


def test_spoofed_forwarded_for_cannot_evade_the_limit_by_default():
    client, _ = make_app()
    statuses = [
        client.post(LOGIN, headers={"X-Forwarded-For": f"10.0.0.{i}"}).status_code
        for i in range(4)
    ]
    assert statuses == [200, 200, 429, 429]


def test_forged_or_garbage_tokens_cannot_pick_their_own_bucket():
    client, _ = make_app()
    forged = AuthService("a-completely-different-secret-key").create_access_token(
        uuid.uuid4(), UserRole.STUDENT
    )
    tokens = [forged, "not-a-jwt", forged[:-3] + "abc", AuthService("another-key-123456").create_access_token(
        uuid.uuid4(), UserRole.ADMIN)]
    statuses = [
        client.post(LOGIN, headers={"Authorization": f"Bearer {t}"}).status_code for t in tokens
    ]
    assert statuses == [200, 200, 429, 429]


def test_refresh_token_does_not_select_a_user_bucket():
    client, _ = make_app()
    refresh = get_auth_service().create_refresh_token(uuid.uuid4())
    statuses = [
        client.post(LOGIN, headers={"Authorization": f"Bearer {refresh}"}).status_code
        for _ in range(3)
    ]
    assert statuses == [200, 200, 429]


# --------------------------------------------------------------------- #
# Exemptions and switches
# --------------------------------------------------------------------- #
def test_health_is_never_limited_or_counted():
    client, _ = make_app(RATE_LIMIT_DEFAULT="1/minute")
    responses = [client.get("/health") for _ in range(20)]
    assert {r.status_code for r in responses} == {200}
    assert "x-ratelimit-limit" not in responses[0].headers


def test_options_requests_are_not_counted():
    client, _ = make_app()
    preflight = {
        "Origin": ORIGIN,
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "Authorization",
    }
    codes = [client.options(LOGIN, headers=preflight).status_code for _ in range(10)]
    assert set(codes) == {200}
    assert hit(client, 2) == [200, 200]  # the budget is untouched


def test_disabled_limiter_never_blocks_and_adds_no_headers():
    client, _ = make_app(RATE_LIMIT_ENABLED=False)
    responses = [client.post(LOGIN) for _ in range(10)]
    assert {r.status_code for r in responses} == {200}
    assert "x-ratelimit-limit" not in responses[0].headers


def test_limiter_can_be_toggled_and_reset_at_runtime():
    client, app = make_app()
    assert hit(client, 3) == [200, 200, 429]
    app.state.limiter.reset()
    assert hit(client, 1) == [200]
    app.state.limiter.enabled = False
    assert set(hit(client, 5)) == {200}
    app.state.limiter.enabled = True
    app.state.limiter.reset()
    assert hit(client, 3) == [200, 200, 429]


def test_storage_failure_lets_the_request_through(monkeypatch):
    client, app = make_app()

    def broken(*args, **kwargs):
        raise RuntimeError("storage down")

    monkeypatch.setattr(app.state.limiter.limiter, "hit", broken)
    assert set(hit(client, 5)) == {200}

"""Tests for CORS, security headers and HTTPS enforcement (task 25.3, Req 10.3)."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.core.config import Settings
from backend.core.security_headers import install_security

ORIGIN = "https://app.example.com"


class _NoRedirectClient(TestClient):
    """TestClient that does not follow redirects unless asked to."""

    def request(self, *args, **kwargs):
        # httpx passes a UseClientDefault sentinel (not None) when unspecified.
        if not isinstance(kwargs.get("follow_redirects"), bool):
            kwargs["follow_redirects"] = False
        return super().request(*args, **kwargs)


def make_client(**overrides) -> TestClient:
    values = {"CORS_ALLOWED_ORIGINS": ORIGIN}
    values.update(overrides)
    cfg = Settings(_env_file=None, **values)
    app = FastAPI()

    @app.get("/ping")
    async def ping():
        return {"ok": True}

    @app.get("/health")
    async def health():
        return {"status": "healthy"}

    install_security(app, cfg)
    return _NoRedirectClient(app, base_url="http://testserver")


def test_security_headers_on_api_response():
    r = make_client().get("/ping")
    assert r.status_code == 200
    assert "default-src 'none'" in r.headers["content-security-policy"]
    assert r.headers["x-frame-options"] == "DENY"
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["referrer-policy"]
    assert "camera=()" in r.headers["permissions-policy"]
    assert "strict-transport-security" not in r.headers  # plain HTTP


def test_docs_paths_get_relaxed_csp():
    client = make_client()
    docs = client.get("/docs")
    api = client.get("/ping")
    assert "cdn.jsdelivr.net" in docs.headers["content-security-policy"]
    assert "cdn.jsdelivr.net" not in api.headers["content-security-policy"]


def test_hsts_only_over_https():
    client = make_client()
    r = client.get("/ping", headers={"X-Forwarded-Proto": "https"})
    assert r.headers["strict-transport-security"] == (
        "max-age=31536000; includeSubDomains"
    )


def test_hsts_not_trusted_without_forwarded_proto_trust():
    r = make_client(HTTPS_TRUST_FORWARDED_PROTO=False).get(
        "/ping", headers={"X-Forwarded-Proto": "https"}
    )
    assert "strict-transport-security" not in r.headers


def test_security_headers_can_be_disabled_or_omitted():
    r = make_client(SECURITY_HEADERS_ENABLED=False).get("/ping")
    assert "x-frame-options" not in r.headers
    r = make_client(SECURITY_X_FRAME_OPTIONS="").get("/ping")
    assert "x-frame-options" not in r.headers
    assert "x-content-type-options" in r.headers


def test_cors_allowed_origin_with_credentials():
    r = make_client().get("/ping", headers={"Origin": ORIGIN})
    assert r.headers["access-control-allow-origin"] == ORIGIN
    assert r.headers["access-control-allow-credentials"] == "true"


def test_cors_disallowed_origin_gets_no_cors_headers():
    r = make_client().get("/ping", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in r.headers


def test_cors_preflight_uses_configured_methods_and_headers():
    client = make_client()
    ok = client.options(
        "/ping",
        headers={
            "Origin": ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Authorization",
        },
    )
    assert ok.status_code == 200
    assert ok.headers["access-control-allow-origin"] == ORIGIN
    assert "x-frame-options" in ok.headers  # headers also on preflight
    bad = client.options(
        "/ping",
        headers={"Origin": ORIGIN, "Access-Control-Request-Method": "TRACE"},
    )
    assert bad.status_code == 400


def test_wildcard_origin_with_credentials_is_rejected():
    with pytest.raises(ValueError):
        Settings(_env_file=None, CORS_ALLOWED_ORIGINS="*", CORS_ALLOW_CREDENTIALS=True)
    cfg = Settings(_env_file=None, CORS_ALLOWED_ORIGINS="*", CORS_ALLOW_CREDENTIALS=False)
    assert cfg.cors_origins == ["*"]


PREFLIGHT = {"Access-Control-Request-Method": "POST",
             "Access-Control-Request-Headers": "Authorization, Content-Type"}


def test_cors_defaults_are_local_dev_origins_without_wildcard():
    cfg = Settings(_env_file=None)
    assert cfg.cors_origins == ["http://localhost:3000", "http://localhost:8000"]
    assert cfg.CORS_ALLOW_CREDENTIALS is True
    assert "*" not in cfg.cors_origins


def test_cors_origins_come_from_environment(monkeypatch):
    monkeypatch.setenv(
        "CORS_ALLOWED_ORIGINS", "https://app.example.com, https://admin.example.com:8443"
    )
    cfg = Settings(_env_file=None)
    assert cfg.cors_origins == ["https://app.example.com", "https://admin.example.com:8443"]


@pytest.mark.parametrize("origin", [
    "app.example.com", "https://app.example.com/", "https://app.example.com/path",
    "ftp://app.example.com", "https://", "https://app.example.com:port",
])
def test_malformed_cors_origin_is_rejected(origin):
    with pytest.raises(ValueError):
        Settings(_env_file=None, CORS_ALLOWED_ORIGINS=origin)


def test_every_configured_origin_is_allowed_and_others_are_not():
    other = "https://admin.example.com"
    client = make_client(CORS_ALLOWED_ORIGINS=f"{ORIGIN},{other}")
    for origin in (ORIGIN, other):
        r = client.get("/ping", headers={"Origin": origin})
        assert r.headers["access-control-allow-origin"] == origin
        assert r.headers["vary"].lower().count("origin") == 1
    r = client.get("/ping", headers={"Origin": "https://app.example.com:444"})
    assert "access-control-allow-origin" not in r.headers


def test_cors_exposes_rate_limit_headers_by_default():
    r = make_client().get("/ping", headers={"Origin": ORIGIN})
    exposed = {h.strip().lower() for h in r.headers["access-control-expose-headers"].split(",")}
    assert {"x-ratelimit-limit", "x-ratelimit-remaining", "x-ratelimit-reset",
            "retry-after"} <= exposed


def test_cors_expose_headers_can_be_overridden_or_emptied():
    r = make_client(CORS_EXPOSE_HEADERS="X-Custom").get("/ping", headers={"Origin": ORIGIN})
    assert r.headers["access-control-expose-headers"] == "X-Custom"
    r = make_client(CORS_EXPOSE_HEADERS="").get("/ping", headers={"Origin": ORIGIN})
    assert "access-control-expose-headers" not in r.headers


def test_cors_preflight_advertises_credentials_methods_headers_and_max_age():
    r = make_client(CORS_MAX_AGE_SECONDS=1234).options(
        "/ping", headers={"Origin": ORIGIN, **PREFLIGHT}
    )
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == ORIGIN
    assert r.headers["access-control-allow-credentials"] == "true"
    assert r.headers["access-control-max-age"] == "1234"
    assert "POST" in r.headers["access-control-allow-methods"]
    allowed = r.headers["access-control-allow-headers"].lower()
    assert "authorization" in allowed and "content-type" in allowed


def test_cors_preflight_from_disallowed_origin_is_refused():
    r = make_client().options("/ping", headers={"Origin": "https://evil.example", **PREFLIGHT})
    assert r.status_code == 400
    assert "access-control-allow-origin" not in r.headers


def test_cors_credentials_can_be_disabled():
    client = make_client(CORS_ALLOW_CREDENTIALS=False)
    r = client.get("/ping", headers={"Origin": ORIGIN})
    assert r.headers["access-control-allow-origin"] == ORIGIN
    assert "access-control-allow-credentials" not in r.headers
    r = client.options("/ping", headers={"Origin": ORIGIN, **PREFLIGHT})
    assert "access-control-allow-credentials" not in r.headers


def test_cors_request_without_origin_has_no_cors_headers():
    r = make_client().get("/ping")
    assert not any(name.startswith("access-control-") for name in r.headers)


def test_invalid_redirect_status_code_is_rejected():
    with pytest.raises(ValueError):
        Settings(_env_file=None, HTTPS_REDIRECT_STATUS_CODE=200)


def test_https_redirect_disabled_by_default():
    r = make_client().get("/ping")
    assert r.status_code == 200


def test_https_redirect_redirects_http():
    r = make_client(HTTPS_REDIRECT_ENABLED=True).get("/ping?x=1")
    assert r.status_code == 307
    assert r.headers["location"] == "https://testserver/ping?x=1"


def test_https_redirect_honors_forwarded_proto():
    client = make_client(HTTPS_REDIRECT_ENABLED=True)
    r = client.get("/ping", headers={"X-Forwarded-Proto": "https"})
    assert r.status_code == 200
    assert "strict-transport-security" in r.headers
    r = client.get("/ping", headers={"X-Forwarded-Proto": "http"})
    assert r.status_code == 307


def test_https_redirect_ignores_forwarded_proto_when_not_trusted():
    client = make_client(HTTPS_REDIRECT_ENABLED=True, HTTPS_TRUST_FORWARDED_PROTO=False)
    r = client.get("/ping", headers={"X-Forwarded-Proto": "https"})
    assert r.status_code == 307


def test_https_redirect_exempts_health_path_and_custom_status():
    client = make_client(HTTPS_REDIRECT_ENABLED=True, HTTPS_REDIRECT_STATUS_CODE=308)
    assert client.get("/health").status_code == 200
    assert client.get("/ping").status_code == 308


def test_main_app_has_security_middleware():
    from backend.main import app

    names = {m.cls.__name__ for m in app.user_middleware}
    assert {"CORSMiddleware", "SecurityHeadersMiddleware"} <= names

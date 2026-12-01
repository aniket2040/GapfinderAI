"""Tests for the OpenAPI documentation (backend/core/openapi.py).

Requirements 10.6 and 12.5.
"""

import copy

import pytest

from backend.core.config import Settings
from backend.core.openapi import (
    ERROR_SCHEMA,
    MESSAGE_ERROR_SCHEMA,
    OPENAPI_TAGS,
    build_description,
    enrich_schema,
)
from backend.main import app

HTTP_METHODS = ("get", "post", "put", "patch", "delete")


@pytest.fixture(scope="module")
def schema():
    return app.openapi()


def _operations(schema):
    for path, item in schema["paths"].items():
        for method in HTTP_METHODS:
            if method in item:
                yield path, method, item[method]


def test_schema_generates_with_metadata(schema):
    assert schema["info"]["title"] == app.title
    assert schema["info"]["version"] == app.version
    assert "JWT bearer tokens" in schema["info"]["description"]
    assert [tag["name"] for tag in schema["tags"]] == [t["name"] for t in OPENAPI_TAGS]


def test_schema_is_generated_once(schema):
    assert app.openapi() is schema


def test_bearer_security_scheme_is_documented(schema):
    scheme = schema["components"]["securitySchemes"]["BearerAuth"]
    assert scheme["type"] == "http"
    assert scheme["scheme"] == "bearer"
    assert scheme["bearerFormat"] == "JWT"
    assert scheme["description"]


def test_every_endpoint_has_summary_description_and_known_tag(schema):
    known_tags = {tag["name"] for tag in OPENAPI_TAGS}
    for path, method, operation in _operations(schema):
        label = f"{method.upper()} {path}"
        assert operation.get("summary"), label
        assert operation.get("description"), label
        assert operation.get("tags") and set(operation["tags"]) <= known_tags, label


def test_protected_endpoints_document_401_and_public_ones_do_not(schema):
    public = {
        ("post", "/api/auth/register"),
        ("post", "/api/auth/login"),
        ("post", "/api/auth/refresh"),
        ("get", "/health"),
        ("get", "/health/ready"),
    }
    for path, method, operation in _operations(schema):
        label = f"{method.upper()} {path}"
        if (method, path) in public:
            assert "security" not in operation, label
            assert "401" not in operation["responses"] or path.startswith("/api/auth"), label
        else:
            assert operation.get("security"), label
            response = operation["responses"]["401"]
            assert "WWW-Authenticate" in response["headers"], label


def test_error_responses_have_a_body_schema(schema):
    for path, method, operation in _operations(schema):
        for status, response in operation["responses"].items():
            if status[0] in "45":
                assert "content" in response, f"{method.upper()} {path} {status}"
    components = schema["components"]["schemas"]
    assert ERROR_SCHEMA in components
    assert MESSAGE_ERROR_SCHEMA in components


def test_rate_limits_are_documented_from_settings():
    # The shared app runs with rate limiting off under pytest (tests/conftest.py),
    # so enrich a fresh schema with limiting switched on.
    cfg = Settings(RATE_LIMIT_ENABLED=True, RATE_LIMIT_HEADERS_ENABLED=True)
    enriched = enrich_schema(copy.deepcopy(_fresh_schema()), cfg)
    login = enriched["paths"]["/api/auth/login"]["post"]
    assert "**Rate limit:**" in login["description"]
    assert "429" in login["responses"]
    assert "Retry-After" in login["responses"]["429"]["headers"]
    assert "X-RateLimit-Limit" in login["responses"]["200"]["headers"]

    # Health checks are exempt from rate limiting.
    health = enriched["paths"]["/health"]["get"]
    assert "429" not in health["responses"]


def test_rate_limit_documentation_can_be_disabled():
    cfg = Settings(RATE_LIMIT_ENABLED=False)
    plain = enrich_schema(copy.deepcopy(_fresh_schema()), cfg)
    for path, method, operation in _operations(plain):
        assert "429" not in operation["responses"], f"{method.upper()} {path}"


def test_enrich_schema_keeps_declared_error_bodies():
    declared = {"application/json": {"schema": {"type": "string"}}}
    schema = {
        "paths": {
            "/x": {
                "get": {"responses": {"404": {"description": "n", "content": declared}}}
            }
        }
    }
    enrich_schema(schema, Settings(RATE_LIMIT_ENABLED=False))
    assert schema["paths"]["/x"]["get"]["responses"]["404"]["content"] == declared


def test_shared_parameters_are_described(schema):
    operation = schema["paths"]["/api/attempts/{attempt_id}"]["get"]
    assert operation["parameters"][0]["description"] == "Id of the quiz attempt."


@pytest.mark.parametrize(
    "model",
    [
        "RegisterRequest",
        "LoginRequest",
        "TokenResponse",
        "UserResponse",
        "QuizGenerateRequest",
        "QuizGenerateResponse",
        "AnswerSubmitRequest",
        "AnswerSubmitResponse",
        "PlanGenerateRequest",
        "SessionStartRequest",
        "MessageRequest",
        "AnswerResponse",
        "CreateClassRequest",
        "EnrollRequest",
        "ClassResponse",
        "TaskStatusResponse",
        "DocumentUploadResponse",
    ],
)
def test_key_models_carry_examples(schema, model):
    assert schema["components"]["schemas"][model].get("examples")


def test_description_reflects_configured_values():
    cfg = Settings(ACCESS_TOKEN_EXPIRE_MINUTES=7, REFRESH_TOKEN_EXPIRE_DAYS=3)
    text = build_description(cfg)
    assert "valid for\n   7 minutes" in text
    assert "3 days" in text


def _fresh_schema():
    # Build a schema that has not been enriched with rate limit data by the
    # settings the application started with.
    from fastapi.openapi.utils import get_openapi

    return get_openapi(title="t", version="1", routes=app.routes)

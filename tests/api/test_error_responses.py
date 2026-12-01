"""HTTP level tests of the error handling installed by backend/core/errors.py.

The test app is built from ``install_error_handling`` and
``install_request_context`` only, so these tests do not depend on
``backend/main.py``.

Requirements: 10.7.
"""

import asyncio
import json
import logging
import re

import httpx
import pytest
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from pydantic import BaseModel

from backend.core.errors import (
    AppError,
    BadRequestError,
    ConflictError,
    ExternalServiceError,
    InternalError,
    NotFoundError,
    ServiceUnavailableError,
    UnprocessableError,
    install_error_handling,
    install_request_context,
)
from backend.core.request_context import get_request_id
from backend.core.resilience import CircuitBreaker

GENERIC_500 = {
    "code": "INTERNAL_ERROR",
    "message": "An internal error occurred. Please try again later.",
}
# Things that must never appear in a 5xx body from an unhandled exception.
SECRET_TEXT = (
    "psycopg2.OperationalError: connection to server at 10.0.0.5 failed; "
    "password=hunter2 C:\\srv\\app\\backend\\db.py SELECT * FROM users"
)
LEAK_MARKERS = ["hunter2", "10.0.0.5", "SELECT", "db.py", "Traceback", "OperationalError", "File \""]


class _Item(BaseModel):
    name: str
    count: int


class _LeakyError(Exception):
    pass


def build_app(with_request_id: bool = True) -> FastAPI:
    app = FastAPI()
    install_error_handling(app)
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"])
    if with_request_id:
        install_request_context(app)

    @app.get("/ok")
    async def ok():
        return {"ok": True}

    @app.get("/rid")
    async def rid(request: Request):
        return {"context": get_request_id(), "state": request.state.request_id}

    @app.get("/slow-rid")
    async def slow_rid():
        await asyncio.sleep(0.01)
        return {"context": get_request_id()}

    @app.get("/boom")
    async def boom():
        raise RuntimeError(SECRET_TEXT)

    @app.get("/boom-sync")
    def boom_sync():
        raise _LeakyError(SECRET_TEXT)

    @app.get("/boom-key")
    async def boom_key():
        return {}["missing-key-hunter2"]

    @app.get("/boom-zero")
    async def boom_zero():
        return 1 / 0

    @app.get("/app-error/{kind}")
    async def app_error(kind: str):
        errors = {
            "base": AppError(),
            "bad": BadRequestError(),
            "missing": NotFoundError(),
            "conflict": ConflictError(),
            "unprocessable": UnprocessableError(),
            "internal": InternalError(),
            "external": ExternalServiceError(),
            "unavailable": ServiceUnavailableError(),
            "unavailable-retry": ServiceUnavailableError(retry_after=12),
            "custom": AppError(
                "Teapot.", code="TEAPOT", status_code=418,
                headers={"X-Extra": "yes"}, extra={"hint": "tea"},
            ),
            "custom-5xx": ExternalServiceError("Provider said no."),
        }
        raise errors[kind]

    @app.get("/external-cause")
    async def external_cause():
        try:
            raise RuntimeError(SECRET_TEXT)
        except RuntimeError as exc:
            raise ExternalServiceError("The language model failed.") from exc

    @app.get("/circuit-open")
    async def circuit_open():
        breaker = CircuitBreaker("api-test", failure_threshold=1, recovery_timeout=30)

        async def fail():
            raise TimeoutError()

        try:
            await breaker.call(fail)  # trips the breaker
        except TimeoutError:
            pass
        await breaker.call(fail)  # rejected: CircuitOpenError

    @app.get("/http/{status}")
    async def http_status(status: int):
        raise HTTPException(status_code=status, detail=f"detail for {status}")

    @app.get("/http-dict")
    async def http_dict():
        raise HTTPException(status_code=403, detail={"code": "FORBIDDEN", "message": "No."})

    @app.get("/http-list")
    async def http_list():
        raise HTTPException(status_code=400, detail=["a", "b"])

    @app.get("/http-headers")
    async def http_headers():
        raise HTTPException(
            status_code=401, detail="Not authenticated", headers={"WWW-Authenticate": "Bearer"}
        )

    @app.get("/http-503-headers")
    async def http_503_headers():
        raise HTTPException(status_code=503, detail="Down", headers={"Retry-After": "3"})

    @app.get("/http-204")
    async def http_204():
        raise HTTPException(status_code=204)

    @app.get("/http-304")
    async def http_304():
        raise HTTPException(status_code=304)

    @app.post("/items")
    async def items(item: _Item):
        return item

    @app.get("/search")
    async def search(limit: int = Query(..., ge=1, le=10)):
        return {"limit": limit}

    @app.get("/typed/{value}")
    async def typed(value: int):
        return {"value": value}

    @app.get("/stream-fail")
    async def stream_fail():
        async def chunks():
            yield b"first"
            raise RuntimeError(SECRET_TEXT)

        return StreamingResponse(chunks())

    return app


@pytest.fixture()
def client() -> TestClient:
    return TestClient(build_app(), raise_server_exceptions=False)


def assert_no_leaks(text: str) -> None:
    for marker in LEAK_MARKERS:
        assert marker not in text, f"{marker!r} leaked into the response"


# --------------------------------------------------------------------------- #
# AppError subclasses over HTTP
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "kind, status, code",
    [
        ("base", 500, "INTERNAL_ERROR"),
        ("bad", 400, "BAD_REQUEST"),
        ("missing", 404, "NOT_FOUND"),
        ("conflict", 409, "CONFLICT"),
        ("unprocessable", 422, "UNPROCESSABLE"),
        ("internal", 500, "INTERNAL_ERROR"),
        ("external", 502, "EXTERNAL_SERVICE_ERROR"),
        ("unavailable", 503, "SERVICE_UNAVAILABLE"),
    ],
)
def test_app_error_subclasses_status_code_and_body_shape(client, kind, status, code):
    r = client.get(f"/app-error/{kind}")
    body = r.json()
    assert r.status_code == status
    assert r.headers["content-type"].startswith("application/json")
    assert body["detail"]["code"] == code
    assert isinstance(body["detail"]["message"], str) and body["detail"]["message"]
    assert set(body["detail"]) == {"code", "message"}
    expected_keys = {"detail", "request_id"} if status >= 500 else {"detail"}
    assert set(body) == expected_keys
    assert r.headers["X-Request-ID"]


def test_app_error_custom_code_status_headers_and_extra(client):
    r = client.get("/app-error/custom")
    assert r.status_code == 418
    assert r.json() == {"detail": {"hint": "tea", "code": "TEAPOT", "message": "Teapot."}}
    assert r.headers["X-Extra"] == "yes"


def test_app_error_5xx_custom_message_is_returned_with_request_id(client):
    r = client.get("/app-error/custom-5xx", headers={"X-Request-ID": "rid-5xx"})
    assert r.status_code == 502
    assert r.json() == {
        "detail": {"code": "EXTERNAL_SERVICE_ERROR", "message": "Provider said no."},
        "request_id": "rid-5xx",
    }


def test_app_error_cause_is_logged_but_not_returned(client, caplog):
    with caplog.at_level(logging.INFO, logger="backend.core.errors"):
        r = client.get("/external-cause")
    assert r.status_code == 502
    assert r.json()["detail"]["message"] == "The language model failed."
    assert_no_leaks(r.text)
    errors = [rec for rec in caplog.records if rec.levelno >= logging.ERROR]
    assert errors and isinstance(errors[0].exc_info[1].__cause__, RuntimeError)
    assert "hunter2" in str(errors[0].exc_info[1].__cause__)


def test_app_error_4xx_is_logged_without_traceback(client, caplog):
    with caplog.at_level(logging.INFO, logger="backend.core.errors"):
        client.get("/app-error/missing")
    records = [rec for rec in caplog.records if rec.name == "backend.core.errors"]
    assert records and all(rec.levelno < logging.ERROR and not rec.exc_info for rec in records)


# --------------------------------------------------------------------------- #
# Retry-After on 503
# --------------------------------------------------------------------------- #


def test_503_with_retry_after(client):
    r = client.get("/app-error/unavailable-retry")
    assert r.status_code == 503
    assert r.headers["Retry-After"] == "12"
    assert r.json()["request_id"] == r.headers["X-Request-ID"]


def test_503_without_known_retry_after_has_no_header(client):
    assert "Retry-After" not in client.get("/app-error/unavailable").headers


def test_open_circuit_is_a_503_with_retry_after_and_generic_message(client):
    r = client.get("/circuit-open")
    assert r.status_code == 503
    assert r.headers["Retry-After"] == "30"
    body = r.json()
    assert body["detail"]["code"] == "SERVICE_UNAVAILABLE"
    assert "api-test" not in r.text  # the internal breaker name is not exposed
    assert body["request_id"] == r.headers["X-Request-ID"]


def test_http_exception_keeps_its_own_503_headers(client):
    r = client.get("/http/503")
    assert r.status_code == 503 and r.json()["detail"] == "detail for 503"
    r = client.get("/http-503-headers")
    assert r.headers["Retry-After"] == "3"


# --------------------------------------------------------------------------- #
# Unhandled exceptions: no internal details (Requirement 10.7)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("path", ["/boom", "/boom-sync", "/boom-key", "/boom-zero"])
def test_unhandled_exception_returns_generic_500_without_internal_details(client, path):
    r = client.get(path, headers={"X-Request-ID": "rid-500"})
    assert r.status_code == 500
    assert r.json() == {"detail": GENERIC_500, "request_id": "rid-500"}
    assert r.headers["X-Request-ID"] == "rid-500"
    assert_no_leaks(r.text)
    assert_no_leaks(json.dumps(dict(r.headers)))


def test_unhandled_exception_is_logged_with_traceback(client, caplog):
    with caplog.at_level(logging.ERROR):
        client.get("/boom")
    records = [rec for rec in caplog.records if rec.exc_info]
    assert records
    assert records[0].exc_info[0] is RuntimeError
    assert "hunter2" in str(records[0].exc_info[1])


def test_500_body_is_identical_for_different_exceptions(client):
    bodies = []
    for path in ("/boom", "/boom-sync", "/boom-key", "/boom-zero"):
        body = client.get(path).json()
        body.pop("request_id")
        bodies.append(body)
    assert all(b == {"detail": GENERIC_500} for b in bodies)


def test_500_response_without_request_id_middleware_has_no_request_id():
    plain = TestClient(build_app(with_request_id=False), raise_server_exceptions=False)
    r = plain.get("/boom")
    assert r.status_code == 500
    assert r.json() == {"detail": GENERIC_500}
    assert "X-Request-ID" not in r.headers


def test_500_response_still_gets_cors_headers(client):
    r = client.get("/boom", headers={"Origin": "http://localhost:3000"})
    assert r.status_code == 500
    assert r.headers["access-control-allow-origin"] == "*"


def test_failure_after_the_stream_started_does_not_leak_into_the_body():
    c = TestClient(build_app(), raise_server_exceptions=False)
    try:
        r = c.get("/stream-fail")
    except Exception:  # the connection is cut after the headers went out
        return
    assert_no_leaks(r.text)


# --------------------------------------------------------------------------- #
# X-Request-ID header
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "path, method, status",
    [
        ("/ok", "get", 200),
        ("/app-error/missing", "get", 404),
        ("/app-error/conflict", "get", 409),
        ("/http-headers", "get", 401),
        ("/no-such-route", "get", 404),
        ("/ok", "post", 405),
        ("/typed/not-a-number", "get", 422),
        ("/boom", "get", 500),
        ("/app-error/unavailable", "get", 503),
    ],
)
def test_request_id_header_is_on_every_response(client, path, method, status):
    r = getattr(client, method)(path)
    assert r.status_code == status
    value = r.headers["X-Request-ID"]
    assert re.fullmatch(r"[0-9a-f]{32}", value)
    assert len(r.headers.get_list("X-Request-ID")) == 1


def test_valid_inbound_request_id_is_echoed_on_success_4xx_and_5xx(client):
    for path in ("/ok", "/app-error/missing", "/boom"):
        r = client.get(path, headers={"X-Request-ID": "client-id_1.2"})
        assert r.headers["X-Request-ID"] == "client-id_1.2", path


def test_inbound_request_id_header_name_is_case_insensitive(client):
    assert client.get("/ok", headers={"x-request-id": "lower"}).headers["X-Request-ID"] == "lower"
    assert client.get("/ok", headers={"X-REQUEST-ID": "upper"}).headers["X-Request-ID"] == "upper"


@pytest.mark.parametrize(
    "bad",
    ["a" * 65, "has space", "semi;colon", "a/b", "<b>x</b>", "x=y", "a,b", "'; DROP TABLE users;--"],
)
def test_malformed_inbound_request_id_is_replaced_on_success_and_5xx(client, bad):
    for path in ("/ok", "/boom"):
        r = client.get(path, headers={"X-Request-ID": bad})
        value = r.headers["X-Request-ID"]
        assert value != bad
        assert re.fullmatch(r"[0-9a-f]{32}", value)
        if path == "/boom":
            assert r.json()["request_id"] == value
            assert bad not in r.text


def test_max_length_inbound_request_id_is_accepted(client):
    value = "a" * 64
    assert client.get("/ok", headers={"X-Request-ID": value}).headers["X-Request-ID"] == value


def test_request_id_is_available_to_handlers_via_context_and_request_state(client):
    r = client.get("/rid", headers={"X-Request-ID": "ctx-1"})
    assert r.json() == {"context": "ctx-1", "state": "ctx-1"}


def test_each_request_gets_its_own_generated_id(client):
    ids = {client.get("/ok").headers["X-Request-ID"] for _ in range(5)}
    assert len(ids) == 5


def test_request_id_does_not_leak_out_of_the_request(client):
    client.get("/ok", headers={"X-Request-ID": "scoped"})
    assert get_request_id() is None


async def test_concurrent_requests_keep_their_own_request_ids():
    app = build_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        ids = [f"req-{i}" for i in range(8)]
        responses = await asyncio.gather(
            *[ac.get("/slow-rid", headers={"X-Request-ID": i}) for i in ids]
        )
    for expected, r in zip(ids, responses):
        assert r.headers["X-Request-ID"] == expected
        assert r.json() == {"context": expected}


# --------------------------------------------------------------------------- #
# request_id in the body: 5xx only
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "path, status",
    [
        ("/app-error/missing", 404),
        ("/app-error/bad", 400),
        ("/app-error/conflict", 409),
        ("/app-error/unprocessable", 422),
        ("/http/400", 400),
        ("/http/404", 404),
        ("/http/499", 499),
        ("/no-such-route", 404),
        ("/typed/abc", 422),
    ],
)
def test_4xx_bodies_do_not_contain_request_id(client, path, status):
    r = client.get(path)
    assert r.status_code == status
    assert "request_id" not in r.json()
    assert "X-Request-ID" in r.headers


@pytest.mark.parametrize(
    "path, status",
    [
        ("/boom", 500),
        ("/app-error/external", 502),
        ("/app-error/unavailable", 503),
        ("/http/500", 500),
        ("/http/502", 502),
        ("/http/504", 504),
    ],
)
def test_5xx_bodies_contain_request_id_matching_the_header(client, path, status):
    r = client.get(path)
    assert r.status_code == status
    assert r.json()["request_id"] == r.headers["X-Request-ID"]


def test_http_exception_5xx_detail_is_left_as_raised(client):
    r = client.get("/http/502")
    assert r.json()["detail"] == "detail for 502"


# --------------------------------------------------------------------------- #
# HTTPException shapes are unchanged
# --------------------------------------------------------------------------- #


def test_http_exception_string_detail(client):
    r = client.get("/http/404")
    assert r.status_code == 404
    assert r.json() == {"detail": "detail for 404"}


def test_http_exception_dict_detail_is_not_rewrapped(client):
    r = client.get("/http-dict")
    assert r.status_code == 403
    assert r.json() == {"detail": {"code": "FORBIDDEN", "message": "No."}}


def test_http_exception_list_detail(client):
    assert client.get("/http-list").json() == {"detail": ["a", "b"]}


def test_http_exception_headers_are_kept(client):
    r = client.get("/http-headers")
    assert r.status_code == 401
    assert r.headers["WWW-Authenticate"] == "Bearer"
    assert r.json() == {"detail": "Not authenticated"}


@pytest.mark.parametrize("path, status", [("/http-204", 204), ("/http-304", 304)])
def test_bodiless_http_exceptions_have_no_body(client, path, status):
    r = client.get(path)
    assert r.status_code == status
    assert r.content == b""
    assert "X-Request-ID" in r.headers


def test_unknown_route_is_starlettes_default_404(client):
    r = client.get("/no-such-route")
    assert r.status_code == 404 and r.json() == {"detail": "Not Found"}


def test_method_not_allowed_keeps_allow_header(client):
    r = client.post("/ok")
    assert r.status_code == 405
    assert r.json() == {"detail": "Method Not Allowed"}
    assert "GET" in r.headers["Allow"]


# --------------------------------------------------------------------------- #
# 422 validation errors keep FastAPI's shape
# --------------------------------------------------------------------------- #


def test_validation_error_body_shape(client):
    r = client.post("/items", json={"name": 5})
    assert r.status_code == 422
    body = r.json()
    assert set(body) == {"detail"}
    errors = body["detail"]
    assert isinstance(errors, list) and len(errors) == 2
    for error in errors:
        assert {"loc", "msg", "type"} <= set(error)
    assert {tuple(e["loc"]) for e in errors} == {("body", "name"), ("body", "count")}
    assert "X-Request-ID" in r.headers


def test_validation_error_for_query_and_path_parameters(client):
    r = client.get("/search?limit=0")
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"] == ["query", "limit"]
    r = client.get("/search")
    assert r.status_code == 422 and r.json()["detail"][0]["type"] == "missing"
    r = client.get("/typed/abc")
    assert r.status_code == 422 and r.json()["detail"][0]["loc"] == ["path", "value"]


def test_malformed_json_body_is_a_422_not_a_500(client):
    r = client.post("/items", content=b"{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    assert isinstance(r.json()["detail"], list)
    assert_no_leaks(r.text)


def test_validation_error_does_not_echo_server_internals(client):
    r = client.post("/items", json={"name": "x", "count": "many"})
    assert r.status_code == 422
    assert_no_leaks(r.text)

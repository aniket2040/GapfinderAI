"""Unit tests for backend/core/errors.py and backend/core/request_context.py.

Covers the AppError hierarchy, the request id context, and the two ASGI
middlewares driven directly (no FastAPI app). HTTP level behavior is tested
in tests/api/test_error_responses.py.

Requirements: 10.7.
"""

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

import pytest

from backend.core.errors import (
    CODE_INTERNAL_ERROR,
    MSG_INTERNAL_ERROR,
    REQUEST_ID_HEADER,
    AppError,
    BadRequestError,
    ConflictError,
    ErrorBoundaryMiddleware,
    ExternalServiceError,
    InternalError,
    NotFoundError,
    RequestIdMiddleware,
    ServiceUnavailableError,
    UnprocessableError,
    error_response,
    internal_error_response,
)
from backend.core.logging import JSONFormatter
from backend.core.request_context import get_request_id, request_id_scope


# --------------------------------------------------------------------------- #
# AppError hierarchy
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "cls, status, code, retryable",
    [
        (AppError, 500, "INTERNAL_ERROR", False),
        (BadRequestError, 400, "BAD_REQUEST", False),
        (NotFoundError, 404, "NOT_FOUND", False),
        (ConflictError, 409, "CONFLICT", False),
        (UnprocessableError, 422, "UNPROCESSABLE", False),
        (InternalError, 500, "INTERNAL_ERROR", False),
        (ExternalServiceError, 502, "EXTERNAL_SERVICE_ERROR", True),
        (ServiceUnavailableError, 503, "SERVICE_UNAVAILABLE", True),
    ],
)
def test_subclass_status_code_and_default_message(cls, status, code, retryable):
    err = cls()
    assert isinstance(err, AppError) and isinstance(err, Exception)
    assert err.status_code == status
    assert err.code == code
    assert err.retryable is retryable
    assert err.message == cls.default_message and err.message
    assert err.user_message == err.message
    assert str(err) == err.message
    assert err.detail() == {"code": code, "message": cls.default_message}
    assert err.headers == {} and err.extra == {}


def test_custom_message_replaces_default_only():
    err = NotFoundError("Quiz not found.")
    assert err.detail() == {"code": "NOT_FOUND", "message": "Quiz not found."}
    assert err.status_code == 404


def test_empty_message_falls_back_to_default():
    assert BadRequestError("").message == BadRequestError.default_message
    assert BadRequestError(None).message == BadRequestError.default_message


def test_overrides_do_not_leak_into_the_class():
    err = AppError("m", code="CUSTOM", status_code=418)
    assert (err.code, err.status_code) == ("CUSTOM", 418)
    assert (AppError.code, AppError.status_code) == ("INTERNAL_ERROR", 500)
    assert (NotFoundError("x", code="GONE").code, NotFoundError.code) == ("GONE", "NOT_FOUND")


def test_extra_fields_are_added_but_cannot_override_code_or_message():
    err = ConflictError("Taken.", extra={"field": "email", "code": "HACK", "message": "HACK"})
    assert err.detail() == {"field": "email", "code": "CONFLICT", "message": "Taken."}


def test_constructor_copies_headers_and_extra():
    headers, extra = {"X-A": "1"}, {"k": "v"}
    err = AppError("m", headers=headers, extra=extra)
    headers["X-B"] = "2"
    extra["other"] = 1
    assert err.headers == {"X-A": "1"} and err.extra == {"k": "v"}


def test_retryable_can_be_overridden():
    assert ExternalServiceError(retryable=False).retryable is False
    assert ServiceUnavailableError(retryable=False).retryable is False
    assert AppError(retryable=True).retryable is True


@pytest.mark.parametrize(
    "retry_after, header",
    [(7, "7"), (30, "30"), (0, "1"), (-5, "1"), (2.9, "2")],
)
def test_service_unavailable_retry_after_header(retry_after, header):
    err = ServiceUnavailableError(retry_after=retry_after)
    assert err.headers["Retry-After"] == header
    assert err.retry_after == retry_after


def test_service_unavailable_without_retry_after_has_no_header():
    assert "Retry-After" not in ServiceUnavailableError().headers


def test_explicit_retry_after_header_wins_over_argument():
    err = ServiceUnavailableError(retry_after=7, headers={"Retry-After": "99"})
    assert err.headers["Retry-After"] == "99"


def test_cause_is_not_part_of_message_or_detail():
    try:
        try:
            raise RuntimeError("postgresql://user:pw@db/internal")
        except RuntimeError as inner:
            raise ExternalServiceError("LLM failed.") from inner
    except ExternalServiceError as err:
        assert "pw@db" not in json.dumps(err.detail())
        assert "pw@db" not in err.message
        assert isinstance(err.__cause__, RuntimeError)


# --------------------------------------------------------------------------- #
# Response helpers
# --------------------------------------------------------------------------- #


def _json(response) -> Dict[str, Any]:
    return json.loads(response.body)


def test_error_response_has_no_request_id_outside_a_request():
    response = error_response(404, {"code": "NOT_FOUND", "message": "x"})
    assert response.status_code == 404
    assert _json(response) == {"detail": {"code": "NOT_FOUND", "message": "x"}}
    assert REQUEST_ID_HEADER not in response.headers


def test_error_response_adds_header_always_and_body_id_for_5xx_only():
    with request_id_scope("rid-1"):
        ok_4xx = error_response(400, "bad")
        err_5xx = error_response(500, "bad")
        edge_499 = error_response(499, "bad")
    assert ok_4xx.headers[REQUEST_ID_HEADER] == "rid-1"
    assert _json(ok_4xx) == {"detail": "bad"}
    assert err_5xx.headers[REQUEST_ID_HEADER] == "rid-1"
    assert _json(err_5xx) == {"detail": "bad", "request_id": "rid-1"}
    assert "request_id" not in _json(edge_499)


def test_error_response_passes_headers_through():
    response = error_response(503, "x", {"Retry-After": "5"})
    assert response.headers["Retry-After"] == "5"


def test_internal_error_response_is_generic():
    with request_id_scope("rid-2"):
        response = internal_error_response()
    assert response.status_code == 500
    assert _json(response) == {
        "detail": {"code": CODE_INTERNAL_ERROR, "message": MSG_INTERNAL_ERROR},
        "request_id": "rid-2",
    }


# --------------------------------------------------------------------------- #
# Request context
# --------------------------------------------------------------------------- #


def test_request_id_is_none_outside_scope():
    assert get_request_id() is None


def test_request_id_scope_sets_and_restores():
    with request_id_scope("outer") as value:
        assert value == "outer" and get_request_id() == "outer"
        with request_id_scope("inner"):
            assert get_request_id() == "inner"
        assert get_request_id() == "outer"
    assert get_request_id() is None


def test_request_id_scope_restores_after_exception():
    with pytest.raises(RuntimeError):
        with request_id_scope("x"):
            raise RuntimeError("boom")
    assert get_request_id() is None


def test_json_log_formatter_includes_request_id_only_inside_a_request():
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "hello", None, None)
    formatter = JSONFormatter()
    assert "request_id" not in json.loads(formatter.format(record))
    with request_id_scope("rid-9"):
        assert json.loads(formatter.format(record))["request_id"] == "rid-9"


# --------------------------------------------------------------------------- #
# Raw ASGI helpers
# --------------------------------------------------------------------------- #

Messages = List[Dict[str, Any]]


async def _drive(
    app,
    headers: Optional[List[Tuple[bytes, bytes]]] = None,
    scope_type: str = "http",
) -> Messages:
    """Call an ASGI app once and return the messages it sent."""
    sent: Messages = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {
        "type": scope_type,
        "method": "GET",
        "path": "/x",
        "headers": headers or [],
    }
    await app(scope, receive, send)
    return sent


def _headers(messages: Messages) -> List[Tuple[bytes, bytes]]:
    return next(m for m in messages if m["type"] == "http.response.start")["headers"]


def _header_values(messages: Messages, name: str) -> List[str]:
    return [v.decode("latin-1") for k, v in _headers(messages) if k == name.lower().encode()]


async def _plain_ok(scope, receive, send):
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"ok"})


# --------------------------------------------------------------------------- #
# RequestIdMiddleware
# --------------------------------------------------------------------------- #


async def test_request_id_middleware_generates_a_new_id_per_request():
    app = RequestIdMiddleware(_plain_ok)
    first = _header_values(await _drive(app), REQUEST_ID_HEADER)
    second = _header_values(await _drive(app), REQUEST_ID_HEADER)
    assert len(first) == len(second) == 1
    assert first != second
    assert all(len(v[0]) == 32 and int(v[0], 16) >= 0 for v in (first, second))


@pytest.mark.parametrize(
    "incoming",
    ["abc-123", "A.b_c-9", "0" * 64, "x", "550e8400-e29b-41d4-a716-446655440000"],
)
async def test_valid_incoming_id_is_kept(incoming):
    app = RequestIdMiddleware(_plain_ok)
    headers = [(b"x-request-id", incoming.encode())]
    assert _header_values(await _drive(app, headers), REQUEST_ID_HEADER) == [incoming]


@pytest.mark.parametrize(
    "incoming",
    [
        b"",
        b"   ",
        b"a" * 65,
        b"has space",
        b"tab\tinside",
        b"a/b",
        b"a;b",
        b"<script>alert(1)</script>",
        b"id\r\nInjected: 1",
        b'quote"d',
        "é-id".encode("latin-1"),
    ],
)
async def test_malformed_incoming_id_is_replaced(incoming):
    app = RequestIdMiddleware(_plain_ok)
    values = _header_values(await _drive(app, [(b"x-request-id", incoming)]), REQUEST_ID_HEADER)
    assert len(values) == 1
    assert values[0] != incoming.decode("latin-1")
    assert len(values[0]) == 32  # a generated uuid4 hex


async def test_incoming_id_surrounding_whitespace_is_stripped():
    app = RequestIdMiddleware(_plain_ok)
    values = _header_values(await _drive(app, [(b"x-request-id", b"  abc  ")]), REQUEST_ID_HEADER)
    assert values == ["abc"]


async def test_request_id_is_visible_to_the_app_and_cleared_afterwards():
    seen: Dict[str, Any] = {}

    async def app(scope, receive, send):
        seen["context"] = get_request_id()
        seen["state"] = scope["state"]["request_id"]
        await _plain_ok(scope, receive, send)

    await _drive(RequestIdMiddleware(app), [(b"x-request-id", b"rid-7")])
    assert seen == {"context": "rid-7", "state": "rid-7"}
    assert get_request_id() is None


async def test_request_id_is_cleared_when_the_app_raises():
    async def app(scope, receive, send):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        await _drive(RequestIdMiddleware(app))
    assert get_request_id() is None


async def test_existing_response_header_is_replaced_not_duplicated():
    async def app(scope, receive, send):
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"x-request-id", b"from-app"), (b"x-other", b"1")],
            }
        )
        await send({"type": "http.response.body", "body": b""})

    messages = await _drive(RequestIdMiddleware(app), [(b"x-request-id", b"mine")])
    assert _header_values(messages, REQUEST_ID_HEADER) == ["mine"]
    assert _header_values(messages, "x-other") == ["1"]


async def test_request_id_header_is_added_only_to_the_response_start():
    messages = await _drive(RequestIdMiddleware(_plain_ok))
    body = next(m for m in messages if m["type"] == "http.response.body")
    assert "headers" not in body


@pytest.mark.parametrize("scope_type", ["lifespan", "websocket"])
async def test_non_http_scopes_pass_through_untouched(scope_type):
    seen = {}

    async def app(scope, receive, send):
        seen["scope"] = scope

    await RequestIdMiddleware(app)(
        {"type": scope_type, "headers": []}, None, None
    )
    assert seen["scope"]["type"] == scope_type
    assert "state" not in seen["scope"]


# --------------------------------------------------------------------------- #
# ErrorBoundaryMiddleware
# --------------------------------------------------------------------------- #


def _status(messages: Messages) -> int:
    return next(m for m in messages if m["type"] == "http.response.start")["status"]


def _body(messages: Messages) -> Dict[str, Any]:
    raw = b"".join(m.get("body", b"") for m in messages if m["type"] == "http.response.body")
    return json.loads(raw)


async def test_boundary_passes_normal_responses_through():
    messages = await _drive(ErrorBoundaryMiddleware(_plain_ok))
    assert _status(messages) == 200


async def test_boundary_turns_unknown_exception_into_generic_500(caplog):
    async def app(scope, receive, send):
        raise RuntimeError("secret: /srv/app/db.py line 3 SELECT * FROM users")

    with caplog.at_level(logging.ERROR, logger="backend.core.errors"):
        messages = await _drive(RequestIdMiddleware(ErrorBoundaryMiddleware(app)),
                                [(b"x-request-id", b"rid-5")])

    assert _status(messages) == 500
    assert _body(messages) == {
        "detail": {"code": "INTERNAL_ERROR", "message": MSG_INTERNAL_ERROR},
        "request_id": "rid-5",
    }
    assert _header_values(messages, REQUEST_ID_HEADER) == ["rid-5"]
    raw = json.dumps(_body(messages))
    assert "secret" not in raw and "SELECT" not in raw and "Traceback" not in raw
    records = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert records and records[0].exc_info[0] is RuntimeError  # cause is logged


async def test_boundary_renders_app_error_with_its_status_and_headers(caplog):
    async def app(scope, receive, send):
        raise ServiceUnavailableError("Busy.", retry_after=9)

    with caplog.at_level(logging.ERROR, logger="backend.core.errors"):
        messages = await _drive(RequestIdMiddleware(ErrorBoundaryMiddleware(app)))

    assert _status(messages) == 503
    assert _header_values(messages, "Retry-After") == ["9"]
    body = _body(messages)
    assert body["detail"] == {"code": "SERVICE_UNAVAILABLE", "message": "Busy."}
    assert body["request_id"] == _header_values(messages, REQUEST_ID_HEADER)[0]
    assert any(r.levelno >= logging.ERROR for r in caplog.records)  # 5xx is logged


async def test_boundary_4xx_app_error_has_no_request_id_in_body_and_is_not_an_error_log(caplog):
    async def app(scope, receive, send):
        raise NotFoundError("Nope.")

    with caplog.at_level(logging.DEBUG, logger="backend.core.errors"):
        messages = await _drive(RequestIdMiddleware(ErrorBoundaryMiddleware(app)))

    assert _status(messages) == 404
    assert _body(messages) == {"detail": {"code": "NOT_FOUND", "message": "Nope."}}
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


async def test_boundary_reraises_after_the_response_started(caplog):
    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        raise RuntimeError("late failure")

    with caplog.at_level(logging.ERROR, logger="backend.core.errors"):
        sent: Messages = []

        async def send(message):
            sent.append(message)

        with pytest.raises(RuntimeError, match="late failure"):
            await ErrorBoundaryMiddleware(app)({"type": "http", "method": "GET", "path": "/x"},
                                               None, send)

    # No second response start was attempted, and the failure was logged.
    assert [m["type"] for m in sent] == ["http.response.start"]
    assert any(r.levelno >= logging.ERROR for r in caplog.records)


async def test_boundary_lets_cancellation_through():
    import asyncio

    async def app(scope, receive, send):
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await _drive(ErrorBoundaryMiddleware(app))


async def test_boundary_ignores_non_http_scopes():
    async def app(scope, receive, send):
        raise RuntimeError("lifespan failure")

    with pytest.raises(RuntimeError, match="lifespan failure"):
        await ErrorBoundaryMiddleware(app)({"type": "lifespan"}, None, None)

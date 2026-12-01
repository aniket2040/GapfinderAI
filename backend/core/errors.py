"""Error classes, global exception handlers and request correlation ids.

Response shapes (unchanged for existing endpoints, see backend/core/openapi.py):

* ``HTTPException``: ``{"detail": <as raised>}`` (a string, or
  ``{"code", "message"}`` from the endpoints).
* ``AppError`` (new code): ``{"detail": {"code": "<CODE>", "message": "<text>"}}``.
* Request validation (422): FastAPI's ``{"detail": [{"loc", "msg", "type"}]}``.
* Anything else (unhandled exception): 500 with code ``INTERNAL_ERROR`` and a
  fixed message. The exception, its message and the stack trace go to the log
  only.

Every response has an ``X-Request-ID`` header (the client's id when it is a
safe token, else a new one) and 5xx error bodies also have a top-level
``request_id``. 4xx bodies are unchanged on purpose: some endpoints rely on
identical bodies for a foreign and a missing resource. Log records written
during the request carry the same id.

Installation (see ``backend/main.py``): call ``install_error_handling`` before
the other middleware (it sits innermost, so CORS and security headers also
apply to 500 responses) and ``install_request_context`` after them (outermost,
so every response including rate limit rejections has the id).

Existing ``user_message`` service errors (``AssistantServiceError`` etc.) stay
as they are; routes translate them to ``HTTPException``. ``AppError`` exposes
``user_message`` as well, so audit logging treats both the same way.

Requirements: 10.7.
"""

from __future__ import annotations

import re
import uuid
from typing import Any, Dict, Mapping, Optional

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.core.logging import get_logger
from backend.core.request_context import get_request_id, request_id_scope

logger = get_logger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"
# Client supplied ids are echoed in headers, bodies and logs: accept only a
# short token.
_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

MSG_INTERNAL_ERROR = "An internal error occurred. Please try again later."
CODE_INTERNAL_ERROR = "INTERNAL_ERROR"


# --------------------------------------------------------------------------- #
# Error classes
# --------------------------------------------------------------------------- #


class AppError(Exception):
    """An error whose ``message`` is safe to show to the client.

    Subclasses set ``status_code`` and ``code`` (a stable, machine readable
    string). ``extra`` fields are added to ``detail``. Never put internal
    details (SQL, paths, provider responses) in ``message`` or ``extra``;
    pass them as the ``cause`` (``raise X(...) from exc``) so they reach the
    log only.
    """

    status_code: int = 500
    code: str = CODE_INTERNAL_ERROR
    default_message: str = MSG_INTERNAL_ERROR

    def __init__(
        self,
        message: Optional[str] = None,
        *,
        code: Optional[str] = None,
        status_code: Optional[int] = None,
        headers: Optional[Mapping[str, str]] = None,
        extra: Optional[Mapping[str, Any]] = None,
        retryable: bool = False,
    ) -> None:
        message = message or self.default_message
        super().__init__(message)
        self.message = message
        # Same attribute name as the service errors, read by audit logging.
        self.user_message = message
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code
        self.headers: Dict[str, str] = dict(headers or {})
        self.extra: Dict[str, Any] = dict(extra or {})
        self.retryable = retryable

    def detail(self) -> Dict[str, Any]:
        """The ``detail`` object of the response body."""
        return {**self.extra, "code": self.code, "message": self.message}


class BadRequestError(AppError):
    status_code = 400
    code = "BAD_REQUEST"
    default_message = "The request is invalid."


class NotFoundError(AppError):
    status_code = 404
    code = "NOT_FOUND"
    default_message = "The requested resource was not found."


class ConflictError(AppError):
    status_code = 409
    code = "CONFLICT"
    default_message = "The request conflicts with the current state of the resource."


class UnprocessableError(AppError):
    status_code = 422
    code = "UNPROCESSABLE"
    default_message = "The request could not be processed."


class InternalError(AppError):
    status_code = 500
    code = CODE_INTERNAL_ERROR
    default_message = MSG_INTERNAL_ERROR


class ExternalServiceError(AppError):
    """An external service (LLM, embeddings, ...) failed. 502, retryable."""

    status_code = 502
    code = "EXTERNAL_SERVICE_ERROR"
    default_message = "An external service failed. Please try again later."

    def __init__(self, message: Optional[str] = None, **kwargs: Any) -> None:
        kwargs.setdefault("retryable", True)
        super().__init__(message, **kwargs)


class ServiceUnavailableError(AppError):
    """The service cannot answer now. 503 with ``Retry-After`` when known."""

    status_code = 503
    code = "SERVICE_UNAVAILABLE"
    default_message = "The service is temporarily unavailable. Please try again later."

    def __init__(
        self,
        message: Optional[str] = None,
        *,
        retry_after: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("retryable", True)
        super().__init__(message, **kwargs)
        self.retry_after = retry_after
        if retry_after is not None:
            self.headers.setdefault("Retry-After", str(max(1, int(retry_after))))


# --------------------------------------------------------------------------- #
# Responses
# --------------------------------------------------------------------------- #


def _body(status_code: int, detail: Any) -> Dict[str, Any]:
    body: Dict[str, Any] = {"detail": detail}
    # 4xx bodies stay as they were: some endpoints rely on identical bodies for
    # "not yours" and "does not exist". Their id is in the X-Request-ID header.
    request_id = get_request_id()
    if request_id and status_code >= 500:
        body["request_id"] = request_id
    return body


def error_response(
    status_code: int,
    detail: Any,
    headers: Optional[Mapping[str, str]] = None,
) -> JSONResponse:
    """JSON error response: ``{"detail": detail, "request_id": ...}``."""
    response = JSONResponse(
        jsonable_encoder(_body(status_code, detail)),
        status_code=status_code,
        headers=dict(headers or {}),
    )
    request_id = get_request_id()
    if request_id:
        response.headers[REQUEST_ID_HEADER] = request_id
    return response


def internal_error_response() -> JSONResponse:
    """The 500 response for an unhandled exception (no internal details)."""
    return error_response(
        500, {"code": CODE_INTERNAL_ERROR, "message": MSG_INTERNAL_ERROR}
    )


def _log_context(request: Any) -> Dict[str, Any]:
    return {"method": request.method, "path": request.url.path}


async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
    if exc.status_code >= 500:
        logger.error(
            "%s (%s): %s", type(exc).__name__, exc.code, exc.message,
            exc_info=(type(exc), exc, exc.__traceback__),
            extra=_log_context(request),
        )
    else:
        logger.info("%s (%s) on %s %s", type(exc).__name__, exc.code,
                    request.method, request.url.path)
    return error_response(exc.status_code, exc.detail(), exc.headers)


async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> Response:
    """Same body and headers as Starlette's default, plus ``request_id``."""
    headers = getattr(exc, "headers", None)
    if exc.status_code in (204, 304):
        return Response(status_code=exc.status_code, headers=headers)
    return error_response(exc.status_code, exc.detail, headers)


async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """FastAPI's default 422 body, plus ``request_id``."""
    return error_response(422, jsonable_encoder(exc.errors()))


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """500 for anything else. The cause is logged, never returned."""
    logger.error(
        "Unhandled exception on %s %s", request.method, request.url.path,
        exc_info=(type(exc), exc, exc.__traceback__),
    )
    return internal_error_response()


# --------------------------------------------------------------------------- #
# Middleware
# --------------------------------------------------------------------------- #


class ErrorBoundaryMiddleware:
    """Turns exceptions that no handler took into the generic 500 response.

    Starlette's own fallback sits outside all middleware, so its 500 would lack
    the CORS and security headers. Sitting inside them, this one does not.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started = False

        async def tracking_send(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, tracking_send)
        except Exception as exc:
            if started:
                # Headers are out; the connection cannot carry a new response.
                logger.error(
                    "Unhandled exception after the response started on %s %s",
                    scope.get("method"), scope.get("path"),
                    exc_info=(type(exc), exc, exc.__traceback__),
                )
                raise
            if isinstance(exc, AppError):
                response = error_response(exc.status_code, exc.detail(), exc.headers)
                if exc.status_code >= 500:
                    logger.error(
                        "%s (%s): %s", type(exc).__name__, exc.code, exc.message,
                        exc_info=(type(exc), exc, exc.__traceback__),
                    )
            else:
                logger.error(
                    "Unhandled exception on %s %s", scope.get("method"), scope.get("path"),
                    exc_info=(type(exc), exc, exc.__traceback__),
                )
                response = internal_error_response()
            await response(scope, receive, tracking_send)


class RequestIdMiddleware:
    """Assigns the request id, exposes it to logs and adds ``X-Request-ID``."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    @staticmethod
    def _incoming_id(scope: Scope) -> Optional[str]:
        wanted = REQUEST_ID_HEADER.lower().encode("latin-1")
        for name, value in scope.get("headers", []):
            if name == wanted:
                candidate = value.decode("latin-1").strip()
                return candidate if _SAFE_REQUEST_ID.match(candidate) else None
        return None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = self._incoming_id(scope) or uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        header = (REQUEST_ID_HEADER.lower().encode("latin-1"), request_id.encode("latin-1"))

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = [h for h in message.get("headers", []) if h[0] != header[0]]
                headers.append(header)
                message["headers"] = headers
            await send(message)

        with request_id_scope(request_id):
            await self.app(scope, receive, send_with_id)


# --------------------------------------------------------------------------- #
# Installation
# --------------------------------------------------------------------------- #


def install_error_handling(app: FastAPI) -> None:
    """Register the exception handlers and the error boundary on ``app``.

    Call before the other ``add_middleware`` calls (innermost position).
    """
    app.add_exception_handler(AppError, app_error_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)
    app.add_middleware(ErrorBoundaryMiddleware)


def install_request_context(app: FastAPI) -> None:
    """Add the request id middleware. Call after the other ``add_middleware`` calls."""
    app.add_middleware(RequestIdMiddleware)

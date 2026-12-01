"""Per-request client details for audit entries.

``AuditContextMiddleware`` (pure ASGI) stores the client IP and user agent of
the current HTTP request in context variables. ``audit_log`` and
``AuditService`` read them, so services that are called deep inside a request
can write audit entries without being handed the ``Request``.

Requirements: 11.6.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Iterator, Optional

from fastapi import FastAPI
from starlette.types import ASGIApp, Receive, Scope, Send

from backend.core.config import Settings, settings as default_settings
from backend.core.rate_limit import get_client_ip

MAX_IP_LENGTH = 45  # audit_logs.user_ip
MAX_USER_AGENT_LENGTH = 500  # audit_logs.user_agent


@dataclass(frozen=True)
class ClientInfo:
    ip: Optional[str] = None
    user_agent: Optional[str] = None


_client_info: ContextVar[ClientInfo] = ContextVar("audit_client_info", default=ClientInfo())


def current_client_info() -> ClientInfo:
    """Client of the request being handled (empty outside a request)."""
    return _client_info.get()


@contextmanager
def client_info_scope(ip: Optional[str], user_agent: Optional[str]) -> Iterator[ClientInfo]:
    """Set the client info for the duration of the ``with`` block."""
    info = ClientInfo(
        ip=ip[:MAX_IP_LENGTH] if ip else None,
        user_agent=user_agent[:MAX_USER_AGENT_LENGTH] if user_agent else None,
    )
    token = _client_info.set(info)
    try:
        yield info
    finally:
        _client_info.reset(token)


class AuditContextMiddleware:
    """Makes the request's client IP and user agent available to audit logging."""

    def __init__(self, app: ASGIApp, *, trust_forwarded_for: bool = False) -> None:
        self.app = app
        self.trust_forwarded_for = trust_forwarded_for

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        ip = get_client_ip(scope, self.trust_forwarded_for)
        user_agent = None
        for name, value in scope.get("headers", []):
            if name == b"user-agent":
                user_agent = value.decode("latin-1")
                break
        with client_info_scope(None if ip == "unknown" else ip, user_agent):
            await self.app(scope, receive, send)


def install_audit_context(app: FastAPI, cfg: Optional[Settings] = None) -> None:
    """Add ``AuditContextMiddleware`` to ``app``."""
    cfg = cfg or default_settings
    app.add_middleware(
        AuditContextMiddleware, trust_forwarded_for=cfg.RATE_LIMIT_TRUST_FORWARDED_FOR
    )

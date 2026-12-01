"""CORS, security response headers and HTTPS enforcement (Requirement 10.3).

All behaviour is driven by ``backend.core.config.settings``. ``install_security``
wires everything onto the FastAPI app; the middleware classes are plain ASGI
middleware so they can also be used on their own.

Middleware order (outermost first): HTTPS redirect -> security headers -> CORS.
CORS preflight responses therefore still carry the security headers, and plain
HTTP requests are redirected before anything else runs.
"""

from typing import Iterable, List, Optional, Tuple
from urllib.parse import quote

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.core.config import Settings, settings as default_settings

# Paths served by FastAPI's built-in documentation UI. They load assets from
# CDNs and run inline scripts, so they get the relaxed docs CSP.
DOCS_PATHS = ("/docs", "/redoc", "/openapi.json")


def get_request_scheme(scope: Scope, trust_forwarded_proto: bool) -> str:
    """Return the effective scheme ("http" or "https") of a request.

    When ``trust_forwarded_proto`` is true, the first value of the
    ``X-Forwarded-Proto`` header (set by a reverse proxy) takes precedence.
    """
    scheme = "https" if scope.get("scheme") in ("https", "wss") else "http"
    if trust_forwarded_proto:
        for name, value in scope.get("headers", []):
            if name == b"x-forwarded-proto":
                forwarded = value.decode("latin-1").split(",")[0].strip().lower()
                if forwarded in ("http", "https"):
                    scheme = forwarded
                break
    return scheme


def _is_docs_path(path: str) -> bool:
    return any(path == p or path.startswith(p + "/") for p in DOCS_PATHS)


def build_hsts_value(cfg: Settings) -> str:
    """Build the Strict-Transport-Security header value ("" when disabled)."""
    if cfg.HSTS_MAX_AGE_SECONDS <= 0:
        return ""
    value = f"max-age={cfg.HSTS_MAX_AGE_SECONDS}"
    if cfg.HSTS_INCLUDE_SUBDOMAINS:
        value += "; includeSubDomains"
    if cfg.HSTS_PRELOAD:
        value += "; preload"
    return value


class SecurityHeadersMiddleware:
    """Add security headers to every HTTP response.

    Headers already set by a route are left untouched. An empty setting value
    omits that header. HSTS is only sent when the request arrived over HTTPS.
    """

    def __init__(self, app: ASGIApp, cfg: Optional[Settings] = None) -> None:
        self.app = app
        self.cfg = cfg or default_settings
        self.trust_forwarded_proto = self.cfg.HTTPS_TRUST_FORWARDED_PROTO
        self.hsts = build_hsts_value(self.cfg)

    def _headers_for(self, path: str, scheme: str) -> List[Tuple[str, str]]:
        cfg = self.cfg
        csp = cfg.SECURITY_CSP_DOCS if _is_docs_path(path) else cfg.SECURITY_CSP
        headers = [
            ("Content-Security-Policy", csp),
            ("X-Frame-Options", cfg.SECURITY_X_FRAME_OPTIONS),
            ("X-Content-Type-Options", cfg.SECURITY_X_CONTENT_TYPE_OPTIONS),
            ("Referrer-Policy", cfg.SECURITY_REFERRER_POLICY),
            ("Permissions-Policy", cfg.SECURITY_PERMISSIONS_POLICY),
        ]
        if scheme == "https" and self.hsts:
            headers.append(("Strict-Transport-Security", self.hsts))
        return [(name, value) for name, value in headers if value]

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        to_add = self._headers_for(
            scope.get("path", ""),
            get_request_scheme(scope, self.trust_forwarded_proto),
        )

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                existing = {name.lower() for name, _ in message.get("headers", [])}
                headers = list(message.get("headers", []))
                for name, value in to_add:
                    if name.lower().encode("latin-1") not in existing:
                        headers.append(
                            (name.lower().encode("latin-1"), value.encode("latin-1"))
                        )
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_with_headers)


class HTTPSRedirectMiddleware:
    """Redirect plain HTTP requests to HTTPS.

    The scheme comes from the ASGI scope, or from ``X-Forwarded-Proto`` when
    ``HTTPS_TRUST_FORWARDED_PROTO`` is enabled. Paths in
    ``HTTPS_REDIRECT_EXEMPT_PATHS`` (e.g. health probes) are never redirected.
    """

    def __init__(self, app: ASGIApp, cfg: Optional[Settings] = None) -> None:
        self.app = app
        self.cfg = cfg or default_settings
        self.exempt: Iterable[str] = tuple(self.cfg.https_redirect_exempt_paths)

    def _target_url(self, scope: Scope) -> str:
        host = None
        for name, value in scope.get("headers", []):
            if self.cfg.HTTPS_TRUST_FORWARDED_PROTO and name == b"x-forwarded-host":
                host = value.decode("latin-1").split(",")[0].strip()
                break
            if name == b"host":
                host = value.decode("latin-1")
        if not host:
            server = scope.get("server")
            host = server[0] if server else "localhost"
        # An explicit non-default HTTP port makes no sense on the HTTPS URL.
        if host.endswith(":80"):
            host = host[: -len(":80")]
        path = quote(scope.get("root_path", "") + scope.get("path", "/"), safe="/%:@")
        query = scope.get("query_string", b"").decode("latin-1")
        return f"https://{host}{path}" + (f"?{query}" if query else "")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or get_request_scheme(scope, self.cfg.HTTPS_TRUST_FORWARDED_PROTO) == "https"
            or scope.get("path", "") in self.exempt
        ):
            await self.app(scope, receive, send)
            return

        location = self._target_url(scope).encode("latin-1")
        await send(
            {
                "type": "http.response.start",
                "status": self.cfg.HTTPS_REDIRECT_STATUS_CODE,
                "headers": [
                    (b"location", location),
                    (b"content-length", b"0"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": b""})


def install_security(app: FastAPI, cfg: Optional[Settings] = None) -> None:
    """Configure CORS, security headers and HTTPS redirect on ``app``."""
    cfg = cfg or default_settings

    # Added first = innermost.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=cfg.CORS_ALLOW_CREDENTIALS,
        allow_methods=cfg.cors_methods,
        allow_headers=cfg.cors_headers,
        expose_headers=cfg.cors_expose_headers,
        max_age=cfg.CORS_MAX_AGE_SECONDS,
    )
    if cfg.SECURITY_HEADERS_ENABLED:
        app.add_middleware(SecurityHeadersMiddleware, cfg=cfg)
    if cfg.HTTPS_REDIRECT_ENABLED:
        app.add_middleware(HTTPSRedirectMiddleware, cfg=cfg)

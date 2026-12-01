"""API rate limiting built on SlowAPI (Requirement 10.6).

A SlowAPI ``Limiter`` owns the storage (memory or Redis), the counting
strategy and the on/off switch. Limits are applied by a plain ASGI middleware
instead of ``@limiter.limit`` decorators: the endpoints are wrapped by
``require_permission`` and some name their request body ``request``, which the
decorators cannot handle. The rule table below maps endpoints to limits, and
every limit is read from settings (``RATE_LIMIT_*``).

Behaviour:

* Every request that matches a rule is counted per client. The client is the
  authenticated user when the bearer token verifies, else the client IP.
* An endpoint rule replaces the default limit. Auth endpoints and expensive AI
  endpoints have their own, stricter rules. Everything else uses
  ``RATE_LIMIT_DEFAULT``. An empty endpoint setting falls back to the default,
  an empty ``RATE_LIMIT_DEFAULT`` leaves unlisted endpoints unlimited.
* Responses carry ``X-RateLimit-Limit``, ``X-RateLimit-Remaining`` and
  ``X-RateLimit-Reset`` (seconds until the window resets) while
  ``RATE_LIMIT_HEADERS_ENABLED`` is true.
* A rejected request gets ``429`` with ``{"detail": "..."}`` (the same shape as
  the other API errors) and a ``Retry-After`` header.
* If the storage fails, the request is let through and the error is logged.

Toggle: ``RATE_LIMIT_ENABLED``. At runtime ``app.state.limiter.enabled`` can be
flipped and ``app.state.limiter.reset()`` clears all counters (used by tests).
Limit values use the ``limits`` syntax, e.g. ``5/minute`` or
``10/minute;100/hour`` (all must hold).
"""

import math
import re
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Pattern, Sequence, Tuple

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from limits import RateLimitItem, parse_many
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.core.config import Settings, settings as default_settings, split_csv
from backend.core.logging import get_logger

logger = get_logger(__name__)

HEADER_LIMIT = "X-RateLimit-Limit"
HEADER_REMAINING = "X-RateLimit-Remaining"
HEADER_RESET = "X-RateLimit-Reset"
HEADER_RETRY_AFTER = "Retry-After"

DEFAULT_RULE_NAME = "default"

# (rule name, HTTP method, path regex, Settings attribute with the limit).
# Auth rules protect against credential stuffing and account spam; the rest
# cover endpoints that call the LLM or process uploads.
ENDPOINT_RULES: Tuple[Tuple[str, str, str, str], ...] = (
    ("auth_login", "POST", r"/api/auth/login", "RATE_LIMIT_LOGIN"),
    ("auth_register", "POST", r"/api/auth/register", "RATE_LIMIT_REGISTER"),
    ("auth_refresh", "POST", r"/api/auth/refresh", "RATE_LIMIT_REFRESH"),
    ("quiz_generate", "POST", r"/api/quizzes/generate", "RATE_LIMIT_QUIZ_GENERATE"),
    (
        "assistant_message",
        "POST",
        r"/api/assistant/sessions/[^/]+/messages",
        "RATE_LIMIT_ASSISTANT_MESSAGE",
    ),
    ("material_upload", "POST", r"/api/materials/upload", "RATE_LIMIT_UPLOAD"),
    ("plan_generate", "POST", r"/api/plans/generate", "RATE_LIMIT_PLAN_GENERATE"),
    (
        "answer_submit",
        "POST",
        r"/api/attempts/[^/]+/answers",
        "RATE_LIMIT_ANSWER_SUBMIT",
    ),
    ("gap_analysis", "GET", r"/api/gaps/analysis", "RATE_LIMIT_GAP_ANALYSIS"),
)


@dataclass(frozen=True)
class RateLimitRule:
    """One limit (or several that must all hold) for a group of requests."""

    name: str
    items: Tuple[RateLimitItem, ...]
    method: Optional[str] = None  # None matches any method
    pattern: Optional[Pattern[str]] = None  # None matches any path

    def matches(self, method: str, path: str) -> bool:
        if self.method is not None and self.method != method:
            return False
        return self.pattern is None or self.pattern.fullmatch(path) is not None


def parse_limits(value: str, setting_name: str) -> Tuple[RateLimitItem, ...]:
    """Parse a limit string such as ``5/minute;100/hour``; ``""`` gives ``()``."""
    if not value or not value.strip():
        return ()
    try:
        return tuple(parse_many(value))
    except ValueError as exc:
        raise ValueError(f"Invalid rate limit for {setting_name}: {value!r}") from exc


class RateLimitPolicy:
    """The rule table built from settings."""

    def __init__(self, cfg: Settings) -> None:
        self.exempt_paths = frozenset(cfg.rate_limit_exempt_paths)
        default_items = parse_limits(cfg.RATE_LIMIT_DEFAULT, "RATE_LIMIT_DEFAULT")
        self.default_rule: Optional[RateLimitRule] = (
            RateLimitRule(DEFAULT_RULE_NAME, default_items) if default_items else None
        )
        self.rules: List[RateLimitRule] = []
        for name, method, pattern, attr in ENDPOINT_RULES:
            items = parse_limits(getattr(cfg, attr), attr)
            if items:
                self.rules.append(
                    RateLimitRule(name, items, method, re.compile(pattern))
                )

    def match(self, method: str, path: str) -> Optional[RateLimitRule]:
        """Rule for the request, or None when it is exempt or unlimited."""
        if len(path) > 1:
            path = path.rstrip("/")
        if path in self.exempt_paths:
            return None
        for rule in self.rules:
            if rule.matches(method, path):
                return rule
        return self.default_rule


def create_limiter(cfg: Optional[Settings] = None) -> Limiter:
    """Build the SlowAPI limiter (storage, strategy, enabled flag) from settings."""
    cfg = cfg or default_settings
    return Limiter(
        key_func=get_client_ip,
        storage_uri=cfg.RATE_LIMIT_STORAGE_URI,
        strategy=cfg.RATE_LIMIT_STRATEGY,
        headers_enabled=cfg.RATE_LIMIT_HEADERS_ENABLED,
        enabled=cfg.RATE_LIMIT_ENABLED,
        swallow_errors=True,
    )


# --------------------------------------------------------------------- #
# Client identification
# --------------------------------------------------------------------- #
def get_client_ip(request_or_scope, trust_forwarded_for: bool = False) -> str:
    """Client address of a request (or ASGI scope)."""
    scope = request_or_scope.scope if isinstance(request_or_scope, Request) else request_or_scope
    if trust_forwarded_for:
        for name, value in scope.get("headers", []):
            if name == b"x-forwarded-for":
                first = value.decode("latin-1").split(",")[0].strip()
                if first:
                    return first
                break
    client = scope.get("client")
    return client[0] if client else "unknown"


def _bearer_user_id(scope: Scope) -> Optional[str]:
    """User id from a valid bearer access token, else None.

    Only the signature and expiry are checked (no database, no revocation
    lookup), so a forged token cannot choose its own rate limit bucket.
    """
    for name, value in scope.get("headers", []):
        if name != b"authorization":
            continue
        scheme, _, token = value.decode("latin-1").partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            return None
        try:
            from backend.services.auth_service import get_auth_service

            payload = get_auth_service().verify_token(token.strip())
        except Exception:
            return None
        return str(payload.user_id)
    return None


# --------------------------------------------------------------------- #
# Middleware
# --------------------------------------------------------------------- #
@dataclass(frozen=True)
class _Decision:
    allowed: bool
    limit: int
    remaining: int
    reset_seconds: int


def _retry_message(seconds: int) -> str:
    return f"Rate limit exceeded. Try again in {seconds} seconds."


class RateLimitMiddleware:
    """ASGI middleware that enforces the policy with the SlowAPI limiter."""

    def __init__(
        self,
        app: ASGIApp,
        limiter: Limiter,
        policy: RateLimitPolicy,
        trust_forwarded_for: bool = False,
        key_func: Optional[Callable[[Scope], str]] = None,
    ) -> None:
        self.app = app
        self.limiter = limiter
        self.policy = policy
        self.trust_forwarded_for = trust_forwarded_for
        self.key_func = key_func or self._default_key

    def _default_key(self, scope: Scope) -> str:
        user_id = _bearer_user_id(scope)
        if user_id is not None:
            return f"user:{user_id}"
        return f"ip:{get_client_ip(scope, self.trust_forwarded_for)}"

    def _check(self, rule: RateLimitRule, key: str) -> _Decision:
        """Count the request against every item of the rule."""
        strategy = self.limiter.limiter
        worst: Optional[_Decision] = None
        for item in rule.items:
            allowed = strategy.hit(item, key, rule.name)
            stats = strategy.get_window_stats(item, key, rule.name)
            reset = max(1, math.ceil(stats.reset_time - time.time()))
            decision = _Decision(allowed, item.amount, max(0, stats.remaining), reset)
            if not allowed:
                return decision
            if worst is None or decision.remaining < worst.remaining:
                worst = decision
        assert worst is not None
        return worst

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or not self.limiter.enabled
            or scope["method"] == "OPTIONS"
        ):
            await self.app(scope, receive, send)
            return

        rule = self.policy.match(scope["method"], scope.get("path", "/"))
        if rule is None:
            await self.app(scope, receive, send)
            return

        key = self.key_func(scope)
        try:
            decision = self._check(rule, key)
        except Exception:
            # Storage (e.g. Redis) unavailable: do not take the API down with it.
            logger.exception("Rate limit check failed; allowing the request")
            await self.app(scope, receive, send)
            return

        headers = self._headers(decision)
        if not decision.allowed:
            logger.warning(
                "Rate limit exceeded",
                extra={"rule": rule.name, "path": scope.get("path"), "method": scope["method"]},
            )
            headers[HEADER_RETRY_AFTER] = str(decision.reset_seconds)
            response = JSONResponse(
                {"detail": _retry_message(decision.reset_seconds)},
                status_code=429,
                headers=headers,
            )
            await response(scope, receive, send)
            return

        to_add = [
            (name.lower().encode("latin-1"), value.encode("latin-1"))
            for name, value in headers.items()
        ]

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                existing = {name for name, _ in message.get("headers", [])}
                message["headers"] = list(message.get("headers", [])) + [
                    h for h in to_add if h[0] not in existing
                ]
            await send(message)

        await self.app(scope, receive, send_with_headers)

    def _headers(self, decision: _Decision) -> dict:
        if not self.limiter._headers_enabled:
            return {}
        return {
            HEADER_LIMIT: str(decision.limit),
            HEADER_REMAINING: str(decision.remaining),
            HEADER_RESET: str(decision.reset_seconds),
        }


# --------------------------------------------------------------------- #
# Error handling and installation
# --------------------------------------------------------------------- #
async def rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    """429 for ``RateLimitExceeded`` raised by SlowAPI's own decorators.

    Same body and ``Retry-After`` header as the middleware's rejections, so
    both paths look the same to clients.
    """
    limit = getattr(exc, "limit", None)
    seconds = limit.limit.get_expiry() if limit is not None else 60
    return JSONResponse(
        {"detail": _retry_message(seconds)},
        status_code=429,
        headers={HEADER_RETRY_AFTER: str(seconds)},
    )


def install_rate_limiting(app: FastAPI, cfg: Optional[Settings] = None) -> Limiter:
    """Add rate limiting to ``app`` and return its limiter.

    The limiter is stored in ``app.state.limiter``. The middleware is always
    installed; ``RATE_LIMIT_ENABLED`` (``limiter.enabled``) decides whether it
    counts requests. Invalid limit strings raise ``ValueError`` here, at startup.

    Call this *before* ``install_security`` so the middleware sits inside CORS
    and the security headers, and 429 responses carry them too.
    """
    cfg = cfg or default_settings
    policy = RateLimitPolicy(cfg)
    limiter = create_limiter(cfg)
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, rate_limit_exceeded_handler)
    app.add_middleware(
        RateLimitMiddleware,
        limiter=limiter,
        policy=policy,
        trust_forwarded_for=cfg.RATE_LIMIT_TRUST_FORWARDED_FOR,
    )
    return limiter

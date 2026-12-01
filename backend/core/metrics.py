"""Prometheus metrics (Requirement 10.8).

What is exported (``GET /metrics``, text exposition format):

* HTTP: ``gapfinder_http_requests_total{method,route,status_class}``,
  ``gapfinder_http_request_duration_seconds{method,route}`` and
  ``gapfinder_http_requests_in_progress``. ``route`` is the route *template*
  (``/api/attempts/{attempt_id}/answers``), never the raw path, so labels stay
  bounded and no ids leak. Requests that match no route use ``unmatched``.
* Business events (counters with one bounded ``outcome`` label, no user ids):
  quiz generations, answers submitted, document uploads, gap analyses,
  revision plans, assistant questions, registrations and logins. See ``EVENTS``.
* LLM: ``gapfinder_llm_requests_total``, ``gapfinder_llm_request_duration_seconds``
  and ``gapfinder_llm_tokens_total{model,operation,type}`` recorded by
  ``ResilientChatModel`` (backend/infrastructure/llm.py). ``operation`` is the
  route template of the request that made the call, ``llm_operation_scope(...)``
  if set, or ``background``. ``extract_token_usage`` returns the same counts in
  the shape of the audit log's ``token_usage`` field.
* ``gapfinder_circuit_breaker_state{name,state}`` from backend/core/resilience.py.

Instrumentation helpers (``record_event``, ``record_llm_call``) never raise: a
metrics problem must not fail a request.

Access to the endpoint is controlled by ``METRICS_ALLOWED_NETWORKS`` and the
optional ``METRICS_AUTH_TOKEN``. The endpoint is exempt from rate limiting and
the HTTPS redirect. ``METRICS_ENABLED=false`` removes the endpoint and the
middleware. Metrics are per process (use Prometheus multiprocess mode or one
scrape target per worker when running several workers).
"""

from __future__ import annotations

import hmac
import ipaddress
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator, Mapping, Optional

from fastapi import FastAPI
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    ProcessCollector,
    generate_latest,
)
from prometheus_client.core import GaugeMetricFamily
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Match
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.core.config import Settings, settings as default_settings
from backend.core.logging import get_logger
from backend.core.rate_limit import get_client_ip

logger = get_logger(__name__)

REGISTRY = CollectorRegistry()

UNMATCHED_ROUTE = "unmatched"
BACKGROUND_OPERATION = "background"
UNKNOWN = "unknown"
_MAX_LABEL_LENGTH = 64
_HTTP_METHODS = frozenset(
    {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}
)

# --------------------------------------------------------------------------- #
# HTTP metrics
# --------------------------------------------------------------------------- #

HTTP_REQUESTS = Counter(
    "gapfinder_http_requests_total",
    "HTTP requests by method, route template and status class.",
    ["method", "route", "status_class"],
    registry=REGISTRY,
)
HTTP_DURATION = Histogram(
    "gapfinder_http_request_duration_seconds",
    "HTTP request duration in seconds, by method and route template.",
    ["method", "route"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),
    registry=REGISTRY,
)
HTTP_IN_PROGRESS = Gauge(
    "gapfinder_http_requests_in_progress",
    "HTTP requests being handled.",
    registry=REGISTRY,
)

# --------------------------------------------------------------------------- #
# Business events
# --------------------------------------------------------------------------- #

# event -> (metric name, help text, allowed outcomes). Outcomes outside the
# set are recorded as "other", so labels stay bounded.
EVENTS: dict[str, tuple[str, str, frozenset[str]]] = {
    "quiz_generations": (
        "gapfinder_quiz_generations_total",
        "Quiz generation requests.",
        frozenset({"success", "failure"}),
    ),
    "answers_submitted": (
        "gapfinder_answers_submitted_total",
        "Answers submitted to quiz attempts (created or updated).",
        frozenset({"created", "updated", "failure"}),
    ),
    "document_uploads": (
        "gapfinder_document_uploads_total",
        "Study material uploads.",
        frozenset({"success", "failure"}),
    ),
    "gap_analyses": (
        "gapfinder_gap_analyses_total",
        "Gap analysis requests (cache: stored report reused, computed: analysed "
        "and stored, uncached: analysed for a filtered request).",
        frozenset({"cache", "computed", "uncached", "failure"}),
    ),
    "revision_plans": (
        "gapfinder_revision_plans_total",
        "Revision plan generation requests.",
        frozenset({"success", "failure"}),
    ),
    "assistant_questions": (
        "gapfinder_assistant_questions_total",
        "Questions asked to the study assistant.",
        frozenset({"success", "failure"}),
    ),
    "user_registrations": (
        "gapfinder_user_registrations_total",
        "Account registrations (conflict: email already registered).",
        frozenset({"success", "conflict"}),
    ),
    "user_logins": (
        "gapfinder_user_logins_total",
        "Login attempts.",
        frozenset({"success", "failure"}),
    ),
}

_event_counters: dict[str, Counter] = {
    event: Counter(name, doc, ["outcome"], registry=REGISTRY)
    for event, (name, doc, _) in EVENTS.items()
}


def record_event(event: str, outcome: str) -> None:
    """Count one business event. Unknown events are ignored; never raises."""
    try:
        spec = EVENTS.get(event)
        if spec is None:
            return
        label = outcome if outcome in spec[2] else "other"
        _event_counters[event].labels(outcome=label).inc()
    except Exception:  # pragma: no cover - defensive
        logger.debug("Could not record metric event %r", event, exc_info=True)


# --------------------------------------------------------------------------- #
# LLM metrics
# --------------------------------------------------------------------------- #

LLM_REQUESTS = Counter(
    "gapfinder_llm_requests_total",
    "Chat model calls (after retries) by model, operation and outcome.",
    ["model", "operation", "outcome"],
    registry=REGISTRY,
)
LLM_DURATION = Histogram(
    "gapfinder_llm_request_duration_seconds",
    "Chat model call duration in seconds, retries included.",
    ["model", "operation"],
    buckets=(0.1, 0.5, 1, 2, 5, 10, 20, 30, 60, 120),
    registry=REGISTRY,
)
LLM_TOKENS = Counter(
    "gapfinder_llm_tokens_total",
    "Tokens reported by the chat model (type: prompt, completion, or total "
    "when the provider gives no breakdown).",
    ["model", "operation", "type"],
    registry=REGISTRY,
)

_llm_operation: ContextVar[Optional[str]] = ContextVar("llm_operation", default=None)
_current_scope: ContextVar[Optional[Scope]] = ContextVar("metrics_scope", default=None)


@contextmanager
def llm_operation_scope(name: str) -> Iterator[None]:
    """Name the LLM operation (e.g. ``quiz_generation``) for calls in the block."""
    token = _llm_operation.set(_label(name, BACKGROUND_OPERATION))
    try:
        yield
    finally:
        _llm_operation.reset(token)


def current_llm_operation() -> str:
    """Operation label: explicit scope, else the request's route template."""
    explicit = _llm_operation.get()
    if explicit:
        return explicit
    scope = _current_scope.get()
    if scope is not None:
        route = scope.get("route")
        template = getattr(route, "path_format", None) or getattr(route, "path", None)
        if isinstance(template, str) and template:
            return _label(template, BACKGROUND_OPERATION)
    return BACKGROUND_OPERATION


def _label(value: Any, default: str = UNKNOWN) -> str:
    if not isinstance(value, str) or not value.strip():
        return default
    return value.strip()[:_MAX_LABEL_LENGTH]


def model_name(model: Any) -> str:
    """Model name of a chat model (``model_name`` or ``model``), else ``unknown``."""
    for attr in ("model_name", "model"):
        value = getattr(model, attr, None)
        if isinstance(value, str) and value.strip():
            return _label(value)
    return UNKNOWN


_PROMPT_KEYS = ("prompt_tokens", "input_tokens", "prompt_token_count", "input_token_count")
_COMPLETION_KEYS = (
    "completion_tokens",
    "output_tokens",
    "candidates_token_count",
    "output_token_count",
)
_TOTAL_KEYS = ("total_tokens", "total_token_count")


def _read(source: Any, key: str) -> Optional[int]:
    value = source.get(key) if isinstance(source, Mapping) else getattr(source, key, None)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _first(source: Any, keys: tuple[str, ...]) -> Optional[int]:
    for key in keys:
        value = _read(source, key)
        if value is not None:
            return value
    return None


def extract_token_usage(response: Any) -> Optional[dict[str, int]]:
    """Token counts of a chat model response, or ``None`` when it reports none.

    Reads ``usage_metadata`` and ``response_metadata`` (``token_usage``,
    ``usage`` or ``usage_metadata``). The result has the keys ``prompt_tokens``,
    ``completion_tokens`` and ``total_tokens`` (those that are known), which is
    the shape stored in ``audit_logs.token_usage``.
    """
    try:
        sources: list[Any] = [getattr(response, "usage_metadata", None)]
        meta = getattr(response, "response_metadata", None)
        if isinstance(meta, Mapping):
            sources.extend(meta.get(k) for k in ("token_usage", "usage", "usage_metadata"))
        for source in sources:
            if source is None:
                continue
            prompt = _first(source, _PROMPT_KEYS)
            completion = _first(source, _COMPLETION_KEYS)
            total = _first(source, _TOTAL_KEYS)
            if prompt is None and completion is None and total is None:
                continue
            if total is None and prompt is not None and completion is not None:
                total = prompt + completion
            usage = {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": total,
            }
            return {k: v for k, v in usage.items() if v is not None}
    except Exception:  # pragma: no cover - defensive
        logger.debug("Could not read token usage", exc_info=True)
    return None


def record_llm_call(
    model: Any,
    outcome: str,
    duration_seconds: float,
    response: Any = None,
    operation: Optional[str] = None,
) -> None:
    """Record one chat model call (requests, duration, tokens); never raises."""
    try:
        name = model if isinstance(model, str) else model_name(model)
        name = _label(name)
        op = _label(operation, "") or current_llm_operation()
        outcome = outcome if outcome in ("success", "error", "circuit_open") else "error"
        LLM_REQUESTS.labels(model=name, operation=op, outcome=outcome).inc()
        LLM_DURATION.labels(model=name, operation=op).observe(max(0.0, duration_seconds))
        if response is None:
            return
        usage = extract_token_usage(response)
        if not usage:
            return
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
        if prompt is None and completion is None:
            LLM_TOKENS.labels(model=name, operation=op, type="total").inc(
                usage.get("total_tokens", 0)
            )
            return
        if prompt:
            LLM_TOKENS.labels(model=name, operation=op, type="prompt").inc(prompt)
        if completion:
            LLM_TOKENS.labels(model=name, operation=op, type="completion").inc(completion)
    except Exception:  # pragma: no cover - defensive
        logger.debug("Could not record LLM metrics", exc_info=True)


# --------------------------------------------------------------------------- #
# Circuit breakers (read at scrape time)
# --------------------------------------------------------------------------- #

_BREAKER_STATES = ("closed", "open", "half_open")


class CircuitBreakerCollector:
    """Exports ``gapfinder_circuit_breaker_state`` (1 for the current state)."""

    def collect(self):
        family = GaugeMetricFamily(
            "gapfinder_circuit_breaker_state",
            "Circuit breaker state per external service (1 = current state).",
            labels=["name", "state"],
        )
        try:
            from backend.core.resilience import circuit_breaker_states

            for name, snapshot in circuit_breaker_states().items():
                current = snapshot.get("state")
                for state in _BREAKER_STATES:
                    family.add_metric([_label(name), state], 1.0 if state == current else 0.0)
        except Exception:  # pragma: no cover - defensive
            logger.debug("Could not read circuit breaker states", exc_info=True)
        yield family


REGISTRY.register(CircuitBreakerCollector())
try:
    ProcessCollector(registry=REGISTRY)  # CPU, memory, open files (Linux only)
except Exception:  # pragma: no cover - platform dependent
    pass


# --------------------------------------------------------------------------- #
# HTTP middleware
# --------------------------------------------------------------------------- #


def _route_template(scope: Scope, app: Optional[FastAPI]) -> str:
    """Route template of the request (``unmatched`` if no route matches)."""
    route = scope.get("route")
    if route is None and app is not None:
        # Rejected before routing (e.g. rate limit) or not an APIRoute (/docs).
        for candidate in app.router.routes:
            try:
                match, _ = candidate.matches(scope)
            except Exception:  # pragma: no cover - defensive
                continue
            if match == Match.FULL:
                route = candidate
                break
    template = getattr(route, "path_format", None) or getattr(route, "path", None)
    return template if isinstance(template, str) and template else UNMATCHED_ROUTE


class MetricsMiddleware:
    """Counts requests and measures their duration (pure ASGI)."""

    def __init__(self, app: ASGIApp, *, fastapi_app: Optional[FastAPI] = None,
                 skip_path: str = "/metrics") -> None:
        self.app = app
        self.fastapi_app = fastapi_app
        self.skip_path = skip_path

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("path") == self.skip_path:
            await self.app(scope, receive, send)
            return

        status_code = 500
        started = time.perf_counter()
        scope_token = _current_scope.set(scope)
        HTTP_IN_PROGRESS.inc()

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            elapsed = time.perf_counter() - started
            HTTP_IN_PROGRESS.dec()
            _current_scope.reset(scope_token)
            self._record(scope, status_code, elapsed)

    def _record(self, scope: Scope, status_code: int, elapsed: float) -> None:
        try:
            method = scope.get("method", "")
            method = method if method in _HTTP_METHODS else "OTHER"
            route = _route_template(scope, self.fastapi_app)
            HTTP_REQUESTS.labels(
                method=method, route=route, status_class=f"{status_code // 100}xx"
            ).inc()
            HTTP_DURATION.labels(method=method, route=route).observe(elapsed)
        except Exception:  # pragma: no cover - defensive
            logger.debug("Could not record HTTP metrics", exc_info=True)


# --------------------------------------------------------------------------- #
# Endpoint and installation
# --------------------------------------------------------------------------- #


def parse_networks(value: list[str]) -> list[Any]:
    """Parse CIDR networks; raises ``ValueError`` for an invalid entry."""
    networks = []
    for item in value:
        try:
            networks.append(ipaddress.ip_network(item, strict=False))
        except ValueError as exc:
            raise ValueError(f"Invalid METRICS_ALLOWED_NETWORKS entry: {item!r}") from exc
    return networks


def _client_allowed(client_ip: str, networks: list[Any]) -> bool:
    if not networks:
        return True
    try:
        address = ipaddress.ip_address(client_ip)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return any(address in network for network in networks if network.version == address.version)


def _token_ok(request: Request, token: str) -> bool:
    scheme, _, supplied = request.headers.get("authorization", "").partition(" ")
    return scheme.lower() == "bearer" and hmac.compare_digest(
        supplied.strip().encode("utf-8"), token.encode("utf-8")
    )


def render_metrics() -> bytes:
    """The metrics in Prometheus text exposition format."""
    return generate_latest(REGISTRY)


def install_metrics(app: FastAPI, cfg: Optional[Settings] = None) -> None:
    """Add the metrics middleware and ``GET METRICS_PATH`` to ``app``.

    Does nothing when ``METRICS_ENABLED`` is false. Call it last so the
    middleware is outermost and also sees rate limit and security rejections.
    Invalid ``METRICS_ALLOWED_NETWORKS`` entries raise ``ValueError`` here.
    """
    cfg = cfg or default_settings
    if not cfg.METRICS_ENABLED:
        return
    networks = parse_networks(cfg.metrics_allowed_networks)
    token = cfg.METRICS_AUTH_TOKEN
    trust_forwarded = cfg.RATE_LIMIT_TRUST_FORWARDED_FOR

    async def metrics_endpoint(request: Request) -> Response:
        if not _client_allowed(get_client_ip(request.scope, trust_forwarded), networks):
            return Response("Forbidden", status_code=403, media_type="text/plain")
        if token and not _token_ok(request, token):
            return Response(
                "Unauthorized",
                status_code=401,
                media_type="text/plain",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return Response(
            render_metrics(),
            media_type=CONTENT_TYPE_LATEST,
            headers={"Cache-Control": "no-store"},
        )

    app.add_api_route(
        cfg.METRICS_PATH,
        metrics_endpoint,
        methods=["GET"],
        include_in_schema=False,
        response_class=Response,
    )
    app.add_middleware(MetricsMiddleware, fastapi_app=app, skip_path=cfg.METRICS_PATH)

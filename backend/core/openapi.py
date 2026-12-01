"""OpenAPI documentation for the GapFinder AI API (Requirements 10.6, 12.5).

``build_description`` and ``OPENAPI_TAGS`` feed the ``FastAPI(...)``
constructor. ``install_openapi`` wraps ``app.openapi`` and enriches the
generated schema once, using facts FastAPI cannot infer from the route
signatures:

* shared error schemas (``ApiError``, ``ApiMessageError``) attached to the
  error responses that the routes declare without a body;
* a ``401`` response on every endpoint that needs a bearer token;
* the rate limits (``backend.core.rate_limit``): a ``429`` response, the
  ``X-RateLimit-*`` headers and, for endpoints with their own limit, a note
  in the description. The values come from the same settings the middleware
  uses, so the documentation cannot drift from the behaviour;
* descriptions for the path and query parameters shared by several routes.

The schema is served at ``/openapi.json``, the interactive docs at ``/docs``
(Swagger UI) and ``/redoc``.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Dict, List, Optional

from fastapi import FastAPI

from backend.core.config import Settings, settings as default_settings
from backend.core.rate_limit import DEFAULT_RULE_NAME, RateLimitPolicy

HTTP_METHODS = ("get", "post", "put", "patch", "delete")

ERROR_SCHEMA = "ApiError"
MESSAGE_ERROR_SCHEMA = "ApiMessageError"
VALIDATION_SCHEMA = "HTTPValidationError"

# Status codes whose body is {"detail": "<text>"} on every endpoint: raised by
# the auth dependencies (401, 403) and the rate limit middleware (429).
_MESSAGE_ERROR_STATUSES = frozenset({"401", "403", "429"})
_AUTH_PATH_PREFIX = "/api/auth"

OPENAPI_TAGS: List[Dict[str, str]] = [
    {"name": "system", "description": "Service health."},
    {
        "name": "auth",
        "description": "Register, log in, refresh and revoke tokens. "
        "These endpoints (except logout) need no token.",
    },
    {
        "name": "materials",
        "description": "Upload study materials (PDF, TXT, DOCX). Processing runs in the "
        "background; follow it with the tasks endpoints.",
    },
    {
        "name": "quizzes",
        "description": "Generate quizzes from the user's materials and start attempts.",
    },
    {
        "name": "attempts",
        "description": "Read quiz attempts and submit answers. Answers are evaluated by the AI "
        "evaluator and never reveal correct answers while an attempt is in progress.",
    },
    {
        "name": "gaps",
        "description": "Knowledge gap analysis: weak, medium and strong topics, trends, "
        "misconceptions and recommendations.",
    },
    {
        "name": "plans",
        "description": "Personalized revision plans generated from a gap report.",
    },
    {
        "name": "assistant",
        "description": "Conversational study assistant that answers from the user's own "
        "materials and cites its sources.",
    },
    {
        "name": "dashboard",
        "description": "Progress dashboard for the signed-in user: overview, topic "
        "performance, trends and insights.",
    },
    {
        "name": "teacher",
        "description": "Class management and class analytics. Teachers and admins only. "
        "Analytics are aggregated; individual data appears only in the flagged "
        "students section of a report.",
    },
    {
        "name": "tasks",
        "description": "Status and cancellation of the user's background tasks.",
    },
]


def build_description(cfg: Optional[Settings] = None) -> str:
    """Markdown shown at the top of the API documentation."""
    cfg = cfg or default_settings
    return f"""\
GapFinder AI finds knowledge gaps in a student's study materials and helps close them.
Students upload materials, take generated quizzes, see where they are weak, follow a
revision plan and ask an assistant that cites the uploaded materials. Teachers see
aggregated class analytics.

## Authentication

Protected endpoints use **JWT bearer tokens**. Click **Authorize** in Swagger UI and
paste the `access_token`, or send the header yourself:

```
Authorization: Bearer <access_token>
```

1. `POST /api/auth/register` creates a `student` or `teacher` account.
2. `POST /api/auth/login` returns an `access_token` (valid for
   {cfg.ACCESS_TOKEN_EXPIRE_MINUTES} minutes) and a `refresh_token` (valid for
   {cfg.REFRESH_TOKEN_EXPIRE_DAYS} days).
3. `POST /api/auth/refresh` exchanges a refresh token for a new pair. A refresh token can
   be used once: the old one is revoked.
4. `POST /api/auth/logout` revokes the access token and, if sent, the refresh token.

A missing, invalid, expired or revoked token gives `401`. Every `401` carries
`WWW-Authenticate: Bearer`.

## Roles

| Role | Access |
|------|--------|
| `student` | Own materials, quizzes, attempts, gap reports, plans, assistant and dashboard. |
| `teacher` | Everything a student can do, plus class management and aggregated class analytics (`/api/teacher`). |
| `admin` | All permissions. Admin accounts cannot be self-registered. |

An endpoint the role is not allowed to use gives `403`. Users only ever see their own
data: another user's id gives `404`, the same as an unknown id.

## Errors

| Status | Body |
|--------|------|
| `401`, `403`, `429` | `{{"detail": "<message>"}}` |
| Other `4xx` and `5xx` from the endpoints | `{{"detail": {{"code": "<CODE>", "message": "<text>"}}}}` |
| `422` from request validation | `{{"detail": [{{"loc": [...], "msg": "...", "type": "..."}}]}}` |

A `503` that may succeed on retry carries a `Retry-After` header (seconds).

Every response has an `X-Request-ID` header, and `5xx` error bodies have a top-level
`request_id` with the same value. Quote it when reporting a problem. Unexpected failures
give `500` with code `INTERNAL_ERROR` and a generic message; details are only logged.

## Rate limiting

Requests are limited per client (the user when authenticated, otherwise the IP address)
and endpoint. Most endpoints share the default limit of {cfg.RATE_LIMIT_DEFAULT}.
Authentication, uploads and AI-heavy endpoints have stricter limits, stated in their
descriptions. Every response carries `X-RateLimit-Limit`, `X-RateLimit-Remaining` and
`X-RateLimit-Reset` (seconds until the window resets). When the limit is exceeded the
API answers `429` with a `Retry-After` header.
"""


# --------------------------------------------------------------------------- #
# Parameter descriptions
# --------------------------------------------------------------------------- #

_PATH_PARAMETERS: Dict[str, str] = {
    "quiz_id": "Id of the quiz.",
    "attempt_id": "Id of the quiz attempt.",
    "topic_id": "Id of the topic.",
    "plan_id": "Id of the revision plan.",
    "activity_id": "Id of the activity within the plan.",
    "session_id": "Id of the assistant session.",
    "class_id": "Id of the class.",
    "task_id": "Id of the background task, as returned by the endpoint that started it.",
}

_QUERY_PARAMETERS: Dict[str, str] = {
    "topic_ids": "Only include these topics. Repeat the parameter for several (at most 50).",
    "since": "Only include attempts at or after this time (ISO 8601, inclusive; "
    "values without an offset are UTC).",
    "until": "Only include attempts at or before this time (ISO 8601, inclusive; "
    "values without an offset are UTC).",
    "completed_only": "Only include completed attempts.",
    "refresh": "Recompute the gap report instead of reusing the stored one.",
    "limit": "Maximum number of items to return.",
    "offset": "Number of items to skip.",
    "status": "Only include plans with this status.",
    "topic_id": "Only include sessions focused on this topic.",
    "include_flagged": "Include the `flagged_students` section, which holds individual "
    "student data. When false the report is fully aggregated.",
    "include_misconceptions": "Include the common misconceptions of each topic. When false "
    "the misconception analysis is skipped.",
}


# --------------------------------------------------------------------------- #
# Schema enrichment
# --------------------------------------------------------------------------- #

_RATE_LIMIT_HEADERS: Dict[str, Dict[str, Any]] = {
    "X-RateLimit-Limit": {
        "description": "Requests allowed in the current window.",
        "schema": {"type": "integer"},
    },
    "X-RateLimit-Remaining": {
        "description": "Requests left in the current window.",
        "schema": {"type": "integer"},
    },
    "X-RateLimit-Reset": {
        "description": "Seconds until the window resets.",
        "schema": {"type": "integer"},
    },
}

_RETRY_AFTER_HEADER: Dict[str, Any] = {
    "description": "Seconds to wait before retrying.",
    "schema": {"type": "integer"},
}


def _error_schemas() -> Dict[str, Dict[str, Any]]:
    return {
        ERROR_SCHEMA: {
            "title": ERROR_SCHEMA,
            "type": "object",
            "description": "Error body of the endpoints: a machine readable code and a "
            "message for the user. Some errors add more fields (for example the "
            "supported file formats).",
            "required": ["detail"],
            "properties": {
                "detail": {
                    "type": "object",
                    "required": ["code", "message"],
                    "properties": {
                        "code": {"type": "string", "description": "Stable error code."},
                        "message": {"type": "string", "description": "Explanation."},
                    },
                    "additionalProperties": True,
                }
            },
            "examples": [
                {"detail": {"code": "ATTEMPT_NOT_FOUND", "message": "Attempt not found."}}
            ],
        },
        MESSAGE_ERROR_SCHEMA: {
            "title": MESSAGE_ERROR_SCHEMA,
            "type": "object",
            "description": "Error body of authentication, permission and rate limit errors.",
            "required": ["detail"],
            "properties": {"detail": {"type": "string"}},
            "examples": [{"detail": "Could not validate credentials"}],
        },
    }


def _ref(name: str) -> Dict[str, str]:
    return {"$ref": f"#/components/schemas/{name}"}


def _json_content(schema: Dict[str, Any]) -> Dict[str, Any]:
    return {"application/json": {"schema": schema}}


def _error_body_schema(status: str, path: str, has_validation: bool) -> Dict[str, Any]:
    if status in _MESSAGE_ERROR_STATUSES or path.startswith(_AUTH_PATH_PREFIX):
        return _ref(MESSAGE_ERROR_SCHEMA)
    if status == "422" and has_validation:
        # A declared 422 covers both domain errors and request validation.
        return {"anyOf": [_ref(VALIDATION_SCHEMA), _ref(ERROR_SCHEMA)]}
    return _ref(ERROR_SCHEMA)


def _concrete_path(path: str) -> str:
    """Replace ``{param}`` segments so a rate limit pattern can match the path."""
    return re.sub(r"\{[^}]+\}", "id", path)


def _describe_parameters(operation: Dict[str, Any]) -> None:
    for param in operation.get("parameters", []):
        if param.get("description"):
            continue
        table = _PATH_PARAMETERS if param.get("in") == "path" else _QUERY_PARAMETERS
        text = table.get(param.get("name", ""))
        if text:
            param["description"] = text


def _add_unauthorized(operation: Dict[str, Any]) -> None:
    response = operation["responses"].setdefault(
        "401",
        {"description": "Missing, invalid, expired or revoked access token"},
    )
    # A route may declare its own 401 text; the header is still always sent.
    response.setdefault("headers", {}).setdefault(
        "WWW-Authenticate",
        {
            "description": "Always `Bearer`.",
            "schema": {"type": "string"},
        },
    )


def _add_rate_limit(
    operation: Dict[str, Any],
    method: str,
    path: str,
    policy: RateLimitPolicy,
    headers_enabled: bool,
) -> None:
    rule = policy.match(method.upper(), _concrete_path(path))
    if rule is None:
        return

    responses = operation["responses"]
    responses.setdefault(
        "429",
        {
            "description": "Rate limit exceeded",
            "headers": {"Retry-After": copy.deepcopy(_RETRY_AFTER_HEADER)},
        },
    )
    if headers_enabled:
        responses["429"].setdefault("headers", {}).update(copy.deepcopy(_RATE_LIMIT_HEADERS))
        for status, response in responses.items():
            if status.startswith("2"):
                response.setdefault("headers", {}).update(copy.deepcopy(_RATE_LIMIT_HEADERS))

    if rule.name != DEFAULT_RULE_NAME:
        limits = " and ".join(str(item) for item in rule.items)
        note = f"**Rate limit:** {limits} per client."
        description = operation.get("description")
        operation["description"] = f"{description}\n\n{note}" if description else note


def _add_error_bodies(operation: Dict[str, Any], path: str, has_validation: bool) -> None:
    for status, response in operation["responses"].items():
        if not (status.startswith("4") or status.startswith("5")):
            continue
        if "content" in response:
            continue
        response["content"] = _json_content(_error_body_schema(status, path, has_validation))


def enrich_schema(schema: Dict[str, Any], cfg: Optional[Settings] = None) -> Dict[str, Any]:
    """Add the shared error schemas, 401/429 responses and parameter docs in place."""
    cfg = cfg or default_settings
    policy = RateLimitPolicy(cfg) if cfg.RATE_LIMIT_ENABLED else None

    components = schema.setdefault("components", {}).setdefault("schemas", {})
    components.update(_error_schemas())
    has_validation = VALIDATION_SCHEMA in components

    for path, item in schema.get("paths", {}).items():
        for method in HTTP_METHODS:
            operation = item.get(method)
            if operation is None:
                continue
            _describe_parameters(operation)
            if operation.get("security"):
                _add_unauthorized(operation)
            if policy is not None:
                _add_rate_limit(
                    operation, method, path, policy, cfg.RATE_LIMIT_HEADERS_ENABLED
                )
            _add_error_bodies(operation, path, has_validation)
    return schema


def install_openapi(app: FastAPI, cfg: Optional[Settings] = None) -> None:
    """Make ``app.openapi()`` return the enriched schema (generated once, then cached)."""
    original = app.openapi

    def openapi() -> Dict[str, Any]:
        if app.openapi_schema is None:
            enrich_schema(original(), cfg)
        return app.openapi_schema  # type: ignore[return-value]

    app.openapi = openapi  # type: ignore[method-assign]

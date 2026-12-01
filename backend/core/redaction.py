"""Removal of secrets and bulky values before data is logged or audited.

``to_jsonable`` turns arbitrary Python values (request bodies, dataclasses,
Pydantic models, ORM rows, results of AI components) into a JSON-safe,
size-bounded structure, and in the same pass:

* replaces the value of any key whose name looks like a credential
  (``password``, ``access_token``, ``api_key``, ``authorization``, ...) with
  ``REDACTED``. Counters such as ``token_usage`` or ``max_tokens`` are kept.
* replaces secrets inside free text (JWTs, ``Bearer`` credentials, bcrypt
  hashes, common API key formats) with ``REDACTED``.
* shortens long strings, lists and mappings, and cuts off deep nesting.
* never serializes ORM rows or sessions field by field. A row becomes its
  type name and id; raw bytes become their length.

Requirements: 11.6 (audit trails of inputs, processing steps and outputs
without sensitive data).
"""

from __future__ import annotations

import dataclasses
import enum
import re
import uuid
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from pathlib import PurePath
from typing import Any, Mapping

REDACTED = "[REDACTED]"

MAX_STRING_LENGTH = 2000
MAX_ITEMS = 50
MAX_DEPTH = 6

# Key names whose values are credentials. ``token_usage``, ``max_tokens`` and
# ``prompt_tokens`` are counters and do not match (``_token`` must end the
# name, a bare ``token`` must be the whole name).
_SENSITIVE_KEY = re.compile(
    r"pass(word|wd)|^pwd$|secret|authorization|api[-_]?key|credential|cookie"
    r"|private[-_]?key|^token$|[-_]token$|(access|refresh|auth|bearer|session|id)token$"
    r"|^jwt|[-_]jwt$|^otp$|^pin$|csrf",
    re.IGNORECASE,
)

# Secrets that appear inside text (prompts, error messages, headers).
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*"),  # JWT
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"\$2[abxy]\$\d{2}\$[./A-Za-z0-9]{53}"),  # bcrypt hash
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}"),  # Google API key
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),  # OpenAI style key
    re.compile(
        r"(?i)\b(password|passwd|secret|api[-_]?key|access[-_]?token|refresh[-_]?token)"
        r"\s*[=:]\s*\S+"
    ),
)


def is_sensitive_key(key: Any) -> bool:
    """Whether a mapping key names a credential."""
    return bool(_SENSITIVE_KEY.search(str(key)))


def scrub_text(text: str, *, max_length: int = MAX_STRING_LENGTH) -> str:
    """Redact secrets in ``text`` and cut it to ``max_length`` characters."""
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(REDACTED, text)
    if len(text) > max_length:
        return f"{text[:max_length]}...[truncated {len(text) - max_length} characters]"
    return text


def _is_orm_row(value: Any) -> bool:
    return hasattr(type(value), "__table__") or hasattr(type(value), "__mapper__")


def to_jsonable(value: Any, *, _depth: int = 0) -> Any:
    """JSON-safe, redacted, size-bounded copy of ``value`` (see module docs)."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if value == value and value not in (float("inf"), float("-inf")) else None
    if isinstance(value, str):
        return scrub_text(value)
    if isinstance(value, enum.Enum):
        return to_jsonable(value.value, _depth=_depth)
    if isinstance(value, (uuid.UUID, Decimal, PurePath)):
        return str(value)
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, timedelta):
        return value.total_seconds()
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<{len(value)} bytes>"
    if _depth >= MAX_DEPTH:
        return f"<{type(value).__name__}>"
    if _is_orm_row(value):
        row_id = getattr(value, "id", None)
        return {"type": type(value).__name__, "id": to_jsonable(row_id, _depth=_depth + 1)}
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= MAX_ITEMS:
                out["..."] = f"{len(value) - MAX_ITEMS} more items"
                break
            name = scrub_text(str(key), max_length=100)
            out[name] = REDACTED if is_sensitive_key(key) else to_jsonable(item, _depth=_depth + 1)
        return out
    if isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
        out_list = [to_jsonable(item, _depth=_depth + 1) for item in items[:MAX_ITEMS]]
        if len(items) > MAX_ITEMS:
            out_list.append(f"...{len(items) - MAX_ITEMS} more items")
        return out_list
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = {f.name: getattr(value, f.name, None) for f in dataclasses.fields(value)}
        return to_jsonable(fields, _depth=_depth)
    dump = getattr(value, "model_dump", None)  # Pydantic v2
    if callable(dump):
        try:
            return to_jsonable(dump(mode="json"), _depth=_depth)
        except Exception:
            return f"<{type(value).__name__}>"
    return f"<{type(value).__name__}>"

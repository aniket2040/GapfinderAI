"""Input sanitization helpers shared by the API request models.

Free text that users type and that is shown back to other users (names,
descriptions, notes, titles, upload metadata) goes through ``sanitize_text``:

* Unicode is normalized (NFC) and line endings are unified to ``\\n``.
* Control characters (including NUL) and bidirectional override characters
  are removed. Newlines and tabs are kept only for multi-line fields.
* ``&``, ``<`` and ``>`` are HTML-escaped, so a stored value can never open
  a tag when a client inserts it into HTML (XSS defence in depth; clients
  should still escape on output).

Text that is sent to the LLM or evaluated (assistant questions, quiz
answers) must not be HTML-escaped, since that would change its meaning.
Use ``strip_control_chars`` for those.

SQL injection is prevented by never building SQL from strings: all queries
use SQLAlchemy expressions with bound parameters (checked by
``tests/unit/test_input_sanitization.py``).

Requirements: 10.4, 10.6.
"""

from __future__ import annotations

import html
import unicodedata
from typing import Any, Optional

# Bidirectional overrides/isolates can make text display differently from
# its content (e.g. spoofed file names).
_BIDI_CONTROLS = frozenset("\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")
_KEPT_WHITESPACE = frozenset("\n\t")

MAX_JSON_DEPTH = 8


def escape_html(value: str) -> str:
    """Escape ``&``, ``<`` and ``>``. Quotes are left alone (see module docs)."""
    return html.escape(value, quote=False)


def strip_control_chars(value: str, *, keep_newlines: bool = True) -> str:
    """Remove control and bidi-override characters.

    Line endings are normalized to ``\\n``. With ``keep_newlines`` false,
    newlines and tabs become single spaces.
    """
    text = value.replace("\r\n", "\n").replace("\r", "\n")
    out: list[str] = []
    for ch in text:
        if ch in _BIDI_CONTROLS:
            continue
        if ch in _KEPT_WHITESPACE:
            out.append(ch if keep_newlines else " ")
        elif unicodedata.category(ch) == "Cc":
            continue
        else:
            out.append(ch)
    return "".join(out)


def sanitize_text(
    value: str,
    *,
    multiline: bool = False,
    max_length: Optional[int] = None,
) -> str:
    """Clean user text for storage (see module docs).

    Single-line text also has its whitespace collapsed. The result is
    stripped. Raises ``ValueError`` if the cleaned text is longer than
    ``max_length`` (escaping can make text longer than the input).
    """
    if not isinstance(value, str):
        raise ValueError("Value must be text")
    text = strip_control_chars(unicodedata.normalize("NFC", value), keep_newlines=multiline)
    text = text.strip() if multiline else " ".join(text.split())
    text = escape_html(text)
    if max_length is not None and len(text) > max_length:
        raise ValueError(f"Value must be at most {max_length} characters after cleaning")
    return text


def sanitize_filename(filename: Optional[str], *, max_length: int = 255) -> str:
    """Clean a client file name for display and storage in the database.

    Only the base name is kept (both ``/`` and ``\\`` separate directories),
    control characters are removed and ``& < >`` are HTML-escaped. The result
    is at most ``max_length`` characters long, escaping included, and
    ``"unnamed"`` when nothing is left.
    """
    base = (filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    raw = strip_control_chars(unicodedata.normalize("NFC", base), keep_newlines=False).strip()
    raw = raw[:max_length]
    while raw and len(escape_html(raw)) > max_length:
        raw = raw[:-1]
    return escape_html(raw) or "unnamed"


def sanitize_json_value(value: Any, *, _depth: int = 0) -> Any:
    """Recursively sanitize the strings (keys and values) of a JSON value."""
    if _depth > MAX_JSON_DEPTH:
        raise ValueError(f"Value is nested more than {MAX_JSON_DEPTH} levels deep")
    if isinstance(value, str):
        return sanitize_text(value, multiline=True)
    if isinstance(value, dict):
        return {
            sanitize_text(str(key)): sanitize_json_value(item, _depth=_depth + 1)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [sanitize_json_value(item, _depth=_depth + 1) for item in value]
    return value

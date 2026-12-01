"""Request correlation id.

``RequestIdMiddleware`` (backend/core/errors.py) stores the id of the request
being handled in a context variable. Error responses and log records read it
from here, so a client-reported id can be matched to the log lines.

Requirements: 10.7.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, Optional

_request_id: ContextVar[Optional[str]] = ContextVar("request_id", default=None)


def get_request_id() -> Optional[str]:
    """Id of the request being handled, or ``None`` outside a request."""
    return _request_id.get()


@contextmanager
def request_id_scope(request_id: Optional[str]) -> Iterator[Optional[str]]:
    """Set the request id for the duration of the ``with`` block."""
    token = _request_id.set(request_id)
    try:
        yield request_id
    finally:
        _request_id.reset(token)

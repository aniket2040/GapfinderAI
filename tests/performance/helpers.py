"""Helpers shared by the performance tests (see ``conftest.py``)."""

from __future__ import annotations

import contextlib
import time
from typing import Iterator

from sqlalchemy import event
from sqlalchemy.engine import Engine


class StatementLog(list):
    """SQL statements sent to the database while the log was recording."""

    def starting_with(self, prefix: str) -> list[str]:
        return [s for s in self if s.lstrip().upper().startswith(prefix.upper())]


@contextlib.contextmanager
def record_statements(engine: Engine) -> Iterator[StatementLog]:
    """Record every statement executed through ``engine`` (a sync engine)."""
    log = StatementLog()

    def on_execute(conn, cursor, statement, *args):
        log.append(statement)

    event.listen(engine, "before_cursor_execute", on_execute)
    try:
        yield log
    finally:
        event.remove(engine, "before_cursor_execute", on_execute)


@contextlib.contextmanager
def stopwatch() -> Iterator[dict]:
    """Elapsed seconds in ``result["seconds"]`` once the block has finished."""
    result = {"seconds": 0.0}
    start = time.perf_counter()
    try:
        yield result
    finally:
        result["seconds"] = time.perf_counter() - start

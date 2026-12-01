"""Configuration for the performance tests (task 27.4, Req 10.8).

These tests prefer counters (statements sent to the database, cache hits and
misses, calls reaching the wrapped model) to wall-clock time, because counters
are the same on every machine. Where time is measured the bound is large
(seconds for work that takes milliseconds), so it only catches a gross
regression such as an accidental per-row query or a full table scan.

Tests that need PostgreSQL carry the ``requires_db`` marker and are skipped by
``tests/conftest.py`` when the database is unreachable. The vector tests also
skip when the pgvector extension is not available. Run only these tests with
``pytest tests/performance`` or ``pytest -m performance``.
"""

from __future__ import annotations

import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "performance: counts queries, cache hits and loose timings"
    )


def pytest_collection_modifyitems(items):
    for item in items:
        # The hook sees every collected item, not just this directory's.
        if "tests/performance/" in item.nodeid.replace("\\", "/"):
            item.add_marker(pytest.mark.performance)

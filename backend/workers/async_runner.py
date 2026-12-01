"""Run coroutines from synchronous Celery tasks.

Celery tasks are plain functions, but the services they call are async. Each
worker process keeps one event loop alive between tasks and runs every
coroutine on it with ``run_until_complete``. A single long-lived loop is
needed because the database engine (``DatabaseManager``) and cached model
clients hold connections that belong to the loop that opened them. A new
``asyncio.run`` per task would leave them attached to a closed loop.

Behavior:

* Calls are serialized with a lock, so threads share the loop safely.
* When the caller already runs inside an event loop (for example eager mode
  under an async test or API handler), the coroutine runs on the shared loop
  in a helper thread, because ``run_until_complete`` cannot nest.
* If the task is interrupted (``SoftTimeLimitExceeded``, ``KeyboardInterrupt``),
  the coroutine is cancelled and awaited before the exception propagates, so
  no work keeps running on the loop after the task ends.
* After a fork (prefork pool) the inherited loop and database engine belong to
  the parent process. They are dropped, not closed, and recreated lazily.
* ``shutdown_runner`` disposes the database engine and closes the loop. It is
  connected to Celery's ``worker_process_shutdown`` signal.
"""

from __future__ import annotations

import asyncio
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Awaitable, Optional, TypeVar

from celery.signals import worker_process_shutdown

from backend.core.logging import get_logger

logger = get_logger(__name__)

T = TypeVar("T")

_lock = threading.RLock()
_loop: Optional[asyncio.AbstractEventLoop] = None
_loop_pid: Optional[int] = None


def _reset_database_manager() -> None:
    """Forget the engine of another process or loop (never dispose it here)."""
    from backend.database.base import DatabaseManager

    DatabaseManager._engine = None
    DatabaseManager._session_factory = None


def _get_loop() -> asyncio.AbstractEventLoop:
    """The process-wide loop, created on first use and after a fork."""
    global _loop, _loop_pid
    pid = os.getpid()
    if _loop is not None and _loop_pid != pid:
        # Inherited from the parent process: drop without closing.
        _loop = None
        _reset_database_manager()
    if _loop is None or _loop.is_closed():
        _loop = asyncio.new_event_loop()
        _loop_pid = pid
    return _loop


def _run_on_loop(coro: Awaitable[T]) -> T:
    with _lock:
        loop = _get_loop()
        asyncio.set_event_loop(loop)
        future = asyncio.ensure_future(coro, loop=loop)
        try:
            return loop.run_until_complete(future)
        except BaseException:
            if not future.done():
                future.cancel()
                try:
                    loop.run_until_complete(
                        asyncio.gather(future, return_exceptions=True)
                    )
                except BaseException:  # pragma: no cover - best effort cleanup
                    logger.warning("Could not cancel interrupted coroutine", exc_info=True)
            raise


def run_async(coro: Awaitable[T]) -> T:
    """Run ``coro`` to completion on the shared loop and return its result.

    Exceptions of the coroutine propagate unchanged.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return _run_on_loop(coro)
    # Called from inside a running loop: use a helper thread.
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(_run_on_loop, coro).result()


def shutdown_runner() -> None:
    """Dispose the database engine and close the shared loop."""
    global _loop, _loop_pid
    with _lock:
        loop = _loop
        if loop is None or loop.is_closed() or _loop_pid != os.getpid():
            _loop = None
            return
        try:
            from backend.database.base import DatabaseManager

            loop.run_until_complete(DatabaseManager.dispose())
        except Exception:
            logger.warning("Could not dispose database connections", exc_info=True)
        finally:
            loop.close()
            _loop = None
            _reset_database_manager()


@worker_process_shutdown.connect
def _on_worker_process_shutdown(**_: Any) -> None:
    shutdown_runner()

"""Celery application for asynchronous processing.

Run a worker from the repository root::

    celery -A backend.workers.celery_app worker -l info

* Broker and result backend are Redis (``CELERY_BROKER_URL`` /
  ``CELERY_RESULT_BACKEND``, both defaulting to ``REDIS_URL``).
* Tasks are routed to one queue per workload by task name prefix
  (``gapfinder.documents.*``, ``gapfinder.quiz.*``, ``gapfinder.analysis.*``,
  ``gapfinder.plans.*``). Anything else goes to the ``default`` queue.
* Tasks are acknowledged after they finish and are retried with exponential
  backoff on transient errors (see ``TRANSIENT_EXCEPTIONS``).

Registering tasks: build the task name with ``task_name(QUEUE_*, "name")`` so
routing picks the right queue, decorate with ``@celery_app.task(name=...)``,
and add the defining module to ``TASK_MODULES`` so workers import it::

    @celery_app.task(name=task_name(QUEUE_DOCUMENTS, "process_document"))
    def process_document(document_id: str) -> dict: ...
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

from celery import Celery, Task
from celery.signals import setup_logging as celery_setup_logging
from kombu import Exchange, Queue

from backend.core.config import Settings, settings as app_settings
from backend.core.logging import get_logger, setup_logging

logger = get_logger(__name__)

QUEUE_DEFAULT = "default"
QUEUE_DOCUMENTS = "documents"
QUEUE_QUIZ = "quiz"
QUEUE_ANALYSIS = "analysis"
QUEUE_PLANS = "plans"

QUEUE_NAMES: Tuple[str, ...] = (
    QUEUE_DEFAULT,
    QUEUE_DOCUMENTS,
    QUEUE_QUIZ,
    QUEUE_ANALYSIS,
    QUEUE_PLANS,
)

TASK_NAME_PREFIX = "gapfinder"

# Modules that define tasks. Workers import them on start. Add new task
# modules here.
TASK_MODULES: Tuple[str, ...] = ("backend.workers.tasks",)

# Errors worth retrying. Anything else (validation errors, missing records,
# SoftTimeLimitExceeded) fails the task immediately.
TRANSIENT_EXCEPTIONS: Tuple[type, ...] = (ConnectionError, TimeoutError)

# Redis re-delivers an unacknowledged task after this long. With late acks it
# must exceed the longest task run plus retry delays.
MIN_VISIBILITY_TIMEOUT_SECONDS = 3600


def task_name(queue: str, name: str) -> str:
    """Return the routed task name ``gapfinder.<queue>.<name>``."""
    if queue not in QUEUE_NAMES:
        raise ValueError(f"Unknown queue {queue!r}; expected one of {QUEUE_NAMES}")
    return f"{TASK_NAME_PREFIX}.{queue}.{name}"


def build_task_queues() -> Tuple[Queue, ...]:
    """Declare one direct-exchange queue per workload."""
    return tuple(
        Queue(name, Exchange(name, type="direct"), routing_key=name)
        for name in QUEUE_NAMES
    )


def build_task_routes() -> Dict[str, Dict[str, str]]:
    """Route ``gapfinder.<queue>.*`` task names to the matching queue."""
    return {
        f"{TASK_NAME_PREFIX}.{name}.*": {"queue": name, "routing_key": name}
        for name in QUEUE_NAMES
        if name != QUEUE_DEFAULT
    }


def resolve_broker_url(config: Settings) -> str:
    """Broker URL, falling back to ``REDIS_URL`` when unset or empty."""
    return config.CELERY_BROKER_URL or config.REDIS_URL


def resolve_result_backend(config: Settings) -> str:
    """Result backend URL, falling back to ``REDIS_URL`` when unset or empty."""
    return config.CELERY_RESULT_BACKEND or config.REDIS_URL


def build_celery_config(config: Settings) -> Dict[str, Any]:
    """Translate application settings into Celery configuration."""
    if config.CELERY_TASK_TIME_LIMIT_SECONDS <= config.CELERY_TASK_SOFT_TIME_LIMIT_SECONDS:
        raise ValueError(
            "CELERY_TASK_TIME_LIMIT_SECONDS must be greater than "
            "CELERY_TASK_SOFT_TIME_LIMIT_SECONDS"
        )

    visibility_timeout = max(
        MIN_VISIBILITY_TIMEOUT_SECONDS, config.CELERY_TASK_TIME_LIMIT_SECONDS * 2
    )

    celery_config: Dict[str, Any] = {
        "broker_url": resolve_broker_url(config),
        "result_backend": resolve_result_backend(config),
        "broker_connection_retry_on_startup": config.CELERY_BROKER_CONNECTION_RETRY,
        "broker_transport_options": {"visibility_timeout": visibility_timeout},
        "result_backend_transport_options": {"visibility_timeout": visibility_timeout},
        # Queues and routing
        "task_queues": build_task_queues(),
        "task_default_queue": QUEUE_DEFAULT,
        "task_default_exchange": QUEUE_DEFAULT,
        "task_default_routing_key": QUEUE_DEFAULT,
        "task_routes": build_task_routes(),
        # Serialization: JSON only, so payloads are plain data.
        "task_serializer": "json",
        "result_serializer": "json",
        "accept_content": ["json"],
        "timezone": "UTC",
        "enable_utc": True,
        # Results: keep name/args/retries so status tracking can report them.
        "result_expires": config.CELERY_RESULT_EXPIRES_SECONDS,
        "result_extended": True,
        "task_track_started": True,
        "task_ignore_result": False,
        # Reliability: ack after completion, requeue if the worker dies.
        "task_acks_late": True,
        "task_acks_on_failure_or_timeout": True,
        "task_reject_on_worker_lost": True,
        "worker_prefetch_multiplier": config.CELERY_WORKER_PREFETCH_MULTIPLIER,
        "worker_max_tasks_per_child": 100,
        # Time limits
        "task_soft_time_limit": config.CELERY_TASK_SOFT_TIME_LIMIT_SECONDS,
        "task_time_limit": config.CELERY_TASK_TIME_LIMIT_SECONDS,
        # Local development and tests
        "task_always_eager": config.CELERY_TASK_ALWAYS_EAGER,
        "task_eager_propagates": True,
        # Logging is configured by backend.core.logging (see signal below).
        "worker_hijack_root_logger": False,
    }
    if config.CELERY_WORKER_CONCURRENCY:
        celery_config["worker_concurrency"] = config.CELERY_WORKER_CONCURRENCY
    return celery_config


def make_base_task(config: Settings) -> type:
    """Create the base task class with retry behavior and lifecycle logging."""

    class GapFinderTask(Task):
        """Retries transient errors with backoff and logs task outcomes."""

        abstract = True
        autoretry_for = TRANSIENT_EXCEPTIONS
        max_retries = config.CELERY_TASK_MAX_RETRIES
        default_retry_delay = config.CELERY_TASK_RETRY_BACKOFF_SECONDS
        retry_backoff = config.CELERY_TASK_RETRY_BACKOFF_SECONDS
        retry_backoff_max = config.CELERY_TASK_RETRY_BACKOFF_MAX_SECONDS
        retry_jitter = True

        def on_retry(self, exc, task_id, args, kwargs, einfo):
            logger.warning(
                "Task %s [%s] retrying after %s: %s",
                self.name,
                task_id,
                type(exc).__name__,
                exc,
            )

        def on_failure(self, exc, task_id, args, kwargs, einfo):
            logger.error(
                "Task %s [%s] failed: %s: %s",
                self.name,
                task_id,
                type(exc).__name__,
                exc,
                exc_info=einfo.exc_info if einfo is not None else None,
            )

        def on_success(self, retval, task_id, args, kwargs):
            logger.info("Task %s [%s] succeeded", self.name, task_id)

    return GapFinderTask


def create_celery_app(
    config: Optional[Settings] = None, include: Tuple[str, ...] = TASK_MODULES
) -> Celery:
    """Create a Celery app from ``config`` (the application settings by default)."""
    config = config or app_settings
    app = Celery(
        "gapfinder",
        task_cls=make_base_task(config),
        include=list(include),
    )
    app.conf.update(build_celery_config(config))
    return app


celery_app = create_celery_app()


@celery_setup_logging.connect
def _configure_worker_logging(**_: Any) -> None:
    """Use the application's JSON logging in workers instead of Celery's."""
    root = logging.getLogger()
    if not any(
        type(handler.formatter).__name__ == "JSONFormatter" for handler in root.handlers
    ):
        setup_logging("DEBUG" if app_settings.DEBUG else "INFO")

"""Unit tests for the Celery app configuration (no broker needed)."""
import pytest
from celery.exceptions import Retry

from backend.core.config import Settings
from backend.workers.celery_app import (
    QUEUE_ANALYSIS,
    QUEUE_DEFAULT,
    QUEUE_DOCUMENTS,
    QUEUE_NAMES,
    QUEUE_PLANS,
    QUEUE_QUIZ,
    build_celery_config,
    create_celery_app,
    task_name,
)


def make_settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def test_broker_and_backend_default_to_redis_url():
    app = create_celery_app(make_settings(REDIS_URL="redis://cache:6380/2"))

    assert app.conf.broker_url == "redis://cache:6380/2"
    assert app.conf.result_backend == "redis://cache:6380/2"


def test_explicit_broker_and_backend_override_redis_url():
    app = create_celery_app(
        make_settings(
            CELERY_BROKER_URL="redis://broker:6379/1",
            CELERY_RESULT_BACKEND="redis://results:6379/3",
        )
    )

    assert app.conf.broker_url == "redis://broker:6379/1"
    assert app.conf.result_backend == "redis://results:6379/3"


def test_queues_are_declared_for_each_workload():
    app = create_celery_app(make_settings())

    declared = {queue.name for queue in app.conf.task_queues}
    assert declared == {
        QUEUE_DEFAULT,
        QUEUE_DOCUMENTS,
        QUEUE_QUIZ,
        QUEUE_ANALYSIS,
        QUEUE_PLANS,
    }
    assert app.conf.task_default_queue == QUEUE_DEFAULT


@pytest.mark.parametrize(
    "queue", [QUEUE_DOCUMENTS, QUEUE_QUIZ, QUEUE_ANALYSIS, QUEUE_PLANS]
)
def test_tasks_route_to_queue_by_name_prefix(queue):
    app = create_celery_app(make_settings())
    name = task_name(queue, "example")

    route = app.amqp.router.route({}, name)

    assert route["queue"].name == queue


def test_unrouted_task_uses_default_queue():
    app = create_celery_app(make_settings())

    route = app.amqp.router.route({}, "other.task")

    assert route["queue"].name == QUEUE_DEFAULT


def test_task_name_rejects_unknown_queue():
    with pytest.raises(ValueError):
        task_name("unknown", "x")
    assert all(task_name(q, "x").split(".")[1] == q for q in QUEUE_NAMES)


def test_reliability_and_serialization_settings():
    app = create_celery_app(make_settings())

    assert app.conf.task_acks_late is True
    assert app.conf.task_reject_on_worker_lost is True
    assert app.conf.accept_content == ["json"]
    assert app.conf.task_serializer == "json"
    assert app.conf.result_expires == 86400


def test_time_limit_must_exceed_soft_limit():
    config = make_settings(
        CELERY_TASK_SOFT_TIME_LIMIT_SECONDS=100, CELERY_TASK_TIME_LIMIT_SECONDS=100
    )

    with pytest.raises(ValueError):
        build_celery_config(config)


def test_registered_task_inherits_retry_policy():
    app = create_celery_app(make_settings(CELERY_TASK_MAX_RETRIES=5), include=())

    @app.task(name=task_name(QUEUE_DOCUMENTS, "example"))
    def example():
        return "ok"

    assert example.max_retries == 5
    assert ConnectionError in example.autoretry_for
    assert example.retry_backoff == 5


def test_transient_error_requests_a_retry():
    app = create_celery_app(make_settings(CELERY_TASK_ALWAYS_EAGER=True), include=())

    @app.task(name=task_name(QUEUE_DOCUMENTS, "flaky"))
    def flaky():
        raise ConnectionError("temporary")

    # Eager mode surfaces the retry request to the caller (eager_propagates).
    with pytest.raises(Retry):
        flaky.apply()


def test_non_transient_error_is_not_retried():
    app = create_celery_app(make_settings(CELERY_TASK_ALWAYS_EAGER=True), include=())
    calls = []

    @app.task(name=task_name(QUEUE_QUIZ, "bad"))
    def bad():
        calls.append(1)
        raise ValueError("invalid")

    result = bad.apply(throw=False)

    assert result.failed()
    assert len(calls) == 1

"""Unit tests for logging configuration."""
import json
import logging

from backend.core.logging import JSONFormatter, get_logger, setup_logging


def test_setup_logging_sets_level_and_json_handler():
    root = logging.getLogger()
    before = list(root.handlers)
    try:
        setup_logging("DEBUG")
        assert root.level == logging.DEBUG
        new = [h for h in root.handlers if h not in before]
        assert len(new) == 1
        assert isinstance(new[0].formatter, JSONFormatter)
    finally:
        for h in [h for h in root.handlers if h not in before]:
            root.removeHandler(h)


def test_json_formatter_outputs_valid_json():
    record = logging.LogRecord(
        name="test", level=logging.INFO, pathname=__file__, lineno=1,
        msg="hello %s", args=("world",), exc_info=None,
    )
    data = json.loads(JSONFormatter().format(record))
    assert data["message"] == "hello world"
    assert data["level"] == "INFO"
    assert data["logger"] == "test"


def test_get_logger():
    logger = get_logger("test_logger")
    assert isinstance(logger, logging.Logger)
    assert logger.name == "test_logger"

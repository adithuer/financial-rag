import json
import logging

import pytest

from financial_rag.config import LoggingSettings
from financial_rag.logging_setup import setup_logging


def test_json_mode_writes_one_json_object_per_line(
    capsys: pytest.CaptureFixture[str],
) -> None:
    setup_logging(LoggingSettings(level="info", format="json"))
    logging.getLogger("financial_rag.test").info("hello %s", "world")

    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["level"] == "INFO"
    assert entry["logger"] == "financial_rag.test"
    assert entry["message"] == "hello world"
    assert entry["time"].endswith("+00:00")


def test_messages_below_level_are_dropped(capsys: pytest.CaptureFixture[str]) -> None:
    setup_logging(LoggingSettings(level="info", format="json"))
    logging.getLogger("financial_rag.test").debug("hidden")
    assert capsys.readouterr().out == ""


def test_exception_is_included(capsys: pytest.CaptureFixture[str]) -> None:
    setup_logging(LoggingSettings(level="info", format="json"))
    try:
        raise ValueError("boom")
    except ValueError:
        logging.getLogger("financial_rag.test").exception("failed")

    entry = json.loads(capsys.readouterr().out)
    assert entry["message"] == "failed"
    assert "ValueError: boom" in entry["exception"]


def test_text_mode_writes_readable_line(capsys: pytest.CaptureFixture[str]) -> None:
    setup_logging(LoggingSettings(level="info", format="text"))
    logging.getLogger("financial_rag.test").warning("careful")

    line = capsys.readouterr().out.strip()
    assert "WARNING financial_rag.test: careful" in line
    with pytest.raises(json.JSONDecodeError):
        json.loads(line)

"""Tests for the secure reservation recorder (the MCP tool's core)."""
from __future__ import annotations

import pytest

from parking_chatbot import recorder

TOKEN = "test-mcp-token"  # matches conftest
TEST_PATH = "data/_test_recorder.txt"


def read_lines():
    from parking_chatbot.config import PROJECT_ROOT

    f = PROJECT_ROOT / TEST_PATH
    return f.read_text(encoding="utf-8").splitlines() if f.exists() else []


def test_format_line_matches_required_format():
    line = recorder.format_line("Anna Smith", "AB12CD", "2026-07-15 9-18", "2026-07-11T10:00:00")
    assert line == "Anna Smith | AB12CD | 2026-07-15 9-18 | 2026-07-11T10:00:00"


def test_record_appends_line():
    written = recorder.record_reservation(
        "Anna Smith", "AB12CD", "period X", "2026-07-11T10:00:00", token=TOKEN, path=TEST_PATH
    )
    assert " | " in written
    assert written in read_lines()


def test_sanitize_strips_pipe_and_newline():
    # A malicious value must not be able to forge extra columns or rows.
    line = recorder.record_reservation(
        "Bad | Name\nInjected", "X|Y", "period", "t", token=TOKEN, path=TEST_PATH
    )
    assert line.count("|") == 3  # exactly the 3 delimiters, none from the input
    assert "\n" not in line


def test_invalid_token_is_rejected():
    with pytest.raises(recorder.RecorderError):
        recorder.record_reservation("A", "B", "C", token="wrong", path=TEST_PATH)


def test_empty_required_field_is_rejected():
    with pytest.raises(recorder.RecorderError):
        recorder.record_reservation("", "B", "C", token=TOKEN, path=TEST_PATH)


def test_path_traversal_is_blocked():
    with pytest.raises(recorder.RecorderError):
        recorder.record_reservation(
            "A", "B", "C", token=TOKEN, path="../../etc/passwd_smartpark"
        )


def test_record_from_reservation_dict():
    record = {
        "first_name": "Bob",
        "last_name": "Jones",
        "car_number": "XY99ZZ",
        "period": "next monday",
        "decided_at": "2026-07-11T12:00:00+00:00",
    }
    line = recorder.record_from_reservation(record, token=TOKEN, path=TEST_PATH)
    assert line.startswith("Bob Jones | XY99ZZ | next monday | ")

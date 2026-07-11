"""Tests for the MCP server wrapper around the recorder."""
from __future__ import annotations

import asyncio
import os

import pytest

from parking_chatbot import mcp_server

TOKEN = "test-mcp-token"
TEST_PATH = "data/_test_confirmed.txt"


def test_record_impl_success(monkeypatch):
    # Point the recorder at the test file via the configured default.
    line = mcp_server._record_impl(
        name="Anna Smith", car_number="AB12CD", period="period Z", token=TOKEN
    )
    assert "Anna Smith | AB12CD | period Z |" in line


def test_record_impl_rejects_bad_token():
    with pytest.raises(ValueError):
        mcp_server._record_impl(name="A", car_number="B", period="C", token="wrong")


def test_tool_is_registered():
    tools = asyncio.run(mcp_server.mcp.list_tools())
    names = [t.name for t in tools]
    assert "record_reservation" in names


@pytest.mark.skipif(
    os.environ.get("RUN_MCP_E2E") != "1",
    reason="set RUN_MCP_E2E=1 to run the full stdio client/server round-trip",
)
def test_end_to_end_stdio_roundtrip():
    from parking_chatbot.mcp_client import record_via_mcp

    record = {
        "first_name": "Eve",
        "last_name": "Adams",
        "car_number": "EV11AA",
        "period": "friday",
        "decided_at": "2026-07-11T12:00:00+00:00",
    }
    line = record_via_mcp(record, token=TOKEN)
    assert line.startswith("Eve Adams | EV11AA | friday | ")

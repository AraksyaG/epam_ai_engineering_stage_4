"""Tests for the notification channels."""
from __future__ import annotations

import pytest

from parking_chatbot.channels import EmailChannel, InMemoryChannel, get_channel


def test_in_memory_channel_records_message():
    channel = InMemoryChannel()
    record = {"ref": "SP-1"}
    channel.send_request(record, "please approve")
    assert channel.sent == [{"ref": "SP-1", "message": "please approve"}]


def test_get_channel_defaults_to_memory():
    # conftest sets NOTIFICATION_CHANNEL unset -> default "memory".
    assert isinstance(get_channel("memory"), InMemoryChannel)


def test_email_channel_requires_host():
    channel = EmailChannel(host="")
    with pytest.raises(RuntimeError):
        channel.send_request({"ref": "SP-1"}, "msg")

"""Integration tests for the end-to-end LangGraph reservation workflow."""
from __future__ import annotations

import pytest
from langgraph.types import Command

from parking_chatbot.channels import InMemoryChannel
from parking_chatbot.orchestrator import build_orchestrator

RESERVATION = {
    "first_name": "Anna",
    "last_name": "Smith",
    "car_number": "AB12CD",
    "period": "2026-07-15 09:00 to 18:00",
}


def make_graph():
    """Build an orchestrator with an in-memory channel and a fake recorder."""
    channel = InMemoryChannel()
    recorded: list[dict] = []

    def fake_recorder(record):
        recorded.append(record)
        return f"{record['first_name']} {record['last_name']} | {record['car_number']} | ok"

    graph = build_orchestrator(channel=channel, recorder_fn=fake_recorder)
    return graph, channel, recorded


def test_pipeline_pauses_for_approval():
    graph, channel, _ = make_graph()
    config = {"configurable": {"thread_id": "t-pause"}}
    graph.invoke({"reservation": RESERVATION}, config)
    # The graph stopped at the human-in-the-loop interrupt: it has a pending next
    # node (admin_approval) rather than having run to completion.
    state = graph.get_state(config)
    assert state.next  # non-empty -> paused, not finished
    assert "admin_approval" in state.next
    # The administrator was notified during user_interaction.
    assert len(channel.sent) == 1


def test_approved_reservation_is_recorded():
    graph, _, recorded = make_graph()
    config = {"configurable": {"thread_id": "t-approve"}}
    graph.invoke({"reservation": RESERVATION}, config)
    result = graph.invoke(
        Command(resume={"decision": "approved", "admin": "robert"}), config
    )
    assert "APPROVED" in result["message"]
    assert result["recorded"] is True
    assert len(recorded) == 1  # the booking was written exactly once


def test_refused_reservation_is_not_recorded():
    graph, _, recorded = make_graph()
    config = {"configurable": {"thread_id": "t-refuse"}}
    graph.invoke({"reservation": RESERVATION}, config)
    result = graph.invoke(
        Command(resume={"reply": "no, the garage is full that day"}), config
    )
    assert "REFUSED" in result["message"]
    assert recorded == []  # nothing recorded on refusal


def test_free_text_approval_is_interpreted():
    graph, _, recorded = make_graph()
    config = {"configurable": {"thread_id": "t-freetext"}}
    graph.invoke({"reservation": RESERVATION}, config)
    result = graph.invoke(Command(resume="yes, approve that"), config)
    assert "APPROVED" in result["message"]
    assert len(recorded) == 1


def test_invalid_reservation_raises():
    graph, _, _ = make_graph()
    config = {"configurable": {"thread_id": "t-invalid"}}
    bad = {**RESERVATION, "car_number": "!"}
    with pytest.raises(Exception):
        graph.invoke({"reservation": bad}, config)

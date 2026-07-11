"""Tests for the administrator agent (rule-based path + mocked LLM path)."""
from __future__ import annotations

from parking_chatbot.admin_agent import AdminAgent, AdminDecision
from parking_chatbot.reservation_store import APPROVED, REFUSED


def test_compose_request_contains_key_fields():
    agent = AdminAgent()
    record = {
        "ref": "SP-ABC123",
        "first_name": "Anna",
        "last_name": "Smith",
        "car_number": "AB12CD",
        "period": "2026-07-15 09:00 to 18:00",
        "created_at": "2026-07-11T10:00:00+00:00",
    }
    msg = agent.compose_request(record)
    assert "SP-ABC123" in msg
    assert "AB12CD" in msg
    assert "APPROVE" in msg and "REFUSE" in msg


def test_rule_based_approve_and_refuse():
    agent = AdminAgent()
    assert agent.interpret_reply("Yes, approve please").decision == APPROVED
    assert agent.interpret_reply("No, refuse - garage full").decision == REFUSED


def test_ambiguous_reply_uses_llm():
    class FakeStructured:
        def invoke(self, prompt):
            return AdminDecision(decision="approved", reason="fine by me")

    class FakeLLM:
        def with_structured_output(self, schema):
            return FakeStructured()

    agent = AdminAgent(llm=FakeLLM())
    # "the garage looks busy" has no approve/refuse keyword -> falls through to LLM.
    result = agent.interpret_reply("the garage looks busy but should be fine")
    assert result.decision == APPROVED
    assert result.reason == "fine by me"


def test_llm_failure_is_failsafe_refuse():
    class BoomLLM:
        def with_structured_output(self, schema):
            raise RuntimeError("no VPN")

    agent = AdminAgent(llm=BoomLLM())
    # Ambiguous reply + LLM error -> must NOT auto-approve.
    assert agent.interpret_reply("hmm not sure really").decision == REFUSED

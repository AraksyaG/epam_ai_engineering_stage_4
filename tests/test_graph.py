"""Tests for the LangGraph agent wiring, using a fully mocked LLM (no Azure)."""
from __future__ import annotations

from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from parking_chatbot.chatbot import Chatbot
from parking_chatbot.graph import build_graph
from parking_chatbot.guardrails import Guardrails


class _Bound:
    """What llm.bind_tools(...) returns; its .invoke yields a fixed message."""

    def __init__(self, message):
        self._message = message

    def invoke(self, messages):
        return self._message


class FakeChat:
    """A stand-in for AzureChatOpenAI."""

    def __init__(self, first_message, final_message=None):
        self._first = first_message
        self._final = final_message

    def bind_tools(self, tools):
        return _Bound(self._first)

    def invoke(self, messages):  # used by the 'generate' node
        return self._final


def test_direct_response_without_tools():
    reply = AIMessage(content="Hello! How can I help you with SmartPark today?")
    graph = build_graph(tools=[], llm=FakeChat(reply), guardrails=Guardrails(use_presidio=False))
    bot = Chatbot(thread_id="t1", graph=graph)
    assert "SmartPark" in bot.chat("hi")


def test_tool_path_redacts_pii_in_final_answer():
    @tool
    def lookup(text: str) -> str:
        """dummy retrieval tool"""
        return "internal note"

    first = AIMessage(
        content="",
        tool_calls=[{"name": "lookup", "args": {"text": "manager"}, "id": "call-1"}],
    )
    final = AIMessage(content="The manager's number is +1-555-0142.")
    graph = build_graph(
        tools=[lookup], llm=FakeChat(first, final), guardrails=Guardrails(use_presidio=False)
    )
    bot = Chatbot(thread_id="t2", graph=graph)
    reply = bot.chat("what is the manager's number?")
    assert "555-0142" not in reply
    assert "<PHONE>" in reply

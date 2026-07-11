"""High-level chatbot wrapper around the compiled LangGraph agent."""
from __future__ import annotations

from langchain_core.messages import HumanMessage

from .graph import build_graph


class Chatbot:
    """A thin, conversation-scoped facade over the LangGraph agent.

    Each Chatbot instance uses one ``thread_id`` so the checkpointer keeps the
    conversation history (and any half-filled reservation) between calls.
    """

    def __init__(self, thread_id: str = "default", graph=None):
        self.graph = graph or build_graph()
        self.config = {"configurable": {"thread_id": thread_id}}

    def chat(self, message: str) -> str:
        """Send one user message and return the assistant's reply text."""
        result = self.graph.invoke(
            {"messages": [HumanMessage(content=message)]},
            self.config,
        )
        return result["messages"][-1].content

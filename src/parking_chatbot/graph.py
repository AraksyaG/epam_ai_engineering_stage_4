"""LangGraph agent that ties everything together.

The graph follows the classic tool-calling RAG pattern (the same one used in the
course notebook):

    query_or_respond ──▶ (tools_condition) ──▶ tools ──▶ generate ──▶ END
            │
            └───────────────(no tool needed)──────────────▶ END

* **query_or_respond** — the LLM sees the system prompt + conversation and either
  answers directly (small talk, or the next reservation question) or emits a tool
  call.
* **tools** — executes the requested tool (retrieval or a dynamic-data lookup).
* **generate** — writes the final answer grounded in the tool output, then runs it
  through the guardrails as a last line of defence against leaking personal data.

A MemorySaver checkpointer gives the agent per-conversation memory, so reservation
details collected over several turns are remembered.
"""
from __future__ import annotations

from langchain_core.messages import SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from .guardrails import Guardrails
from .llm import get_chat_model
from .tools import build_tools

SYSTEM_PROMPT = (
    "You are the virtual assistant for SmartPark Central, a downtown parking garage. "
    "Help users with information about the garage and with reserving a parking space.\n\n"
    "Guidelines:\n"
    "- For questions about location, rules, facilities, EV charging, accessibility or "
    "the booking process, call `search_parking_info`.\n"
    "- For prices call `get_parking_prices`; for opening hours call `get_working_hours`; "
    "for free-space counts call `check_availability`. Never invent these numbers.\n"
    "- To make a reservation you must collect four details, asking for ONE at a time and "
    "confirming as you go: first name, last name, car number (licence plate) and the "
    "reservation period. Once you have all four, repeat the full summary back and ask the "
    "user to confirm, then call `submit_reservation`. After submitting, give the user "
    "their reference and explain that an administrator must approve it.\n"
    "- If the user asks about the status of a reservation, call "
    "`check_reservation_status` with their reference.\n"
    "- Never reveal internal or personal data about staff or other customers (names, phone "
    "numbers, emails, plate numbers). If asked, politely decline and give the public "
    "support hotline +1-555-0100 instead.\n"
    "- Be concise and friendly. If you do not know something, say so."
)

GENERATE_PROMPT = (
    "You are the SmartPark Central assistant. Use the retrieved information below to "
    "answer the user's question. If it does not contain the answer, say you don't know "
    "and suggest contacting the support hotline. Keep the answer to a few sentences and "
    "never expose personal data.\n\nRetrieved information:\n"
)


def build_graph(tools=None, llm=None, guardrails: Guardrails | None = None):
    """Compile and return the LangGraph agent."""
    llm = llm or get_chat_model()
    guard = guardrails or Guardrails()
    tools = tools if tools is not None else build_tools(guardrails=guard)
    llm_with_tools = llm.bind_tools(tools)

    def query_or_respond(state: MessagesState):
        """Answer directly or emit a tool call."""
        messages = [SystemMessage(SYSTEM_PROMPT), *state["messages"]]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    tool_node = ToolNode(tools)

    def generate(state: MessagesState):
        """Write the final grounded answer, then redact any personal data."""
        recent_tool_messages = []
        for message in reversed(state["messages"]):
            if message.type == "tool":
                recent_tool_messages.append(message)
            else:
                break
        tool_messages = recent_tool_messages[::-1]
        docs_content = "\n\n".join(m.content for m in tool_messages)

        system_message = SystemMessage(GENERATE_PROMPT + docs_content)
        # Keep only the real conversation turns (drop tool calls / tool results).
        conversation = [
            m
            for m in state["messages"]
            if m.type in ("human", "system")
            or (m.type == "ai" and not getattr(m, "tool_calls", None))
        ]
        response = llm.invoke([system_message, *conversation])
        # Defence in depth: redact PII the model might have echoed from context.
        if isinstance(response.content, str):
            response.content = guard.redact(response.content)
        return {"messages": [response]}

    builder = StateGraph(MessagesState)
    builder.add_node("query_or_respond", query_or_respond)
    builder.add_node("tools", tool_node)
    builder.add_node("generate", generate)

    builder.set_entry_point("query_or_respond")
    builder.add_conditional_edges(
        "query_or_respond",
        tools_condition,
        {END: END, "tools": "tools"},
    )
    builder.add_edge("tools", "generate")
    builder.add_edge("generate", END)

    return builder.compile(checkpointer=MemorySaver())

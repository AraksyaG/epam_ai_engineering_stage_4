"""End-to-end reservation workflow orchestrated with LangGraph.

This is the Stage 4 deliverable: a single graph that ties together all previous
components into one pipeline, with a real human-in-the-loop pause.

    ┌──────────────────┐   ┌────────────────┐   ┌───────────────┐   ┌──────────┐
    │ user_interaction │──▶│ admin_approval │──▶│ record_data   │──▶│ finalize │
    │  (RAG chatbot /  │   │  (interrupt -  │   │  (MCP server /│   │ (reply)  │
    │  collect + save) │   │   human decides)│  │  write file)  │   │          │
    └──────────────────┘   └────────┬───────┘   └───────────────┘   └────┬─────┘
                                    │ refused                            │
                                    └────────────────────────────────────┘

* **user_interaction** — validates the reservation, saves it as *pending*, and notifies
  the administrator (agent 1 + escalation from stages 1–2).
* **admin_approval** — calls LangGraph ``interrupt()`` to *pause the graph* until a human
  administrator supplies a decision, then applies it (the human-in-the-loop from stage 2).
* **record_data** — for approved reservations, records the booking to a file via the MCP
  server or the direct fallback (stage 3).
* **finalize** — produces the closing message for the user.

Because the graph pauses at ``admin_approval``, it is compiled with a checkpointer and
driven with a ``thread_id``: the first ``invoke`` runs up to the interrupt; a second
``invoke(Command(resume=<decision>))`` continues to the end.
"""
from __future__ import annotations

from typing import Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .admin_agent import AdminAgent
from .channels import ApprovalChannel, get_channel
from .config import get_settings
from .reservation import Reservation
from .reservation_store import APPROVED, REFUSED, create_reservation, set_decision


class WorkflowState(TypedDict, total=False):
    """State passed between nodes of the reservation workflow."""

    reservation: dict[str, Any]  # input: first_name, last_name, car_number, period
    ref: str
    status: str
    reason: str
    admin: str
    recorded: bool
    record_line: str
    error: str
    message: str


def build_orchestrator(
    channel: ApprovalChannel | None = None,
    admin_agent: AdminAgent | None = None,
    recorder_fn=None,
):
    """Compile and return the end-to-end reservation workflow graph."""
    channel = channel or get_channel()
    admin_agent = admin_agent or AdminAgent()

    def _record(record: dict) -> str:
        """Record an approved booking (MCP if enabled, else direct call)."""
        if recorder_fn is not None:
            return recorder_fn(record)
        settings = get_settings()
        if settings.use_mcp:
            from .mcp_client import record_via_mcp

            return record_via_mcp(record)
        from .recorder import record_from_reservation

        return record_from_reservation(record, token=settings.mcp_auth_token)

    # ------------------------------------------------------------------ nodes
    def user_interaction(state: WorkflowState) -> WorkflowState:
        """Validate the collected reservation, persist it as pending, notify admin."""
        data = state["reservation"]
        reservation = Reservation(**data)  # raises on invalid input
        record = create_reservation(reservation)
        message = admin_agent.compose_request(record)
        try:
            channel.send_request(record, message)
        except Exception:  # notification failure must not lose the request
            pass
        return {"ref": record["ref"], "status": record["status"]}

    def admin_approval(state: WorkflowState) -> WorkflowState:
        """Pause for the human administrator, then apply the decision."""
        decision_input = interrupt(
            {
                "ref": state["ref"],
                "reservation": state["reservation"],
                "action": "Approve or refuse this reservation.",
            }
        )
        # The resumed value may be a structured dict or a free-text reply.
        decision, reason, admin = _resolve_decision(decision_input, admin_agent)
        updated = set_decision(state["ref"], decision, admin=admin, reason=reason)
        return {"status": updated["status"], "reason": reason, "admin": admin}

    def record_data(state: WorkflowState) -> WorkflowState:
        """Record the approved booking to persistent storage."""
        record = {**state["reservation"], "ref": state["ref"], "decided_at": None}
        # Pull the authoritative decided_at from the store.
        from .reservation_store import get_reservation

        stored = get_reservation(state["ref"]) or record
        try:
            line = _record(stored)
            return {"recorded": True, "record_line": line}
        except Exception as exc:  # reliability: never crash the pipeline
            return {"recorded": False, "error": str(exc)}

    def finalize(state: WorkflowState) -> WorkflowState:
        """Compose the final user-facing message."""
        if state.get("status") == APPROVED:
            if state.get("recorded"):
                msg = (
                    f"Reservation {state['ref']} is APPROVED and recorded. "
                    "See you at SmartPark Central!"
                )
            else:
                msg = (
                    f"Reservation {state['ref']} is APPROVED, but recording it failed "
                    f"({state.get('error', 'unknown error')}). Please contact support."
                )
        else:
            reason = state.get("reason") or "no reason given"
            msg = f"Reservation {state['ref']} was REFUSED ({reason})."
        return {"message": msg}

    # ------------------------------------------------------------------ edges
    def route_after_approval(state: WorkflowState) -> str:
        return "record_data" if state.get("status") == APPROVED else "finalize"

    builder = StateGraph(WorkflowState)
    builder.add_node("user_interaction", user_interaction)
    builder.add_node("admin_approval", admin_approval)
    builder.add_node("record_data", record_data)
    builder.add_node("finalize", finalize)

    builder.add_edge(START, "user_interaction")
    builder.add_edge("user_interaction", "admin_approval")
    builder.add_conditional_edges(
        "admin_approval",
        route_after_approval,
        {"record_data": "record_data", "finalize": "finalize"},
    )
    builder.add_edge("record_data", "finalize")
    builder.add_edge("finalize", END)

    return builder.compile(checkpointer=MemorySaver())


def _resolve_decision(decision_input: Any, admin_agent: AdminAgent) -> tuple[str, str, str]:
    """Normalise the admin's resumed value into (decision, reason, admin)."""
    admin = "administrator"
    if isinstance(decision_input, dict):
        admin = decision_input.get("admin", admin)
        if decision_input.get("decision") in (APPROVED, REFUSED):
            return decision_input["decision"], decision_input.get("reason", ""), admin
        reply = decision_input.get("reply", "")
    else:
        reply = str(decision_input)
    interpreted = admin_agent.interpret_reply(reply)
    return interpreted.decision, interpreted.reason, admin


def demo() -> None:  # pragma: no cover - manual demonstration entry point
    """Tiny manual demo of the pause/resume workflow (no LLM/VPN required)."""
    graph = build_orchestrator()
    config = {"configurable": {"thread_id": "demo-thread"}}
    reservation = {
        "first_name": "Anna",
        "last_name": "Smith",
        "car_number": "AB12CD",
        "period": "2026-07-15 09:00 to 18:00",
    }
    graph.invoke({"reservation": reservation}, config)
    state = graph.get_state(config)
    print(f"Paused for approval — waiting at node: {state.next}")
    result = graph.invoke(Command(resume={"decision": "approved", "admin": "robert"}), config)
    print("Final:", result["message"])


if __name__ == "__main__":
    demo()

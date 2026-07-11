"""The administrator agent (the 'second agent').

This LangChain-based agent has two jobs:

1. **Compose** a clear, human-readable approval request from a reservation record,
   ready to be sent to the administrator over some channel (email / REST / console).
2. **Interpret** the administrator's reply — which may be free text such as
   "yes, that's fine" or "no, the garage is full that day" — into a structured
   decision (approved / refused + reason).

The interpretation uses the LLM with *structured output* so the free-text reply is
turned into a typed object. A deterministic keyword fallback is provided so the agent
still works (and stays testable) without a live model.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from .llm import get_chat_model
from .reservation_store import APPROVED, REFUSED

_APPROVE_WORDS = {"approve", "approved", "yes", "ok", "okay", "confirm", "confirmed", "accept"}
_REFUSE_WORDS = {"refuse", "refused", "reject", "rejected", "no", "deny", "denied", "decline"}


class AdminDecision(BaseModel):
    """A structured approval decision extracted from the administrator's reply."""

    decision: str = Field(description="Either 'approved' or 'refused'.")
    reason: str = Field(default="", description="A short reason for the decision, if given.")


class AdminAgent:
    def __init__(self, llm=None):
        # llm is created lazily so importing this module never needs Azure/VPN.
        self._llm = llm
        self._structured = None

    def _get_structured(self):
        if self._structured is None:
            llm = self._llm or get_chat_model()
            self._structured = llm.with_structured_output(AdminDecision)
        return self._structured

    def compose_request(self, record: dict) -> str:
        """Build the approval-request message sent to the administrator."""
        return (
            "New parking reservation awaiting your approval.\n\n"
            f"Reference:   {record['ref']}\n"
            f"Name:        {record['first_name']} {record['last_name']}\n"
            f"Car number:  {record['car_number']}\n"
            f"Period:      {record['period']}\n"
            f"Requested:   {record['created_at']}\n\n"
            "Reply APPROVE to confirm or REFUSE to decline (you may add a reason)."
        )

    def interpret_reply(self, reply: str) -> AdminDecision:
        """Turn a free-text administrator reply into a structured decision.

        Tries a fast keyword rule first (also the offline fallback); if the reply is
        ambiguous, defers to the LLM's structured output.
        """
        rule = self._rule_based(reply)
        if rule is not None:
            return rule
        try:
            result = self._get_structured().invoke(
                "Classify this parking-reservation administrator reply as 'approved' or "
                f"'refused' and extract any reason.\n\nReply: {reply!r}"
            )
            # Normalise whatever the model returned.
            decision = APPROVED if str(result.decision).lower().startswith("appr") else REFUSED
            return AdminDecision(decision=decision, reason=result.reason or "")
        except Exception:
            # Last resort: default to refuse (fail-safe: never auto-approve on doubt).
            return AdminDecision(decision=REFUSED, reason="Could not interpret the reply.")

    @staticmethod
    def _rule_based(reply: str) -> AdminDecision | None:
        tokens = {t.strip(".,!?;:").lower() for t in reply.split()}
        approve = bool(tokens & _APPROVE_WORDS)
        refuse = bool(tokens & _REFUSE_WORDS)
        if approve and not refuse:
            return AdminDecision(decision=APPROVED, reason=reply.strip())
        if refuse and not approve:
            return AdminDecision(decision=REFUSED, reason=reply.strip())
        return None  # ambiguous or empty -> let the LLM decide

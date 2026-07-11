"""LangChain tools exposed to the agent.

The agent (see graph.py) decides which tool to call for a given user turn:

* ``search_parking_info``  — semantic search over the static knowledge base (Milvus).
                             Retrieved text is passed through the guardrails so any
                             personal data stored in the vector DB is redacted before
                             it can reach the model or the user.
* ``get_parking_prices``   — exact prices from the dynamic SQL store.
* ``get_working_hours``    — opening hours from the dynamic SQL store.
* ``check_availability``   — live free-space counts from the dynamic SQL store.

Tools are created by a factory so that tests can inject a fake retriever / guardrails
and so the (relatively expensive) Milvus connection is only opened when needed.
"""
from __future__ import annotations

from langchain_core.tools import tool

from . import dynamic_db, reservation_store
from .admin_agent import AdminAgent
from .channels import ApprovalChannel, get_channel
from .guardrails import Guardrails
from .reservation import Reservation


def build_tools(
    retriever=None,
    guardrails: Guardrails | None = None,
    channel: ApprovalChannel | None = None,
    admin_agent: AdminAgent | None = None,
):
    """Build the list of tools, wiring in a retriever, guardrails and an admin channel."""
    guard = guardrails or Guardrails()
    channel = channel or get_channel()
    admin_agent = admin_agent or AdminAgent()

    def _get_retriever():
        # Imported lazily so importing this module never forces a Milvus connection.
        nonlocal retriever
        if retriever is None:
            from .vector_store import get_retriever

            retriever = get_retriever(k=3)
        return retriever

    @tool(response_format="content_and_artifact")
    def search_parking_info(query: str):
        """Look up general information about the SmartPark garage: location, rules,
        facilities, accessibility, EV charging, the booking process and FAQs. Use
        this for any factual question that is not about live prices, opening hours
        or free-space availability."""
        docs = _get_retriever().invoke(query)
        # Redact any personal data before the context is serialised.
        safe_parts = []
        for doc in docs:
            safe_text = guard.redact(doc.page_content)
            safe_parts.append(f"Source: {doc.metadata.get('source', 'unknown')}\n{safe_text}")
        serialized = "\n\n".join(safe_parts) if safe_parts else "No relevant information found."
        return serialized, docs

    @tool
    def get_parking_prices() -> str:
        """Return the current parking prices for every vehicle category and unit
        (hour / day / month). Use this whenever the user asks about cost or rates."""
        rows = dynamic_db.get_pricing()
        if not rows:
            return "Pricing information is currently unavailable."
        lines = [
            f"- {r['category']} per {r['unit']}: {r['price']:.2f} {r['currency']}" for r in rows
        ]
        return "Current SmartPark prices:\n" + "\n".join(lines)

    @tool
    def get_working_hours() -> str:
        """Return the garage opening hours. Use this whenever the user asks when the
        garage is open or whether it is open now / at night / on weekends."""
        rows = dynamic_db.get_working_hours()
        if not rows:
            return "Opening-hours information is currently unavailable."
        if all(r["is_24h"] for r in rows):
            return "SmartPark Central is open 24 hours a day, 7 days a week."
        lines = [
            f"- {r['day_of_week']}: {'24 hours' if r['is_24h'] else r['opens'] + '-' + r['closes']}"
            for r in rows
        ]
        return "Opening hours:\n" + "\n".join(lines)

    @tool
    def check_availability(vehicle_type: str = "") -> str:
        """Return how many parking spaces are currently free. Optionally filter by
        vehicle type such as 'standard', 'EV', 'oversized' or 'motorcycle'. Use this
        whenever the user asks whether there is space or how many spots are free."""
        rows = dynamic_db.get_availability(vehicle_type or None)
        if not rows:
            return f"No availability information found for '{vehicle_type}'."
        lines = [
            f"- {r['vehicle_type']} (level {r['level']}): {r['available_spaces']} of "
            f"{r['total_spaces']} free"
            for r in rows
        ]
        return "Current availability:\n" + "\n".join(lines)

    @tool
    def submit_reservation(
        first_name: str, last_name: str, car_number: str, period: str
    ) -> str:
        """Submit a parking reservation once ALL four details have been collected and
        confirmed by the user: first_name, last_name, car_number and period. The
        reservation is validated, saved as pending, and escalated to a human
        administrator for approval. Returns the reference the user can use to check
        the status."""
        try:
            reservation = Reservation(
                first_name=first_name,
                last_name=last_name,
                car_number=car_number,
                period=period,
            )
        except Exception as exc:  # pydantic ValidationError
            return f"The reservation could not be validated: {exc}. Please check the details."

        record = reservation_store.create_reservation(reservation)
        # Escalate to the administrator via the configured channel.
        message = admin_agent.compose_request(record)
        try:
            channel.send_request(record, message)
        except Exception as exc:  # notification failure should not lose the request
            return (
                f"Reservation {record['ref']} was saved as pending, but notifying the "
                f"administrator failed ({exc}). They can still see it in the queue."
            )
        return (
            f"Thank you! Your reservation has been submitted for approval.\n"
            f"Reference: {record['ref']} (status: {record['status']}).\n"
            f"{reservation.summary()}\n"
            "An administrator will review it shortly. You can ask me to check the "
            "status using your reference."
        )

    @tool
    def check_reservation_status(reference: str) -> str:
        """Check the status of a previously submitted reservation by its reference
        (e.g. 'SP-AB12CD'). Returns pending, approved or refused."""
        record = reservation_store.get_reservation(reference.strip().upper())
        if record is None:
            return f"I couldn't find a reservation with reference {reference}."
        status = record["status"]
        if status == reservation_store.APPROVED:
            return f"Reservation {record['ref']} has been APPROVED. See you at SmartPark!"
        if status == reservation_store.REFUSED:
            reason = record.get("reason") or "no reason given"
            return f"Reservation {record['ref']} was REFUSED ({reason})."
        return f"Reservation {record['ref']} is still PENDING administrator approval."

    return [
        search_parking_info,
        get_parking_prices,
        get_working_hours,
        check_availability,
        submit_reservation,
        check_reservation_status,
    ]

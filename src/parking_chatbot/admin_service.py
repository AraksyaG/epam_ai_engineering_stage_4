"""Administrator REST API (the human-in-the-loop interface).

The administrator uses this small FastAPI service to:

* list pending reservation requests            GET  /pending
* view one request                             GET  /reservations/{ref}
* approve or refuse a request                  POST /reservations/{ref}/decision
* (receive request notifications from the bot) POST /notify

All endpoints except /health require a bearer token, so the service is not open to
unauthorised callers. The decision endpoint accepts either an explicit decision or a
free-text reply, which the AdminAgent interprets.
"""
from __future__ import annotations

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel

from . import reservation_store
from .admin_agent import AdminAgent
from .config import get_settings
from .reservation_store import APPROVED, REFUSED


class DecisionRequest(BaseModel):
    # Provide either an explicit decision, or a free-text reply to be interpreted.
    decision: str | None = None
    reply: str | None = None
    admin: str = "administrator"


class NotifyRequest(BaseModel):
    ref: str
    message: str


def _auth(authorization: str = Header(default="")) -> None:
    token = get_settings().admin_api_token
    expected = f"Bearer {token}"
    if authorization != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing admin token")


def _default_on_approved(record: dict) -> None:
    """Record an approved reservation via the MCP server or the direct fallback."""
    settings = get_settings()
    if settings.use_mcp:
        from .mcp_client import record_via_mcp

        record_via_mcp(record)
    else:
        from .recorder import record_from_reservation

        record_from_reservation(record, token=settings.mcp_auth_token)


def create_app(admin_agent: AdminAgent | None = None, on_approved=None) -> FastAPI:
    """Build the admin FastAPI app.

    ``on_approved(record)`` is a hook called when a reservation is approved. It defaults
    to recording the confirmed booking (stage 3); pass your own to override.
    """
    app = FastAPI(title="SmartPark Admin API", version="0.3.0")
    agent = admin_agent or AdminAgent()
    on_approved = on_approved or _default_on_approved
    app.state.notifications = []
    reservation_store.init_store()  # make sure the reservations table exists

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/notify", dependencies=[Depends(_auth)])
    def notify(req: NotifyRequest):
        app.state.notifications.append(req.model_dump())
        return {"received": True, "ref": req.ref}

    @app.get("/pending", dependencies=[Depends(_auth)])
    def pending():
        return {"pending": reservation_store.list_pending()}

    @app.get("/reservations/{ref}", dependencies=[Depends(_auth)])
    def get_one(ref: str):
        record = reservation_store.get_reservation(ref)
        if record is None:
            raise HTTPException(status_code=404, detail="Reservation not found")
        return record

    @app.post("/reservations/{ref}/decision", dependencies=[Depends(_auth)])
    def decide(ref: str, req: DecisionRequest):
        record = reservation_store.get_reservation(ref)
        if record is None:
            raise HTTPException(status_code=404, detail="Reservation not found")

        # Resolve the decision: explicit value wins, otherwise interpret free text.
        if req.decision in (APPROVED, REFUSED):
            decision, reason = req.decision, req.reply or ""
        elif req.reply:
            interpreted = agent.interpret_reply(req.reply)
            decision, reason = interpreted.decision, interpreted.reason
        else:
            raise HTTPException(status_code=422, detail="Provide 'decision' or 'reply'")

        updated = reservation_store.set_decision(ref, decision, admin=req.admin, reason=reason)
        if updated and decision == APPROVED and on_approved is not None:
            # Record the confirmed booking (stage 3). A recording failure must not
            # lose the decision, so we surface it as a warning instead of a 500.
            try:
                on_approved(updated)
                updated["recorded"] = True
            except Exception as exc:  # noqa: BLE001 - report, don't crash
                updated["recorded"] = False
                updated["record_error"] = str(exc)
        return updated

    return app


# Module-level app so `uvicorn parking_chatbot.admin_service:app` works.
app = create_app()

"""Tests for the administrator REST API (FastAPI TestClient, no network)."""
from __future__ import annotations

from fastapi.testclient import TestClient

from parking_chatbot import reservation_store
from parking_chatbot.admin_service import create_app
from parking_chatbot.config import get_settings
from parking_chatbot.reservation import Reservation


def auth_header():
    return {"Authorization": f"Bearer {get_settings().admin_api_token}"}


def make_client(on_approved=None):
    return TestClient(create_app(on_approved=on_approved))


def seed_reservation(period="service test period"):
    r = Reservation(first_name="Anna", last_name="Smith", car_number="AB12CD", period=period)
    return reservation_store.create_reservation(r)


def test_health_is_public():
    client = make_client()
    assert client.get("/health").json() == {"status": "ok"}


def test_pending_requires_auth():
    client = make_client()
    assert client.get("/pending").status_code == 401
    assert client.get("/pending", headers=auth_header()).status_code == 200


def test_approve_flow_calls_hook():
    approved = []
    client = make_client(on_approved=lambda rec: approved.append(rec["ref"]))
    record = seed_reservation("approve-flow period")

    # It shows up in the pending list.
    pending = client.get("/pending", headers=auth_header()).json()["pending"]
    assert any(r["ref"] == record["ref"] for r in pending)

    # Approve it via an explicit decision.
    resp = client.post(
        f"/reservations/{record['ref']}/decision",
        json={"decision": "approved", "admin": "robert"},
        headers=auth_header(),
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == "approved"
    assert approved == [record["ref"]]  # the on_approved hook fired


def test_decision_from_free_text_reply():
    client = make_client()
    record = seed_reservation("free-text period")
    resp = client.post(
        f"/reservations/{record['ref']}/decision",
        json={"reply": "no, refuse - the garage is full that day"},
        headers=auth_header(),
    )
    assert resp.json()["status"] == "refused"


def test_unknown_reservation_returns_404():
    client = make_client()
    resp = client.get("/reservations/SP-NONE00", headers=auth_header())
    assert resp.status_code == 404

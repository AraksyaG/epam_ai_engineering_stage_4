"""Tests for the reservation lifecycle store."""
from __future__ import annotations

import pytest

from parking_chatbot import reservation_store
from parking_chatbot.reservation import Reservation


def _make(period="2026-07-15 09:00 to 18:00"):
    return Reservation(first_name="Anna", last_name="Smith", car_number="AB12CD", period=period)


def test_create_reservation_is_pending():
    record = reservation_store.create_reservation(_make())
    assert record["status"] == reservation_store.PENDING
    assert record["ref"].startswith("SP-")
    assert record["created_at"]


def test_approve_updates_status_and_metadata():
    record = reservation_store.create_reservation(_make())
    updated = reservation_store.set_decision(
        record["ref"], reservation_store.APPROVED, admin="robert", reason="looks good"
    )
    assert updated["status"] == reservation_store.APPROVED
    assert updated["decided_by"] == "robert"
    assert updated["decided_at"]


def test_list_pending_excludes_decided():
    a = reservation_store.create_reservation(_make(period="slot A period"))
    reservation_store.create_reservation(_make(period="slot B period"))
    reservation_store.set_decision(a["ref"], reservation_store.REFUSED)
    pending_refs = {r["ref"] for r in reservation_store.list_pending()}
    assert a["ref"] not in pending_refs


def test_invalid_decision_raises():
    record = reservation_store.create_reservation(_make())
    with pytest.raises(ValueError):
        reservation_store.set_decision(record["ref"], "maybe")


def test_get_missing_returns_none():
    assert reservation_store.get_reservation("SP-NOPE00") is None

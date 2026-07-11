"""Tests for the dynamic SQL data store."""
from __future__ import annotations

from parking_chatbot import dynamic_db


def test_pricing_is_seeded():
    rows = dynamic_db.get_pricing()
    assert len(rows) >= 4
    categories = {r["category"] for r in rows}
    assert "Standard car" in categories
    assert all("price" in r and r["price"] > 0 for r in rows)


def test_working_hours_are_24h():
    rows = dynamic_db.get_working_hours()
    assert len(rows) == 7
    assert all(r["is_24h"] for r in rows)


def test_availability_filter_is_case_insensitive():
    ev = dynamic_db.get_availability("electric")
    assert len(ev) == 1
    assert ev[0]["vehicle_type"] == "Electric vehicle"
    assert 0 <= ev[0]["available_spaces"] <= ev[0]["total_spaces"]


def test_availability_returns_all_when_unfiltered():
    rows = dynamic_db.get_availability()
    assert len(rows) >= 4
